from pyspark.sql import functions as F
from common import get_spark, BUCKET, SILVER_PATH

spark = get_spark("analyses_spark")
spark.sparkContext.setLogLevel("WARN")

silver = spark.read.format("hudi").load(SILVER_PATH)
silver.createOrReplaceTempView("silver")

# ---------- 1. SPARK SQL : chiffre d'affaires par mois ----------
print("\n===== 1. Chiffre d'affaires par mois (SQL) =====")
monthly = spark.sql("""
    SELECT event_month,
           ROUND(SUM(amount), 2)         AS revenue,
           COUNT(DISTINCT invoice_id)    AS nb_invoices,
           COUNT(DISTINCT customer_id)   AS nb_customers
    FROM silver
    GROUP BY event_month
    ORDER BY event_month
""")
monthly.show(30, truncate=False)

# ---------- 2. SPARK SQL : top 10 clients ----------
print("\n===== 2. Top 10 clients par chiffre d'affaires (SQL) =====")
top_customers = spark.sql("""
    SELECT customer_id,
           ROUND(SUM(amount), 2)       AS revenue,
           COUNT(DISTINCT invoice_id)  AS nb_invoices,
           COUNT(DISTINCT product_id)  AS nb_products
    FROM silver
    GROUP BY customer_id
    ORDER BY revenue DESC
    LIMIT 10
""")
top_customers.show(truncate=False)

# ---------- 3. SPARK SQL : top 10 produits avec leur libellé ----------
print("\n===== 3. Top 10 produits par chiffre d'affaires (SQL) =====")
spark.sql("""
    SELECT product_id,
           MAX(description)       AS description,
           SUM(quantity)          AS total_quantity,
           ROUND(SUM(amount), 2)  AS revenue
    FROM silver
    GROUP BY product_id
    ORDER BY revenue DESC
    LIMIT 10
""").show(truncate=False)

# ---------- 4. DATAFRAME API : panier moyen ----------
print("\n===== 4. Statistiques des paniers (DataFrame) =====")
baskets = (silver.filter(F.col("invoice_id").isNotNull() & (F.col("invoice_id") != ""))
           .groupBy("invoice_id")
           .agg(F.sum("amount").alias("basket_value"),
                F.count("*").alias("nb_lines")))
baskets.agg(
    F.count("*").alias("nb_baskets"),
    F.round(F.avg("basket_value"), 2).alias("avg_basket_value"),
    F.round(F.avg("nb_lines"), 2).alias("avg_lines_per_basket"),
    F.round(F.expr("percentile_approx(basket_value, 0.5)"), 2).alias("median_basket_value"),
).show(truncate=False)

# ---------- 5. DATAFRAME API : activité des clients ----------
print("\n===== 5. Nombre de produits distincts par client (DataFrame) =====")
per_customer = (silver.groupBy("customer_id")
                .agg(F.countDistinct("product_id").alias("nb_products")))
per_customer.select("nb_products").summary("min", "25%", "50%", "75%", "max").show()

# ---------- 6. Export Parquet pour le dashboard ----------
monthly.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/gold_monthly_revenue")
top_customers.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/gold_top_customers")
print("ANALYSES OK")
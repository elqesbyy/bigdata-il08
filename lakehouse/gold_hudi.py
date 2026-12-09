from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from common import get_spark, BUCKET, SILVER_PATH, GOLD_BASE, write_hudi

spark = get_spark("gold_hudi")
spark.sparkContext.setLogLevel("WARN")

silver = spark.read.format("hudi").load(SILVER_PATH)
silver.createOrReplaceTempView("silver")


def save_gold(df, table, key_cols):
    """Écrit une table Gold Hudi (recalcul complet) + une copie Parquet pour le dashboard."""
    out = (df
           .withColumn("gold_key", F.concat_ws("|", *[F.col(c).cast("string") for c in key_cols]))
           .withColumn("updated_at", F.current_timestamp()))
    write_hudi(out, table, f"{GOLD_BASE}/{table}",
               key="gold_key", precombine="updated_at", mode="overwrite")
    df.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/{table}")
    print(f"Gold OK -> {GOLD_BASE}/{table}")


# ---------- 1. Produits populaires (vrai calcul, Spark SQL) ----------
popular = spark.sql("""
    SELECT product_id,
           SUM(quantity)                AS total_quantity,
           COUNT(*)                     AS nb_purchases,
           COUNT(DISTINCT customer_id)  AS nb_customers,
           ROUND(SUM(amount), 2)        AS revenue,
           RANK() OVER (ORDER BY SUM(quantity) DESC) AS popularity_rank
    FROM silver
    GROUP BY product_id
""")
save_gold(popular, "gold_popular_products", ["product_id"])

# ---------- 2. Recommandations de base (sera remplacée par ALS par l'étudiant 3) ----------
top = (popular.orderBy("popularity_rank").limit(20)
       .select("product_id", F.col("total_quantity").cast("double").alias("score")))
customers = silver.select("customer_id").distinct()
bought = silver.select("customer_id", "product_id").distinct()

w = Window.partitionBy("customer_id").orderBy(F.col("score").desc(), "product_id")
reco = (customers.crossJoin(top)
        .join(bought, ["customer_id", "product_id"], "left_anti")   # exclure ce qu'il a déjà acheté
        .withColumn("rank", F.row_number().over(w))
        .filter(F.col("rank") <= 5)
        .withColumn("source", F.lit("baseline_popular"))
        .select("customer_id", "product_id", "rank", "score", "source"))
save_gold(reco, "gold_recommendations", ["customer_id", "product_id"])

# ---------- 3. Règles d'association (provisoires, seront remplacées par FPGrowth) ----------
ids = [r["product_id"] for r in popular.orderBy("popularity_rank").limit(3).collect()]
schema = StructType([
    StructField("antecedent", StringType()), StructField("consequent", StringType()),
    StructField("support", DoubleType()), StructField("confidence", DoubleType()),
    StructField("lift", DoubleType()), StructField("source", StringType()),
])
rows = [(a, b, 0.0, 0.0, 0.0, "placeholder") for a in ids for b in ids if a != b]
rules = spark.createDataFrame(rows, schema)
save_gold(rules, "gold_association_rules", ["antecedent", "consequent"])
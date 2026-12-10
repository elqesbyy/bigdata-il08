from pyspark.sql import functions as F
from pyspark.ml.fpm import FPGrowth
from common import get_spark, BUCKET, SILVER_PATH, GOLD_BASE, write_hudi

spark = get_spark("fpgrowth_rules")
spark.sparkContext.setLogLevel("WARN")

silver = spark.read.format("hudi").load(SILVER_PATH)

# 1. Panier = une facture (repli client + jour si la facture est vide)
basket_id = (F.when(F.col("invoice_id").isNull() | (F.col("invoice_id") == ""),
                    F.concat_ws("_", "customer_id", F.to_date("event_ts").cast("string")))
             .otherwise(F.col("invoice_id")))

baskets = (silver.withColumn("basket_id", basket_id)
           .groupBy("basket_id")
           .agg(F.collect_set("product_id").alias("items"))   # articles uniques
           .filter(F.size("items") >= 2))                      # un panier d'un article ne donne aucune règle
print("Nombre de paniers :", baskets.count())

# 2. FPGrowth
MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.3
model = FPGrowth(itemsCol="items", minSupport=MIN_SUPPORT,
                 minConfidence=MIN_CONFIDENCE).fit(baskets)

# 3. Règles 1 -> 1, aplaties pour respecter le schéma attendu par le dashboard
rules = (model.associationRules
         .filter((F.size("antecedent") == 1) & (F.size("consequent") == 1))
         .select(F.col("antecedent")[0].alias("antecedent"),
                 F.col("consequent")[0].alias("consequent"),
                 F.col("support").cast("double").alias("support"),
                 F.col("confidence").cast("double").alias("confidence"),
                 F.col("lift").cast("double").alias("lift"))
         .withColumn("source", F.lit("fpgrowth"))
         .cache())

n_rules = rules.count()
print("Nombre de règles :", n_rules)
if n_rules == 0:
    raise SystemExit("Aucune règle : baisse MIN_SUPPORT (ex: 0.005) et relance.")

# 4. Écriture Gold (même logique que save_gold)
out = (rules.withColumn("gold_key", F.concat_ws("|", "antecedent", "consequent"))
       .withColumn("updated_at", F.current_timestamp()))
write_hudi(out, "gold_association_rules", f"{GOLD_BASE}/gold_association_rules",
           key="gold_key", precombine="updated_at", mode="overwrite")
rules.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/gold_association_rules")

rules.orderBy(F.col("lift").desc()).show(10, truncate=False)
print("FPGrowth OK")
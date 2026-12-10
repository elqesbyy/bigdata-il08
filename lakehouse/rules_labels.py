from pyspark.sql import functions as F
from common import get_spark, SILVER_PATH, GOLD_BASE

spark = get_spark("rules_labels")
spark.sparkContext.setLogLevel("WARN")

silver = spark.read.format("hudi").load(SILVER_PATH)
names = silver.groupBy("product_id").agg(F.max("description").alias("description"))
rules = spark.read.format("hudi").load(f"{GOLD_BASE}/gold_association_rules")

print("Nombre de règles dans Gold :", rules.count())
rules.groupBy("source").count().show()

(rules.join(names.withColumnRenamed("product_id", "antecedent")
                 .withColumnRenamed("description", "ant_desc"), "antecedent")
      .join(names.withColumnRenamed("product_id", "consequent")
                 .withColumnRenamed("description", "cons_desc"), "consequent")
      .select("ant_desc", "cons_desc", F.round("confidence", 2).alias("conf"),
              F.round("lift", 1).alias("lift"))
      .orderBy(F.col("lift").desc()).show(10, truncate=False))
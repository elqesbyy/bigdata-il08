from pyspark.sql import functions as F
from common import get_spark, BUCKET, SILVER_PATH

spark = get_spark("gold_product_names")
spark.sparkContext.setLogLevel("WARN")

silver = spark.read.format("hudi").load(SILVER_PATH)

# One name per product (some products appear with several spellings)
names = (silver
         .filter(F.col("description").isNotNull() & (F.trim("description") != ""))
         .groupBy("product_id")
         .agg(F.max("description").alias("description")))

names.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/gold_product_names")
print("Products with a name:", names.count())
print("PRODUCT NAMES OK")

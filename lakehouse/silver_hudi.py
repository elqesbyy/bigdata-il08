
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from common import get_spark, BRONZE_PATH, SILVER_PATH, write_hudi

spark = get_spark("silver_hudi")
spark.sparkContext.setLogLevel("WARN")

# Schéma du message JSON envoyé par Fatima (invoice_id est facultatif)
MSG_SCHEMA = StructType([
    StructField("customer_id", StringType()),
    StructField("product_id", StringType()),
    StructField("event_type", StringType()),
    StructField("quantity", IntegerType()),
    StructField("price", DoubleType()),
    StructField("timestamp", StringType()),
    StructField("invoice_id", StringType()),
    StructField("description", StringType()),
])

# 1. Lire le Bronze
bronze = spark.read.parquet(BRONZE_PATH)
n_bronze = bronze.count()

# 2. Parser le JSON brut
parsed = (
    bronze
    .select(F.from_json("raw_value", MSG_SCHEMA).alias("j"),
            F.col("offset").alias("kafka_offset"))
    .select("j.*", "kafka_offset")
)

# 3. Nettoyer et normaliser
clean = (
    parsed
    .withColumn("customer_id", F.trim("customer_id"))
    .withColumn("product_id", F.upper(F.trim("product_id")))
    .withColumn("invoice_id", F.trim("invoice_id"))
    .withColumn("description", F.trim("description"))
    .withColumn("event_type", F.lower(F.coalesce(F.trim("event_type"), F.lit("purchase"))))
    .withColumn("event_ts", F.to_timestamp("timestamp"))
    .drop("timestamp")
    .filter(
        F.col("customer_id").isNotNull() & (F.col("customer_id") != "")
        & F.col("product_id").isNotNull() & (F.col("product_id") != "")
        & F.col("event_ts").isNotNull()
        & (F.col("quantity") > 0)
        & (F.col("price") > 0)
    )
    .withColumn("amount", F.round(F.col("quantity") * F.col("price"), 2))
    .withColumn("event_month", F.date_format("event_ts", "yyyy-MM"))
    # 4. Clé unique : même ligne = même clé = pas de doublon
    .withColumn("interaction_id", F.sha2(F.concat_ws(
        "|",
        "customer_id", "product_id",
        F.coalesce("invoice_id", F.lit("")),
        F.col("event_ts").cast("string"),
        F.col("quantity").cast("string"),
        F.col("price").cast("string")), 256))
    .dropDuplicates(["interaction_id"])
)

clean = clean.cache()
n_silver = clean.count()
print(f"Bronze: {n_bronze} | rejetées ou doublons: {n_bronze - n_silver} | Silver: {n_silver}")

# 5. Upsert dans la table Hudi Silver
write_hudi(
    clean,
    table="interactions_silver",
    path=SILVER_PATH,
    key="interaction_id",
    precombine="kafka_offset",
    partition="event_month",
)
print("Silver OK ->", SILVER_PATH)
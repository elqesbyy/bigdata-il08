from pyspark.sql import SparkSession

PACKAGES = ",".join([
    "org.apache.hudi:hudi-spark3.5-bundle_2.12:0.15.0",
    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1",
    "org.apache.hadoop:hadoop-aws:3.3.4",
    "com.amazonaws:aws-java-sdk-bundle:1.12.262",
])

BUCKET = "s3a://lakehouse"
BRONZE_PATH = f"{BUCKET}/bronze/interactions"
SILVER_PATH = f"{BUCKET}/silver/interactions"
GOLD_BASE = f"{BUCKET}/gold"
CHECKPOINT = f"{BUCKET}/_checkpoints/bronze_interactions"


def get_spark(app_name):
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.jars.packages", PACKAGES)
        .config("spark.jars.ivy", "/tmp/ivy")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryo.registrator", "org.apache.spark.HoodieSparkKryoRegistrar")
        .config("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000")
        .config("spark.hadoop.fs.s3a.access.key", "minioadmin")
        .config("spark.hadoop.fs.s3a.secret.key", "minioadmin123")
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .getOrCreate()
    )


def write_hudi(df, table, path, key, precombine, partition=None, mode="append"):
    """Upsert d'un DataFrame dans une table Hudi (Copy-on-Write)."""
    opts = {
        "hoodie.table.name": table,
        "hoodie.datasource.write.recordkey.field": key,
        "hoodie.datasource.write.precombine.field": precombine,
        "hoodie.datasource.write.operation": "upsert",
        "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
        "hoodie.upsert.shuffle.parallelism": "8",
        "hoodie.insert.shuffle.parallelism": "8",
    }
    if partition:
        opts["hoodie.datasource.write.partitionpath.field"] = partition
    else:
        opts["hoodie.datasource.write.partitionpath.field"] = ""
        opts["hoodie.datasource.write.keygenerator.class"] = \
            "org.apache.hudi.keygen.NonpartitionedKeyGenerator"
    df.write.format("hudi").options(**opts).mode(mode).save(path)
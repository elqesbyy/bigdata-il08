import sys
from pyspark.sql.functions import col, to_date
from common import get_spark, BRONZE_PATH, CHECKPOINT

continuous = "--continuous" in sys.argv
spark = get_spark("bronze_ingest")
spark.sparkContext.setLogLevel("WARN")

kafka_df = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "kafka:9092")
    .option("subscribe", "interactions")
    .option("startingOffsets", "earliest")
    .option("failOnDataLoss", "false")
    .option("maxOffsetsPerTrigger", 200000)
    .load()
)

raw = (
    kafka_df.select(
        col("key").cast("string").alias("kafka_key"),
        col("value").cast("string").alias("raw_value"),   # JSON brut
        col("topic"), col("partition"), col("offset"),
        col("timestamp").alias("kafka_ts"),
    )
    .withColumn("ingestion_date", to_date(col("kafka_ts")))
)

writer = (
    raw.writeStream.format("parquet")
    .option("path", BRONZE_PATH)
    .option("checkpointLocation", CHECKPOINT)
    .partitionBy("ingestion_date")
)
writer = writer.trigger(processingTime="10 seconds") if continuous else writer.trigger(availableNow=True)

q = writer.start()
q.awaitTermination()
print("Bronze OK")
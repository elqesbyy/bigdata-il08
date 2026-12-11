from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PKG = (
    "org.apache.hudi:hudi-spark3.5-bundle_2.12:0.15.0,"
    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,"
    "org.apache.hadoop:hadoop-aws:3.3.4,"
    "com.amazonaws:aws-java-sdk-bundle:1.12.262"
)


def spark_job(task_id, script, driver_memory=True):
    mem = "--driver-memory 2g " if driver_memory else ""
    cmd = (
        "docker exec spark /opt/spark/bin/spark-submit "
        f"{mem}--conf spark.jars.ivy=/tmp/ivy --packages {PKG} "
        f"/opt/lakehouse/{script}"
    )
    return BashOperator(task_id=task_id, bash_command=cmd)


with DAG(
    dag_id="daily_reco_pipeline",
    description="Kafka -> Bronze -> Silver -> Gold -> ALS/FPGrowth -> product names",
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["bigdata", "reco"],
) as dag:

    bronze = spark_job("bronze_ingest", "bronze_ingest.py", driver_memory=False)
    silver = spark_job("silver_hudi", "silver_hudi.py")
    check_silver = spark_job("check_silver", "check_all.py")
    gold = spark_job("gold_hudi", "gold_hudi.py")
    als = spark_job("als_reco", "als_reco.py")
    fpgrowth = spark_job("fpgrowth_rules", "fpgrowth_rules.py")
    check_final = spark_job("check_final", "check_all.py")
    names = spark_job("gold_product_names", "gold_product_names.py")

    bronze >> silver >> check_silver >> gold >> als >> fpgrowth >> check_final >> names

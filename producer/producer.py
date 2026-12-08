
import json
import sys
from pathlib import Path
from kafka import KafkaProducer

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.online_retail_reader import load_interactions


KAFKA_SERVER = "localhost:29092"
TOPIC_NAME = "interactions"
BATCH_SIZE = 10000


def create_producer():
    return KafkaProducer(
        bootstrap_servers=[KAFKA_SERVER],
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        key_serializer=lambda key: key.encode("utf-8"),
        acks="all",
        retries=5
    )


def send_interactions():
    print("Loading Online Retail II interactions...")

    interactions = load_interactions()

    print(f"\nTotal interactions to send: {len(interactions)}")

    producer = create_producer()
    sent_count = 0

    try:
        for interaction in interactions:

            producer.send(
                TOPIC_NAME,
                key=interaction["customer_id"],
                value=interaction
            )

            sent_count += 1

            if sent_count % BATCH_SIZE == 0:
                producer.flush()
                print(f"Sent {sent_count} interactions")

        producer.flush()

        print("\n========== KAFKA INGESTION SUMMARY ==========")
        print("Total interactions sent:", sent_count)
        print("Kafka topic:", TOPIC_NAME)
        print("Status: Completed successfully")

    finally:
        producer.close()


if __name__ == "__main__":
    send_interactions()

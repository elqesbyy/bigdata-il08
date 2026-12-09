
import pandas as pd
from pathlib import Path


# Project dataset path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"


def load_interactions():
    """Read and prepare Online Retail II purchase interactions."""

    sheets = [
        "Year 2009-2010",
        "Year 2010-2011"
    ]

    frames = []

    for sheet in sheets:
        df = pd.read_excel(DATASET_PATH, sheet_name=sheet)
        frames.append(df)

    # Combine both years
    df = pd.concat(frames, ignore_index=True)

    total_rows = len(df)

    # Exclude cancelled invoices
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df = df[~df["Invoice"].str.startswith("C")]

    # Keep valid purchase interactions
    df = df.dropna(
        subset=["Customer ID", "StockCode", "InvoiceDate"]
    )

    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ]

    # Convert rows into interaction records
    interactions = []

    for _, row in df.iterrows():
        interaction = {
            "customer_id": str(int(row["Customer ID"])),
            "invoice_id": str(row["Invoice"]).strip(),
            "description": str(row["Description"]).strip(),
            "product_id": str(row["StockCode"]).strip(),
            "event_type": "purchase",
            "quantity": int(row["Quantity"]),
            "price": float(row["Price"]),
            "timestamp": row["InvoiceDate"].isoformat()
        }

        interactions.append(interaction)

    print("========== INGESTION SUMMARY ==========")
    print("Original rows:", total_rows)
    print("Valid interactions:", len(interactions))
    print("Unique customers:", df["Customer ID"].nunique())
    print("Unique products:", df["StockCode"].nunique())

    return interactions


if __name__ == "__main__":
    records = load_interactions()

    print("\nFirst 3 interactions:")
    for record in records[:3]:
        print(record)

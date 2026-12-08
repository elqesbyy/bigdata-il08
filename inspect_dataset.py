
import pandas as pd

file_path = "data/raw/online_retail_II.xlsx"

# Read Excel sheet names
excel = pd.ExcelFile(file_path)

print("=== DATASET SHEETS ===")
print(excel.sheet_names)

# Inspect each sheet
for sheet in excel.sheet_names:
    print(f"\n=== SHEET: {sheet} ===")

    df = pd.read_excel(file_path, sheet_name=sheet, nrows=5)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.to_string(index=False))

    print("\nData types:")
    print(df.dtypes)

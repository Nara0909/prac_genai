import kagglehub
import shutil
import pandas as pd
import os
from pathlib import Path

# Ensure the raw data directory exists
raw_dir = Path(__file__).resolve().parent / "raw"
raw_dir.mkdir(exist_ok=True)

# Download FULL dataset folder
dataset_path = kagglehub.dataset_download("princehobby/supply-chain-shipment-dataset")

print("Dataset downloaded to:", dataset_path)

# KaggleHub returns a folder, not a file
dataset_path = Path(dataset_path)

# Find the CSV file inside the dataset folder
csv_files = list(dataset_path.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV file found inside downloaded Kaggle dataset.")

src_csv = csv_files[0]  # supply_chain_data.csv

# Copy CSV to raw directory
dest_csv = raw_dir / "supply-chain-shipment-dataset.csv"
shutil.copy(src_csv, dest_csv)

print("CSV copied to:", dest_csv)

# Load and test
df = pd.read_csv(dest_csv)
print("Rows:", len(df))
print(df.head())

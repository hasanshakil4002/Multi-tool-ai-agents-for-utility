import os
import re
import sqlite3
import sys

import pandas as pd


# 1. Where things live

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(PROJECT_ROOT, "db")
os.makedirs(DB_DIR, exist_ok=True)

# Each entry describes one dataset:
#   hf_name   -> the HuggingFace dataset repo id
#   db_file   -> the SQLite file we will create
#   table     -> the SQL table name inside that file
DATASETS = [
    {
        "hf_name": "Mahadih534/Institutional-Information-of-Bangladesh",
        "db_file": os.path.join(DB_DIR, "institutions.db"),
        "table": "institutions",
    },
    {
        "hf_name": "Mahadih534/all-bangladeshi-hospitals",
        "db_file": os.path.join(DB_DIR, "hospitals.db"),
        "table": "hospitals",
    },
    {
        "hf_name": "Mahadih534/Bangladeshi-Restaurant-Data",
        "db_file": os.path.join(DB_DIR, "restaurants.db"),
        "table": "restaurants",
    },
]


# 2. Helper functions

def clean_column_name(col: str) -> str:
    """Turn a messy CSV header into a clean, SQL-friendly column name.

    Example: "Hospital Name " -> "hospital_name"
             "Bed(s) Count"   -> "beds_count"
    """
    col = col.strip().lower()
    col = re.sub(r"[^\w]+", "_", col)   # replace anything that's not a word char with _
    col = re.sub(r"_+", "_", col)       # collapse multiple underscores
    col = col.strip("_")
    if not col:
        col = "column"
    return col


def load_dataset_as_dataframe(hf_name: str) -> pd.DataFrame:
    """Download a HuggingFace dataset and return it as a pandas DataFrame.

    Tries the `datasets` library first (handles CSV/parquet automatically).
    Falls back to reading the raw CSV directly if that fails.
    """
    try:
        from datasets import load_dataset

        print(f"  -> downloading '{hf_name}' with the datasets library ...")
        ds = load_dataset(hf_name)
        split_name = list(ds.keys())[0]          # usually "train"
        df = ds[split_name].to_pandas()
        return df
    except Exception as e:
        print(f"  -> datasets library failed ({e}), trying direct CSV download ...")
        csv_url = f"https://huggingface.co/datasets/{hf_name}/resolve/main/data.csv"
        df = pd.read_csv(csv_url)
        return df


def infer_sqlite_dtype(series: pd.Series) -> str:
    """Map a pandas dtype to a SQLite column type."""
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    return "TEXT"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and drop fully-empty columns/rows."""
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    df = df.dropna(axis=1, how="all")   # drop columns that are 100% empty
    df = df.dropna(axis=0, how="all")   # drop rows that are 100% empty
    df = df.drop_duplicates()
    return df


def save_to_sqlite(df: pd.DataFrame, db_file: str, table: str) -> None:
    """Write a cleaned DataFrame into a fresh SQLite database."""
    if os.path.exists(db_file):
        os.remove(db_file)

    conn = sqlite3.connect(db_file)
    try:
        dtype_map = {col: infer_sqlite_dtype(df[col]) for col in df.columns}
        df.to_sql(
            table,
            conn,
            index=False,
            if_exists="replace",
            dtype=dtype_map,
        )
        conn.commit()
    finally:
        conn.close()


# 3. Main

def main():
    print("Building SQLite databases from HuggingFace datasets...\n")

    for item in DATASETS:
        print(f"[{item['table']}] Processing '{item['hf_name']}'")
        try:
            df = load_dataset_as_dataframe(item["hf_name"])
            df = clean_dataframe(df)
            save_to_sqlite(df, item["db_file"], item["table"])
            print(f"  -> saved {len(df)} rows, {len(df.columns)} columns to "
                  f"{item['db_file']} (table: {item['table']})")
            print(f"  -> columns: {list(df.columns)}\n")
        except Exception as e:
            print(f"  !! FAILED to build {item['table']}: {e}\n", file=sys.stderr)

    print("Done. You can now run: python agent.py")


if __name__ == "__main__":
    main()

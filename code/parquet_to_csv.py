"""
parquet_to_csv.py
-----------------
Converts a parquet file to CSV. Output is saved in the same directory
as the source file with the same base name (extension changed to .csv).

Usage:
    python parquet_to_csv.py <parquet_path>

Example:
    python parquet_to_csv.py "C:/Users/vishb/WORK/Bhavcopy base/Indicator add Output/20260314_equity_with_indicators.parquet"
"""

import sys
import os
import pandas as pd


def parquet_to_csv(parquet_path: str) -> str:
    """
    Read a parquet file and write a CSV to the same directory.

    Parameters
    ----------
    parquet_path : str
        Full path to the source .parquet file.

    Returns
    -------
    str
        Full path of the written .csv file.
    """
    parquet_path = os.path.abspath(parquet_path)

    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f"File not found: {parquet_path}")

    # Build output path: same directory, same stem, .csv extension
    directory = os.path.dirname(parquet_path)
    stem      = os.path.splitext(os.path.basename(parquet_path))[0]
    csv_path  = os.path.join(directory, stem + ".csv")

    print(f"Reading : {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"  Rows: {len(df):,}  |  Columns: {len(df.columns)}")

    df.to_csv(csv_path, index=False)
    print(f"Saved   : {csv_path}")

    return csv_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python parquet_to_csv.py <path_to_parquet_file>")
        sys.exit(1)

    parquet_to_csv(sys.argv[1])

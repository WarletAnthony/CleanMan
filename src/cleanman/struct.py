import time

import pandas as pd


def struct(
    df: pd.DataFrame,
    drop_empty_cols: bool = True,
    drop_empty_rows: bool = True,
) -> pd.DataFrame:
    """
    Standardizes column names to clean snake_case (lowercase, no accents, underscores)
    and optionally removes 100% empty columns and rows.
    """
    start_time = time.perf_counter()

    df = df.copy()
    old_rows, old_nb_cols = df.shape

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    if drop_empty_cols:
        df = df.dropna(how="all", axis=1)
    if drop_empty_rows:
        df = df.dropna(how="all", axis=0)

    new_rows, new_nb_cols = df.shape

    print("\n📊 === Structure Audit ===")
    print(f"  - Columns : {old_nb_cols} → {new_nb_cols}")
    print(f"  - Rows    : {old_rows} → {new_rows}")
    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")
    return df

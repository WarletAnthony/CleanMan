import time

import pandas as pd


def struct(
    df: pd.DataFrame,
    drop_empty_cols: bool = True,
    drop_empty_rows: bool = True,
) -> pd.DataFrame:
    """
    Standardizes DataFrame structure in two steps:
    1. Converts all column headers into clean snake_case (lowercase, ASCII, underscores).
    2. Optionally drops columns and rows that are 100% empty (all NaN).
    """
    # Start a high-resolution timer to track execution speed
    start_time = time.perf_counter()

    # Work on an independent copy to prevent accidental in-place mutation
    df = df.copy()

    # Record initial dimensions (rows, columns) to compute the before/after delta
    old_rows, old_nb_cols = df.shape

    # ==========================================================================
    # 1. COLUMN HEADER NORMALIZATION (SNAKE_CASE)
    # ==========================================================================
    df.columns = (
        df.columns.astype(str)
        # Remove leading/trailing whitespace (e.g., " ID Client " -> "ID Client")
        .str.strip()
        # Convert all characters to lowercase
        .str.lower()
        # Decompose accented Unicode characters and strip diacritics (e.g., "résidence" -> "residence")
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        # Replace spaces and hyphens with standard SQL/Python underscores
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    # ==========================================================================
    # 2. REMOVAL OF COMPLETELY EMPTY STRUCTURES
    # ==========================================================================
    # Drop columns where every single cell is NaN (how="all", axis=1 targets columns)
    if drop_empty_cols:
        df = df.dropna(how="all", axis=1)

    # Drop rows where every single cell is NaN (how="all", axis=0 targets rows)
    if drop_empty_rows:
        df = df.dropna(how="all", axis=0)

    # ==========================================================================
    # 3. STRUCTURE AUDIT SUMMARY & TIMER
    # ==========================================================================
    new_rows, new_nb_cols = df.shape

    print("\n📊 === Structure Audit ===")
    print(f"  - Columns : {old_nb_cols} → {new_nb_cols}")
    print(f"  - Rows    : {old_rows} → {new_rows}")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

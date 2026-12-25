import time

import pandas as pd


def struct(
    df: pd.DataFrame,
    drop_empty_cols: bool = True,
    drop_empty_rows: bool = True,
) -> pd.DataFrame:
    """
    Standardizes DataFrame structure in three steps:
    1. Converts all column headers into clean snake_case (lowercase, ASCII, underscores).
    2. Deduplicates any colliding column names (e.g., 'Client ID' & 'Client-ID' -> 'client_id', 'client_id_1').
    3. Optionally drops columns and rows that are 100% empty (all NaN).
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
    # ==========================================================================
    # 1. COLUMN HEADER NORMALIZATION (SNAKE_CASE)
    # ==========================================================================
    cleaned_cols = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        # Replace any non-alphanumeric character (spaces, hyphens, slashes, symbols) with '_'
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        # Strip leading/trailing underscores
        .str.strip("_")
    )

    # Fallback to 'col_0', 'col_1', etc. if a header contained only symbols/spaces (e.g., "---", "€")
    df.columns = [
        col if len(col) > 0 else f"col_{idx}" for idx, col in enumerate(cleaned_cols)
    ]

    # ==========================================================================
    # 2. COLUMN HEADER DEDUPLICATION
    # ==========================================================================
    # Prevent duplicate column names if two raw headers normalized to the same string
    seen: dict[str, int] = {}
    unique_cols: list[str] = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            unique_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            unique_cols.append(c)
    df.columns = unique_cols

    # ==========================================================================
    # 3. REMOVAL OF COMPLETELY EMPTY STRUCTURES
    # ==========================================================================
    # Drop columns where every single cell is NaN (how="all", axis=1 targets columns)
    if drop_empty_cols:
        df = df.dropna(how="all", axis=1)

    # Drop rows where every single cell is NaN (how="all", axis=0 targets rows)
    if drop_empty_rows:
        df = df.dropna(how="all", axis=0)

    # ==========================================================================
    # 4. STRUCTURE AUDIT SUMMARY & TIMER
    # ==========================================================================
    new_rows, new_nb_cols = df.shape

    print("\n📊 === Structure Audit ===")
    print(f"  - Columns : {old_nb_cols} → {new_nb_cols}")
    print(f"  - Rows    : {old_rows} → {new_rows}")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

import time

import pandas as pd


def struct(
    df: pd.DataFrame,
    drop_empty_cols: bool = True,
    drop_empty_rows: bool = True,
) -> pd.DataFrame:
    """
    Standardizes DataFrame structure in four safe steps:
    1. Converts all column headers into clean ASCII snake_case (lowercase, underscores).
    2. Replaces symbol-only headers (e.g., '---', '€') with safe fallback names ('col_0', 'col_1').
    3. Deduplicates colliding headers even in cascading cases (e.g., ['a', 'A', 'a_1'] -> ['a', 'a_1', 'a_2']).
    4. Optionally drops columns and rows that are 100% empty (all NaN).
    """
    # Start a high-resolution timer to track execution speed
    start_time = time.perf_counter()

    # Work on an independent copy to prevent accidental in-place mutation of the caller's DataFrame
    df = df.copy()

    # Record initial dimensions (rows, columns) to compute the before/after delta in the summary
    old_rows, old_nb_cols = df.shape

    # ==========================================================================
    # 1. COLUMN HEADER NORMALIZATION (ASCII SNAKE_CASE)
    # ==========================================================================
    cleaned_cols = (
        df.columns.astype(str)
        # Trim leading and trailing whitespace (e.g., " ID Client " -> "ID Client")
        .str.strip()
        # Normalize to lowercase
        .str.lower()
        # Decompose accented Unicode characters and drop diacritics (e.g., "résidence" -> "residence")
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        # Replace any non-alphanumeric sequence (spaces, hyphens, slashes, symbols) with a single '_'
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        # Strip leading/trailing underscores left over from edge punctuation
        .str.strip("_")
    )

    # Fallback to 'col_0', 'col_1', etc. if a raw header contained only symbols/spaces (e.g., "---", "€")
    df.columns = [
        col if len(col) > 0 else f"col_{idx}" for idx, col in enumerate(cleaned_cols)
    ]

    # ==========================================================================
    # 2. CASCADING COLUMN HEADER DEDUPLICATION
    # ==========================================================================
    # Track every assigned name in a `set` so cascading collisions like ["a", "A", "a_1"]
    # resolve cleanly to ["a", "a_1", "a_2"] without ever producing duplicate column names.
    used: set[str] = set()
    unique_cols: list[str] = []
    for c in df.columns:
        name, i = c, 0
        while name in used:
            i += 1
            name = f"{c}_{i}"
        used.add(name)
        unique_cols.append(name)
    df.columns = unique_cols

    # ==========================================================================
    # 3. REMOVAL OF COMPLETELY EMPTY STRUCTURES
    # ==========================================================================
    # Drop columns where 100% of cells are NaN (axis=1 targets columns)
    if drop_empty_cols:
        df = df.dropna(how="all", axis=1)

    # Drop rows where 100% of cells are NaN (axis=0 targets rows)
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

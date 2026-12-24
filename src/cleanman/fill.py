import time

import pandas as pd


def fill(
    df: pd.DataFrame,
    cols: str | list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """
    Automatically imputes missing values (NaN) across selected DataFrame columns:
    - Numeric columns: filled with the column median (robust against extreme outliers).
    - String / Categorical columns: filled with the mode (most frequent category).
    - Datetime columns and 100% empty columns are safely skipped to avoid fabricating dates or crashing.
    """
    # Start a high-resolution timer to track imputation speed
    start_time = time.perf_counter()

    # Work on an independent copy to prevent accidental mutation of the original DataFrame
    df = df.copy()

    # Initialize an empty exclusion list if none was provided
    if exclude is None:
        exclude = []

    # ==========================================================================
    # 1. RESOLVE TARGET COLUMNS TO IMPUTE
    # ==========================================================================
    if cols is None:
        # Default behavior: target every column in the DataFrame except those in `exclude`
        target_cols = [c for c in df.columns if c not in exclude]
    elif isinstance(cols, str):
        # Allow passing a single column name as a plain string (e.g., cols="price")
        target_cols = [cols]
    else:
        # Filter a user-supplied list of columns against `exclude`
        target_cols = [c for c in cols if c not in exclude]

    # Store tuples of (column_name, filled_count, method_used, fill_value) for the final report
    filled_summary = []

    # ==========================================================================
    # 2. IMPUTE MISSING VALUES BY DATA TYPE
    # ==========================================================================
    for col in target_cols:
        # Guard against typos if a requested column does not exist in the DataFrame
        if col not in df.columns:
            continue

        nb_na = int(df[col].isna().sum())

        # Skip columns with zero missing values OR columns that are 100% empty (cannot compute median/mode)
        if nb_na == 0 or nb_na == len(df):
            continue

        # Case A: Numeric columns -> Fill with median (less sensitive to outliers than mean)
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_val = df[col].median()
            df[col] = df[col].fillna(fill_val)
            filled_summary.append((col, nb_na, "median", fill_val))

        # Case B: String or Categorical columns -> Fill with mode (most frequent value)
        elif pd.api.types.is_string_dtype(df[col]) or isinstance(
            df[col].dtype, pd.CategoricalDtype
        ):
            modes = df[col].mode()
            # Ensure at least one valid mode exists before accessing index 0
            if len(modes) > 0:
                fill_val = modes.iloc[0]
                df[col] = df[col].fillna(fill_val)
                filled_summary.append((col, nb_na, "mode", fill_val))

    # ==========================================================================
    # 3. IMPUTATION SUMMARY & TIMER
    # ==========================================================================
    print("\n🩹 === Missing Values Imputation Summary ===")
    if len(filled_summary) == 0:
        print("  ✅ No missing values filled.")
    else:
        for col, count, method, val in filled_summary:
            print(f"  • {col:<25} : {count} NaN filled with {method} ({val})")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

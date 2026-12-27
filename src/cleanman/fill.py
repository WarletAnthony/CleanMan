import re
import time

import pandas as pd


def fill(
    df: pd.DataFrame,
    cols: str | list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """
    Automatically imputes missing values (NaN) across selected DataFrame columns:
    - Numeric columns: filled with the column median (safely upcasting nullable Int64 to Float64 if needed).
    - Boolean, String, Object, and Categorical columns: filled with the mode (most frequent category).
    - Datetime columns and 100% empty columns are safely skipped to avoid fabricating dates or crashing.
    """
    # Start a high-resolution timer to track imputation speed
    start_time = time.perf_counter()

    # Work on an independent copy to prevent accidental mutation of the caller's DataFrame
    df = df.copy()

    # Initialize an empty exclusion list if none was provided
    if exclude is None:
        exclude = []

    # Work by position so that duplicate column names cannot crash the loop
    names = list(df.columns)
    df.columns = range(len(names))

    # 1. RESOLVE TARGET COLUMNS (always respecting `exclude`, even when `cols` is a single string)
    if cols is None:
        raw_targets = list(names)
    elif isinstance(cols, str):
        raw_targets = [cols]
    else:
        raw_targets = list(cols)
    target_cols = [
        i for i, n in enumerate(names) if n in raw_targets and n not in exclude
    ]

    filled_summary = []

    # 2. IMPUTE MISSING VALUES BY DATA TYPE
    for col in target_cols:
        nb_na = int(df[col].isna().sum())
        if nb_na == 0 or nb_na == len(df):
            continue

        # Skip identifier-like integer/float-promoted columns (e.g., [1, 2, NaN, 4])
        # since imputing a median on a customer_id or order_id makes no sense.
        non_null = df[col].dropna()
        if (
            pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and (non_null % 1 == 0).all()
            and re.search(
                r"(^|_)(id|sku|code|key|ref|ean)s?(_|$)", str(names[col]).lower()
            )
        ):
            continue

        # Case A: True numeric columns (excluding booleans) -> Fill with median
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(
            df[col]
        ):
            fill_val = df[col].median()
            # Upcast nullable integer columns (e.g., Int64) to Float64 when the median is non-integer (e.g., 1.5)
            # to prevent pandas from raising `TypeError: Invalid value for dtype 'Int64'`.
            if pd.api.types.is_integer_dtype(df[col]) and fill_val % 1 != 0:
                df[col] = df[col].astype("Float64")
            df[col] = df[col].fillna(fill_val)
            filled_summary.append((names[col], nb_na, "median", fill_val))

        # Case B: Boolean, String, Object, or Categorical columns -> Fill with mode (most frequent value)
        elif (
            pd.api.types.is_bool_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or df[col].dtype == object
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            modes = df[col].mode()
            if len(modes) > 0:
                fill_val = modes.iloc[0]
                df[col] = df[col].fillna(fill_val)
                filled_summary.append((names[col], nb_na, "mode", fill_val))

    df.columns = names

    # ==========================================================================
    # 3. IMPUTATION SUMMARY & TIMER
    # ==========================================================================
    print("\n🩹 === Missing Values Imputation Summary ===")
    if len(filled_summary) == 0:
        print("  ✅ No missing values filled.")
    else:
        for col, count, method, val in filled_summary:
            print(f"  • {col!s:<25} : {count} NaN filled with {method} ({val})")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

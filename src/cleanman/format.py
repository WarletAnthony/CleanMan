import time

import numpy as np
import pandas as pd


def format(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """
    Automatically detects string columns that actually store numeric values
    (including currencies like '12,50 €' or '$1,250.00') or dates, and converts
    them to proper numeric (int64/float64) or datetime64 types.

    Safely preserves:
    - Columns explicitly listed in `exclude`
    - Mixed alphanumeric identifier columns (e.g., SKUs like '15298' + 'gift-card-25')
    - Identifiers with leading zeros (e.g., '001', postal codes '06000')
    - Local and international phone numbers (e.g., '0612345678', '+33612345678')
    """
    # Start a high-resolution timer to measure total execution time
    start_time = time.perf_counter()

    # Initialize an empty exclusion list if the user did not specify any columns to skip
    if exclude is None:
        exclude = []

    # Work on an independent copy to avoid mutating the user's original DataFrame
    df = df.copy()
    # Keep track of (column_name, old_dtype, new_dtype) for the closing summary report
    converted = []

    for col in df.columns:
        # ======================================================================
        # 1. SKIP EXCLUDED, NON-STRING, OR COMPLETELY EMPTY COLUMNS
        # ======================================================================
        if (
            col in exclude
            or not pd.api.types.is_string_dtype(df[col])
            or df[col].isna().all()
        ):
            continue

        old_dtype = str(df[col].dtype)
        # Count non-null values before attempting any conversion
        nb_valid = df[col].notna().sum()

        # ======================================================================
        # 2. PROTECT IDENTIFIERS WITH LEADING ZEROS & PHONE NUMBERS
        # ======================================================================
        # Regex explanation:
        # - ^0[\d\s]+$       : matches strings starting with '0' followed by digits/spaces
        #                      (e.g., postal codes "06000", IDs "00142", local phones "06 12...")
        # - ^\+\d{6,}[\d\s]*$: matches international phone numbers starting with '+' and at least
        #                      6 digits (e.g., "+33612345678"), while allowing short signed numbers ("+12.5")
        is_identifier_or_phone = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.match(r"^(0[\d\s]+|\+\d{6,}[\d\s]*)$")
            .any()
        )
        if is_identifier_or_phone:
            continue

        # ======================================================================
        # 3. PRE-CLEAN CURRENCIES, SEPARATORS & EXPLICIT SENTINEL TOKENS
        # ======================================================================
        # Strip currency symbols (€, $, £, ¥), standard spaces, Excel non-breaking spaces (\xa0),
        # and common Windows-1252 encoding artifacts (â‚¬, Â£) from non-null entries.
        cleaned_num = (
            df[col]
            .dropna()
            .astype(str)
            .str.replace(r"[€$£¥\s\xa0]|â‚¬|Â£", "", regex=True)
        )

        # Distinguish European decimal commas ("12,50") from US thousand commas ("1,250.00"):
        # If no dot exists anywhere in the column, treat commas as decimal points.
        # If dots are already present, treat commas as thousand separators and strip them.
        has_dot = cleaned_num.str.contains(r"\.", regex=True).any()
        if not has_dot:
            cleaned_num = cleaned_num.str.replace(",", ".", regex=False)
        else:
            cleaned_num = cleaned_num.str.replace(",", "", regex=False)

        # Explicitly map known placeholder/error tokens to pd.NA BEFORE numeric parsing.
        # Why? Because real alphanumeric IDs (like 'GIFT-999') are NOT in this set,
        # so they will fail numeric parsing and protect the entire column from turning into float64!
        sentinels = {"error", "unknown", "n/a", "na", "none", "null", "nan", "-", "?"}
        is_sentinel = cleaned_num.str.lower().isin(sentinels)
        cleaned_num = cleaned_num.where(~is_sentinel, np.nan)

        # Re-align cleaned strings onto a copy of the original Series to preserve NaN positions
        full_cleaned = df[col].copy()
        full_cleaned.loc[cleaned_num.index] = cleaned_num

        # ======================================================================
        # 4. NUMERIC TYPE INFERENCE (100% VALID NON-SENTINEL THRESHOLD)
        # ======================================================================
        num_test = pd.to_numeric(full_cleaned, errors="coerce")
        # Calculate how many non-null, non-sentinel entries existed originally
        non_sentinel_valid = nb_valid - int(is_sentinel.sum())

        # Require 100% of non-sentinel entries to parse cleanly as numbers.
        # This guarantees hybrid SKU columns (e.g., 99% numbers + 1% text codes) stay strings.
        if non_sentinel_valid > 0 and num_test.notna().sum() == non_sentinel_valid:
            df[col] = num_test
            converted.append((col, old_dtype, str(df[col].dtype)))
            continue

        # ======================================================================
        # 5. DATETIME TYPE INFERENCE (ISO YYYY-MM-DD + EUROPEAN DD/MM/YYYY)
        # ======================================================================
        # Rewrite European DD/MM/YYYY (or DD-MM-YYYY) dates to unambiguous ISO YYYY-MM-DD
        # while preserving any trailing time component (e.g., "03/04/2026 09:15:00" -> "2026-04-03 09:15:00").
        s_dates = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"^(\d{2})[/-](\d{2})[/-](\d{4})", r"\3-\2-\1", regex=True)
        )
        date_test = pd.to_datetime(s_dates, errors="coerce", format="mixed")

        # Require at least 80% of non-sentinel valid entries to parse cleanly as dates
        if (
            non_sentinel_valid > 0
            and (date_test.notna().sum() / non_sentinel_valid) >= 0.8
        ):
            df[col] = date_test
            converted.append((col, old_dtype, str(df[col].dtype)))

    # ==========================================================================
    # 6. FORMAT CONVERSION SUMMARY & TIMER
    # ==========================================================================
    print("\n🔄 === Format Conversion Summary ===")
    if len(converted) == 0:
        print("  ✅ All column formats are already consistent.")
    else:
        for col, old_t, new_t in converted:
            print(f"  • {col:<25} : {old_t} --> {new_t}")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

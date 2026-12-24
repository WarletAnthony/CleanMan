import time

import pandas as pd


def format(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """
    Automatically detects string columns that actually store numeric values
    (including currencies like '12,50 €' or '$1,250.00') or dates, and converts
    them to proper numeric (int64/float64) or datetime64 types.

    Safely preserves:
    - Columns explicitly listed in `exclude`
    - Identifiers with leading zeros (e.g., '001', postal codes '06000')
    - Local and international phone numbers (e.g., '0612345678', '+33612345678')
    """
    # Start a high-resolution timer to track execution speed
    start_time = time.perf_counter()

    # Initialize an empty exclusion list if none was provided
    if exclude is None:
        exclude = []

    # Work on an independent copy to avoid mutating the user's original DataFrame
    df = df.copy()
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
        nb_valid = df[col].notna().sum()

        # ======================================================================
        # 2. PROTECT IDENTIFIERS WITH LEADING ZEROS & PHONE NUMBERS
        # ======================================================================
        # If any non-null value starts with '0' followed by digits (e.g., "001", "06000")
        # or starts with '+' (e.g., "+33..."), skip conversion so leading zeros/+ are never lost.
        is_identifier_or_phone = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.match(r"^(0[\d\s]+|\+[\d\s]+)$")
            .any()
        )
        if is_identifier_or_phone:
            continue

        # ======================================================================
        # 3. PRE-CLEAN CURRENCY SYMBOLS, THOUSAND SEPARATORS & DECIMAL COMMAS
        # ======================================================================
        # Strip common currency symbols (€, $, £, ¥), whitespace, non-breaking spaces (\xa0),
        # and common Windows-1252 mojibake artifacts (â‚¬, Â£) from non-null entries.
        cleaned_num = (
            df[col]
            .dropna()
            .astype(str)
            .str.replace(r"[€$£¥\s\xa0]|â‚¬|Â£", "", regex=True)
        )

        # Distinguish European decimal commas ("12,50") from US thousand commas ("1,250.00")
        has_dot = cleaned_num.str.contains(r"\.", regex=True).any()
        if not has_dot:
            # No dot present -> treat commas as decimal points ("1250,50" -> "1250.50")
            cleaned_num = cleaned_num.str.replace(",", ".", regex=False)
        else:
            # Dot already present -> treat commas as thousand separators ("1,250.00" -> "1250.00")
            cleaned_num = cleaned_num.str.replace(",", "", regex=False)

        # Re-align cleaned strings onto a copy of the original column to preserve NaN positions
        full_cleaned = df[col].copy()
        full_cleaned.loc[cleaned_num.index] = cleaned_num

        # ======================================================================
        # 4. NUMERIC TYPE INFERENCE (>= 80% VALID THRESHOLD)
        # ======================================================================
        # Coerce invalid sentinel tokens (e.g., "ERROR", "N/A") to NaN during numeric parsing
        num_test = pd.to_numeric(full_cleaned, errors="coerce")
        if (num_test.notna().sum() / nb_valid) >= 0.8:
            df[col] = num_test
            converted.append((col, old_dtype, str(df[col].dtype)))
            continue

        # ======================================================================
        # 5. DATETIME TYPE INFERENCE (>= 80% VALID THRESHOLD)
        # ======================================================================
        # Parse mixed date formats (both ISO "2026-12-27" and European "25/12/2026" via dayfirst=True)
        date_test = pd.to_datetime(
            df[col], errors="coerce", format="mixed", dayfirst=True
        )
        if (date_test.notna().sum() / nb_valid) >= 0.8:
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

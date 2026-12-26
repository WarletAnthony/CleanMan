import time

import pandas as pd


def scan(
    df: pd.DataFrame, iqr_factor: float = 1.5, exclude: list[str] | None = None
) -> None:
    """
    Prints a readable, console-friendly audit of a pandas DataFrame:
    - Dimensions (rows x columns)
    - Column data types, summary statistics (numeric, excluding booleans), or sample values
    - Exact duplicate rows
    - Missing values (NaN), including 100% empty columns and rows
    - Statistical outliers using the Interquartile Range (IQR) method
    """
    # Start a high-resolution timer to measure total audit execution time
    start_time = time.perf_counter()

    # Initialize an empty exclusion list if the user did not specify any columns to skip
    if exclude is None:
        exclude = []

    # Display a temporary loading message, then overwrite it cleanly using ANSI escape codes
    # (\r returns to the start of the line, \033[K clears the line)
    print("\n⏳ Scanning DataFrame...", end="", flush=True)
    print("\r\033[K" + "=" * 50)
    print("🧼 DATA FRAME SCAN".center(50))
    print("=" * 50 + "\n")

    # Display overall table dimensions (row count x column count)
    print(f"📐 Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print()

    # ==========================================================================
    # 1. COLUMNS, DATA TYPES & QUICK SUMMARY
    # ==========================================================================
    print("📋 === Columns & Types ===".center(45))
    print()

    # Iterate through each column and its inferred pandas data type
    for col, dtype in df.dtypes.items():
        # Filter out missing values to safely extract a representative sample value
        non_null = df[col].dropna()
        example = non_null.iloc[0] if len(non_null) > 0 else "Empty"

        # For non-empty true numeric columns (excluding booleans, which pandas treats as 0/1 numbers),
        # compute key distribution metrics and format them cleanly without scientific notation (e.g., 101 instead of 1e+02)
        if (
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and len(non_null) > 0
        ):
            c_min = non_null.min()
            c_med = non_null.median()
            c_mean = non_null.mean()
            c_max = non_null.max()
            print(
                f"  • {col:<25} : {dtype!s:<10} | min={round(float(c_min), 2):.15g}, med={round(float(c_med), 2):.15g}, mean={round(float(c_mean), 2):.15g}, max={round(float(c_max), 2):.15g}"
            )

        # For categorical columns, show the cardinality (unique categories) alongside a sample
        elif str(dtype) == "category":
            nb_unique = df[col].nunique()
            print(
                f"  • {col:<25} : {dtype!s:<10}, {nb_unique} unique values (e.g., {example})"
            )

        # For all other types (strings, booleans, datetimes), display the dtype and first non-null value
        else:
            print(f"  • {col:<25} : {dtype!s:<10} (e.g., {example})")

    print()
    print()

    # ==========================================================================
    # 2. EXACT DUPLICATE ROWS DETECTION
    # ==========================================================================
    print("👯 === Exact Duplicates ===".center(45))
    print()

    # Identify rows that are exact copies of an earlier row (keep="first" marks subsequent copies as True)
    duplicates = df[df.duplicated(keep="first")]
    nb_dup = len(duplicates)

    if nb_dup == 0:
        print(" ✅ No exact duplicates found.\n")
    else:
        print(f" ⚠️ {nb_dup} exact duplicate row(s) found:\n")
        # Preview up to 5 duplicate rows (showing only the first 4 columns to keep console output tidy)
        for idx, row in duplicates.head(5).iterrows():
            preview = ", ".join([f"{k}={v}" for k, v in list(row.items())[:4]])
            print(f"    • Row {idx:<5} : {preview} ...")
        if nb_dup > 5:
            print(f"    ... and {nb_dup - 5} more duplicate row(s).")
        print()

    # ==========================================================================
    # 3. MISSING VALUES (NaN) & COMPLETELY EMPTY STRUCTURES
    # ==========================================================================
    print("🕳️ === Missing Values (NaN) ===".center(45))
    print()

    # Detect columns where 100% of values are NaN (axis=0 default)
    empty_cols = df.columns[df.isna().all()].tolist()
    # Detect rows where 100% of values are NaN (axis=1 checks across columns)
    empty_rows = int(df.isna().all(axis=1).sum())

    if len(empty_cols) > 0:
        print(f" 🚨 {len(empty_cols)} completely empty column(s) : {empty_cols}")
    if empty_rows > 0:
        print(f" 🚨 {empty_rows} completely empty row(s) detected")
    if len(empty_cols) > 0 or empty_rows > 0:
        print()

    # Count missing values per column and keep only columns with at least one NaN
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print(" ✅ No missing values found.\n")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"  ⚠️ {col:<25} : {count} missing ({pct:.1f}%)")
        print()

    # ==========================================================================
    # 4. STATISTICAL OUTLIER DETECTION (IQR METHOD)
    # ==========================================================================
    # Select true numeric columns (excluding booleans and user-excluded columns like IDs)
    num_cols = [
        col
        for col in df.select_dtypes(include=["number"]).columns
        if col not in exclude and not pd.api.types.is_bool_dtype(df[col])
    ]
    print(f"📈 === Outlier Detection (IQR, {iqr_factor}x) ===".center(45))
    print()

    # Exit early if there are no numeric columns left to analyze
    if len(num_cols) == 0:
        print("  No numeric columns found.")
        elapsed = time.perf_counter() - start_time
        print(f"\n⏱️ Done in {elapsed:.2f}s")
        print("-" * 40 + "\n")
        return

    no_outliers = True
    for col in num_cols:
        # Compute the 25th percentile (Q1), 75th percentile (Q3), and Interquartile Range (IQR)
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        # Define lower and upper fences (standard Tukey rule uses 1.5 * IQR)
        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr

        # Filter values falling strictly outside the acceptable fences
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

        if len(outliers) > 0:
            no_outliers = False
            examples = outliers.head(5).tolist()
            suffix = "..." if len(outliers) > 5 else ""
            print(f"  ⚠️ {col:<25} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print(" ✅ No outliers detected.")

    # Compute total execution time and print the closing footer
    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

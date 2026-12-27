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
    Safe even when the DataFrame contains duplicate column names.
    """
    start_time = time.perf_counter()
    if exclude is None:
        exclude = []

    print("\n⏳ Scanning DataFrame...", end="", flush=True)
    print("\r\033[K" + "=" * 50)
    print("🧼 DATA FRAME SCAN".center(50))
    print("=" * 50 + "\n")

    print(f"📐 Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n")

    # 1. COLUMNS & TYPES (iterated by position via iloc to handle duplicate column names)
    print("📋 === Columns & Types ===".center(45) + "\n")
    for idx_col in range(df.shape[1]):
        col = df.columns[idx_col]
        s = df.iloc[:, idx_col]
        dtype = s.dtype
        non_null = s.dropna()
        example = non_null.iloc[0] if len(non_null) > 0 else "Empty"

        if (
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and len(non_null) > 0
        ):
            c_min, c_med, c_mean, c_max = (
                non_null.min(),
                non_null.median(),
                non_null.mean(),
                non_null.max(),
            )
            print(
                f"  • {col:<25} : {dtype!s:<10} | min={round(float(c_min), 2):.15g}, med={round(float(c_med), 2):.15g}, mean={round(float(c_mean), 2):.15g}, max={round(float(c_max), 2):.15g}"
            )
        elif str(dtype) == "category":
            nb_unique = s.nunique()
            print(
                f"  • {col:<25} : {dtype!s:<10}, {nb_unique} unique values (e.g., {example})"
            )
        else:
            print(f"  • {col:<25} : {dtype!s:<10} (e.g., {example})")

    print("\n")

    # 2. EXACT DUPLICATE ROWS (showing exact matching index pairs like "Rows 234 & 238")
    print("👯 === Exact Duplicates ===".center(45) + "\n")
    dup_mask = df.duplicated(keep="first")
    nb_dup = int(dup_mask.sum())
    if nb_dup == 0:
        print(" ✅ No exact duplicates found.\n")
    else:
        print(f" ⚠️ {nb_dup} exact duplicate row(s) found:\n")
        # Group all identical rows together (NaN-safe) to display matching index pairs
        dup_groups = df[df.duplicated(keep=False)].groupby(
            list(range(df.shape[1])), dropna=False, sort=False
        )
        # Handle duplicate column names safely when grouping by position
        temp = df.copy()
        temp.columns = range(temp.shape[1])
        shown = 0
        for _, grp in temp[temp.duplicated(keep=False)].groupby(
            list(range(temp.shape[1])), dropna=False, sort=False
        ):
            if shown >= 5:
                break
            idxs = grp.index.tolist()
            first_idx = idxs[0]
            preview = ", ".join(
                [
                    f"{df.columns[j]}={grp.iloc[0, j]}"
                    for j in range(min(4, temp.shape[1]))
                ]
            )
            for dup_idx in idxs[1:]:
                if shown >= 5:
                    break
                print(
                    f"    • Rows {first_idx} & {dup_idx} are 100% identical : {preview} ..."
                )
                shown += 1
        if nb_dup > 5:
            print(f"    ... and {nb_dup - 5} more duplicate row(s).")
        print()

    # 3. MISSING VALUES (NaN) & EMPTY STRUCTURES
    print("🕳️ === Missing Values (NaN) ===".center(45) + "\n")
    empty_cols = [
        df.columns[j] for j in range(df.shape[1]) if df.iloc[:, j].isna().all()
    ]
    empty_rows = int(df.isna().all(axis=1).sum())

    if len(empty_cols) > 0:
        print(f" 🚨 {len(empty_cols)} completely empty column(s) : {empty_cols}")
    if empty_rows > 0:
        print(f" 🚨 {empty_rows} completely empty row(s) detected")
    if len(empty_cols) > 0 or empty_rows > 0:
        print()

    has_missing = False
    for idx_col in range(df.shape[1]):
        s = df.iloc[:, idx_col]
        count = int(s.isna().sum())
        if count > 0:
            has_missing = True
            pct = (count / len(df)) * 100
            print(f"  ⚠️ {df.columns[idx_col]:<25} : {count} missing ({pct:.1f}%)")
    if not has_missing:
        print(" ✅ No missing values found.")
    print()

    # 4. STATISTICAL OUTLIER DETECTION (IQR METHOD via iloc)
    num_indices = [
        j
        for j in range(df.shape[1])
        if df.columns[j] not in exclude
        and pd.api.types.is_numeric_dtype(df.iloc[:, j].dtype)
        and not pd.api.types.is_bool_dtype(df.iloc[:, j].dtype)
    ]
    print(f"📈 === Outlier Detection (IQR, {iqr_factor}x) ===".center(45) + "\n")

    if len(num_indices) == 0:
        print("  No numeric columns found.")
        print(f"\n⏱️ Done in {time.perf_counter() - start_time:.2f}s")
        print("-" * 40 + "\n")
        return

    no_outliers = True
    for j in num_indices:
        col = df.columns[j]
        s = df.iloc[:, j]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr
        outliers = s[(s < lower_bound) | (s > upper_bound)]

        if len(outliers) > 0:
            no_outliers = False
            examples = outliers.head(5).tolist()
            suffix = "..." if len(outliers) > 5 else ""
            print(f"  ⚠️ {col:<25} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print(" ✅ No outliers detected.")

    print(f"\n⏱️ Done in {time.perf_counter() - start_time:.2f}s")
    print("-" * 40 + "\n")

import pandas as pd


def scan(
    df: pd.DataFrame, iqr_factor: float = 1.5, exclude: list[str] | None = None
) -> None:
    """
    Prints a readable audit of the DataFrame: preview, dimensions, exact duplicates,
    missing values (NaN), and outlier detection (IQR method).
    """
    if exclude is None:
        exclude = []

    print("\n⏳ Scanning DataFrame...", end="", flush=True)

    print("\r\033[K" + "=" * 50)
    print("🧼 DATA FRAME SCAN".center(50))
    print("=" * 50 + "\n")

    print(f"📐 Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print()
    print("📋 === Columns & Types ===".center(45))
    print()
    for col, dtype in df.dtypes.items():
        non_null = df[col].dropna()
        example = non_null.iloc[0] if len(non_null) > 0 else "Empty"
        if str(dtype) == "category":
            nb_unique = df[col].nunique()
            print(
                f"  • {col:<25} : {dtype!s:<10}, {nb_unique} unique values (e.g., {example})"
            )
        else:
            print(f"  • {col:<25} : {dtype!s:<10} (e.g., {example})")
    print()
    print()

    # 1. Exact duplicates
    print("👯 === Exact Duplicates ===".center(45))
    print()
    duplicates = df[df.duplicated]
    nb_dup = len(duplicates)

    if nb_dup == 0:
        print(" ✅ No exact duplicates found.\n")
    else:
        print(f" ⚠️ {nb_dup} exact duplicate row(s) found:\n")
        for idx, row in duplicates.head(5).iterrows():
            preview = ", ".join([f"{k}={v}" for k, v in list(row.items())[:4]])
            print(f"    • Row {idx:<5} : {preview} ...")
        if nb_dup > 5:
            print(f"    ... and {nb_dup - 5} more duplicate row(s).")
        print()

    # 2. Missing values (NaN)
    print("🕳️ === Missing Values (NaN) ===".center(45))
    print()
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print(" ✅ No missing values found.\n")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"  ⚠️ {col:<25} : {count} missing ({pct:.1f}%)")
        print()

    # 3. Outlier detection
    num_cols = [
        col
        for col in df.select_dtypes(include=["number"]).columns
        if col not in exclude
    ]
    print(f"📈 === Outlier Detection (IQR, {iqr_factor}x) ===".center(45))
    print()

    if len(num_cols) == 0:
        print("  No numeric columns found.")
        print("\n" + "-" * 40 + "\n")
        return

    no_outliers = True
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

        if len(outliers) > 0:
            no_outliers = False
            examples = outliers.head(5).tolist()
            suffix = "..." if len(outliers) > 5 else ""
            print(f"  ⚠️ {col:<25} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print(" ✅ No outliers detected.")

    print("\n" + "-" * 40 + "\n")

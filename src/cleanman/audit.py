def scan(df, iqr_factor=1.5):
    """
    Prints a spaced and readable audit of the DataFrame: dimensions, exact duplicates,
    missing values (NaN) per column, and outlier detection (IQR method).
    """
    print("\n========================================")
    print("         DATA FRAME SCAN          ")
    print("========================================\n")

    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Exact duplicates: {df.duplicated().sum()}\n")

    # 1. Missing values (NaN)
    print("--- Missing Values (NaN) ---")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print("  No missing values found.\n")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"  • {col:<15} : {count} missing ({pct:.1f}%)")
        print()

    # 2. Outlier detection
    num_cols = df.select_dtypes(include=["number"]).columns
    print(f"--- Outlier Detection (IQR Method, {iqr_factor}x) ---")

    if len(num_cols) == 0:
        print("  No numeric columns found.\n")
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
            print(f"  • {col:<15} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print("  No outliers detected.")

    print("\n" + "-" * 40 + "\n")

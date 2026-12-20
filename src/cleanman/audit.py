def quick(df):
    """
    Prints a quick audit of the DataFrame: dimensions, exact duplicates,
    missing values (NaN) per column, and outlier detection (IQR method).
    """
    print("=== QUICK DATAFRAME AUDIT ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    # 1. Exact duplicates
    nb_duplicates = df.duplicated().sum()
    print(f"Exact duplicates: {nb_duplicates}\n")

    # 2. Missing values (NaN) per column
    print("--- Missing Values (NaN) ---")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print("No missing values found.\n")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"Column '{col}': {count} missing ({pct:.1f}%)")
        print()

    # 3. Outlier detection on numeric columns
    num_cols = df.select_dtypes(include=["number"]).columns

    if len(num_cols) == 0:
        print("No numeric columns found for outlier detection.")
        return

    print("--- Outlier Detection (IQR Method) ---")
    no_outliers = True

    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

        if len(outliers) > 0:
            no_outliers = False
            print(
                f"Column '{col}': {len(outliers)} outlier(s) -> Values: {outliers.tolist()}"
            )

    if no_outliers:
        print("No outliers detected across numeric columns.")

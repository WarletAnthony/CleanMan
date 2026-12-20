import pandas as pd


def scan(
    df: pd.DataFrame, iqr_factor: float = 1.5, exclude: list[str] | None = None
) -> None:
    """
    Prints a spaced and readable audit of the DataFrame: dimensions, exact duplicates,
    missing values (NaN) per column, and outlier detection (IQR method).
    """
    if exclude is None:
        exclude = []

    print("\n========================================")
    print("            DATA FRAME SCAN             ")
    print("========================================\n")

    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    # 1. Exact duplicates
    print("--- Exact Duplicates ---")
    duplicates = df[df.duplicated(keep="first")]
    nb_dup = len(duplicates)

    if nb_dup == 0:
        print("  No exact duplicates found.\n")
    else:
        print(f"  {nb_dup} exact duplicate row(s) found:\n")
        for idx, row in duplicates.head(5).iterrows():
            # Afficher un aperçu condensé des 4 premières colonnes de la ligne
            preview = ", ".join([f"{k}={v}" for k, v in list(row.items())[:4]])
            print(f"    • Row {idx:<5} : {preview} ...")
        if nb_dup > 5:
            print(f"    ... and {nb_dup - 5} more duplicate row(s).")
        print()

    # 2. Missing values (NaN)
    print("--- Missing Values (NaN) ---")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print("  No missing values found.\n")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"  • {col:<25} : {count} missing ({pct:.1f}%)")
        print()

    # 3. Outlier detection
    num_cols = [
        col
        for col in df.select_dtypes(include=["number"]).columns
        if col not in exclude
    ]
    print(f"--- Outlier Detection (IQR Method, {iqr_factor}x) ---")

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
            print(f"  • {col:<25} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print("  No outliers detected.")

    print("\n" + "-" * 40 + "\n")

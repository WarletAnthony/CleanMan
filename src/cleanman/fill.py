import time

import pandas as pd


def fill(
    df: pd.DataFrame,
    cols: str | list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """
    Fills missing values (NaN) automatically:
    - Numeric columns: filled with the median.
    - Text / Categorical columns: filled with the mode (most frequent value).
    - Datetime columns & 100% empty columns are safely skipped.
    """
    start_time = time.perf_counter()
    df = df.copy()

    if exclude is None:
        exclude = []

    if cols is None:
        target_cols = [c for c in df.columns if c not in exclude]
    elif isinstance(cols, str):
        target_cols = [cols]
    else:
        target_cols = [c for c in cols if c not in exclude]

    filled_summary = []

    for col in target_cols:
        if col not in df.columns:
            continue

        nb_na = int(df[col].isna().sum())
        # On saute les colonnes sans trous ou 100 % vides
        if nb_na == 0 or nb_na == len(df):
            continue

        # 1. Colonnes numériques -> Médiane
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_val = df[col].median()
            df[col] = df[col].fillna(fill_val)
            filled_summary.append((col, nb_na, "median", fill_val))

        # 2. Colonnes texte ou catégorie -> Mode
        elif pd.api.types.is_string_dtype(df[col]) or isinstance(
            df[col].dtype, pd.CategoricalDtype
        ):
            modes = df[col].mode()
            if len(modes) > 0:
                fill_val = modes.iloc[0]
                df[col] = df[col].fillna(fill_val)
                filled_summary.append((col, nb_na, "mode", fill_val))

    # Résumé visuel dans la console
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

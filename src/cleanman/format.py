import time

import pandas as pd


def format(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """
    Detects string columns that actually contain numbers or dates,
    converts them to their proper data types (while preserving leading zeros
    like '001' or '06000'), and prints a summary.
    """
    start_time = time.perf_counter()

    if exclude is None:
        exclude = []

    df = df.copy()
    converted = []

    for col in df.columns:
        # 1. On ignore les colonnes exclues, non-textuelles, ou 100 % vides
        if (
            col in exclude
            or not pd.api.types.is_string_dtype(df[col])
            or df[col].isna().all()
        ):
            continue

        old_dtype = str(df[col].dtype)
        nb_valid = df[col].notna().sum()

        # 2. Protection des codes postaux ("06000"), IDs ("00001") et téléphones ("06...", "+33...")
        is_identifier_or_phone = (
            df[col].dropna().astype(str).str.strip().str.match(r"^(0\d+|\+)").any()
        )
        if is_identifier_or_phone:
            continue

        # 3. Test de conversion en nombre
        if not is_identifier_or_phone:
            num_test = pd.to_numeric(df[col], errors="coerce")

            if (num_test.notna().sum() / nb_valid) >= 0.8:
                df[col] = num_test
                converted.append((col, old_dtype, str(df[col].dtype)))
                continue

        # 4. Test de conversion en date (ex: "2026-12-27")
        date_test = pd.to_datetime(df[col], errors="coerce", format="mixed")
        if (date_test.notna().sum() / nb_valid) >= 0.8:
            df[col] = date_test
            converted.append((col, old_dtype, str(df[col].dtype)))

    # 5. Résumé visuel dans la console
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

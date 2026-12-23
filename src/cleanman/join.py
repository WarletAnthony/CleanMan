import time
from difflib import SequenceMatcher

import pandas as pd


def _find_primary_keys(df: pd.DataFrame) -> list[str]:
    """Identifies candidate Primary Keys (100% unique, 0 NaN, non-float, non-bool)."""
    pks = list()
    if len(df) == 0:
        return pks

    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_float_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            continue
        if df[col].isna().sum() == 0 and df[col].is_unique:
            pks.append(col)
    return pks


def _same_type_family(s1: pd.Series, s2: pd.Series) -> bool:
    """Checks if two columns belong to compatible type families for joining."""
    if pd.api.types.is_integer_dtype(s1) and pd.api.types.is_integer_dtype(s2):
        return True
    if pd.api.types.is_string_dtype(s1) and pd.api.types.is_string_dtype(s2):
        return True
    return False


def join(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    name1: str = "df1",
    name2: str = "df2",
    min_overlap: float = 0.5,
) -> None:
    """
    Automatically detects Primary Keys (PK) and Foreign Keys (FK) between two DataFrames,
    checks type compatibility, and recommends the safest SQL / Pandas join strategy.
    """
    start_time = time.perf_counter()

    pks_1 = _find_primary_keys(df1)
    pks_2 = _find_primary_keys(df2)

    print("\n" + "=" * 50)
    print("🔗 JOIN & KEY DISCOVERY AUDIT".center(50))
    print("=" * 50 + "\n")

    print("🔑 Primary Key candidates:")
    print(f"  • {name1:<15} : {pks_1 if pks_1 else 'None detected'}")
    print(f"  • {name2:<15} : {pks_2 if pks_2 else 'None detected'}\n")

    matches = list()

    # 1. Recherche des relations FK (df1) -> PK (df2)
    for pk2 in pks_2:
        set_pk2 = set(df2[pk2].dropna())
        if not set_pk2:
            continue
        for col1 in df1.columns:
            non_null_1 = df1[col1].dropna()
            if len(non_null_1) == 0:
                continue
            set_col1 = set(non_null_1)
            overlap = len(set_col1 & set_pk2) / len(set_col1)
            name_sim = SequenceMatcher(None, col1.lower(), pk2.lower()).ratio()

            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                card = (
                    "1:1"
                    if non_null_1.is_unique and df1[col1].isna().sum() == 0
                    else "N:1"
                )
                compatible = _same_type_family(df1[col1], df2[pk2])
                matches.append(
                    (f"{name1}.{col1}", f"{name2}.{pk2}", card, overlap, compatible)
                )

    # 2. Recherche des relations PK (df1) <- FK (df2)
    for pk1 in pks_1:
        set_pk1 = set(df1[pk1].dropna())
        if not set_pk1:
            continue
        for col2 in df2.columns:
            if pk1 in pks_1 and col2 in pks_2:
                continue
            non_null_2 = df2[col2].dropna()
            if len(non_null_2) == 0:
                continue
            set_col2 = set(non_null_2)
            overlap = len(set_col2 & set_pk1) / len(set_col2)
            name_sim = SequenceMatcher(None, pk1.lower(), col2.lower()).ratio()

            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                card = "1:N"
                compatible = _same_type_family(df1[pk1], df2[col2])
                matches.append(
                    (f"{name1}.{pk1}", f"{name2}.{col2}", card, overlap, compatible)
                )

    print("🧩 === Detected Join Relationships ===\n")
    if not matches:
        print("  ⚠️ No obvious PK/FK relationship detected between these tables.")
    else:
        for left_key, right_key, card, overlap, compatible in matches:
            status = "✅" if compatible else "🚨 TYPE MISMATCH"
            print(f"  {status} {left_key} <---> {right_key}")
            print(f"     • Cardinality : {card} (FK -> PK)")
            print(
                f"     • Match rate  : {overlap * 100:.1f}% of foreign keys found in PK"
            )
            if not compatible:
                print(
                    "     • Warning     : Run bold.format() on both tables before joining!"
                )
            elif card == "N:1":
                print(
                    f"     • SQL Tip     : Safe for LEFT JOIN ({name1} LEFT JOIN {name2})"
                )
            elif card == "1:1":
                print("     • SQL Tip     : Safe for INNER or LEFT JOIN (1-to-1)")
            print()

    elapsed = time.perf_counter() - start_time
    print(f"⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

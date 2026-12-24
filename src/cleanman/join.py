import time
from difflib import SequenceMatcher

import pandas as pd


def _find_primary_keys(df: pd.DataFrame) -> list[str]:
    """
    Identifies candidate Primary Keys (PK) in a DataFrame.
    A valid SQL Primary Key must satisfy two strict rules:
    1. NOT NULL: 0 missing values (NaN).
    2. UNIQUE: 100% distinct values across all rows.
    Floating-point numbers and booleans are excluded since they are not valid join keys.
    """
    pks = list()
    if len(df) == 0:
        return pks

    for col in df.columns:
        dtype = df[col].dtype
        # Skip floats (e.g., prices) and booleans (True/False) as they cannot serve as primary keys
        if pd.api.types.is_float_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            continue
        # Check SQL Primary Key constraints: NOT NULL + UNIQUE
        if df[col].isna().sum() == 0 and df[col].is_unique:
            pks.append(col)
    return pks


def _same_type_family(s1: pd.Series, s2: pd.Series) -> bool:
    """
    Checks whether two pandas Series belong to compatible data type families
    (integer-to-integer or string-to-string) so a SQL/Pandas join will not fail or return 0 rows.
    """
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
    Automatically discovers Primary Key (PK) and Foreign Key (FK) relationships
    between two DataFrames by combining set intersection (content overlap) and
    lexical column name similarity, then recommends the safest SQL join strategy.
    """
    # Start a high-resolution timer to track discovery speed
    start_time = time.perf_counter()

    # Step 1: Detect candidate Primary Keys in both DataFrames
    pks_1 = _find_primary_keys(df1)
    pks_2 = _find_primary_keys(df2)

    print("\n" + "=" * 50)
    print("🔗 JOIN & KEY DISCOVERY AUDIT".center(50))
    print("=" * 50 + "\n")

    print("🔑 Primary Key candidates:")
    print(f"  • {name1:<15} : {pks_1 if pks_1 else 'None detected'}")
    print(f"  • {name2:<15} : {pks_2 if pks_2 else 'None detected'}\n")

    matches = list()

    # ==========================================================================
    # 1. SEARCH FOR FOREIGN KEYS IN DF1 POINTING TO PRIMARY KEYS IN DF2 (FK -> PK)
    # ==========================================================================
    for pk2 in pks_2:
        # Convert the target Primary Key into a Python set for fast O(1) membership lookups
        set_pk2 = set(df2[pk2].dropna())
        if not set_pk2:
            continue

        for col1 in df1.columns:
            # Drop NaNs from df1[col1] because Foreign Keys are allowed to contain NULLs
            non_null_1 = df1[col1].dropna()
            if len(non_null_1) == 0:
                continue

            # Extract unique non-null values from the candidate Foreign Key column
            set_col1 = set(non_null_1)

            # Compute content overlap: percentage of df1's unique keys that exist in df2's PK
            overlap = len(set_col1 & set_pk2) / len(set_col1)

            # Compute lexical similarity (0.0 to 1.0) between column names (e.g., 'client_id' vs 'id')
            name_sim = SequenceMatcher(None, col1.lower(), pk2.lower()).ratio()

            # Accept the pair if content overlap meets the threshold OR names are very close with partial match
            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                # Determine relationship cardinality: 1:1 if df1[col1] is also unique & non-null, else N:1
                card = (
                    "1:1"
                    if non_null_1.is_unique and df1[col1].isna().sum() == 0
                    else "N:1"
                )
                compatible = _same_type_family(df1[col1], df2[pk2])
                matches.append(
                    (f"{name1}.{col1}", f"{name2}.{pk2}", card, overlap, compatible)
                )

    # ==========================================================================
    # 2. SEARCH FOR PRIMARY KEYS IN DF1 REFERENCED BY FOREIGN KEYS IN DF2 (PK <- FK)
    # ==========================================================================
    for pk1 in pks_1:
        set_pk1 = set(df1[pk1].dropna())
        if not set_pk1:
            continue

        for col2 in df2.columns:
            # Skip pairs where both columns are already PKs (already evaluated as 1:1 in Step 1)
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

    # ==========================================================================
    # 3. DISPLAY JOIN DIAGNOSTIC REPORT & SQL RECOMMENDATIONS
    # ==========================================================================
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

    # Print total execution time and closing separator
    elapsed = time.perf_counter() - start_time
    print(f"⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

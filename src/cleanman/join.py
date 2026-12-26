import time
from difflib import SequenceMatcher

import pandas as pd


def _find_primary_keys(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """
    Identifies candidate Primary Keys (PK) in a DataFrame.

    Unlike rigid SQL schemas, real-world raw exports often contain 1 or 2 draft rows
    with missing keys or accidental duplicates before cleaning. Therefore, this helper
    accepts both:
    - Strict PKs (0 NaN, 100% unique)
    - Near-unique PKs (<= 5% missing values and >= 95% unique non-null values)

    Returns a dict mapping: column_name -> (na_count, duplicate_count).
    """
    pks: dict[str, tuple[int, int]] = {}
    n_rows = len(df)
    if n_rows == 0:
        return pks

    for col in df.columns:
        dtype = df[col].dtype
        # Exclude floating-point numbers (e.g., prices) and booleans (True/False)
        # since they are never valid relational join keys
        if pd.api.types.is_float_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            continue

        # Reject columns with more than 5% missing values
        na_count = int(df[col].isna().sum())
        if (na_count / n_rows) > 0.05:
            continue

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        # Measure uniqueness ratio among non-null values
        unique_count = int(non_null.nunique())
        unique_ratio = unique_count / len(non_null)
        dup_count = len(non_null) - unique_count

        # Keep columns that are at least 95% unique and record their (NaN, duplicate) counts
        if unique_ratio >= 0.95:
            pks[col] = (na_count, dup_count)

    return pks


def _same_type_family(s1: pd.Series, s2: pd.Series) -> bool:
    """
    Verifies whether two pandas Series belong to compatible data type families
    (integer-to-integer or pure string-to-string across both `str` and `object` dtypes)
    so a pandas/SQL merge will not silently fail or return 0 rows.
    """
    if pd.api.types.is_integer_dtype(s1) and pd.api.types.is_integer_dtype(s2):
        return True
    if pd.api.types.is_string_dtype(s1) and pd.api.types.is_string_dtype(s2):
        # Ensure every non-null value in both Series is an actual Python str (not mixed raw ints)
        all_str_1 = s1.dropna().map(type).eq(str).all()
        all_str_2 = s2.dropna().map(type).eq(str).all()
        return bool(all_str_1 and all_str_2)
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
    # Start a high-resolution timer to measure discovery speed
    start_time = time.perf_counter()

    # Step 1: Identify candidate Primary Keys (strict and near-unique) in both DataFrames
    pks_1 = _find_primary_keys(df1)
    pks_2 = _find_primary_keys(df2)

    print("\n" + "=" * 50)
    print("🔗 JOIN & KEY DISCOVERY AUDIT".center(50))
    print("=" * 50 + "\n")

    print("🔑 Primary Key candidates:")
    print(f"  • {name1:<15} : {list(pks_1.keys()) if pks_1 else 'None detected'}")
    print(f"  • {name2:<15} : {list(pks_2.keys()) if pks_2 else 'None detected'}\n")

    matches = []

    # ==========================================================================
    # 1. SEARCH FOR FOREIGN KEYS IN DF1 POINTING TO PRIMARY KEYS IN DF2 (FK -> PK)
    # ==========================================================================
    for pk2, (pk2_na, pk2_dups) in pks_2.items():
        # Convert non-null PK values to normalized strings for resilient O(1) set lookups
        set_pk2 = {str(v) for v in df2[pk2].dropna()}
        if not set_pk2:
            continue

        for col1 in df1.columns:
            # Drop NaNs on the FK side because Foreign Keys are allowed to contain NULLs
            non_null_1 = df1[col1].dropna()
            if len(non_null_1) == 0:
                continue

            set_col1 = {str(v) for v in non_null_1}
            # Compute content overlap: fraction of df1's unique keys found in df2's PK
            overlap = len(set_col1 & set_pk2) / len(set_col1)
            # Compute lexical similarity (0.0 to 1.0) between column names (e.g., 'id_web' vs 'sku')
            name_sim = SequenceMatcher(None, col1.lower(), pk2.lower()).ratio()

            # Accept the candidate pair if content overlap meets `min_overlap` OR names are very close
            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                # Cardinality is 1:1 only if BOTH sides are 100% unique and free of NaNs; otherwise N:1
                card = (
                    "1:1"
                    if non_null_1.is_unique
                    and df1[col1].isna().sum() == 0
                    and pk2_na == 0
                    and pk2_dups == 0
                    else "N:1"
                )
                compatible = _same_type_family(df1[col1], df2[pk2])
                matches.append(
                    (
                        f"{name1}.{col1}",
                        f"{name2}.{pk2}",
                        card,
                        overlap,
                        compatible,
                        name_sim,
                        pk2_na,
                        pk2_dups,
                    )
                )

    # ==========================================================================
    # 2. SEARCH FOR PRIMARY KEYS IN DF1 REFERENCED BY FOREIGN KEYS IN DF2 (PK <- FK)
    # ==========================================================================
    for pk1, (pk1_na, pk1_dups) in pks_1.items():
        set_pk1 = {str(v) for v in df1[pk1].dropna()}
        if not set_pk1:
            continue

        for col2 in df2.columns:
            # Skip pairs where both columns are already PKs (already evaluated in Step 1)
            if pk1 in pks_1 and col2 in pks_2:
                continue

            non_null_2 = df2[col2].dropna()
            if len(non_null_2) == 0:
                continue

            set_col2 = {str(v) for v in non_null_2}
            overlap = len(set_col2 & set_pk1) / len(set_col2)
            name_sim = SequenceMatcher(None, pk1.lower(), col2.lower()).ratio()

            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                card = "1:N"
                compatible = _same_type_family(df1[pk1], df2[col2])
                matches.append(
                    (
                        f"{name1}.{pk1}",
                        f"{name2}.{col2}",
                        card,
                        overlap,
                        compatible,
                        name_sim,
                        pk1_na,
                        pk1_dups,
                    )
                )

    # ==========================================================================
    # 3. DISPLAY JOIN DIAGNOSTIC REPORT & ACTIONABLE SQL RECOMMENDATIONS
    # ==========================================================================
    print("🧩 === Detected Join Relationships ===\n")
    if not matches:
        print("  ⚠️ No obvious PK/FK relationship detected between these tables.")
    else:
        for (
            left_key,
            right_key,
            card,
            overlap,
            compatible,
            name_sim,
            pk_na,
            pk_dups,
        ) in matches:
            # Flag matches whose column names are completely unrelated (e.g., 'quantity' vs 'customer_id')
            # so small integer columns (1, 2, 3) do not produce misleading false-positive ✅ links.
            likely = name_sim >= 0.6
            status = "✅" if likely else "❓ TO VERIFY"
            if not compatible:
                status = "🚨 TYPE MISMATCH"

            print(f"  {status} {left_key} <---> {right_key}")
            direction = "PK <- FK" if card == "1:N" else "FK -> PK"
            print(f"     • Cardinality : {card} ({direction})")
            print(
                f"     • Match rate  : {overlap * 100:.1f}% of foreign keys found in PK"
            )

            if not likely:
                print(
                    "     • Note        : column names differ, check this link by hand"
                )
            # Warn the analyst if the target Primary Key has residual NaNs or duplicates
            if pk_na > 0 or pk_dups > 0:
                print(
                    f"     • PK Warning  : Target PK has {pk_na} NaN(s) and {pk_dups} duplicate(s) — clean PK before joining!"
                )
            # Warn if join keys have incompatible types (e.g., int64 vs str)
            if not compatible:
                print(
                    "     • Type Action : Cast both join keys to the same dtype (e.g., .astype(str) or bold.format()) before joining!"
                )
            elif card == "N:1":
                print(
                    f"     • SQL Tip     : Safe for LEFT JOIN ({name1} LEFT JOIN {name2})"
                )
                # Quantify orphan foreign keys that will produce NULLs on the right side
                if overlap < 1.0:
                    unmatched_pct = (1.0 - overlap) * 100
                    print(
                        f"     • Note        : {unmatched_pct:.1f}% unmatched foreign keys will become NULL in LEFT JOIN"
                    )
            elif card == "1:1":
                print("     • SQL Tip     : Safe for INNER or LEFT JOIN (1-to-1)")
            print()

    # Print total execution time and closing separator
    elapsed = time.perf_counter() - start_time
    print(f"⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

import re
import time
from difflib import SequenceMatcher

import pandas as pd

# Column names that clearly represent quantitative measures rather than foreign keys
# Column names whose whole underscore-separated token represents a quantitative measure
_MEASURE_NAMES = re.compile(
    r"(^|_)(price|prix|montant|amount|total|cost|cout|rate|taux|score|"
    r"weight|poids|qty|quantit[a-z]*|age|height|taille)s?(_|$)"
)


def _unique_names(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a view with unique string column names (integers and duplicates are safe)."""
    used: set[str] = set()
    names = []
    for col in df.columns:
        name, i = str(col), 1
        while name in used:
            i += 1
            name = f"{col}_{i}"
        used.add(name)
        names.append(name)
    return df.set_axis(names, axis=1)


def _find_primary_keys(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """
    Identifies candidate Primary Keys (PK):
    - Excludes true float columns with 0 NaNs (like round prices [1.0, 2.0, 3.0]).
    - Only converts float columns that have NaNs when their name is not a quantitative measure.
    """
    pks: dict[str, tuple[int, int]] = {}
    n_rows = len(df)
    if n_rows == 0:
        return pks

    for col in df.columns:
        raw_series = df[col]
        na_count = int(raw_series.isna().sum())

        # Exclude float64 columns with 0 NaNs (genuine floats) or named like quantitative measures
        if pd.api.types.is_float_dtype(raw_series.dtype):
            if na_count == 0 or _MEASURE_NAMES.search(str(col).lower()):
                continue

        # Only upcast float->Int64 when NaNs exist (fixing pandas float-promoted integer IDs)
        series = raw_series.convert_dtypes() if na_count > 0 else raw_series
        dtype = series.dtype
        if pd.api.types.is_float_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            continue

        if (na_count / n_rows) > 0.05:
            continue

        non_null = series.dropna()
        if len(non_null) == 0:
            continue

        unique_count = int(non_null.nunique())
        unique_ratio = unique_count / len(non_null)
        dup_count = len(non_null) - unique_count

        if unique_ratio >= 0.95:
            pks[col] = (na_count, dup_count)

    return pks


def _normalize_key_series(s: pd.Series) -> pd.Series:
    """Normalizes float-promoted nullable integers ([1.0, 2.0, nan]) back to clean integer strings (['1', '2'])."""
    if pd.api.types.is_float_dtype(s.dtype) and s.isna().any():
        converted = s.dropna().convert_dtypes()
        if pd.api.types.is_integer_dtype(converted.dtype):
            return converted.astype(str)
    return s.dropna().astype(str)


def _same_type_family(s1: pd.Series, s2: pd.Series) -> bool:
    """Checks compatibility after resolving float-promoted nullable integers."""
    c1 = s1.dropna().convert_dtypes()
    c2 = s2.dropna().convert_dtypes()
    if pd.api.types.is_integer_dtype(c1) and pd.api.types.is_integer_dtype(c2):
        return True
    if pd.api.types.is_string_dtype(c1) and pd.api.types.is_string_dtype(c2):
        return bool(c1.map(type).eq(str).all() and c2.map(type).eq(str).all())
    return False


def join(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    name1: str = "df1",
    name2: str = "df2",
    min_overlap: float = 0.5,
) -> None:
    """Discovers PK/FK relationships and recommends safe SQL join strategies."""
    start_time = time.perf_counter()

    df1, df2 = _unique_names(df1), _unique_names(df2)
    pks_1 = _find_primary_keys(df1)
    pks_2 = _find_primary_keys(df2)

    print("\n" + "=" * 50)
    print("🔗 JOIN & KEY DISCOVERY AUDIT".center(50))
    print("=" * 50 + "\n")

    print("🔑 Primary Key candidates:")
    print(f"  • {name1:<15} : {list(pks_1.keys()) if pks_1 else 'None detected'}")
    print(f"  • {name2:<15} : {list(pks_2.keys()) if pks_2 else 'None detected'}\n")

    matches = []

    # 1. FK in df1 -> PK in df2
    for pk2, (pk2_na, pk2_dups) in pks_2.items():
        norm_pk2 = _normalize_key_series(df2[pk2])
        set_pk2 = set(norm_pk2)
        if not set_pk2:
            continue

        for col1 in df1.columns:
            # Skip columns explicitly named like prices/measures (e.g., round_price [1.0, 2.0, None])
            if pd.api.types.is_float_dtype(df1[col1].dtype) and _MEASURE_NAMES.search(
                str(col1).lower()
            ):
                continue

            norm_col1 = _normalize_key_series(df1[col1])
            if len(norm_col1) == 0:
                continue

            set_col1 = set(norm_col1)
            overlap = len(set_col1 & set_pk2) / len(set_col1)
            name_sim = SequenceMatcher(None, col1.lower(), pk2.lower()).ratio()

            if overlap >= min_overlap or (name_sim >= 0.7 and overlap > 0.1):
                card = (
                    "1:1"
                    if norm_col1.is_unique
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

    # 2. PK in df1 <- FK in df2
    for pk1, (pk1_na, pk1_dups) in pks_1.items():
        norm_pk1 = _normalize_key_series(df1[pk1])
        set_pk1 = set(norm_pk1)
        if not set_pk1:
            continue

        for col2 in df2.columns:
            # Skip pairs where col2 is already a PK in df2 (already evaluated in Step 1)
            if col2 in pks_2:
                continue

            # Skip columns explicitly named like prices/measures
            if pd.api.types.is_float_dtype(df2[col2].dtype) and _MEASURE_NAMES.search(
                str(col2).lower()
            ):
                continue

            norm_col2 = _normalize_key_series(df2[col2])
            if len(norm_col2) == 0:
                continue

            set_col2 = set(norm_col2)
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
            likely = name_sim >= 0.65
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
            if pk_na > 0 or pk_dups > 0:
                print(
                    f"     • PK Warning  : Target PK has {pk_na} NaN(s) and {pk_dups} duplicate(s) — clean PK before joining!"
                )
            if not compatible:
                print(
                    "     • Type Action : Cast both join keys to the same dtype (e.g., .astype(str) or bold.format()) before joining!"
                )
            elif card == "N:1":
                print(
                    f"     • SQL Tip     : Safe for LEFT JOIN ({name1} LEFT JOIN {name2})"
                )
                if overlap < 1.0:
                    unmatched_pct = (1.0 - overlap) * 100
                    print(
                        f"     • Note        : {unmatched_pct:.1f}% unmatched foreign keys will become NULL in LEFT JOIN"
                    )
            elif card == "1:1":
                print("     • SQL Tip     : Safe for INNER or LEFT JOIN (1-to-1)")
            print()

    print(f"⏱️ Done in {time.perf_counter() - start_time:.2f}s")
    print("-" * 40 + "\n")

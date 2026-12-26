import re
import time
import unicodedata

import pandas as pd

_LIGATURES = str.maketrans(
    {
        "Ł": "L",
        "ł": "l",
        "Ø": "O",
        "ø": "o",
        "ß": "ss",
        "Æ": "AE",
        "æ": "ae",
        "Œ": "OE",
        "œ": "oe",
    }
)


def _normalize_header(col: str) -> str:
    """Normalizes a column header to snake_case while transliterating ligatures and keeping non-Latin letters."""
    text = col.strip().translate(_LIGATURES)
    # Strip diacritics on Latin characters only, keeping Cyrillic/Greek/other letters intact
    out, latin = [], False
    for char in unicodedata.normalize("NFD", text):
        if unicodedata.combining(char):
            if latin:
                continue
        else:
            latin = "LATIN" in unicodedata.name(char, "")
        out.append(char)
    cleaned = unicodedata.normalize("NFC", "".join(out)).lower()
    # Replace non-word characters (spaces, hyphens, symbols) with '_' while preserving Unicode letters (\w)

    cleaned = re.sub(r"[^\w]+", "_", cleaned).strip("_")
    return cleaned


def struct(
    df: pd.DataFrame,
    drop_empty_cols: bool = True,
    drop_empty_rows: bool = True,
) -> pd.DataFrame:
    """
    Standardizes DataFrame structure:
    1. Converts headers into clean snake_case (transliterating ligatures like 'Œuvre' -> 'oeuvre').
    2. Replaces symbol-only headers ('---', '€') with fallback names ('col_0', 'col_1').
    3. Deduplicates colliding column names safely.
    4. Optionally drops 100% empty columns and rows.
    """
    start_time = time.perf_counter()
    df = df.copy()
    old_rows, old_nb_cols = df.shape

    # 1. Normalize headers and fallback if empty
    cleaned_cols = [_normalize_header(str(c)) for c in df.columns]
    df.columns = [
        col if len(col) > 0 else f"col_{idx}" for idx, col in enumerate(cleaned_cols)
    ]

    # 2. Deduplicate cascading collisions (e.g., ['a', 'A', 'a_1'] -> ['a', 'a_1', 'a_1_1'])
    used: set[str] = set()
    unique_cols: list[str] = []
    for c in df.columns:
        name, i = c, 0
        while name in used:
            i += 1
            name = f"{c}_{i}"
        used.add(name)
        unique_cols.append(name)
    df.columns = unique_cols

    # 3. Drop 100% empty columns and rows
    if drop_empty_cols:
        df = df.dropna(how="all", axis=1)
    if drop_empty_rows:
        df = df.dropna(how="all", axis=0)

    # 4. Summary report
    new_rows, new_nb_cols = df.shape
    print("\n📊 === Structure Audit ===")
    print(f"  - Columns : {old_nb_cols} → {new_nb_cols}")
    print(f"  - Rows    : {old_rows} → {new_rows}")
    print(f"\n⏱️ Done in {time.perf_counter() - start_time:.2f}s")
    print("-" * 40 + "\n")

    return df

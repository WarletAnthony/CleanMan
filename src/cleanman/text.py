import re
import time
import unicodedata

import pandas as pd

# Transliteration map for special European characters & ligatures that Unicode NFD does not decompose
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

# Values whose punctuation carries structural meaning (emails, URLs, times, scientific notation,
# programming tokens like C++/C#, numbers, and ISO/EU dates): trimmed but never rewritten.
_PROTECTED = re.compile(
    r"\S+@\S+\.\w+|(https?://|www\.)\S+|\d{1,2}:\d{2}(:\d{2})?|[+-]?\d+(\.\d+)?[eE][+-]?\d+|[A-Za-z](\+\+|#)|[+-]?[\d\s.,]+%?|\d{1,4}([-/.]\d{1,2}){2}([ T][\d:]+)?"
)


# Amounts and measures ("-12,5 €", "$100", "3,5 kg", "-5 °C") must never be rewritten
_MEASURE = re.compile(
    r"[+-]?\s?[€$£¥]\s?[+-]?\d[\d\s.,]*"
    r"|[+-]?\d[\d\s.,]*\s?(?:[€$£¥%]|°[CF]|(?i:eur|usd|kg|mg|g|km|cm|mm|m|cl|ml|l|h|min|s))"
)


def _strip_accents(value: str) -> str:
    """
    Removes combining diacritical marks on Latin letters only (e.g., 'München' -> 'Munchen'),
    while leaving non-Latin alphabets (Cyrillic 'Москва', Greek, Arabic, etc.) completely intact.
    """
    # "Œting" -> "Oeting" (not "OEting") when the ligature starts a capitalized word
    value = re.sub(
        r"[ŒÆ](?=[a-zß-ÿ])", lambda m: "Oe" if m.group() == "Œ" else "Ae", value
    )
    out, latin = [], False
    for char in unicodedata.normalize("NFD", value.translate(_LIGATURES)):
        if unicodedata.combining(char):
            if latin:
                continue
        else:
            latin = "LATIN" in unicodedata.name(char, "")
        out.append(char)
    return unicodedata.normalize("NFC", "".join(out))


def _clean(value: str, case: str | None) -> str:
    """
    Cleans a single non-sentinel text string:
    - Trims outer spaces and skips protected patterns (emails, URLs, dates, pure numbers)
    - Strips Latin diacritics and transliterates ligatures
    - Collapses single-letter acronyms (e.g., 'U.S.A.' -> 'USA') and preserves them in title mode
    - Preserves decimal points (e.g., '3.5') and leading minus signs on numbers (e.g., '-5')
    - Replaces punctuation/symbols with spaces and applies target casing
    """
    value = value.strip()
    if _PROTECTED.fullmatch(value) or _MEASURE.fullmatch(value):
        return value

    value = _strip_accents(value)
    acronyms: set[str] = set()

    # Collapse dotted single-letter acronyms ("U.S.A." -> "USA") and remember them for title casing
    def collapse(match: re.Match) -> str:
        word = match.group().replace(".", "").upper()
        acronyms.add(word)
        return word + " "

    value = re.sub(r"\b(?:[^\W\d_]\.){2,}", collapse, value)

    # Replace standalone dots with spaces while keeping decimal dots between digits ("3.5") intact
    value = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", value)

    # Keep letters/digits of any script, combining marks, decimal dots, and negative signs before digits
    # Positions of "+" / "#" that belong to C++, C#, F#... anywhere in a sentence
    language_marks = {
        i
        for m in re.finditer(r"(?<!\w)[A-Za-z](\+\+|#)(?![\w+#])", value)
        for i in range(m.start(1), m.end(1))
    }

    def keep(match: re.Match) -> str:
        char, pos, full = match.group(), match.start(), match.string
        minus = (
            char == "-"
            and (pos == 0 or full[pos - 1].isspace())
            and full[pos + 1 : pos + 2].isdigit()
        )
        if char.isalnum() or char == "." or minus or pos in language_marks:
            return char
        return char if unicodedata.category(char)[0] == "M" else " "

    value = re.sub(r".", keep, value, flags=re.DOTALL)
    words = value.split()

    if case == "upper":
        return " ".join(words).upper()
    if case == "lower":
        return " ".join(words).lower()
    if case == "title":
        # Preserve detected acronyms ("USA") and existing camelCase words while title-casing standard words
        words = [
            w
            if w in acronyms or (w[1:] != w[1:].lower() and w != w.upper())
            else w.title()
            for w in words
        ]
    return " ".join(words)


def text(
    df: pd.DataFrame,
    cols: str | list[str],
    case: str | None = "title",
    na_values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Standardizes text columns in a pandas DataFrame:
    - Converts explicit sentinel strings (e.g., ['ERROR', 'N/A', 'UNKNOWN']) to pd.NA BEFORE rewriting
    - Protects emails, URLs, dates, and pure numbers from destructive punctuation stripping
    - Transliterates European ligatures ('Łódź' -> 'Lodz') and strips Latin accents ('Hyères' -> 'Hyeres')
    - Preserves non-Latin scripts ('Москва'), acronyms ('U.S.A.' -> 'USA'), and decimals ('3.5')
    - Applies consistent casing ('title', 'upper', 'lower', or None)
    """
    # Start a high-resolution timer to measure execution speed
    start_time = time.perf_counter()

    # Work on an independent copy to avoid mutating the caller's DataFrame
    df = df.copy()

    # Allow passing either a single column name (str) or a list of column names
    if isinstance(cols, str):
        cols = [cols]

    # Normalize sentinel values into a lowercase set for fast O(1) lookup
    targets = {v.strip().lower() for v in na_values} if na_values else set()

    # Work by position so that duplicate column names cannot crash the loop
    names = list(df.columns)
    df.columns = range(len(names))
    positions = []
    for name in cols:
        found = [i for i, n in enumerate(names) if n == name]
        if not found:
            print(f"⚠️ Column '{name}' not found, skipping.")
        positions.extend(found)

    for pos in positions:
        col = pos
        # Guard against typos if a requested column does not exist in the DataFrame
        # Memorize original NaN positions BEFORE casting to string
        is_missing = df[col].isna()

        # Convert categorical columns to plain strings first so cleaned values can be assigned freely
        if df[col].dtype.name == "category":
            df[col] = df[col].astype(str)

        # ======================================================================
        # 1. OPTIONAL SENTINEL VALUE DETECTION (BEFORE REGEX REWRITING)
        # ======================================================================
        # Match sentinels on trimmed raw text first so values with punctuation like "N/A"
        # or "-" are caught before punctuation is stripped.
        raw_trimmed = df[col].astype(str).str.strip()
        nb_na_converted = 0
        sentinel_mask = pd.Series(False, index=df.index)
        if targets:
            sentinel_mask = (~is_missing) & (raw_trimmed.str.lower().isin(targets))
            nb_na_converted = int(sentinel_mask.sum())

        # ======================================================================
        # 2. TEXT NORMALIZATION & CASING PIPELINE
        # ======================================================================
        # ======================================================================
        # 2. TEXT NORMALIZATION & CASING PIPELINE
        # ======================================================================
        new_values = (
            raw_trimmed.fillna("").map(lambda v: _clean(v, case)).astype("string")
        )

        # Apply sentinel NaN mask and restore original missing values
        new_values[sentinel_mask] = pd.NA
        new_values[is_missing] = pd.NA

        # ======================================================================
        # 3. AUDIT SUMMARY & COLUMN UPDATE
        # ======================================================================
        is_now_missing = new_values.isna()
        # Count rows that were neither originally NaN nor converted to NaN, and whose text actually changed
        changed_mask = (~is_missing) & (~is_now_missing) & (df[col] != new_values)
        nb_changed = int(changed_mask.sum())

        print(f"--- Text Cleaning Summary ('{names[pos]}') ---")
        if nb_changed == 0 and nb_na_converted == 0:
            print("  No formatting inconsistencies found.")
        else:
            if nb_changed > 0:
                print(f"  {nb_changed} row(s) standardized:\n")
                # Build a deduplicated before/after preview table (capped at 10 unique transformations)
                changes = pd.DataFrame(
                    {
                        "before": df.loc[changed_mask, col],
                        "after": new_values[changed_mask],
                    }
                ).drop_duplicates()

                for _, row in changes.head(10).iterrows():
                    before_str = f"'{row['before']}'"
                    print(f"    • {before_str:<18} -->  '{row['after']}'")

                if len(changes) > 10:
                    print(f"    ... and {len(changes) - 10} more unique changes.")
            if nb_na_converted > 0:
                print(f"  • {nb_na_converted} sentinel value(s) converted to NaN")

        # Write the cleaned Series back into the DataFrame copy
        df[col] = new_values

    df.columns = names

    # Print total execution time and closing separator
    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

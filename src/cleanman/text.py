import time

import pandas as pd


def text(
    df: pd.DataFrame,
    cols: str | list[str],
    case: str | None = "title",
    na_values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Standardizes text columns in a pandas DataFrame:
    - Transliterates special European characters/ligatures (e.g., 'Łódź' -> 'Lodz', 'Straße' -> 'Strasse')
    - Removes diacritics/accents (e.g., 'München' -> 'Munchen', 'Hyères' -> 'Hyeres')
    - Preserves acronyms (e.g., 'U.S.A.' -> 'USA') and decimal numbers (e.g., '3.5')
    - Strips punctuation, special characters, and redundant whitespace
    - Applies consistent casing ('title', 'upper', 'lower', or None)
    - Optionally converts explicit sentinel strings (e.g., ['ERROR', 'UNKNOWN']) to pd.NA
    """
    # Start a high-resolution timer to measure execution speed
    start_time = time.perf_counter()

    # Work on an independent copy to avoid mutating the user's original DataFrame
    df = df.copy()

    # Allow passing either a single column name (str) or a list of column names
    if isinstance(cols, str):
        cols = [cols]

    # Normalize sentinel values into a lowercase set for fast O(1) lookup
    targets = {v.strip().lower() for v in na_values} if na_values else set()

    for col in cols:
        # Guard against typos if a requested column does not exist in the DataFrame
        if col not in df.columns:
            print(f"⚠️ Column '{col}' not found, skipping.")
            continue

        # Memorize original NaN positions BEFORE casting to string (since .astype(str) turns NaN into "nan")
        is_missing = df[col].isna()

        # Convert categorical columns to plain strings first so new cleaned categories can be assigned
        if df[col].dtype.name == "category":
            df[col] = df[col].astype(str)

        # ======================================================================
        # 1. TEXT NORMALIZATION & REGEX PIPELINE
        # ======================================================================
        new_values = (
            df[col]
            .astype(str)
            # Transliterate special European characters & ligatures that NFKD does not decompose
            .str.translate(
                str.maketrans(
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
            )
            # Decompose accented characters into base ASCII + combining mark, then drop the accent mark
            .str.normalize("NFKD")
            .str.encode("ascii", errors="ignore")
            .str.decode("utf-8")
            # Collapse dots inside single-letter acronyms (e.g., "U.S.A." -> "USA")
            .str.replace(r"(?<=\b[A-Za-z])\.(?=[A-Za-z]\b|\s|$)", "", regex=True)
            # Replace standalone dots with spaces while keeping decimal points intact (e.g., "3.5" stays "3.5")
            .str.replace(r"(?<!\d)\.|\.(?!\d)", " ", regex=True)
            # Replace any remaining special characters (hyphens, apostrophes, symbols) with spaces
            .str.replace(r"[^a-zA-Z0-9.\s]", " ", regex=True)
            # Collapse multiple consecutive spaces into a single space and trim leading/trailing spaces
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        # ======================================================================
        # 2. OPTIONAL SENTINEL VALUE REPLACEMENT (e.g., "ERROR" -> pd.NA)
        # ======================================================================
        nb_na_converted = 0
        if targets:
            # Match non-null entries whose cleaned lowercase text matches any user-provided sentinel
            na_mask = (~is_missing) & (new_values.str.lower().isin(targets))
            nb_na_converted = int(na_mask.sum())
            new_values[na_mask] = pd.NA

        # ======================================================================
        # 3. CASING STANDARDIZATION
        # ======================================================================
        if case == "upper":
            new_values = new_values.str.upper()
        elif case == "lower":
            new_values = new_values.str.lower()
        elif case == "title":
            new_values = new_values.str.title()

        # Restore original missing values so real NaNs never turn into the string "Nan"
        new_values[is_missing] = pd.NA

        # ======================================================================
        # 4. AUDIT SUMMARY & COLUMN UPDATE
        # ======================================================================
        is_now_missing = new_values.isna()
        # Count rows that were neither originally NaN nor converted to NaN, and whose text actually changed
        changed_mask = (~is_missing) & (~is_now_missing) & (df[col] != new_values)
        nb_changed = int(changed_mask.sum())

        print(f"--- Text Cleaning Summary ('{col}') ---")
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

    # Print total execution time and closing separator
    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

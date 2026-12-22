import time

import pandas as pd


def text(
    df: pd.DataFrame, cols: str | list[str], case: str | None = "title"
) -> pd.DataFrame:
    """
    Cleans text data in specified columns of the DataFrame.
    """
    start_time = time.perf_counter()

    df = df.copy()

    if isinstance(cols, str):
        cols = [cols]

    for col in cols:
        is_missing = df[col].isna()

        if df[col].dtype.name == "category":
            df[col] = df[col].astype(str)

        new_values = (
            df[col]
            .astype(str)
            .str.normalize("NFKD")
            .str.encode("ascii", errors="ignore")
            .str.decode("utf-8")
            .str.replace(r"(?<=\b[A-Za-z])\.(?=[A-Za-z]\b|\s|$)", "", regex=True)
            .str.replace(r"(?<!\d)\.|\.(?!\d)", " ", regex=True)
            .str.replace(r"[^a-zA-Z0-9.\s]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        if case == "upper":
            new_values = new_values.str.upper()
        elif case == "lower":
            new_values = new_values.str.lower()
        elif case == "title":
            new_values = new_values.str.title()

        new_values[is_missing] = pd.NA

        changed_mask = (~is_missing) & (df[col] != new_values)
        nb_changed = changed_mask.sum()

        print(f"--- Text Cleaning Summary ('{col}') ---")
        if nb_changed == 0:
            print("  No formatting inconsistencies found.")
        else:
            print(f"  {nb_changed} row(s) standardized:\n")
            changes = pd.DataFrame(
                {"before": df.loc[changed_mask, col], "after": new_values[changed_mask]}
            ).drop_duplicates()

            for _, row in changes.head(10).iterrows():
                before_str = f"'{row['before']}'"
                print(f"    • {before_str:<18} -->  '{row['after']}'")

            if len(changes) > 10:
                print(f"    ... and {len(changes) - 10} more unique changes.")
        df[col] = new_values
        elapsed = time.perf_counter() - start_time
        print(f"\n⏱️ Done in {elapsed:.2f}s")
        print("-" * 40 + "\n")

    return df

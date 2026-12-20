import pandas as pd


def doubles(df, cols):
    """
    Normalizes one or several text columns (accents, acronyms, punctuation,
    extra spaces) and formats each word with a leading capital letter (Title Case).
    """
    if isinstance(cols, str):
        cols = [cols]

    for col in cols:
        if df[col].dtype.name == "category":
            df[col] = df[col].astype(str)

        is_missing = df[col].isna()

        new_values = (
            df[col]
            .astype(str)
            .str.normalize("NFKD")
            .str.encode("ascii", errors="ignore")
            .str.decode("utf-8")
            .str.replace(
                ".", "", regex=False
            )  # <-- Fusionne les acronymes ('U.S.A.' -> 'USA')
            .str.replace(r"[^a-zA-Z0-9\s]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.title()
        )

        new_values[is_missing] = pd.NA

        changed_mask = (~is_missing) & (df[col] != new_values)
        nb_changed = changed_mask.sum()

        print(f"--- Text Cleaning Summary ('{col}') ---")
        if nb_changed == 0:
            print("  No formatting inconsistencies found.\n")
        else:
            print(f"  {nb_changed} row(s) standardized:\n")
            changes = pd.DataFrame(
                {"before": df.loc[changed_mask, col], "after": new_values[changed_mask]}
            ).drop_duplicates()

            for _, row in changes.head(10).iterrows():
                print(f"    • '{row['before']}'  -->  '{row['after']}'")

            if len(changes) > 10:
                print(f"    ... and {len(changes) - 10} more unique changes.")
            print("\n" + "-" * 40 + "\n")

        df[col] = new_values

    return df

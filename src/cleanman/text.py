def doubles(df, col):
    """
    Normalizes a text column (case, accents, punctuation) to detect hidden
    duplicates and replaces them with the most frequent spelling.
    """
    # 1. Create a temporary cleaned key
    clean_key = (
        df[col]
        .astype(str)
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # 2. Flag duplicates
    df[f"{col}_is_duplicate"] = clean_key.duplicated(keep=False)

    # 3. Find the most frequent spelling for each group
    mapping = df.groupby(clean_key)[col].agg(lambda x: x.mode()[0]).to_dict()

    # 4. Replace values in the original column
    df[col] = clean_key.map(mapping)

    return df

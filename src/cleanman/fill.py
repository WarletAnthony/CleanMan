import re
import time

import pandas as pd

# Column names that clearly represent identifiers/keys and must never be imputed
_ID_PATTERN = re.compile(
    r"(^|_)(id|key|ref|uuid|guid|code|sku|ean|isbn|asin|siret|siren|iban|bic|"
    r"postal|zip|cp|phone|tel|mobile|fax|email|mail|token|hash)s?(_|$)"
)


def fill(
    df: pd.DataFrame,
    cols: str | list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """
    Safely imputes missing values on a copy of the DataFrame:
    - Numeric columns (excluding booleans): filled with the median (outlier-resistant).
    - String / object / categorical / boolean columns: filled with the mode (most frequent value).
    - Skips datetime64 columns, 100% empty columns, identifier-like columns, and excluded columns.
    - When `cols` is provided (str or list of str), only imputes the specified column(s) and warns if any is missing.
    """
    start_time = time.perf_counter()
    result = df.copy()
    if exclude is None:
        exclude = []

    print("\n" + "🩹 === Missing Values Imputation Summary ===")

    target_cols: set[str] | None = None
    if cols is not None:
        requested = [cols] if isinstance(cols, str) else list(cols)
        existing_str = {str(c) for c in result.columns}
        missing_targets = [c for c in requested if str(c) not in existing_str]
        for mc in missing_targets:
            print(f"  ⚠️ Column '{mc}' not found in DataFrame — skipped.")
        target_cols = {str(c) for c in requested if str(c) in existing_str}

    filled_any = False

    for idx_col in range(result.shape[1]):
        col = result.columns[idx_col]
        col_str = str(col)

        if target_cols is not None and col_str not in target_cols:
            continue
        if col in exclude or col_str in exclude:
            continue

        s = result.iloc[:, idx_col]

        # Skip 100% empty columns or columns with no missing values
        if s.isna().all() or not s.isna().any():
            continue

        # Skip datetime columns
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            continue

        # Protect identifier-like columns unless explicitly requested in `cols`
        if target_cols is None and _ID_PATTERN.search(col_str.lower()):
            continue

        non_null = s.dropna()
        if len(non_null) == 0:
            continue

        if pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(
            s.dtype
        ):
            fill_val = non_null.median()
            na_count = int(s.isna().sum())
            if pd.api.types.is_integer_dtype(s.dtype):
                if float(fill_val).is_integer():
                    fill_val = int(fill_val)
                    result.iloc[:, idx_col] = s.fillna(fill_val)
                else:
                    result.isetitem(
                        idx_col, s.astype("float64").fillna(float(fill_val))
                    )
            else:
                result.iloc[:, idx_col] = s.fillna(fill_val)
            print(f"  • {col_str:<25} : {na_count} NaN filled with median ({fill_val})")
            filled_any = True
        else:
            modes = non_null.mode()
            if len(modes) == 0:
                continue
            fill_val = modes.iloc[0]
            na_count = int(s.isna().sum())
            if (
                isinstance(s.dtype, pd.CategoricalDtype)
                and fill_val not in s.cat.categories
            ):
                result.isetitem(
                    idx_col, s.cat.add_categories([fill_val]).fillna(fill_val)
                )
            else:
                result.iloc[:, idx_col] = s.fillna(fill_val)
            print(f"  • {col_str:<25} : {na_count} NaN filled with mode ({fill_val})")
            filled_any = True

    if not filled_any:
        print("  ✅ No missing values filled.")

    print(f"\n⏱️ Done in {time.perf_counter() - start_time:.2f}s")
    print("-" * 40 + "\n")
    return result

import re
import time

import pandas as pd

# Explicit placeholder/error strings treated as missing values (never as real text IDs)
_SENTINELS = {"error", "unknown", "n/a", "na", "none", "null", "nan", "-", "?", ""}

# Matches plain numbers with optional sign, single decimal separator, or scientific notation (e.g., "-12.50", "3e-4")
_PLAIN = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?")

# Matches numbers with consistent 3-digit thousand groupings (e.g., "1,250.00" or "1.250,50")
_GROUPED = re.compile(r"[+-]?\d{1,3}(([.,])\d{3})(\2\d{3})*([.,]\d+)?")


def _decimal_hint(value: str) -> str | None:
    """
    Inspects a single cleaned numeric string and determines which character acts as its decimal point:
    - Returns ',' or '.' when unambiguous (e.g., '1.250,50' -> ',', '1,250.00' -> '.').
    - Returns '?' when a single separator is followed by 3 digits (e.g., '1,250' could be 1.25 or 1250).
    - Returns None when no separator is present (pure integer).
    """
    seps = [c for c in value if c in ".,"]
    if not seps:
        return None
    # Both ',' and '.' appear -> the rightmost separator is always the decimal mark
    if len(set(seps)) == 2:
        return seps[-1]
    # Repeated identical separator (e.g., "1.000.000") -> that separator is a thousands grouping, so the other is decimal
    if len(seps) > 1:
        return "." if seps[0] == "," else ","
    # Single separator: check if it looks like a 3-digit thousands group ("1,250")
    head, tail = value.lstrip("+-").split(seps[0])
    if len(tail) == 3 and 1 <= len(head) <= 3 and head != "0":
        return "?"
    return seps[0]


def _parse_numbers(values: pd.Series) -> tuple[pd.Series | None, str | None]:
    """
    Safely parses a Series of non-sentinel strings into numeric values without guessing.
    Returns:
    - (numeric_series, None) on unambiguous success
    - (None, None) if the column contains non-numeric text (e.g., hybrid alphanumeric SKUs)
    - (None, reason) if the column looks numeric but has ambiguous or inconsistent separators
    """
    # Step 1: Reject immediately if any non-sentinel entry is not a valid number pattern
    if not all(_PLAIN.fullmatch(v) or _GROUPED.fullmatch(v) for v in values):
        return None, None

    # Step 2: Infer decimal vs. thousands separator across the entire column
    hints = {_decimal_hint(v) for v in values}
    proven = hints & {".", ","}

    # Refuse conversion if some rows use '.' as decimal and others use ',' as decimal
    if len(proven) > 1:
        return None, "mixed decimal separators"
    if proven:
        decimal = proven.pop()
    elif "?" in hints:
        # "3.125" is standard float notation in Python/SQL; "1,250" is genuinely ambiguous (1.25 vs 1250)
        if any("," in v for v in values):
            return None, "ambiguous comma (decimal or thousands?)"
        decimal = "."
    else:
        decimal = "."

    thousands = "," if decimal == "." else "."

    # Step 3: Validate thousands grouping on every single row and normalize to standard Python '.' float format
    cleaned = []
    for v in values:
        integer_part = v.split(decimal)[0]
        if v.count(decimal) > 1 or (
            thousands in v
            and not re.fullmatch(
                rf"[+-]?\d{{1,3}}({re.escape(thousands)}\d{{3}})+", integer_part
            )
        ):
            return None, "inconsistent thousands separators"
        cleaned.append(v.replace(thousands, "").replace(decimal, "."))

    return pd.to_numeric(pd.Series(cleaned, index=values.index)), None


def format(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """
    Automatically detects string columns that actually store numeric values
    (including European/US currencies like '1.250,50 €' or '$1,250.00') or dates,
    and converts them to proper numeric (int64/float64) or datetime64 types.

    Safely preserves:
    - Columns explicitly listed in `exclude`
    - Mixed alphanumeric identifier columns (e.g., SKUs like '15298' + 'GIFT-CARD-25')
    - Identifiers with leading zeros (e.g., '001', postal codes '06000')
    - Local and international phone numbers (e.g., '0612345678', '+33612345678')
    - Columns with ambiguous separators or unreadable date strings (warns instead of corrupting)
    """
    # Start a high-resolution timer to measure total execution time
    start_time = time.perf_counter()

    # Initialize an empty exclusion list if none was provided
    if exclude is None:
        exclude = []

    # Work on an independent copy to avoid mutating the caller's DataFrame
    df = df.copy()
    converted = []
    skipped = []

    for col in df.columns:
        # ======================================================================
        # 1. SKIP EXCLUDED, NON-STRING, OR COMPLETELY EMPTY COLUMNS
        # ======================================================================
        if (
            col in exclude
            or not pd.api.types.is_string_dtype(df[col])
            or df[col].isna().all()
        ):
            continue

        old_dtype = str(df[col].dtype)

        # ======================================================================
        # 2. PROTECT IDENTIFIERS WITH LEADING ZEROS & PHONE NUMBERS
        # ======================================================================
        # Protect strings starting with '0' followed by digits/spaces (e.g., "06000", "00142")
        # or starting with '+' followed by >= 6 digits (international phone numbers like "+33612345678"),
        # while allowing short signed numeric deltas (e.g., "+15.83").
        is_identifier_or_phone = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.match(r"^(0[\d\s]+|\+\d{6,}[\d\s]*)$")
            .any()
        )
        if is_identifier_or_phone:
            continue

        # ======================================================================
        # 3. PRE-CLEAN CURRENCY SYMBOLS & FILTER EXPLICIT SENTINELS
        # ======================================================================
        # Strip currency symbols (€, $, £, ¥), whitespace, non-breaking spaces (\xa0),
        # and Windows-1252 encoding artifacts (â‚¬, Â£) from non-null entries.
        cleaned_num = (
            df[col]
            .dropna()
            .astype(str)
            .str.replace(r"[€$£¥\s\xa0]|â‚¬|Â£", "", regex=True)
        )

        # Isolate real non-sentinel values; skip if the column contains only sentinels
        present = cleaned_num[~cleaned_num.str.lower().isin(_SENTINELS)]
        if len(present) == 0:
            continue

        # ======================================================================
        # 4. NUMERIC TYPE INFERENCE (100% UNAMBIGUOUS PARSING)
        # ======================================================================
        numbers, reason = _parse_numbers(present)
        if reason:
            # Column looks numeric but has ambiguous/mixed formatting -> warn and keep safe as string
            skipped.append((col, reason))
            continue
        if numbers is not None:
            # Reindex onto the full DataFrame index so sentinel positions naturally become NaN
            df[col] = numbers.reindex(df.index)
            converted.append((col, old_dtype, str(df[col].dtype)))
            continue

        # ======================================================================
        # 5. DATETIME TYPE INFERENCE (ISO YYYY-MM-DD + EUROPEAN DD/MM/YYYY)
        # ======================================================================
        # Rewrite European DD/MM/YYYY (or DD-MM-YYYY) dates to unambiguous ISO YYYY-MM-DD
        # while preserving any trailing timestamp (e.g., "03/04/2026 09:15:00" -> "2026-04-03 09:15:00").
        s_dates = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"^(\d{2})[/-](\d{2})[/-](\d{4})", r"\3-\2-\1", regex=True)
        )
        date_test = pd.to_datetime(s_dates, errors="coerce", format="mixed")

        # Identify real non-null, non-sentinel values
        is_real = df[col].notna() & ~df[col].astype(str).str.strip().str.lower().isin(
            _SENTINELS
        )
        real_count = int(is_real.sum())
        parsed = int(date_test[is_real].notna().sum())

        if real_count > 0 and parsed == real_count:
            # 100% of real values parsed cleanly as dates -> safe to convert
            df[col] = date_test.where(is_real)
            converted.append((col, old_dtype, str(df[col].dtype)))
        elif real_count > 0 and (parsed / real_count) >= 0.8:
            # Mostly dates, but contains non-sentinel text (e.g., "to confirm") -> warn instead of losing data
            bad = df.loc[is_real & date_test.isna(), col].head(3).tolist()
            skipped.append((col, f"unreadable date(s): {bad}"))

    # ==========================================================================
    # 6. FORMAT CONVERSION SUMMARY & TIMER
    # ==========================================================================
    print("\n🔄 === Format Conversion Summary ===")
    for col, reason in skipped:
        print(f"  ⚠️ {col:<25} : left unchanged, {reason}")
    if len(converted) == 0 and not skipped:
        print("  ✅ All column formats are already consistent.")
    else:
        for col, old_t, new_t in converted:
            print(f"  • {col:<25} : {old_t} --> {new_t}")

    elapsed = time.perf_counter() - start_time
    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

    return df

import re
import time

import pandas as pd

_SENTINELS = {"error", "unknown", "n/a", "na", "none", "null", "nan", "-", "?", ""}
_PLAIN = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?")
_GROUPED = re.compile(r"[+-]?\d{1,3}(([.,])\d{3})(\2\d{3})*([.,]\d+)?")


def _decimal_hint(value: str, has_eu_currency: bool = False) -> str | None:
    """Determines decimal separator: ',', '.', '?' (ambiguous), or None."""
    seps = [c for c in value if c in ".,"]
    if not seps:
        return None
    if len(set(seps)) == 2:
        return seps[-1]
    if len(seps) > 1:
        return "." if seps[0] == "," else ","
    head, tail = value.lstrip("+-").split(seps[0])
    # Single separator followed by 3 digits: "1,250" is always ambiguous;
    # "1.250 €" with a European currency symbol is also ambiguous (1250 € vs 1.25 €).
    if len(tail) == 3 and 1 <= len(head) <= 3 and head != "0":
        if seps[0] == "," or has_eu_currency:
            return "?"
    return seps[0]


def _parse_numbers(
    values: pd.Series, has_eu_currency: bool = False
) -> tuple[pd.Series | None, str | None]:
    """Parses clean numeric strings safely without guessing ambiguous separators."""
    if not all(_PLAIN.fullmatch(v) or _GROUPED.fullmatch(v) for v in values):
        return None, None
    hints = {_decimal_hint(v, has_eu_currency) for v in values}
    proven = hints & {".", ","}
    if len(proven) > 1:
        return None, "mixed decimal separators"
    if proven:
        decimal = proven.pop()
    elif "?" in hints:
        return None, "ambiguous separator (decimal or thousands?)"
    else:
        decimal = "."
    thousands = "," if decimal == "." else "."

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
    Safely infers numeric (including €, $, £, ¥) and datetime columns while protecting
    leading-zero IDs, international phone numbers, hybrid SKUs, and ambiguous formats.
    """
    start_time = time.perf_counter()
    if exclude is None:
        exclude = []

    df = df.copy()
    converted = []
    skipped = []

    # Work by position so that duplicate column names are converted too
    names = list(df.columns)
    df.columns = range(len(names))

    for col in df.columns:
        if (
            names[col] in exclude
            or not pd.api.types.is_string_dtype(df[col])
            or df[col].isna().all()
        ):
            continue

        old_dtype = str(df[col].dtype)

        # Protect leading-zero codes ("06000", "00142") and international phone numbers ("+33612345678")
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

        raw_non_null = df[col].dropna().astype(str)
        # Detect if European currency symbols (€, £, â‚¬, Â£) are present to guard against "1.250 €"
        has_eu_currency = raw_non_null.str.contains(r"[€£]|â‚¬|Â£", regex=True).any()

        cleaned_num = raw_non_null.str.replace(r"[€$£¥\s\xa0]|â‚¬|Â£", "", regex=True)
        present = cleaned_num[~cleaned_num.str.lower().isin(_SENTINELS)]
        if len(present) == 0:
            continue

        # Numeric inference
        numbers, reason = _parse_numbers(present, has_eu_currency=has_eu_currency)
        if reason:
            skipped.append((names[col], reason))
            continue
        if numbers is not None:
            df[col] = numbers.reindex(df.index)
            converted.append((names[col], old_dtype, str(df[col].dtype)))
            continue

        # Datetime inference:
        # 1. Rewrite 1-or-2-digit European dates ("5/6/2026" or "05/06/2026") to ISO "2026-06-05"
        s_dates = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(
                r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})",
                lambda m: f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}",
                regex=True,
            )
        )
        # 2. Require a 4-digit year (\d{4}) so partial strings like "March 5" never fabricate year 0001
        has_year = s_dates.str.contains(r"\b\d{4}\b", regex=True)
        date_test = pd.to_datetime(
            s_dates.where(has_year), errors="coerce", format="mixed"
        )

        is_real = df[col].notna() & ~df[col].astype(str).str.strip().str.lower().isin(
            _SENTINELS
        )
        real_count = int(is_real.sum())
        parsed = int(date_test[is_real].notna().sum())

        if real_count > 0 and parsed == real_count:
            df[col] = date_test.where(is_real)
            converted.append((names[col], old_dtype, str(df[col].dtype)))
        elif real_count > 0 and (parsed / real_count) >= 0.8:
            bad = df.loc[is_real & date_test.isna(), col].head(3).tolist()
            skipped.append((names[col], f"unreadable date(s): {bad}"))
        elif (
            real_count > 0
            and df.loc[is_real, col]
            .astype(str)
            .str.strip()
            .str.match(r"\d{1,2}[/-]\d{1,2}[/-]\d{4}")
            .mean()
            >= 0.8
        ):
            bad = df.loc[is_real & date_test.isna(), col].head(3).tolist()
            skipped.append(
                (names[col], f"unreadable date(s), US MM/DD/YYYY? {bad}")
            )

    df.columns = names

    print("\n🔄 === Format Conversion Summary ===")
    for col, reason in skipped:
        print(f"  ⚠️ {str(col):<25} : left unchanged, {reason}")
    if len(converted) == 0 and not skipped:
        print("  ✅ All column formats are already consistent.")
    else:
        for col, old_t, new_t in converted:
            print(f"  • {str(col):<25} : {old_t} --> {new_t}")

    print(f"\n⏱️ Done in {time.perf_counter() - start_time:.2f}s")
    print("-" * 40 + "\n")

    return df

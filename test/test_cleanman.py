import numpy as np
import pandas as pd
import pytest

import cleanman as bold


# ==============================================================================
# 1. TESTS FOR struct() — HEADER NORMALIZATION & EMPTY STRUCTURE REMOVAL
# ==============================================================================
def test_struct_snake_case_and_empty_removal():
    """Verify snake_case header conversion and automatic removal of 100% empty rows/columns."""
    df = pd.DataFrame(
        {
            " ID-Client ": ["001", "002", np.nan],
            "Ville-de-Résidence": ["Hyères", "Paris", np.nan],
            "Colonne_Vide": [np.nan, np.nan, np.nan],
        }
    )
    res = bold.struct(df)

    # Headers must be lowercase ASCII snake_case, and the 100% empty column must be dropped
    assert list(res.columns) == ["id_client", "ville_de_residence"]
    # The 3rd row (all NaN) must be dropped, leaving 2 valid rows
    assert len(res) == 2


def test_struct_keep_empty_when_disabled():
    """Verify that empty rows and columns are preserved when drop flags are set to False."""
    df = pd.DataFrame(
        {
            "Colonne Vide": [np.nan, np.nan],
        }
    )
    res = bold.struct(df, drop_empty_cols=False, drop_empty_rows=False)

    assert res.shape == (2, 1)
    assert list(res.columns) == ["colonne_vide"]


# ==============================================================================
# 2. TESTS FOR format() — SMART TYPE & CURRENCY INFERENCE WITH SAFEGUARDS
# ==============================================================================
@pytest.mark.parametrize(
    "identifier", ["06000", "00142", "+33612345678", "+442079460958"]
)
def test_format_protects_identifiers_and_phones(identifier):
    """Ensure postal codes, leading-zero IDs, and international phone numbers stay strings."""
    df = pd.DataFrame({"code": [identifier, "83400"]})
    res = bold.format(df)

    assert pd.api.types.is_string_dtype(res["code"])
    assert res["code"].iloc[0] == identifier


@pytest.mark.parametrize(
    "raw_prices,expected",
    [
        (["12,50 €", "1 250,00 €", "8,00 €"], [12.50, 1250.00, 8.00]),
        (["$45.00", "$1,250.50", "$10.00"], [45.00, 1250.50, 10.00]),
        (["£19.99", "£5.00", "£100.00"], [19.99, 5.00, 100.00]),
    ],
)
def test_format_parses_currencies(raw_prices, expected):
    """Verify parsing of European (€, comma decimal) and US/UK ($, £, comma thousand) currencies."""
    df = pd.DataFrame({"price": raw_prices})
    res = bold.format(df)

    assert pd.api.types.is_float_dtype(res["price"])
    assert res["price"].tolist() == expected


def test_format_parses_mixed_dates_and_coerces_errors():
    """Verify mixed ISO/European date parsing and sentinel coercion ('ERROR', 'UNKNOWN' -> NaN)."""
    df = pd.DataFrame(
        {
            "date_col": [
                "2026-05-12",
                "25/12/2026",
                "01/01/2023",
                "UNKNOWN",
                "14/07/2026",
            ],
            "qty": ["2", "5", "ERROR", "3", "1"],
        }
    )
    res = bold.format(df)

    # Mixed dates must convert to datetime64 with 'UNKNOWN' coerced to NaT
    assert pd.api.types.is_datetime64_any_dtype(res["date_col"])
    assert res["date_col"].isna().sum() == 1

    # Numeric strings with 'ERROR' sentinel must convert to float64 with 1 NaN
    assert pd.api.types.is_float_dtype(res["qty"])
    assert res["qty"].isna().sum() == 1


def test_format_respects_exclude():
    """Verify that columns listed in `exclude` are left untouched."""
    df = pd.DataFrame({"year_str": ["2024", "2025"], "amount": ["10", "20"]})
    res = bold.format(df, exclude=["year_str"])

    assert pd.api.types.is_string_dtype(res["year_str"])
    assert pd.api.types.is_integer_dtype(res["amount"])


def test_format_preserves_mixed_alphanumeric_skus():
    """Ensure hybrid SKU columns (mostly numeric + occasional text codes) remain strings."""
    # Simulate 99 numeric SKUs + 1 text SKU (e.g., BottleNeck gift-card product code)
    skus = [str(10000 + i) for i in range(99)] + ["GIFT-999"]
    df = pd.DataFrame({"sku": skus})
    res = bold.format(df)

    # Must stay string automatically without needing `exclude=["sku"]`
    assert pd.api.types.is_string_dtype(res["sku"])
    assert "GIFT-999" in res["sku"].values


# ==============================================================================
# 3. TESTS FOR text() — ACCENTS, ACRONYMS, SENTINELS & CATEGORICALS
# ==============================================================================
def test_text_accents_acronyms_and_nan_preservation():
    """Verify accent stripping, acronym dot collapsing, casing, and NaN preservation."""
    df = pd.DataFrame(
        {
            "city": ["  hyères ", "München", "A Coruña", "SAINT-ÉTIENNE", np.nan],
            "org": ["U.S.A.", "s.n.c.f.", "O.T.A.N.", "nasa ", np.nan],
        }
    )
    res = bold.text(df, "city", case="title")
    res = bold.text(res, "org", case="upper")

    assert res["city"].iloc[:4].tolist() == [
        "Hyeres",
        "Munchen",
        "A Coruna",
        "Saint Etienne",
    ]
    # Original NaN must remain NaN rather than becoming the string "Nan"
    assert pd.isna(res["city"].iloc[4])
    assert res["org"].iloc[:4].tolist() == ["USA", "SNCF", "OTAN", "NASA"]


def test_text_sentinel_na_values_and_category():
    """Verify explicit sentinel conversion to pd.NA, category handling, and case=None trimming."""
    df = pd.DataFrame(
        {
            "status": pd.Series(
                ["Validé", "ERROR", "UNKNOWN", "En cours"], dtype="category"
            ),
            "ref_id": [" 00142 ", " 00999 ", "00001", "00500"],
        }
    )
    res = bold.text(df, "status", case="title", na_values=["ERROR", "UNKNOWN"])
    res = bold.text(res, "ref_id", case=None)

    assert res["status"].isna().sum() == 2
    assert res["status"].iloc[0] == "Valide"
    # case=None must trim whitespace while preserving leading zeros
    assert res["ref_id"].tolist() == ["00142", "00999", "00001", "00500"]


# ==============================================================================
# 4. TESTS FOR fill() — MEDIAN / MODE IMPUTATION & SAFE SKIPPING
# ==============================================================================
def test_fill_median_mode_and_skip_dates_and_empty():
    """Verify median/mode imputation while safely skipping datetimes and 100% empty columns."""
    df = pd.DataFrame(
        {
            "num": [
                10.0,
                20.0,
                1000.0,
                np.nan,
            ],  # Median = 20.0 (unaffected by 1000.0 outlier)
            "cat": ["Paris", "Paris", "Lyon", np.nan],  # Mode = "Paris"
            "dt": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", pd.NaT]),
            "all_nan": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    res = bold.fill(df)

    assert res["num"].iloc[3] == 20.0
    assert res["cat"].iloc[3] == "Paris"
    # Datetime NaT and 100% empty columns must remain untouched
    assert pd.isna(res["dt"].iloc[3])
    assert res["all_nan"].isna().all()


# ==============================================================================
# 5. TESTS FOR scan() & join() — CONSOLE AUDITS & SQL KEY DISCOVERY
# ==============================================================================
def test_scan_runs_without_error(capsys):
    """Verify that scan() prints all expected audit sections without crashing."""
    df = pd.DataFrame(
        {
            "id": ["A", "B", "B"],
            "val": [10.0, 12.0, 500.0],
            "empty": [np.nan, np.nan, np.nan],
        }
    )
    bold.scan(df)
    captured = capsys.readouterr().out

    assert "DATA FRAME SCAN" in captured
    assert "Exact Duplicates" in captured
    assert "Outlier Detection" in captured


def test_join_detects_pk_fk_relationship(capsys):
    """Verify N:1 PK/FK discovery across differently named columns and match-rate calculation."""
    customers = pd.DataFrame(
        {
            "id": ["C01", "C02", "C03"],
            "city": ["Hyeres", "Paris", "Lyon"],
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": ("O1", "O2", "O3", "O4"),
            "client_id": [
                "C01",
                "C02",
                "C01",
                "C99",
            ],  # 2 unique keys matched out of 3 (66.7%)
        }
    )
    bold.join(orders, customers, name1="orders", name2="customers")
    captured = capsys.readouterr().out

    assert "orders.client_id <---> customers.id" in captured
    assert "N:1" in captured
    assert "66.7%" in captured


def test_join_detects_near_unique_pk_and_warns(capsys):
    """Verify near-unique PK detection (<= 5% NaN) alongside PK and unmatched-key warnings."""
    liaison = pd.DataFrame({"id_web": ["101", "102", "999"]})
    web = pd.DataFrame(
        {
            "sku": [
                "101",
                "102",
                "103",
                "104",
                "105",
                "106",
                "107",
                "108",
                "109",
                "110",
                "111",
                "112",
                "113",
                "114",
                "115",
                "116",
                "117",
                "118",
                "119",
                np.nan,
            ]
        }
    )  # 1 NaN out of 20 rows (5.0%) -> triggers PK Warning + 33.3% unmatched FK note
    bold.join(liaison, web, name1="liaison", name2="web")
    captured = capsys.readouterr().out

    assert "liaison.id_web <---> web.sku" in captured
    assert "PK Warning" in captured
    assert "33.3% unmatched foreign keys" in captured


def test_date_values():
    res = bold.format(pd.DataFrame({"d": ["2026-05-12", "03/04/2026"]}))
    assert res["d"].tolist() == [pd.Timestamp("2026-05-12"), pd.Timestamp("2026-04-03")]


def test_unique_headers():
    res = bold.struct(pd.DataFrame({"Prix €": [1], "Prix $": [2]}))
    assert res.columns.is_unique


def test_ligatures():
    res = bold.text(pd.DataFrame({"a": ["sœur"]}), "a", case="lower")
    assert res["a"].iloc[0] == "soeur"


def test_input_not_mutated():
    df = pd.DataFrame({"n": [1.0, None, 3.0]})
    before = df.copy()
    bold.fill(df)
    pd.testing.assert_frame_equal(df, before)


# ==============================================================================
# 7. EXTREME EDGE-CASE & TORTURE TESTS (ROAD TO v1.0.0)
# ==============================================================================
def test_empty_dataframe_does_not_crash():
    """Ensure 0-row and 0-column DataFrames never trigger ZeroDivisionError."""
    empty_rows = pd.DataFrame(columns=["a", "b"])
    empty_all = pd.DataFrame()

    bold.scan(empty_rows)
    bold.scan(empty_all)
    assert bold.struct(empty_rows).empty
    assert bold.format(empty_rows).empty
    assert bold.text(empty_rows, "a").empty
    assert bold.fill(empty_rows).empty
    bold.join(empty_rows, empty_all)


def test_struct_sanitizes_symbol_only_headers():
    """Ensure headers made only of symbols/spaces ('---', '   ', '€') become valid column names."""
    df = pd.DataFrame([[1, 2, 3]], columns=["---", "   ", "€"])
    res = bold.struct(df)
    assert all(len(c.strip("_")) > 0 for c in res.columns)
    assert len(res.columns) == len(set(res.columns))


def test_format_signed_numbers_and_timestamps():
    """Verify signed decimals ('+15.83', '-4.20') and mixed timestamps with hours parse cleanly."""
    df = pd.DataFrame(
        {
            "delta": ["+15.83", "-4.20", "0.00", "N/A"],
            "ts": [
                "03/04/2026 09:15:00",
                "2026-05-12 18:30:00",
                "UNKNOWN",
                "25/12/2026 00:00:00",
            ],
        }
    )
    res = bold.format(df)
    assert pd.api.types.is_float_dtype(res["delta"])
    assert res["delta"].iloc[0] == 15.83
    assert pd.api.types.is_datetime64_any_dtype(res["ts"])
    assert res["ts"].iloc[0] == pd.Timestamp("2026-04-03 09:15:00")


# ==============================================================================
# 8. HARDENING & FALSE-POSITIVE PROTECTION TESTS (ROAD TO v1.0.0)
# ==============================================================================
def test_format_european_thousands_and_ambiguous_comma(capsys):
    """Verify '1.250,50 €' parses to 1250.5 while ambiguous '1,250' triggers a safe warning."""
    df = pd.DataFrame(
        {
            "eu_price": ["1.250,50 €", "2.500,00 €", "10,00 €", "5,50 €", "100,00 €"],
            "ambiguous": ["1,250", "2,500", "3,750", "4,125", "5,000"],
            "mixed_bad_date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
                "to confirm",
            ],
        }
    )
    res = bold.format(df)
    captured = capsys.readouterr().out

    assert res["eu_price"].iloc[:2].tolist() == [1250.50, 2500.00]
    assert pd.api.types.is_string_dtype(res["ambiguous"])
    assert "ambiguous separator" in captured
    assert pd.api.types.is_string_dtype(res["mixed_bad_date"])
    assert "unreadable date(s)" in captured


def test_fill_nullable_int64_and_boolean():
    """Verify nullable Int64 with non-integer median upcasts cleanly and booleans use mode."""
    df = pd.DataFrame(
        {
            "qty": pd.Series([1, 2, pd.NA], dtype="Int64"),
            "active": pd.Series([True, True, False, pd.NA], dtype="boolean"),
        }
    )
    res = bold.fill(df)

    assert res["qty"].iloc[2] == 1.5
    assert res["active"].iloc[3] == True


def test_struct_cascading_header_collisions():
    """Verify ['a', 'A', 'a_1'] resolves to ['a', 'a_1', 'a_1_1'] without collisions."""
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "A", "a_1"])
    res = bold.struct(df)
    assert list(res.columns) == ["a", "a_1", "a_1_1"]


def test_text_protects_emails_cyrillic_and_acronyms_in_title_case():
    """Verify emails, Cyrillic text, and acronyms remain intact even with case='title'."""
    df = pd.DataFrame(
        {
            "email": ["  jean.dupont@mail.com  "],
            "cyrillic": ["  Москва  "],
            "acronym": ["U.S.A."],
            "sentinel": ["N/A"],
        }
    )
    res = bold.text(
        df,
        ["email", "cyrillic", "acronym", "sentinel"],
        case="title",
        na_values=["N/A"],
    )

    assert res["email"].iloc[0] == "jean.dupont@mail.com"
    assert res["cyrillic"].iloc[0] == "Москва"
    assert res["acronym"].iloc[0] == "USA"
    assert pd.isna(res["sentinel"].iloc[0])


def test_join_flags_low_name_similarity_to_verify(capsys):
    """Verify overlapping numbers with unrelated column names trigger '❓ TO VERIFY'."""
    orders = pd.DataFrame({"order_id": ["O1", "O2", "O3"], "quantity": [1, 2, 3]})
    customers = pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]})

    bold.join(orders, customers, name1="orders", name2="customers")
    captured = capsys.readouterr().out
    assert "❓ TO VERIFY" in captured


def test_fill_protects_float_promoted_ids():
    """Ensure [1, 2, None, 4] in an ID column is never imputed with a duplicate median."""
    df = pd.DataFrame(
        {"customer_id": [1, 2, None, 4], "price": [10.0, None, 30.0, 40.0]}
    )
    res = bold.fill(df)
    assert res["customer_id"].isna().sum() == 1
    assert res["price"].iloc[1] == 30.0


def test_join_ignores_round_floats_with_nan(capsys):
    """Ensure round float amounts with NaNs ([1.0, 2.0, None]) are not treated as PKs."""
    df1 = pd.DataFrame({"id": [1, 2, 3]})
    df2 = pd.DataFrame({"round_price": [1.0, 2.0, None]})
    bold.join(df1, df2)
    assert "round_price" not in capsys.readouterr().out


def test_join_no_duplicate_1to1_and_supports_named_fk_with_nan(capsys):
    """Ensure 1:1 relations are printed once and FKs like 'client' with NaNs are detected."""
    clients = pd.DataFrame({"client": [1, 2, 3]})
    orders = pd.DataFrame({"order_id": ["O1", "O2", "O3"], "client": [1, 2, None]})
    bold.join(orders, clients, name1="orders", name2="customers")
    out = capsys.readouterr().out
    assert out.count("orders.client <---> customers.client") == 1
    assert "✅ orders.client <---> customers.client" in out


def test_join_detects_manager_id_with_nan(capsys):
    """Ensure whole-word measure matching does not block 'manager_id' (contains 'age') with NaNs."""
    managers = pd.DataFrame({"manager_id": [1, 2, 3]})
    employees = pd.DataFrame({"emp_id": ["E1", "E2", "E3"], "manager_id": [1, None, 2]})
    bold.join(employees, managers, name1="employees", name2="managers")
    out = capsys.readouterr().out
    assert "✅ employees.manager_id <---> managers.manager_id" in out


def test_text_keeps_amounts_and_units():
    values = ["-12,5 €", "$100", "3,5 kg", "-5 °C"]
    res = bold.text(pd.DataFrame({"a": values}), "a")
    assert res["a"].tolist() == values


def test_join_accepts_integer_and_duplicate_column_names():
    bold.join(pd.DataFrame([[1], [2]]), pd.DataFrame([[1], [2]]))
    bold.join(pd.DataFrame([[1, 2]], columns=["a", "a"]), pd.DataFrame({"a": [1]}))


def test_duplicate_columns_in_fill_format_text():
    df = pd.DataFrame([["1", None], ["2", "3"]], columns=["a", "a"])
    out = bold.format(df)
    assert list(out.columns) == ["a", "a"]
    assert all(pd.api.types.is_numeric_dtype(t) for t in out.dtypes)
    assert bold.fill(out).isna().sum().sum() == 0
    words = pd.DataFrame([["paul", "anne"]], columns=["a", "a"])
    assert bold.text(words, "a").iloc[0].tolist() == ["Paul", "Anne"]


def test_format_warns_on_us_dates(capsys):
    res = bold.format(pd.DataFrame({"d": ["12/25/2026", "12/31/2026"]}))
    assert res["d"].tolist() == ["12/25/2026", "12/31/2026"]
    assert "unreadable date(s)" in capsys.readouterr().out


def test_scan_html_report_default_and_disable(tmp_path, monkeypatch):
    """Verify scan() creates 'audit.html' by default and skips file creation when report=False."""
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"id": ["A", "A", "B"], "val": [10.0, 10.0, 500.0]})

    # 1. Default behavior creates audit.html without opening a browser during tests
    bold.scan(df, open_browser=False)
    default_report = tmp_path / "audit.html"
    assert default_report.exists()
    html = default_report.read_text(encoding="utf-8")
    assert "CleanMan" in html
    assert "Rows 0 &amp; 1" in html

    # 2. Passing report=False or report="False" disables file output
    default_report.unlink()
    bold.scan(df, report=False, open_browser=False)
    bold.scan(df, report="False", open_browser=False)
    assert not default_report.exists()


def test_fill_specific_cols():
    """Verify fill(..., cols=...) only imputes requested columns and leaves others untouched."""
    df = pd.DataFrame(
        {
            "price": [10.0, 20.0, None],
            "city": ["Hyeres", "Hyeres", None],
            "other_num": [1.0, 5.0, None],
        }
    )

    res = bold.fill(df, cols=["price", "city"])
    assert res["price"].isna().sum() == 0
    assert res["price"].iloc[2] == 15.0
    assert res["city"].isna().sum() == 0
    assert res["city"].iloc[2] == "Hyeres"
    # Unselected column must retain its NaN
    assert res["other_num"].isna().sum() == 1


def test_fill_protects_key_and_ref_and_warns_unknown_col(capsys):
    """Verify fill() protects 'key'/'ref' columns and warns if a requested column does not exist."""
    df = pd.DataFrame(
        {
            "ref": [1.0, 3.0, None],
            "client_key": [10.0, 30.0, None],
            "price": [10.0, 20.0, None],
        }
    )

    res = bold.fill(df, cols=["price", "pricee"])
    out = capsys.readouterr().out
    assert "Column 'pricee' not found" in out
    assert res["price"].isna().sum() == 0
    assert res["ref"].isna().sum() == 1
    assert res["client_key"].isna().sum() == 1

    # Also verify global fill(df) never imputes 'ref' or 'client_key'
    res_all = bold.fill(df)
    assert res_all["ref"].isna().sum() == 1
    assert res_all["client_key"].isna().sum() == 1

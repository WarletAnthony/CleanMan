import numpy as np
import pandas as pd
import pytest

import cleanman as bold


# ==============================================================================
# 1. TESTS POUR struct()
# ==============================================================================
def test_struct_snake_case_and_empty_removal():
    df = pd.DataFrame(
        {
            " ID-Client ": ["001", "002", np.nan],
            "Ville-de-Résidence": ["Hyères", "Paris", np.nan],
            "Colonne_Vide": [np.nan, np.nan, np.nan],
        }
    )
    res = bold.struct(df)
    assert list(res.columns) == ["id_client", "ville_de_residence"]
    assert len(res) == 2  # La 3e ligne 100 % vide a bien été supprimée


def test_struct_keep_empty_when_disabled():
    df = pd.DataFrame(
        {
            "Colonne Vide": [np.nan, np.nan],
        }
    )
    res = bold.struct(df, drop_empty_cols=False, drop_empty_rows=False)
    assert res.shape == (2, 1)
    assert list(res.columns) == ["colonne_vide"]


# ==============================================================================
# 2. TESTS POUR format()
# ==============================================================================
@pytest.mark.parametrize(
    "identifier", ["06000", "00142", "+33612345678", "+442079460958"]
)
def test_format_protects_identifiers_and_phones(identifier):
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
    df = pd.DataFrame({"price": raw_prices})
    res = bold.format(df)
    assert pd.api.types.is_float_dtype(res["price"])
    assert res["price"].tolist() == expected


def test_format_parses_mixed_dates_and_coerces_errors():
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
    assert pd.api.types.is_datetime64_any_dtype(res["date_col"])
    assert res["date_col"].isna().sum() == 1
    assert pd.api.types.is_float_dtype(res["qty"])
    assert res["qty"].isna().sum() == 1


def test_format_respects_exclude():
    df = pd.DataFrame({"year_str": ["2024", "2025"], "amount": ["10", "20"]})
    res = bold.format(df, exclude=["year_str"])
    assert pd.api.types.is_string_dtype(res["year_str"])
    assert pd.api.types.is_integer_dtype(res["amount"])


# ==============================================================================
# 3. TESTS POUR text()
# ==============================================================================
def test_text_accents_acronyms_and_nan_preservation():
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
    assert pd.isna(res["city"].iloc[4])
    assert res["org"].iloc[:4].tolist() == ["USA", "SNCF", "OTAN", "NASA"]


def test_text_sentinel_na_values_and_category():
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
    assert res["ref_id"].tolist() == ["00142", "00999", "00001", "00500"]


# ==============================================================================
# 4. TESTS POUR fill()
# ==============================================================================
def test_fill_median_mode_and_skip_dates_and_empty():
    df = pd.DataFrame(
        {
            "num": [10.0, 20.0, 1000.0, np.nan],  # Médiane = 20.0
            "cat": ["Paris", "Paris", "Lyon", np.nan],  # Mode = "Paris"
            "dt": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", pd.NaT]),
            "all_nan": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    res = bold.fill(df)

    assert res["num"].iloc[3] == 20.0
    assert res["cat"].iloc[3] == "Paris"
    assert pd.isna(res["dt"].iloc[3])  # Les dates NaT ne sont pas inventées
    assert res["all_nan"].isna().all()  # Les colonnes 100 % vides ne font pas planter


# ==============================================================================
# 5. TESTS POUR scan() & join()
# ==============================================================================
def test_scan_runs_without_error(capsys):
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
    customers = pd.DataFrame(
        {
            "id": ["C01", "C02", "C03"],
            "city": ["Hyeres", "Paris", "Lyon"],
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": ("O1", "O2", "O3", "O4"),
            "client_id": ["C01", "C02", "C01", "C99"],  # 66.7 % match (2/3)
        }
    )
    bold.join(orders, customers, name1="orders", name2="customers")
    captured = capsys.readouterr().out
    assert "orders.client_id <---> customers.id" in captured
    assert "N:1" in captured
    assert "66.7%" in captured

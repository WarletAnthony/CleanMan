# 🧼 CleanMan

[![PyPI version](https://img.shields.io/pypi/v/cleanman)](https://pypi.org/project/cleanman/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Feedback & Issues](https://img.shields.io/badge/Feedback-Open%20an%20Issue-orange)](https://github.com/WarletAnthony/CleanMan/issues)

**Because Data Analysts spend 80% of their time cleaning messy datasets instead of analyzing them.**

`cleanman` is a lightweight Python toolkit built on top of `pandas` to audit your DataFrames in milliseconds, scrub messy columns effortlessly, and discover SQL-ready joins — all with clean, timed console reports and zero heavy dependencies.

---

## ✨ Why CleanMan?

* **⚡ Instant Console & Browser Reports:** Get clear, timed (`⏱️ Done in 0.02s`) visual audits in your terminal **and** an automatic, self-contained **3-tab HTML report (`audit.html`)** opened straight in your browser (with zero heavy rendering libraries).
* **🛡️ Safe by Design:** Protects leading-zero identifiers (`"001"`, postal codes `"06000"`), international phone numbers (`"+33612345678"`), and original `NaN` values without silent destructive overwrites.
* **🌍 Real-World Ready:** Handles European & US currencies (`"1 250,50 €"`, `"$45.00"`), mixed ISO/European dates (`"25/12/2026"` & `"2026-12-27"`), diacritics (`"München"`, `"Hyères"`), acronyms (`"U.S.A."`), and `category` columns.
* **🔗 SQL Join Discovery:** Automatically detects Primary Keys (`PK`) and Foreign Keys (`FK`) across two DataFrames, checks type compatibility, computes match rates, and recommends `LEFT` vs `INNER JOIN`.
* **🪶 Featherweight:** Built with zero heavy dependencies (only `pandas`), running in milliseconds on tens of thousands of rows.

---

## 🚀 Installation

Requires Python 3.10+ and pandas 2.0+.

```bash
pip install cleanman
```

---

## ⚡ Quick Start (Reproducible Example)

Import `cleanman` (we recommend `import cleanman as bold` for maximum cleaning power):

```python
import pandas as pd
import cleanman as bold

# 1. Run a complete visual health check before touching anything
bold.scan(df)

# 2. Standardize headers to snake_case & drop 100% empty rows/columns
df = bold.struct(df)

# 3. Auto-detect numeric (including €, $, £) and datetime columns safely
df = bold.format(df)

# 4. Scrub accents, acronyms, casing, and explicit sentinel tokens
df = bold.text(df, ["city", "category"], case="title", na_values=["ERROR", "UNKNOWN"])

# 5. Impute remaining missing values (median for numbers, mode for text)
df = bold.fill(df)

# 6. Verify the spotless result
bold.scan(df)
```

---

## 🛠 Core Arsenal ( v1.2.5)

| Command | Role | What It Does |
| :--- | :--- | :--- |
| **`bold.scan(df)`** | **Audit & HTML** | Prints shape, column types, `min` / `med` / `mean` / `max` stats, exact duplicates, missing values (`NaN`), empty structures, and IQR outliers — **and opens a 3-tab HTML report (`audit.html`)** in your browser. |
| **`bold.struct(df)`** | **Structure** | Standardizes column headers to `snake_case` (Latin accents removed, other alphabets kept) and removes 100% empty rows and columns. |
| **`bold.format(df)`** | **Types** | Converts string numbers, currencies (`€`, `$`, `£`), and mixed dates to `int64` / `float64` / `datetime64`, while protecting leading-zero IDs and `+` phone numbers. |
| **`bold.text(df, cols)`** | **Text** | Strips Latin accents, keeps amounts, units, `C++` / `C#`, preserves acronyms (`U.S.A.` → `USA`) and decimals, standardizes casing (`title`, `upper`, `lower`, `None`), and converts explicit `na_values` to `pd.NA`. |
| **`bold.fill(df)`** | **Impute** | Fills missing numeric values with the **median** and text/categorical values with the **mode** (skips `datetime64`, 100% empty columns and identifier-like columns such as `id`, `customer_id`, `sku`). |
| **`bold.join(df1, df2)`** | **SQL Prep** | Discovers candidate Primary Keys (`NOT NULL` + `UNIQUE`) and Foreign Keys via set intersection & lexical similarity, reporting cardinality (`1:1`, `N:1`, `1:N`) and match rate (`%`). |


---

## 🔍 Detailed Usage & Console Previews

### 1. Instant Data Audit (`bold.scan`)
Get a structured, spaced overview of any DataFrame in a single line (supports `exclude` list and custom `iqr_factor`):

```python
bold.scan(df, iqr_factor=1.5, exclude=["transaction_id"])
```

```text
==================================================
                🧼 DATA FRAME SCAN                 
==================================================

📐 Shape: 10000 rows x 8 columns

          📋 === Columns & Types ===          

  • transaction_id            : str        (e.g., TXN_1961373)
  • item                      : str        (e.g., Coffee)
  • quantity                  : float64    | min=1, med=3, mean=3, max=5
  • price_per_unit            : float64    | min=1, med=3, mean=3, max=5
  • total_spent               : float64    | min=1, med=8, mean=8.9, max=25
  • payment_method            : str        (e.g., Credit Card)
  • location                  : str        (e.g., Takeaway)
  • transaction_date          : datetime64[us] (e.g., 2023-09-08 00:00:00)

          👯 === Exact Duplicates ===         

 ✅ No exact duplicates found.

       🕳️ === Missing Values (NaN) ===       

  ⚠️ transaction_date          : 460 missing (4.6%)

   📈 === Outlier Detection (IQR, 1.5x) ===   

  ⚠️ total_spent               : 259 outlier(s) -> [25.0, 25.0, 25.0, 25.0, 25.0] ...

⏱️ Done in 0.02s
----------------------------------------
```

By default, `bold.scan(df)` also generates **`audit.html`** and opens it automatically in your browser (pass `report=False` to disable, or `IQR=2.0` to adjust sensitivity):


![CleanMan 3-Tab HTML Audit Report](https://raw.githubusercontent.com/WarletAnthony/CleanMan/main/docs/audit_preview.png)

![CleanMan 3-Tab HTML Audit Report](https://raw.githubusercontent.com/WarletAnthony/CleanMan/main/docs/duplicates.png)

![CleanMan 3-Tab HTML Audit Report](https://raw.githubusercontent.com/WarletAnthony/CleanMan/main/docs/Outliers.png)

![CleanMan 3-Tab HTML Audit Report](https://raw.githubusercontent.com/WarletAnthony/CleanMan/main/docs/image.png)

---

### 2. Structure & Header Cleanup (`bold.struct`)
Turns messy headers (`" ID-Client "`, `"Ville-de-Résidence"`) into SQL/Python-ready `snake_case` (`id_client`, `ville_de_residence`) and sweeps away 100% empty rows and columns:

```python
df = bold.struct(df, drop_empty_cols=True, drop_empty_rows=True)
```

---

### 3. Smart Type & Currency Inference (`bold.format`)
Automatically parses numeric strings (including European `"1 250,50 €"` and US `"$1,250.00"` formats) and mixed date formats (day first; US `MM/DD/YYYY` dates are not converted), while keeping leading-zero codes (`"06000"`, `"00142"`) and phone numbers (`"+33612345678"`) safely untouched:

```python
df = bold.format(df, exclude=["custom_code"])
```

---

### 4. Text Standardization (`bold.text`)
Eliminate hidden duplicate categories caused by inconsistent casing, accents, punctuation, or extra spaces across one or multiple columns, with a transparent **Before → After** summary:

```python
df = bold.text(df, ["city", "segment"], case="title")
df = bold.text(df, "country_code", case="upper", na_values=["ERROR", "UNKNOWN"])
df = bold.text(df, "client_ref", case=None)  # Trims spaces (" 00142 " -> "00142")
```

```text
--- Text Cleaning Summary ('city') ---
  3 row(s) standardized:

    • '  hyères '        -->  'Hyeres'
    • 'Marseille '       -->  'Marseille'
    • 'Saint-Étienne'    -->  'Saint Etienne'

⏱️ Done in 0.01s
----------------------------------------
```

---

### 5. Smart Imputation (`bold.fill`)
Fills missing values using the **median** for numeric columns and the **mode** for string/categorical columns. Datetime columns and 100% empty columns are safely skipped:

```python
df = bold.fill(df, exclude=["transaction_id"])
```

---

### 6. SQL Join & Key Discovery (`bold.join`)
Audit two DataFrames before merging in `pandas` or SQL — automatically detects Primary Keys (`PK`), Foreign Keys (`FK`), cardinality, type mismatches, and match rates:

```python
bold.join(orders, customers, name1="orders", name2="customers")
```

```text
==================================================
           🔗 JOIN & KEY DISCOVERY AUDIT           
==================================================

🔑 Primary Key candidates:
  • orders          : ['order_id', 'customer_id']
  • customers       : ['customer_id']

🧩 === Detected Join Relationships ===

  ✅ orders.customer_id <---> customers.customer_id
     • Cardinality : 1:1 (FK -> PK)
     • Match rate  : 100.0% of foreign keys found in PK
     • SQL Tip     : Safe for INNER or LEFT JOIN (1-to-1)

⏱️ Done in 0.56s
----------------------------------------
```

---

## ⚠️ Limitations

* By default, bold.scan(df) writes audit.html (which contains sample values from your raw data) and opens your browser; pass report=False when auditing sensitive data.
* `format` and `join` rely on heuristics: always read the reports and keep your raw data.
* `01/02/2026` is read as 1 February (day first).
* `text` is meant for real text columns: some symbols are replaced by spaces (`10/20` becomes `10 20`).
* A single unreadable date leaves the whole column as text, with a warning.

---

## 🗺️ Roadmap

* [x] **`bold.scan(df)`:** Instant console DataFrame health audit with distribution stats.
* [x] **`bold.struct(df)`:** Header normalization (`snake_case`) & empty structure removal.
* [x] **`bold.format(df)`:** Smart numeric, currency (`€`, `$`, `£`), and date inference with identifier protection.
* [x] **`bold.text(df, cols)`:** Diacritic, acronym, casing & sentinel token standardization.
* [x] **`bold.fill(df)`:** Smart missing-value imputation (`median` / `mode`) with transparent reporting.
* [x] **`bold.join(df1, df2)`:** Automatic PK/FK discovery & SQL join compatibility audit.

---
💬 Feedback & Contributions

Found a bug, an edge case, or have an idea to make CleanMan even sharper?
Feel free to open an issue on GitHub or leave a ⭐ if it saved you time!


## 👤 Author & License

Created and maintained by **Anthony Warlet** — [GitHub](https://github.com/WarletAnthony/CleanMan) · [PyPI](https://pypi.org/project/cleanman/).  
Released under the MIT License.
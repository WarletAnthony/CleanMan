# 🧼 CleanMan

Because Data Analysts spend 80% of their time cleaning messy datasets instead of analyzing them.

`cleanman` is a lightweight Python toolkit built on top of pandas to scan your DataFrames in one second and standardize messy text columns effortlessly.

Built with zero heavy dependencies (only `pandas`), it runs in milliseconds on datasets of tens of thousands of rows.

---

## 🚀 Installation

```bash
pip install cleanman
```

---

## ⚡ Quick Start (Reproducible Example)

Import `cleanman` (we recommend `import cleanman as bold` for maximum cleaning power):

Copy and paste this snippet to test **CleanMan** on Seaborn's `diamonds` dataset (53,940 rows):

```python
import seaborn as sns
import cleanman as bold

# 1. Load a real-world dataset
df = sns.load_dataset("diamonds")

# 2. Run a complete visual audit in one line
bold.scan(df)

# 3. Simulate messy text categories and clean them
df["cut"] = df["cut"].astype(str)
df.loc[0, "cut"] = "ideal "
df.loc[1, "cut"] = "PREMIUM"
df.loc[2, "cut"] = "Very-Good"

df = bold.text(df, "cut")
```

---

## 🔍 1. Instant Data Audit (`bold.scan`)

Get a structured, spaced overview of any DataFrame in a single line:
* **Dimensions (`Shape`):** Total rows and columns.
* **Columns & Types:** Data types, first non-null examples, and unique value counts for `category` columns.
* **Exact Duplicates:** Total duplicate count and row-by-row preview.
* **Missing Values (`NaN`):** Count and percentage per column.
* **Outlier Detection:** Statistical outliers via the Interquartile Range (`IQR`) method (supports `exclude` list and custom `iqr_factor`).

**Console Output:**
```text
========================================
            DATA FRAME SCAN             
========================================

Shape: 53940 rows x 10 columns

              === Columns & Types ===              

  • carat                     : float64    : e.g., 0.23
  • cut                       : category   : 5 unique values (e.g., Ideal)
  • color                     : category   : 7 unique values (e.g., E)
  • clarity                   : category   : 8 unique values (e.g., SI2)
  • depth                     : float64    : e.g., 61.5
  • table                     : float64    : e.g., 55.0
  • price                     : int64      : e.g., 326
  • x                         : float64    : e.g., 3.95
  • y                         : float64    : e.g., 3.98
  • z                         : float64    : e.g., 2.43

              === Exact Duplicates ===             

  146 exact duplicate row(s) found:

    • Row 1005  : carat=0.79, cut=Ideal, color=G, clarity=SI1 ...
    • Row 1006  : carat=0.79, cut=Ideal, color=G, clarity=SI1 ...
    • Row 1007  : carat=0.79, cut=Ideal, color=G, clarity=SI1 ...
    • Row 1008  : carat=0.79, cut=Ideal, color=G, clarity=SI1 ...
    • Row 2025  : carat=1.52, cut=Good, color=E, clarity=I1 ...
    ... and 141 more duplicate row(s).

            === Missing Values (NaN) ===           

  No missing values found.

   === Outlier Detection (IQR Method, 1.5x) ===    

  • carat                     : 1889 outlier(s) -> [2.06, 2.14, 2.15, 2.22, 2.01] ...
  • depth                     : 2545 outlier(s) -> [56.9, 65.1, 58.1, 58.2, 65.2] ...
  • table                     : 605 outlier(s) -> [65.0, 69.0, 64.0, 64.0, 67.0] ...
  • price                     : 3540 outlier(s) -> [11886, 11886, 11888, 11888, 11888] ...
  • x                         : 32 outlier(s) -> [0.0, 0.0, 0.0, 9.54, 9.38] ...
  • y                         : 29 outlier(s) -> [0.0, 0.0, 9.38, 9.31, 9.48] ...
  • z                         : 49 outlier(s) -> [0.0, 0.0, 0.0, 0.0, 0.0] ...

----------------------------------------
```

---

## 🧹 2. Text Standardization (`bold.text`)

Eliminate hidden duplicate categories caused by inconsistent casing, accents, punctuation, or extra spaces across one or multiple columns (`cols="cut"` or `cols=["city", "state"]`), with a transparent **Before → After** summary:

**Console Output:**
```text
--- Text Cleaning Summary ('cut') ---
  3 row(s) standardized:

    • 'ideal '           -->  'Ideal'
    • 'PREMIUM'          -->  'Premium'
    • 'Very-Good'        -->  'Very Good'

----------------------------------------
```

---

## 🗺️ Roadmap

* **`bold.format(df)`:** Automatic detection and conversion of mismatched data types (dates or numbers stored as strings).
* **`bold.fill(df)`:** Smart missing-value imputation (`NaN`) with transparent reporting.
* **`bold.wash(df)`:** Configurable row-level cleaning (`doubles=True, outliers=False`).

---

## 👤 Author & License

Created and maintained by **Anthony Warlet** — [GitHub Repository](https://github.com) · [PyPI Package](https://pypi.org).  
Released under the MIT License.

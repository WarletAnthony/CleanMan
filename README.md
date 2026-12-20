# 🧼 Cleanman

**Because Data Analysts spend 80% of their time cleaning messy datasets instead of analyzing them.**

`cleanman` is a lightweight Python toolkit built on top of `pandas` to scan your DataFrames in one second and standardize messy text columns effortlessly.

---

## 🚀 Installation

```bash
pip install cleanman
```

---

## 🧹 Quick Start

Import `cleanman` (we recommend `import cleanman as bold` for maximum cleaning power):

```python
import pandas as pd
import cleanman as bold

df = pd.DataFrame({
    'city': ["ville d'argent", "Ville d Argent", "Ville d Argent", "PARIS ", "paris", None],
    'age': [25, 25, 32, 145, 28, None],
    'salary': [2500, 2500, 2800, 3000, 55000, 2900]
})
```

### 1. Instant DataFrame Scan (`scan`)
Get an immediate health check of your dataset: shape, exact duplicates, missing values (`NaN`), and numeric outliers using a customizable IQR threshold (`1.5x` by default).

```python
bold.scan(df)
# Or adjust sensitivity: bold.scan(df, iqr_factor=3.0)
```

**Output:**
```text
========================================
            DATA FRAME SCAN             
========================================

Shape: 6 rows x 3 columns
Exact duplicates: 0

--- Missing Values (NaN) ---
  • city            : 1 missing (16.7%)
  • age             : 1 missing (16.7%)

--- Outlier Detection (IQR Method, 1.5x) ---
  • age             : 1 outlier(s) -> [145.0] 
  • salary          : 1 outlier(s) -> [55000] 

----------------------------------------
```

### 2. Standardize Text & Wipe Out Hidden Duplicates (`doubles`)
Tired of `"ville d'argent"`, `"Ville d Argent"`, and `"U.S.A."` being treated as different categories? `doubles()` works on **one or multiple columns** at once: it removes accents and punctuation, merges acronyms, trims extra spaces, formats every word in Title Case, and prints a clean Before/After summary.

```python
df = bold.doubles(df, 'city')
# Or multiple columns at once: df = bold.doubles(df, ['city', 'country'])
```

**Output:**
```text
--- Text Cleaning Summary ('city') ---
  5 row(s) standardized:

    • 'ville d'argent'  -->  'Ville D Argent'
    • 'Ville d Argent'  -->  'Ville D Argent'
    • 'PARIS '          -->  'Paris'
    • 'paris'           -->  'Paris'

----------------------------------------
```

---

## 🛠️ Roadmap
- [x] Instant dataset scan with adjustable IQR threshold (`scan`)
- [x] Multi-column text standardization & acronym merging (`doubles`)
- [ ] Smart missing values (`NaN`) handler
- [ ] Automated currency & date format cleaner

---

## 📄 License
MIT License — free to use, modify, and share.
import time
import webbrowser
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd


def _build_html_report(
    df: pd.DataFrame,
    iqr_factor: float,
    exclude: list[str],
    elapsed: float,
) -> str:
    """Builds a self-contained 3-tab HTML audit report (Overview, Duplicates, Outliers Inspector)."""
    n_rows, n_cols = df.shape
    temp = df.copy()
    temp.columns = range(n_cols)

    col_rows_html = []
    missing_cols_count = 0
    total_missing_cells = 0

    for j in range(n_cols):
        col_name = escape(str(df.columns[j]))
        s = df.iloc[:, j]
        dtype = escape(str(s.dtype))
        na_count = int(s.isna().sum())
        total_missing_cells += na_count
        if na_count > 0:
            missing_cols_count += 1
        na_pct = (na_count / n_rows * 100) if n_rows > 0 else 0.0

        non_null = s.dropna()
        n_non_null = len(non_null)
        n_unique = int(non_null.nunique()) if n_non_null > 0 else 0

        if n_non_null == 0:
            uniq_html = '<span class="mono">0 / 0</span>'
        elif n_unique == n_rows and na_count == 0:
            uniq_html = f'<span class="badge badge-ok">🔑 {n_unique:,} / {n_rows:,} (100%)</span>'
        elif n_unique / n_non_null >= 0.90:
            uniq_html = f'<span class="badge badge-warn">{n_unique:,} / {n_non_null:,} ({n_unique / n_non_null * 100:.1f}%)</span>'
        else:
            uniq_html = f'<span class="mono">{n_unique:,} / {n_non_null:,}</span>'

        if na_count == 0:
            miss_html = '<span class="badge badge-ok">0 (0.0%)</span>'
        elif na_count == n_rows:
            miss_html = f'<div class="bar-wrap"><div class="bar-bg"><div class="bar-fill-danger" style="width:100%"></div></div><span class="badge badge-danger">{na_count:,} (100.0%)</span></div>'
        else:
            miss_html = f'<div class="bar-wrap"><div class="bar-bg"><div class="bar-fill" style="width:{min(na_pct, 100):.1f}%"></div></div><span><strong>{na_count:,}</strong> ({na_pct:.1f}%)</span></div>'

        example = escape(str(non_null.iloc[0])) if n_non_null > 0 else "Empty (all NaN)"
        if (
            pd.api.types.is_numeric_dtype(s.dtype)
            and not pd.api.types.is_bool_dtype(s.dtype)
            and n_non_null > 0
        ):
            stats_html = (
                f'<span class="mono">min={round(float(non_null.min()), 2):.15g} | '
                f"med={round(float(non_null.median()), 2):.15g} | "
                f"mean={round(float(non_null.mean()), 2):.15g} | "
                f"max={round(float(non_null.max()), 2):.15g}</span>"
            )
        elif str(s.dtype) == "category":
            stats_html = f"{n_unique} unique categories (e.g., <em>{example}</em>)"
        else:
            stats_html = f"e.g., <em>{example}</em>"

        col_rows_html.append(
            f'<tr><td class="mono">{j}</td><td><strong>{col_name}</strong></td>'
            f'<td><span class="badge badge-type">{dtype}</span></td>'
            f"<td>{uniq_html}</td><td>{miss_html}</td><td>{stats_html}</td></tr>"
        )

    empty_cols = [
        str(df.columns[j]) for j in range(n_cols) if df.iloc[:, j].isna().all()
    ]
    empty_rows = int(df.isna().all(axis=1).sum()) if n_cols > 0 else 0
    if empty_cols or empty_rows > 0:
        empty_html = (
            f'<div class="alert alert-danger">🚨 <strong>{len(empty_cols)} completely empty column(s):</strong> '
            f"<code>{escape(str(empty_cols))}</code> · <strong>{empty_rows} completely empty row(s)</strong></div>"
        )
    else:
        empty_html = '<div class="alert alert-ok">✅ No completely empty columns or rows detected.</div>'
    dup_mask = temp.duplicated(keep="first")
    nb_dup = int(dup_mask.sum())
    dup_pct = (nb_dup / n_rows * 100) if n_rows > 0 else 0.0
    dup_cards_html = []
    headers_th = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)

    pos_temp = temp.reset_index(drop=True)
    orig_index = df.index

    if nb_dup > 0 and n_cols > 0:
        pair_num = 0
        max_dup_cards = 200
        for _, grp in pos_temp[pos_temp.duplicated(keep=False)].groupby(
            list(range(n_cols)), dropna=False, sort=False
        ):
            if pair_num >= max_dup_cards:
                break
            pos_list = grp.index.tolist()
            first_pos = pos_list[0]
            first_label = escape(str(orig_index[first_pos]))
            for dup_pos in pos_list[1:]:
                if pair_num >= max_dup_cards:
                    break
                pair_num += 1
                dup_label = escape(str(orig_index[dup_pos]))
                row_a = "".join(
                    f'<td class="mono">{escape(str(df.iloc[first_pos, k]))}</td>'
                    for k in range(n_cols)
                )
                row_b = "".join(
                    f'<td class="mono">{escape(str(df.iloc[dup_pos, k]))}</td>'
                    for k in range(n_cols)
                )
                dup_cards_html.append(
                    f'<div class="dup-card">'
                    f'<div class="dup-card-header"><span class="badge badge-warn">Duplicate #{pair_num}</span> '
                    f"<strong>Rows {first_label} &amp; {dup_label}</strong> are 100% identical across all {n_cols} columns</div>"
                    f'<div class="table-scroll"><table><thead><tr><th>Index</th>{headers_th}</tr></thead>'
                    f"<tbody><tr><td><strong>{first_label}</strong></td>{row_a}</tr>"
                    f"<tr><td><strong>{dup_label}</strong></td>{row_b}</tr></tbody></table></div>"
                    f"</div>"
                )
        if nb_dup > max_dup_cards:
            dup_cards_html.append(
                f'<div class="alert alert-danger">⚠️ Showing first {max_dup_cards:,} duplicate pairs out of {nb_dup:,} total duplicate rows to keep the HTML report fast.</div>'
            )
    else:
        dup_cards_html.append(
            '<div class="alert alert-ok">✅ No exact duplicate rows found in this DataFrame.</div>'
        )

    outlier_rows_html = []
    outlier_cards_html = []
    total_outliers = 0
    outlier_cols_count = 0
    max_outlier_rows = 500

    for j in range(n_cols):
        col = df.columns[j]
        s = df.iloc[:, j]
        if (
            col not in exclude
            and pd.api.types.is_numeric_dtype(s.dtype)
            and not pd.api.types.is_bool_dtype(s.dtype)
        ):
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
            out_mask = (s < low) | (s > high)
            outliers = s[out_mask]
            if len(outliers) > 0:
                outlier_cols_count += 1
                total_outliers += len(outliers)
                ex = escape(str(outliers.head(5).tolist()))
                suf = " ..." if len(outliers) > 5 else ""
                fence_str = (
                    f"[{round(float(low), 2):.15g} ; {round(float(high), 2):.15g}]"
                )
                outlier_rows_html.append(
                    f"<tr><td><strong>{escape(str(col))}</strong></td>"
                    f'<td><span class="badge badge-warn">{len(outliers):,} outlier(s)</span></td>'
                    f'<td class="mono">{fence_str}</td>'
                    f'<td class="mono">{ex}{suf}</td></tr>'
                )

                pos_s = s.reset_index(drop=True)
                pos_outliers = pos_s[(pos_s < low) | (pos_s > high)]
                dist = (pos_outliers - high).clip(lower=0) + (low - pos_outliers).clip(
                    lower=0
                )
                sorted_pos = (
                    dist.sort_values(ascending=False).head(max_outlier_rows).index
                )

                ctx_rows = []
                for r_pos in sorted_pos:
                    r_label = escape(str(orig_index[r_pos]))
                    cells = []
                    for k in range(n_cols):
                        val_str = escape(str(df.iloc[r_pos, k]))
                        if k == j:
                            cells.append(
                                f'<td class="mono cell-highlight"><strong>{val_str}</strong></td>'
                            )
                        else:
                            cells.append(f'<td class="mono">{val_str}</td>')
                    ctx_rows.append(
                        f"<tr><td><strong>{r_label}</strong></td>{''.join(cells)}</tr>"
                    )

                more_note = (
                    f" (showing top {max_outlier_rows:,} most extreme out of {len(outliers):,} — scroll table)"
                    if len(outliers) > max_outlier_rows
                    else " (sorted by extremity — scroll table to explore all rows)"
                )
                outlier_cards_html.append(
                    f'<div class="dup-card">'
                    f'<div class="dup-card-header"><span class="badge badge-warn">{escape(str(col))}</span> '
                    f'<strong>{len(outliers):,} outlier(s)</strong> outside valid IQR fence <code class="mono">{fence_str}</code>{more_note}</div>'
                    f'<div class="table-scroll outlier-scroll"><table><thead><tr><th>Index</th>{headers_th}</tr></thead>'
                    f"<tbody>{''.join(ctx_rows)}</tbody></table></div>"
                    f"</div>"
                )

    if outlier_rows_html:
        outliers_section = (
            "<table><thead><tr><th>Column</th><th>Outlier Count</th>"
            "<th>Valid IQR Fence [Lower ; Upper]</th><th>Sample Outliers</th></tr></thead>"
            f"<tbody>{''.join(outlier_rows_html)}</tbody></table>"
        )
    else:
        outliers_section = (
            '<div class="alert alert-ok">✅ No statistical outliers detected.</div>'
        )
        outlier_cards_html.append(outliers_section)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    dup_kpi_cls = "kpi-warn" if nb_dup > 0 else "kpi-ok"
    miss_kpi_cls = (
        "kpi-danger"
        if empty_cols
        else ("kpi-warn" if total_missing_cells > 0 else "kpi-ok")
    )
    out_kpi_cls = "kpi-warn" if total_outliers > 0 else "kpi-ok"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>CleanMan — DataFrame Scan Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f4f6f9; color: #0f172a; margin: 0; padding: 28px 18px; line-height: 1.5; }}
    .container {{ max-width: 1120px; margin: 0 auto; background: #ffffff; border-radius: 14px; box-shadow: 0 10px 30px rgba(15,23,42,0.06); padding: 32px 36px; }}
    .header {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #e2e8f0; padding-bottom: 18px; margin-bottom: 20px; }}
    .header h1 {{ margin: 0; font-size: 24px; }}
    .subtitle, .meta {{ color: #64748b; font-size: 13px; }}
    .meta {{ text-align: right; }}
    .tabs {{ display: flex; gap: 10px; border-bottom: 2px solid #e2e8f0; margin-bottom: 24px; }}
    .tab-btn {{ padding: 10px 18px; border: none; background: none; font-size: 14px; font-weight: 600; color: #64748b; cursor: pointer; border-bottom: 3px solid transparent; margin-bottom: -2px; }}
    .tab-btn.active {{ color: #0f172a; border-bottom-color: #2563eb; }}
    .tab-pane {{ display: none; }}
    .tab-pane.active {{ display: block; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }}
    .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; }}
    .kpi-label {{ font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
    .kpi-value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
    .kpi-sub {{ font-size: 12px; color: #64748b; margin-top: 2px; }}
    .kpi-ok {{ border-left: 4px solid #10b981; }}
    .kpi-warn {{ border-left: 4px solid #f59e0b; }}
    .kpi-danger {{ border-left: 4px solid #ef4444; }}
    h2 {{ font-size: 17px; margin-top: 28px; margin-bottom: 12px; color: #1e293b; }}
    .alert {{ padding: 12px 16px; border-radius: 8px; font-size: 14px; margin-bottom: 14px; }}
    .alert-danger {{ background: #fee2e2; color: #b91c1c; border-left: 4px solid #ef4444; }}
    .alert-ok {{ background: #dcfce7; color: #15803d; border-left: 4px solid #10b981; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 8px; }}
    th {{ background: #f1f5f9; text-align: left; padding: 9px 12px; color: #475569; border-bottom: 1px solid #cbd5e1; white-space: nowrap; }}
    td {{ padding: 9px 12px; border-bottom: 1px solid #e2e8f0; }}
    .cell-highlight {{ background: #fef3c7; color: #92400e; }}
    .table-scroll {{ overflow-x: auto; }}
    .outlier-scroll {{ max-height: 380px; overflow: auto; }}
    .outlier-scroll thead th {{ position: sticky; top: 0; z-index: 2; box-shadow: 0 1px 0 #cbd5e1; }}
    .dup-card {{ border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 18px; overflow: hidden; }}
    .dup-card-header {{ background: #fffbeb; padding: 10px 14px; border-bottom: 1px solid #fde68a; font-size: 14px; }}
    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; font-family: monospace; }}
    .badge-type {{ background: #e0f2fe; color: #0369a1; }}
    .badge-ok {{ background: #dcfce7; color: #15803d; }}
    .badge-warn {{ background: #fef3c7; color: #b45309; }}
    .badge-danger {{ background: #fee2e2; color: #b91c1c; }}
    .bar-wrap {{ display: inline-flex; align-items: center; gap: 8px; }}
    .bar-bg {{ background: #e2e8f0; border-radius: 4px; height: 8px; width: 90px; overflow: hidden; }}
    .bar-fill {{ background: #f59e0b; height: 100%; }}
    .bar-fill-danger {{ background: #ef4444; height: 100%; }}
    .mono {{ font-family: monospace; font-size: 12.5px; color: #334155; }}
    .footer {{ margin-top: 32px; padding-top: 14px; border-top: 1px solid #e2e8f0; font-size: 12px; color: #64748b; display: flex; justify-content: space-between; }}
    @media print {{ body {{ background: #fff; padding: 0; }} .container {{ box-shadow: none; padding: 0; }} .tabs {{ display: none; }} .tab-pane {{ display: block !important; }} #tab-dups, #tab-outliers {{ page-break-before: always; }} }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div><h1>🧼 CleanMan — DataFrame Scan Report</h1><div class="subtitle">Automated structural, statistical, duplicate &amp; outlier audit</div></div>
      <div class="meta">Generated: <strong>{now_str}</strong><br>Execution time: <strong>{elapsed:.2f}s</strong></div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="showTab('tab-overview', this)">📊 Overview &amp; Statistics</button>
      <button class="tab-btn" onclick="showTab('tab-dups', this)">👯 Exact Duplicates ({nb_dup})</button>
      <button class="tab-btn" onclick="showTab('tab-outliers', this)">📈 Outliers Inspector ({total_outliers})</button>
    </div>
    <div id="tab-overview" class="tab-pane active">
      <div class="kpis">
        <div class="kpi kpi-ok"><div class="kpi-label">Shape</div><div class="kpi-value">{n_rows:,} × {n_cols}</div><div class="kpi-sub">{n_rows:,} rows · {n_cols} columns</div></div>
        <div class="kpi {dup_kpi_cls}"><div class="kpi-label">Exact Duplicates</div><div class="kpi-value">{nb_dup:,} rows</div><div class="kpi-sub">{dup_pct:.1f}% of dataset</div></div>
        <div class="kpi {miss_kpi_cls}"><div class="kpi-label">Missing Values</div><div class="kpi-value">{total_missing_cells:,} cells</div><div class="kpi-sub">Across {missing_cols_count} column(s)</div></div>
        <div class="kpi {out_kpi_cls}"><div class="kpi-label">Outliers (IQR {iqr_factor}x)</div><div class="kpi-value">{total_outliers:,} values</div><div class="kpi-sub">Across {outlier_cols_count} column(s)</div></div>
      </div>
      <h2>📋 1. Columns, Data Types &amp; Completeness</h2>
      <div class="table-scroll"><table><thead><tr><th>#</th><th>Column Name</th><th>Dtype</th><th>Unique</th><th>Missing (NaN)</th><th>Summary Statistics / Sample Value</th></tr></thead><tbody>{"".join(col_rows_html) if col_rows_html else '<tr><td colspan="6">Empty DataFrame (0 columns)</td></tr>'}</tbody></table></div>
      <h2>🕳️ 2. Empty Columns &amp; Empty Rows</h2>{empty_html}
      <h2>📈 3. Statistical Outlier Summary (IQR, {iqr_factor}x)</h2>{outliers_section}
    </div>
    <div id="tab-dups" class="tab-pane">
      <h2>👯 Exact Duplicate Pairs — Full Row Comparison ({nb_dup} duplicate row(s))</h2>
      <p style="color:#64748b; font-size:13px; margin-top:-6px; margin-bottom:18px;">Each card below displays the original row alongside its exact duplicate across every column in the DataFrame.</p>
      {"".join(dup_cards_html)}
    </div>
    <div id="tab-outliers" class="tab-pane">
      <h2>📈 Outliers Inspector — Full Row Context ({total_outliers} outlier value(s))</h2>
      <p style="color:#64748b; font-size:13px; margin-top:-6px; margin-bottom:18px;">Displays the full row context for the most extreme values outside each column's valid IQR fence (highlighted in yellow).</p>
      {"".join(outlier_cards_html)}
    </div>
    <div class="footer"><span>Generated by <strong>CleanMan</strong> · Lightweight Pandas Data Auditing</span><span>Tip: Press <strong>Ctrl + P</strong> to print or save as a multi-page PDF</span></div>
  </div>
  <script>function showTab(id, btn) {{ document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active')); document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active')); document.getElementById(id).classList.add('active'); btn.classList.add('active'); }}</script>
</body>
</html>"""


def _write_report_if_enabled(
    df: pd.DataFrame,
    iqr_factor: float,
    exclude: list[str],
    elapsed: float,
    report: str | bool | None,
    open_browser: bool = True,
) -> None:
    """Writes the HTML report and opens it in the default browser unless disabled."""
    if report and str(report).strip().lower() not in {"false", "none", ""}:
        out_path = Path("audit.html" if report is True else str(report)).resolve()
        out_path.write_text(
            _build_html_report(df, iqr_factor, exclude, elapsed),
            encoding="utf-8",
        )
        print(f"📄 HTML audit report saved to: {out_path.name}")
        if open_browser:
            try:
                webbrowser.open(out_path.as_uri())
            except Exception:
                pass


def scan(
    df: pd.DataFrame,
    iqr_factor: float = 1.5,
    exclude: list[str] | None = None,
    report: str | bool | None = "audit.html",
    open_browser: bool = True,
    IQR: float | None = None,
    iqr: float | None = None,
) -> None:
    """
    Prints a readable, console-friendly audit of a pandas DataFrame and generates a 3-tab HTML report
    ('audit.html' by default, opened automatically in the default browser; pass report=False to disable):
    - Dimensions (rows x columns)
    - Column data types, summary statistics (numeric, excluding booleans), or sample values
    - Exact duplicate rows (with side-by-side comparison tables in the HTML report)
    - Missing values (NaN), including 100% empty columns and rows
    - Statistical outliers using the Interquartile Range (IQR) method (with full row context tab)
    Safe even when the DataFrame contains duplicate column names.
    """
    start_time = time.perf_counter()
    if IQR is not None:
        iqr_factor = float(IQR)
    elif iqr is not None:
        iqr_factor = float(iqr)
    if exclude is None:
        exclude = []

    print("\n⏳ Scanning DataFrame...", end="", flush=True)
    print("\r\033[K" + "=" * 50)
    print("🧼 DATA FRAME SCAN".center(50))
    print("=" * 50 + "\n")

    print(f"📐 Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n")

    print("📋 === Columns & Types ===".center(45) + "\n")
    for idx_col in range(df.shape[1]):
        col = df.columns[idx_col]
        s = df.iloc[:, idx_col]
        dtype = s.dtype
        non_null = s.dropna()
        example = non_null.iloc[0] if len(non_null) > 0 else "Empty"

        if (
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and len(non_null) > 0
        ):
            c_min, c_med, c_mean, c_max = (
                non_null.min(),
                non_null.median(),
                non_null.mean(),
                non_null.max(),
            )
            print(
                f"  • {col:<25} : {dtype!s:<10} | min={round(float(c_min), 2):.15g}, med={round(float(c_med), 2):.15g}, mean={round(float(c_mean), 2):.15g}, max={round(float(c_max), 2):.15g}"
            )
        elif str(dtype) == "category":
            nb_unique = s.nunique()
            print(
                f"  • {col:<25} : {dtype!s:<10}, {nb_unique} unique values (e.g., {example})"
            )
        else:
            print(f"  • {col:<25} : {dtype!s:<10} (e.g., {example})")

    print("\n")

    print("👯 === Exact Duplicates ===".center(45) + "\n")
    dup_mask = df.duplicated(keep="first")
    nb_dup = int(dup_mask.sum())
    if nb_dup == 0:
        print(" ✅ No exact duplicates found.\n")
    else:
        print(f" ⚠️ {nb_dup} exact duplicate row(s) found:\n")
        temp = df.copy()
        temp.columns = range(temp.shape[1])
        shown = 0
        for _, grp in temp[temp.duplicated(keep=False)].groupby(
            list(range(temp.shape[1])), dropna=False, sort=False
        ):
            if shown >= 5:
                break
            idxs = grp.index.tolist()
            first_idx = idxs[0]
            preview = ", ".join(
                [
                    f"{df.columns[j]}={grp.iloc[0, j]}"
                    for j in range(min(4, temp.shape[1]))
                ]
            )
            for dup_idx in idxs[1:]:
                if shown >= 5:
                    break
                print(
                    f"    • Rows {first_idx} & {dup_idx} are 100% identical : {preview} ..."
                )
                shown += 1
        if nb_dup > 5:
            print(f"    ... and {nb_dup - 5} more duplicate row(s).")
        print()

    print("🕳️ === Missing Values (NaN) ===".center(45) + "\n")
    empty_cols = [
        df.columns[j] for j in range(df.shape[1]) if df.iloc[:, j].isna().all()
    ]
    empty_rows = int(df.isna().all(axis=1).sum())

    if len(empty_cols) > 0:
        print(f" 🚨 {len(empty_cols)} completely empty column(s) : {empty_cols}")
    if empty_rows > 0:
        print(f" 🚨 {empty_rows} completely empty row(s) detected")
    if len(empty_cols) > 0 or empty_rows > 0:
        print()

    has_missing = False
    for idx_col in range(df.shape[1]):
        s = df.iloc[:, idx_col]
        count = int(s.isna().sum())
        if count > 0:
            has_missing = True
            pct = (count / len(df)) * 100
            print(f"  ⚠️ {df.columns[idx_col]:<25} : {count} missing ({pct:.1f}%)")
    if not has_missing:
        print(" ✅ No missing values found.")
    print()

    num_indices = [
        j
        for j in range(df.shape[1])
        if df.columns[j] not in exclude
        and pd.api.types.is_numeric_dtype(df.iloc[:, j].dtype)
        and not pd.api.types.is_bool_dtype(df.iloc[:, j].dtype)
    ]
    print(f"📈 === Outlier Detection (IQR, {iqr_factor}x) ===".center(45) + "\n")

    if len(num_indices) == 0:
        print("  No numeric columns found.")
        elapsed = time.perf_counter() - start_time
        _write_report_if_enabled(df, iqr_factor, exclude, elapsed, report, open_browser)
        print(f"\n⏱️ Done in {elapsed:.2f}s")
        print("-" * 40 + "\n")
        return

    no_outliers = True
    for j in num_indices:
        col = df.columns[j]
        s = df.iloc[:, j]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr
        outliers = s[(s < lower_bound) | (s > upper_bound)]

        if len(outliers) > 0:
            no_outliers = False
            examples = outliers.head(5).tolist()
            suffix = "..." if len(outliers) > 5 else ""
            print(f"  ⚠️ {col:<25} : {len(outliers)} outlier(s) -> {examples} {suffix}")

    if no_outliers:
        print(" ✅ No outliers detected.")

    elapsed = time.perf_counter() - start_time
    _write_report_if_enabled(df, iqr_factor, exclude, elapsed, report, open_browser)

    print(f"\n⏱️ Done in {elapsed:.2f}s")
    print("-" * 40 + "\n")

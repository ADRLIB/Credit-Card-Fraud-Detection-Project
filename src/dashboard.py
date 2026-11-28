"""Build an HTML dashboard of the results: one self-contained file, no internet needed.

Reads what the other steps write:
  reports/metrics.json              (src.train)
  reports/tableau/fraud_rates.csv   (src.sql_analysis)
  reports/tableau/pattern_tests.csv (src.sql_analysis)

    python -m src.dashboard            # writes reports/dashboard.html
    open reports/dashboard.html        # macOS; or double-click the file
"""

import argparse
import json
import math
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, TABLEAU_DIR

MODEL_LABELS = {
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
DIMENSION_LABELS = {
    "hour_of_day": "Fraud rate by hour of day",
    "amount_band": "Fraud rate by transaction amount",
    "merchant_category": "Fraud rate by merchant type",
}
# Dimensions with more buckets than this get vertical columns instead of horizontal bars.
MAX_HORIZONTAL_BUCKETS = 12

# Charts are drawn in this coordinate space and scale to the page width.
CHART_W = 760


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"


# ---------- loading ----------

def load_results(reports_dir: Path, tableau_dir: Path):
    metrics_path = reports_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"No {metrics_path}. Run `python -m src.train --compare` first.")
    metrics = json.loads(metrics_path.read_text())

    rates_path, tests_path = tableau_dir / "fraud_rates.csv", tableau_dir / "pattern_tests.csv"
    if rates_path.exists() and tests_path.exists():
        rates, tests = pd.read_csv(rates_path), pd.read_csv(tests_path)
    else:
        print(f"No SQL analysis results in {tableau_dir}; run `python -m src.sql_analysis` to add those charts.")
        rates, tests = None, None
    return metrics, rates, tests


# ---------- charts (inline SVG) ----------

def nice_ticks(max_value: float, n: int = 4) -> list[float]:
    """Round axis steps (0, 0.5%, 1%, ...) that cover max_value in about n steps."""
    raw = max_value / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(math.ceil(max_value / step - 1e-9) + 1)]


# Buckets with too few frauds get a striped fill. The pattern is defined once per page.
HATCH_DEFS = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>'
              '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
              '<rect class="hatch-bg" width="6" height="6"/><rect class="hatch-line" width="2.5" height="6"/>'
              '</pattern></defs></svg>')


def svg_open(height: int, label: str) -> str:
    return (f'<svg viewBox="0 0 {CHART_W} {height}" role="img" aria-label="{escape(label)}" '
            f'preserveAspectRatio="xMinYMin meet">')


def chart_caught(metrics: dict) -> str:
    """One stacked bar per model: frauds caught vs. missed."""
    rows = sorted(metrics.items(), key=lambda kv: kv[1]["pr_auc"], reverse=True)
    row_h = 50
    total = max(m["true_positives"] + m["false_negatives"] for _, m in rows) or 1
    scale = CHART_W / total
    parts = [svg_open(len(rows) * row_h, "Frauds caught and missed by each model")]
    for i, (name, m) in enumerate(rows):
        top = i * row_h
        caught, missed = m["true_positives"], m["false_negatives"]
        frauds = caught + missed
        tip = (f"{model_label(name)}: caught {caught} of {frauds} ({pct(m['recall'])}), "
               f"missed {missed}, false alarms {m['false_positives']}")
        parts.append(f'<g><title>{escape(tip)}</title>'
                     f'<text class="label" x="0" y="{top + 15}">{escape(model_label(name))}</text>'
                     f'<text class="value" x="{CHART_W}" y="{top + 15}" text-anchor="end">{caught} of {frauds} caught</text>'
                     f'<rect class="bar" x="0" y="{top + 23}" width="{caught * scale:.1f}" height="16" rx="2"/>'
                     f'<rect class="bad" x="{caught * scale:.1f}" y="{top + 23}" width="{missed * scale:.1f}" height="16" rx="2"/>'
                     f'</g>')
    parts.append("</svg>")
    return "".join(parts)


def chart_columns(rows: pd.DataFrame, avg: float, label: str) -> str:
    """Vertical columns (for many buckets, e.g. 24 hours) with a dashed average line."""
    h, m_l, m_b, m_t = 280, 48, 28, 12
    plot_h = h - m_b - m_t
    ticks = nice_ticks(max(rows["fraud_rate"].max(), avg) or 0.01)
    top = ticks[-1]
    y = lambda v: m_t + plot_h * (1 - v / top)  # noqa: E731
    step = (CHART_W - m_l) / len(rows)
    bar_w = step * 0.8

    parts = [svg_open(h, label)]
    decimals = 0 if all(round(v * 100, 6).is_integer() for v in ticks) else 1
    for v in ticks:  # grid lines and y-axis labels
        parts.append(f'<line class="grid" x1="{m_l}" x2="{CHART_W}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                     f'<text class="tick" x="{m_l - 8}" y="{y(v):.1f}" dy="0.35em" text-anchor="end">{v * 100:.{decimals}f}%</text>')
    label_every = 1 if len(rows) <= 12 else 2
    for i, r in enumerate(rows.itertuples()):
        x = m_l + i * step + (step - bar_w) / 2
        cls = "bar low" if r.low_sample else "bar"
        tip = (f"{r.bucket}: fraud rate {pct(r.fraud_rate, 2)}, {r.frauds:,} frauds in "
               f"{r.transactions:,} transactions, {r.lift:.1f}× average"
               + (" (too few frauds to trust)" if r.low_sample else ""))
        parts.append(f'<g><title>{escape(tip)}</title>'
                     f'<rect class="hit" x="{m_l + i * step:.1f}" y="{m_t}" width="{step:.1f}" height="{plot_h}"/>'
                     f'<rect class="{cls}" x="{x:.1f}" y="{y(r.fraud_rate):.1f}" width="{bar_w:.1f}" '
                     f'height="{y(0) - y(r.fraud_rate):.1f}" rx="2"/></g>')
        if i % label_every == 0:
            parts.append(f'<text class="tick" x="{x + bar_w / 2:.1f}" y="{h - 8}" text-anchor="middle">'
                         f'{escape(str(r.bucket)[:2] if len(rows) > 12 else str(r.bucket))}</text>')
    parts.append(f'<line class="ref" x1="{m_l}" x2="{CHART_W}" y1="{y(avg):.1f}" y2="{y(avg):.1f}"/>')
    parts.append("</svg>")
    return "".join(parts)


def chart_bars(rows: pd.DataFrame, label: str) -> str:
    """Horizontal bars (for a handful of buckets, e.g. amount bands) with values printed."""
    bar_step, m_l, m_r = 36, 110, 170
    top = rows["fraud_rate"].max() or 0.01
    scale = (CHART_W - m_l - m_r) / top
    parts = [svg_open(len(rows) * bar_step, label)]
    for i, r in enumerate(rows.itertuples()):
        y0 = i * bar_step
        w = max(1.0, r.fraud_rate * scale)
        cls = "bar low" if r.low_sample else "bar"
        tip = (f"{r.bucket}: fraud rate {pct(r.fraud_rate, 2)}, {r.frauds:,} frauds in {r.transactions:,} "
               f"transactions, {pct(r.share_of_all_fraud)} of all fraud, {r.lift:.1f}× average"
               + (" (too few frauds to trust)" if r.low_sample else ""))
        parts.append(f'<g><title>{escape(tip)}</title>'
                     f'<rect class="hit" x="0" y="{y0}" width="{CHART_W}" height="{bar_step}"/>'
                     f'<text class="tick" x="{m_l - 10}" y="{y0 + bar_step / 2:.1f}" dy="0.35em" text-anchor="end">{escape(str(r.bucket))}</text>'
                     f'<rect class="{cls}" x="{m_l}" y="{y0 + 7}" width="{w:.1f}" height="{bar_step - 14}" rx="2"/>'
                     f'<text class="value" x="{m_l + w + 8:.1f}" y="{y0 + bar_step / 2:.1f}" dy="0.35em">'
                     f'{pct(r.fraud_rate, 2)} · {r.frauds:,} frauds</text></g>')
    parts.append("</svg>")
    return "".join(parts)


# ---------- page sections ----------

def section_summary(metrics: dict) -> str:
    best = max(metrics, key=lambda n: metrics[n]["pr_auc"])  # same rule src.train uses to pick the saved model
    m = metrics[best]
    frauds = m["true_positives"] + m["false_negatives"]
    legit = m["true_negatives"] + m["false_positives"]
    tiles = [
        ("Frauds caught", pct(m["recall"]), f"{m['true_positives']} of {frauds} real frauds (recall)"),
        ("Flags that were fraud", pct(m["precision"]), "When it says fraud, how often it is right (precision)"),
        ("False alarms", f"{m['false_positives']:,}", f"out of {legit:,} legitimate test transactions"),
        ("PR-AUC", f"{m['pr_auc']:.3f}", "Overall ranking quality on rare fraud; 1.0 is perfect"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="tile-label">{escape(a)}</div>'
                        f'<div class="tile-value">{escape(b)}</div><div class="tile-sub">{escape(c)}</div></div>'
                        for a, b, c in tiles)
    return (f'<p class="lede">The <b>{escape(model_label(best).lower())}</b> model caught '
            f'<b>{m["true_positives"]}</b> of the <b>{frauds}</b> frauds in the test set, with '
            f'<b>{m["false_positives"]}</b> false alarms.</p>'
            f'<p class="muted">Test set: transactions held back from training, so the models never saw them.</p>'
            f'<div class="tiles">{tile_html}</div>')


def section_models(metrics: dict) -> str:
    best = max(metrics, key=lambda n: metrics[n]["pr_auc"])
    rows = []
    for name, m in sorted(metrics.items(), key=lambda kv: kv[1]["pr_auc"], reverse=True):
        pill = ' <span class="pill">Best</span>' if name == best else ""
        cells = [m["true_positives"], m["false_negatives"], m["false_positives"], pct(m["precision"]),
                 pct(m["recall"]), f"{m['f1']:.3f}", f"{m['pr_auc']:.3f}", f"{m['threshold']:.3f}"]
        rows.append(f"<tr><td>{escape(model_label(name))}{pill}</td>"
                    + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in
                   ["Model", "Caught", "Missed", "False alarms", "Precision", "Recall", "F1", "PR-AUC", "Cutoff"])
    return ('<section><h2>Frauds caught by each model</h2>'
            '<p class="muted">Each bar is every fraud in the test set. The model with the best PR-AUC is saved for scoring.</p>'
            '<div class="legend"><span><i class="sw"></i>Caught</span><span><i class="sw bad"></i>Missed</span></div>'
            f'<div class="chart">{chart_caught(metrics)}</div>'
            f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            '</section>')


def section_dimension(dim: str, rows: pd.DataFrame, test: pd.Series | None, avg: float) -> str:
    title = DIMENSION_LABELS.get(dim, f"Fraud rate by {dim}")
    rows = rows.sort_values("sort_order")
    sentence = ""
    if test is not None:
        verdict = ("A chi-square test says this pattern is very unlikely to be chance."
                   if test["pattern_is_real"] else
                   "A chi-square test says this pattern could be chance, so don't act on it.")
        caution = ""
        riskiest = rows[rows["bucket"].astype(str) == str(test["riskiest_bucket"])]
        if not riskiest.empty and riskiest["low_sample"].iloc[0]:
            caution = (f' That bucket has only {int(riskiest["frauds"].iloc[0])} frauds, '
                       'so its exact rate is uncertain.')
        sentence = (f'<p>The riskiest bucket is <b>{escape(str(test["riskiest_bucket"]))}</b>, at '
                    f'<b>{test["max_lift"]:.1f}×</b> the average fraud rate.{caution} {verdict}</p>')
    if len(rows) > MAX_HORIZONTAL_BUCKETS:
        chart = chart_columns(rows, avg, title)
        ref = f'<span><i class="sw ref"></i>Average, {pct(avg, 2)}</span>'
    else:
        chart = chart_bars(rows, title)
        ref = ""
    return (f'<section><h2>{escape(title)}</h2>{sentence}'
            f'<div class="legend"><span><i class="sw"></i>Fraud rate</span>'
            f'<span><i class="sw low"></i>Too few frauds to trust</span>{ref}</div>'
            f'<div class="chart">{chart}</div></section>')


def section_tests(tests: pd.DataFrame) -> str:
    rows = []
    for t in tests.itertuples():
        p = "&lt; 0.0001" if t.p_value < 0.0001 else f"{t.p_value:.4f}"
        real = '<span class="pill">Yes</span>' if t.pattern_is_real else '<span class="pill no">No</span>'
        name = DIMENSION_LABELS.get(t.dimension, t.dimension).replace("Fraud rate by ", "").capitalize()
        rows.append(f"<tr><td>{escape(name)}</td><td>{t.chi2:,.1f}</td><td>{p}</td><td>{real}</td>"
                    f"<td>{escape(str(t.riskiest_bucket))}</td><td>{t.max_lift:.1f}×</td></tr>")
    head = "".join(f"<th>{h}</th>" for h in ["Breakdown", "Chi-square", "p-value", "Real pattern?", "Riskiest bucket", "Its lift"])
    return ('<section><h2>Are the patterns real?</h2>'
            '<p class="muted">A chi-square test checks whether fraud rates really differ across buckets or could be chance. '
            'A p-value under 0.05 means the pattern is real.</p>'
            f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            '</section>')


NOTES = """
<details><summary>How to read these numbers</summary><ul>
<li><b>Recall</b> is the share of real frauds the model caught. <b>Precision</b> is the share of flagged
transactions that really were fraud. <b>F1</b> balances the two.</li>
<li><b>PR-AUC</b> scores how well the model ranks fraud above legitimate transactions. It suits rare events
better than accuracy, which is 99.8% even for a model that never flags anything.</li>
<li><b>Cutoff</b> is the fraud probability above which a transaction gets flagged, tuned on a separate
validation set. A cutoff that shows as 1.000 is a value just below 1 that rounds up.</li>
<li><b>Lift</b> is a bucket's fraud rate divided by the average rate. A lift of 2 means twice as likely to be fraud.</li>
<li><b>Hour of day</b> comes from the Time column, which counts seconds since the first transaction.
The hours assume the data starts at midnight.</li>
<li>Striped bars are buckets with fewer than 30 frauds, too few for their rate to be reliable.</li>
<li>Hover over a bar to see its exact numbers.</li>
</ul></details>
"""

CSS = """
:root { --bg:#f7f8fa; --panel:#ffffff; --fg:#1b2330; --muted:#5b6575; --line:#dde2ea;
        --bar:#2f6fd0; --bad:#d64545; --ok:#1f8a5a; --ref:#1b2330; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#12161d; --panel:#1a2029; --fg:#e6e9ee; --muted:#9aa4b3; --line:#2c3440;
          --bar:#5b95ec; --bad:#ec6a6a; --ok:#4cc38a; --ref:#e6e9ee; color-scheme: dark; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 900px; margin: 0 auto; padding: 32px 16px 48px; display:flex; flex-direction:column; gap:32px; }
h1 { font-size: 28px; margin:0; } h2 { font-size: 18px; margin:0; }
p { margin:0; max-width: 68ch; }
header, section { display:flex; flex-direction:column; gap:12px; min-width:0; }
.lede { font-size: 17px; }
.muted, .stamp { color:var(--muted); font-size:13px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px; }
.tile { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; display:flex; flex-direction:column; gap:4px; }
.tile-label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }
.tile-value { font-size:30px; font-variant-numeric:tabular-nums; }
.tile-sub { color:var(--muted); font-size:13px; }
.chart svg { width:100%; height:auto; display:block; overflow:visible; }
.legend { display:flex; flex-wrap:wrap; gap:16px; color:var(--muted); font-size:13px; }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.sw { width:10px; height:10px; border-radius:2px; background:var(--bar); display:inline-block; }
.sw.bad { background:var(--bad); }
.sw.low { background:repeating-linear-gradient(135deg, var(--bar) 0 2px, transparent 2px 4px); outline:1px solid var(--bar); outline-offset:-1px; }
.sw.ref { width:14px; height:0; border-top:2px dashed var(--ref); background:none; border-radius:0; }
svg text { font-family:inherit; font-size:13px; }
.label { fill:var(--fg); } .value, .tick { fill:var(--muted); font-variant-numeric:tabular-nums; }
.bar { fill:var(--bar); } .bar.low { fill:url(#hatch); stroke:var(--bar); stroke-width:1; } .bad { fill:var(--bad); }
.hatch-bg { fill:var(--bar); opacity:.25; } .hatch-line { fill:var(--bar); }
.grid { stroke:var(--line); } .ref { stroke:var(--ref); stroke-dasharray:4 3; stroke-width:1.5; }
.hit { fill:transparent; } g:hover .bar { filter:brightness(1.15); }
.table-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:8px 12px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
th { color:var(--muted); font-weight:600; } th:first-child, td:first-child { text-align:left; }
.pill { display:inline-block; margin-left:6px; padding:0 8px; border-radius:999px; font-size:12px; border:1px solid var(--ok); color:var(--ok); }
.pill.no { border-color:var(--line); color:var(--muted); }
details { border-top:1px solid var(--line); padding-top:12px; } summary { cursor:pointer; font-weight:600; }
details ul { padding-left:1.2em; display:flex; flex-direction:column; gap:4px; max-width:72ch; }
"""


def build_page(metrics: dict, rates: pd.DataFrame | None, tests: pd.DataFrame | None) -> str:
    sections = [section_models(metrics)]
    if rates is not None:
        hours = rates[rates["dimension"] == "hour_of_day"]
        base = hours if not hours.empty else rates[rates["dimension"] == rates["dimension"].iloc[0]]
        avg = base["frauds"].sum() / base["transactions"].sum()
        test_by_dim = {t["dimension"]: t for _, t in tests.iterrows()} if tests is not None else {}
        for dim, rows in rates.groupby("dimension", sort=False):
            sections.append(section_dimension(dim, rows, test_by_dim.get(dim), avg))
        if tests is not None and not tests.empty:
            sections.append(section_tests(tests))

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Fraud Detection Results</title><style>{CSS}</style></head><body>{HATCH_DEFS}<main>'
            f'<header><h1>Fraud Detection Results</h1>{section_summary(metrics)}</header>'
            f'{"".join(sections)}{NOTES}'
            f'<p class="stamp">Generated {stamp} by src/dashboard.py.</p>'
            f'</main></body></html>')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports-dir", default=REPORTS_DIR, type=Path)
    parser.add_argument("--tableau-dir", default=TABLEAU_DIR, type=Path)
    parser.add_argument("--out", default=REPORTS_DIR / "dashboard.html", type=Path)
    args = parser.parse_args(argv)

    metrics, rates, tests = load_results(args.reports_dir, args.tableau_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_page(metrics, rates, tests), encoding="utf-8")
    print(f"Wrote dashboard to {args.out}")


if __name__ == "__main__":
    main()

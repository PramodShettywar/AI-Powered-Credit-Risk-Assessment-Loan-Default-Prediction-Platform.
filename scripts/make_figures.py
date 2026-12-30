"""Draw the documentation figures in docs/figures/ from the saved results in artifacts/.

Usage: python scripts/make_figures.py   (needs requirements-dev.txt)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#17212b", "#56636f", "#dfe5ea"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight",
})


def load(name: str):
    return json.loads((ROOT / "artifacts" / f"{name}.json").read_text())


def percent(ax, which="both"):
    if which in ("both", "x"):
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if which in ("both", "y"):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def eda():
    """Why late loans cannot be labelled, and how well single inputs separate defaults."""
    d = load("eda")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.75})
    a.plot([r["year"] for r in d["censoring"]], [r["resolved_share"] for r in d["censoring"]], color=BLUE, lw=2, marker="o", ms=5)
    a.axvline(2015.8, color=MUTED, ls="--", lw=1.2)
    a.text(2015.6, 0.05, "Labels stop at\nOctober 2015", ha="right", color=MUTED)
    a.set(title="Share of loans with a final status", xlabel="Origination year", ylim=(0, 1.05), xticks=range(2007, 2019, 2))
    percent(a, "y"); a.grid(axis="x", visible=False)
    f = sorted(d["features"], key=lambda r: r["univariate_auc"])[-12:]
    b.barh([r["label"] for r in f], [r["univariate_auc"] - 0.5 for r in f], left=0.5, color=BLUE, height=0.55)
    for i, r in enumerate(f):
        b.text(r["univariate_auc"] + 0.001, i, f"{r['univariate_auc']:.3f}", va="center", fontsize=9)
    b.set(title="ROC-AUC of each input alone (training data)", xlim=(0.5, 0.6)); b.grid(axis="y", visible=False)
    fig.savefig(OUT / "eda.png"); plt.close(fig)


def performance():
    """Discrimination and calibration of the champion on the out-of-time test period."""
    m = load("metrics"); champ = m["models"][m["champion"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"wspace": 0.28})
    for key, color in (("logistic", ORANGE), (m["champion"], BLUE)):
        r = m["models"][key]
        a.plot([p["fpr"] for p in r["roc"]], [p["tpr"] for p in r["roc"]], color=color, lw=2, label=f"{r['name']} (AUC {r['test']['roc_auc']:.3f})")
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.2, label="Chance"); a.legend(frameon=False, loc="lower right")
    a.set(title="ROC curve, 2015 test loans", xlabel="Good loans wrongly flagged", ylabel="Defaults caught"); percent(a)
    c = champ["calibration_curve"]; top = max(max(p["predicted"], p["observed"]) for p in c) * 1.08
    b.plot([0, top], [0, top], color=MUTED, ls="--", lw=1.2, label="Perfect calibration")
    b.plot([p["predicted"] for p in c], [p["observed"] for p in c], color=BLUE, lw=2, marker="o", ms=5, label=champ["name"]); b.legend(frameon=False, loc="upper left")
    b.set(title="Calibration by risk decile", xlabel="Predicted PD", ylabel="Observed default rate"); percent(b)
    fig.savefig(OUT / "performance.png"); plt.close(fig)


def shap_summary():
    """Global importance: average absolute SHAP value."""
    g = load("global_shap"); f = g["features"][:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([r["label"] for r in f], [r["mean_abs_log_odds"] for r in f], color=BLUE, height=0.55)
    for i, r in enumerate(f):
        ax.text(r["mean_abs_log_odds"] + 0.003, i, f"{r['mean_abs_log_odds']:.2f}", va="center", fontsize=9)
    ax.set(title="Most influential features", xlabel="Mean absolute SHAP value (log-odds)"); ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "shap_global.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (eda, performance, shap_summary):
        draw()
    print("Wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))), file=sys.stderr)

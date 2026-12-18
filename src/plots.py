"""Step 4: draw the report figures from the saved results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT, load

RES, FIG = ROOT / "results", ROOT / "results" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MAIN, SOFT = "#6d2e46", "#d7bfc7"
COND = {"all data": "#257de0", "5% defaulters": "#f47230"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def status():
    df = load()
    code = df["PAY_0"].clip(upper=3)
    g = df.groupby(code)["y"].agg(["mean", "size"])
    labels = {-2: "-2\n(undocumented)", -1: "-1\npaid duly", 0: "0\n(undocumented)",
              1: "1\n1 month late", 2: "2\n2 months late", 3: "3+\n3+ months late"}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(range(len(g)), g["mean"] * 100, width=0.6, color=MAIN)
    for i, (rate, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, rate * 100 + 1.5, f"{rate:.0%}", ha="center", fontweight="bold")
        ax.text(i, rate * 100 + 6.5, f"n={n:,}", ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(g)), [labels[c] for c in g.index], fontsize=9.5)
    ax.axhline(df["y"].mean() * 100, color=MUTED, lw=0.8, ls=":")
    ax.text(len(g) - 0.6, df["y"].mean() * 100 + 1.5, "all clients 22%", color=MUTED,
            fontsize=9.5, ha="right")
    ax.set(ylim=(0, 90), ylabel="Defaulted next month, %",
           xlabel="Repayment status in September 2005")
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "status.png")


def validation():
    table = pd.read_csv(RES / "validation.csv")
    runs = pd.read_csv(RES / "validation_runs.csv")
    best = table[table["family"] != "Baseline"].drop_duplicates("family")
    rows = list(zip(best["family"], best["setting"]))
    rows += [("Baseline", "September status only"), ("Baseline", "base rate")]
    labels = {"September status only": "September status only", "base rate": "Base rate"}
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, (family, setting) in enumerate(rows):
        folds = runs[(runs["family"] == family) & (runs["setting"] == setting)]["AUC"]
        color = SOFT if family == "Baseline" else MAIN
        ax.scatter(folds, [i] * len(folds), s=22, color=color, alpha=0.6, linewidth=0)
        ax.scatter([folds.mean()], [i], s=120, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3)
        ax.text(folds.max() + 0.01, i, f"{folds.mean():.3f}", va="center", fontweight="bold")
    ax.set_yticks(range(len(rows)),
                  [labels.get(s, f) if f == "Baseline" else f for f, s in rows], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0.47, 0.84), xlabel="Validation ROC AUC (higher is better)")
    ax.set_title("Large dot: mean of 5 folds. Small dots: single folds.",
                 fontsize=9.5, fontweight="normal", color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    save(fig, "validation.png")


def paper():
    s = pd.read_csv(RES / "paper_summary.csv")
    methods = ["none", "undersampling", "oversampling", "SMOTE"]
    names = ["None", "Under-\nsampling", "Over-\nsampling", "SMOTE"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for family, marker, ls in (("Logistic regression", "o", "-"), ("Boosting", "s", "--")):
        for cond, color in COND.items():
            d = s[(s["family"] == family) & (s["condition"] == cond)].set_index("method").loc[methods]
            label = f"{family}, {cond}"
            axes[0].plot(range(4), d["AUC"], marker=marker, ls=ls, color=color, lw=2,
                         ms=7, mec="white", label=label)
            axes[1].plot(range(4), d["cal. intercept"], marker=marker, ls=ls, color=color,
                         lw=2, ms=7, mec="white")
            axes[2].plot(range(4), d["mean predicted"] / d["observed rate"], marker=marker,
                         ls=ls, color=color, lw=2, ms=7, mec="white")
    titles = ("Ranking: AUC barely moves", "Calibration intercept (0 is ideal)",
              "Mean predicted risk / actual rate")
    for ax, title in zip(axes, titles):
        ax.set_xticks(range(4), names)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylim(0.70, 0.80)
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[2].axhline(1, color=MUTED, lw=0.8)
    axes[2].set_ylim(0, 9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "paper.png")


def calibration_curve():
    c = pd.read_csv(RES / "test_calibration.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 0.8], [0, 0.8], color=MUTED, lw=1, ls=":")
    ax.plot(c["mean_predicted"], c["observed_rate"], color=MAIN, lw=2, marker="o",
            ms=7, mec="white")
    ax.annotate("perfect calibration", (0.62, 0.58), rotation=38, color=MUTED, fontsize=10)
    ax.set(xlim=(0, 0.8), ylim=(0, 0.8), xlabel="Mean predicted risk (10 groups of 600)",
           ylabel="Observed default rate")
    ax.grid(color=GRID, lw=0.8)
    save(fig, "test_calibration.png")


def groups():
    g = pd.read_csv(RES / "test_groups.csv")
    g = g[g["grouping"].isin(["Credit limit (NT$)", "Education"])]
    order = ["up to 50k", "50k-140k", "140k-240k", "over 240k",
             "graduate school", "university", "high school", "other"]
    g = g.set_index("group").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = range(len(g))
    ax.bar(x, g["AUC"], width=0.6, color=[MAIN] * 4 + [SOFT] * 4)
    for i, (auc, n) in enumerate(zip(g["AUC"], g["n"])):
        ax.text(i, auc + 0.01, f"{auc:.2f}", ha="center", fontsize=10)
    ax.set_xticks(list(x), [f"{a}\nn={n}" for a, n in zip(g["group"], g["n"])], fontsize=9.5)
    ax.text(1.5, 0.95, "Credit limit (NT$)", ha="center", fontweight="bold")
    ax.text(5.5, 0.95, "Education", ha="center", fontweight="bold")
    ax.set(ylim=(0.4, 1.0), ylabel="Test ROC AUC")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "test_groups.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    status(), validation(), paper(), calibration_curve(), groups()

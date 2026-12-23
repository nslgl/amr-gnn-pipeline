"""Figures for the AMR evaluation paper.
Usage: python figures/make_figs.py [output_dir] [results_dir]
Defaults: output_dir = this folder, results_dir = ../results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "results"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else HERE)
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
    "axes.linewidth": 0.6, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#191919", "xtick.major.width": 0.6,
    "ytick.major.width": 0, "xtick.major.size": 3, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "path",
})
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
# one hue, light -> dark, for ordered split schemes
B_RANDOM, B_ST, B_PROJ = "#a8cdf3", "#5aa0ea", "#1458a8"

LAB = {  # row labels with italic species
    "Ec amoxicillin_clavulanic_acid": r"$\mathit{E.\ coli}$ amoxicillin/clavulanic acid",
    "Ec cefoxitin": r"$\mathit{E.\ coli}$ cefoxitin",
    "Ec piperacillin_tazobactam": r"$\mathit{E.\ coli}$ piperacillin/tazobactam",
    "Kp amikacin": r"$\mathit{K.\ pneumoniae}$ amikacin",
    "Kp ampicillin_sulbactam": r"$\mathit{K.\ pneumoniae}$ ampicillin/sulbactam",
    "Kp aztreonam": r"$\mathit{K.\ pneumoniae}$ aztreonam",
    "Kp cefoxitin": r"$\mathit{K.\ pneumoniae}$ cefoxitin",
    "Kp nitrofurantoin": r"$\mathit{K.\ pneumoniae}$ nitrofurantoin",
    "Kp piperacillin_tazobactam": r"$\mathit{K.\ pneumoniae}$ piperacillin/tazobactam",
    "Kp tetracycline": r"$\mathit{K.\ pneumoniae}$ tetracycline",
    "Kp tigecycline": r"$\mathit{K.\ pneumoniae}$ tigecycline",
    "Mtb ethambutol": r"$\mathit{M.\ tuberculosis}$ ethambutol",
}


def short(p):
    return (p.replace("klebsiella_pneumoniae__", "Kp ").replace("escherichia_coli__", "Ec ")
             .replace("mycobacterium_tuberculosis__", "Mtb "))


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.08, **kw)
    plt.close(fig)


# ---------------------------------------------------------------- data
d = pd.read_csv(SRC / "baselines_all.csv")
d["pair"] = d.pair.map(short)
g = (d.groupby(["pair", "scheme", "model", "block", "seed"])
       .auroc.mean().reset_index())                      # mean over folds, per seed


def gap_table():
    rows = []
    for (p, s), x in g.groupby(["pair", "scheme"]):
        L = x[x.model.isin(["logreg", "hgb"])]
        m = L.groupby(["model", "block"]).auroc.mean()
        if m.dropna().empty:
            continue
        best = m.idxmax()
        R = x[x.model == "rule_broad"].set_index("seed").auroc
        if R.empty:
            continue
        B = L[(L.model == best[0]) & (L.block == best[1])].set_index("seed").auroc
        diff = (B - R).dropna()
        rows.append(dict(pair=p, scheme=s, best=f"{best[0]}/{best[1]}", A_best=m.max(),
                         A_rule=R.mean(), gap=diff.mean(), sd=diff.std()))
    return pd.DataFrame(rows)


G = gap_table()
G.to_csv(OUT / "figure_data_gaps.csv", index=False)


# ---------------------------------------------------------------- Figure 1
def fig1():
    pivot = G.pivot(index="pair", columns="scheme", values="gap")
    sd = G.pivot(index="pair", columns="scheme", values="sd")
    order = pivot["random"].sort_values(ascending=False).index.tolist()
    n = len(order)
    fig, ax = plt.subplots(figsize=(7.2, 0.30 * n + 1.35))
    ax.set_xlim(-0.03, 0.40)
    ax.set_ylim(n - 0.4, -1.1)
    for x in (0.1, 0.2, 0.3):
        ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    spec = [("random", B_RANDOM, "o", None), ("st", B_ST, "o", None), ("project", B_PROJ, "o", None),
            ("lineage", "white", "D", B_PROJ)]
    for i, p in enumerate(order):
        vals = [pivot.loc[p, s] for s in ("random", "st", "project", "lineage") if s in pivot and pd.notna(pivot.loc[p, s])]
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [i, i], color="#c8c8c8", lw=1.4, zorder=2, solid_capstyle="round")
        for s, col, mk, edge in spec:
            if s not in pivot.columns or pd.isna(pivot.loc[p, s]):
                continue
            if s == "lineage" and not p.startswith("Mtb"):
                continue
            v = pivot.loc[p, s]
            e = sd.loc[p, s] if s in sd.columns else np.nan
            if pd.notna(e) and s in ("st", "project", "lineage"):
                ax.plot([v - e, v + e], [i, i], color=edge or col, lw=0.9, zorder=3)
            ax.scatter([v], [i], s=34 if mk == "o" else 30, marker=mk, color=col,
                       edgecolor=edge or "white", linewidth=1.0 if edge else 0.8, zorder=4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([LAB[p] for p in order], fontsize=8)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("AUROC gain of the best learned model over the catalogue rule (rule_broad); bars: ±1 SD over five seeds", fontsize=8)
    # direct notes on the two rows the text discusses
    i_t, i_g = order.index("Kp tetracycline"), order.index("Kp tigecycline")
    ax.text(pivot.loc["Kp tetracycline", "random"] + 0.015, i_t, "catalogue already works",
            va="center", fontsize=7, color=INK2)
    ax.text(pivot.loc["Kp tigecycline", "random"] + 0.015, i_g,
            f"project: {pivot.loc['Kp tigecycline', 'project']:+.2f}", va="center", fontsize=7, color=INK2)
    handles = [Line2D([], [], marker="o", ls="", color=B_RANDOM, markeredgecolor="white", markersize=6, label="random"),
               Line2D([], [], marker="o", ls="", color=B_ST, markeredgecolor="white", markersize=6, label="sequence type"),
               Line2D([], [], marker="o", ls="", color=B_PROJ, markeredgecolor="white", markersize=6, label="project"),
               Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=B_PROJ, markersize=5.5, label="lineage (TB only)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.12), ncol=4, frameon=False,
              fontsize=8, handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(left=0.37, right=0.985, top=0.93, bottom=0.12)
    save(fig, "Figure1_gain_over_catalogue")


# ---------------------------------------------------------------- Figure 2
def fig2():
    b = pd.read_csv(SRC / "baselines_splits_all.csv")
    b["pair"] = b.pair.map(short)
    idt = (b[b.baseline.isin(["proje", "ülke"])]
           .groupby(["pair", "scheme", "baseline", "seed"]).auroc.mean()
           .groupby(["pair", "scheme", "baseline"]).mean().reset_index())
    best_meta = idt.loc[idt.groupby(["pair", "scheme"]).auroc.idxmax()].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.35), sharey=True)
    order = (G[G.scheme == "random"].sort_values("A_best", ascending=False).pair.tolist())
    n = len(order)
    for ax, (scheme, title) in zip(axes, (("random", "Random split"), ("st", "Sequence-type split"))):
        ax.set_xlim(0.40, 1.01)
        ax.set_ylim(n - 0.4, -0.7)
        for x in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            ax.axvline(x, color=GRID, lw=0.6, zorder=0)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for i, p in enumerate(order):
            gg = G[(G.pair == p) & (G.scheme == scheme)]
            mm = best_meta[(best_meta.pair == p) & (best_meta.scheme == scheme)]
            if gg.empty:
                continue
            rule, learn = gg.A_rule.iloc[0], gg.A_best.iloc[0]
            meta = mm.auroc.iloc[0] if not mm.empty else np.nan
            vals = [v for v in (rule, learn, meta) if pd.notna(v)]
            flag = pd.notna(meta) and (meta - rule >= 0.10)
            if flag:
                ax.axhspan(i - 0.5, i + 0.5, color="#fdeee6", zorder=0, lw=0)
            ax.plot([min(vals), max(vals)], [i, i], color="#c8c8c8", lw=1.4, zorder=2, solid_capstyle="round")
            ax.scatter([rule], [i], s=30, marker="s", color=GREY, edgecolor="white", linewidth=0.8, zorder=4)
            if pd.notna(meta):
                ax.scatter([meta], [i], s=34, marker="o", color=ORANGE, edgecolor="white", linewidth=0.8, zorder=5)
            ax.scatter([learn], [i], s=34, marker="o", color=BLUE, edgecolor="white", linewidth=0.8, zorder=6)
        ax.set_title(title, fontsize=8.5, color=INK, pad=14, loc="left")
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("AUROC", fontsize=8)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([LAB[p] for p in order], fontsize=8)
    handles = [Line2D([], [], marker="s", ls="", color=GREY, markeredgecolor="white", markersize=6, label="catalogue rule (rule_broad)"),
               Line2D([], [], marker="o", ls="", color=ORANGE, markeredgecolor="white", markersize=6.5, label="metadata only: project or country identity"),
               Line2D([], [], marker="o", ls="", color=BLUE, markeredgecolor="white", markersize=6.5, label="best learned model"),
               Patch(facecolor="#fdeee6", edgecolor="none", label="metadata ≥ rule + 0.10")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.60, 1.02), ncol=2, frameon=False,
               fontsize=7.5, handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.80, bottom=0.10, wspace=0.06)
    save(fig, "Figure2_metadata_shortcuts")
    return best_meta


# ---------------------------------------------------------------- Figure 3
def fig3():
    s = pd.read_csv(SRC / "stratified_eval_all.csv")
    s["pair"] = s.pair.map(short)
    s = s[(s["bölme"] == "st") & (s["kırılım"] == "standart_ham") & s.katman.isin(["clsi", "CLSI"])]
    models = [("rule_broad/amr_class", "Rule"), ("logreg/amr_class", "Logistic\nregression\n(classes)"),
              ("hgb/amr_gene", "Boosting\n(genes)"), ("hgb/pgfam", "Boosting\n(protein\nfamilies)")]
    pairs = ["Kp cefoxitin", "Kp piperacillin_tazobactam", "Kp aztreonam"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    rows = []
    for ax, p in zip(axes, pairs):
        ax.set_ylim(0.5, 1.03)
        ax.set_xlim(-0.6, len(models) - 0.4)
        for y in (0.6, 0.7, 0.8, 0.9, 1.0):
            ax.axhline(y, color=GRID, lw=0.6, zorder=0)
        for j, (m, _) in enumerate(models):
            vals = {}
            for st, col, off in (("clsi", BLUE, -0.12), ("CLSI", ORANGE, 0.12)):
                r = s[(s.pair == p) & (s.model == m) & (s.katman == st)]
                if r.empty:
                    continue
                r = r.iloc[0]
                vals[st] = r.auroc
                ax.plot([j + off, j + off], [r.ci_alt, r.ci_üst], color=col, lw=1.1, zorder=3)
                ax.scatter([j + off], [r.auroc], s=30, color=col, edgecolor="white", linewidth=0.8, zorder=4)
            if len(vals) == 2:
                rows.append(dict(pair=p, model=m, clsi=vals["clsi"], CLSI=vals["CLSI"], diff=vals["clsi"] - vals["CLSI"]))
                ax.text(j, 1.012, f"+{int(round((vals['clsi'] - vals['CLSI'])*1000)+5)//10/100:.2f}", ha="center", va="bottom",
                        fontsize=7, color=INK2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([l for _, l in models], fontsize=6.8, color=INK, linespacing=1.0)
        ax.set_title(LAB[p], fontsize=8, loc="left", color=INK, pad=14)
        ax.spines["bottom"].set_color("#999999")
    axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[0].tick_params(axis="y", labelsize=7.5, length=0)
    axes[0].set_ylabel("AUROC within stratum", fontsize=8)
    # strata sizes for the legend (same across models)
    nn = s[(s.model == "rule_broad/amr_class")].groupby("katman")[["n", "azınlık"]].agg(["min", "max"])
    def rng(k, c):
        lo, hi = nn.loc[k, (c, "min")], nn.loc[k, (c, "max")]
        return f"{lo}" if lo == hi else f"{lo}–{hi}"
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markeredgecolor="white", markersize=6.5,
                      label=f"clsi stratum (n = {rng('clsi','n')} genomes)"),
               Line2D([], [], marker="o", ls="", color=ORANGE, markeredgecolor="white", markersize=6.5,
                      label=f"CLSI stratum (n = {rng('CLSI','n')} genomes)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=7.5,
               handletextpad=0.3, columnspacing=2.0)
    fig.text(0.985, 0.02, "Numbers above the points: clsi minus CLSI. Bars: 95% bootstrap interval. Sequence-type split.",
             ha="right", va="bottom", fontsize=6.5, color=INK2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.76, bottom=0.30, wspace=0.07)
    save(fig, "Figure3_label_provenance")
    pd.DataFrame(rows).to_csv(OUT / "figure_data_strata.csv", index=False)


if __name__ == "__main__":
    fig1()
    meta = fig2()
    meta.to_csv(OUT / "figure_data_metadata_baselines.csv", index=False)
    fig3()
    print("done", sorted(p.name for p in OUT.iterdir()))

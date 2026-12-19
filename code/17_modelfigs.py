"""Figures for the model benchmark (fig17) and the geotechnical model (fig18)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import style
from style import ACCENT, FACIES_COLORS, INK, MUTED

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")
K = 6


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------- 17. model benchmark
def fig_models():
    b = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
    gnn = pd.read_csv(os.path.join(TAB, "gnn_benchmark.csv"))
    lc = pd.read_csv(os.path.join(TAB, "learning_curve.csv"))
    vg = pd.read_csv(os.path.join(TAB, "resid_variogram.csv"))

    fig = plt.figure(figsize=(7.1, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 0.95], wspace=0.42)

    # (a) regression benchmark
    ax = fig.add_subplot(gs[0])
    order = ["Ridge (linear)", "Random forest", "Hist gradient boosting", "LightGBM",
             "XGBoost", "ANN (MLP 64-32)", "TabPFN (foundation model)",
             "HGB + spatial IDW"]
    ypos = np.arange(len(order))
    for i, (tgt, col, lab) in enumerate([("fines", "#1d4ed8", "fines content"),
                                         ("G0", "#0d9488", "$G_0$")]):
        vals, errs = [], []
        for m in order:
            row = b[(b.target == tgt) & (b.model.str.endswith(m))]
            vals.append(row.r2.iloc[0] if len(row) else np.nan)
            errs.append(row.r2_sd.iloc[0] if len(row) else 0)
        ax.barh(ypos + (i - 0.5) * 0.38, vals, xerr=errs, height=0.36, color=col,
                alpha=0.85, label=lab, error_kw=dict(lw=0.7, ecolor=MUTED))
    ax.set_yticks(ypos)
    ax.set_yticklabels(["Ridge", "random forest", "hist. grad. boosting", "LightGBM",
                        "XGBoost", "ANN (MLP 64-32)", "TabPFN", "best + spatial IDW"],
                       fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("$R^2$ (grouped CV by location)")
    ax.set_xlim(0, 0.78)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("Model comparison")
    ax.grid(axis="y", visible=False)

    # (b) learning curve
    ax2 = fig.add_subplot(gs[1])
    ax2.errorbar(lc.n_locations, lc.r2, yerr=lc.r2_sd, marker="o", ms=3.6,
                 color=ACCENT, lw=1.2, capsize=2)
    ax2.axhline(0.65, color=MUTED, ls=":", lw=0.8)
    ax2.annotate("ceiling of the\nexisting features", (6.5, 0.66), fontsize=6.2,
                 color=MUTED)
    ax2.set_xlabel("training locations")
    ax2.set_ylabel("$R^2$ (fines content)")
    ax2.set_ylim(-0.2, 0.85)
    ax2.set_title("Learning curve")

    # (c) residual variogram
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(vg.lag_km, vg.gamma, "o-", color=INK, ms=3.4, lw=1.0, label="residuals")
    ax3.axhline(np.nanmean(vg.gamma), color=ACCENT, ls="--", lw=0.9)
    ax3.annotate("no spatial structure\nbeyond the nugget", (2.2, np.nanmean(vg.gamma) * 1.25),
                 fontsize=6.2, color=ACCENT)
    ax3.set_xlabel("lag [km]")
    ax3.set_ylabel("$\\gamma(h)$")
    ax3.set_title("Variogram of the residuals")
    style.caption(ax, "graph models: GCN $R^2$=%.2f, GAT $R^2$=%.2f"
                  % (gnn[gnn.model == "GCN"].r2.iloc[0],
                     gnn[gnn.model == "GAT"].r2.iloc[0]))
    save(fig, "fig17_models")


# --------------------------------------------------- 18. geotechnical model
def fig_geomodel():
    u = pd.read_csv(os.path.join(TAB, "geomodel_units.csv"))
    fig = plt.figure(figsize=(7.1, 4.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.15, 0.9, 0.9, 0.9, 0.9], wspace=0.16)

    # facies mix column
    ax = fig.add_subplot(gs[0])
    for _, r in u.iterrows():
        import ast
        mix = ast.literal_eval(str(r.facies_mix))
        left = 0.0
        for f in range(1, K + 1):
            v = float(mix.get(str(f), mix.get(f, 0.0))) * 100
            if v <= 0:
                continue
            ax.add_patch(Rectangle((left, r.top), v, r.bottom - r.top,
                                   color=FACIES_COLORS[f - 1], lw=0))
            if v > 11:
                ax.annotate("F%d" % f, (left + v / 2, (r.top + r.bottom) / 2),
                            ha="center", va="center", fontsize=6.4,
                            color="white" if f in (1, 2, 3) else INK)
            left += v
        ax.annotate(r.unit, (101, (r.top + r.bottom) / 2), fontsize=8, weight="bold",
                    va="center", color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(u.bottom.max(), 0)
    ax.set_xlabel("facies share [%]")
    ax.set_ylabel("depth below seabed [m]")
    ax.set_title("Unit column")
    ax.set_xticks([0, 50, 100])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_color("#d1d5db")

    # property profiles
    props = [("gamma", "unit weight $\\gamma$ [kN/m³]", False, (18.5, 20.5)),
             ("phi", "$\\varphi'$ [°]", False, (25, 45)),
             ("G0", "$G_0$ [MPa]", True, (60, 500)),
             ("E50", "$E_{50}$ [MPa]", True, (2, 40))]
    for i, (col, lab, logx, xlim) in enumerate(props):
        axp = fig.add_subplot(gs[i + 1], sharey=ax)
        for _, r in u.iterrows():
            v = r[col]
            if not np.isfinite(v):
                continue
            axp.plot([v, v], [r.top, r.bottom], color=ACCENT, lw=3.2, alpha=0.9,
                     solid_capstyle="butt")
            axp.annotate(f"{v:.0f}" if v > 10 else f"{v:.1f}", (v, r.top + 1.2),
                         fontsize=6.0, color=INK, ha="center")
        axp.set_xlim(*xlim)
        if logx:
            axp.set_xscale("log")
        axp.set_xlabel(lab, fontsize=7)
        axp.grid(axis="y", visible=False)
        axp.tick_params(axis="y", left=False, labelleft=False)
        for sp in axp.spines.values():
            sp.set_color("#d1d5db")
    fig.axes[1].set_title("FEM parameters", fontsize=8.5)
    style.caption(ax, "median measured values per unit;\n$\\nu$ per unit in Tab. 11")
    save(fig, "fig18_geomodel")


if __name__ == "__main__":
    fig_models()
    fig_geomodel()

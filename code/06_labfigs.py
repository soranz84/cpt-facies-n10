"""Figures for the CPT <-> laboratory classification analysis (fig08..fig11)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

import style
from style import ACCENT, FACIES_COLORS, GRID, INK, MUTED

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
corr = pd.read_csv(os.path.join(TAB, "lab_correlations.csv"))
fits = json.load(open(os.path.join(OUT, "lab_fit.json")))
K = 6


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------- 8. fines vs Ic and Fr
def fig_fines():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), gridspec_kw=dict(wspace=0.26))
    d = lab[lab.fines.notna() & lab.Ic.notna()]

    ax = axes[0]
    ax.scatter(d.Ic, np.clip(d.fines, 0.15, None), s=13, c=INK, alpha=0.28,
               edgecolor="none", zorder=2)
    bins = np.array([1.2, 1.5, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.2, 3.8])
    idx = np.digitize(d.Ic.values, bins) - 1
    xc, med, lo, hi, n = [], [], [], [], []
    for i in range(len(bins)):
        v = np.clip(d.fines.values[idx == i], 0.15, None)
        if len(v) < 12:
            continue
        xc.append(np.median(d.Ic.values[idx == i])); med.append(np.median(v))
        lo.append(np.percentile(v, 25)); hi.append(np.percentile(v, 75)); n.append(len(v))
    ax.fill_between(xc, lo, hi, color=ACCENT, alpha=0.16, lw=0)
    ax.plot(xc, med, "-o", color=ACCENT, lw=1.6, ms=3.6, zorder=4, label="binned median")
    ic = np.linspace(1.2, 3.7, 200)
    f = fits["fines_vs_Ic"]
    ax.plot(ic, 10 ** (f["intercept"] + f["slope"] * ic) - 0.5, "--", color=INK,
            lw=1.0, label=f"fit: $\\log_{10}$FC = {f['intercept']:.2f} "
                          f"{f['slope']:+.2f}$I_c$")
    ax.axhline(5, color=MUTED, lw=0.7, ls=":")
    ax.annotate("5 % fines", (3.65, 5.6), fontsize=6.4, color=MUTED, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("soil behaviour type index $I_c$ [–]")
    ax.set_ylabel("fines content (< 63 µm) [%]")
    ax.set_xlim(1.15, 3.75); ax.set_ylim(0.12, 130)
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title(f"Fines content from $I_c$  ($R^2$={f['r2']:.2f}, n={f['n']})")

    ax = axes[1]
    d2 = lab[lab.fines.notna() & lab.Fr.notna()]
    ax.scatter(d2.Fr, np.clip(d2.fines, 0.15, None), s=13, c=INK, alpha=0.28,
               edgecolor="none")
    fr = np.logspace(np.log10(0.3), np.log10(8), 100)
    g = fits["fines_vs_Fr"]
    ax.plot(fr, 10 ** (g["intercept"] + g["slope"] * np.log10(fr)) - 0.5, "--",
            color=ACCENT, lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("friction ratio $F_r$ [%]")
    ax.set_ylabel("fines content [%]")
    ax.set_xlim(0.3, 8); ax.set_ylim(0.12, 130)
    ax.set_title(f"Fines content from $F_r$  ($R^2$={g['r2']:.2f}, n={g['n']})")
    style.caption(ax, "log–log regression; the cone friction is a much weaker predictor")
    save(fig, "fig08_fines")


# ------------------------------------------------------ 9. correlation matrix
def fig_corr():
    order_lab = ["fines", "silt", "clay", "sand", "gravel", "D10", "D60", "Cu",
                 "w", "rho_d", "rho_s", "k_m_s", "LL", "PI", "CaCO3_CO2", "LOI"]
    names = {"fines": "fines\n<63 µm", "silt": "silt", "clay": "clay", "sand": "sand",
             "gravel": "gravel", "D10": "$D_{10}$", "D60": "$D_{60}$", "Cu": "$C_u$",
             "w": "water\ncontent", "rho_d": "dry\ndensity", "rho_s": "particle\ndensity",
             "k_m_s": "permeability", "LL": "$w_L$", "PI": "$I_P$",
             "CaCO3_CO2": "carbonate", "LOI": "LOI"}
    cpt = ["Qtn", "Ic", "Fr", "Bq"]
    M = np.full((len(cpt), len(order_lab)), np.nan)
    N = np.zeros_like(M)
    for i, c in enumerate(cpt):
        for j, l in enumerate(order_lab):
            q = corr[(corr.cpt == c) & (corr.lab == l)]
            if len(q) and q.iloc[0].n >= 25:
                M[i, j] = q.iloc[0].spearman
                N[i, j] = q.iloc[0].n

    fig, ax = plt.subplots(figsize=(7.1, 2.15))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f1f5f9")
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -0.8, 0.8), aspect="auto")
    ax.set_xticks(range(len(order_lab)))
    ax.set_xticklabels([names[l] for l in order_lab], fontsize=6.4)
    ax.set_yticks(range(len(cpt)))
    ax.set_yticklabels(["$Q_{tn}$", "$I_c$", "$F_r$", "$B_q$"], fontsize=8)
    for i in range(len(cpt)):
        for j in range(len(order_lab)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i,j]:+.2f}".replace("+0.", ".").replace("-0.", "–."),
                        ha="center", va="center", fontsize=6.0,
                        color="white" if abs(M[i, j]) > 0.45 else INK)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.012)
    cb.set_label("Spearman $\\rho$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("CPT vs laboratory classification — rank correlation")
    style.caption(ax, "grey = fewer than 25 paired samples", loc="upper right")
    save(fig, "fig09_corr")


# ---------------------------------------------------------- 10. RF model
def fig_rf():
    d = lab[lab.fines_pred.notna()]
    r = fits["rf_fines"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0),
                             gridspec_kw=dict(wspace=0.28, width_ratios=[1, 0.62]))
    ax = axes[0]
    ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls="--")
    sc = ax.scatter(d.fines, d.fines_pred, s=14, c=d.Qtn, cmap="viridis",
                    norm=plt.matplotlib.colors.LogNorm(), alpha=0.85,
                    edgecolor="white", linewidth=0.25)
    ax.set_xlabel("observed fines content [%]")
    ax.set_ylabel("predicted fines content [%]")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    ax.set_title(f"Random forest, location-wise CV  ($R^2$={r['r2']:.2f}, "
                 f"MAE={r['mae']:.1f} %)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("$Q_{tn}$ [–]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    ax2 = axes[1]
    lab_names = ["$\\log Q_{tn}$", "$F_r$", "$B_q$"]
    imp = np.array(r["importance"])
    o = np.argsort(imp)
    ax2.barh([lab_names[i] for i in o], imp[o], color=ACCENT, height=0.55)
    for i, v in zip(o, imp[o]):
        ax2.annotate(f"{v:.2f}", (v, list(o).index(i)), xytext=(4, 0),
                     textcoords="offset points", va="center", fontsize=7, color=INK)
    ax2.set_xlabel("permutation-free importance [–]")
    ax2.set_xlim(0, max(imp) * 1.25)
    ax2.set_title("relative importance")
    ax2.grid(axis="y", visible=False)
    style.caption(ax, f"{r['n']} samples, {r['n_groups']} locations held out in turn")
    save(fig, "fig10_rf")


# ------------------------------------------- 11. facies vs granulometry
def fig_granulo():
    d = lab[lab.fines.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1),
                             gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
    ax = axes[0]
    data, pos = [], []
    for f in range(1, K + 1):
        v = np.clip(d[d.facies == f].fines.dropna().values, 0.15, None)
        if len(v) > 5:
            data.append(v); pos.append(f)
    bp = ax.boxplot(data, positions=pos, widths=0.62, patch_artist=True,
                    showfliers=False, medianprops=dict(color="white", lw=1.1),
                    whiskerprops=dict(color=MUTED, lw=0.7),
                    capprops=dict(color=MUTED, lw=0.7))
    for patch, p in zip(bp["boxes"], pos):
        patch.set_facecolor(FACIES_COLORS[p - 1])
        patch.set_edgecolor("white"); patch.set_linewidth(0.6)
    rng = np.random.RandomState(0)
    for f in pos:
        v = np.clip(d[d.facies == f].fines.dropna().values, 0.15, None)
        ax.scatter(f + rng.normal(0, 0.08, len(v)), v, s=5, color=INK, alpha=0.18,
                   edgecolor="none", zorder=0)
    ax.set_yscale("log")
    ax.set_xticks(range(1, K + 1))
    ax.set_xticklabels([f"F{i}" for i in range(1, K + 1)])
    ax.set_ylabel("fines content [%]")
    ax.set_xlabel("facies (increasing $Q_{tn}$)")
    ax.set_title("Granulometry per facies")
    ax.grid(axis="x", visible=False)

    ax2 = axes[1]
    comp = d.groupby("facies")[["gravel", "sand", "silt", "clay"]].median()
    comp = comp.reindex(range(1, K + 1))
    cols = ["gravel", "sand", "silt", "clay"]
    shades = ["#facc15", "#fde68a", "#a5b4fc", "#6366f1"]
    bottom = np.zeros(len(comp))
    for c, sh in zip(cols, shades):
        v = comp[c].fillna(0).values
        ax2.bar(comp.index, v, bottom=bottom, color=sh, width=0.66,
                edgecolor="white", linewidth=0.5, label=c)
        bottom += v
    ax2.set_xticks(range(1, K + 1))
    ax2.set_xticklabels([f"F{i}" for i in range(1, K + 1)])
    ax2.set_xlabel("facies")
    ax2.set_ylabel("median mass fraction [%]")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower left", ncol=2, fontsize=6.6)
    ax2.set_title("Median grading by facies")
    ax2.grid(axis="x", visible=False)
    save(fig, "fig11_granulo")


if __name__ == "__main__":
    fig_fines()
    fig_corr()
    fig_rf()
    fig_granulo()

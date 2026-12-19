"""Figures for the borehole-geophysics section (fig15, fig16)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats

import style
from style import ACCENT, FACIES_COLORS, INK, MUTED

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
raw = pd.read_parquet(os.path.join(OUT, "ps_logs.parquet"))
geol = pd.read_parquet(os.path.join(OUT, "geol_facies.parquet"))
K = 6


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------- 15. composite geophysical logs
def fig_logs():
    picks = ["N10_30", "N10_15"]
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 4.4), sharey=True,
                             gridspec_kw=dict(wspace=0.1,
                                              width_ratios=[1.25, 0.95, 0.95, 0.95, 0.3]))
    for i, s in enumerate(picks):
        d = ps[ps.loca == s].sort_values("z")
        col = FACIES_COLORS[i * 3 + 1]
        ax = axes[0]
        ax.plot(d.GR, d.z, color=col, lw=0.8, label=s.replace("N10_", ""))
        ax.fill_betweenx(d.z, 0, d.GR, color=col, alpha=0.12, lw=0)
        ax.set_xlim(0, 55)
        ax.set_xlabel("natural gamma [API]")
        ax.set_title("gamma")
        ax = axes[1]
        ax.plot(d.vs, d.z, color=col, lw=0.9)
        ax.set_xlim(100, 480)
        ax.set_xlabel("$V_s$ [m/s]")
        ax.set_title("shear velocity")
        ax = axes[2]
        ax.plot(d.G0, d.z, color=col, lw=0.9)
        ax.set_xscale("log")
        ax.set_xlim(30, 900)
        ax.set_xlabel("$G_0$ [MPa]")
        ax.set_title("shear modulus")
        ax = axes[3]
        ax.plot(d.Qtn, d.z, color=col, lw=0.9)
        ax.set_xscale("log")
        ax.set_xlim(8, 900)
        ax.set_xlabel("$Q_{tn}$ [–]")
        ax.set_title("cone resistance")
        ax = axes[4]
        for _, r in d.iterrows():
            ax.add_patch(Rectangle((0, r.z - 0.55), 1, 1.1,
                                   color=FACIES_COLORS[int(r.facies) - 1], lw=0))
        ax.set_xticks([])
        ax.set_title("facies", fontsize=8)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_color("#d1d5db")
    axes[0].set_ylim(86, 0)
    axes[0].set_ylabel("depth below seabed [m]")
    axes[0].legend(loc="lower right", fontsize=6.5, title="site", title_fontsize=6.5)
    save(fig, "fig15_logs")


# ------------------------------------- 16. what controls the small-strain modulus
def fig_g0():
    d = ps.dropna(subset=["G0", "Qtn"]).copy()
    d["sv"] = 8.75 * d.z
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.85),
                             gridspec_kw=dict(wspace=0.34,
                                              width_ratios=[1, 1, 0.95]))
    # (a) G0 vs effective stress
    ax = axes[0]
    sc = ax.scatter(d.sv, d.G0, s=8, c=d.Qtn, cmap="viridis",
                    norm=plt.matplotlib.colors.LogNorm(vmin=10, vmax=500),
                    alpha=0.6, edgecolor="none")
    m = np.isfinite(d.sv) & np.isfinite(d.G0) & (d.sv > 0)
    sl, ic, r, _, _ = stats.linregress(np.log10(d.sv[m]), np.log10(d.G0[m]))
    xs = np.logspace(np.log10(d.sv[m].min()), np.log10(d.sv[m].max()), 50)
    ax.plot(xs, 10 ** (ic + sl * np.log10(xs)), "--", color=ACCENT, lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$\\sigma'_{v0}$ [kPa]")
    ax.set_ylabel("$G_0$ [MPa]")
    ax.set_title("Small-strain modulus vs stress")
    ax.annotate("$G_0 \\propto \\sigma_{v0}^{\\prime\\,%.2f}$\n$R^2$=%.2f" % (sl, r ** 2),
                (0.04, 0.95), xycoords="axes fraction", va="top", fontsize=7,
                color=ACCENT)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("$Q_{tn}$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    # (b) G0/qt vs Qtn
    ax2 = axes[1]
    ax2.scatter(d.Qtn, d.G0_over_qt, s=6, c="#64748b", alpha=0.25, edgecolor="none")
    med = d.groupby("facies").G0_over_qt.median()
    ax2.scatter(med.index.map(lambda f: d[d.facies == f].Qtn.median()), med.values,
                s=60, c=[FACIES_COLORS[int(f) - 1] for f in med.index],
                edgecolor=INK, linewidth=0.5, zorder=5)
    for f, v in med.items():
        ax2.annotate("F%d" % f, (d[d.facies == f].Qtn.median(), v), xytext=(6, 5),
                     textcoords="offset points", fontsize=6.5, color=INK)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("$Q_{tn}$ [–]")
    ax2.set_ylabel("$G_0/q_t$ [–]")
    ax2.set_title("Modulus ratio collapses with stiffness")

    # (c) gamma by facies
    ax3 = axes[2]
    data, pos = [], []
    for f in range(1, K + 1):
        v = d[d.facies == f].GR.dropna().values
        if len(v) > 10:
            data.append(v); pos.append(f)
    bp = ax3.boxplot(data, positions=pos, widths=0.6, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.0),
                     whiskerprops=dict(color=MUTED, lw=0.7),
                     capprops=dict(color=MUTED, lw=0.7))
    for patch, p in zip(bp["boxes"], pos):
        patch.set_facecolor(FACIES_COLORS[p - 1]); patch.set_edgecolor("white")
    ax3.set_xticks(pos)
    ax3.set_xticklabels(["F%d" % p for p in pos])
    ax3.set_xlabel("facies")
    ax3.set_ylabel("natural gamma [API]")
    ax3.set_title("Gamma ray per facies")
    ax3.grid(axis="x", visible=False)
    style.caption(axes[0], "%d downhole P-S measurements, 1 m intervals" % len(d))
    save(fig, "fig16_g0")


if __name__ == "__main__":
    fig_logs()
    fig_g0()

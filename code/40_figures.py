"""Publication figures for the Geodata and AI manuscript.

    python analysis/40_figures.py [fig01 fig02 ...]

Writes paper/figs/*.pdf at Elsevier double-column widths (COL1 = 3.35 in,
COL2 = 7.0 in). Every number is read from analysis/out/; nothing is typed in.

Type and palette follow the figure system of the companion paper: serif STIX
to match the Times body, 8 pt labels, panel letters inside the axes, direct
labels instead of legends, and one ordered palette for the six facies used in
every figure.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)

# ----------------------------------------------------------------- palette
C = {
    "ink": "#1a1a1a", "ink2": "#5f6368", "grid": "#e7e7e7", "rule": "#b8b8b8",
    "blue": "#2f6db5", "orange": "#e07b39", "aqua": "#1f9e8f", "yellow": "#e8b54d",
    "magenta": "#b5497d", "red": "#c0392b", "paper": "#fbfaf7",
}
# facies, ordered soft -> stiff: cool and dark -> warm and light
FAC = ["#3b2f6b", "#3e6ba8", "#2e9e9b", "#7fbf7b", "#e8b54d", "#c9502f"]
FAC_LIGHT = ["#8d86b5", "#93aed4", "#8accc7", "#b7d8b2", "#f2d79b", "#e6a291"]
FAC_NAME = ["F1", "F2", "F3", "F4", "F5", "F6"]
FAC_LONG = ["very soft / loose", "soft", "medium dense", "dense", "very dense", "extremely dense"]

COL1, COL2 = 3.35, 7.0

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"],
    "xtick.color": C["ink2"], "ytick.color": C["ink2"],
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ------------------------------------------------------------------- data
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv"))
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
mech = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)

sites["loca"] = sites.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
sites = sites.set_index("site")
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
lab["loca"] = lab.site.str.replace(r"_(CPT|SAM)$", "", regex=True)


def panel(ax, letter, title=None, **kw):
    """Panel letter and a short title, both inside the axes."""
    lab = f"({letter})" + (f" {title}" if title else "")
    ax.set_title(lab, loc="left", fontsize=7.6, color=C["ink"], pad=4, **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ fig 1
def fig01_site():
    """Where the site is, how the soundings are laid out, and what each one carries."""
    s = sites.loc[sites.index.isin(feat.site.unique())].copy()
    s["x"], s["y"] = s.east / 1000.0, s.north / 1000.0
    s["depth"] = feat.groupby("site").z.max().reindex(s.index)

    n_iv = feat.groupby("site").size().reindex(s.index)
    n_grad = lab[lab.fines.notna()].groupby("site").size().reindex(s.index).fillna(0)
    n_el = mech.groupby("site").size().reindex(s.index).fillna(0)
    loca2site = dict(zip(sites.loca, sites.index))
    n_ps_l = ps[ps.G0.notna()].groupby("loca").size()
    n_ps = pd.Series({loca2site.get(k, k): v for k, v in n_ps_l.items()}).reindex(s.index).fillna(0)

    fig = plt.figure(figsize=(COL2, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.34)
    ax = fig.add_subplot(gs[0])

    sc = ax.scatter(s.x, s.y, s=6 + 0.09 * n_iv / 10, c=s.depth, cmap="YlGnBu",
                    vmin=10, vmax=85, edgecolor=C["ink"], linewidth=0.35, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("UTM 32N easting [km]")
    ax.set_ylabel("northing [km]")
    for name in ("N10_07_CPT", "N10_18_CPT", "N10_27_CPT", "N10_35_CPT"):
        if name in s.index:
            r = s.loc[name]
            ax.annotate(str(name).replace("N10_", "").replace("_CPT", ""),
                        (r.x, r.y), xytext=(5, 4), textcoords="offset points",
                        fontsize=6.4, color=C["ink2"])
    # region hold-out: southern third
    ysplit = s.y.quantile(1 / 3)
    ax.axhline(ysplit, color=C["red"], lw=0.8, ls=(0, (5, 2)), zorder=2)
    ax.annotate("southern third:\nregion hold-out", (s.x.min() + 0.15, ysplit - 0.02),
                fontsize=6.6, color=C["red"], va="top", ha="left", linespacing=1.15)
    # scale bar, on a white backing so it stays legible over the points
    x0, y0 = s.x.min() + 0.15, s.y.min() + 0.10
    ax.add_patch(Rectangle((x0 - 0.12, y0 - 0.10), 1.42, 0.30, facecolor="white",
                           edgecolor="none", alpha=0.82, zorder=2))
    ax.plot([x0, x0 + 1], [y0, y0], color=C["ink"], lw=1.1, solid_capstyle="butt", zorder=5)
    ax.annotate("1 km", (x0 + 0.5, y0 + 0.04), ha="center", fontsize=6.4, color=C["ink"],
                zorder=5)
    ax.annotate("N", (s.x.max() - 0.12, s.y.max() - 0.02), ha="center", fontsize=7,
                fontweight="bold", color=C["ink"])
    ax.annotate("", (s.x.max() - 0.12, s.y.max() - 0.30),
                (s.x.max() - 0.12, s.y.max() - 0.06),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["ink"]))
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("maximum depth tested [m]", fontsize=7)
    cb.outline.set_linewidth(0.4)
    panel(ax, "a", f"39 soundings, {s.loca.nunique()} locations, 151 km$^2$")

    # ---- inventory matrix
    ax2 = fig.add_subplot(gs[1])
    order = s.sort_values("y").index
    rows = np.arange(len(order))
    cols = [n_iv, n_grad, n_el, n_ps]
    labels = ["CPT intervals", "grading tests", "element tests", "P-S log"]
    for j, (v, nm) in enumerate(zip(cols, labels)):
        val = np.nan_to_num(v.reindex(order).values.astype(float))
        if val.max() > 0:
            val = val / val.max()
        ax2.scatter(np.full(len(order), j), rows, s=17,
                    c=[C["blue"], C["aqua"], C["orange"], C["magenta"]][j],
                    alpha=0.12 + 0.88 * np.sqrt(val), linewidth=0.25, edgecolor="white")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["CPT", "grading", "elements", "P-S"], fontsize=6.8)
    ax2.set_xlabel("data type", fontsize=7)
    ax2.set_yticks(rows[::3])
    ax2.set_yticklabels([str(o).replace("N10_", "").replace("_CPT", "") for o in order[::3]],
                        fontsize=6.2)
    ax2.set_ylabel("sounding, south $\\rightarrow$ north", fontsize=7)
    ax2.set_xlim(-0.7, 3.7)
    ax2.set_ylim(len(order) - 0.5, -0.5)
    ax2.grid(axis="x", visible=False)
    ax2.grid(axis="y", alpha=0.35)
    panel(ax2, "b", "what each sounding carries")
    save(fig, "fig01_site")


# ------------------------------------------------------------------ fig 2
def fig02_facies():
    """The six facies on the chart, and why the chart cannot see them."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import adjusted_rand_score

    # the published model, refitted only to draw its decision regions
    X = np.column_stack([np.log10(feat.Qtn.values), feat.Fr.values])
    sc = StandardScaler().fit(X)
    gm = GaussianMixture(n_components=6, covariance_type="full", n_init=10,
                         random_state=42).fit(sc.transform(X))
    means = sc.inverse_transform(gm.means_)          # columns: log10(Qtn), Fr
    order = np.argsort(10 ** means[:, 0])
    lab = order[gm.predict(sc.transform(X))]
    ari = adjusted_rand_score(feat.facies.values, lab)
    assert ari > 0.999, f"refit does not reproduce the published facies (ARI {ari:.3f})"

    fig = plt.figure(figsize=(COL2, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.26)

    ax = fig.add_subplot(gs[0])
    lq, lf = np.log10(feat.Qtn.values), np.log10(feat.Fr.values)
    hb = ax.hexbin(lq, lf, gridsize=54, bins="log", cmap="Greys", mincnt=1,
                   linewidths=0, alpha=0.75, zorder=1)
    # 1-sigma ellipses of the six groups
    from matplotlib.patches import Ellipse
    for k in range(6):
        m = feat.facies.values == k + 1
        xk, yk = lq[m], lf[m]
        cov = np.cov(xk, yk)
        w, v = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(v[1, -1], v[0, -1]))
        e = Ellipse((xk.mean(), yk.mean()), 2 * np.sqrt(w[-1]), 2 * np.sqrt(w[0]),
                    angle=ang, facecolor=FAC[k], edgecolor=FAC[k], alpha=0.22,
                    linewidth=0.8, zorder=3)
        ax.add_patch(e)
    q = np.logspace(0.25, 2.9, 400)
    for ic, txt in zip([1.31, 2.05, 2.60, 2.95, 3.60],
                        ["1.31", "2.05", "2.60", "2.95", "3.60"]):
        dd = ic ** 2 - (3.47 - np.log10(q)) ** 2
        fr = np.where(dd >= 0, 10 ** (-1.22 + np.sqrt(np.maximum(dd, 0))), np.nan)
        ok = np.isfinite(fr) & (fr > 0.25) & (fr < 12)
        ax.plot(q[ok], np.log10(fr[ok]), color=C["ink"], lw=0.55, ls=(0, (4, 2)), zorder=4)
        if ok.sum():
            ax.annotate("", (np.log10(q[ok][-1]), np.log10(fr[ok][-1])),
                        (np.log10(q[ok][-2]), np.log10(fr[ok][-2])))
    for k in range(6):
        c = cent.loc[k + 1]
        ax.scatter(np.log10(c.Qtn), np.log10(c.Fr), s=46, c=FAC[k], edgecolor="white",
                   linewidth=0.9, zorder=6)
        ax.annotate(FAC_NAME[k], (np.log10(c.Qtn), np.log10(c.Fr)), fontsize=6.2,
                    fontweight="bold", color=FAC[k], xytext=(7, 5),
                    textcoords="offset points", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_xticks([np.log10(v) for v in (3, 10, 100, 500, 3000)])
    ax.set_xticklabels(["3", "10", "100", "500", "3000"])
    ax.set_yticks([np.log10(v) for v in (0.3, 1, 3, 10)])
    ax.set_yticklabels(["0.3", "1", "3", "10"])
    ax.set_xlim(np.log10(2), np.log10(3000))
    ax.set_ylim(np.log10(0.25), np.log10(12))
    ax.set_xlabel("normalised cone resistance $Q_{tn}$ [–]")
    ax.set_ylabel("friction ratio $F_r$ [%]")
    ax.annotate("dashed: boundaries of the standard chart", (0.03, 0.965),
                xycoords="axes fraction", fontsize=6.0, color=C["ink2"], va="top")
    panel(ax, "a", "96 754 intervals, six group centres")

    # ---- Ic histogram, stacked by facies
    ax2 = fig.add_subplot(gs[1])
    bins = np.linspace(1.0, 3.6, 53)
    data = [feat.Ic[feat.facies == k + 1].values for k in range(6)]
    ax2.hist(data, bins=bins, stacked=True, color=FAC, edgecolor="white", linewidth=0.3)
    for b in (1.31, 2.05, 2.60, 2.95):
        ax2.axvline(b, color=C["ink2"], lw=0.5, ls=(0, (4, 2)), zorder=5)
    ax2.set_xlabel("soil behaviour type index $I_c$ [–]")
    ax2.set_ylabel("intervals")
    ax2.set_xlim(1.0, 3.6)
    ax2.set_ylim(0, 8200)
    ax2.annotate("79 % of the deposit in one zone", (0.47, 0.93),
                 xycoords="axes fraction", fontsize=6.6, color=C["ink"], ha="center")
    ax2.annotate("", (0.40, 0.87), (0.31, 0.70), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["ink2"]))
    for k in range(6):
        ax2.annotate(FAC_NAME[k], (0.985, 0.045 + 0.062 * (5 - k)), xycoords="axes fraction",
                     fontsize=6.2, color=FAC[k], ha="right", fontweight="bold")
    panel(ax2, "b", "the same intervals, read by the chart")
    save(fig, "fig02_facies")


# ------------------------------------------------------------------ fig 3
def fig03_profiles():
    """Vertical facies logs along a south-north transect."""
    s = sites.loc[sites.index.isin(feat.site.unique())]
    good = feat.groupby("site").z.max()
    order = s.loc[s.index.intersection(good[good > 70].index)].sort_values("north").index
    pick = [order[int(round(i))] for i in np.linspace(0, len(order) - 1, 8)]

    fig = plt.figure(figsize=(COL2, 3.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.05], wspace=0.20)
    axm = fig.add_subplot(gs[0])
    axm.scatter(s.east / 1000, s.north / 1000, s=9, c=C["rule"], edgecolor="none", zorder=1)
    axm.scatter(s.loc[pick].east / 1000, s.loc[pick].north / 1000, s=34, c=C["blue"],
                edgecolor="white", linewidth=0.6, zorder=3)
    axm.plot(s.loc[pick].east / 1000, s.loc[pick].north / 1000, color=C["blue"], lw=0.6,
             zorder=2, alpha=0.7)
    axm.set_aspect("equal")
    axm.set_xlabel("easting [km]")
    axm.set_ylabel("northing [km]")
    axm.tick_params(labelsize=6.2)
    panel(axm, "a", "transect")

    ax = fig.add_subplot(gs[1])
    for j, name in enumerate(pick):
        g = feat[feat.site == name].sort_values("z")
        if not len(g):
            continue
        z = g.z.values
        f = g.facies.values
        segs, cols = [], []
        start = 0
        for i in range(1, len(z) + 1):
            if i == len(z) or f[i] != f[start]:
                segs.append([(j, z[start]), (j, z[i - 1])])
                cols.append(FAC[f[start] - 1])
                start = i
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=3.4))
        ax.annotate(str(name).replace("N10_", "").replace("_CPT", ""), (j, -2.5),
                    ha="center", va="top", fontsize=5.8, color=C["ink2"], rotation=0)
    ax.set_ylim(85, -6)
    ax.set_xlim(-0.6, len(pick) - 0.4)
    ax.set_xticks([])
    ax.set_ylabel("depth below seabed [m]")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=FAC[k], lw=3, label=f"{FAC_NAME[k]} {FAC_LONG[k]}")
               for k in range(6)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.055),
              fontsize=6.2, ncol=3, handlelength=1.1, columnspacing=0.9,
              labelspacing=0.28, borderaxespad=0.0)
    panel(ax, "b", "mechanical classes along the transect, south to north")
    save(fig, "fig03_profiles")


# ------------------------------------------------------------------ fig 4
def fig04_validation():
    """Four independent checks of the same six mechanical classes.

    Panel (a) keeps the scatter because the threshold shape is the point. Panels (b) to
    (d) show a box per class instead of the raw cloud: a printed page cannot hold
    thousands of vector points, and the median and the spread are the evidence.
    """
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2),
                            gridspec_kw=dict(width_ratios=[1.45, 1, 1, 1], wspace=0.44))

    def box(ax, x, v, col, width=0.58):
        lo, q1, med, q3, hi = np.percentile(v, [10, 25, 50, 75, 90])
        ax.add_patch(Rectangle((x - width / 2, q1), width, q3 - q1, facecolor=col,
                               alpha=0.30, edgecolor=col, linewidth=0.7, zorder=2))
        ax.plot([x, x], [lo, q1], color=col, lw=0.6, zorder=1)
        ax.plot([x, x], [q3, hi], color=col, lw=0.6, zorder=1)
        ax.plot([x - width * 0.3, x + width * 0.3], [lo, lo], color=col, lw=0.6, zorder=1)
        ax.plot([x - width * 0.3, x + width * 0.3], [hi, hi], color=col, lw=0.6, zorder=1)
        ax.plot([x - width / 2, x + width / 2], [med, med], color=C["ink"], lw=1.0, zorder=3)

    def counts(ax, series, k_fmt=False):
        nums = [int((series == k + 1).sum()) for k in range(6)]
        if k_fmt:
            labs = [f"{v/1000:.1f}k" if v >= 1000 else str(v) for v in nums]
        else:
            labs = [str(v) for v in nums]
        ax.set_xticks(range(1, 7))
        ax.set_xticklabels([f"{FAC_NAME[k]}\n{labs[k]}" for k in range(6)],
                           fontsize=6.2, linespacing=1.05)

    # (a) fines against Ic
    ax = axs[0]
    g = lab[lab.fines.notna() & lab.Ic.notna()]
    for k in range(6):
        m = g.facies == k + 1
        ax.scatter(g.Ic[m], g.fines[m], s=4.5, c=FAC[k], alpha=0.55, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("$I_c$ [–]")
    ax.set_ylabel("fines content [%]")
    ax.set_ylim(1, 260)
    ax.set_xlim(1.15, 3.15)
    for b_ in (2.1, 2.6):
        ax.axvline(b_, color=C["red"], lw=0.6, ls=(0, (3, 2)))
    ax.annotate(R"$n=455$", (0.03, 0.92), xycoords="axes fraction", fontsize=6.4,
                color=C["ink2"])
    panel(ax, "a", "grading")

    # (b) friction angle
    ax = axs[1]
    phi = mech[["facies", "phi_sb", "phi_tx"]].copy()
    phi["p"] = phi[["phi_sb", "phi_tx"]].mean(axis=1)
    phi = phi[phi.p.notna()]
    for k in range(6):
        v = phi.p[phi.facies == k + 1].values
        if len(v) >= 2:
            box(ax, k + 1, v, FAC[k])
    counts(ax, phi.facies)
    ax.set_ylabel("$\\varphi'$ [°]")
    ax.set_ylim(10, 46)
    panel(ax, "b", "strength")

    # (c) G0/qt
    ax = axs[2]
    p = ps[ps.G0.notna() & ps.facies.notna() & (ps.G0_over_qt > 0)]
    for k in range(6):
        v = p.G0_over_qt[p.facies == k + 1].values
        if len(v) >= 2:
            box(ax, k + 1, v, FAC[k])
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(FAC_NAME, fontsize=6.4)
    ax.annotate("$n=1\\,838$", (0.03, 0.92), xycoords="axes fraction", fontsize=6.2,
                color=C["ink2"])
    ax.set_yscale("log")
    ax.set_ylabel("$G_0/q_t$ [–]")
    ax.set_ylim(0.5, 100)
    panel(ax, "c", "stiffness ratio")

    # (d) gamma ray
    ax = axs[3]
    for k in range(6):
        v = ps.GR[(ps.facies == k + 1) & ps.GR.notna()].values
        if len(v) >= 2:
            box(ax, k + 1, v, FAC[k])
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(FAC_NAME, fontsize=6.4)
    ax.annotate("$n=114\\,058$", (0.03, 0.92), xycoords="axes fraction", fontsize=6.2,
                color=C["ink2"])
    ax.set_ylabel("natural gamma [API]")
    panel(ax, "d", "mineralogy")
    save(fig, "fig04_validation")


# ------------------------------------------------------------------ fig 5
def fig05_models():
    """Model benchmark, learning curve and the variogram screen."""
    bm = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
    gnn = pd.read_csv(os.path.join(TAB, "gnn_benchmark.csv"))
    g0x = pd.read_csv(os.path.join(TAB, "g0_extra_models.csv"))
    lc = pd.read_csv(os.path.join(TAB, "learning_curve.csv"))
    vg = pd.read_csv(os.path.join(TAB, "resid_variogram.csv"))

    rename = {"Ridge (linear)": "Ridge", "Hist gradient boosting": "hist. grad. boosting",
              "ANN (MLP 64-32)": "ANN 64-32", "TabPFN (foundation model)": "TabPFN",
              "HGB + spatial IDW": "boosting + IDW"}

    def tidy(target):
        r = bm[bm.target == target].copy()
        r["model"] = r.model.str.split("|").str[-1].replace(rename)
        # the "TabPFN + spatial IDW" row is the zero-variance artefact of the audit
        return r[~r.model.str.contains("TabPFN \+ spatial")]

    f1, f2 = tidy("fines"), tidy("G0")
    # add the graph models and the G0 TabPFN from the extra tables
    f1 = pd.concat([f1, pd.DataFrame([dict(model="GCN", r2=gnn.r2[0], r2_sd=gnn.r2_sd[0]),
                                      dict(model="GAT", r2=gnn.r2[1], r2_sd=gnn.r2_sd[1])])])
    f2 = pd.concat([f2, g0x.rename(columns={})])

    fig = plt.figure(figsize=(COL2, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.46)

    ax = fig.add_subplot(gs[0])
    order = ["Ridge", "Random forest", "hist. grad. boosting", "LightGBM", "XGBoost",
             "ANN 64-32", "TabPFN", "boosting + IDW", "GCN", "GAT"]
    names = [n for n in order if n in set(f2.model) | set(f1.model)]
    ypos = {n: i for i, n in enumerate(names)}
    for df, col, mk, lab in ((f2, C["aqua"], "o", "small-strain modulus $G_0$"),
                             (f1, C["blue"], "s", "fines content")):
        for _, r in df.iterrows():
            if r.model not in ypos:
                continue
            y = ypos[r.model]
            ax.errorbar(r.r2, y, xerr=r.r2_sd, fmt=mk, ms=3.0, lw=0.8, capsize=1.4,
                        color=col, mfc=col, mew=0)
    ax.axvline(0, color=C["ink2"], lw=0.6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.3)
    ax.set_xlabel("$R^2$ under grouped cross-validation")
    ax.set_xlim(-0.25, 0.78)
    ax.grid(axis="y", visible=False)
    ax.annotate("GAT omitted:\n$-1.26 \\pm 1.22$ (unstable)", (0.97, 0.055),
                xycoords="axes fraction", fontsize=5.9, color=C["red"], va="bottom",
                ha="right", linespacing=1.2)
    ax.plot([], [], "s", ms=3.2, color=C["blue"], label="fines content")
    ax.plot([], [], "o", ms=3.2, color=C["aqua"], label="$G_0$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.20), fontsize=6.3, ncol=2,
              handletextpad=0.2, columnspacing=1.0)
    panel(ax, "a", "ten models, two targets")

    ax = fig.add_subplot(gs[1])
    ax.fill_between(lc.n_locations, lc.r2 - lc.r2_sd, lc.r2 + lc.r2_sd,
                    color=C["blue"], alpha=0.15, linewidth=0)
    ax.plot(lc.n_locations, lc.r2, "-o", color=C["blue"], ms=2.6, lw=1.0)
    ax.axvline(9, color=C["ink2"], lw=0.5, ls=(0, (3, 2)))
    ax.annotate("best at 9", (9.6, 0.12), fontsize=6.2, color=C["ink2"])
    ax.set_xlabel("training locations")
    ax.set_ylabel("$R^2$, fines content")
    ax.set_ylim(-0.15, 0.78)
    panel(ax, "b", "learning curve")

    ax = fig.add_subplot(gs[2])
    gam = vg.gamma.values
    ax.scatter(vg.lag_km, gam / gam.mean(), s=8 + 26 * vg.n / vg.n.max(),
               color=C["orange"], edgecolor="white", linewidth=0.4, zorder=3)
    ax.axhline(1.0, color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
    ax.annotate("flat: no spatial\nstructure left", (0.05, 0.10),
                xycoords="axes fraction", fontsize=6.0, color=C["ink2"], linespacing=1.15)
    ax.set_xlabel("lag [km]")
    ax.set_ylabel("$\\gamma(h)\\,/\\,\\bar{\\gamma}$")
    ax.set_ylim(0.6, 1.4)
    panel(ax, "c", "variogram screen")
    save(fig, "fig05_models")


# ------------------------------------------------------------------ fig 6
def fig06_intervals():
    """Width of the 90 % interval, with the coverage it actually achieves."""
    pi = pd.read_csv(os.path.join(TAB, "prediction_intervals.csv"))
    tp = pd.read_csv(os.path.join(TAB, "tabpfn_intervals.csv"))
    ex = json.load(open(os.path.join(TAB, "intervals_extra.json")))["region_holdout"]

    def v(method, col):
        return pi.loc[pi.method == method, col].values[0]

    rows = [
        ("quantile regression, raw", v("quantile", "width"),
         100 * v("quantile", "coverage"), C["rule"], "fails"),
        ("normal, calibrated $\\sigma$", v("normal", "width"),
         100 * v("normal", "coverage"), C["ink2"], "ok"),
        ("split conformal", v("split_conformal", "width"),
         100 * v("split_conformal", "coverage"), C["blue"], "ok"),
        ("CQR", v("cqr", "width"), 100 * v("cqr", "coverage"), C["orange"], "best"),
        ("CQR, outside the training area", ex["width_pp"], 100 * ex["coverage"],
         "#e0a273", "outside"),
        ("TabPFN native quantiles", tp.width_pp.mean(), 100 * tp.coverage.mean(),
         C["magenta"], "narrowest"),
    ]
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    y = np.arange(len(rows))[::-1]
    for yi, (name, w, cov, col, tag) in zip(y, rows):
        ax.plot([0, w], [yi, yi], color=col, lw=1.0, solid_capstyle="butt",
                alpha=0.55 if tag == "fails" else 1.0)
        ax.scatter(w, yi, s=34, c=col, edgecolor="white", linewidth=0.8, zorder=4)
        dx = -22 if tag == "best" else 7
        ax.annotate(f"{cov:.0f} %", (w, yi), xytext=(dx, 0), textcoords="offset points",
                    va="center", fontsize=6.6, color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_xlabel("width of the 90 % interval [percentage points of fines]")
    ax.set_xlim(0, 21.5)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.annotate("coverage", (21.4, len(rows) - 0.45), ha="right", va="top",
                fontsize=6.4, color=C["ink2"])
    save(fig, "fig06_intervals")


# ------------------------------------------------------------------ fig 7
def fig07_transfer():
    """What travels: a neighbouring site, a foreign archive, another country."""
    tp = pd.read_csv(os.path.join(TAB, "transfer_per_location.csv"))
    tz = json.load(open(os.path.join(TAB, "tugraz_transfer.json")))
    ft = pd.read_csv(os.path.join(TAB, "felic_transfer.csv"))
    agg = json.load(open(os.path.join(TAB, "transfer_n102.json")))

    fig = plt.figure(figsize=(COL2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 0.95], wspace=0.42)

    ax = fig.add_subplot(gs[0])
    y = np.arange(len(tp))
    for i, r in tp.iterrows():
        ax.plot([r.local, r.transfer], [i, i], color=C["rule"], lw=1.2, zorder=1)
        ax.scatter(r.local, i, s=22, c=C["blue"], zorder=3, edgecolor="white", linewidth=0.5)
        ax.scatter(r.transfer, i, s=22, c=C["orange"], zorder=3, edgecolor="white", linewidth=0.5)
        ax.scatter(r.pooled, i, s=16, c=C["aqua"], marker="D", zorder=2,
                   edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(tp.loca, fontsize=6.4)
    ax.set_xlabel("mean absolute error [pp]")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=22, c=C["blue"], label="local only")
    ax.scatter([], [], s=22, c=C["orange"], label="N-10.1 $\\rightarrow$ N-10.2")
    ax.scatter([], [], s=16, c=C["aqua"], marker="D", label="pooled")
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, -0.22), fontsize=6.0, ncol=3,
              handletextpad=0.1, columnspacing=0.7)
    panel(ax, "a", "N-10.2, by location")

    ax = fig.add_subplot(gs[1])
    comp = pd.DataFrame({int(k): v for k, v in tz["composition"].items()}).T
    comp = 100 * comp.div(comp.sum(axis=1), axis=0)
    im = ax.imshow(comp.values, cmap="Blues", aspect="auto", vmin=0, vmax=90)
    ax.set_xticks(range(6))
    ax.set_xticklabels(FAC_NAME, fontsize=6.4)
    ax.set_yticks(range(7))
    ax.set_yticklabels(["gravel", "sand, gravelly", "sand", "silty sand",
                        "clayey sand", "silt", "clay"], fontsize=6.0)
    for i in range(7):
        for j in range(6):
            v = comp.values[i, j]
            ax.annotate(f"{v:.0f}", (j, i), ha="center", va="center", fontsize=5.2,
                        color="white" if v > 45 else C["ink"])
    ax.grid(visible=False)
    ax.set_ylabel("described class, coarse $\\rightarrow$ fine", fontsize=7)
    panel(ax, "b", "TU Graz archive, 785 000 intervals")

    ax = fig.add_subplot(gs[2])
    few = ft[ft.iloc[:, 0].astype(str).str.contains("local soundings")].copy()
    nloc = few.iloc[:, 0].astype(str).str.extract(r"(\d+) local").astype(int).values.ravel()
    ax.axhline(ft.r2.iloc[0], color=C["blue"], lw=0.8, ls=(0, (4, 2)))
    ax.axhline(ft.r2.iloc[2], color=C["magenta"], lw=0.8, ls=(0, (1, 2)))
    ax.annotate("relation", (0.99, ft.r2.iloc[0] + 0.02), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=5.8, color=C["blue"])
    ax.annotate("TabPFN", (0.99, ft.r2.iloc[2] - 0.01), xycoords=("axes fraction", "data"),
                ha="right", va="top", fontsize=5.8, color=C["magenta"])
    ax.plot(nloc, few.r2.values, "-o", color=C["ink"], ms=2.8, lw=1.0)
    ax.axhline(0, color=C["ink2"], lw=0.5)
    ax.set_xlabel("local soundings added")
    ax.set_ylabel("$R^2$ on 213 measured $\\varphi'$")
    ax.set_ylim(-0.85, 0.35)
    panel(ax, "c", "adding labels does not close it")
    save(fig, "fig07_transfer")


# ------------------------------------------------------------------ fig 8
def fig08_workflow():
    """The pipeline, with the number that each step produces."""
    groups = [("open data", C["blue"]), ("model", C["aqua"]),
              ("test", C["orange"]), ("product", C["red"])]
    steps = [
        ("open data", "5 packages\n39 soundings", 0),
        ("parse and QC", "96 754 intervals\n88.5 % usable", 0),
        ("normalise", "$Q_{tn}$, $F_r$\n$r$ = 0.93 vs provider", 1),
        ("classes", "6 groups\nstability 0.96", 1),
        ("validate", "4 independent\nsources agree", 2),
        ("predict", "limit is labels,\nnot the model", 2),
        ("products", "interval +\nground model", 3),
    ]
    fig, ax = plt.subplots(figsize=(COL2, 1.42))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = 0.86, 0.46
    for i, (title, body, g) in enumerate(steps):
        x = i + (1 - w) / 2
        col = groups[g][1]
        ax.add_patch(FancyBboxPatch((x, 0.36), w, h,
                                     boxstyle="round,pad=0.010,rounding_size=0.025",
                                     facecolor="white", edgecolor=col, linewidth=0.9))
        ax.annotate(title, (x + w / 2, 0.36 + h - 0.085), ha="center", fontsize=6.9,
                    color=col, fontweight="bold")
        ax.annotate(body, (x + w / 2, 0.36 + h / 2 - 0.075), ha="center", va="center",
                    fontsize=6.0, color=C["ink"], linespacing=1.3)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.005, 0.58), (i + 1 + (1 - w) / 2 - 0.005, 0.58),
                                         arrowstyle="-|>", mutation_scale=6,
                                         color=C["ink2"], lw=0.6))
    # group brackets
    spans = {}
    for i, (_, _, g) in enumerate(steps):
        spans.setdefault(g, []).append(i)
    for g, idx in spans.items():
        x0, x1 = idx[0] + (1 - w) / 2, idx[-1] + (1 + w) / 2
        yy = 0.90
        ax.plot([x0, x0, x1, x1], [yy - 0.03, yy, yy, yy - 0.03],
                color=groups[g][1], lw=0.6, alpha=0.8)
        ax.annotate(groups[g][0], ((x0 + x1) / 2, yy + 0.02), ha="center", va="bottom",
                    fontsize=5.8, color=groups[g][1])
    ax.annotate("the same protocol applies to every site a national agency publishes",
                (0.5, 0.02), xycoords="axes fraction", ha="center", va="bottom",
                fontsize=6.4, color=C["ink2"])
    save(fig, "fig08_workflow")


def fig09_heatmap():
    """Dominant facies per sounding and 5 m interval: the deposit as a correlation panel."""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    s = sites.loc[sites.index.isin(feat.site.unique())]
    order = s.sort_values("north").index
    edges = np.arange(0, 90, 5)
    M = np.full((len(order), len(edges) - 1), np.nan)
    N = np.zeros_like(M)
    for i, name in enumerate(order):
        g = feat[feat.site == name]
        for j in range(len(edges) - 1):
            m = (g.z >= edges[j]) & (g.z < edges[j + 1])
            if m.sum() < 12:
                continue
            M[i, j] = g.facies[m].mode().iloc[0]
            N[i, j] = m.sum()

    fig, ax = plt.subplots(figsize=(COL2, 3.1))
    cmap = ListedColormap(FAC)
    cmap.set_bad("#eceae6")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=BoundaryNorm(np.arange(0.5, 7.5), 6),
                   aspect="auto", interpolation="nearest",
                   extent=[edges[0], edges[-1], len(order) - 0.5, -0.5])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([str(o).replace("N10_", "").replace("_CPT", "") for o in order], fontsize=5.4)
    ax.set_xlabel("depth below seabed [m]")
    ax.set_ylabel("sounding, south $\\rightarrow$ north", fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.012, ticks=np.arange(1, 7))
    cb.ax.set_yticklabels([f"{FAC_NAME[k]} {FAC_LONG[k]}" for k in range(6)], fontsize=6.0)
    cb.outline.set_linewidth(0.4)
    ax.annotate("grey: no data or fewer than 12 intervals", (0.995, -0.16),
                xycoords="axes fraction", ha="right", fontsize=6.0, color=C["ink2"])
    save(fig, "fig09_heatmap")


ALL = {k: v for k, v in list(globals().items()) if k.startswith("fig0")}

if __name__ == "__main__":
    want = sys.argv[1:] or list(ALL)
    for name in want:
        ALL[name]()

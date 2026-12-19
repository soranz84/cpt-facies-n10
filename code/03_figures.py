"""Figures for the N-10.1 CPT facies analysis (written to analysis/figs/)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import style
from style import (ACCENT, CMAP_FACIES, CMAP_SEQ, FACIES_COLORS, FACIES_NAMES, GRID,
                   INK, MUTED, fr_of, ic_of)

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")
os.makedirs(FIG, exist_ok=True)

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
diag = pd.read_csv(os.path.join(TAB, "cluster_selection.csv"))
K = 6


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ 1. map
def fig_map():
    s = sites.loc[sites.index.isin(feat.site.unique())].copy()
    s["x"] = s.east / 1000
    s["y"] = s.north / 1000
    s["zdep"] = feat.groupby("site").z.max().reindex(s.index)

    fig = plt.figure(figsize=(7.1, 3.45))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.15, 1], height_ratios=[1, 1, 1],
                          wspace=0.14, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    sc = ax.scatter(s.x, s.y, c=s.wdep, s=16 + 1.5 * s.zdep, cmap="Blues_r",
                    edgecolor=INK, linewidth=0.45, zorder=3, vmin=39.6, vmax=42.8)
    ax.set_aspect("equal")
    ax.set_xlabel("UTM 32N easting [km]")
    ax.set_ylabel("northing [km]")
    ax.set_title("CPT locations, area N-10.1")
    ax.grid(alpha=0.3)
    for name, r in s.iterrows():
        if r.zdep > 79:
            continue
        ax.annotate(str(name).replace("_CPT", "").replace("N10_", ""),
                    (r.x, r.y), xytext=(4, -7), textcoords="offset points",
                    fontsize=6.0, color=MUTED)
    cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.015)
    cb.set_label("water depth [m LAT]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.plot([s.x.min() + 0.6, s.x.min() + 4.6], [s.y.min() + 0.7] * 2, color=INK, lw=1.8,
            solid_capstyle="butt")
    ax.annotate("4 km", (s.x.min() + 2.6, s.y.min() + 1.1), ha="center", fontsize=6.6, color=INK)
    ax.annotate("N", (0.95, 0.86), xycoords="axes fraction", fontsize=8.5, weight="bold",
                color=INK, ha="center")
    ax.annotate("", xy=(0.95, 0.975), xytext=(0.95, 0.865), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1))
    style.caption(ax, f"{len(s)} soundings - marker size proportional to max. depth")

    windows = [(0, 25, "0-25 m"), (25, 55, "25-55 m"), (55, 85, "55-81 m")]
    for i, (a, b, lab) in enumerate(windows):
        axw = fig.add_subplot(gs[i, 1])
        d = feat[(feat.z >= a) & (feat.z < b)]
        share = d.assign(stiff=d.facies >= 5).groupby("site").stiff.mean().reindex(s.index)
        sc2 = axw.scatter(s.x, s.y, c=share * 100, s=24, cmap="magma_r", vmin=0, vmax=100,
                          edgecolor=INK, linewidth=0.3, zorder=3)
        axw.set_aspect("equal")
        axw.set_title(lab, fontsize=8.0, pad=2)
        axw.set_xticks([]); axw.set_yticks([])
        axw.grid(alpha=0.2)
        for sp in axw.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        if i == 1:
            cb2 = fig.colorbar(sc2, ax=axw, fraction=0.05, pad=0.03)
            cb2.set_label("F5+F6 share [%]", fontsize=6.8)
            cb2.ax.tick_params(labelsize=6)
    save(fig, "fig01_map")


# ------------------------------------------------- 2. Robertson SBTn + centroids
def fig_sbtn():
    """Density of the normalised CPT intervals on the Robertson chart (log-log bins),
    with the marginal distribution of F_r so that the sub-unity population is explicit."""
    from matplotlib.colors import LogNorm
    lq = np.log10(feat.Qtn.values)
    fr_raw = np.clip(feat.Fr.values, 0.1, 15)
    lf = np.log10(fr_raw)
    share_below = float((fr_raw < 1).mean())
    cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)

    fig = plt.figure(figsize=(7.1, 3.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 0.42, 0.95], wspace=0.12)
    ax = fig.add_subplot(gs[0])
    axh = fig.add_subplot(gs[1], sharey=ax)

    Hden, xe, ye = np.histogram2d(lq, lf, bins=[72, 44],
                                  range=[[0.0, 3.0], [-1.05, 1.2]])
    vmax = max(np.percentile(Hden[Hden > 0], 98), 10)
    pc = ax.pcolormesh(xe, ye, np.ma.masked_equal(Hden.T, 0), cmap="viridis",
                       norm=LogNorm(vmin=1, vmax=vmax), shading="auto",
                       edgecolors="none", antialiased=False)
    cb = fig.colorbar(pc, ax=[ax, axh], orientation="horizontal", fraction=0.05,
                      pad=0.20, aspect=45)
    cb.set_label("count per bin (log)", fontsize=6.6, labelpad=1)
    cb.ax.tick_params(labelsize=6)

    qg = np.logspace(0.2, 3.0, 400)
    for ic_b, lab in [(1.31, "Ic 1.31"), (2.05, "2.05"), (2.60, "2.60"),
                      (2.95, "2.95"), (3.60, "3.60")]:
        ax.plot(np.log10(qg), np.log10(fr_of(qg, ic_b)), color=ACCENT, lw=0.9,
                ls=(0, (5, 2)), alpha=0.9)
        f = fr_of(np.array([qg[-1]]), ic_b)[0]
        if np.isfinite(f) and 0.12 < f < 14:
            ax.annotate(lab, (np.log10(qg[-1]), np.log10(f)), fontsize=6,
                        color=ACCENT, ha="right", va="bottom")

    ax.axhline(0, color=INK, lw=0.8, ls="-", alpha=0.55)
    ax.annotate("%.0f %% of the intervals" % (100 * share_below) + "\nhave $F_r<1$",
                (0.03, 0.16), xycoords="axes fraction", fontsize=6.6, color=INK)
    ax.set_xlim(np.log10(1.5), np.log10(900))
    ax.set_ylim(-1.05, 1.2)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["$10^1$", "$10^2$", "$10^3$"])
    ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(["$10^{-1}$", "$10^{0}$", "$10^{1}$"])
    ax.set_xlabel("normalised cone resistance $Q_{tn}$ [–]")
    ax.set_ylabel("friction ratio $F_r$ [%]")
    ax.set_title("CPT data cloud with Robertson SBT boundaries")
    ax.grid(False)

    bins = np.linspace(-1.05, 1.2, 46)
    axh.hist(lf, bins=bins, orientation="horizontal", color=INK, alpha=0.75,
             edgecolor="white", linewidth=0.3)
    axh.axhline(0, color=INK, lw=0.8, alpha=0.55)
    axh.fill_betweenx(bins[:-1], 0, np.histogram(lf, bins=bins)[0], where=bins[:-1] < 0,
                      color=ACCENT, alpha=0.35, step="post")
    axh.set_xlabel("")
    axh.set_title("count", fontsize=7.4)
    axh.tick_params(axis="y", left=False, labelleft=False)
    axh.grid(False)
    axh.set_xlim(0, None)

    ax2 = fig.add_subplot(gs[2], sharey=ax)
    ax2.scatter(np.log10(cent.Qtn), np.log10(cent.Fr), s=90 + 40 * cent.share,
                c=FACIES_COLORS[:len(cent)], edgecolor=INK, linewidth=0.6, zorder=4)
    for f, r in cent.iterrows():
        ax2.annotate(f"F{f}", (np.log10(r.Qtn), np.log10(r.Fr)), xytext=(7, 6),
                     textcoords="offset points", fontsize=8, weight="bold",
                     color=FACIES_COLORS[int(f) - 1])
        ax2.axhline(np.log10(r.Fr), color=FACIES_COLORS[int(f) - 1], lw=0.4, alpha=0.25)
        ax2.axvline(np.log10(r.Qtn), color=FACIES_COLORS[int(f) - 1], lw=0.4, alpha=0.25)
    ax2.axhline(0, color=INK, lw=0.8, alpha=0.55)
    ax2.set_xlim(np.log10(1.5), np.log10(900))
    ax2.set_xticks([1, 2, 3]); ax2.set_xticklabels(["$10^1$", "$10^2$", "$10^3$"])
    ax2.tick_params(axis="y", left=False, labelleft=False)
    ax2.set_xlabel("cluster median $Q_{tn}$ [–]")
    ax2.set_title("Gaussian-mixture facies, $K=6$")
    ax2.grid(False)
    save(fig, "fig02_sbtn")


# ------------------------------------------------------- 3. model selection
def fig_selection():
    d = diag[diag.k <= 9]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw=dict(wspace=0.34))
    for ax, col, lab, inv in [(axes[0], "bic", "BIC", False),
                              (axes[1], "silhouette", "silhouette", True),
                              (axes[2], "stability", "bootstrap stability (ARI)", True)]:
        y = d[col].values
        ax.plot(d.k, y, "-o", color=INK, lw=1.1, ms=3.4, mfc="white", mew=1.0)
        sel = d.k.values == K
        ax.plot(d.k[sel], y[sel], "o", ms=7, color=ACCENT, mec="white", mew=0.8, zorder=5)
        ax.axvline(K, color=ACCENT, lw=0.7, ls=":", alpha=0.8)
        ax.set_xlabel("number of facies $K$")
        ax.set_title(lab)
        ax.set_xticks(range(2, 10))
        if col == "bic":
            ax.set_ylabel("BIC")
    axes[0].annotate("chosen\n$K=6$", (K, d.bic[d.k == K].values[0]), xytext=(9, -26),
                     textcoords="offset points", fontsize=7, color=ACCENT, weight="bold")
    save(fig, "fig03_selection")


# ------------------------------------------- 4. facies vs SBT composition by depth
def fig_depth():
    comp = pd.read_csv(os.path.join(TAB, "facies_by_depth.csv"), index_col=0)
    sbt = pd.read_csv(os.path.join(TAB, "sbt_by_depth.csv"), index_col=0, dtype={"sbt": str})
    zc = np.array([float(str(i).strip("[]()").split(",")[0]) + 2.5 for i in comp.index])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    ax = axes[0]
    ax.stackplot(zc, [comp[str(i + 1)].values * 100 for i in range(K)],
                 colors=FACIES_COLORS, labels=[f"F{i+1}" for i in range(K)],
                 edgecolor="white", linewidth=0.3)
    ax.set_xlabel("facies share [%]")
    ax.set_ylabel("depth below seabed [m]")
    ax.set_title("Unsupervised facies ($K=6$)")
    ax.set_xlim(0, 100); ax.invert_yaxis()

    ax2 = axes[1]
    sbt = sbt[sorted(sbt.columns)].fillna(0)
    cols = [c for c in sbt.columns if c in ("7", "6", "5", "4", "3", "2")]
    shades = ["#f2f2f2", "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252"]
    ax2.stackplot(zc, [sbt[c].values * 100 for c in cols], colors=shades[:len(cols)],
                  labels=[f"zone {c}" for c in cols], edgecolor="white", linewidth=0.3)
    ax2.set_xlabel("share [%]")
    ax2.set_title("Robertson SBT zones from $I_c$")
    ax2.set_xlim(0, 100)
    ax2.legend(loc="lower right", ncol=1, fontsize=6.2, handlelength=1.0)
    axes[0].legend(loc="lower right", ncol=1, fontsize=6.2, handlelength=1.0,
                   labelcolor=INK)
    style.caption(ax, "5 m depth bins · facies sorted from soft to stiff")
    save(fig, "fig04_depth")


# ------------------------------------------------- 5. site x depth facies heatmap
def fig_heat():
    d = feat.copy()
    d["zb"] = (d.z // 5 * 5).astype(int)
    piv = d.pivot_table(index="site", columns="zb", values="facies",
                        aggfunc=lambda s: np.bincount(s.astype(int), minlength=7)[1:].argmax() + 1)
    cnt = d.pivot_table(index="site", columns="zb", values="z", aggfunc="size")
    north = sites.north.reindex(piv.index)
    order = north.sort_values().index
    piv = piv.reindex(order)
    cnt = cnt.reindex(order).reindex(columns=piv.columns)
    zmax = feat.groupby("site").z.max().reindex(order)

    fig = plt.figure(figsize=(7.1, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[26, 1.15], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    M = piv.values.astype(float)
    M[cnt.values < 12] = np.nan
    cmap = CMAP_FACIES.copy(); cmap.set_bad("#f1f5f9")
    ax.pcolormesh(np.array(piv.columns), np.arange(len(piv)), M, cmap=cmap, vmin=0.5, vmax=6.5)
    for i, s in enumerate(order):
        ax.plot([0, zmax[s]], [i, i], color=GRID, lw=0.4, zorder=0)
    ax.set_xticks(range(0, 85, 10))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([s.replace("_CPT", "").replace("_SAM", "*").replace("N10_", "")
                        for s in order], fontsize=6.4)
    ax.set_xlabel("depth below seabed [m]")
    ax.set_ylabel("sounding (sorted S → N)")
    ax.set_title("Dominant facies per 5 m interval — vertical correlation panel")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(GRID)
    cax = fig.add_subplot(gs[1])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0.5, 6.5), cmap=CMAP_FACIES),
                      cax=cax, ticks=range(1, 7))
    cb.set_label("dominant facies", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    style.caption(ax, "light grey = no data or < 12 samples in interval; * = SAM (sampling) location")
    save(fig, "fig05_heatmap")


# ------------------------------------------------------ 6. representative profiles
def fig_profile():
    picks = ["N10_07_CPT", "N10_27_CPT"]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 4.3), sharey=True,
                             gridspec_kw=dict(wspace=0.09, width_ratios=[1, 0.7, 0.7, 0.34]))
    for i, s in enumerate(picks):
        d = feat[feat.site == s].sort_values("z")
        ax = axes[0]
        ax.plot(d.qt_used / 1000, d.z, color=FACIES_COLORS[i * 3 + 1], lw=0.7,
                label=s.replace("_CPT", ""))
        ax.set_xlim(0, 90)
        ax.set_xlabel("$q_c$ [MPa]")
        ax.set_title("cone resistance")
        ax = axes[1]
        ax.plot(d.fs, d.z, color=FACIES_COLORS[i * 3 + 1], lw=0.7)
        ax.set_xlim(0, 2500)
        ax.set_xlabel("$f_s$ [kPa]")
        ax.set_title("sleeve friction")
        ax = axes[2]
        ax.plot(d.u2, d.z, color=FACIES_COLORS[i * 3 + 1], lw=0.7)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-400, 1600)
        ax.set_xlabel("$u_2$ [kPa]")
        ax.set_title("pore pressure")
        # facies strip
        ax = axes[3]
        for _, r in d.iterrows():
            ax.add_patch(Rectangle((0, r.z - 0.011), 1, 0.022,
                                   color=FACIES_COLORS[int(r.facies) - 1], lw=0))
            if r.site == picks[0] and i == 0:
                pass
        ax.set_xticks([])
        ax.set_title("facies", fontsize=8.2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].set_ylim(85, 0)
    axes[0].set_ylabel("depth below seabed [m]")
    axes[0].legend(loc="lower right", fontsize=6.5)
    handles = [Line2D([], [], color=FACIES_COLORS[k], lw=5) for k in range(K)]
    fig.legend(handles, [f"F{k+1}" for k in range(K)], loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.035), handlelength=1.1, fontsize=7)
    save(fig, "fig06_profile")


# ------------------------------------------------------------ 7. all soundings
def fig_spaghetti():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, col, lab, logx in [(axes[0], "Qtn", "$Q_{tn}$ [–]", True),
                               (axes[1], "Fr", "$F_r$ [%]", False)]:
        for s, d in feat.groupby("site"):
            d = d.sort_values("z")
            ax.plot(d[col], d.z, color=INK, lw=0.28, alpha=0.16)
        edges = np.arange(0, 83, 2)
        idx = np.clip(np.digitize(feat.z.values, edges) - 1, 0, len(edges) - 2)
        vals = feat[col].values
        zc, med, lo, hi = [], [], [], []
        for i in range(len(edges) - 1):
            v = vals[idx == i]
            v = v[np.isfinite(v)]
            if len(v) < 30:
                continue
            zc.append(edges[i] + 1); med.append(np.median(v))
            lo.append(np.percentile(v, 10)); hi.append(np.percentile(v, 90))
        zc, med, lo, hi = map(np.array, (zc, med, lo, hi))
        ax.fill_betweenx(zc, lo, hi, color=ACCENT, alpha=0.18, lw=0)
        ax.plot(med, zc, color=ACCENT, lw=1.4, label="median")
        ax.plot(lo, zc, color=ACCENT, lw=0.6, ls="--")
        ax.plot(hi, zc, color=ACCENT, lw=0.6, ls="--", label="10–90 %")
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(3, 1200)
        else:
            ax.set_xlim(0, 8)
        ax.set_xlabel(lab)
        ax.set_title(lab.replace("$", "").replace("_{tn}", "tn").replace("_r", "r"))
    axes[0].set_ylabel("depth below seabed [m]")
    axes[0].set_ylim(82, 0)
    axes[1].legend(loc="lower right")
    style.caption(axes[0], "thin grey lines: 39 individual soundings")
    save(fig, "fig07_spaghetti")


if __name__ == "__main__":
    fig_map()
    fig_sbtn()
    fig_selection()
    fig_depth()
    fig_heat()
    fig_profile()
    fig_spaghetti()

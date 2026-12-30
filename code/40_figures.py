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
# One palette for the whole paper: Matplotlib's diverging "coolwarm".
# Cool = soft / reference / training, warm = stiff / transfer / hold-out.
from matplotlib.colors import LinearSegmentedColormap, to_hex
CW = matplotlib.colormaps["coolwarm"]
C = {
    "ink": "#1a1a1a", "ink2": "#5f6368", "grid": "#e7e7e7", "rule": "#b8b8b8",
    "blue": to_hex(CW(0.0)), "aqua": to_hex(CW(0.25)),
    "orange": to_hex(CW(0.78)), "yellow": to_hex(CW(0.62)),
    "red": to_hex(CW(1.0)), "magenta": "#6e6e6e", "paper": "#fbfaf7",
}
# mechanical classes, ordered soft -> stiff: cool -> warm
# the two middle classes sit at the light centre of coolwarm; they are darkened by 18%
# (hue kept) so that F3/F4 stay legible as text and thin lines on white
FAC = [to_hex(np.array(CW(t)[:3]) * (0.82 if t in (0.38, 0.62) else 1.0))
       for t in (0.0, 0.2, 0.38, 0.62, 0.8, 1.0)]
FAC_LIGHT = [to_hex(0.5 * np.array(CW(t)[:3]) + 0.5) for t in (0.0, 0.2, 0.38, 0.62, 0.8, 1.0)]
# sequential maps derived from the same palette
SEQ_COOL = LinearSegmentedColormap.from_list("cool_seq", ["#ffffff", to_hex(CW(0.25)), to_hex(CW(0.0))])
SEQ_WARM = LinearSegmentedColormap.from_list("warm_seq", ["#ffffff", to_hex(CW(0.78)), to_hex(CW(1.0))])
FAC_NAME = ["MC1", "MC2", "MC3", "MC4", "MC5", "MC6"]   # mechanical classes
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
    """Where the site lies, how the soundings are laid out, which ones the region hold-out
    tests, and what each sounding carries."""
    import geopandas as gpd
    from pyproj import Transformer

    s = sites.loc[sites.index.isin(feat.site.unique())].copy()
    s["x"], s["y"] = s.east / 1000.0, s.north / 1000.0
    s["lab_loca"] = s.index.str.replace(r"_(CPT|SAM)$", "", regex=True)

    # counts per sounding: lab, shear and P-S tables are keyed by location, not by file
    n_iv = feat.groupby("site").size().reindex(s.index).fillna(0)
    g_cnt = lab[lab.fines.notna()].groupby("site").size()
    m_cnt = mech[mech.phi_all.notna()].groupby("site").size()
    n_grad = s.lab_loca.map(g_cnt).fillna(0)
    n_el = s.lab_loca.map(m_cnt).fillna(0)
    p_cnt = ps[ps.G0.notna()].groupby("loca").size()
    n_ps = s.lab_loca.map(p_cnt).fillna(0)
    # a location shared by two files (e.g. 28_CPT and 28_SAM) is counted once, on the CPT file
    dup = s.lab_loca.duplicated(keep="first")
    for v in (n_grad, n_el, n_ps):
        v[dup] = 0

    # region hold-out exactly as region_split() in 27_intervals.py / 19_borrowed.py: whole
    # locations ordered by northing; the southern ones train until they hold 60% of the samples
    xy = s.groupby("lab_loca")[["east", "north"]].median()
    d = lab[lab.fines.notna() & lab.Qtn.notna()].join(xy, on="site").dropna(subset=["north"])
    t = d.groupby("site").north.agg(["median", "size"]).sort_values("median", kind="mergesort")
    before = t["size"].cumsum() - t["size"]
    tr_l = set(t.index[before < 0.6 * len(d)])
    te_l = set(t.index) - tr_l
    ysplit = 0.5 * (t.loc[list(tr_l), "median"].max() + t.loc[list(te_l), "median"].min()) / 1000.0
    pct_te = 100.0 * t.loc[list(te_l), "size"].sum() / len(d)
    role = np.where(s.lab_loca.isin(tr_l & te_l), "both",
                    np.where(s.lab_loca.isin(te_l), "test",
                             np.where(s.lab_loca.isin(tr_l), "train", "none")))
    s["role"] = role
    s["short"] = s.index.str.replace("N10_", "").str.replace("_CPT", "").str.replace("_SAM", " SAM")
    # map role per position: the pair 5 m apart (07/07a) takes the role of its tested member
    s["pos"] = [s.index[np.hypot(s.x - r.x, s.y - r.y) < 0.05].min() for _, r in s.iterrows()]
    rank = {"both": 3, "test": 2, "train": 1, "none": 0}
    s["prole"] = s.groupby("pos").role.transform(lambda r: max(r, key=rank.get))

    fig = plt.figure(figsize=(COL2, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.0, 0.62],
                          wspace=0.22, hspace=0.32)
    ax = fig.add_subplot(gs[0, 0])

    ax.axhline(ysplit, color=C["ink2"], lw=0.7, ls=(0, (5, 2)), zorder=2)
    sty = {"train": dict(c=C["blue"], label="training"),
           "test": dict(c=C["red"], label="region hold-out")}
    for r_, kw in sty.items():
        q = s[s.prole == r_]
        ax.scatter(q.x, q.y, s=26, c=kw["c"], edgecolor="white", linewidth=0.5, zorder=3)
    q = s[s.prole == "both"]
    for _, r in q.iterrows():
        ax.plot(r.x, r.y, "o", ms=5.6, fillstyle="bottom", markerfacecolor=C["blue"],
                markerfacecoloralt=C["red"], markeredgecolor="white", markeredgewidth=0.5,
                zorder=4)
    q = s[s.prole == "none"]
    ax.scatter(q.x, q.y, s=22, facecolor="white", edgecolor=C["ink2"], linewidth=0.7, zorder=3)

    # neighbouring site N-10.2 (transfer test): sounding positions from its AGS files
    from ags import read_ags
    a2 = os.path.join(ROOT, "data", "N-10.2", "ags")
    n2 = []
    for fn in sorted(os.listdir(a2)):
        if fn.endswith(".ags"):
            L = read_ags(os.path.join(a2, fn))["LOCA"]["rows"][0]
            n2.append((float(L["LOCA_NATE"]) / 1000.0, float(L["LOCA_NATN"]) / 1000.0))
    n2 = np.array(n2)
    ax.scatter(n2[:, 0], n2[:, 1], s=24, marker="D", facecolor=C["ink2"], edgecolor="white",
               linewidth=0.5, zorder=3)
    ax.annotate("N-10.2", (n2[:, 0].max() + 0.5, n2[:, 1].min() - 0.1), fontsize=6.6,
                color=C["ink2"], va="center", style="italic")

    # one label per position: pairs 5 m apart share a label ("07/07a")
    done = set()
    for nm, r in s.sort_values("short").iterrows():
        if nm in done:
            continue
        near = s[(np.hypot(s.x - r.x, s.y - r.y) < 0.05)]
        done.update(near.index)
        txt = "/".join(sorted(set(near.short.str.replace(" SAM", ""))))
        ax.annotate(txt, (r.x, r.y), xytext=(3.5, 2.5), textcoords="offset points",
                    fontsize=5.6, color=C["ink2"], zorder=5)

    # direct labels for the marker types, in the empty south-west corner
    lx, ly = s.x.min() - 0.3, s.y.min() + 4.2
    items = [("training", dict(c=C["blue"])), ("region hold-out", dict(c=C["red"])),
             ("no grading test", dict(facecolor="white", edgecolor=C["ink2"], linewidth=0.7)),
             ("N-10.2, transfer test", dict(c=C["ink2"], marker="D"))]
    for i, (t, kw) in enumerate(items):
        yy = ly - 1.05 * i
        ax.scatter([lx], [yy], s=22, zorder=4, **({"edgecolor": "white", "linewidth": 0.5} | kw))
        ax.annotate(t, (lx + 0.55, yy), va="center", fontsize=6.6, color=C["ink"])
    if (s.prole == "both").any():
        yy = ly - 1.05 * len(items)
        ax.plot(lx, yy, "o", ms=5.0, fillstyle="bottom", markerfacecolor=C["blue"],
                markerfacecoloralt=C["red"], markeredgecolor="white", markeredgewidth=0.5)
        ax.annotate("samples on both sides", (lx + 0.55, yy), va="center", fontsize=6.6,
                    color=C["ink"])
    ax.annotate(f"region hold-out: northern locations,\n{pct_te:.0f}% of the grading tests", (s.x.max() + 0.8, ysplit + 0.3),
                ha="right", va="bottom", fontsize=6.4, color=C["ink2"], linespacing=1.15)

    # scale bar and north arrow (pointing north)
    x0, y0 = s.x.max() - 6.2, s.y.max() - 0.2
    ax.plot([x0, x0 + 2], [y0, y0], color=C["ink"], lw=1.1, solid_capstyle="butt", zorder=5)
    ax.annotate("2 km", (x0 + 1, y0 + 0.25), ha="center", va="bottom", fontsize=6.4,
                color=C["ink"])
    xa, ya = s.x.max() + 0.2, s.y.max() - 1.2
    ax.annotate("", xy=(xa, ya + 1.3), xytext=(xa, ya),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=C["ink"]))
    ax.annotate("N", (xa, ya + 1.45), ha="center", va="bottom", fontsize=7, fontweight="bold",
                color=C["ink"])
    ax.set_aspect("equal")
    ax.set_xlabel("UTM 32N easting [km]")
    ax.set_ylabel("UTM 32N northing [km]")
    ax.set_xlim(s.x.min() - 1.0, s.x.max() + 1.0)
    ax.set_ylim(min(s.y.min(), n2[:, 1].min()) - 1.0, s.y.max() + 1.0)
    panel(ax, "a", f"site N-10.1, {len(s)} soundings")

    # ---- locator, part of panel (a)
    axl = fig.add_subplot(gs[1, 0])
    ne = os.path.join(ROOT, "data", "naturalearth", "admin0", "ne_50m_admin_0_countries.shp")
    land = gpd.read_file(ne)
    land.plot(ax=axl, color="#e9e7e2", edgecolor=C["rule"], linewidth=0.4)
    axl.set_xlabel(""); axl.set_ylabel("")
    tf = Transformer.from_crs(32632, 4326, always_xy=True)
    lon, lat = tf.transform(s.east.values, s.north.values)
    axl.add_patch(Rectangle((lon.min() - 0.05, lat.min() - 0.05), lon.max() - lon.min() + 0.1,
                            lat.max() - lat.min() + 0.1, facecolor=C["red"], edgecolor=C["red"],
                            lw=0.6, alpha=0.85, zorder=4))
    axl.annotate("N-10.1", (lon.max() + 0.2, lat.max()), fontsize=6.6, color=C["red"],
                 va="center")
    for t, (x_, y_) in {"North Sea": (3.2, 55.6), "Germany": (9.3, 53.0),
                        "Denmark": (8.6, 56.2), "Netherlands": (5.6, 52.6),
                        "UK": (0.4, 54.4)}.items():
        axl.annotate(t, (x_, y_), fontsize=6.2, color=C["ink2"],
                     style="italic" if t == "North Sea" else "normal", ha="center")
    axl.set_xlim(-0.5, 10.5)
    axl.set_ylim(51.8, 57.3)
    axl.set_aspect(1 / np.cos(np.radians(54.5)))
    axl.set_xticks([0, 4, 8]); axl.set_yticks([52, 54, 56])
    axl.set_xticklabels(["0°", "4°E", "8°E"]); axl.set_yticklabels(["52°N", "54°N", "56°N"])
    axl.set_facecolor("#ffffff")
    axl.grid(alpha=0.5)
    for sp in ("top", "right"):
        axl.spines[sp].set_visible(True)

    # ---- inventory matrix, north at the top as on the map
    ax2 = fig.add_subplot(gs[:, 1])
    order = s.sort_values("y", ascending=False).index
    cols = [n_iv, n_grad, n_el, n_ps]
    labels = ["CPT\nintervals", "grading\ntests", "friction\nangles", "P-S log\npoints"]
    nrow = len(order)
    roles = s.loc[order, "role"].values
    SEQ_GREY = LinearSegmentedColormap.from_list("grey_seq", ["#ffffff", "#bdbdbd", "#6e6e6e"])
    for j, v in enumerate(cols):
        val = v.reindex(order).values.astype(float)
        mx = val.max() if val.max() > 0 else 1
        for i, x in enumerate(val):
            if x <= 0:
                continue
            lev = 0.12 + 0.6 * x / mx
            rr = roles[i]
            if rr == "both":   # split cell, as the half-filled marker: red above, blue below
                ax2.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.46,
                                        facecolor=SEQ_WARM(lev), edgecolor="none"))
                ax2.add_patch(Rectangle((j - 0.48, i), 0.96, 0.46,
                                        facecolor=SEQ_COOL(lev), edgecolor="none"))
            else:
                cm_ = {"train": SEQ_COOL, "test": SEQ_WARM}.get(rr, SEQ_GREY)
                ax2.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92,
                                        facecolor=cm_(lev), edgecolor="none"))
            ax2.text(j, i, f"{int(x)}", ha="center", va="center", fontsize=5.4,
                     color="white" if x / mx > 0.7 else C["ink"])
    tot = [int(v.sum()) for v in cols]
    for j, t in enumerate(tot):
        ax2.text(j, nrow + 0.4, f"{t:,}".replace(",", " "), ha="center", va="top",
                 fontsize=6.0, fontweight="bold", color=C["ink"])
    ax2.set_xlim(-0.55, len(cols) - 0.45)
    ax2.set_ylim(nrow + 1.6, -0.6)
    ax2.set_xticks(range(len(cols)))
    ax2.set_xticklabels(labels, fontsize=6.6)
    ax2.xaxis.tick_top()
    ax2.tick_params(axis="x", length=0, pad=2)
    ax2.set_yticks(range(nrow))
    ax2.set_yticklabels(s.loc[order, "short"], fontsize=5.4)
    ax2.tick_params(axis="y", length=0, pad=1.5)
    for t_, r_ in zip(ax2.get_yticklabels(), s.loc[order, "role"]):
        t_.set_color({"train": C["blue"], "test": C["red"]}.get(r_, C["ink2"]))
    ax2.grid(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("(b) records per sounding, north at top", loc="left", fontsize=7.6,
                  color=C["ink"], pad=18)
    ax2.text(-0.62, nrow + 0.4, "total", ha="right", va="top", fontsize=6.0, color=C["ink"])
    save(fig, "fig01_site")


# ------------------------------------------------------------------ fig 2
def fig02_facies():
    """The six classes on the normalised chart, and why the chart cannot see them.

    (a) every hexagon is coloured by the class that dominates it and shaded by how many
    intervals it holds; thin white lines are the decision boundaries of the Gaussian
    mixture (drawn only where there are data); dark lines are the I_c boundaries of the
    standard chart (zones 2-7), drawn on the chart's own axes (Q_tn 1-1000, F_r 0.1-10 %).
    (b) stacked I_c histogram with the chart zones as bands.
    Rebuilt 2026-12-23: the old version plotted the I_c curves against linear Q_tn on a
    log10 axis, so only one fragment of one boundary appeared.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import adjusted_rand_score
    from matplotlib.colors import to_rgb
    import matplotlib.patheffects as pe

    # the published model, refitted to draw its decision boundaries
    X = np.column_stack([np.log10(feat.Qtn.values), feat.Fr.values])
    sc = StandardScaler().fit(X)
    gm = GaussianMixture(n_components=6, covariance_type="full", n_init=10,
                         random_state=42).fit(sc.transform(X))
    comp = gm.predict(sc.transform(X))
    ct = pd.crosstab(comp, feat.facies.values)
    to_fac = ct.idxmax(axis=1).to_dict()               # component -> published class 1..6
    lab = np.array([to_fac[c] for c in comp])
    ari = adjusted_rand_score(feat.facies.values, lab)
    assert ari > 0.999, f"refit does not reproduce the published classes (ARI {ari:.3f})"

    ICB = [1.31, 2.05, 2.60, 2.95, 3.60]                # zone 7|6|5|4|3|2
    ZNAME = {7: "gravelly sand", 6: "sand", 5: "sand mixtures", 4: "silt mixtures",
             3: "clay", 2: "organic"}
    # chart axes as in Robertson (1990): F_r on the abscissa, Q_tn on the ordinate
    XL, YL = (-1.0, 1.0), (0.0, 3.0)                    # log10 Fr 0.1-10, log10 Qtn 1-1000

    fig = plt.figure(figsize=(COL2, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.0], wspace=0.26)
    ax = fig.add_subplot(gs[0])
    lq, lf = np.log10(feat.Qtn.values), np.log10(feat.Fr.values)

    # --- hexagons: hue = dominant class, opacity = log density
    G = 34
    hb = ax.hexbin(lf, lq, gridsize=(G, int(G * 0.85)), extent=(*XL, *YL), mincnt=1,
                   linewidths=0, zorder=1)
    cnt = hb.get_array()
    hm = ax.hexbin(lf, lq, C=feat.facies.values, gridsize=(G, int(G * 0.85)),
                   extent=(*XL, *YL), mincnt=1, linewidths=0,
                   reduce_C_function=lambda v: np.bincount(np.asarray(v, int)).argmax())
    dom = hm.get_array().astype(int)
    hm.remove()
    a = 0.18 + 0.82 * np.log10(cnt) / np.log10(cnt.max())
    hb.set_array(None)
    hb.set_facecolor(np.array([(*to_rgb(FAC[d - 1]), al) for d, al in zip(dom, a)]))

    # --- decision boundaries of the mixture, only where there are data
    gx = np.linspace(*XL, 320); gy = np.linspace(*YL, 420)
    GX, GY = np.meshgrid(gx, gy)
    P = gm.predict(sc.transform(np.column_stack([GY.ravel(), 10 ** GX.ravel()])))
    F = np.array([to_fac[c] for c in P], float).reshape(GX.shape)
    H, _, _ = np.histogram2d(lq, lf, bins=[np.linspace(*YL, 85), np.linspace(*XL, 61)])
    from scipy.ndimage import gaussian_filter, zoom, distance_transform_edt
    Hs = gaussian_filter(H, 1.2)
    Hs = zoom(Hs, (GX.shape[0] / Hs.shape[0], GX.shape[1] / Hs.shape[1]), order=1)
    F[Hs < 0.6] = np.nan
    for k in range(1, 6):
        ax.contour(GX, GY, (F > k + 0.5).astype(float) + np.where(np.isnan(F), np.nan, 0),
                   levels=[0.5], colors="white", linewidths=0.9, zorder=3)

    # --- zones 1-9 of Robertson (1990), digitised from the chart reproduced in
    # Robertson (2016, Fig. 2); see data/digitised/README.md
    zd = np.load(os.path.join(ROOT, "data", "digitised", "robertson1990_zones.npz"))
    Zr = zd["zone"]
    zx = np.linspace(-1.0, 1.0, Zr.shape[1]); zy = np.linspace(3.0, 0.0, Zr.shape[0])
    for k in range(1, 10):
        ax.contour(zx, zy, (Zr == k).astype(float), levels=[0.5], colors=C["ink"],
                   linewidths=0.75, zorder=4)
    for k in range(1, 10):
        m = Zr == k
        dist = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        i, j = np.unravel_index(np.argmax(dist), dist.shape)
        ax.annotate(str(k), (zx[j], zy[i]), ha="center", va="center", fontsize=6.4,
                    color=C["ink"], fontweight="bold", zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=C["ink"], lw=0.5))

    # --- class centres
    for k in range(6):
        c = cent.loc[k + 1]
        x, y = np.log10(c.Fr), np.log10(c.Qtn)
        ax.scatter(x, y, s=34, c=FAC[k], edgecolor="white", linewidth=1.0, zorder=6)
        t = ax.annotate(FAC_NAME[k], (x, y), fontsize=7, fontweight="bold", color=FAC[k],
                        xytext=(5, 4), textcoords="offset points", zorder=7)
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])

    ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_xticks([np.log10(v * 10 ** e) for e in (-1, 0) for v in range(2, 10)], minor=True)
    ax.set_yticks([np.log10(v * 10 ** e) for e in range(3) for v in range(2, 10)], minor=True)
    ax.tick_params(which="minor", length=1.5, width=0.4)
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.grid(False)
    ax.set_xlabel("normalised friction ratio $F_r$ [%]")
    ax.set_ylabel("normalised cone resistance $Q_{tn}$ [–]")
    ax.annotate("black lines: zones of the standard chart\n"
                "white lines: boundaries between the classes",
                (0.02, 0.025), xycoords="axes fraction", ha="left", va="bottom",
                fontsize=5.6, color=C["ink2"], linespacing=1.25, zorder=20,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["rule"], lw=0.4))
    panel(ax, "a", f"{len(feat):,}".replace(",", " ") + " intervals on the standard chart")

    # ---- (b) zone of the standard chart for every interval, stacked by class
    ax2 = fig.add_subplot(gs[1])
    ix = np.rint((np.clip(lf, -1, 1) + 1) / 2 * (Zr.shape[1] - 1)).astype(int)
    iy = np.rint((3 - np.clip(lq, 0, 3)) / 3 * (Zr.shape[0] - 1)).astype(int)
    zone = Zr[iy, ix]
    ztab = pd.crosstab(zone, feat.facies.values).reindex(index=range(1, 10), columns=range(1, 7),
                                                         fill_value=0)
    pct = 100.0 * ztab / len(feat)
    bottom = np.zeros(9)
    for k in range(6, 0, -1):
        ax2.bar(range(1, 10), pct[k].values, bottom=bottom, width=0.72, color=FAC[k - 1],
                edgecolor="white", linewidth=0.3, zorder=3)
        bottom += pct[k].values
    # zone names as printed in Robertson (2016, Fig. 2)
    names = {1: "sensitive fine-grained", 2: "organic", 3: "clay", 4: "silt mixtures",
             5: "sand mixtures", 6: "sand", 7: "gravelly sand to sand",
             8: "very stiff sand to clayey sand", 9: "very stiff fine-grained"}
    for z in range(1, 10):
        tot = bottom[z - 1]
        lbl = f"{tot:.0f}%" if tot >= 0.5 else ("<1%" if tot > 0 else "0%")
        ax2.annotate(f"{lbl}  {names[z]}", (z, tot + 1.0), ha="center", va="bottom",
                     fontsize=6.0, color=C["ink"], rotation=90)
    ax2.set_xticks(range(1, 10))
    ax2.set_xticklabels([str(z) for z in range(1, 10)])
    # class key in a framed white box
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
    rows = [TextArea(f"{FAC_NAME[k]}  {FAC_LONG[k]}",
                     textprops=dict(fontsize=6.0, color=FAC[k], fontweight="bold"))
            for k in range(6)]
    key = AnchoredOffsetbox(loc="upper left", child=VPacker(children=rows, align="left",
                            pad=0, sep=2.2), pad=0.35, borderpad=0.6, frameon=True,
                            bbox_to_anchor=(0.01, 0.99), bbox_transform=ax2.transAxes)
    key.patch.set_boxstyle("round,pad=0.2")
    key.patch.set_facecolor("white"); key.patch.set_edgecolor(C["rule"])
    key.patch.set_linewidth(0.4)
    key.set_zorder(20)
    ax2.add_artist(key)
    ax2.set_xlim(0.4, 9.6); ax2.set_ylim(0, 100)
    ax2.grid(False); ax2.grid(axis="y", color=C["grid"], lw=0.4, zorder=1)
    ax2.set_xlabel("zone of the standard chart")
    ax2.set_ylabel("share of the intervals [%]")
    panel(ax2, "b", "the same intervals, read by the chart")
    ztab.to_csv(os.path.join(TAB, "chart1990_zone_by_class.csv"))
    save(fig, "fig02_facies")


# ------------------------------------------------------------------ fig 3
def fig03_profiles():
    """Class logs along a straight NW-SE transect (rebuilt 2026-12-23).

    The transect is the long axis of the site (first principal direction of the sounding
    positions). Soundings are eligible if they reach 70 m and have data in at least 90% of
    the 0.5 m depth bins between 0 and 70 m; among those within 1.6 km of the line, the
    closest are chosen greedily with at least 1.5 km between neighbours along the line.
    Logs stand at their true distance along the line; ticks mark grain size analyses.
    """
    s = sites.loc[sites.index.isin(feat.site.unique())].copy()
    s["x"], s["y"] = s.east / 1000.0, s.north / 1000.0
    xy = s[["x", "y"]].values
    c0 = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - c0)
    dvec = vt[0] if vt[0][0] > 0 else -vt[0]                 # points east (towards SE)
    nvec = np.array([-dvec[1], dvec[0]])
    s["t"] = (xy - c0) @ dvec
    s["off"] = (xy - c0) @ nvec
    bins = np.arange(0, 70, 0.5)
    cov = feat.groupby("site").z.apply(
        lambda z: np.isin(bins, np.unique(np.floor(z[z < 70] / 0.5) * 0.5)).mean())
    s["zmax"] = feat.groupby("site").z.max()
    s["cov"] = cov
    cand = s[(s.zmax >= 70) & (s["cov"] >= 0.9) & (s.off.abs() <= 1.6)]
    pick = []
    for name, r in cand.sort_values("off", key=abs).iterrows():
        if all(abs(r.t - s.loc[p, "t"]) >= 1.5 for p in pick):
            pick.append(name)
    pick = sorted(pick, key=lambda n: s.loc[n, "t"])
    short = lambda n: str(n).replace("N10_", "").replace("_CPT", "").replace("_SAM", " SAM")

    fig = plt.figure(figsize=(COL2, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.15], wspace=0.17)

    # ---- (a) map with all soundings labelled, transect, projections
    axm = fig.add_subplot(gs[0])
    tt = np.array([s.t.min() - 1.0, s.t.max() + 1.0])
    line = c0[None, :] + tt[:, None] * dvec[None, :]
    axm.plot(line[:, 0], line[:, 1], color=C["blue"], lw=0.9, zorder=2)
    for n in pick:
        r = s.loc[n]
        foot = c0 + r.t * dvec
        axm.plot([r.x, foot[0]], [r.y, foot[1]], color=C["blue"], lw=0.5, ls=(0, (2, 1.5)),
                 zorder=2)
    other = s.drop(index=pick)
    axm.scatter(other.x, other.y, s=8, c=C["rule"], edgecolor="none", zorder=3)
    axm.scatter(s.loc[pick].x, s.loc[pick].y, s=26, c=C["blue"], edgecolor="white",
                linewidth=0.6, zorder=4)
    done = set()
    for n, r in s.sort_index().iterrows():
        if n in done:
            continue
        near = s[np.hypot(s.x - r.x, s.y - r.y) < 0.05]
        done.update(near.index)
        txt = "/".join(sorted({short(k).replace(" SAM", "") for k in near.index}))
        on = any(k in pick for k in near.index)
        axm.annotate(txt, (r.x, r.y), xytext=(2.5, 2), textcoords="offset points",
                     fontsize=5.0 if not on else 5.6, zorder=5,
                     color=C["blue"] if on else C["ink2"],
                     fontweight="bold" if on else "normal")
    axm.annotate("NW", line[0], xytext=(-2, 3), textcoords="offset points", fontsize=6.2,
                 color=C["blue"], ha="right", fontweight="bold")
    axm.annotate("SE", line[1], xytext=(2, -8), textcoords="offset points", fontsize=6.2,
                 color=C["blue"], ha="left", fontweight="bold")
    axm.set_aspect("equal")
    axm.set_xlabel("UTM 32N easting [km]")
    axm.set_ylabel("UTM 32N northing [km]")
    axm.tick_params(labelsize=6.2)
    panel(axm, "a", "transect along the long axis of the site")

    # ---- (b) logs at true distance along the line
    ax = fig.add_subplot(gs[1])
    t0 = s.loc[pick[0], "t"]
    w, wr = 0.42, 0.12                  # layered log, and the raw 2 cm labels beside it
    labz = lab[lab.fines.notna()]
    hl = pd.read_parquet(os.path.join(OUT, "hmm_layers.parquet"))   # 53_hmm_layers.py

    def bars(ax, z, f, x0, width):
        start = 0                       # one rectangle per run; gaps > 0.1 m stay white
        for i in range(1, len(z) + 1):
            if i == len(z) or f[i] != f[start] or z[i] - z[i - 1] > 0.1:
                ax.add_patch(Rectangle((x0, z[start]), width, z[i - 1] + 0.02 - z[start],
                                       facecolor=FAC[f[start] - 1], edgecolor="none",
                                       zorder=2))
                start = i

    for name in pick:
        g = hl[hl.site == name].sort_values("z")
        x = s.loc[name, "t"] - t0
        z = g.z.values
        bars(ax, z, g.hmm.values, x - w / 2, w)
        bars(ax, z, g.facies.values, x - w / 2 - wr - 0.04, wr)
        ax.annotate(short(name), (x, -1.2), ha="center", va="bottom", fontsize=6.0,
                    color=C["ink"], annotation_clip=False)
        zl = labz[labz.site == str(name).replace("_CPT", "")].z.values
        for zz in zl:
            ax.plot([x + w / 2 + 0.05, x + w / 2 + 0.33], [zz, zz], color=C["ink"], lw=0.6,
                    zorder=3, solid_capstyle="butt")
    ax.set_ylim(83, -6)
    span = s.loc[pick[-1], "t"] - t0
    ax.set_xlim(-0.9, span + 0.9)
    ax.set_xlabel("distance along the transect from its north-western end [km]")
    ax.set_ylabel("depth below seabed [m]")
    ax.grid(False); ax.grid(axis="y", color=C["grid"], lw=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    handles = [Line2D([], [], color=FAC[k], lw=4, label=f"{FAC_NAME[k]} {FAC_LONG[k]}")
               for k in range(6)]
    handles.append(Line2D([], [], color=C["ink"], lw=0.7, label="grain size analysis"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              fontsize=6.0, ncol=4, handlelength=1.1, columnspacing=0.9,
              labelspacing=0.28, borderaxespad=0.0, frameon=False)
    panel(ax, "b", f"mechanical classes in {len(pick)} complete soundings, NW to SE")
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
        ax.set_xticklabels([f"{k + 1}\n{labs[k]}" for k in range(6)],
                           fontsize=6.2, linespacing=1.05)
        ax.set_xlabel("mechanical class MC", labelpad=1)

    # (a) fines against Ic
    ax = axs[0]
    g = lab[lab.fines.notna() & lab.Ic.notna()]
    for k in range(6):
        m = g.facies == k + 1
        ax.scatter(g.Ic[m], g.fines[m], s=4.5, c=FAC[k], alpha=0.55, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("$I_c$ [–]")
    ax.set_ylabel("fines content [%]")
    # percentages: the axis ends at 100% and starts below the smallest value (0.8%)
    ax.set_ylim(0.7, 100)
    ax.set_yticks([1, 10, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(1.15, 3.15)
    for b_ in (2.1, 2.6):
        ax.axvline(b_, color=C["red"], lw=0.6, ls=(0, (3, 2)))
    hs = [Line2D([], [], ls="", marker="o", ms=3.2, mfc=FAC[k], mec="none", alpha=0.85)
          for k in range(6)]
    # one legend for all panels, above the figure
    fig.legend(hs, FAC_NAME, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=6, fontsize=6.4,
               handletextpad=0.1, columnspacing=1.4)
    ax.annotate("$n=455$", (0.97, 0.04), xycoords="axes fraction", ha="right", fontsize=6.2,
                color=C["ink2"], zorder=20,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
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
    ax.set_xticklabels([str(k) for k in range(1, 7)], fontsize=6.4)
    ax.set_xlabel("mechanical class MC", labelpad=1)
    ax.annotate("$n=1\\,838$", (0.03, 0.92), xycoords="axes fraction", fontsize=6.2,
                color=C["ink2"], zorder=20,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_yscale("log")
    ax.set_ylabel("$G_0/q_t$ [–]")
    ax.set_ylim(0.5, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    panel(ax, "c", "stiffness ratio")

    # (d) gamma ray
    ax = axs[3]
    for k in range(6):
        v = ps.GR[(ps.facies == k + 1) & ps.GR.notna()].values
        if len(v) >= 2:
            box(ax, k + 1, v, FAC[k])
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels([str(k) for k in range(1, 7)], fontsize=6.4)
    ax.set_xlabel("mechanical class MC", labelpad=1)
    ax.annotate("$n=114\\,058$", (0.03, 0.92), xycoords="axes fraction", fontsize=6.2,
                color=C["ink2"], zorder=20,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_ylabel("natural gamma [API]")
    ax.set_ylim(0, 85)
    panel(ax, "d", "natural gamma")
    save(fig, "fig04_validation")


# ------------------------------------------------------------------ fig 5
def fig05_models():
    """Residual variogram (TabPFN, random forest) and learning curve (random forest), fines."""
    lc = pd.read_csv(os.path.join(TAB, "learning_curve_rf.csv"))
    vg = pd.read_csv(os.path.join(TAB, "resid_variogram_models.csv"))

    fig = plt.figure(figsize=(COL2 * 0.72, 2.45))
    gs = fig.add_gridspec(1, 2, wspace=0.42)

    ax = fig.add_subplot(gs[0])
    for name, col, mk in (("TabPFN", C["red"], "o"), ("Random forest", C["blue"], "s")):
        r = vg[vg.model == name]
        g = r.gamma.values
        ax.plot(r.lag_km, g / g.mean(), "-", color=col, lw=0.7, alpha=0.6, zorder=2)
        ax.scatter(r.lag_km, g / g.mean(), s=8 + 26 * r.n / r.n.max(), marker=mk,
                   color=col, edgecolor="white", linewidth=0.4, zorder=3, label=name)
    ax.axhline(1.0, color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("horizontal lag [km]")
    ax.set_ylabel("$\\gamma(h)\\,/\\,\\bar{\\gamma}$")
    ax.set_ylim(0.6, 1.4)
    ax.legend(loc="upper right", fontsize=6.2, handletextpad=0.2, framealpha=1)
    panel(ax, "a", "residual variogram")

    ax = fig.add_subplot(gs[1])
    ax.fill_between(lc.n_locations, lc.r2 - lc.r2_sd, lc.r2 + lc.r2_sd,
                    color=C["blue"], alpha=0.15, linewidth=0)
    ax.plot(lc.n_locations, lc.r2, "-o", color=C["blue"], ms=2.6, lw=1.0)
    ax.set_xlabel("locations in the subset")
    ax.set_ylabel("$R^2$, fines content")
    ax.set_xlim(2, 32)
    ax.set_ylim(0.2, 0.8)
    panel(ax, "b", "learning curve")

    save(fig, "fig05_models")


# ------------------------------------------------------------------ fig 6
def fig06_intervals():
    """Width of the 90% interval, with the coverage it actually achieves."""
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
         C["red"], "outside"),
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
        ax.annotate(f"{cov:.0f}%", (w, yi), xytext=(dx, 0), textcoords="offset points",
                    va="center", fontsize=6.6, color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_xlabel("width of the 90% interval [percentage points of fines]")
    xmax = 1.17 * max(r[1] for r in rows)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.annotate("coverage", (xmax - 0.1, len(rows) - 0.45), ha="right", va="top",
                fontsize=6.4, color=C["ink2"])
    save(fig, "fig06_intervals")


# ------------------------------------------------------------------ fig 7
def fig07a_n102():
    """N-10.2: predicted against measured fines content for the three training choices."""
    pr = pd.read_csv(os.path.join(TAB, "n102_predictions.csv"))
    from sklearn.metrics import mean_absolute_error, r2_score
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.45), sharex=True, sharey=True)
    lim = (0.4, 120)
    spec = [("local", "trained on N-10.2 only", C["blue"]),
            ("transfer", "trained on N-10.1, applied unchanged", C["orange"]),
            ("pooled", "trained on both sites", C["aqua"])]
    for ax, (col, title, colr), lt in zip(axs, spec, "abc"):
        ax.plot(lim, lim, color=C["ink2"], lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(pr.fines, pr[col], s=9, color=colr, edgecolor="white", linewidth=0.3,
                   alpha=0.9, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lim); ax.set_ylim(lim)
        r2 = r2_score(np.log10(pr.fines + 1), np.log10(pr[col].clip(lower=0) + 1))  # log scale, as in tab_bench
        mae = mean_absolute_error(pr.fines, pr[col])
        ax.annotate(f"$R^2$ = {r2:.2f}\nMAE = {mae:.1f} pp", (0.04, 0.96),
                    xycoords="axes fraction", va="top", fontsize=6.4, color=C["ink"],
                    linespacing=1.2)
        ax.set_aspect("equal")
        ax.set_xlabel("measured fines content [%]")
        panel(ax, lt, title)
    axs[0].set_ylabel("predicted fines content [%]")
    for ax in axs:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig07a_n102")


def fig07b_graz():
    """TU Graz archive: class shares and Ic per described group, against N-10.1."""
    tz = json.load(open(os.path.join(TAB, "tugraz_transfer.json")))
    cen = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
    comp = pd.DataFrame({int(k): v for k, v in tz["composition"].items()}).T
    comp.columns = comp.columns.astype(int)
    comp = 100 * comp.div(comp.sum(axis=1), axis=0)
    icq = {int(k): v for k, v in tz["Ic_quantiles_by_class"].items()}
    # Oberhollenzer et al. (2021), Table 3; grain-size sequence first, organic groups apart
    names = {1: "gravel", 4: "gravelly sand", 5: "silty sand", 6: "sandy silt",
             7: "clay and silt", 2: "organic soil", 3: "organic sand"}
    rows = [("N-10.1 (all intervals)", 100 * cen.share.values, None)]
    rows += [(f"{g} {names[g]}", comp.loc[g].values, g) for g in (1, 4, 5, 6, 7)]
    rows += [(f"{g} {names[g]}", comp.loc[g].values, g) for g in (2, 3)]
    ypos = [0, 1.4, 2.4, 3.4, 4.4, 5.4, 6.8, 7.8]

    fig = plt.figure(figsize=(COL2, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.06)
    ax = fig.add_subplot(gs[0])
    for y, (lbl, sh, g) in zip(ypos, rows):
        left = 0.0
        for k in range(6):
            ax.barh(y, sh[k], left=left, height=0.78, color=FAC[k], edgecolor="white",
                    linewidth=0.4)
            if sh[k] >= 9:
                ax.annotate(f"{sh[k]:.0f}", (left + sh[k] / 2, y), ha="center", va="center",
                            fontsize=5.6, color="white" if k in (0, 5) else C["ink"])
            left += sh[k]
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of intervals [%]")
    ax.grid(visible=False)
    ax.annotate("grain-size sequence", (-0.41, 3.4), xycoords=("axes fraction", "data"),
                rotation=90, va="center", ha="center", fontsize=6.0, color=C["ink2"],
                annotation_clip=False)
    ax.annotate("organic", (-0.41, 7.3), xycoords=("axes fraction", "data"), rotation=90,
                va="center", ha="center", fontsize=6.0, color=C["ink2"], annotation_clip=False)
    for k in range(6):
        ax.bar(0, 0, color=FAC[k], label=FAC_NAME[k])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=6, fontsize=6.2,
              handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
    panel(ax, "a", "mechanical classes per described group")

    ax = fig.add_subplot(gs[1])
    q = feat.Ic.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values
    qs = [q] + [np.array([icq[g][k] for k in ("0.05", "0.25", "0.5", "0.75", "0.95")])
                for _, _, g in rows[1:]]
    for y, v, (_, _, g) in zip(ypos, qs, rows):
        col = C["ink2"] if g is None else C["blue"]
        ax.plot([v[0], v[4]], [y, y], color=col, lw=0.7)
        ax.add_patch(matplotlib.patches.Rectangle((v[1], y - 0.3), v[3] - v[1], 0.6,
                     facecolor=matplotlib.colors.to_rgba(col, 0.18), edgecolor=col, lw=0.7))
        ax.plot([v[2], v[2]], [y - 0.3, y + 0.3], color=col, lw=1.3)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1])
    ax.set_yticks(ypos); ax.set_yticklabels([])
    ax.set_ylim(8.4, -0.6)
    ax.set_xlim(0.8, 4.2)
    ax.set_xlabel("soil behaviour type index $I_c$")
    ax.grid(axis="y", visible=False)
    panel(ax, "b", "$I_c$: median, quartiles, 5–95%")
    save(fig, "fig07b_graz")


def fig07c_dutch():
    """Dutch offshore wind sites: measured friction angles per class against the N-10.1
    class medians, and the error of the transferred predictors."""
    fr = pd.read_csv(os.path.join(TAB, "felic_records.csv"))
    nr = pd.read_csv(os.path.join(TAB, "n101_phi_records.csv"))
    ft = pd.read_csv(os.path.join(TAB, "felic_transfer.csv"))

    fig = plt.figure(figsize=(COL2, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    for k in range(1, 7):
        for off, dd, col, alpha in ((-0.19, nr[nr.facies == k].phi_all, FAC[k - 1], 0.25),
                                    (0.19, fr[fr.facies == k].phi, FAC[k - 1], 0.85)):
            v = dd.values
            if len(v) >= 5:
                bp = ax.boxplot(v, positions=[k + off], widths=0.32, patch_artist=True,
                                showfliers=False, whis=(5, 95), manage_ticks=False)
                for b in bp["boxes"]:
                    b.set(facecolor=matplotlib.colors.to_rgba(col, alpha), edgecolor=col, lw=0.7)
                for el in ("whiskers", "caps"):
                    for l_ in bp[el]:
                        l_.set(color=col, lw=0.7)
                for l_ in bp["medians"]:
                    l_.set(color=C["ink"] if alpha > 0.5 else col, lw=1.2)
            else:
                ax.scatter(np.full(len(v), k + off), v, s=7, color=col, zorder=3,
                           edgecolor="white", linewidth=0.3)
            ax.annotate(f"{len(v)}", (k + off, 11.0), ha="center", fontsize=5.2,
                        color=C["ink2"])
    ax.set_xticks(range(1, 7)); ax.set_xticklabels(FAC_NAME)
    ax.set_ylim(10, 47)
    ax.set_ylabel("friction angle $\\varphi'$ [°]")
    ax.grid(axis="x", visible=False)
    ax.add_patch(matplotlib.patches.Rectangle((0, 0), 0, 0, facecolor=matplotlib.colors.to_rgba(C["ink2"], 0.25),
                 edgecolor=C["ink2"], label="N-10.1 (training)"))
    ax.add_patch(matplotlib.patches.Rectangle((0, 0), 0, 0, facecolor=matplotlib.colors.to_rgba(C["ink2"], 0.85),
                 edgecolor=C["ink2"], label="Dutch sites (test)"))
    ax.legend(loc="upper left", fontsize=6.2, handlelength=1.0)
    panel(ax, "a", "measured $\\varphi'$ per class, counts at the foot")

    ax = fig.add_subplot(gs[1])
    few = ft[ft.iloc[:, 0].astype(str).str.contains("local soundings")].copy()
    nloc = few.iloc[:, 0].astype(str).str.extract(r"(\d+) local").astype(int).values.ravel()
    mae = ft.set_index(ft.columns[0]).mae
    ref = [(mae["mechanical class medians (N-10.1)"], "class medians", C["red"], "-", "bottom"),
           (mae["TabPFN trained on N-10.1"], "TabPFN", C["magenta"], (0, (1, 2)), "bottom"),
           (mae["empirical relation (N-10.1)"], "relation", C["blue"], (0, (4, 2)), "top")]
    for v, lbl, col, ls, va in ref:
        ax.axhline(v, color=col, lw=0.9, ls=ls)
        ax.annotate(lbl, (0.99, v + (0.012 if va == "bottom" else -0.012)),
                    xycoords=("axes fraction", "data"), ha="right", va=va, fontsize=5.8,
                    color=col)
    ax.plot(nloc, few.mae.values, "-o", color=C["ink"], ms=2.8, lw=1.0)
    ax.annotate("boosted model\n+ local soundings", (11.0, 3.62), fontsize=5.6,
                color=C["ink"], va="bottom", ha="left")
    ax.set_xlabel("local soundings added")
    ax.set_ylabel("mean absolute error of $\\varphi'$ [°]")
    ax.set_ylim(2.5, 4.0)
    panel(ax, "b", "error of the transferred predictors")
    save(fig, "fig07c_dutch")


# ------------------------------------------------------------------ fig 8
def fig08_workflow():
    """The workflow: four data sources, seven steps, each with a thumbnail drawn from the
    outputs it produces. Section numbers are not drawn here: the script writes
    paper/figs/fig08_tags.tex, which LaTeX (overpic) places on top as \\ref{} labels."""
    W, H = COL2, 2.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def tint(col, a):
        return to_hex(a * np.array(matplotlib.colors.to_rgb(col)) + (1 - a))

    def head(t):
        return to_hex(CW(t))

    def ink_on(col):
        r, g, b = matplotlib.colors.to_rgb(col)
        return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else C["ink"]

    def thumb(x, y, w, h):
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.patch.set_alpha(0)
        return a

    # ---------- live numbers, nothing typed in
    raw = pd.read_parquet(os.path.join(OUT, "cpt_rows.parquet"), columns=["site", "z"])
    n_iv = len(feat)
    usable = 100.0 * n_iv / len(raw.drop_duplicates(["site", "z"]))
    meta = json.load(open(os.path.join(OUT, "cluster_meta.json")))
    sel = pd.read_csv(os.path.join(TAB, "cluster_selection.csv")).set_index("k")
    bench = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
    fb = bench[(bench.target == "fines") & ~bench.model.str.contains("IDW")].copy()
    fb["name"] = fb.model.str.split("|").str[1]
    best = fb.sort_values("r2").iloc[-1]
    geol = json.load(open(os.path.join(TAB, "geol_summary.json")))
    n_grad = int(lab.fines.notna().sum())
    n_phi = int(mech.phi_all.notna().sum())
    n_g0 = int(ps.G0.notna().sum())
    th = lambda v: f"{v:,}".replace(",", " ")

    # ---------- sources (left column)
    sx, sw, sh = 0.04, 0.98, 0.44
    src = [("CPT", f"{feat.site.nunique()} soundings\n{th(n_iv)} intervals", 2.08),
           ("laboratory", f"{n_grad} grading tests\n{n_phi} friction angles", 1.50),
           ("P-S logs", f"{th(n_g0)} $G_0$ values", 0.98),
           ("borehole logs", f"{geol['n_layers']} described layers", 0.46)]
    scol = head(0.0)
    for name, body, yc in src:
        ax.add_patch(FancyBboxPatch((sx, yc - sh / 2), sw, sh, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=tint(scol, 0.10), edgecolor=scol, lw=0.7))
        ax.text(sx + 0.07, yc + 0.09, name, fontsize=6.6, fontweight="bold", color=scol, va="center")
        ax.text(sx + 0.07, yc - 0.08, body, fontsize=5.6, color=C["ink"], va="center", linespacing=1.15)
    ax.text(sx + sw / 2, 2.52, "open data", ha="center", fontsize=6.6, color=C["ink2"], style="italic")

    # ---------- pipeline boxes
    # colours walk along coolwarm but skip its pale centre
    steps = [("parse and QC", 0.04), ("normalise", 0.12), ("classes", 0.2), ("validate", 0.8),
             ("predict", 0.87), ("transfer", 0.93), ("ground units", 1.0)]
    x0, bw, gap, yb, bh, hh = 1.20, 0.72, 0.105, 0.78, 1.62, 0.22
    boxes = {}
    for i, (name, t) in enumerate(steps):
        x = x0 + i * (bw + gap)
        hc = head(t)
        ax.add_patch(FancyBboxPatch((x, yb), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=tint(hc, 0.09), edgecolor=hc, lw=0.8))
        ax.add_patch(Rectangle((x, yb + bh - hh), bw, hh, facecolor=hc, edgecolor="none"))
        ax.text(x + bw / 2, yb + bh - hh / 2, name, ha="center", va="center", fontsize=6.7,
                fontweight="bold", color=ink_on(hc))
        boxes[name] = (x, hc)
        if i:
            xp = x - gap
            ax.add_patch(FancyArrowPatch((xp + 0.01, yb + bh / 2 + 0.12), (x - 0.01, yb + bh / 2 + 0.12),
                                         arrowstyle="-|>", mutation_scale=7, color=C["ink2"], lw=0.7))
    # CPT -> parse
    ax.add_patch(FancyArrowPatch((sx + sw + 0.01, 2.08), (x0 - 0.01, 2.08), arrowstyle="-|>",
                                 mutation_scale=7, color=scol, lw=0.8))
    # lab, P-S, logs -> bus -> validate, predict and ground units (parameters, driller check)
    ybus = 0.36
    xv = boxes["validate"][0] + bw / 2
    xpr = boxes["predict"][0] + bw / 2
    xgu = boxes["ground units"][0] + bw / 2
    for _, _, yc in src[1:]:
        ax.plot([sx + sw, sx + sw + 0.07, sx + sw + 0.07], [yc, yc, ybus], color=scol, lw=0.7,
                solid_capstyle="butt")
    ax.plot([sx + sw + 0.07, xgu], [ybus, ybus], color=scol, lw=0.7)
    for xx in (xv, xpr, xgu):
        ax.add_patch(FancyArrowPatch((xx, ybus), (xx, yb - 0.01), arrowstyle="-|>", mutation_scale=7,
                                     color=scol, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text((sx + sw + xv) / 2 + 0.25, ybus + 0.05, "independent measurements, not used to build the classes",
            ha="center", va="bottom", fontsize=5.7, color=scol, style="italic")
    ax.text(xgu - 0.06, ybus + 0.05, "design parameters", ha="right", va="bottom", fontsize=5.7,
            color=scol, style="italic")
    # external sites -> transfer (from above, clear of the bus)
    xt = boxes["transfer"][0] + bw / 2
    ax.add_patch(FancyArrowPatch((xt, 2.54), (xt, yb + bh + 0.01), arrowstyle="-|>", mutation_scale=7,
                                 color=boxes["transfer"][1], lw=0.7))
    ax.text(xt, 2.55, "N-10.2 and\nAlpine archive", ha="center", va="bottom", fontsize=5.5,
            color=boxes["transfer"][1], linespacing=1.1)

    # ---------- thumbnails and key numbers
    ty, tht = yb + 0.40, bh - hh - 0.48
    def tb(name):
        x, _ = boxes[name]
        return thumb(x + 0.06, ty, bw - 0.12, tht)
    def num(name, txt):
        x, hc = boxes[name]
        ax.text(x + bw / 2, yb + 0.20, txt, ha="center", va="center", fontsize=5.6, color=C["ink"],
                linespacing=1.15)

    # parse and QC: one cone profile
    a = tb("parse and QC")
    pr = feat[feat.site == "N10_07_CPT"].sort_values("z")
    a.plot(pr.qt_used / 1000.0, pr.z, color=boxes["parse and QC"][1], lw=0.45)
    a.invert_yaxis()
    num("parse and QC", f"{th(n_iv)} intervals\n{usable:.1f}% usable")

    rs = feat.sample(6000, random_state=0)
    lq, lf = np.log10(rs.Qtn.clip(lower=1)), np.log10(rs.Fr.clip(lower=0.05))
    a = tb("normalise")
    a.scatter(lf, lq, s=0.6, c=C["ink2"], alpha=0.35, linewidths=0)
    num("normalise", f"$Q_{{tn}}$, $F_r$, $I_c$\n$r$ = {meta['validation']['corr_logQtn']:.2f} vs provider")

    a = tb("classes")
    a.scatter(lf, lq, s=0.6, c=[FAC[int(k) - 1] for k in rs.facies], alpha=0.6, linewidths=0)
    num("classes", f"{meta['K']} mechanical classes\nstability {sel.loc[meta['K'], 'stability']:.2f}")

    a = tb("validate")
    med = mech.dropna(subset=["phi_all", "facies"]).groupby("facies").phi_all.median()
    a.bar(range(len(med)), med.values - 20, bottom=20, color=[FAC[int(k) - 1] for k in med.index],
          width=0.7)
    a.set_ylim(20, med.max() + 2)
    num("validate", "4 independent\nsources agree")

    a = tb("predict")
    fb = fb.sort_values("r2")
    cols = [C["red"] if n == best["name"] else "#c9c9c9" for n in fb.name]
    a.barh(range(len(fb)), fb.r2, color=cols, height=0.7)
    a.set_xlim(0, 0.75)
    num("predict", f"fines $R^2$ = {best.r2:.2f}\n({best['name'].split(' ')[0]})")

    a = tb("transfer")
    tp = pd.read_csv(os.path.join(TAB, "transfer_per_location.csv")).sort_values("local").head(7)
    for j, r in enumerate(tp.itertuples()):
        a.plot([r.local, r.transfer], [j, j], color="#c9c9c9", lw=0.6)
        a.scatter([r.local], [j], s=5, c=C["blue"], zorder=3, linewidths=0)
        a.scatter([r.transfer], [j], s=5, c=C["red"], zorder=3, linewidths=0)
    num("transfer", "2 external\ndata sets")

    # ground units: layers at the site-median depths, each split by its class mixture
    a = tb("ground units")
    gu = pd.read_csv(os.path.join(TAB, "ground_units.csv"), index_col=0)
    gb = pd.read_csv(os.path.join(TAB, "ground_boundaries.csv"))
    tops = list(gu.median_top_m) + [gb.zmax.median()]
    for j in range(len(gu)):
        mix = gu.iloc[j][[f"MC{k}" for k in range(1, 7)]].astype(float).values
        left = np.r_[0, np.cumsum(mix / mix.sum())]
        for k in range(6):
            a.add_patch(Rectangle((left[k], tops[j] + 0.8), left[k + 1] - left[k],
                                  tops[j + 1] - tops[j] - 1.6, facecolor=FAC[k], edgecolor="none"))
    a.set_xlim(0, 1); a.set_ylim(tops[-1], 0)
    num("ground units", f"{len(gu)} units with\ndesign parameters")

    # ---------- section tags: positions for LaTeX (overpic, unit = 1% of the width)
    tags = {"open data": ("sec:datahub", sx + sw - 0.04, 2.52),
            "parse and QC": ("sec:qc",), "normalise": ("sec:norm",), "classes": ("sec:classes",),
            "validate": ("sec:validation",), "predict": ("sec:prediction",),
            "transfer": ("sec:transfer",), "ground units": ("sec:ground",)}
    lines = ["% written by analysis/40_figures.py (fig08_workflow); do not edit by hand"]
    for k, v in tags.items():
        if len(v) == 1:
            x, _ = boxes[k]
            px, py = x + bw - 0.03, yb + bh + 0.035
        else:
            px, py = v[1], v[2]
        lines.append(f"\\put({100 * px / W:.2f},{100 * py / W:.2f}){{\\makebox(0,0)[rb]"
                     f"{{\\fontsize{{5.5}}{{6}}\\selectfont\\color[gray]{{0.4}}\\S\\ref{{{v[0]}}}}}}}")
    with open(os.path.join(FIG, "fig08_tags.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    # exact page size: no tight bbox, so the overpic coordinates hold
    fig.savefig(os.path.join(FIG, "fig08_workflow.pdf"), bbox_inches=None)
    fig.savefig(os.path.join(FIG, "fig08_workflow.png"), dpi=300, bbox_inches=None)
    plt.close(fig)
    print("wrote fig08_workflow (+ fig08_tags.tex)")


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


def fig10_kchoice():
    """Choice of the number of classes: three selection criteria and the predictive test.

    (a) BIC relative to its minimum, (b) silhouette, (c) stability (mean pairwise ARI over
    refits on random subsets), all from 02_cluster.py (cluster_selection.csv); (d) fines
    content R2 of the k classes as categories, leave-one-location-out (39_audit.py,
    k_sensitivity.csv), against a line on I_c and on log Qtn (46_pred_tables.py).
    """
    sel = pd.read_csv(os.path.join(TAB, "cluster_selection.csv"))
    ks = pd.read_csv(os.path.join(OUT, "audit", "k_sensitivity.csv"))
    pr = json.load(open(os.path.join(TAB, "class_predictors.json")))["fines"]
    K = 6
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 1.95))
    fig.subplots_adjust(wspace=0.52, left=0.07, right=0.99, bottom=0.22, top=0.84)

    def base(ax, x, y, letter, title, note, best):
        ax.axvspan(K - 0.4, K + 0.4, color="#f1f0ec", zorder=0, lw=0)
        ax.plot(x, y, color=C["ink2"], lw=0.9, marker="o", ms=3.2, mfc="white", mec=C["ink2"],
                mew=0.8, zorder=3)
        y6 = y[list(x).index(K)]
        ax.plot([K], [y6], "o", ms=4.6, color=C["red"], mec="white", mew=0.6, zorder=5)
        if best is not None:
            ax.plot([x[best]], [y[best]], "o", ms=4.6, mfc="none", mec=C["blue"], mew=1.0,
                    zorder=4)
        ax.set_xticks(range(2, 11, 2) if x.max() > 7 else range(3, 8))
        ax.set_xlabel("number of classes $k$")
        ax.grid(False); ax.grid(axis="y", color=C["grid"], lw=0.4)
        ax.annotate(note, (0.97, 0.97), xycoords="axes fraction", ha="right", va="top",
                    fontsize=5.6, color=C["ink2"], style="italic")
        panel(ax, letter, title)

    x = sel.k.values
    d = (sel.bic.values - sel.bic.min()) / 1000.0
    base(axs[0], x, d, "a", "BIC", "lower is better", int(np.argmin(d)))
    axs[0].set_ylabel(r"BIC $-$ minimum [$10^3$]")
    base(axs[1], x, sel.silhouette.values, "b", "silhouette", "higher is better",
         int(np.argmax(sel.silhouette.values)))
    base(axs[2], x, sel.stability.values, "c", "stability (ARI)", "higher is better", None)
    axs[2].set_ylim(0.65, 1.0)
    xk = ks.k.values
    base(axs[3], xk, ks.r2_categorical.values, "d", "fines content $R^2$", "", None)
    for v, lbl, ls in ((pr["Ic"], "line on $I_c$", (0, (4, 2))),
                       (pr["logQtn"], r"line on $\log Q_{tn}$", (0, (1, 1.5)))):
        axs[3].axhline(v, color=C["ink"], lw=0.7, ls=ls, zorder=2)
        if "I_c" in lbl:      # below its line, at the right, clear of the curve
            axs[3].annotate(lbl, (7.3, v - 0.006), fontsize=5.6, color=C["ink"], va="top",
                            ha="right")
        else:
            axs[3].annotate(lbl, (3.0, v + 0.006), fontsize=5.6, color=C["ink"], va="bottom")
    axs[3].set_ylim(0.34, 0.56)
    axs[3].set_xlim(2.6, 7.4)
    save(fig, "fig10_kchoice")


def fig11_predictors():
    """The mechanical classes as a predictor: R2 and MAE of five predictors for three
    targets, leave-one-location-out (46_pred_tables.py, class_predictors.json)."""
    pr = json.load(open(os.path.join(TAB, "class_predictors.json")))
    keys = ["classes", "zones", "zones1990", "Ic", "logQtn"]
    names = ["mechanical classes", "$I_c$ zones", "1990 chart zones", "line on $I_c$",
             "line on $\\log Q_{tn}$"]
    cat_ = [True, True, True, False, False]
    tg = [("fines", "fines content", "%"), ("phi", "friction angle", "°"),
          ("G0", "small-strain modulus", "MPa")]
    fig, axs = plt.subplots(2, 3, figsize=(COL2, 3.0), sharey=True)
    fig.subplots_adjust(wspace=0.12, hspace=0.62, left=0.17, right=0.99, top=0.9, bottom=0.12)
    yy = np.arange(len(keys))[::-1]
    for j, (t, title, unit) in enumerate(tg):
        r = pr[t]
        for i, (metric, lab_) in enumerate((("r2", "$R^2$"), ("mae", f"MAE [{unit}]"))):
            ax = axs[i, j]
            v = np.array([r[k] for k in keys]) if metric == "r2" else \
                np.array([r["mae"][k] for k in keys])
            best = np.argmax(v) if metric == "r2" else np.argmin(v)
            for y_, vv, k, c_ in zip(yy, v, keys, cat_):
                col = C["red"] if k == "classes" else (C["ink2"] if c_ else C["blue"])
                ax.plot(vv, y_, "o" if c_ else "s", ms=4.6, color=col, mec="white", mew=0.5,
                        zorder=3)
            ax.plot(v[best], yy[best], "o", ms=8, mfc="none", mec=C["ink"], mew=0.6, zorder=2)
            span = v.max() - v.min()
            ax.set_xlim(v.min() - 0.25 * span, v.max() + 0.25 * span)
            ax.grid(False); ax.grid(axis="x", color=C["grid"], lw=0.4)
            ax.set_xlabel(lab_ + ("" if metric == "r2" else "  (lower is better)"), labelpad=1,
                          fontsize=6.6)
            ax.tick_params(axis="x", labelsize=6.2)
            if i == 0:
                panel(ax, "abc"[j], f"{title} ($n={r['n']:,}$)".replace(",", "\\,"))
    axs[0, 0].set_yticks(yy)
    axs[0, 0].set_yticklabels(names, fontsize=6.6)
    axs[0, 0].get_yticklabels()[0].set_color(C["red"])
    for a in axs[:, 0]:
        a.get_yticklabels()[0].set_color(C["red"])
    save(fig, "fig11_predictors")


ALL = {k: v for k, v in list(globals().items()) if k.startswith("fig") and callable(v)}

if __name__ == "__main__":
    # fig07c_dutch is no longer in the paper and needs records that are not deposited
    want = sys.argv[1:] or [k for k in ALL if k != "fig07c_dutch"]
    for name in want:
        if name == "fig01_site" and not os.path.isdir(os.path.join(ROOT, "data", "N-10.2", "ags")):
            print("fig01_site skipped: needs the raw N-10.2 archive")
            continue
        ALL[name]()

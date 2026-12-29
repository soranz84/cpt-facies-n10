"""Figure of the ground model along the transect of Fig. fig:heat.

Reads the outputs of 56_ground_units.py and the style and transect selection of
40_figures.py. Writes paper/figs/fig09_ground.pdf/png.
"""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("figs", os.path.join(HERE, "40_figures.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
C, FAC, CW, COL2, OUT, TAB = F.C, F.FAC, F.CW, F.COL2, F.OUT, F.TAB
EXTRA = os.path.join(OUT, "figs_extra")

units = pd.read_csv(os.path.join(TAB, "ground_units.csv"), index_col=0)
bd = pd.read_csv(os.path.join(TAB, "ground_boundaries.csv")).set_index("site")
ub = pd.read_csv(os.path.join(TAB, "ground_unit_bins.csv"))
loo = json.load(open(os.path.join(TAB, "ground_loo.json")))
hl = pd.read_parquet(os.path.join(OUT, "hmm_layers.parquet"))
M = len(units)
from matplotlib.colors import to_rgb
_mix = units[[f"MC{k}" for k in range(1, 7)]].values / 100
UCOL = [to_hex(np.clip(p @ np.array([to_rgb(c) for c in FAC]), 0, 1)) for p in _mix]
UNAME = ["very dense sand", "transition", "dense sand", "interbedded soft unit"][:M]

# ---- transect: same rule as fig03_profiles
s = F.sites.loc[F.sites.index.isin(F.feat.site.unique())].copy()
s["x"], s["y"] = s.east / 1000.0, s.north / 1000.0
xy = s[["x", "y"]].values
c0 = xy.mean(axis=0)
_, _, vt = np.linalg.svd(xy - c0)
dvec = vt[0] if vt[0][0] > 0 else -vt[0]
nvec = np.array([-dvec[1], dvec[0]])
s["t"] = (xy - c0) @ dvec
s["off"] = (xy - c0) @ nvec
bins = np.arange(0, 70, 0.5)
s["zmax"] = F.feat.groupby("site").z.max()
s["cov"] = F.feat.groupby("site").z.apply(
    lambda z: np.isin(bins, np.unique(np.floor(z[z < 70] / 0.5) * 0.5)).mean())
cand = s[(s.zmax >= 70) & (s["cov"] >= 0.9) & (s.off.abs() <= 1.6)]
pick = []
for name, r in cand.sort_values("off", key=abs).iterrows():
    if all(abs(r.t - s.loc[p, "t"]) >= 1.5 for p in pick):
        pick.append(name)
pick = [p for p in sorted(pick, key=lambda n: s.loc[n, "t"]) if p in bd.index]
short = lambda n: str(n).replace("N10_", "").replace("_CPT", "")
t0 = s.loc[pick[0], "t"]
X = {p: s.loc[p, "t"] - t0 for p in pick}

fig = plt.figure(figsize=(COL2, 5.4))
gs = fig.add_gridspec(2, 2, height_ratios=[2.15, 1.0], width_ratios=[1.6, 1.0],
                      hspace=0.42, wspace=0.22)

# ---- (a) section
ax = fig.add_subplot(gs[0, :])
w, wr = 0.50, 0.14


def edges(p):
    """Unit boundaries at one sounding: 0, b1..b(M-1), bottom; missing -> bottom."""
    zb = bd.loc[p, "zmax"]
    b = [0.0] + [min(bd.loc[p, f"b{k}"], zb) if np.isfinite(bd.loc[p, f"b{k}"]) else zb
                 for k in range(1, M)] + [zb]
    return np.array(b)


for a, b in zip(pick[:-1], pick[1:]):            # interpolated part between soundings
    xa, xb = X[a] + w / 2, X[b] - w / 2 - wr - 0.04
    ea, eb = edges(a), edges(b)
    for m in range(M):
        poly = [(xa, ea[m]), (xb, eb[m]), (xb, eb[m + 1]), (xa, ea[m + 1])]
        ax.add_patch(Polygon(poly, closed=True, facecolor=UCOL[m], alpha=0.30,
                             edgecolor="white", lw=0, hatch="////", zorder=1))
    for k in range(1, M):
        ax.plot([xa, xb], [ea[k], eb[k]], color=C["ink2"], lw=0.6, ls=(0, (3, 2)), zorder=2)

for p in pick:                                   # observed part: CPT with MC and its units
    x = X[p]
    g = hl[hl.site == p].sort_values("z")
    z, f = g.z.values, g.facies.values
    start = 0
    for i in range(1, len(z) + 1):
        if i == len(z) or f[i] != f[start] or z[i] - z[i - 1] > 0.1:
            ax.add_patch(Rectangle((x - w / 2 - wr - 0.04, z[start]), wr,
                                   z[i - 1] + 0.02 - z[start], facecolor=FAC[f[start] - 1],
                                   edgecolor="none", zorder=3))
            start = i
    u = ub[ub.site == p].sort_values("z")
    zz, uu = u.z.values, u.unit.values
    start = 0
    for i in range(1, len(zz) + 1):
        if i == len(zz) or uu[i] != uu[start] or zz[i] - zz[i - 1] > 0.6:
            ax.add_patch(Rectangle((x - w / 2, zz[start]), w, zz[i - 1] + 0.5 - zz[start],
                                   facecolor=UCOL[uu[start] - 1], edgecolor="none",
                                   zorder=3))
            if zz[i - 1] + 0.5 - zz[start] >= 6:
                ax.annotate(f"U{uu[start]}", (x, (zz[start] + zz[i - 1] + 0.5) / 2),
                            ha="center", va="center", rotation=90, fontsize=5.6,
                            color="white", zorder=5)
            start = i
    ax.add_patch(Rectangle((x - w / 2 - wr - 0.04, 0), w + wr + 0.04, bd.loc[p, "zmax"],
                           facecolor="none", edgecolor=C["ink"], lw=0.6, zorder=4))
    ax.annotate(short(p), (x - wr / 2, -1.2), ha="center", va="bottom", fontsize=6.0,
                color=C["ink"], annotation_clip=False)
med = loo["boundary_median_m"]
span = X[pick[-1]]
for k in range(1, M):
    ax.axhline(med[f"b{k}"], color=C["ink"], lw=0.5, ls=":", zorder=0)
    ax.annotate(f"{med[f'b{k}']:.0f} m", (span + 0.6, med[f"b{k}"]), fontsize=5.6,
                color=C["ink2"], va="center", ha="left", annotation_clip=False)
ax.set_ylim(83, -6)
ax.set_xlim(-0.9, span + 2.6)
ax.set_xlabel("distance along the transect from its north-western end [km]")
ax.set_ylabel("depth below seabed [m]")
ax.grid(False)
ax.spines["top"].set_visible(False)
h = [Patch(facecolor="white", edgecolor=C["ink"], lw=0.6,
           label="sounding: classes (thin) and units (wide)"),
     Patch(facecolor=C["rule"], alpha=0.30, edgecolor="white", hatch="////", lw=0,
           label="interpolated between soundings"),
     Line2D([], [], color=C["ink2"], lw=0.6, ls=(0, (3, 2)), label="interpolated boundary"),
     Line2D([], [], color=C["ink"], lw=0.5, ls=":", label="site median of the boundary")]
h += [Patch(facecolor=UCOL[m], label=f"U{m + 1} {UNAME[m]}") for m in range(M)]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=5.8,
          handlelength=1.4, columnspacing=1.0, frameon=False)
F.panel(ax, "a", f"ground units along the transect of {len(pick)} soundings, NW to SE")

# ---- (b) unit mixtures and weighted parameters
axb = fig.add_subplot(gs[1, 0])
for m in range(M):
    left = 0.0
    for k in range(6):
        v = units.iloc[m][f"MC{k + 1}"] / 100
        axb.barh(m, v, left=left, color=FAC[k], height=0.62, edgecolor="white", lw=0.3)
        left += v
axb.set_yticks(range(M), [f"U{m + 1}" for m in range(M)])
axb.invert_yaxis()
axb.set_xlim(0, 1)
axb.set_xlabel("share of the mechanical classes")
axb.grid(False)
for k in range(6):
    axb.bar(0, 0, color=FAC[k], label=F.FAC_NAME[k])
axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=6, fontsize=5.8,
           handlelength=1.0, columnspacing=0.8, frameon=False)
F.panel(axb, "b", "class mixture of each unit")

# ---- (c) leave-one-out error of the boundary depths
axc = fig.add_subplot(gs[1, 1])
meth = ["IDW", "nearest sounding", "site median"]
mcol = [C["blue"], C["aqua"], C["red"]]
xk = np.arange(1, M)
for j, (mname, col) in enumerate(zip(meth, mcol)):
    axc.bar(xk + (j - 1) * 0.26, [loo["loo_mae_m"][mname][f"b{k}"] for k in xk], width=0.25,
            color=col, label=mname)
axc.set_xticks(xk, [f"U{k}/U{k + 1}" for k in xk])
axc.set_ylabel("mean absolute error [m]")
axc.legend(fontsize=5.8, loc="upper center", ncol=3, frameon=False, handlelength=1.0,
           columnspacing=0.8)
axc.set_ylim(0, 31)
F.panel(axc, "c", "boundary depth, leave one sounding out")

F.save(fig, "fig09_ground")

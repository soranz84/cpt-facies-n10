"""Side check, not in the paper: the six mechanical classes on the updated SBTn chart of
Robertson (2016, Can. Geotech. J. 53(12), 1910-1927, doi:10.1139/cgj-2016-0044).

Boundaries, read verbatim from the paper (eqs. 10 and 12):
    CD = (Qtn - 11) (1 + 0.06 Fr)^17      CD = 70: contractive (below) / dilative (above)
    IB = 100 (Qtn + 10) / (Qtn Fr + 70)   IB > 32 sand-like, 22-32 transitional, < 22 clay-like
The CCS region (sensitive clay-like) needs Bq or sensitivity and is not separated here.

Output: analysis/out/figs_extra/robertson2016_check.png/.pdf and tables/robertson2016_regions.csv
"""
import importlib.util
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("figs", os.path.join(HERE, "40_figures.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)                      # palette, rcParams, data (no figures drawn)
feat, cent, C, FAC, FAC_NAME, COL2 = F.feat, F.cent, F.C, F.FAC, F.FAC_NAME, F.COL2

OUTF = os.path.join(F.OUT, "figs_extra")
os.makedirs(OUTF, exist_ok=True)

Q, Fr = feat.Qtn.values, feat.Fr.values
CD = (Q - 11.0) * (1.0 + 0.06 * Fr) ** 17
IB = 100.0 * (Q + 10.0) / (Q * Fr + 70.0)
beh = np.where(IB > 32, "S", np.where(IB >= 22, "T", "C"))
dil = np.where(CD > 70, "D", "C")
reg = np.char.add(beh.astype(str), dil.astype(str))
NAMES = {"SD": "sand-like dilative", "SC": "sand-like contractive",
         "TD": "transitional dilative", "TC": "transitional contractive",
         "CD": "clay-like dilative", "CC": "clay-like contractive"}
ORDER = ["SD", "SC", "TD", "TC", "CD", "CC"]

ct = pd.crosstab(feat.facies.values, reg).reindex(columns=ORDER, fill_value=0)
share = ct.div(ct.sum(axis=1), axis=0) * 100
tot = pd.Series(reg).value_counts(normalize=True).reindex(ORDER).fillna(0) * 100
out = share.copy(); out.loc["all"] = tot
out.round(1).to_csv(os.path.join(F.TAB, "robertson2016_regions.csv"))
print(out.round(1))

# ------------------------------------------------------------------ figure
XL, YL = (-1.0, 1.0), (0.0, 3.0)
fig = plt.figure(figsize=(COL2, 2.95))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.28)
ax = fig.add_subplot(gs[0])
lq, lf = np.log10(Q), np.log10(Fr)
G = 34
hb = ax.hexbin(lf, lq, gridsize=(G, int(G * 0.85)), extent=(*XL, *YL), mincnt=1,
               linewidths=0, zorder=1)
cnt = hb.get_array()
hm = ax.hexbin(lf, lq, C=feat.facies.values, gridsize=(G, int(G * 0.85)), extent=(*XL, *YL),
               mincnt=1, linewidths=0,
               reduce_C_function=lambda v: np.bincount(np.asarray(v, int)).argmax())
dom = hm.get_array().astype(int); hm.remove()
a = 0.18 + 0.82 * np.log10(cnt) / np.log10(cnt.max())
hb.set_array(None)
hb.set_facecolor(np.array([(*to_rgb(FAC[d - 1]), al) for d, al in zip(dom, a)]))

gx = np.linspace(*XL, 400); gy = np.linspace(*YL, 600)
GX, GY = np.meshgrid(gx, gy)
Fg, Qg = 10 ** GX, 10 ** GY
CDg = (Qg - 11.0) * (1.0 + 0.06 * Fg) ** 17
IBg = 100.0 * (Qg + 10.0) / (Qg * Fg + 70.0)
ax.contour(GX, GY, CDg, levels=[70], colors=C["ink"], linewidths=0.9, linestyles="-", zorder=4)
ax.contour(GX, GY, IBg, levels=[22, 32], colors=C["ink"], linewidths=0.75,
           linestyles="dashed", zorder=4)
# region labels at the point deepest inside each region (distance transform)
from scipy.ndimage import distance_transform_edt
Bg = np.where(IBg > 32, "S", np.where(IBg >= 22, "T", "C"))
Dg = np.where(CDg > 70, "D", "C")
Rg = np.char.add(Bg.astype(str), Dg.astype(str))
for k in ORDER:
    m = Rg == k
    if not m.any():
        continue
    dist = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    t = ax.annotate(k, (gx[j], gy[i]), ha="center", va="center", fontsize=7, fontweight="bold",
                    color=C["ink"], zorder=8)
    t.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
for k in range(6):
    c = cent.loc[k + 1]
    x, y = np.log10(c.Fr), np.log10(c.Qtn)
    ax.scatter(x, y, s=34, c=FAC[k], edgecolor="white", linewidth=1.0, zorder=6)
    t = ax.annotate(FAC_NAME[k], (x, y), fontsize=7, fontweight="bold", color=FAC[k],
                    xytext=(5, 4), textcoords="offset points", zorder=7)
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["0.1", "1", "10"])
ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(["1", "10", "100", "1000"])
ax.set_xlim(*XL); ax.set_ylim(*YL); ax.grid(False)
ax.set_xlabel("normalised friction ratio $F_r$ [%]")
ax.set_ylabel("normalised cone resistance $Q_{tn}$ [–]")
ax.annotate("solid: $CD = 70$ (contractive | dilative)\ndashed: $I_B = 22$ and $32$ "
            "(clay-like | transitional | sand-like)", (0.02, 0.025), xycoords="axes fraction",
            ha="left", va="bottom", fontsize=5.6, color=C["ink2"], zorder=20,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["rule"], lw=0.4))
F.panel(ax, "a", "classes on the updated chart (Robertson 2016)")

# (b) composition of each class by 2016 region
ax2 = fig.add_subplot(gs[1])
greys = ["#3b3b3b", "#7a7a7a", "#a9a9a9", "#cfcfcf", "#e4e4e4", "#f2f2f2"]
rows = FAC_NAME + ["all"]
left = np.zeros(len(rows))
for r_, col in zip(ORDER, greys):
    v = np.r_[share[r_].values, tot[r_]]
    ax2.barh(range(len(rows)), v, left=left, color=col, edgecolor="white", lw=0.4,
             height=0.72, label=f"{r_}  {NAMES[r_]}")
    for yy, (l_, w_) in enumerate(zip(left, v)):
        if w_ >= 8:
            ax2.annotate(f"{w_:.0f}", (l_ + w_ / 2, yy), ha="center", va="center", fontsize=6,
                         color="white" if col in greys[:2] else C["ink"])
    left += v
ax2.set_yticks(range(len(rows)))
ax2.set_yticklabels(rows)
for t, c in zip(ax2.get_yticklabels(), FAC + [C["ink"]]):
    t.set_color(c); t.set_fontweight("bold")
ax2.invert_yaxis()
ax2.set_xlim(0, 100); ax2.grid(False)
ax2.set_xlabel("share of the class in each region [%]")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.8,
           handlelength=1.0, columnspacing=1.0, frameon=False)
F.panel(ax2, "b", "92% of all intervals fall into one region")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUTF, f"robertson2016_check.{ext}"), dpi=300)
plt.close(fig)
print("wrote", os.path.join(OUTF, "robertson2016_check.png"))

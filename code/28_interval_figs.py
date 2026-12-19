"""Figure and table for the prediction intervals."""
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style
from style import ACCENT, INK, MUTED

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")
DST = os.path.join(ROOT, "report", "tables")
BS = "\\"

d = pd.read_csv(os.path.join(TAB, "prediction_intervals.csv"))
g = d.groupby("method")
agg = g.agg(covr=("coverage", "mean"), covs=("coverage", "std"),
          w=("width", "median"), lo=("cov_low", "mean"),
          hi=("cov_high", "mean")).reset_index()
extra = json.load(open(os.path.join(TAB, "intervals_extra.json")))
order = ["quantile", "normal", "split_conformal", "cqr"]
label = {"quantile": "quantile boosting\n(no calibration)", "normal": "normal\n$\\pm1.645\\hat\\sigma$",
         "split_conformal": "split conformal", "cqr": "CQR\n(conformalised quantile)"}
agg = agg.set_index("method").loc[order].reset_index()

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw=dict(wspace=0.28))
ax = axes[0]
cols = [MUTED, "#94a3b8", "#1d4ed8", ACCENT]
ax.axhline(0.90, color=INK, lw=0.9, ls="--")
ax.annotate("nominal 90 %", (3.45, 0.905), fontsize=6.4, color=INK, ha="right")
bars = ax.bar(range(4), agg.covr * 100, yerr=agg.covs * 100, color=cols, width=0.62,
              error_kw=dict(lw=0.8, ecolor=INK))
for i, r in agg.iterrows():
    ax.annotate("%.0f pp wide" % r.w, (i, 8), ha="center", fontsize=6.2, color="white")
ax.set_xticks(range(4))
ax.set_xticklabels([label[m] for m in agg.method], fontsize=6.3)
ax.set_ylabel("empirical coverage [%]")
ax.set_ylim(0, 108)
ax.set_title("Coverage of the 90 % interval (grouped CV)")
ax.grid(axis="x", visible=False)

ax2 = axes[1]
names = ["within-area\n(location CV)", "region\nhold-out"]
vals = [agg.set_index("method").loc["cqr", "covr"] * 100,
        extra["region_holdout"]["coverage"] * 100]
widths = [agg.set_index("method").loc["cqr", "w"], extra["region_holdout"]["width_pp"]]
ax2.bar([0, 1], vals, color=[ACCENT, "#9f1239"], width=0.5)
ax2.axhline(90, color=INK, lw=0.9, ls="--")
for i, (v, w) in enumerate(zip(vals, widths)):
    ax2.annotate("%.0f %%\n%.1f pp" % (v, w), (i, v / 2), ha="center", fontsize=7,
                 color="white")
ax2.set_xticks([0, 1]); ax2.set_xticklabels(names, fontsize=6.6)
ax2.set_ylim(0, 108); ax2.set_ylabel("coverage [%]")
ax2.set_title("CQR under spatial extrapolation")
ax2.grid(axis="x", visible=False)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "fig19_intervals." + ext))
plt.close(fig)
print("wrote fig19_intervals")

rows = []
for _, r in agg.iterrows():
    rows.append(f"{label[r.method].splitlines()[0]} & {100*r.covr:.0f} & {r.w:.1f} & "
                f"{100*r.lo:.0f} / {100*r.hi:.0f} " + BS * 2)
body = "\n".join(rows)
with io.open(os.path.join(DST, "tab_intervals.tex"), "w", encoding="utf-8",
             newline="\n") as fh:
    fh.write(BS + "begin{tabular}{@{}lrrr@{}}" + "\n" + BS + "toprule\n"
             + "& {" + BS + "textbf{coverage [$" + BS + "%$]}} & {" + BS
             + "textbf{width [pp]}} & {" + BS + "textbf{low / high half}} " + BS * 2
             + "\n" + BS + "midrule\n" + body + "\n" + BS + "bottomrule\n"
             + BS + "end{tabular}\n")
print("wrote tab_intervals.tex")

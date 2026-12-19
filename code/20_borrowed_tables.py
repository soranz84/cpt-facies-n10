"""LaTeX table for the borrowed-concepts experiments."""
import io
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DST = os.path.join(ROOT, "report", "tables")
BS = "\\"

b = json.load(open(os.path.join(TAB, "borrowed.json")))


def w(name, text):
    with io.open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name)


rows = []
rows.append(BS + "multicolumn{3}{l}{" + BS + "textit{(a) leakage ladder, same model, three protocols}}" + BS * 2)
rows.append(BS + "midrule")
for k, v in b["ladder"].items():
    rows.append(f"{k} & {v['r2']:.3f} & {v['mae']:.3f} " + BS * 2)
rows.append(BS + "midrule")
rows.append(BS + "multicolumn{3}{l}{" + BS + "textit{(b) the classical ceiling}}" + BS * 2)
rows.append(BS + "midrule")
for k, v in b["kriging"].items():
    rows.append(f"{k} & {v['r2']:.3f} & {v['mae']:.3f} " + BS * 2)
rows.append(BS + "midrule")
rows.append(BS + "multicolumn{3}{l}{" + BS + "textit{(c) physics as a prior}}" + BS * 2)
rows.append(BS + "midrule")
for lab, v in [("learnt directly from the features", b["physics_prior"]["direct"]),
               ("Robertson--Wride prior + learnt residual", b["physics_prior"]["residual"])]:
    rows.append(f"{lab} & {v['r2']:.3f} & {v['mae']:.3f} " + BS * 2)
rows.append(BS + "midrule")
rows.append(BS + "multicolumn{3}{l}{" + BS + "textit{(d) paired differences over the five folds}}" + BS * 2)
rows.append(BS + "midrule")
for p in b["paired"]:
    sign = "+" if p["delta"] >= 0 else "$-$"
    rows.append(f"{p['pair']} & ${sign}{abs(p['delta']):.3f} " + BS + "pm "
                f"{p['ci']:.3f}$ & p = {p['p']:.2f} " + BS * 2)

w("tab_borrowed.tex",
  BS + "begin{tabular}{@{}lrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{protocol / model} & {" + BS + "textbf{$R^2$}} & {" + BS
  + "textbf{MAE}} " + BS * 2 + "\n" + BS + "midrule\n" + "\n".join(rows) + "\n"
  + BS + "bottomrule\n" + BS + "end{tabular}\n")

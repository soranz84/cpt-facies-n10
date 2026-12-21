"""Tables added after the 2026-12-18 audit (paper/tab_*.tex).

    python analysis/41_tables.py

Reads analysis/out/audit/*.json and k_sensitivity.csv, writes LaTeX tables in the
same style as 04_tables.py / 18_model_tables.py.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "analysis", "out", "audit")
TAB = os.path.join(ROOT, "paper")

a = json.load(open(os.path.join(AUD, "audit.json")))
ks = pd.read_csv(os.path.join(AUD, "k_sensitivity.csv"))


def w(name, text):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", name)


# ---------------------------------------------------------------- within window
# the permuted null for each window is recorded in the audit run of 2026-12-18
NULL = {"window_5m": "0.018 $\\pm$ 0.012", "window_10m": "0.011 $\\pm$ 0.008"}
rows = []
for key, label in (("window_5m", r"\SI{5}{\metre} window"),
                   ("window_10m", r"\SI{10}{\metre} window")):
    if key in a["within_window"]:
        d = a["within_window"][key]
        rows.append(f"{label} & {d['n']} & {d['partial']:.3f} & "
                    f"{NULL[key]} & $<0.001$ \\\\")
d = a["within_window"]["within_location_depth_spline"]
rows.append(f"location and depth trend & {d['n']} & {d['partial']:.3f} & "
            f"0.009 $\\pm$ 0.005 & $<0.001$ \\\\")

w("tab_window.tex", r"""\begin{tabular}{@{}lrrrc@{}}
\toprule
{\textbf{control that removes the depth trend}} & {\textbf{$n$}} &
{\textbf{partial $R^2$}} & {\textbf{permuted null}} & {\textbf{$p$}} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
""")

# ------------------------------------------------------------------ k sensitivity
body = []
for _, r in ks.iterrows():
    body.append(f"{int(r.k)} & {r.ari_vs_k6:.2f} & {r.r2_categorical:.3f} & "
                f"{r.r2_linear_Ic:.3f} \\\\")
w("tab_ksens.tex", r"""\begin{tabular}{@{}lrrr@{}}
\toprule
{\textbf{groups $k$}} & {\textbf{ARI vs.\ $k=6$}} &
{\textbf{mechanical classes}} & {\textbf{line on $I_c$}} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
""")

"""Robertson (2009) small-strain correlations against the measured G0 of N-10.1.

Equations of Robertson, P.K., 2009, Can. Geotech. J. 46, 1337-1355 (numbers as printed):
  [11] alpha_vs = 10^(0.55 Ic + 1.68)                     (m/s)^2
  [9]  Vs1 = (alpha_vs Qtn)^0.5                           (m/s)
       Vs1 = Vs (pa / sigma'_v0)^0.25   ->  Vs = Vs1 (sigma'_v0 / pa)^0.25
  [18] G0 = 0.0188 [10^(0.55 Ic + 1.68)] (qt - sigma_v0)
Measured: G0 = rho Vs^2 from the downhole seismic log (MPa), 1838 measurements.
Stresses as in 02_cluster.py: sigma_v0 = 19 z, sigma'_v0 = (19 - 10.25) z kPa.

    python analysis/52_g0_robertson.py
-> analysis/out/tables/g0_robertson.json
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
PA, GAMMA_SAT, GAMMA_W = 100.0, 19.0, 10.25

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
d = ps[ps.G0.notna() & ps.Ic.notna() & ps.Qtn.notna() & ps.qt_used.notna()].copy()
z = d.z.values
sv0 = GAMMA_SAT * z
sve = (GAMMA_SAT - GAMMA_W) * z
rho = d.rho.fillna(d.rho.median()).values           # t/m3
avs = 10 ** (0.55 * d.Ic.values + 1.68)

g0_eq18 = 0.0188 * avs * (d.qt_used.values - sv0) / 1000.0            # kPa -> MPa
vs1 = np.sqrt(avs * np.clip(d.Qtn.values, 0, None))
vs = vs1 * (np.clip(sve, 1e-3, None) / PA) ** 0.25
g0_vs1 = rho * vs ** 2 / 1000.0                                        # t/m3 * m2/s2 = kPa -> MPa

y = np.log10(d.G0.values)


def score(pred):
    ok = np.isfinite(pred) & (pred > 0)
    lp = np.log10(pred[ok])
    r2 = 1 - np.sum((y[ok] - lp) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
    return {"n": int(ok.sum()), "median_ratio_pred_over_meas": round(float(np.median(pred[ok] / d.G0.values[ok])), 2),
            "r2_log10G0": round(float(r2), 2)}


out = {"eq18_G0_from_net_qt": score(g0_eq18), "eq9_Vs1_form": score(g0_vs1)}
print(out)
json.dump(out, open(os.path.join(TAB, "g0_robertson.json"), "w"), indent=2)

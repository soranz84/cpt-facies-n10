"""Figures for the soil-mechanics analysis: fig09 (full correlation matrix),
fig12 (friction angle), fig13 (stiffness), fig14 (permeability & state)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import style
from style import ACCENT, FACIES_COLORS, INK, MUTED

style.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(ROOT, "analysis", "figs")

mc = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
fits = json.load(open(os.path.join(TAB, "mech_fits.json")))
K = 6


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------- 9. full correlation matrix
def fig_corr_all():
    corr = pd.read_csv(os.path.join(TAB, "lab_correlations_all.csv"))
    order = ["fines", "silt", "clay", "sand", "gravel", "D10", "D60", "Cu", "w",
             "rho_d", "k_m_s", "LL", "PI", "CaCO3_CO2", "LOI",
             "phi_all", "c_sb", "su_tx", "E50_tx", "tau_dss", "OCR", "Cc", "k_oed"]
    names = {"fines": "fines", "silt": "silt", "clay": "clay", "sand": "sand",
             "gravel": "gravel", "D10": "$D_{10}$", "D60": "$D_{60}$", "Cu": "$C_u$",
             "w": "w", "rho_d": "$\\rho_d$", "k_m_s": "k (lab)", "LL": "$w_L$",
             "PI": "$I_P$", "CaCO3_CO2": "CaCO$_3$", "LOI": "LOI",
             "phi_all": "$\\varphi'$", "c_sb": "$c'$", "su_tx": "$s_u$",
             "E50_tx": "$E_{50}$", "tau_dss": "$\\tau_{DSS}$", "OCR": "OCR",
             "Cc": "$C_c$", "k_oed": "$k_{oed}$"}
    cpt = ["Qtn", "Ic", "Fr", "Bq"]
    M = np.full((len(cpt), len(order)), np.nan)
    for i, c in enumerate(cpt):
        for j, l in enumerate(order):
            q = corr[(corr.cpt == c) & (corr.lab == l)]
            if len(q) and q.iloc[0].n >= 12:
                M[i, j] = q.iloc[0].spearman
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f1f5f9")
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -0.85, 0.85), aspect="auto")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[l] for l in order], fontsize=6.2, rotation=45,
                       ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(cpt)))
    ax.set_yticklabels(["$Q_{tn}$", "$I_c$", "$F_r$", "$B_q$"], fontsize=8)
    for i in range(len(cpt)):
        for j in range(len(order)):
            if np.isfinite(M[i, j]):
                v = M[i, j]
                ax.text(j, i, f"{v:+.2f}".replace("+0.", ".").replace("-0.", "\u2013."),
                        ha="center", va="center", fontsize=5.4,
                        color="white" if abs(v) > 0.5 else INK)
    ax.axvline(14.5, color=INK, lw=0.8)
    ax.annotate("classification", (7.0, -0.78), ha="center", fontsize=6.6, color=MUTED)
    ax.annotate("soil mechanics", (19.2, -0.78), ha="center", fontsize=6.6, color=MUTED)
    ax.set_ylim(3.5, -1.15)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("Spearman $\\rho$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("CPT vs laboratory — rank correlation (classification and mechanics)")
    style.caption(ax, "grey = fewer than 12 paired samples", loc="lower right")
    save(fig, "fig09_corr")


# ----------------------------------------------------- 12. friction angle
def fig_phi():
    d = mc[mc.phi_all.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15),
                             gridspec_kw=dict(wspace=0.26, width_ratios=[1.15, 1]))
    ax = axes[0]
    for lab, col, mk, c in [("shear box (reconstituted)", "phi_sb", "o", "#1d4ed8"),
                            ("triaxial drained (CID)", "phi_tx", "^", "#0d9488")]:
        v = d[d[col].notna()]
        ax.scatter(v.Qtn, v[col], s=16, marker=mk, facecolor=c, alpha=0.55,
                   edgecolor="white", linewidth=0.3, label=f"{lab}, n={len(v)}")
    f = fits["phi_vs_logQtn"]
    q = np.logspace(np.log10(15), np.log10(500), 100)
    ax.plot(q, f["intercept"] + f["slope"] * np.log10(q), "--", color=INK, lw=1.1)
    ax.annotate("$\\varphi' = %.1f %+.1f\\log_{10}Q_{tn}$\n$R^2=%.2f$, n=%d"
                % (f["intercept"], f["slope"], f["r2"], f["n"]),
                (0.03, 0.96), xycoords="axes fraction", va="top", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("$Q_{tn}$ [–]")
    ax.set_ylabel("friction angle $\\varphi'$ [°]")
    ax.set_xlim(12, 600); ax.set_ylim(12, 46)
    ax.legend(loc="lower right", fontsize=6.4)
    ax.set_title("Friction angle from the cone resistance")

    ax2 = axes[1]
    data, pos = [], []
    for f_ in range(1, K + 1):
        v = d[d.facies == f_].phi_all.dropna().values
        if len(v) >= 5:
            data.append(v); pos.append(f_)
    bp = ax2.boxplot(data, positions=pos, widths=0.6, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.1),
                     whiskerprops=dict(color=MUTED, lw=0.7),
                     capprops=dict(color=MUTED, lw=0.7))
    for patch, p in zip(bp["boxes"], pos):
        patch.set_facecolor(FACIES_COLORS[p - 1]); patch.set_edgecolor("white")
    rng = np.random.RandomState(1)
    for p, v in zip(pos, data):
        ax2.scatter(p + rng.normal(0, 0.07, len(v)), v, s=6, color=INK, alpha=0.25,
                    edgecolor="none", zorder=0)
        ax2.annotate("n=%d\n%.0f°" % (len(v), np.median(v)), (p, 44.5), ha="center",
                     fontsize=5.8, color=MUTED)
    ax2.set_xticks(range(1, K + 1))
    ax2.set_xticklabels([f"F{i}" for i in range(1, K + 1)])
    ax2.set_ylim(12, 47)
    ax2.set_xlabel("facies (increasing $Q_{tn}$)")
    ax2.set_ylabel("$\\varphi'$ [°]")
    ax2.set_title("Friction angle per facies")
    ax2.grid(axis="x", visible=False)
    save(fig, "fig12_phi")


# ---------------------------------------------------------- 13. stiffness
def fig_stiff():
    d = mc[mc.E50_tx.notna() & mc.Qtn.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05),
                             gridspec_kw=dict(wspace=0.28, width_ratios=[1.1, 1]))
    ax = axes[0]
    sc = ax.scatter(d.Qtn, d.E50_tx, s=24, c=d.E50_over_qt, cmap="viridis",
                    norm=plt.matplotlib.colors.LogNorm(vmin=0.7, vmax=8),
                    edgecolor="white", linewidth=0.4, zorder=3)
    q = np.logspace(np.log10(d.Qtn.min() * 0.8), np.log10(d.Qtn.max() * 1.2), 100)
    for m, ls in [(1.5, ":"), (3.0, "--"), (6.0, "-.")]:
        ax.plot(q, m * q / 10.0, ls, color=MUTED, lw=0.9)
        ax.annotate("$E_{50}/q_t$ = %g" % m, (q[-1], m * q[-1] / 10.0), fontsize=6,
                    color=MUTED, ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$Q_{tn}$ [–]")
    ax.set_ylabel("$E_{50}$ [MPa]")
    ax.set_title("Triaxial stiffness vs cone resistance")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("$E_{50}/q_t$ [–]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    ax2 = axes[1]
    v = d.E50_over_qt.dropna().values
    ax2.axvspan(2, 4, color=ACCENT, alpha=0.08, lw=0)
    ax2.hist(v, bins=np.arange(0, 9, 0.5), color=ACCENT, alpha=0.85,
             edgecolor="white", linewidth=0.6)
    ax2.axvline(np.median(v), color=INK, lw=1.0, ls="--")
    ax2.annotate("median %.1f\nn=%d" % (np.median(v), len(v)), (np.median(v), 1),
                 xytext=(6, 0), textcoords="offset points", fontsize=7, color=INK,
                 va="center")
    ax2.set_xlabel("$E_{50}/q_t$ [–]")
    ax2.set_ylabel("count")
    ax2.set_title("Modulus ratio")
    ax2.set_xlim(0, 8.5)
    ax2.grid(axis="x", visible=False)
    style.caption(ax, "%d triaxial tests matched to the CPT" % len(d))
    save(fig, "fig13_stiff")


# ------------------------------------- 14. permeability and stress history
def fig_state():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05),
                             gridspec_kw=dict(wspace=0.3))
    d = mc[mc.k_oed.notna() & mc.Ic.notna()]
    ax = axes[0]
    ax.scatter(d.Ic, d.k_oed, s=18, c=INK, alpha=0.4, edgecolor="none")
    f = fits["k_vs_Ic"]
    ic = np.linspace(1.3, 3.4, 100)
    ax.plot(ic, 10 ** (f["intercept"] + f["slope"] * ic), "--", color=ACCENT, lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("$I_c$ [–]")
    ax.set_ylabel("$k$ [m/s] (oedometer)")
    ax.set_title("Permeability from $I_c$  ($R^2$=%.2f, n=%d)" % (f["r2"], f["n"]))
    ax.annotate("$\\log_{10}k = %.2f %+.2f\\,I_c$" % (f["intercept"], f["slope"]),
                (0.04, 0.06), xycoords="axes fraction", fontsize=7, color=ACCENT)

    d2 = mc[mc.sig_p.notna() & mc.sv_eff.notna()]
    ax2 = axes[1]
    lim = [50, 9000]
    for r in (1, 2, 4, 8):
        ax2.plot(lim, [r * v for v in lim], ls=":", color=MUTED, lw=0.8)
        ax2.annotate("OCR %d" % r, (lim[1], r * lim[1]), fontsize=6, color=MUTED,
                     ha="right", va="bottom")
    ax2.scatter(d2.sv_eff, d2.sig_p, s=26, c=ACCENT, alpha=0.75, edgecolor="white",
                linewidth=0.4, zorder=3)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlim(*lim); ax2.set_ylim(50, 30000)
    ax2.set_xlabel("in-situ effective stress $\\sigma'_{v0}$ [kPa]")
    ax2.set_ylabel("preconsolidation pressure $\\sigma'_p$ [kPa]")
    ax2.set_title("Oedometer preconsolidation vs in-situ stress")
    style.caption(ax2, "%d undisturbed oedometer tests; dotted: constant OCR" % len(d2),
                  loc="lower right")
    save(fig, "fig14_state")


if __name__ == "__main__":
    fig_corr_all()
    fig_phi()
    fig_stiff()
    fig_state()

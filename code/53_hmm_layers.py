"""Layering of the mechanical-class logs with a hidden Markov model.

The six classes keep the Gaussian distributions of the published mixture (02_cluster.py):
emissions are fixed, only the transition matrix and the start probabilities are learned
(Baum-Welch, forward-backward in log space). The most probable class sequence of every
sounding follows from the Viterbi algorithm. A depth gap > 0.1 m starts a new sequence.
The expected thickness of a layer of class i is dz / (1 - p_ii), with dz = 0.02 m.

    python analysis/53_hmm_layers.py
-> analysis/out/hmm_layers.parquet  (site, z, facies, hmm)
   analysis/out/tables/hmm_transitions.csv, hmm_summary.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DZ, GAP = 0.02, 0.1

feat = pd.read_parquet(os.path.join(OUT, "features.parquet")).sort_values(["site", "z"])
feat = feat.reset_index(drop=True)

# ---- the published mixture, refitted exactly as in 02_cluster.py / 40_figures.py
X = np.column_stack([np.log10(feat.Qtn.values), feat.Fr.values])
sc = StandardScaler().fit(X)
Xs = sc.transform(X)
gm = GaussianMixture(n_components=6, covariance_type="full", n_init=10,
                     random_state=42).fit(Xs)
comp = gm.predict(Xs)
to_fac = pd.crosstab(comp, feat.facies.values).idxmax(axis=1).to_dict()
assert adjusted_rand_score(feat.facies.values, [to_fac[c] for c in comp]) > 0.999
order = [c for c, _ in sorted(to_fac.items(), key=lambda kv: kv[1])]   # state k = class k+1
logB = gm._estimate_log_prob(Xs)[:, order]                             # log N(x | class)

# ---- sequences: one per sounding, split at depth gaps
new = (feat.site != feat.site.shift()) | (feat.z.diff() > GAP)
seq_id = np.cumsum(new.values) - 1
bounds = np.flatnonzero(np.r_[True, np.diff(seq_id) != 0, True])
seqs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
K = 6


def forward_backward(lb, logA, logpi):
    T = len(lb)
    la = np.empty((T, K)); lbeta = np.zeros((T, K))
    la[0] = logpi + lb[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + lb[t]
    for t in range(T - 2, -1, -1):
        lbeta[t] = logsumexp(logA + (lb[t + 1] + lbeta[t + 1])[None, :], axis=1)
    ll = logsumexp(la[-1])
    gamma = np.exp(la + lbeta - ll)
    xi = np.zeros((K, K))
    for t in range(T - 1):
        xi += np.exp(la[t][:, None] + logA + (lb[t + 1] + lbeta[t + 1])[None, :] - ll)
    return ll, gamma, xi


# initial guess: sticky transitions, start = class shares
A = np.full((K, K), 0.02 / (K - 1)); np.fill_diagonal(A, 0.98)
pi = np.bincount(feat.facies.values - 1, minlength=K) / len(feat)
prev = -np.inf
for it in range(200):
    logA, logpi = np.log(A), np.log(pi)
    tot, XI, G0 = 0.0, np.zeros((K, K)), np.zeros(K)
    for a, b in seqs:
        ll, g, xi = forward_backward(logB[a:b], logA, logpi)
        tot += ll; XI += xi; G0 += g[0]
    A = XI / XI.sum(axis=1, keepdims=True)
    pi = np.clip(G0 / G0.sum(), 1e-6, None); pi /= pi.sum()
    if tot - prev < 1e-3 * abs(tot) * 1e-4:
        break
    prev = tot
print(f"Baum-Welch: {it + 1} iterations, log-likelihood {tot:.1f}")


def viterbi(lb, logA, logpi):
    T = len(lb)
    d = logpi + lb[0]; bp = np.zeros((T, K), int)
    for t in range(1, T):
        m = d[:, None] + logA
        bp[t] = np.argmax(m, axis=0)
        d = m[bp[t], np.arange(K)] + lb[t]
    path = np.empty(T, int); path[-1] = np.argmax(d)
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path


logA, logpi = np.log(A), np.log(pi)
hmm = np.empty(len(feat), int)
for a, b in seqs:
    hmm[a:b] = viterbi(logB[a:b], logA, logpi) + 1
feat["hmm"] = hmm

# ---- summary
layers = []
for a, b in seqs:
    h = hmm[a:b]; z = feat.z.values[a:b]
    cut = np.flatnonzero(np.r_[True, np.diff(h) != 0, True])
    for i in range(len(cut) - 1):
        layers.append((h[cut[i]], z[cut[i + 1] - 1] - z[cut[i]] + DZ))
L = pd.DataFrame(layers, columns=["cls", "thk"])
raw_runs = []
for a, b in seqs:
    f = feat.facies.values[a:b]
    cut = np.flatnonzero(np.r_[True, np.diff(f) != 0, True])
    raw_runs += list(np.diff(cut) * DZ)
summary = {
    "n_sequences": len(seqs), "iterations": it + 1,
    "agreement_with_gmm_labels": round(float((feat.hmm == feat.facies).mean()), 3),
    "expected_thickness_m": {f"MC{k + 1}": round(DZ / (1 - A[k, k]), 2) for k in range(K)},
    "median_layer_thickness_m": {f"MC{k}": round(float(L.thk[L.cls == k].median()), 2)
                                 for k in range(1, K + 1)},
    "n_layers": int(len(L)), "n_raw_runs": int(len(raw_runs)),
    "median_raw_run_m": round(float(np.median(raw_runs)), 2),
    "median_layer_m": round(float(L.thk.median()), 2),
    "class_share_gmm": {f"MC{k}": round(float((feat.facies == k).mean()), 3) for k in range(1, 7)},
    "class_share_hmm": {f"MC{k}": round(float((feat.hmm == k).mean()), 3) for k in range(1, 7)},
}
print(json.dumps(summary, indent=1))
pd.DataFrame(A, index=[f"MC{k}" for k in range(1, 7)],
             columns=[f"MC{k}" for k in range(1, 7)]).round(4).to_csv(
    os.path.join(TAB, "hmm_transitions.csv"))
json.dump(summary, open(os.path.join(TAB, "hmm_summary.json"), "w"), indent=2)
feat[["site", "z", "facies", "hmm"]].to_parquet(os.path.join(OUT, "hmm_layers.parquet"))

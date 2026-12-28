"""Mortality file: slope of Z on x0 = (1-2p) Q / (2 sqrt S), pooled over cohort counts, with a jackknife over chromosomes.

Z and x0 are centred within cells of (cohort count K, minor allele frequency bin) before pooling.
S = 2p(1-p) D / k^2 as in pd_q2.py. Usage: python3 pd_jack.py summary_stats.zip
"""
import itertools
import sys
import zipfile
from math import sqrt

import numpy as np

from pd_sets import SETS, q_from_p

EDGES = [0.02, 0.05, 0.08, 0.12, 0.17, 0.23, 0.3, 0.4]
label, name, cohorts = SETS[1]
sub = {}
for k in range(1, len(cohorts) + 1):
    for c in itertools.combinations(cohorts, k):
        sub.setdefault(sum(n for n, _ in c), []).append((k, sum(d for _, d in c)))
cols = {}
with zipfile.ZipFile(sys.argv[1]) as z, z.open(name) as f:
    head = f.readline().decode().split()
    i_m, i_f, i_b, i_s, i_n, i_h = (head.index(k) for k in ("MarkerName", "freq", "beta", "SE", "TotalSampleSize", "HetPVal"))
    for line in f:
        t = line.split()
        p, se = float(t[i_f]), float(t[i_s])
        v = float(t[i_b]) / se
        if p > 0.5:
            p, v = 1 - p, -v
        n = int(t[i_n])
        hits = sub.get(n)
        if p <= 0 or not hits or len(hits) != 1 or hits[0][0] < 2:
            continue
        c = cols.setdefault(n, ([], [], [], [], []))
        c[0].append(v)
        c[1].append(p)
        c[2].append(se)
        c[3].append(float(t[i_h]))
        c[4].append(int(t[i_m].split(b":")[0]))
V, X, P, C, G = [], [], [], [], []
for n, col in cols.items():
    v, p, se, hp = (np.array(a) for a in col[:4])
    chrom = np.array(col[4])
    K, D = sub[n][0]
    common = p >= 0.05
    if common.sum() < 500:
        continue
    kk = np.median(se[common] * np.sqrt(2 * p[common] * (1 - p[common]) * D))
    S = 2 * p * (1 - p) * D / kk ** 2
    V.append(v)
    X.append((1 - 2 * p) * q_from_p(hp, K - 1) / (2 * np.sqrt(S)))
    P.append(p)
    C.append(chrom)
    G.append(K * 10 + np.digitize(p, EDGES))
V, X, P, C, G = (np.concatenate(a) for a in (V, X, P, C, G))
chroms = sorted(set(C.tolist()))
for tag, m in (("all markers", np.ones(len(V), bool)), ("maf>=0.05", P >= 0.05)):
    v, x, g, ch = V[m], X[m], G[m], C[m]
    key = g * 100 + ch
    size = key.max() + 1
    sums = [np.bincount(key, weights=w, minlength=size) for w in (np.ones(len(v)), x, v, x * v, x * x)]
    sums = [a.reshape(-1, 1) if False else np.pad(a, (0, (100 - size % 100) % 100)).reshape(-1, 100) for a in sums]

    def fit(drop):
        keep = [c for c in chroms if c != drop]
        cnt, sx, sv, sxv, sxx = (a[:, keep].sum(1) for a in sums)
        ok = cnt > 1
        cxv = (sxv[ok] - sx[ok] * sv[ok] / cnt[ok]).sum()
        cxx = (sxx[ok] - sx[ok] ** 2 / cnt[ok]).sum()
        n = cnt[ok].sum()
        return cxv / cxx, sv[ok].sum() / n, sx[ok].sum() / n

    est = np.array(fit(None))
    loo = np.array([fit(c) for c in chroms])
    J = len(chroms)
    se = np.sqrt((J - 1) / J * ((loo - loo.mean(0)) ** 2).sum(0))
    dif = loo[:, 1] - loo[:, 2]
    print(f"{label} {tag} n={len(v)} chromosomes={J} slope_within {est[0]:.3f} (se {se[0]:.3f}) meanZ {est[1]:+.4f} (se {se[1]:.4f}) "
          f"meanx0 {est[2]:+.4f} meanZ-meanx0 {est[1] - est[2]:+.4f} (se {sqrt((J - 1) / J * ((dif - dif.mean()) ** 2).sum()):.4f})", flush=True)

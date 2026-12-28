"""Mean Z against x0 = (1 - 2p) * Q / (2 * sqrt(S)) with S not taken from the marker's own standard error.

S = 2p(1-p) D / k^2, D = events in the cohorts that carry the marker, k = the median of SE * sqrt(2p(1-p) D)
over markers with minor allele frequency at least 0.05 carried by the same cohorts. First-order law under no
association: E[Z | Q] = constant + x0, so the slope on x0 is 1.
Markers whose total sample size fits more than one set of cohorts are left out.
Usage: python3 pd_q2.py summary_stats.zip
"""
import itertools
import sys
import zipfile
from math import erfc, exp, lgamma, log, sqrt

import numpy as np

# (sample size, events) per cohort, Table 1 of doi 10.1038/s41531-024-00729-8
MOTOR = [(1641, 395), (731, 119), (351, 69), (369, 76), (239, 94)]
MORT = [(1779, 133), (762, 128), (285, 285), (970, 370), (820, 294), (180, 121), (89, 74), (337, 67), (189, 189), (333, 185)]
SETS = [("motor", "summary_stats/HY3GWAS_summaryStats.txt", MOTOR),
        ("mortality", "summary_stats/mortalityGWAS_summaryStats.txt", MORT)]


def chi2_sf(x, df):
    h = x / 2
    out, k = (erfc(sqrt(h)), 0.5) if df % 2 else (exp(-h), 1.0)
    while k < df / 2 - 1e-9:
        out += exp(k * log(h) - h - lgamma(k + 1))
        k += 1
    return out


def q_from_p(p, df):
    q = np.concatenate([np.linspace(1e-8, 1, 2000), np.linspace(1, 120, 6000)[1:]])
    sf = np.array([chi2_sf(v, df) for v in q])
    keep = sf > 0
    return np.interp(-np.log(np.maximum(p, 1e-300)), -np.log(sf[keep]), q[keep])


with zipfile.ZipFile(sys.argv[1]) as z:
    for label, name, cohorts in SETS:
        sub = {}
        for k in range(1, len(cohorts) + 1):
            for c in itertools.combinations(cohorts, k):
                sub.setdefault(sum(n for n, _ in c), []).append((k, sum(d for _, d in c)))
        cols = {}
        with z.open(name) as f:
            head = f.readline().decode().split()
            i_f, i_b, i_s, i_n, i_h = (head.index(k) for k in ("freq", "beta", "SE", "TotalSampleSize", "HetPVal"))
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
                c = cols.setdefault(n, ([], [], [], []))
                c[0].append(v)
                c[1].append(p)
                c[2].append(se)
                c[3].append(float(t[i_h]))
        by_k = {}
        for n, col in cols.items():
            v, p, se, hp = (np.array(a) for a in col)
            K, D = sub[n][0]
            common = p >= 0.05
            if common.sum() < 500:
                continue
            kk = np.median(se[common] * np.sqrt(2 * p[common] * (1 - p[common]) * D))
            S = 2 * p * (1 - p) * D / kk ** 2
            Q = q_from_p(hp, K - 1)
            x0 = (1 - 2 * p) * Q / (2 * np.sqrt(S))
            by_k.setdefault(K, []).append((v, x0, Q, p, np.full(len(v), kk)))
        for K in sorted(by_k):
            v, x0, Q, p, kk = (np.concatenate(a) for a in zip(*by_k[K]))
            for tag, m in (("all", np.ones(len(v), bool)), ("maf>=0.05", p >= 0.05)):
                vv, xx, qv = v[m], x0[m], Q[m]
                # slope from the spread of Q at fixed frequency: compare Z and x0 after removing the MAF-bin means
                b = np.digitize(p[m], [0.02, 0.05, 0.08, 0.12, 0.17, 0.23, 0.3, 0.4])
                cnt = np.bincount(b)
                vc = vv - (np.bincount(b, vv) / np.maximum(cnt, 1))[b]
                xc = xx - (np.bincount(b, xx) / np.maximum(cnt, 1))[b]
                cut = np.quantile(qv, [0, 0.25, 0.5, 0.75, 0.9, 1])
                bins = []
                for lo, hi in zip(cut[:-1], cut[1:]):
                    s = (qv >= lo) & (qv <= hi if hi == cut[-1] else qv < hi)
                    bins.append(f"{qv[s].mean():.2f}:{vv[s].mean():+.3f}/{xx[s].mean():+.3f}")
                print(f"{label} K={K} {tag} n={m.sum()} k={np.median(kk):.3f} meanZ {vv.mean():+.4f} meanx0 {xx.mean():+.4f} "
                      f"slope_all {np.cov(vv, xx)[0, 1] / xx.var(ddof=1):.3f} slope_within_maf {np.dot(vc, xc) / np.dot(xc, xc):.3f}", flush=True)
                print("   meanQ:meanZ/meanx0  " + "  ".join(bins), flush=True)

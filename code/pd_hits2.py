"""Genome-wide markers (P < 5e-8) re-read with the two first-order corrections.

mean:      Z - (1 - 2p) * (K - 1) * SE / 2          (average shift for K cohorts)
per marker: Z - (1 - 2p) * Q * SE / 2                (approximates the stratified score test)
Q from the heterogeneity p-value, K from the total sample size (cohort sizes, Table 1 of the study).
Usage: python3 pd_hits2.py summary_stats.zip
"""
import itertools
import sys
import zipfile
from math import erfc, sqrt

from pd_sets import SETS, q_from_p

with zipfile.ZipFile(sys.argv[1]) as z:
    for label, name, cohorts in SETS:
        sub = {}
        for k in range(1, len(cohorts) + 1):
            for c in itertools.combinations(cohorts, k):
                sub.setdefault(sum(n for n, _ in c), set()).add(k)
        with z.open(name) as f:
            head = f.readline().decode().split()
            idx = [head.index(k) for k in ("MarkerName", "freq", "beta", "SE", "pvalue", "TotalSampleSize", "HetPVal")]
            for line in f:
                t = line.decode().split()
                mk, p, b, se, pv, n, hp = (t[i] for i in idx)
                if float(pv) >= 5e-8:
                    continue
                p, se, v = float(p), float(se), float(b) / float(se)
                if p > 0.5:
                    p, v = 1 - p, -v
                ks = sub.get(int(n), set())
                if len(ks) != 1:
                    print(label, mk, "cohort count not determined", n)
                    continue
                K = next(iter(ks))
                Q = float(q_from_p(float(hp), K - 1)) if K > 1 else 0.0
                r = 1 - 2 * p
                z1, z2 = v - r * (K - 1) * se / 2, v - r * Q * se / 2
                print(f"{label} {mk} maf {p:.4f} K {K} Q {Q:.2f} SE {se:.4f} Z {v:+.3f} P {erfc(abs(v) / sqrt(2)):.1e} "
                      f"| mean-corrected {z1:+.3f} P {erfc(abs(z1) / sqrt(2)):.1e} | Q-corrected {z2:+.3f} P {erfc(abs(z2) / sqrt(2)):.1e}")

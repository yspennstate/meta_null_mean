"""Marker-by-marker test of  E[Z] = (K-1)(1-2p) / (2 sqrt(2p(1-p) D))  on the public PD tables.

K cohorts, D events in total, p the minor allele frequency; Z oriented to the minor allele.
No fitted quantity: K and D come from the study (mortality 10 and 1846, motor 5 and 753).
Usage: python3 pd_formula.py summary_stats.zip
"""
import math
import sys
import zipfile

SETS = [("motor", "summary_stats/HY3GWAS_summaryStats.txt", b"3331", 5, 753),
        ("mortality", "summary_stats/mortalityGWAS_summaryStats.txt", b"5744", 10, 1846)]
EDGE = [0.0, 0.015, 0.02, 0.03, 0.045, 0.065, 0.095, 0.14, 0.21, 0.30, 0.40, 0.5001]

with zipfile.ZipFile(sys.argv[1]) as z:
    for label, name, full, K, D in SETS:
        rows = [[0, 0.0, 0.0, 0.0] for _ in EDGE[:-1]]
        with z.open(name) as f:
            head = f.readline().decode().split()
            i_f, i_b, i_s, i_n = (head.index(k) for k in ("freq", "beta", "SE", "TotalSampleSize"))
            for line in f:
                t = line.split()
                if t[i_n] != full:
                    continue
                p, v = float(t[i_f]), float(t[i_b]) / float(t[i_s])
                if p > 0.5:
                    p, v = 1 - p, -v
                if p <= 0:
                    continue
                k = 0
                while p >= EDGE[k + 1]:
                    k += 1
                r = rows[k]
                r[0] += 1
                r[1] += v
                r[2] += (K - 1) * (1 - 2 * p) / (2 * math.sqrt(2 * p * (1 - p) * D))
                r[3] += p
        n = sum(r[0] for r in rows)
        obs = sum(r[1] for r in rows) / n
        pred = sum(r[2] for r in rows) / n
        print(f"{label}: K={K} D={D} markers {n}, observed mean Z {obs:+.4f}, formula {pred:+.4f}")
        mse0 = sum(r[0] * (r[1] / r[0] - obs) ** 2 for r in rows if r[0]) / n
        mse1 = sum(r[0] * (r[1] / r[0] - r[2] / r[0]) ** 2 for r in rows if r[0]) / n
        for r in rows:
            if r[0]:
                print(f"   mean p {r[3] / r[0]:.4f}: markers {r[0]:8d} observed {r[1] / r[0]:+.3f} formula {r[2] / r[0]:+.3f}")
        print(f"   squared error against the best constant falls {100 * (1 - mse1 / mse0):.1f} pct")
        sys.stdout.flush()

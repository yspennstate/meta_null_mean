"""Check the reconstruction of K: I^2 = max(0, 1 - (K-1)/Q) from the recovered Q against the reported HetISq.

Usage: python3 pd_i2.py summary_stats.zip
"""
import itertools
import sys
import zipfile

import numpy as np

from pd_sets import SETS, q_from_p

with zipfile.ZipFile(sys.argv[1]) as z:
    for label, name, cohorts in SETS:
        sub = {}
        for k in range(1, len(cohorts) + 1):
            for c in itertools.combinations(cohorts, k):
                sub.setdefault(sum(n for n, _ in c), set()).add(k)
        cols = {}
        with z.open(name) as f:
            head = f.readline().decode().split()
            i_n, i_h, i_i = (head.index(k) for k in ("TotalSampleSize", "HetPVal", "HetISq"))
            for line in f:
                t = line.split()
                ks = sub.get(int(t[i_n]), set())
                if len(ks) == 1 and next(iter(ks)) > 1:
                    c = cols.setdefault(next(iter(ks)), ([], []))
                    c[0].append(float(t[i_h]))
                    c[1].append(float(t[i_i]))
        for K in sorted(cols):
            hp, i2 = (np.array(a) for a in cols[K])
            Q = q_from_p(hp, K - 1)
            mine = 100 * np.maximum(0, 1 - (K - 1) / np.maximum(Q, 1e-9))
            err = np.abs(mine - i2)
            print(f"{label} K={K} markers {len(hp)} within 0.5 of reported I2: {np.mean(err <= 0.5):.5f} "
                  f"within 2: {np.mean(err <= 2):.5f} median error {np.median(err):.3f}", flush=True)

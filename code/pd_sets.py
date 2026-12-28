"""Cohort sizes and events (Table 1 of the study) and Q from a heterogeneity p-value."""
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

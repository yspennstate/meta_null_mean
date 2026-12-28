"""Mean of the stratified Cox score Z under no association, many replicates, ten groups of 600.

First-order prediction: r * gamma / (2 * sqrt(S)), r = 1 - 2p, S = 2p(1-p) * events.
"""
import numpy as np

exec(open(__file__.replace("sim_score.py", "ivw_check.py"), encoding="utf-8").read().split('if sys.argv[1] ==')[0])

p, K, n, R = 0.1, 10, 600, 200000
for frac, seed in ((0.25, 52), (0.6, 53), (0.9, 54)):
    c = censor_bound(frac)
    u = np.linspace(0, c, 2000001)
    w = np.exp(-u) * (1 - u / c)
    gam = float((u * w).sum() / w.sum())
    S = K * n * frac * 2 * p * (1 - p)
    print(f"SCORE event fraction {frac} gamma {gam:.4f}: predicted mean {(1 - 2 * p) * gam / (2 * np.sqrt(S)):+.4f}", flush=True)
    rng = np.random.default_rng(seed)
    z, ev, info = [], 0.0, 0.0
    for start in range(0, R, 250):
        data = [draw(rng, 250, n, c, p) for _ in range(K)]
        U = np.zeros(250); I = np.zeros(250)
        for x, e in data:
            uu, ii = score_info(x, e, np.zeros(250))
            U += uu
            I += ii
            ev += float(e.sum())
        info += float(I.sum())
        z.append(U / np.sqrt(I))
    z = np.concatenate(z)
    print(f"   measured mean {z.mean():+.4f} ({z.std() / np.sqrt(len(z)):.4f}) sd {z.std():.4f}; "
          f"events per replicate {ev / R:.1f} (model {K * n * frac:.0f}), information {info / R:.1f} (model {S:.1f})", flush=True)

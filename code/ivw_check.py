"""Null simulations for  E[Z_ivw] ~ sum_i r_i (1 - w_i) / (2 sqrt(S)).

I_i information of group i at zero effect, r_i = I_i'(0)/I_i(0), w_i = I_i/S, S = sum I_i.
Cox, rare events limit per group: I_i = D_i 2p(1-p), r_i = 1-2p.
Logistic with intercept:          I_i = n_i f(1-f) 2p(1-p), r_i = (1-2f)(1-2p).
No genetic effect is ever simulated. Usage: python3 ivw_check.py cox|logistic
"""
import sys
import numpy as np


def censor_bound(frac):
    lo, hi = 1e-6, 50.0
    for _ in range(100):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if 1 - (1 - np.exp(-c)) / c < frac else (lo, c)
    return c


def mse(v):
    return float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))


def tails(v, z=2.5758293):
    return int((v > z).sum()), int((v < -z).sum())


def report(name, pred, pred_fixed, zs, ref):
    print(name)
    print(f"   formula for inverse variance {pred:+.4f}; for fixed null weights {pred_fixed:+.4f}; for score, size-weighted Wald Z and pooled fit +0.0000")
    for k, v in zs.items():
        m, s = mse(v)
        d, sd = mse(v - ref)
        up, dn = tails(v)
        print(f"   {k:22s} mean {m:+.4f} ({s:.4f})  minus score {d:+.4f} ({sd:.4f})  hits +{up} -{dn}", flush=True)


# ---------------- Cox ----------------
def draw(rng, m, n, c, p):
    t = rng.exponential(size=(m, n))
    cens = rng.uniform(0, c, size=(m, n))
    obs, ev = np.minimum(t, cens), t < cens
    order = np.argsort(obs, axis=1)
    x = rng.binomial(2, p, size=(m, n)).astype(np.float64)
    return x, np.take_along_axis(ev, order, axis=1)


def rc(a):
    return np.cumsum(a[:, ::-1], axis=1)[:, ::-1]


def score_info(x, ev, b):
    w = np.exp(b[:, None] * x)
    s0 = rc(w)
    mean = rc(w * x) / s0
    return ((x - mean) * ev).sum(1), ((rc(w * x * x) / s0 - mean * mean) * ev).sum(1)


def newton(data, iters=9):
    m = data[0][0].shape[0]
    b = np.zeros(m)
    for it in range(iters + 1):
        U, I = np.zeros(m), np.zeros(m)
        for x, ev in data:
            u, i = score_info(x, ev, b)
            U += u
            I += i
        if it == 0:
            U0, I0 = U.copy(), I.copy()
        if it == iters:
            break
        b = np.clip(b + np.clip(np.where(I > 0, U / np.maximum(I, 1e-12), 0.0), -1, 1), -8, 8)
    return b, I, U, U0, I0


def cox(name, sizes, frac, p, reps, seed, chunk=250):
    rng = np.random.default_rng(seed)
    c = censor_bound(frac)
    out = {k: [] for k in ("inverse variance", "fixed null weights", "size weighted Wald Z", "pooled stratified Wald", "stratified score")}
    D = np.array(sizes) * frac
    for start in range(0, reps, chunk):
        m = min(chunk, reps - start)
        data = [draw(rng, m, n, c, p) for n in sizes]
        num = np.zeros(m); den = np.zeros(m); fnum = np.zeros(m); fden = np.zeros(m); zz = np.zeros(m); ww = np.zeros(m)
        for k, d in enumerate(data):
            b, I, U, _, I0 = newton([d])
            ok = (I > 1e-8) & (np.abs(b) < 7.9) & (np.abs(U) < 1e-5)
            num += np.where(ok, I * b, 0.0); den += np.where(ok, I, 0.0)
            fw = D[k] * 2 * p * (1 - p)
            fnum += np.where(ok, fw * b, 0.0); fden += np.where(ok, fw, 0.0)
            zz += np.where(ok, np.sqrt(D[k]) * b * np.sqrt(np.maximum(I, 0)), 0.0); ww += np.where(ok, D[k], 0.0)
        out["inverse variance"].append(num / np.sqrt(den))
        out["fixed null weights"].append(fnum / np.sqrt(fden))
        out["size weighted Wald Z"].append(zz / np.sqrt(ww))
        b, I, _, U0, I0 = newton(data)
        out["pooled stratified Wald"].append(b * np.sqrt(I))
        out["stratified score"].append(U0 / np.sqrt(I0))
    zs = {k: np.concatenate(v) for k, v in out.items()}
    S = D.sum() * 2 * p * (1 - p)
    r, K = 1 - 2 * p, len(sizes)
    report(f"COX {name}: groups {K}, events {D.sum():.0f}, frequency {p}, replicates {reps}",
           r * (K - 1) / (2 * np.sqrt(S)), -r * K / (2 * np.sqrt(S)), zs, zs["stratified score"])


# ---------------- logistic ----------------
def logistic_fit(n, y, iters=30):
    """n, y: (reps, 3) totals and cases by genotype 0,1,2. Returns slope, efficient information, ok."""
    g = np.array([0.0, 1.0, 2.0])
    tot, cas = n.sum(1), y.sum(1)
    a = np.log(np.maximum(cas, 0.5) / np.maximum(tot - cas, 0.5))
    b = np.zeros(len(tot))
    for it in range(iters + 1):
        eta = a[:, None] + b[:, None] * g
        mu = 1 / (1 + np.exp(-eta))
        res, v = y - n * mu, n * mu * (1 - mu)
        Ua, Ub = res.sum(1), (res * g).sum(1)
        Haa, Hab, Hbb = v.sum(1), (v * g).sum(1), (v * g * g).sum(1)
        det = Haa * Hbb - Hab ** 2
        if it == iters:
            break
        safe = np.where(det > 1e-10, det, np.inf)
        a = a + np.clip((Hbb * Ua - Hab * Ub) / safe, -1, 1)
        b = np.clip(b + np.clip((Haa * Ub - Hab * Ua) / safe, -1, 1), -9, 9)
    info = np.where(det > 1e-10, det / np.maximum(Haa, 1e-12), 0.0)
    ok = (info > 1e-8) & (np.abs(b) < 8.9) & (np.abs(Ua) + np.abs(Ub) < 1e-5)
    return b, info, ok


def logistic(name, sizes, f, p, reps, seed):
    rng = np.random.default_rng(seed)
    pg = [(1 - p) ** 2, 2 * p * (1 - p), p * p]
    num = np.zeros(reps); den = np.zeros(reps); fnum = np.zeros(reps); fden = np.zeros(reps)
    zz = np.zeros(reps); ww = np.zeros(reps); U0 = np.zeros(reps); V0 = np.zeros(reps)
    for size in sizes:
        n = rng.multinomial(size, pg, size=reps).astype(float)
        y = rng.binomial(n.astype(int), f).astype(float)
        b, info, ok = logistic_fit(n, y)
        num += np.where(ok, info * b, 0); den += np.where(ok, info, 0)
        fw = size * f * (1 - f) * 2 * p * (1 - p)
        fnum += np.where(ok, fw * b, 0); fden += np.where(ok, fw, 0)
        zz += np.where(ok, np.sqrt(size) * b * np.sqrt(info), 0); ww += np.where(ok, size, 0)
        g = np.array([0.0, 1.0, 2.0])
        phat = y.sum(1) / size
        xbar = (n * g).sum(1) / size
        U0 += (y * g).sum(1) - phat * (n * g).sum(1)
        V0 += phat * (1 - phat) * ((n * g * g).sum(1) - size * xbar ** 2)
    zs = {"inverse variance": num / np.sqrt(den), "fixed null weights": fnum / np.sqrt(fden),
          "size weighted Wald Z": zz / np.sqrt(ww), "stratified score": U0 / np.sqrt(V0)}
    K = len(sizes)
    S = sum(sizes) * f * (1 - f) * 2 * p * (1 - p)
    r = (1 - 2 * f) * (1 - 2 * p)
    report(f"LOGISTIC {name}: groups {K}, size {sum(sizes)}, case fraction {f}, frequency {p}, replicates {reps}",
           r * (K - 1) / (2 * np.sqrt(S)), -r * K / (2 * np.sqrt(S)), zs, zs["stratified score"])


if sys.argv[1] == "logistic":
    R = 400000
    logistic("half cases", [2000] * 5, 0.5, 0.05, R, 1)
    logistic("one in five", [2000] * 5, 0.2, 0.05, R, 2)
    logistic("one in twenty", [4000] * 5, 0.05, 0.05, R, 3)
    logistic("mostly cases", [2000] * 5, 0.8, 0.05, R, 4)
    logistic("ten groups", [2000] * 10, 0.1, 0.05, R, 5)
    logistic("one group", [10000], 0.1, 0.05, R, 6)
elif sys.argv[1] == "pathwise":
    # Replicate by replicate: Z(inverse variance) - Z(score) against (1 - 2p) * Q * SE / 2, Q = Cochran's statistic.
    for label, sizes, frac, p, reps, seed in (("five groups of 600", [600] * 5, 0.25, 0.1, 8000, 31),
                                              ("ten groups of 600", [600] * 10, 0.25, 0.1, 8000, 32),
                                              ("five groups of 2400", [2400] * 5, 0.25, 0.1, 8000, 33),
                                              ("five groups of 600, rare allele", [600] * 5, 0.25, 0.02, 8000, 34)):
        rng = np.random.default_rng(seed)
        c = censor_bound(frac)
        D, P, KS = [], [], []
        for start in range(0, reps, 250):
            m = min(250, reps - start)
            data = [draw(rng, m, n, c, p) for n in sizes]
            num = np.zeros(m); den = np.zeros(m); sq = np.zeros(m); used = np.zeros(m)
            for d in data:
                b, I, U, _, I0 = newton([d])
                ok = (I > 1e-8) & (np.abs(b) < 7.9) & (np.abs(U) < 1e-5)
                num += np.where(ok, I * b, 0.0); den += np.where(ok, I, 0.0); sq += np.where(ok, I * b * b, 0.0)
                used += ok
            Q = sq - num ** 2 / den
            _, _, _, U0, I0 = newton(data)
            D.append(num / np.sqrt(den) - U0 / np.sqrt(I0))
            P.append((1 - 2 * p) * Q / (2 * np.sqrt(den)))
            KS.append(used)
        D, P = np.concatenate(D), np.concatenate(P)
        res = D - P
        print(f"PATHWISE {label}, frequency {p}: mean difference {D.mean():+.4f} (predictor {P.mean():+.4f}); "
              f"rms difference {np.sqrt((D ** 2).mean()):.4f}, rms after subtracting predictor {np.sqrt((res ** 2).mean()):.4f}; "
              f"correlation {np.corrcoef(D, P)[0, 1]:.4f}; slope {np.cov(D, P)[0, 1] / P.var(ddof=1):.3f}", flush=True)
elif sys.argv[1] == "cond":
    # Conditional means given Cochran's Q, with S known. First-order law under no effect:
    # E[Z score | Q] = r * gamma / (2 sqrt S), E[Z inverse variance | Q] = r * (gamma + Q) / (2 sqrt S), gamma = 0 for logistic.
    import json
    store = {}

    def show(label, key, zi, zs, Q, S, r, gam):
        u = r / (2 * np.sqrt(S))
        edges = np.quantile(Q, np.linspace(0, 1, 11))
        which = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, 9)
        rows = []
        print(f"{label}: replicates {len(Q)}, mean Q {Q.mean():.3f}; predicted score mean {u * gam:+.4f} in every bin", flush=True)
        for j in range(10):
            m = which == j
            row = [float(Q[m].mean()), float(zs[m].mean()), float(zs[m].std() / np.sqrt(m.sum())), float(zi[m].mean()),
                   float(zi[m].std() / np.sqrt(m.sum())), float(u * gam), float(u * (gam + Q[m].mean()))]
            rows.append(row)
            print(f"   Q {row[0]:7.3f}  score {row[1]:+.4f} ({row[2]:.4f}) predicted {row[5]:+.4f}   "
                  f"inverse variance {row[3]:+.4f} ({row[4]:.4f}) predicted {row[6]:+.4f}", flush=True)
        x = u * Q
        for name, z, target in (("score", zs, 0), ("inverse variance", zi, 1)):
            sl = np.cov(z, x)[0, 1] / x.var(ddof=1)
            print(f"   slope of {name} on r*Q/(2 sqrt S): {sl:+.3f} ({z.std() / (x.std() * np.sqrt(len(z))):.3f}), predicted {target}", flush=True)
        store[key] = {"label": label, "u": float(u), "gamma": float(gam), "rows": rows}
        json.dump(store, open("sim_cond.json", "w"))

    rng = np.random.default_rng(41)
    f, p, n, K, R = 0.1, 0.1, 2000, 5, 1000000
    pg = [(1 - p) ** 2, 2 * p * (1 - p), p * p]
    g = np.array([0.0, 1.0, 2.0])
    zi, zs, qs = [], [], []
    for start in range(0, R, 100000):
        m = 100000
        num = np.zeros(m); den = np.zeros(m); sq = np.zeros(m); U0 = np.zeros(m); V0 = np.zeros(m)
        for _ in range(K):
            nn = rng.multinomial(n, pg, size=m).astype(float)
            y = rng.binomial(nn.astype(int), f).astype(float)
            b, info, ok = logistic_fit(nn, y)
            num += np.where(ok, info * b, 0); den += np.where(ok, info, 0); sq += np.where(ok, info * b * b, 0)
            phat = y.sum(1) / n
            xbar = (nn * g).sum(1) / n
            U0 += (y * g).sum(1) - phat * (nn * g).sum(1)
            V0 += phat * (1 - phat) * ((nn * g * g).sum(1) - n * xbar ** 2)
        zi.append(num / np.sqrt(den)); zs.append(U0 / np.sqrt(V0)); qs.append(sq - num ** 2 / den)
    show("LOGISTIC five groups of 2000, case fraction 0.1, frequency 0.1", "logistic", np.concatenate(zi), np.concatenate(zs),
         np.concatenate(qs), K * n * f * (1 - f) * 2 * p * (1 - p), (1 - 2 * f) * (1 - 2 * p), 0.0)
    K, R, p, frac = 10, 100000, 0.1, 0.6
    rng = np.random.default_rng(43)
    c = censor_bound(frac)
    u = np.linspace(0, c, 2000001)
    w = np.exp(-u) * (1 - u / c)
    gam = float((u * w).sum() / w.sum())
    zi, zs, qs = [], [], []
    for start in range(0, R, 250):
        data = [draw(rng, 250, 600, c, p) for _ in range(K)]
        num = np.zeros(250); den = np.zeros(250); sq = np.zeros(250)
        for d in data:
            b, I, U, _, I0 = newton([d])
            ok = (I > 1e-8) & (np.abs(b) < 7.9) & (np.abs(U) < 1e-5)
            num += np.where(ok, I * b, 0.0); den += np.where(ok, I, 0.0); sq += np.where(ok, I * b * b, 0.0)
        _, _, _, U0, I0 = newton(data)
        zi.append(num / np.sqrt(den)); zs.append(U0 / np.sqrt(I0)); qs.append(sq - num ** 2 / den)
        if (start + 250) % 25000 == 0:
            show(f"COX ten groups of 600, event fraction {frac}, gamma {gam:.3f}", "cox", np.concatenate(zi), np.concatenate(zs),
                 np.concatenate(qs), K * 600 * frac * 2 * p * (1 - p), 1 - 2 * p, gam)
elif sys.argv[1] == "events":
    # Cox with many events: gamma = mean baseline cumulative hazard at observed events, c_i = -a_i gamma.
    # Predictions are printed before the simulation of each design starts.
    R = 8000
    for frac, p, seed in ((0.25, 0.1, 21), (0.6, 0.1, 22), (0.9, 0.1, 23)):
        c = censor_bound(frac)
        u = np.linspace(0, c, 2000001)
        f = np.exp(-u) * (1 - u / c)
        gam = float((u * f).sum() / f.sum())
        K, sizes = 5, [600] * 5
        unit = (1 - 2 * p) / (2 * np.sqrt(sum(sizes) * frac * 2 * p * (1 - p)))
        print(f"EVENT FRACTION {frac}: gamma {gam:.4f}. Predicted minus score: inverse variance {unit * (K - 1):+.4f}; "
              f"fixed null weights {-unit * (K * (1 - 2 * gam) + gam):+.4f} (rare-event formula would give {-unit * K:+.4f}); "
              f"predicted mean of the score itself {unit * gam:+.4f}", flush=True)
        cox(f"event fraction {frac}", sizes, frac, p, R, seed)
else:
    R = 8000
    frac = 0.25
    cox("one group", [3000], frac, 0.02, R, 11)
    cox("two groups", [1500] * 2, frac, 0.02, R, 12)
    cox("five equal", [600] * 5, frac, 0.02, R, 13)
    cox("ten equal", [600] * 10, frac, 0.02, R, 14)
    cox("five unequal", [1600, 700, 350, 250, 100], frac, 0.02, R, 15)
    cox("five equal, common allele", [600] * 5, frac, 0.3, R, 16)

"""Figure 1: conditional means given Cochran's Q (simulation and public data). Usage: python make_fig.py"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "lines.linewidth": 1.1})
sim = json.load(open("logs/sim_cond.json"))
fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.4))
for a, key, title in ((ax[0, 0], "logistic", "Logistic regression, 5 cohorts"), (ax[0, 1], "cox", "Cox regression, 10 cohorts")):
    rows = sim[key]["rows"]
    q = [r[0] for r in rows]
    a.errorbar(q, [r[3] for r in rows], yerr=[1.96 * r[4] for r in rows], fmt="o", ms=3.5, color="#b2182b", capsize=0, label=r"$Z_{\rm IVW}$")
    a.errorbar(q, [r[1] for r in rows], yerr=[1.96 * r[2] for r in rows], fmt="s", ms=3.5, color="#2166ac", capsize=0, label="score")
    a.plot(q, [r[6] for r in rows], "-", color="#b2182b")
    a.plot(q, [r[5] for r in rows], "-", color="#2166ac")
    a.set_title(title, fontsize=9)
    a.set_xlabel(r"mean $Q$ in decile")
    a.set_ylabel("mean statistic")
    a.legend(frameon=False, loc="upper left")
log = open("logs/pd_q2.log", encoding="utf-8").read().splitlines()
for a, head, title in ((ax[1, 0], "mortality K=10 all", "Mortality, 10 cohorts"), (ax[1, 1], "motor K=5 all", "Motor progression, 5 cohorts")):
    i = next(n for n, s in enumerate(log) if s.startswith(head))
    bins = [tuple(map(float, m)) for m in re.findall(r"([\d.]+):([+-][\d.]+)/([+-][\d.]+)", log[i + 1])]
    q = [b[0] for b in bins]
    a.plot(q, [b[1] for b in bins], "o", ms=4, color="#b2182b", label=r"observed mean $Z$")
    a.plot(q, [b[2] for b in bins], "--", color="black", label=r"mean of $(1-2p)Q/(2\sqrt{S})$")
    a.set_title(title, fontsize=9)
    a.set_xlabel(r"mean $Q$ in group")
    a.set_ylabel("mean statistic")
    a.set_ylim(bottom=0)
    a.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("fig_conditional.pdf")
fig.savefig("fig_conditional.png", dpi=160)


# second figure: mean Z by frequency, and formula against simulation
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
data = {}
name = None
for line in open("logs/pd/formula.log", encoding="utf-8"):
    if line.startswith(("motor:", "mortality:")):
        name = line.split(":")[0]
        data[name] = []
    m = re.search(r"mean p ([\d.]+): markers\s+\d+ observed ([+-][\d.]+) formula ([+-][\d.]+)", line)
    if m:
        data[name].append(tuple(map(float, m.groups())))
for name, colour, mark, label in (("motor", "#2166ac", "s", "motor, $K=5$"), ("mortality", "#b2182b", "o", "mortality, $K=10$")):
    d = data[name]
    ax[0].plot([r[0] for r in d], [r[1] for r in d], mark, ms=3.5, color=colour, label=label)
    ax[0].plot([r[0] for r in d], [r[2] for r in d], "-", color=colour)
ax[0].set_xscale("log")
ax[0].set_xticks([0.02, 0.05, 0.1, 0.2, 0.45], ["0.02", "0.05", "0.1", "0.2", "0.45"])
ax[0].minorticks_off()
ax[0].set_xlabel("minor-allele frequency")
ax[0].set_ylabel(r"mean $Z$")
ax[0].legend(frameon=False)
pts = []
for fn in ("sim_logistic.log", "sim_events.log", "sim_cox.log"):
    formula = None
    for line in open("logs/" + fn, encoding="utf-8"):
        m = re.search(r"formula for inverse variance ([+-][\d.]+)", line)
        if m:
            formula = float(m[1])
        m = re.match(r"\s+inverse variance\s+mean .*?minus score ([+-][\d.]+) \(([\d.]+)\)", line)
        if m:
            pts.append((fn, formula, float(m[1]), float(m[2])))
for fn, mark, colour, label in (("sim_logistic.log", "o", "#b2182b", "logistic"), ("sim_events.log", "s", "#2166ac", "Cox"), ("sim_cox.log", "^", "black", "Cox, rare allele")):
    d = [p for p in pts if p[0] == fn]
    ax[1].errorbar([p[1] for p in d], [p[2] for p in d], yerr=[1.96 * p[3] for p in d], fmt=mark, ms=4, color=colour, label=label)
lo, hi = min(p[1] for p in pts) - 0.03, max(p[2] for p in pts) + 0.03
ax[1].plot([lo, hi], [lo, hi], "-", color="black", lw=0.8)
ax[1].set_xlabel("formula")
ax[1].set_ylabel("simulated")
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_mean.pdf")
fig.savefig("fig_mean.png", dpi=160)
print(len(pts), "designs;", {k: len(v) for k, v in data.items()})

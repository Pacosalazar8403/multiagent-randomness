# -*- coding: utf-8 -*-
"""
analyze_leaves.py  -  What sets the best amount of randomness for the leaves?

Reads exp2_results.csv (made by exp2.py). No new simulations.

For each instance and each star, with the center fixed at gamma = 1 (greedy),
it finds the leaves gamma with the highest score. Then it checks which ratio
of target values predicts that best gamma:
  out-star (blind leaves compare targets to v1):        v2/v1, v3/v1, ..., v6/v1
  in-star  (leaves see the center on t1, compare to v2): v3/v2, v4/v2, ..., v7/v2

Outputs:
  leaves_analysis.csv   one row per (dist, seed, star): best leaves gamma + every ratio
  leaves_rule.png       best leaves gamma vs the best-fitting ratio, for each star
  printed table         how well each ratio predicts the best leaves gamma

Usage:
  python analyze_leaves.py
"""

import csv
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exp2 import make_values, N

CENTER_GAMMA = 1.0
NEAR_BEST = 0.005     # leaves gammas within this of the best score count as "tied for best"


# ---------------------------------------------------------------------------
# Load exp2 results: score[(dist, seed, star)][leaves gamma] with center = 1
# ---------------------------------------------------------------------------

score = defaultdict(dict)
with open("exp2_results.csv") as f:
    for r in csv.DictReader(f):
        if float(r["gamma_center"]) == CENTER_GAMMA:
            key = (r["dist"], int(r["seed"]), r["star"])
            score[key][float(r["gamma_leaves"])] = float(r["A"])

if not score:
    raise SystemExit("No rows with center gamma = 1.0 in exp2_results.csv. Run exp2.py first.")


# ---------------------------------------------------------------------------
# Candidate ratios for each star
# ---------------------------------------------------------------------------

def candidates(star, v):
    """Ratios that could set the leaves' best gamma (v is sorted, biggest first)."""
    if star == "out-star":
        return {f"v{k}/v1": v[k - 1] / v[0] for k in range(2, 7)}
    return {f"v{k}/v2": v[k - 1] / v[1] for k in range(3, 8)}


# ---------------------------------------------------------------------------
# Best leaves gamma per instance
# ---------------------------------------------------------------------------

rows = []
for (dist, seed, star), curve in sorted(score.items()):
    gammas = np.array(sorted(curve))
    vals = np.array([curve[g] for g in gammas])
    best = gammas[np.argmax(vals)]
    # if several gammas are basically tied, take the middle of the tied range (less noisy)
    tied = gammas[vals >= vals.max() - NEAR_BEST]
    best_mid = float(np.median(tied))

    v = make_values(dist, np.random.default_rng([0, seed]))   # same values exp2 used
    row = dict(dist=dist, seed=seed, star=star, best_leaves_gamma=float(best),
               best_leaves_gamma_mid=best_mid, score_at_best=round(float(vals.max()), 4),
               score_greedy=round(float(curve[1.0]), 4) if 1.0 in curve else float("nan"))
    row.update({k: round(x, 4) for k, x in candidates(star, v).items()})
    rows.append(row)

with open("leaves_analysis.csv", "w", newline="") as f:
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


# ---------------------------------------------------------------------------
# How well does each ratio predict the best leaves gamma?
# ---------------------------------------------------------------------------

print("How well each ratio predicts the best leaves gamma (center greedy)")
print("  error = average |best leaves gamma - ratio|, smaller is better")
print("  corr  = correlation across instances, closer to 1 is better\n")

best_ratio = {}
for star in ["out-star", "in-star"]:
    rs = [r for r in rows if r["star"] == star]
    y = np.array([r["best_leaves_gamma_mid"] for r in rs])
    names = list(candidates(star, np.linspace(1, 0.1, 10)))
    print(f"  {star}:")
    print(f"    {'ratio':8s} {'error':>7s} {'corr':>7s}")
    results = []
    for name in names:
        x = np.array([r[name] for r in rs])
        err = np.mean(np.abs(y - x))
        corr = np.corrcoef(x, y)[0, 1] if np.std(x) > 0 and np.std(y) > 0 else float("nan")
        results.append((err, name, corr))
        print(f"    {name:8s} {err:7.3f} {corr:7.2f}")
    err, name, corr = min(results)
    best_ratio[star] = name
    print(f"    -> best fit: {name} (average error {err:.3f})")

    # per distribution, for the best-fitting ratio
    for d in sorted({r['dist'] for r in rs}):
        sub = [r for r in rs if r["dist"] == d]
        e = np.mean([abs(r["best_leaves_gamma_mid"] - r[name]) for r in sub])
        gain = np.median([r["score_at_best"] - r["score_greedy"] for r in sub])
        print(f"       {d:10s} error {e:.3f}   median gain over greedy leaves: {gain:+.3f}")
    print()


# ---------------------------------------------------------------------------
# Plot: best leaves gamma vs the best-fitting ratio
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
for ax, star in zip(axes, ["out-star", "in-star"]):
    name = best_ratio[star]
    for c, d in enumerate(sorted({r["dist"] for r in rows})):
        sub = [r for r in rows if r["star"] == star and r["dist"] == d]
        ax.scatter([r[name] for r in sub], [r["best_leaves_gamma_mid"] for r in sub],
                   color=f"C{c}", alpha=0.7, label=d)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="best gamma = ratio")
    ax.set_xlabel(f"{name}")
    ax.set_title(f"{star}: best leaves gamma (center greedy)", fontsize=10)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel("best leaves gamma")
fig.tight_layout()
fig.savefig("leaves_rule.png", dpi=150)
print("saved leaves_analysis.csv, leaves_rule.png")

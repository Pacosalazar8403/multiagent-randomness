# -*- coding: utf-8 -*-
"""
exp3.py  -  Experiment 3: does the star rule hold for different team sizes?

Questions (from Dr. Brown):
  1. With n = 3 to 10 agents, does the rule still hold?
       out-star wins when gamma <= v2/v1, in-star wins otherwise
  2. What is the worst equilibrium of each star, and does it change with n?

Setup: n agents (agent 0 = center, the other n-1 are leaves), 10 targets.
  out-star: the center sees every leaf, the leaves are blind
  in-star:  every leaf sees the center, the center is blind
OPT = sum of the min(n, 10) most valuable targets.

Outputs (in the folder you run it from):
  exp3_results.csv   one row per (dist, n, seed, star, gamma)
  exp3_rule.png      how often the rule picks the right winner, for each n
  exp3_worst.png     worst equilibrium and best ABRA score vs n
  exp3_curves.png    out-star vs in-star curves for a few team sizes
  printed summary, including an exact check of the worst equilibrium for small n

Usage:
  python exp3.py --quick      # small test run
  python exp3.py              # full run
"""

import argparse
import csv
import itertools
import multiprocessing as mp
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


M = 10                     # targets
NS = list(range(3, 11))    # team sizes to test
GAMMAS = [1.0, 0.99, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
DISTS = ["uniform", "bigtarget", "exp"]


def stars(n):
    return {
        "out-star": [(0, j) for j in range(1, n)],     # center sees every leaf
        "in-star":  [(j, 0) for j in range(1, n)],     # every leaf sees the center
    }


def make_values(dist, rng):
    if dist == "uniform":
        v = rng.uniform(0, 1, M)
    elif dist == "exp":
        v = rng.exponential(1.0, M)
    elif dist == "bigtarget":
        v = np.concatenate([[2.0], rng.uniform(0, 1, M - 1)])
    else:
        raise ValueError(dist)
    return np.sort(v)[::-1]          # biggest first


def opt_value(values, n):
    return values[:min(n, M)].sum()


# ---------------------------------------------------------------------------
# ABRA with n agents (many independent runs at once)
# ---------------------------------------------------------------------------

def abra_score(values, n, links, gamma, rng, chains, steps, burn):
    """Long-run average team score / OPT under ABRA(gamma)."""
    obs = np.zeros((n, n), dtype=bool)            # obs[i, j] = i sees j
    for i, j in links:
        obs[i, j] = True

    choice = rng.integers(M, size=(chains, n))     # random start
    c_idx = np.arange(chains)
    total, count = 0.0, 0

    for step in range(steps):
        agent = rng.integers(n, size=chains)       # one random agent per chain
        seen = obs[agent]
        onehot = np.zeros((chains, n, M), dtype=bool)
        onehot[c_idx[:, None], np.arange(n)[None, :], choice] = True
        taken = (onehot & seen[:, :, None]).any(axis=1)
        utils = np.where(taken, 0.0, values)
        best = utils.max(axis=1, keepdims=True)
        good = utils >= gamma * best - 1e-12
        r = rng.random((chains, M))
        r[~good] = -1.0
        choice[c_idx, agent] = r.argmax(axis=1)

        if step >= burn:
            covered = np.zeros((chains, M), dtype=bool)
            covered[c_idx[:, None], choice] = True
            total += (covered @ values).sum()
            count += chains

    return total / count / opt_value(values, n)


# ---------------------------------------------------------------------------
# Exact worst equilibrium for small n (checks every joint action)
# ---------------------------------------------------------------------------

def exact_worst(values, n, links):
    """Returns (number of pure NE, worst pure NE / OPT). Only for small n (10^n joint actions)."""
    profiles = np.array(list(itertools.product(range(M), repeat=n)), dtype=np.int8)
    rows = np.arange(len(profiles))
    sees = [[] for _ in range(n)]
    for i, j in links:
        sees[i].append(j)
    is_ne = np.ones(len(profiles), dtype=bool)
    for i in range(n):
        taken = np.zeros((len(profiles), M), dtype=bool)
        for j in sees[i]:
            taken[rows, profiles[:, j]] = True
        utils = np.where(taken, 0.0, values)
        is_ne &= utils[rows, profiles[:, i]] >= utils.max(axis=1) - 1e-12
    covered = np.zeros((len(profiles), M), dtype=bool)
    for i in range(n):
        covered[rows, profiles[:, i]] = True
    W = covered @ values
    return int(is_ne.sum()), W[is_ne].min() / opt_value(values, n)


# ---------------------------------------------------------------------------
# One instance: both stars, every gamma
# ---------------------------------------------------------------------------

def run_task(task):
    dist, n, seed, cfg = task
    rng = np.random.default_rng([cfg["base_seed"], seed])
    values = make_values(dist, rng)            # same values for every n (same seed)
    ratio = values[1] / values[0]
    rows = []
    for star, links in stars(n).items():
        for g in cfg["gammas"]:
            a = abra_score(values, n, links, g, rng, cfg["chains"], cfg["steps"], cfg["burn"])
            rows.append(dict(dist=dist, n=n, seed=seed, v2_over_v1=round(ratio, 4),
                             star=star, gamma=g, A=a,
                             worst_eq_formula=(values[0] + values[1]) / opt_value(values, n)))
    return rows


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def make_outputs(rows, args):
    gam = sorted(args.gammas, reverse=True)

    def curve(d, n, seed, star):
        return np.array([next(r["A"] for r in rows if r["dist"] == d and r["n"] == n and r["seed"] == seed
                              and r["star"] == star and r["gamma"] == g) for g in gam])

    # index rows for speed
    table = {}
    for r in rows:
        table[(r["dist"], r["n"], r["seed"], r["star"], r["gamma"])] = r
    seeds = sorted({r["seed"] for r in rows})

    # ---- rule check per (dist, n) -------------------------------------------
    print("\nRule check: out-star wins iff gamma <= v2/v1 (only cases where the stars differ by > 0.01)")
    print("  dist        " + "  ".join(f"n={n:<4d}" for n in args.ns))
    rule = {}
    for d in args.dists:
        line = []
        for n in args.ns:
            agree = total = 0
            for s in seeds:
                for g in gam:
                    if g == 1.0:
                        continue
                    o = table[(d, n, s, "out-star", g)]["A"]
                    i = table[(d, n, s, "in-star", g)]["A"]
                    if abs(o - i) <= 0.01:
                        continue
                    total += 1
                    agree += (o > i) == (g <= table[(d, n, s, "out-star", g)]["v2_over_v1"])
            rule[(d, n)] = (agree, total)
            line.append(f"{100 * agree / max(total, 1):5.0f}%")
        print(f"  {d:10s}  " + "  ".join(line))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, d in enumerate(args.dists):
        ax.plot(args.ns, [100 * rule[(d, n)][0] / max(rule[(d, n)][1], 1) for n in args.ns],
                "o-", color=f"C{c}", label=d)
    ax.set_xlabel("number of agents n")
    ax.set_ylabel("rule picks the right winner (%)")
    ax.set_title("Does 'out-star wins iff gamma <= v2/v1' hold for every team size?")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("exp3_rule.png", dpi=150)

    # ---- worst equilibrium and best ABRA score vs n --------------------------
    print("\nMedian score / OPT (worst equilibrium is the same for both stars: v1 + v2)")
    print("  dist        n   worst eq   out-star best   in-star best")
    fig2, axes = plt.subplots(1, len(args.dists), figsize=(4.6 * len(args.dists), 4), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), args.dists):
        we, ob, ib = [], [], []
        for n in args.ns:
            we.append(np.median([table[(d, n, s, "out-star", 1.0)]["worst_eq_formula"] for s in seeds]))
            ob.append(np.median([max(table[(d, n, s, "out-star", g)]["A"] for g in gam) for s in seeds]))
            ib.append(np.median([max(table[(d, n, s, "in-star", g)]["A"] for g in gam) for s in seeds]))
            print(f"  {d:10s} {n:2d}    {we[-1]:.3f}      {ob[-1]:.3f}          {ib[-1]:.3f}")
        ax.plot(args.ns, we, "s--", color="0.4", label="worst equilibrium (both stars)")
        ax.plot(args.ns, ob, "o-", color="#0E8C8C", label="out-star, best gamma")
        ax.plot(args.ns, ib, "o-", color="#D98E1F", label="in-star, best gamma")
        ax.set_title(f"{d} values", fontsize=10)
        ax.set_xlabel("number of agents n")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("median score / OPT")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig("exp3_worst.png", dpi=150)

    # ---- curves for a few team sizes -----------------------------------------
    show_n = [n for n in (3, 5, 7, 10) if n in args.ns]
    show_d = [d for d in ("uniform", "bigtarget") if d in args.dists]
    fig3, axes3 = plt.subplots(len(show_d), len(show_n), figsize=(3.6 * len(show_n), 3.2 * len(show_d)),
                               sharey=True, squeeze=False)
    for r_i, d in enumerate(show_d):
        for c_i, n in enumerate(show_n):
            ax = axes3[r_i][c_i]
            for star, col in (("out-star", "#0E8C8C"), ("in-star", "#D98E1F")):
                med = np.median([[table[(d, n, s, star, g)]["A"] for g in gam] for s in seeds], axis=0)
                ax.plot(gam, med, "o-", ms=3, color=col, label=star)
            ax.invert_xaxis()
            ax.set_title(f"n = {n}, {d}", fontsize=10)
            ax.set_xlabel("gamma")
            ax.grid(alpha=0.3)
        axes3[r_i][0].set_ylabel("score / OPT")
    axes3[0][0].legend(fontsize=8)
    fig3.tight_layout()
    fig3.savefig("exp3_curves.png", dpi=150)

    # ---- exact check of the worst equilibrium for small n ---------------------
    print("\nExact check (all 10^n joint actions) of the worst equilibrium, n = 3 to 6:")
    worst_gap, ne_counts = 0.0, set()
    for d in args.dists:
        for n in [n for n in args.ns if n <= 6]:
            for s in seeds[:args.verify_seeds]:
                values = make_values(d, np.random.default_rng([args.base_seed, s]))
                formula = (values[0] + values[1]) / opt_value(values, n)
                for star, links in stars(n).items():
                    count, wne = exact_worst(values, n, links)
                    ne_counts.add(count)
                    worst_gap = max(worst_gap, abs(wne - formula))
    print(f"  number of pure NE found per star: {sorted(ne_counts)}")
    print(f"  largest gap between exact worst NE and (v1 + v2) / OPT: {worst_gap:.2e}")

    print("\nsaved exp3_results.csv, exp3_rule.png, exp3_worst.png, exp3_curves.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dists", nargs="+", default=DISTS, choices=DISTS)
    p.add_argument("--ns", type=int, nargs="+", default=NS)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--chains", type=int, default=100)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--burn", type=int, default=200)
    p.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    p.add_argument("--verify-seeds", type=int, default=5, help="instances per (dist, n) for the exact check")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    if args.quick:
        args.seeds, args.chains, args.steps, args.burn = 3, 50, 400, 100
        args.ns = [3, 5, 10]
        args.gammas = [1.0, 0.9, 0.7, 0.5, 0.3]
        args.verify_seeds = 1

    # longer runs for bigger teams, so each agent gets enough turns
    tasks = []
    for d in args.dists:
        for n in args.ns:
            steps = int(args.steps * n / 5)
            burn = int(args.burn * n / 5)
            cfg = dict(chains=args.chains, steps=steps, burn=burn, gammas=args.gammas, base_seed=args.base_seed)
            for s in range(args.seeds):
                tasks.append((d, n, s, cfg))

    print(f"Experiment 3: {len(tasks)} instances, n = {args.ns}, {args.workers} workers")
    start = time.time()
    rows = []
    with mp.Pool(args.workers) as pool:
        for done, task_rows in enumerate(pool.imap_unordered(run_task, tasks), 1):
            rows += task_rows
            if done % 20 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done ({time.time() - start:.0f}s)")

    with open("exp3_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    make_outputs(rows, args)
    print(f"total time {time.time() - start:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()   # needed on Windows
    main()

# -*- coding: utf-8 -*-
"""
exp1.py  -  Experiment 1: structured networks vs. random networks

Setup (same as simple_sim.py):
  5 agents, 10 targets, link i->j means agent i can SEE agent j.
  Agent utility = value of its target if no agent it sees is on it, else 0.

For every random instance (seed) and every network it measures:
  has_NE   does a pure Nash equilibrium exist?
  WNE      worst pure NE / OPT              (blank if no pure NE)
  WRO      worst sink-equilibrium state / OPT  (always defined)
  A(gamma) long-run average team score / OPT under ABRA(gamma)

Networks tested:
  the structured families from the proposal, plus random networks
  with the same number of links (the baseline).

Outputs (in the folder you run it from):
  exp1_<dist>.csv            one row per (seed, network, gamma)
  exp1_<dist>_figA.png       each family vs. random networks with the same k
  exp1_<dist>_stars.png      ABRA score vs gamma for the k=4 families (Conjecture 2)
  exp1_<dist>_winrates.csv   Table R1: how often each k=4 family beats another

Usage:
  python exp1.py --quick                 # small test run, about a minute
  python exp1.py                         # full run, uniform values
  python exp1.py --dist bigtarget        # v1 = 2, rest Uniform(0,1)
  python exp1.py --dist exp              # Exponential(1) values
"""

import argparse
import csv
import itertools
import multiprocessing as mp
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


N = 5           # agents
M = 10          # targets
ALL_LINKS = [(i, j) for i in range(N) for j in range(N) if i != j]   # 20 links

GAMMAS = [1.0, 0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.50]


# ---------------------------------------------------------------------------
# Network families (agent numbers don't matter, all agents are the same)
# ---------------------------------------------------------------------------

FAMILIES = {
    "blind":        [],
    "3-cycle":      [(0, 1), (1, 2), (2, 0)],
    "out-star":     [(0, j) for j in range(1, 5)],               # 0 sees everyone
    "in-star":      [(j, 0) for j in range(1, 5)],               # everyone sees 0
    "chain":        [(i, i - 1) for i in range(1, 5)],           # i sees i-1
    "mutual pairs": [(0, 1), (1, 0), (2, 3), (3, 2)],
    "4-cycle":      [(0, 1), (1, 2), (2, 3), (3, 0)],
    "5-cycle":      [(i, (i + 1) % 5) for i in range(5)],
    "mutual star":  [(0, j) for j in range(1, 5)] + [(j, 0) for j in range(1, 5)],
    "ranking":      [(i, j) for i in range(5) for j in range(i)],  # i sees all j < i
    "mutual cycle": [(i, (i + 1) % 5) for i in range(5)] + [((i + 1) % 5, i) for i in range(5)],
    "complete":     list(ALL_LINKS),
}

# the four families with exactly 4 links, compared head to head (Table R1)
K4 = ["out-star", "in-star", "chain", "mutual pairs"]


# ---------------------------------------------------------------------------
# Target values
# ---------------------------------------------------------------------------

def make_values(dist, rng):
    if dist == "uniform":
        v = rng.uniform(0, 1, M)
    elif dist == "exp":
        v = rng.exponential(1.0, M)
    elif dist == "bigtarget":
        v = np.concatenate([[2.0], rng.uniform(0, 1, M - 1)])
    else:
        raise ValueError(dist)
    return np.sort(v)[::-1]          # sorted, biggest first


# ---------------------------------------------------------------------------
# Every joint action, built once (10^5 rows)
# ---------------------------------------------------------------------------

PROFILES = np.array(list(itertools.product(range(M), repeat=N)))
ROWS = np.arange(len(PROFILES))
ONEHOT = np.zeros((len(PROFILES), N, M), dtype=bool)
ONEHOT[ROWS[:, None], np.arange(N)[None, :], PROFILES] = True
POW = M ** np.arange(N - 1, -1, -1)  # turns a joint action into its row number


def sees_lists(links):
    sees = [[] for _ in range(N)]
    for i, j in links:
        sees[i].append(j)
    return sees


# ---------------------------------------------------------------------------
# Worst pure NE and worst sink-equilibrium state (WRO)
# ---------------------------------------------------------------------------

def worst_case(values, links):
    """Returns (has_NE, WNE, WRO), all divided by OPT."""
    opt = values[:N].sum()
    sees = sees_lists(links)
    is_ne = np.ones(len(PROFILES), dtype=bool)
    src, dst = [], []

    for i in range(N):
        # targets agent i sees as taken, in every joint action at once
        if sees[i]:
            taken = ONEHOT[:, sees[i], :].any(axis=1)
        else:
            taken = np.zeros((len(PROFILES), M), dtype=bool)
        utils = np.where(taken, 0.0, values)
        best_resp = utils.argmax(axis=1)
        happy = utils[ROWS, PROFILES[:, i]] >= utils.max(axis=1) - 1e-12
        is_ne &= happy

        # arrows of the best-response graph: an unhappy agent switches to its best response
        unhappy = ~happy
        moved = PROFILES[unhappy].copy()
        moved[:, i] = best_resp[unhappy]
        src.append(ROWS[unhappy])
        dst.append(moved @ POW)

    W = ONEHOT.any(axis=1) @ values

    # sink equilibria = strongly connected components with no arrows leaving them
    src = np.concatenate(src)
    dst = np.concatenate(dst)
    graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(PROFILES),) * 2)
    _, comp = connected_components(graph, directed=True, connection="strong")
    leaves = comp[src] != comp[dst]
    has_exit = np.zeros(comp.max() + 1, dtype=bool)
    has_exit[comp[src][leaves]] = True
    in_sink = ~has_exit[comp]

    wro = W[in_sink].min() / opt
    if is_ne.any():
        return True, W[is_ne].min() / opt, wro
    return False, float("nan"), wro


# ---------------------------------------------------------------------------
# ABRA, many independent chains at once (vectorized)
# ---------------------------------------------------------------------------

def abra_score(values, links, gamma, rng, chains, steps, burn):
    """Long-run average team score / OPT, averaged over `chains` independent runs."""
    opt = values[:N].sum()
    obs = np.zeros((N, N), dtype=bool)            # obs[i, j] = i sees j
    for i, j in links:
        obs[i, j] = True

    choice = rng.integers(M, size=(chains, N))     # random start
    c_idx = np.arange(chains)
    total, count = 0.0, 0

    for step in range(steps):
        agent = rng.integers(N, size=chains)       # one random agent per chain
        seen = obs[agent]                          # (chains, N) who that agent sees
        onehot = np.zeros((chains, N, M), dtype=bool)
        onehot[c_idx[:, None], np.arange(N)[None, :], choice] = True
        taken = (onehot & seen[:, :, None]).any(axis=1)   # targets it sees as taken
        utils = np.where(taken, 0.0, values)
        best = utils.max(axis=1, keepdims=True)
        good = utils >= gamma * best - 1e-12
        # pick uniformly among the good targets
        r = rng.random((chains, M))
        r[~good] = -1.0
        choice[c_idx, agent] = r.argmax(axis=1)

        if step >= burn:
            covered = np.zeros((chains, M), dtype=bool)
            covered[c_idx[:, None], choice] = True
            total += (covered @ values).sum()
            count += chains

    return total / count / opt


# ---------------------------------------------------------------------------
# One seed: every family + random baseline networks
# ---------------------------------------------------------------------------

def run_seed(task):
    seed, cfg = task
    rng = np.random.default_rng([cfg["base_seed"], seed])
    values = make_values(cfg["dist"], rng)

    nets = [(name, "family", links) for name, links in FAMILIES.items()]
    base_ks = sorted({len(l) for l in FAMILIES.values()} - {0, len(ALL_LINKS)})
    for k in base_ks:
        for r in range(cfg["random_nets"]):
            pick = rng.choice(len(ALL_LINKS), size=k, replace=False)
            nets.append((f"random k={k} #{r}", "random", [ALL_LINKS[x] for x in pick]))

    rows = []
    for name, kind, links in nets:
        has_ne, wne, wro = worst_case(values, links)
        for g in cfg["gammas"]:
            a = abra_score(values, links, g, rng, cfg["chains"], cfg["steps"], cfg["burn"])
            rows.append(dict(seed=seed, network=name, kind=kind, k=len(links),
                             has_NE=has_ne, WNE=wne, WRO=wro, gamma=g, A=a))
    return rows


# ---------------------------------------------------------------------------
# Plots and tables
# ---------------------------------------------------------------------------

def median_band(x):
    x = np.asarray(x, dtype=float)
    return np.median(x), np.percentile(x, 10), np.percentile(x, 90)


def make_outputs(rows, args):
    tag = f"exp1_{args.dist}"
    seeds = sorted({r["seed"] for r in rows})

    def get(net, metric, gamma):
        vals = [r[metric] for r in rows if r["network"] == net and r["gamma"] == gamma]
        return np.array(vals, dtype=float)

    def random_k(k, metric, gamma):
        return np.array([r[metric] for r in rows
                         if r["kind"] == "random" and r["k"] == k and r["gamma"] == gamma], dtype=float)

    # ---- Figure A: families vs random baseline -----------------------------
    names = list(FAMILIES)
    panels = [("WRO", 1.0, "worst sink-equilibrium state")] + \
             [("A", g, f"ABRA average, gamma = {g}") for g in (1.0, 0.95, 0.90)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.6), sharey=True)
    for ax, (metric, g, title) in zip(axes, panels):
        for x, name in enumerate(names):
            k = len(FAMILIES[name])
            base = random_k(k, metric, g)
            if len(base):
                lo, hi = np.percentile(base, 10), np.percentile(base, 90)
                ax.add_patch(plt.Rectangle((x - 0.3, lo), 0.6, hi - lo, color="0.85", zorder=1))
            med, lo, hi = median_band(get(name, metric, g))
            ax.errorbar(x, med, yerr=[[med - lo], [hi - med]], fmt="o", color="C0",
                        capsize=3, zorder=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{n} ({len(FAMILIES[n])})" for n in names], rotation=60, ha="right")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("score / OPT")
    fig.suptitle(f"Experiment 1 ({args.dist} values, {len(seeds)} instances). "
                 "Dot = median, bar = 10-90%, grey box = random networks with the same k",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{tag}_figA.png", dpi=150)

    # ---- Stars figure: ABRA score vs gamma for the k = 4 families ----------
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    gam = sorted(args.gammas, reverse=True)
    for c, name in enumerate(K4):
        stats = [median_band(get(name, "A", g)) for g in gam]
        ax2.plot(gam, [s[0] for s in stats], "o-", color=f"C{c}", label=name)
        ax2.fill_between(gam, [s[1] for s in stats], [s[2] for s in stats], color=f"C{c}", alpha=0.12)
    ax2.invert_xaxis()
    ax2.set_xlabel("gamma  (left = greedy, right = more random)")
    ax2.set_ylabel("ABRA average score / OPT")
    ax2.set_title("4-link networks under randomization (Conjecture 2)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(f"{tag}_stars.png", dpi=150)

    # ---- Table R1: win rates between the k = 4 families --------------------
    with open(f"{tag}_winrates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "row family", "column family", "row beats column (fraction of instances)"])
        for g in args.gammas:
            for a in K4:
                for b in K4:
                    if a == b:
                        continue
                    wins = np.mean(get(a, "A", g) > get(b, "A", g) + 0.01)
                    w.writerow([g, a, b, round(float(wins), 3)])

    # ---- printed summary ----------------------------------------------------
    print("\nPure NE exists (fraction of instances), median WRO:")
    for name in names:
        ne = np.mean([r["has_NE"] for r in rows if r["network"] == name and r["gamma"] == 1.0])
        print(f"  {name:13s} k={len(FAMILIES[name]):2d}   NE: {ne:4.2f}   WRO: {np.median(get(name, 'WRO', 1.0)):.3f}")

    print("\nOut-star vs in-star (Conjecture 2):")
    print("  gamma   out-star  in-star   out-star wins (fraction of instances)")
    for g in gam:
        o, i = get("out-star", "A", g), get("in-star", "A", g)
        print(f"  {g:5.2f}   {np.median(o):.3f}     {np.median(i):.3f}     {np.mean(o > i + 0.01):.2f}")

    print(f"\nsaved {tag}.csv, {tag}_figA.png, {tag}_stars.png, {tag}_winrates.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dist", default="uniform", choices=["uniform", "exp", "bigtarget"])
    p.add_argument("--seeds", type=int, default=30, help="random instances")
    p.add_argument("--random-nets", type=int, default=20, help="random baseline networks per k, per instance")
    p.add_argument("--chains", type=int, default=100, help="ABRA runs averaged together")
    p.add_argument("--steps", type=int, default=800, help="ABRA steps per run")
    p.add_argument("--burn", type=int, default=200, help="steps ignored at the start")
    p.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small test run")
    args = p.parse_args()

    if args.quick:
        args.seeds, args.random_nets, args.chains, args.steps, args.burn = 4, 3, 50, 400, 100
        args.gammas = [1.0, 0.95, 0.9, 0.8]

    cfg = dict(dist=args.dist, random_nets=args.random_nets, chains=args.chains,
               steps=args.steps, burn=args.burn, gammas=args.gammas, base_seed=args.base_seed)

    print(f"Experiment 1: {args.seeds} instances, {args.dist} values, {args.workers} workers")
    start = time.time()
    rows = []
    tasks = [(s, cfg) for s in range(args.seeds)]
    with mp.Pool(args.workers) as pool:
        for done, seed_rows in enumerate(pool.imap_unordered(run_seed, tasks), 1):
            rows += seed_rows
            print(f"  instance {done}/{args.seeds} done ({time.time() - start:.0f}s)")

    with open(f"exp1_{args.dist}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    make_outputs(rows, args)
    print(f"total time {time.time() - start:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()   # needed on Windows
    main()

# -*- coding: utf-8 -*-
"""
exp2.py  -  Experiment 2: when should the adversary change gamma?

Two questions, answered from the same runs:
  Step 1: if every agent uses the SAME gamma, which gamma is best for each star,
          and does the best gamma depend on v2/v1 (second-best / best target value)?
  Step 2: what if the CENTER and the LEAVES use DIFFERENT gammas?
          Does some split beat every shared gamma?

Networks (agent 0 is the center):
  out-star: the center sees all 4 leaves, the leaves are blind
  in-star:  all 4 leaves see the center, the center is blind

Uses the same target values as exp1.py (same seeds), so results line up.

Outputs (in the folder you run it from):
  exp2_results.csv        one row per (distribution, seed, star, gamma_center, gamma_leaves)
  exp2_heatmaps.png       median score for every (center gamma, leaves gamma) pair
  exp2_best_gamma.png     best shared gamma vs v2/v1, one dot per instance

Usage:
  python exp2.py --quick      # small test run
  python exp2.py              # full run, all three value distributions
"""

import argparse
import csv
import multiprocessing as mp
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


N = 5            # agents (agent 0 is the center)
M = 10           # targets

STARS = {
    "out-star": [(0, j) for j in range(1, 5)],     # center sees everyone
    "in-star":  [(j, 0) for j in range(1, 5)],     # everyone sees the center
}

GAMMAS = [1.0, 0.99, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40]
DISTS = ["uniform", "bigtarget", "exp"]


# ---------------------------------------------------------------------------
# Target values (same as exp1.py, so the same seeds give the same values)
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
    return np.sort(v)[::-1]          # biggest first


# ---------------------------------------------------------------------------
# ABRA where every agent can have its own gamma
# ---------------------------------------------------------------------------

def abra_score(values, links, gammas, rng, chains, steps, burn):
    """Long-run average team score / OPT.
    gammas[i] is agent i's gamma. Runs `chains` independent copies at once."""
    opt = values[:N].sum()
    gammas = np.asarray(gammas)
    obs = np.zeros((N, N), dtype=bool)            # obs[i, j] = i sees j
    for i, j in links:
        obs[i, j] = True

    choice = rng.integers(M, size=(chains, N))     # random start
    c_idx = np.arange(chains)
    total, count = 0.0, 0

    for step in range(steps):
        agent = rng.integers(N, size=chains)       # one random agent per chain
        seen = obs[agent]                          # who that agent sees
        onehot = np.zeros((chains, N, M), dtype=bool)
        onehot[c_idx[:, None], np.arange(N)[None, :], choice] = True
        taken = (onehot & seen[:, :, None]).any(axis=1)   # targets it sees as taken
        utils = np.where(taken, 0.0, values)
        best = utils.max(axis=1, keepdims=True)
        g = gammas[agent][:, None]                 # each chain's moving agent uses its own gamma
        good = utils >= g * best - 1e-12
        r = rng.random((chains, M))                # pick uniformly among the good targets
        r[~good] = -1.0
        choice[c_idx, agent] = r.argmax(axis=1)

        if step >= burn:
            covered = np.zeros((chains, M), dtype=bool)
            covered[c_idx[:, None], choice] = True
            total += (covered @ values).sum()
            count += chains

    return total / count / opt


# ---------------------------------------------------------------------------
# One instance: every (center gamma, leaves gamma) pair, for both stars
# ---------------------------------------------------------------------------

def run_seed(task):
    dist, seed, cfg = task
    rng = np.random.default_rng([cfg["base_seed"], seed])
    values = make_values(dist, rng)
    ratio = values[1] / values[0]

    rows = []
    for star, links in STARS.items():
        for gc in cfg["gammas"]:
            for gl in cfg["gammas"]:
                agent_gammas = [gc] + [gl] * (N - 1)       # agent 0 = center
                a = abra_score(values, links, agent_gammas, rng,
                               cfg["chains"], cfg["steps"], cfg["burn"])
                rows.append(dict(dist=dist, seed=seed, v2_over_v1=round(ratio, 4), star=star,
                                 gamma_center=gc, gamma_leaves=gl, A=a))
    return rows


# ---------------------------------------------------------------------------
# Plots and summary
# ---------------------------------------------------------------------------

def make_outputs(rows, args):
    gam = sorted(args.gammas, reverse=True)
    gi = {g: k for k, g in enumerate(gam)}

    # score[dist][star] = array (seeds, center gamma, leaves gamma)
    score, ratios = {}, {}
    for d in args.dists:
        seeds = sorted({r["seed"] for r in rows if r["dist"] == d})
        si = {s: k for k, s in enumerate(seeds)}
        ratios[d] = np.zeros(len(seeds))
        score[d] = {}
        for star in STARS:
            arr = np.full((len(seeds), len(gam), len(gam)), np.nan)
            for r in rows:
                if r["dist"] == d and r["star"] == star:
                    arr[si[r["seed"]], gi[r["gamma_center"]], gi[r["gamma_leaves"]]] = r["A"]
                    ratios[d][si[r["seed"]]] = r["v2_over_v1"]
            score[d][star] = arr

    # ---- heatmaps: rows = stars, columns = distributions --------------------
    fig, axes = plt.subplots(len(STARS), len(args.dists),
                             figsize=(4.6 * len(args.dists), 4.2 * len(STARS)), squeeze=False)
    for r_i, star in enumerate(STARS):
        for c_i, d in enumerate(args.dists):
            ax = axes[r_i][c_i]
            med = np.median(score[d][star], axis=0)       # (center, leaves)
            im = ax.imshow(med.T, origin="lower", cmap="viridis", vmin=0.4, vmax=1.0, aspect="auto")
            # best split (star) and best shared gamma (circle on the diagonal)
            bc, bl = np.unravel_index(np.argmax(med), med.shape)
            diag = np.diag(med)
            bd = int(np.argmax(diag))
            ax.plot(bc, bl, "r*", markersize=14, label=f"best split {med[bc, bl]:.2f}")
            ax.plot(bd, bd, "wo", markersize=8, markeredgecolor="k", label=f"best shared {diag[bd]:.2f}")
            ax.plot([0, len(gam) - 1], [0, len(gam) - 1], "w--", lw=0.8)
            ticks = list(range(0, len(gam), 2))
            ax.set_xticks(ticks)
            ax.set_xticklabels([gam[t] for t in ticks])
            ax.set_yticks(ticks)
            ax.set_yticklabels([gam[t] for t in ticks])
            ax.set_xlabel("center gamma  (left = greedy)")
            ax.set_ylabel("leaves gamma  (bottom = greedy)")
            ax.set_title(f"{star}, {d} values", fontsize=10)
            ax.legend(fontsize=7, loc="upper right")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="median ABRA score / OPT")
    fig.suptitle("Experiment 2: separate gamma for the center and the leaves "
                 "(dashed line = everyone uses the same gamma)", fontsize=11)
    fig.savefig("exp2_heatmaps.png", dpi=150, bbox_inches="tight")

    # ---- best shared gamma vs v2/v1 ------------------------------------------
    fig2, axes2 = plt.subplots(1, len(STARS), figsize=(5.2 * len(STARS), 4.3), sharey=True)
    for ax, star in zip(np.atleast_1d(axes2), STARS):
        for c, d in enumerate(args.dists):
            diag = np.stack([np.diag(s) for s in score[d][star]])     # (seeds, gamma)
            best_g = np.array(gam)[np.argmax(diag, axis=1)]
            jitter = np.random.default_rng(1).uniform(-0.006, 0.006, len(best_g))
            ax.scatter(ratios[d], best_g + jitter, color=f"C{c}", alpha=0.7, label=d)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="gamma = v2/v1")
        ax.set_xlabel("v2 / v1  (second-best value / best value)")
        ax.set_title(f"{star}: best shared gamma per instance", fontsize=10)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0.35, 1.03)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    np.atleast_1d(axes2)[0].set_ylabel("best shared gamma")
    fig2.tight_layout()
    fig2.savefig("exp2_best_gamma.png", dpi=150)

    # ---- printed summary -------------------------------------------------------
    print("\nPer instance: best shared gamma vs best split (center gamma, leaves gamma)")
    print("  dist       star       best shared   best split   split wins by >0.01   most common best split")
    for d in args.dists:
        for star in STARS:
            s = score[d][star]
            shared = np.array([np.diag(x).max() for x in s])
            split = s.reshape(len(s), -1).max(axis=1)
            best_pairs = [np.unravel_index(np.argmax(x), x.shape) for x in s]
            pairs = [(gam[a], gam[b]) for a, b in best_pairs]
            common = max(set(pairs), key=pairs.count)
            print(f"  {d:10s} {star:9s}  {np.median(shared):.3f}         {np.median(split):.3f}"
                  f"        {np.mean(split > shared + 0.01):.2f}"
                  f"                  center {common[0]}, leaves {common[1]}")

    print("\nsaved exp2_results.csv, exp2_heatmaps.png, exp2_best_gamma.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dists", nargs="+", default=DISTS, choices=DISTS)
    p.add_argument("--seeds", type=int, default=30, help="random instances per distribution")
    p.add_argument("--chains", type=int, default=100, help="ABRA runs averaged together")
    p.add_argument("--steps", type=int, default=800, help="ABRA steps per run")
    p.add_argument("--burn", type=int, default=200, help="steps ignored at the start")
    p.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small test run")
    args = p.parse_args()

    if args.quick:
        args.seeds, args.chains, args.steps, args.burn = 3, 50, 400, 100
        args.gammas = [1.0, 0.95, 0.9, 0.8, 0.6]

    cfg = dict(chains=args.chains, steps=args.steps, burn=args.burn,
               gammas=args.gammas, base_seed=args.base_seed)

    tasks = [(d, s, cfg) for d in args.dists for s in range(args.seeds)]
    print(f"Experiment 2: {len(tasks)} instances ({', '.join(args.dists)}), "
          f"{len(args.gammas)}x{len(args.gammas)} gamma pairs, {args.workers} workers")
    start = time.time()
    rows = []
    with mp.Pool(args.workers) as pool:
        for done, seed_rows in enumerate(pool.imap_unordered(run_seed, tasks), 1):
            rows += seed_rows
            print(f"  instance {done}/{len(tasks)} done ({time.time() - start:.0f}s)")

    with open("exp2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    make_outputs(rows, args)
    print(f"total time {time.time() - start:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()   # needed on Windows
    main()

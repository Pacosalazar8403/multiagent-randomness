"""Figures for the final report (reads star_curves.json and exp3_results.csv)."""
import json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp2 import make_values

OUT, INN = "#1F7A8C", "#D9692E"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
D = json.load(open("star_curves.json")); G = np.array(D["G"]); R = D["res"]
DISTS = [("uniform", "Uniform values"), ("bigtarget", "Big target ($v_1=2$)"), ("exp", "Exponential values")]
N = 5

def formula(v, g, n=N):
    opt = v[:n].sum()
    S2 = [t for t in range(1, len(v)) if v[t] >= g * v[1] - 1e-12]
    m = len(S2); vs = v[S2]
    return (v[0] + vs.mean()) / opt, (v[0] + (vs * (1 - (1 - 1 / m) ** (n - 1))).sum()) / opt

# ---- Fig 1: star curves (Experiment 1) ------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for ax, (d, title) in zip(axes, DISTS):
    rs = [r for r in R if r["dist"] == d]
    for key, col, lab in (("out-star_shared", OUT, "out-star"), ("in-star_shared", INN, "in-star")):
        a = np.array([r[key] for r in rs])
        ax.plot(G, np.median(a, 0), "o-", ms=3, color=col, label=lab)
        ax.fill_between(G, np.percentile(a, 10, 0), np.percentile(a, 90, 0), color=col, alpha=0.15)
    med = np.median([r["ratio"] for r in rs])
    ax.axvline(med, color="0.4", ls="--", lw=1)
    ax.text(med, 0.36, r" median $v_2/v_1$", fontsize=8, color="0.3")
    ax.invert_xaxis(); ax.set_title(title); ax.set_xlabel(r"$\gamma$ (left: greedy, right: random)")
    ax.set_ylim(0.35, 0.95); ax.grid(alpha=0.3)
axes[0].set_ylabel("ABRA score / OPT"); axes[0].legend(loc="lower right")
fig.tight_layout(); fig.savefig("figs/fig_stars.pdf"); plt.close(fig)

# ---- Fig 2: theorem formula vs simulation -----------------------------------
fo, so, fi, si = [], [], [], []
for r in R:
    v = make_values(r["dist"], np.random.default_rng([0, r["seed"]]))
    for k, g in enumerate(G):
        if v[1] / v[0] < g < 1.0:
            o, i = formula(v, g)
            fo.append(o); so.append(r["out-star_shared"][k]); fi.append(i); si.append(r["in-star_shared"][k])
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.scatter(fo, so, s=8, color=OUT, alpha=0.6, label="out-star")
ax.scatter(fi, si, s=8, color=INN, alpha=0.6, label="in-star")
ax.plot([0.3, 1], [0.3, 1], "k--", lw=1)
ax.set_xlabel("exact formula (Theorem 1)"); ax.set_ylabel("ABRA simulation")
ax.set_title(r"All 651 cases with $\gamma > v_2/v_1$", fontsize=10); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("figs/fig_theorem_check.pdf"); plt.close(fig)

# ---- Fig 3: split gamma bars (Experiment 2) ----------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.0))
labels, vals = [], [[], [], []]
for d, title in DISTS:
    rs = [r for r in R if r["dist"] == d]
    for star in ("out-star", "in-star"):
        sh = np.array([r[star + "_shared"] for r in rs]); sp = np.array([r[star + "_split"] for r in rs])
        vals[0].append(np.median(sh[:, 0])); vals[1].append(np.median(sh.max(1))); vals[2].append(np.median(sp.max(1)))
        labels.append(f"{title.split(' (')[0].replace(' values', '')}\n{star}")
x = np.arange(len(labels)); w = 0.27
for k, (lab, col) in enumerate([("everyone greedy", "#BFBFBF"), ("best shared $\\gamma$", "#7E9C9F"), ("center greedy, best leaves $\\gamma$", OUT)]):
    b = ax.bar(x + (k - 1) * w, vals[k], w, color=col, label=lab)
    ax.bar_label(b, fmt="%.2f", fontsize=7, padding=1)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.0); ax.set_ylabel("median score / OPT")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("figs/fig_split.pdf"); plt.close(fig)

# ---- Fig 4: best leaves gamma vs value ratios --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
for ax, star, ratio_name, ratio_fn in ((axes[0], "out-star", "$v_3/v_1$", lambda v: v[2] / v[0]),
                                      (axes[1], "in-star", "$v_5/v_2$", lambda v: v[4] / v[1])):
    for c, (d, title) in enumerate(DISTS):
        rs = [r for r in R if r["dist"] == d]
        xs, ys = [], []
        for r in rs:
            v = make_values(d, np.random.default_rng([0, r["seed"]]))
            curve = np.array(r[star + "_split"]); tied = G[curve >= curve.max() - 0.005]
            xs.append(ratio_fn(v)); ys.append(np.median(tied))
        ax.scatter(xs, ys, s=14, alpha=0.7, color=f"C{c}", label=title)
    ax.set_xlabel(ratio_name); ax.set_title(f"{star}: best leaves $\\gamma$ (center greedy)", fontsize=10)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
axes[0].set_ylabel(r"best leaves $\gamma$"); axes[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig_leaves.pdf"); plt.close(fig)

# ---- Fig 5: team size (Experiment 3) -----------------------------------------
rows = list(csv.DictReader(open("exp3_results.csv")))
T = {(r["dist"], int(r["n"]), int(r["seed"]), r["star"], float(r["gamma"])): r for r in rows}
ns = sorted({int(r["n"]) for r in rows}); seeds = sorted({int(r["seed"]) for r in rows})
gs = sorted({float(r["gamma"]) for r in rows}, reverse=True)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
for c, (d, title) in enumerate(DISTS):
    acc, worst, best = [], [], []
    for n in ns:
        ag = tot = 0
        for s in seeds:
            for g in gs:
                if g == 1.0: continue
                o = float(T[(d, n, s, "out-star", g)]["A"]); i = float(T[(d, n, s, "in-star", g)]["A"])
                if abs(o - i) <= 0.01: continue
                tot += 1; ag += (o > i) == (g <= float(T[(d, n, s, "out-star", g)]["v2_over_v1"]))
        acc.append(100 * ag / tot)
        worst.append(np.median([float(T[(d, n, s, "out-star", 1.0)]["worst_eq_formula"]) for s in seeds]))
        best.append(np.median([max(max(float(T[(d, n, s, st, g)]["A"]) for g in gs) for st in ("out-star", "in-star")) for s in seeds]))
    axes[0].plot(ns, acc, "o-", color=f"C{c}", label=title)
    axes[1].plot(ns, worst, "s--", color=f"C{c}", label=f"{title}: worst equilibrium")
    axes[1].plot(ns, best, "o-", color=f"C{c}", alpha=0.6, label=f"{title}: best star, best $\\gamma$")
axes[0].set_ylim(80, 101); axes[0].set_xlabel("number of agents $n$"); axes[0].set_ylabel("rule correct (%)")
axes[0].set_title(r"Rule: out-star wins iff $\gamma \leq v_2/v_1$", fontsize=10); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
axes[1].set_ylim(0, 1.02); axes[1].set_xlabel("number of agents $n$"); axes[1].set_ylabel("median score / OPT")
axes[1].set_title("Greedy worst case vs. best randomized", fontsize=10); axes[1].legend(fontsize=6); axes[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("figs/fig_teamsize.pdf"); plt.close(fig)
print("figures written")

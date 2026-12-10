"""Check the vectorized ABRA (used in exp1-3) against a plain one-agent-at-a-time loop."""
import numpy as np
from exp2 import make_values, abra_score, STARS, N, M

def abra_loop(values, links, gamma, rng, steps=20000, burn=2000):
    sees = [[j for (i, j) in links if i == a] for a in range(N)]
    choice = list(rng.integers(M, size=N)); opt = values[:N].sum()
    tot = cnt = 0
    for s in range(steps):
        i = rng.integers(N)
        taken = {choice[j] for j in sees[i]}
        u = [0.0 if t in taken else values[t] for t in range(M)]
        good = [t for t in range(M) if u[t] >= gamma * max(u) - 1e-12]
        choice[i] = good[rng.integers(len(good))]
        if s >= burn:
            tot += sum(values[t] for t in set(choice)); cnt += 1
    return tot / cnt / opt

rng = np.random.default_rng(7)
diffs = []
for seed in range(6):
    v = make_values(["uniform", "bigtarget", "exp"][seed % 3], np.random.default_rng([0, seed]))
    for star, links in STARS.items():
        for g in [1.0, 0.9, 0.7, 0.5, 0.3]:
            a = abra_score(v, links, [g] * N, rng, 100, 800, 200)
            b = abra_loop(v, links, g, rng)
            diffs.append(abs(a - b))
print(f"vectorized vs loop: {len(diffs)} settings, mean |diff| {np.mean(diffs):.4f}, max {np.max(diffs):.4f}")
reps = [abra_score(make_values("uniform", np.random.default_rng([0, 0])), STARS["out-star"], [0.9] * N, rng, 100, 800, 200) for _ in range(20)]
print(f"repeat noise (20 repeats, same setting): std {np.std(reps):.4f}")

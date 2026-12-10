"""star_curves.py: ABRA scores of the out-star and in-star for every gamma, with a shared gamma and with the center greedy.
Uses the same 30 seeds per value distribution as exp1-exp3. Output: star_curves.json (used by make_figures.py)."""
import json, multiprocessing as mp, numpy as np
from exp2 import make_values, abra_score, STARS, N
G = [1.0, 0.99, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
def job(t):
    d, s = t
    rng = np.random.default_rng([0, s]); v = make_values(d, rng)
    out = {"dist": d, "seed": s, "ratio": float(v[1]/v[0])}
    for star, links in STARS.items():
        out[star+"_shared"] = [abra_score(v, links, [g]*N, rng, 100, 800, 200) for g in G]
        out[star+"_split"] = [abra_score(v, links, [1.0]+[g]*(N-1), rng, 100, 800, 200) for g in G]
    return out
if __name__ == "__main__":
    tasks = [(d, s) for d in ["uniform", "bigtarget", "exp"] for s in range(30)]
    with mp.Pool(mp.cpu_count()) as p: res = p.map(job, tasks)
    json.dump({"G": G, "res": res}, open("star_curves.json", "w"))

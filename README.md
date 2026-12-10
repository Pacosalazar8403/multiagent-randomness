# When Does Randomness Help a Team?

Network direction and randomization in multiagent coverage.

Juan F. Salazar Cabrera, Department of Computer Science, University of Colorado Colorado Springs
Advisor: Dr. Philip N. Brown

## What this is

A team of agents (like drones) each picks one target, and a target's value only counts once.
A communication network decides who can see whom: an agent avoids targets it sees are taken
and ignores everyone it can't see. Agents move with ABRA: each turn, an agent accepts any target
worth at least gamma times its best option and picks one at random (gamma = 1 is fully greedy).

Main findings:

- Whether randomness helps depends on who is blind, not just how many links there are.
- For the out-star (center sees everyone) and the in-star (everyone sees the center), the
  out-star wins when gamma <= v2/v1 and the in-star wins otherwise (98% of 688 comparisons).
  The gamma > v2/v1 half is proven exactly in the report.
- Keeping the center greedy and letting the leaves randomize adds 21 to 31% of the optimal value.
- The rule holds for teams of 3 to 10 agents (91 to 100%).

## Setup

```
pip install -r requirements.txt
```

All scripts use fixed seeds, so results are reproducible. Every script that runs simulations
accepts `--quick` for a short test run.

## Scripts

| Script | What it does | Report section |
|---|---|---|
| `exp1.py` | 12 structured networks vs. random networks: pure NE, worst NE, worst sink equilibrium (WRO), and ABRA scores | Experiment 1 |
| `exp2.py` | Separate gamma for the center and the leaves of each star (15 x 15 grid) | Experiment 2 |
| `analyze_leaves.py` | Which value ratio predicts the leaves' best gamma (reads `exp2_results.csv`) | Experiment 2 |
| `exp3.py` | The star rule and worst equilibrium for teams of 3 to 10 agents | Experiment 3 |
| `star_curves.py` | Star scores for every gamma, used by the figures (writes `star_curves.json`) | Figures |
| `validate_abra.py` | Checks the vectorized ABRA against a plain loop and measures noise | Validation |
| `make_figures.py` | Makes every report figure in `figs/` from `star_curves.json` and `exp3_results.csv` | Figures |

`star_curves.json` and `exp3_results.csv` are included, so `python make_figures.py` works
without rerunning the simulations. `figs/fig_families.png` is the `exp1_uniform_figA.png`
output of `exp1.py`.

## Running everything

```
python exp1.py
python exp1.py --dist bigtarget
python exp1.py --dist exp
python exp2.py
python analyze_leaves.py
python exp3.py
python star_curves.py
python validate_abra.py
python make_figures.py
```

## Acknowledgments

Research was sponsored by the Army Research Office and was accomplished under Grant Number
W911NF-25-1-0239. The views and conclusions contained in this document are those of the
authors and should not be interpreted as representing the official policies, either expressed
or implied, of the Army Research Office or the U.S. Government.

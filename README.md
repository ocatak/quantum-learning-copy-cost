# The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?

Code for the paper by Ferhat Özgur Catak: Algorithms 1-5 on explicit operators and POVMs, and the simulations of
Section 6.

## Install and reproduce

```bash
pip install -e .[test]
python scripts/reproduce.py        # Section 6 end to end, about 6 minutes; writes results/*.json and figures/*.pdf
python -m pytest -q                # fast tests; `pytest -m slow` also reruns reproduce.py and checks bit-identity
```

All seeds are fixed; a rerun reproduces `results/` bit for bit.

## Notebooks

Run `pip install -e . jupyter` and open the notebooks in `notebooks/`. Notebooks 03–05 load the committed `results/*.json`
and redraw the paper figures in a few seconds; set `RERUN = True` in their first cell to recompute a section from scratch.

| Notebook | Content | Run time |
|---|---|---|
| `01_incompatibility_number.ipynb` | Algorithm 1 on qubit pairs, anticommuting blocks and the tilted family; κ, G and c(Δ) against the closed forms | about 2 min |
| `02_algorithms_on_operators.ipynb` | Algorithms 2–5 on explicit POVMs with Born-rule sampling (qubit pair, tilted family with K = 8) | about 3 min |
| `03_anticommuting_blocks.ipynb` | Section 6.1 and Fig. 1, with the numbers quoted in the paper and a fresh-seed spot check | seconds |
| `04_qubit_pairs.ipynb` | Section 6.2 and Fig. 2, ratios against Theorem 3, exact B_0.9 recomputed | seconds |
| `05_tilted_family.ipynb` | Section 6.3 and Fig. 3, scalings, worst-case excess risk, Algorithm 3, fresh-seed spot check | seconds |

## Paper to code

| Paper | Code |
|---|---|
| Algorithm 1 ComputeCover (SDP + covering LP) | `copycost.algorithms.compute_cover`, `joint_sharpness_sdp` |
| Algorithm 2 CoverLearner | `copycost.algorithms.cover_learner` |
| Algorithm 3 ContrastLearner | `copycost.algorithms.contrast_learner` (scheme: `random_pauli_scheme`, `scheme_cost`) |
| Algorithm 4 ContrastTest | `copycost.algorithms.contrast_test` |
| Algorithm 5 BanditSelect (MOSS) | `copycost.algorithms.bandit_select` |
| Families H_{m,G}, T_{K,eps}, qubit pairs, joint POVMs | `copycost.operators` |
| Section 6.1 and Fig. 1 (anticommuting blocks, `B_0.9 ~ 1507 G`, slopes 1500 +- 7 / 1498 +- 14, sequential halving) | `simulations.run_blocks` -> `results/blocks.json`, `figures/fig_scaling.pdf` |
| Section 6.2 and Fig. 2 (qubit pairs, ratios 0.0603 / 0.402 / 2.00, common-component instance) | `simulations.run_pairs` -> `results/pairs.json`, `figures/fig_pair_selection.pdf` |
| Section 6.3 and Fig. 3 (tilted family, B_0.9 for K = 4..20, worst-case excess risk, Algorithm 3 run) | `simulations.run_tilted` -> `results/tilted.json`, `figures/fig_tilted.pdf` |
| Every number quoted in Section 6 | `tests/test_reproduce.py` (`section6_numbers`) |

The simulations draw outcome counts from the exact outcome laws; `tests/` checks these laws against Born-rule
sampling on explicit operators and against Algorithms 2-4.

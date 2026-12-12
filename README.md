<div align="center">

# The Copy Cost of Incompatibility

### How Many Quantum Samples Does Model Selection Need?

**Ferhat Özgur Catak** · University of Stavanger

**[Read the paper (PDF)](paper/catak2026-copy-cost-of-incompatibility.pdf)** · arXiv version in moderation

[![Paper](https://img.shields.io/badge/paper-PDF-333333)](paper/catak2026-copy-cost-of-incompatibility.pdf)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v2.0.0-555555)](https://github.com/ocatak/quantum-learning-copy-cost/releases/tag/v2.0.0)
[![Tests](https://img.shields.io/badge/tests-pytest-555555?logo=pytest&logoColor=white)](tests/)
[![Reproducible](https://img.shields.io/badge/results-bit--identical-555555)](scripts/reproduce.py)

</div>

---

This repository contains the code behind the paper: Algorithms 1–6 implemented line by line on explicit operators and
POVMs, the exact simulations of Section 6, and notebooks that walk through every experiment.

**The question.** Picking the best of $K$ classical models costs only $\log K$ in sample complexity, because every model
can be run on every held-out example. On quantum data this fails: reading a quantum sample destroys it, and incompatible
measurements cannot both be run exactly on the same copy. How many copies $B$ does a learner need to select the best of
$K$ binary predictors?

**The answer, in three numbers.** For a family of candidate observables,

$$\max_{i,j}\lVert D_{ij}\rVert^2 \;\le\; c(\Delta) \;\le\; \kappa \;\le\; G ,$$

where $G$ is the number of groups of mutually compatible candidates, $\kappa$ is the **incompatibility number** (the copy
overhead of estimating every candidate's risk), and $c(\Delta)$ is the **contrast cost** (the cost of estimating only the
differences between candidates). Estimation pays $\kappa$; selection needs only the contrasts, which can be far cheaper.

<p align="center">
  <img src="figures/fig_tilted.png" width="760" alt="Figure 3: tilted family. (a) copies needed against K for grouped, kappa-cover and contrast learners; (b) worst-case excess risk against the budget, above the lower bound of Theorem 4(iii).">
</p>
<p align="center"><sub><b>Figure 3 of the paper.</b> On the tilted family every pair of candidates is incompatible (G = K), yet
the contrast learner needs about K log K copies while grouping needs about K³ log K, and no adaptive single-copy learner can
enter the shaded region.</sub></p>

## Contents

- [Paper](#paper)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Notebooks](#notebooks)
- [From the paper to the code](#from-the-paper-to-the-code)
- [Repository structure](#repository-structure)
- [Testing](#testing)
- [Citation](#citation)

## Paper

The full paper is in [`paper/catak2026-copy-cost-of-incompatibility.pdf`](paper/catak2026-copy-cost-of-incompatibility.pdf) (18 pages, the version submitted to arXiv). The arXiv link will be added here once the preprint is announced.

## Installation

Python 3.11 or later is required.

```bash
git clone https://github.com/ocatak/quantum-learning-copy-cost.git
cd quantum-learning-copy-cost
pip install -e ".[test]"          # add jupyter to run the notebooks: pip install -e ".[test]" jupyter
```

The dependencies are [NumPy, SciPy, CVXPY and Matplotlib](requirements.txt); the exact versions used for the paper are
pinned in [`requirements.txt`](requirements.txt).

## Quick start

Compute the incompatibility number of two qubit observables at 20° with Algorithm 1:

```python
import numpy as np
from copycost import operators as op, algorithms as al

A = op.pair_observables(20)               # A = a·σ and A' = a'·σ, 20° apart
cover = al.compute_cover(A)                # Algorithm 1: semidefinite programs + covering LP
eta, _ = al.joint_sharpness_sdp(A)         # largest joint sharpness of the pair

print(f"kappa = {cover.kappa_w:.4f}")      # 1.3420 = 1 + sin 20°
print(f"eta*  = {eta:.4f}")                # 0.8632 = 1 / (cos 10° + sin 10°)
```

Selecting between the two needs only their contrast $D = (A - A')/2$, whose cost is $\sin^2 10° \approx 0.030$, about
44 times less than $\kappa$.

## Reproducing the paper

A single script regenerates every result file and figure of Section 6:

```bash
python scripts/reproduce.py                  # all of Section 6, about 6 minutes on one laptop core
python scripts/reproduce.py tilted           # one part: blocks (6.1), pairs (6.2), tilted (6.3) or blocks_adaptive
python scripts/reproduce.py --figures-only   # redraw the figures from results/ without recomputing
```

| Section | Experiment | Result file | Figure |
|---|---|---|---|
| 6.1 | Anticommuting blocks $H_{m,G}$, $K = 90$ | [`results/blocks.json`](results/blocks.json) | [`fig_scaling.pdf`](figures/fig_scaling.pdf) |
| 6.1 | Block learner (Algorithm 6) against the cover learner on $H_{m,G}$ | [`results/blocks_adaptive.json`](results/blocks_adaptive.json) | [`fig_blocks_adaptive.pdf`](figures/fig_blocks_adaptive.pdf) |
| 6.2 | Two qubit observables at angle $\theta$ | [`results/pairs.json`](results/pairs.json) | [`fig_pair_selection.pdf`](figures/fig_pair_selection.pdf) |
| 6.3 | Tilted family $T_{K,\varepsilon}$, $K = 4,\dots,20$ | [`results/tilted.json`](results/tilted.json) | [`fig_tilted.pdf`](figures/fig_tilted.pdf) |

All seeds are fixed, so a rerun reproduces [`results/`](results/) bit for bit. The simulations draw outcome counts from
the exact outcome laws of the measurements; the tests check these laws against Born-rule sampling on explicit operators.

## Notebooks

The [`notebooks/`](notebooks/) folder walks through the experiments with saved outputs, so they can be read directly on
GitHub. Notebooks 03–05 load the committed results and redraw the paper figures in seconds; set `RERUN = True` in their
first cell to recompute a section from scratch.

| # | Notebook | Content | Run time |
|---|---|---|---|
| 01 | [Incompatibility number](notebooks/01_incompatibility_number.ipynb) | Algorithm 1 on qubit pairs, anticommuting blocks and the tilted family; $\kappa$, $G$ and $c(\Delta)$ against the closed forms | ~2 min |
| 02 | [Algorithms on operators](notebooks/02_algorithms_on_operators.ipynb) | Algorithms 2–5 on explicit POVMs with Born-rule sampling (qubit pair; tilted family, $K = 8$) | ~3 min |
| 03 | [Anticommuting blocks](notebooks/03_anticommuting_blocks.ipynb) | Section 6.1 and Fig. 1, the numbers quoted in the paper, a fresh-seed spot check | seconds |
| 04 | [Qubit pairs](notebooks/04_qubit_pairs.ipynb) | Section 6.2 and Fig. 2, ratios against Theorem 3, exact $B_{0.9}$ recomputed | seconds |
| 05 | [Tilted family](notebooks/05_tilted_family.ipynb) | Section 6.3 and Fig. 3, scalings, worst-case excess risk, Algorithm 3, a fresh-seed spot check | seconds |

## From the paper to the code

Links point to release `v2.0.0`, the version cited in the paper.

**Algorithms** — [`src/copycost/algorithms.py`](src/copycost/algorithms.py)

| Paper | Function |
|---|---|
| Algorithm 1 · ComputeCover (SDP + covering LP) | [`compute_cover`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L156), [`joint_sharpness_sdp`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L121) |
| Algorithm 2 · CoverLearner | [`cover_learner`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L195) |
| Algorithm 3 · ContrastLearner | [`contrast_learner`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L240), with the scheme [`random_pauli_scheme`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L217) and its cost [`scheme_cost`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L233) |
| Algorithm 4 · ContrastTest | [`contrast_test`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L264) |
| Algorithm 5 · BanditSelect (MOSS) | [`bandit_select`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L282) |
| Algorithm 6 · BlockSelect (one MOSS bandit per block, then the block winners) | [`block_select`](src/copycost/algorithms.py), with [`commuting_joint_povm`](src/copycost/algorithms.py) (added after release `v2.0.0`) |

**Families of observables** — [`src/copycost/operators.py`](src/copycost/operators.py)

| Paper | Function |
|---|---|
| Anticommuting blocks $H_{m,G}$ and their joint POVM | [`block_family`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L62), [`joint_povm`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L81) |
| Qubit pairs and the threshold joint POVM | [`pair_observables`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L109), [`pair_joint_povm`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L121) |
| Tilted family $T_{K,\varepsilon}$ and the $\kappa$-cover measurement | [`tilted_family`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L152), [`kappa_cover_povm`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/operators.py#L176) |

**Simulations of Section 6** — [`src/copycost/simulations.py`](src/copycost/simulations.py), figures in [`src/copycost/figures.py`](src/copycost/figures.py)

| Paper | Function | Headline numbers |
|---|---|---|
| Section 6.1, Fig. 1 | [`run_blocks`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/simulations.py#L138) | $B_{0.9} \approx 1507\,G$; slopes $1500 \pm 7$ (grouped) and $1498 \pm 14$ (joint) |
| Section 6.2, Fig. 2 | [`run_pairs`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/simulations.py#L338) | ratios to the ideal learner at 20°: 0.0603 (contrast), 0.402 (joint), 2.00 (grouped) |
| Section 6.3, Fig. 3 | [`run_tilted`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/simulations.py#L487) | grouping needs 409× more copies than contrasts at $K = 20$ |
| Section 6.1, block learner | [`run_blocks_adaptive`](src/copycost/simulations.py) (added after release `v2.0.0`) | at $K = 90$ Algorithm 6 needs 1.7 to 2.3 times the copies of the cover learner, and fewer than the cover learner from $K = 9 \times 10^5$ at $G = 3$; with the block winners drawn from all rounds instead of the last half it needs 5.1 to 11.9 times |
| Every number in Section 6 | [`section6_numbers`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/tests/test_reproduce.py#L24) | checked against the committed results |

## Repository structure

```text
quantum-learning-copy-cost/
├── src/copycost/          the package
│   ├── operators.py       Pauli strings, the families H_{m,G}, T_{K,eps}, qubit pairs, joint POVMs
│   ├── algorithms.py      Algorithms 1–6 with Born-rule sampling
│   ├── simulations.py     exact simulations of Section 6
│   ├── figures.py         the paper figures
│   └── style.py           grayscale Matplotlib style
├── paper/                 the paper (PDF)
├── scripts/reproduce.py   regenerates results/ and figures/
├── notebooks/             five walkthrough notebooks with saved outputs
├── results/               the JSON results quoted in the paper
├── figures/               the paper figures (PDF)
└── tests/                 unit tests and the Section 6 reproduction check
```

| Path | Description |
|---|---|
| [`paper/`](paper/) | The paper: [`catak2026-copy-cost-of-incompatibility.pdf`](paper/catak2026-copy-cost-of-incompatibility.pdf) |
| [`src/copycost/`](src/copycost/) | The Python package `copycost` |
| [`scripts/reproduce.py`](scripts/reproduce.py) | End-to-end reproduction of Section 6 |
| [`notebooks/`](notebooks/) | Walkthrough notebooks |
| [`results/`](results/) | Committed results: [`blocks.json`](results/blocks.json), [`pairs.json`](results/pairs.json), [`tilted.json`](results/tilted.json) |
| [`figures/`](figures/) | Paper figures: [`fig_scaling.pdf`](figures/fig_scaling.pdf), [`fig_pair_selection.pdf`](figures/fig_pair_selection.pdf), [`fig_tilted.pdf`](figures/fig_tilted.pdf) |
| [`tests/`](tests/) | [`test_operators.py`](tests/test_operators.py), [`test_algorithms.py`](tests/test_algorithms.py), [`test_simulations.py`](tests/test_simulations.py), [`test_reproduce.py`](tests/test_reproduce.py) |
| [`pyproject.toml`](pyproject.toml) · [`requirements.txt`](requirements.txt) | Package metadata and pinned dependencies |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

## Testing

```bash
python -m pytest -q          # fast tests
python -m pytest -m slow     # also reruns reproduce.py and checks that every result is bit-identical
```

The fast tests check the operators and POVMs, Algorithms 1–5 against Born-rule sampling, the exact outcome laws used by
the simulations, and every number quoted in Section 6 against [`results/`](results/).

## Citation

If you use this code, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{catak2026copycost,
  author = {Catak, Ferhat {\"O}zgur},
  title  = {The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?},
  year   = {2026},
  note   = {Preprint, submitted to arXiv},
  url    = {https://github.com/ocatak/quantum-learning-copy-cost/blob/main/paper/catak2026-copy-cost-of-incompatibility.pdf}
}
```

## Contact

Ferhat Özgur Catak · University of Stavanger · [f.ozgur.catak@uis.no](mailto:f.ozgur.catak@uis.no)

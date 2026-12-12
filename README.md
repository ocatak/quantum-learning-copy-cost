# The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?

Python code, simulations and notebooks for the paper by **Ferhat Özgur Catak** (University of Stavanger) on the sample
complexity of model selection from quantum data.

[![Paper](https://img.shields.io/badge/paper-PDF-333333)](paper/catak2026-copy-cost-of-incompatibility.pdf)
[![Preprint DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25124764-555555)](https://doi.org/10.5281/zenodo.25124764)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-2.1.0-555555)](https://github.com/ocatak/quantum-learning-copy-cost/tags)
[![Tests](https://img.shields.io/badge/tests-pytest-555555?logo=pytest&logoColor=white)](tests/)
[![Seeds](https://img.shields.io/badge/results-fixed%20seeds-555555)](scripts/reproduce.py)

**[Read the paper (PDF)](paper/catak2026-copy-cost-of-incompatibility.pdf)** ·
**[Preprint on Zenodo](https://doi.org/10.5281/zenodo.25124764)** · arXiv version in moderation

## Summary

A learner has `B` copies of labelled quantum states and `K` candidate measurements, each of which predicts the label.
It wants to select the candidate with the smallest error. With classical data this costs about `log K` examples, because
every model can be run on every example. With quantum data two incompatible measurements cannot both be run exactly on
the same copy, so the learner has to decide how to spend each copy. The paper asks how many copies are needed, and this
repository contains everything needed to check and reproduce its algorithms and simulations.

The code covers:

- **Algorithms 1 to 6** of the paper, implemented line by line on explicit operators and POVMs with Born-rule sampling.
- **The simulations of Section 6**, with fixed seeds, the stored results and the scripts that redraw every figure.
- **Five notebooks** that walk through the experiments, readable directly on GitHub.

**Keywords:** quantum learning theory, quantum machine learning, sample complexity, copy complexity, model selection,
incompatible observables, joint measurability, POVM, single-copy measurements, shadow tomography, classical shadows,
best-arm identification, multi-armed bandits, minimax rates, semidefinite programming.

## Main results in plain words

Notation: `K` candidates, `B` copies, `G` groups of mutually compatible candidates, failure probability `delta`. The
excess risk is the gap in error probability between the selected candidate and the best one.

1. **Estimating every candidate.** An *incompatibility number* `kappa`, with `1 <= kappa <= G`, is a copy overhead at
   which the risk of every candidate can be estimated. It is computed by semidefinite programs and one covering linear
   program (Algorithm 1). Empirical risk minimisation on the resulting schedule has excess risk at most
   `2 sqrt(kappa log(2K/delta) / B)` with probability `1 - delta` (Algorithm 2).
2. **Anticommuting blocks.** For blocks of `G` pairwise anticommuting Pauli observables, `kappa = G`, and every
   non-adaptive single-copy learner needs order `G log K / alpha^2` copies for excess risk `alpha`. Incompatibility
   multiplies the classical sample complexity by `G`.
3. **Selection needs only differences.** The risk difference of two candidates is the expectation of one observable,
   their *contrast* `D = (A_i - A_j)/2`. For two qubit observables at angle `theta`, selection costs
   `sin^2(theta/2)`, while estimating both costs `kappa = 1 + sin(theta)`. At 20 degrees this is a factor of about 44.
4. **The tilted family.** `K` observables that are pairwise incompatible (`G = K`) but, for a small tilt angle `eps`,
   almost free to estimate jointly (`kappa` close to 1). Every adaptive single-copy learner still has expected excess risk at least
   `(sin(eps)/16) sqrt(K/B)`, so the cost of selection is set by the contrasts and not by `kappa` or `G`.
5. **Three numbers.** For every family, `max ||D_ij||^2 <= c(Delta) <= kappa <= G`, where the *contrast cost*
   `c(Delta)` is the cost of estimating all contrasts from one single-copy measurement.
6. **Adaptive selection on blocks (version 2.1.0).** Algorithm 6 runs one bandit per block on the same copies and then
   compares the block winners. It belongs to the journal version of the paper, which is in preparation. In simulation
   at `K = 90` it needs 1.7 to 2.3 times the copies of the non-adaptive cover learner, and fewer copies from
   `K = 9 x 10^5` on at `G = 3`.

In formulas:

$$\max_{i,j}\lVert D_{ij}\rVert^2 \;\le\; c(\Delta) \;\le\; \kappa \;\le\; G .$$

<p align="center">
  <img src="figures/fig_tilted.png" width="760" alt="Figure of the tilted family of quantum observables. Left: number of copies needed for 90 percent success against the number of candidates K, for the grouped learner, the joint-measurement learner and the contrast learner. Right: worst-case expected excess risk against the copy budget, with the region excluded by the lower bound for adaptive single-copy learners.">
</p>
<p align="center"><sub><b>The tilted family.</b> Every pair of candidates is incompatible (G = K), yet the contrast
learner needs about K log K copies while grouping needs about K³ log K, and no adaptive single-copy learner can enter
the shaded region.</sub></p>

## Questions this repository answers

**How many copies of a quantum state does it take to select the best of K measurements?**
It depends on how incompatible the candidates are and on what has to be learned. Estimating every candidate's risk
costs a factor `kappa` between 1 and `G` over the classical `log K`. Selecting the best one needs only the differences
between candidates, which can be much cheaper. See [Main results in plain words](#main-results-in-plain-words).

**How do I compute the incompatibility number of a set of observables?**
Call `copycost.algorithms.compute_cover(A)` with a list of binary observables (Hermitian matrices that square to the
identity). See [Quick start](#quick-start).

**What is the difference between estimating and selecting?**
Estimating means learning the risk of every candidate. Selecting means finding the best candidate. The second task
needs only the signs of risk differences, as in an A/B test, and on quantum data a risk difference can be measured
directly as one observable.

**Does adaptivity help?**
On the tilted family even adaptive single-copy learners cannot go below the bound in point 4, so adaptivity gains at
most a logarithmic factor there. On anticommuting blocks an adaptive learner can search the blocks in parallel
(Algorithm 6); the simulation in
[`results/blocks_adaptive.json`](results/blocks_adaptive.json) shows when this pays off.

**Can the figures and numbers of the paper be reproduced?**
Yes. `python scripts/reproduce.py` regenerates the result files and figures in about ten minutes on a laptop. See
[Reproducing the paper](#reproducing-the-paper).

**Is quantum hardware needed?**
No. Everything runs as classical simulation with NumPy, SciPy, CVXPY and Matplotlib.

## Terms

| Term | Meaning |
|---|---|
| Copy | One sample of a quantum state. The learner applies one measurement to it. |
| Binary observable | A Hermitian matrix `A` with `A^2 = I`. Measuring it returns +1 or -1. Each candidate predictor is one. |
| Compatible candidates | Observables that commute, so that one copy gives exact outcomes for all of them. |
| Cover number `G` | The smallest number of groups of pairwise commuting candidates. |
| Joint measurement, sharpness `eta` | One POVM that reads several incompatible observables on the same copy with added noise. |
| Incompatibility number `kappa` | The value of a covering linear program over joint measurements. `1 <= kappa <= G`. |
| Contrast `D_ij` | The observable `(A_i - A_j)/2`, whose expectation is the risk difference of candidates `i` and `j`. |
| Contrast cost `c(Delta)` | The smallest worst-case second moment with which one single-copy measurement estimates all contrasts. |
| Single-copy learner | A learner that measures one copy at a time, with no quantum memory. Adaptive if later measurements may depend on earlier outcomes. |
| `B_0.9` | The number of copies at which a learner selects the best candidate with probability 0.9. |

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

F. Ö. Catak, "The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?", preprint, 2026.

- PDF in this repository: [`paper/catak2026-copy-cost-of-incompatibility.pdf`](paper/catak2026-copy-cost-of-incompatibility.pdf) (18 pages, the version submitted to arXiv).
- Preprint on Zenodo: [doi.org/10.5281/zenodo.25124764](https://doi.org/10.5281/zenodo.25124764).
- The arXiv link will be added here once the preprint is announced.

## Installation

Python 3.11 or later is required. The versions pinned in `requirements.txt` need Python 3.12 or later.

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
python scripts/reproduce.py                  # all of Section 6, about 10 minutes on one laptop core
python scripts/reproduce.py tilted           # one part: blocks (6.1), pairs (6.2), tilted (6.3) or blocks_adaptive
python scripts/reproduce.py --figures-only   # redraw the figures from results/ without recomputing
```

| Section | Experiment | Result file | Figure |
|---|---|---|---|
| 6.1 | Anticommuting blocks $H_{m,G}$, $K = 90$ | [`results/blocks.json`](results/blocks.json) | [`fig_scaling.pdf`](figures/fig_scaling.pdf) |
| 6.1 | Block learner (Algorithm 6) against the cover learner on $H_{m,G}$ | [`results/blocks_adaptive.json`](results/blocks_adaptive.json) | [`fig_blocks_adaptive.pdf`](figures/fig_blocks_adaptive.pdf) |
| 6.2 | Two qubit observables at angle $\theta$ | [`results/pairs.json`](results/pairs.json) | [`fig_pair_selection.pdf`](figures/fig_pair_selection.pdf) |
| 6.3 | Tilted family $T_{K,\varepsilon}$, $K = 4,\dots,20$ | [`results/tilted.json`](results/tilted.json) | [`fig_tilted.pdf`](figures/fig_tilted.pdf) |

All seeds are fixed, but floating-point results depend on the platform. A rerun on Linux (x86-64) reproduced the
numbers stored in [`results/`](results/) up to the last digit of three fitted slopes. On macOS with Apple silicon some
values differ in the last digit, and a Monte Carlo bisection can then move by about 1% (for example 261 instead of 264
copies). The simulations
draw outcome counts from the exact outcome laws of the measurements; the tests check these laws against Born-rule
sampling on explicit operators.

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

Links with line numbers point to release `v2.0.0`, the version cited in the preprint. Algorithm 6 and the block-learner
simulation were added in version 2.1.0.

**Algorithms** — [`src/copycost/algorithms.py`](src/copycost/algorithms.py)

| Paper | Function |
|---|---|
| Algorithm 1 · ComputeCover (SDP + covering LP) | [`compute_cover`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L156), [`joint_sharpness_sdp`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L121) |
| Algorithm 2 · CoverLearner | [`cover_learner`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L195) |
| Algorithm 3 · ContrastLearner | [`contrast_learner`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L240), with the scheme [`random_pauli_scheme`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L217) and its cost [`scheme_cost`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L233) |
| Algorithm 4 · ContrastTest | [`contrast_test`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L264) |
| Algorithm 5 · BanditSelect (MOSS) | [`bandit_select`](https://github.com/ocatak/quantum-learning-copy-cost/blob/v2.0.0/src/copycost/algorithms.py#L282) |
| Algorithm 6 · BlockSelect (one MOSS bandit per block, then the block winners) | [`block_select`](src/copycost/algorithms.py), with [`commuting_joint_povm`](src/copycost/algorithms.py) (version 2.1.0) |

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
| Section 6.1, block learner | [`run_blocks_adaptive`](src/copycost/simulations.py) (version 2.1.0) | at $K = 90$ Algorithm 6 needs 1.7 to 2.3 times the copies of the cover learner, and fewer than the cover learner from $K = 9 \times 10^5$ at $G = 3$; with the block winners drawn from all rounds instead of the last half it needs 5.1 to 11.9 times |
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
| [`results/`](results/) | Committed results: [`blocks.json`](results/blocks.json), [`blocks_adaptive.json`](results/blocks_adaptive.json), [`pairs.json`](results/pairs.json), [`tilted.json`](results/tilted.json) |
| [`figures/`](figures/) | Paper figures: [`fig_scaling.pdf`](figures/fig_scaling.pdf), [`fig_blocks_adaptive.pdf`](figures/fig_blocks_adaptive.pdf), [`fig_pair_selection.pdf`](figures/fig_pair_selection.pdf), [`fig_tilted.pdf`](figures/fig_tilted.pdf) |
| [`tests/`](tests/) | [`test_operators.py`](tests/test_operators.py), [`test_algorithms.py`](tests/test_algorithms.py), [`test_simulations.py`](tests/test_simulations.py), [`test_reproduce.py`](tests/test_reproduce.py) |
| [`pyproject.toml`](pyproject.toml) · [`requirements.txt`](requirements.txt) | Package metadata and pinned dependencies |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

## Testing

```bash
python -m pytest -q          # fast tests
python -m pytest -m slow     # also reruns reproduce.py and compares every result with results/
```

The fast tests check the operators and POVMs, Algorithms 1–6 against Born-rule sampling, the exact outcome laws used by
the simulations, and every number quoted in Section 6 against [`results/`](results/). Two of the fast tests and the slow
test compare digit by digit, so they can fail on a platform other than the one that produced the results; see
[Reproducing the paper](#reproducing-the-paper).

## Citation

If you use this code, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

> F. Ö. Catak, "The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?", preprint,
> Zenodo, 2026. https://doi.org/10.5281/zenodo.25124764

```bibtex
@misc{catak2026copycost,
  author = {Catak, Ferhat {\"O}zgur},
  title  = {The Copy Cost of Incompatibility: How Many Quantum Samples Does Model Selection Need?},
  year   = {2026},
  note   = {Preprint, Zenodo},
  doi    = {10.5281/zenodo.25124764},
  url    = {https://doi.org/10.5281/zenodo.25124764}
}
```

## Contact

Ferhat Özgur Catak · University of Stavanger · [f.ozgur.catak@uis.no](mailto:f.ozgur.catak@uis.no)

<div align="center">

# The Copy Cost of Incompatibility: Minimax Bounds for Supervised Quantum Learning with Single-Copy Measurements

### How many quantum state copies does it cost to select among incompatible observables?

**Code and data for the preprint: joint-measurability thresholds, the incompatibility number, contrast-based selection, and noisy Qiskit simulations of the joint measurements.**

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-2.6-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![Qiskit Aer](https://img.shields.io/badge/Qiskit%20Aer-0.18-6929C4)](https://github.com/Qiskit/qiskit-aer)
[![CVXPY](https://img.shields.io/badge/CVXPY-SDP-1f6feb)](https://www.cvxpy.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)](notebooks/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Reproducible](https://img.shields.io/badge/results-reproducible-2ea44f)](#reproducibility)

[Overview](#overview) •
[Results](#results) •
[Quick start](#quick-start) •
[Notebooks](#notebooks) •
[Repository layout](#repository-layout) •
[FAQ](#faq) •
[Citation](#citation)

</div>

---

## Overview

A learner that receives labelled quantum states and must select the best of many candidate observables faces a basic
problem: **incompatible observables cannot be measured sharply on the same copy**. The classical answer is
to split the copies into groups of compatible observables (measurement contexts). The quantum alternative is
a **joint unsharp measurement** (a POVM that reads every observable with reduced sharpness η on every copy).

This repository contains the code behind the preprint *The Copy Cost of Incompatibility: Minimax Bounds for
Supervised Quantum Learning with Single-Copy Measurements*. The numerics cover:

* the **incompatibility number κ**: the value of a covering linear program. Weights w_C ≥ 0 on groups C must give
  every observable Σ_{C∋k} w_C η\*(C)² ≥ 1, and κ is the smallest total weight Σ_C w_C. Here η\*(C) is the
  joint-measurability threshold of group C, computed by **semidefinite programming (SDP)**. κ is the cost of
  estimating *every* candidate's risk with binary-outcome joint measurements, which is what empirical risk
  minimisation on a measurement schedule pays. With commuting groups only, the program is the fractional chromatic
  number of the conflict graph, so 1 ≤ κ ≤ G, the number of compatible measurement contexts;
* **selection needs only contrasts.** Choosing the best candidate needs the differences μ_k − μ_l, which can be much
  cheaper to estimate than all μ_k (experiments E1–E3 of the code, which are Q5–Q7 of the paper; notebook 6):
  * a **qubit pair** at angle θ: a sharp measurement along a − a′ estimates μ_A − μ_A′ with per-copy variance
    4 sin²(θ/2), against 4 sin(θ/2)(cos(θ/2) + sin(θ/2)) for the joint POVM, 4 for grouping and 2 for independent ideal
    readings (E1);
  * the **tilted family** A_k = cos ε Z₀ + sin ε P_k (ε = 1/K): a uniformly random sharp P_k needs about K log K / t²
    copies, sharp grouping about K log K/(t sin ε)², and the κ-cover measurement (κ ≤ (cos ε + √K sin ε)² → 1) lies in
    between (E2, with the lower bound (sin ε/8)√(K/B) of Theorem 5(iii) of the paper). The median-of-means contrast
    learner analysed in the paper (Algorithm 5) is simulated as well;
  * **coplanar directions** (L per qubit): worst-case second moment L for grouping, 1/η\*_L² for the joint POVM read
    out as binary outcomes (9/4 at L = 3; κ = L² sin²(π/2L) for L = 2…8 from the SDP of every subset and the covering
    LP), and 2 for a random-direction linear estimator, for every L (E3). A convex
    program (`copycost.estimation_cost`) shows that all three measurements reach 2 when the post-processing is linear
    and unrestricted;
* **anticommuting Pauli blocks** of size G: κ = G, and the matching single-copy lower bounds;
* the joint POVMs implemented as **randomized single-qubit basis measurements**, simulated with the calibration-based
  noise model of a 156-qubit IBM Heron r2 device, including **readout-error calibration**.

```mermaid
flowchart LR
    A["Incompatible observables<br/>A₁ … A_G"] --> B{"How to measure<br/>on one copy?"}
    B -->|"sharp grouping<br/>(G contexts)"| C["cost ∝ cover number G"]
    B -->|"joint unsharp POVM<br/>sharpness η*"| D["cost ∝ κ = min Σ w_C<br/>s.t. Σ w_C η*(C)² ≥ 1"]
    D --> E["Anticommuting block:<br/>κ = G (matching lower bound)"]
    D --> F["Qubit pair at angle θ:<br/>κ = 1 + sin θ &lt; 2"]
    A --> H{"Select the best?"}
    H -->|"estimate contrasts<br/>μ_k − μ_l only"| I["qubit pair: variance 4 sin²(θ/2)<br/>tilted family: K log K / t²"]
    D --> G["Randomized basis circuits<br/>+ readout calibration<br/>(noisy Qiskit simulation)"]
```

## Results

Every table and figure of the paper that comes from a computation is regenerated by the notebooks.

<table>
<tr>
<td width="50%"><img src="figures/fig_scaling.png" alt="Probability of selecting the best candidate versus copy budget for anticommuting blocks; curves collapse when the budget is normalized by G log K"></td>
<td width="50%"><img src="figures/fig_b90.png" alt="Copies needed for 90 percent success grow linearly with the number of incompatible contexts G"></td>
</tr>
<tr>
<td><b>Selection on anticommuting blocks.</b> Grouped sharp contexts and the joint POVM are indistinguishable;
all curves collapse under the normalization B ε²/(G log K).</td>
<td><b>Copies for 90% success.</b> Linear in G for both non-adaptive learners; sequential halving (adaptive) is
more expensive.</td>
</tr>
<tr>
<td><img src="figures/fig_pairs.png" alt="Joint measurability threshold of two qubit observables versus angle, and copy cost of grouped versus joint measurement"></td>
<td><img src="figures/fig_noisy_sim.png" alt="Effective sharpness of the joint POVM marginals in a noisy circuit simulation with readout calibration"></td>
</tr>
<tr>
<td><b>Weakly incompatible qubit pairs.</b> SDP thresholds match the closed form 1/(cos θ/2 + sin θ/2); the joint
POVM follows κ(θ) = 1 + sin θ ≤ 2 (equality only at θ = 90°) for estimating both correlations.</td>
<td><b>Noisy circuit simulation.</b> Randomized-basis circuits realise the target sharpness; readout noise
rescales it by 1 − p₀₁ − p₁₀, and calibration removes the rescaling.</td>
</tr>
</table>

| Table | Content | Notebook | Output |
|---|---|---|---|
| Paper (v2) | Content | Notebook | Output |
|---|---|---|---|
| Table 3 | SDP joint-measurability thresholds vs. closed forms, incompatibility numbers κ | 01 | `results/table1_sdp.tex` |
| Figs. 2, 3 | Selection on anticommuting blocks (Q2) | 02 | `results/sim_anticommuting.json`, `figures/fig_scaling.pdf`, `fig_b90.pdf` |
| Fig. 4 | Qubit pairs: thresholds, estimation of all correlations (Q1, Q4) | 01, 03 | `results/sim_pairs.json`, `figures/fig_pairs.pdf` |
| Table 4, Fig. 5 | Q5 (code: E1) pair selection: exact per-copy variances, B₀.₉ of four learners | 06 | `results/e1_pair_selection.json`, `figures/fig_pair_selection.pdf` |
| Table 5, Fig. 6 | Q6 (code: E2) tilted family: B₀.₉ vs K (incl. Algorithm 5), Theorem 5(iii) check, worst-case excess risk | 06 | `results/e2_tilted.json`, `figures/fig_tilted.pdf` |
| Fig. 7 | Q7 (code: E3) coplanar family: second moments (closed form, convex program, Monte Carlo), κ for L = 2…8, selection | 06 | `results/e3_coplanar.json`, `figures/fig_coplanar.pdf` |
| Table 7 | Tomographic sharpness of the pair POVM, raw and calibrated (noise model, qubit 72) | 04 | `results/table2_noisysim.tex` |
| Table 8 | Effect of asymmetric readout error and of symmetric vs. full calibration | 04 | `results/table3_asym.tex` |
| Fig. 8 | Noisy circuit simulation of the joint measurements (App. D) | 04 | `figures/fig_noisy_sim.pdf` |

Numbers refer to v2 of the preprint (this branch, tag `v1.1.0`). The output file names `table1_sdp.tex`,
`table2_noisysim.tex` and `table3_asym.tex` are kept from v1 so that old links still work.

## Quick start

```bash
git clone https://github.com/ocatak/quantum-learning-copy-cost.git
cd quantum-learning-copy-cost
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
jupyter lab notebooks/
```

Run all notebooks from the command line (about 15–20 minutes on a 2-core machine):

```bash
cd notebooks
for nb in 0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
```

## Notebooks

| # | Notebook | What it computes | Run time |
|---|---|---|---|
| 1 | [`01_operators_and_sdp_thresholds`](notebooks/01_operators_and_sdp_thresholds.ipynb) | Machine-precision checks of the joint POVM (positivity, completeness, marginals, Born rule) for G ≤ 9; SDP thresholds η\* for anticommuting blocks and qubit pairs (**Table 3**) | < 1 min |
| 2 | [`02_anticommuting_selection`](notebooks/02_anticommuting_selection.ipynb) | Monte Carlo selection on hard instances (K = 90, ε = 0.1): grouped contexts, joint POVM, sequential halving (**Figs. 2, 3**) | ~1 min |
| 3 | [`03_qubit_pairs`](notebooks/03_qubit_pairs.ipynb) | **Estimation** (not selection): copies needed to estimate all correlations of 10 qubit pairs vs. angle θ (**Fig. 4**) | < 1 min |
| 4 | [`04_noisy_simulation`](notebooks/04_noisy_simulation.ipynb) | Randomized-basis circuits on Qiskit Aer with the `FakeKingston` noise model and an asymmetric readout model; marginal tomography, calibration, bootstrap intervals (**Tables 7, 8, Fig. 8**) | ~1.5 min |
| 5 | [`05_kappa_and_checks`](notebooks/05_kappa_and_checks.ipynb) | Incompatibility number κ by Algorithm 1 (SDP thresholds + covering LP); the 5-cycle example (κ = 5/2 < κ_part = 2.639 < G = 3); the 30-family test of Open problem 2; Born-rule check of the binomial model; typical instances; repeatability of B₀.₉ over five seeds (**Sections 3, 5, 7, 8**) | ~7 min |
| 6 | [`06_contrasts`](notebooks/06_contrasts.ipynb) | Experiments E1–E3 = Q5–Q7 of the paper (**Tables 4, 5, Figs. 5–7**): pair selection through the contrast, tilted family with Algorithm 5 and the lower bound of Theorem 5(iii), κ of the coplanar family, coplanar family with the estimation-cost convex program (figures `fig_pair_selection`, `fig_tilted`, `fig_coplanar`) | ~6 min |

The notebooks are committed **with their outputs**, so they can be read on GitHub without running anything.
Notebooks 2–6 have a `RECOMPUTE` flag; set it to `False` to redraw from saved results.

## Repository layout

```
quantum-learning-copy-cost/
├── notebooks/              six notebooks that regenerate all tables, figures and quoted numbers
├── src/
│   ├── copycost/           numerics of the main text
│   │   ├── operators.py      anticommuting Pauli families (Jordan–Wigner), joint POVM checks
│   │   ├── sdp.py            joint-measurability threshold η* by semidefinite programming
│   │   ├── selection.py      candidate selection: grouped, joint POVM, sequential halving
│   │   ├── pairs.py          estimation with weakly incompatible qubit pairs
│   │   ├── kappa.py          incompatibility number κ (Algorithm 1: thresholds + covering LP), Λ, 5-cycle
│   │   ├── checks.py         Born-rule check of the binomial model, typical instances
│   │   ├── contrasts.py      E1 (paper Q5): pair selection via the contrast; exact count laws, Born-rule sampler
│   │   ├── tilted.py         E2 (Q6): tilted family, κ-cover measurement, Algorithm 5, lower bound of Theorem 5(iii)
│   │   ├── coplanar.py       E3 (Q7): coplanar family; grouping, κ-joint and random-direction learners
│   │   ├── estimation_cost.py convex program: best unbiased estimators of a fixed POVM
│   │   ├── experiments.py    drivers of E1–E3 = Q5–Q7 (fixed seeds)
│   │   ├── reproduce.py      drivers of the v1 data (formerly the standalone scripts of the paper source)
│   │   ├── figures.py        all paper figures of the main text
│   │   └── style.py          figure style
│   └── jointpovm/          randomized-basis implementation of joint POVMs (Qiskit)
│       ├── axes, schemes, states, circuits, povm    schemes, states, circuits, POVM reconstruction
│       ├── sampling, execute                        multinomial shot allocation; Aer / fake backend / IBM executors
│       ├── predictions, analysis, experiment        exact predictions, estimators, bootstrap, plan → run → analyse
│       └── sdp, figures
├── scripts/                command-line runs (v1 reproduction, E1–E3, simulator, fake backend, IBM hardware dry run)
├── tests/                  pytest suite (operator identities, κ, statistics, pipeline, E1–E3, estimation cost)
├── reference/              data behind the published figures and tables, for comparison
├── results/                notebook output: JSON with full metadata, LaTeX table rows
└── figures/                notebook output: PDF and PNG figures
```

## Reproducibility

* **Tested Python versions.** 3.11–3.13 (the v2 results were produced with 3.13).
* **Pinned environment.** `requirements.txt` pins every scientific package (NumPy, SciPy, CVXPY, Clarabel,
  Qiskit, Qiskit Aer, Qiskit IBM Runtime, matplotlib).
* **Fixed seeds.** Selection (20261114), qubit pairs (7), operator checks (1), κ and random families (11),
  Born-rule and typical instances (20261117), B₀.₉ repeatability (1000 + 17 r + G), shot allocation (1234),
  simulator (4321), bootstrap (99); E1 (20261125), E2 (20261126), E3 (20261127), each item with its own generator
  `default_rng([seed, ...])` as documented in `copycost.experiments` and in the JSON files.
* **One source of truth.** The standalone scripts of the v1 paper source (`verify_povm.py`, `sdp_eta.py`,
  `simulate.py`, `simulate_pairs.py`, `kappa_cover.py`, `born_rule_check.py`, `b90_reps.py`, `make_figures.py`) are
  replaced by `copycost.reproduce`, `copycost.figures` and `scripts/reproduce_v1.py`. All SDPs go through
  `copycost.sdp.solve_joint_sharpness` (Clarabel, SCS fallback, status check).
* **Checks against the paper.** `python scripts/reproduce_v1.py` reruns every v1 computation through the package and
  compares it with `reference/`. With the pinned environment, all six data files (`sdp_eta`, `sim_anticommuting`,
  `sim_pairs`, `kappa_cover`, `born_rule_check`, `b90_reps`) are **bit-identical** to the paper data, and so are the
  outputs of the original v1 scripts run in the same environment. Tables 3, 7 and 8 are reproduced exactly by
  notebooks 1 and 4. E1–E3 are compared with `reference/e*_*.json` in notebook 6.
* **Full metadata.** Every results file records package versions, seeds, transpiled circuit depth, the qubit
  used and the backend calibration values.
* **No quantum hardware needed.** `FakeKingston` runs locally on Qiskit Aer with a stored calibration snapshot of
  `ibm_kingston` (15 April 2026). Other versions of `qiskit-ibm-runtime` may ship a different snapshot.

### Command-line interface

```bash
python -m pytest -q                                                     # test suite (~3 min)
python scripts/reproduce_v1.py                                          # v1 data, compared with reference/ (~8–12 min)
python scripts/run_contrasts.py                                         # E1–E3 (paper Q5–Q7) JSON and figures (~6 min)
python scripts/sdp_thresholds.py                                        # SDP thresholds → results/sdp_eta.json
python scripts/run_simulator.py                                         # noiseless Aer
python scripts/run_simulator.py --readout-p 0.0085 --readout-p10 0.098  # asymmetric readout error
python scripts/run_fake_backend.py --backend FakeKingston --qubit 72 --out results/fake_backend_q72.json
python scripts/report.py results/fake_backend_q72.json                  # compact text report
python scripts/make_figures.py --data results/fake_backend_q72.json --name fig_noisy_sim --usetex
```

`scripts/run_hardware.py` runs the same experiment on an IBM Quantum device. By default it is a **dry run**: it
transpiles the plan and prints the job summary and estimated QPU time. Jobs are submitted only with
`--submit --confirm <backend>`.

### Implementation notes

* **i.i.d. randomized POVM.** Joint schemes draw the number of copies per measurement axis from a seeded
  multinomial, so every copy follows the randomized POVM. Proportional allocation would be stratified sampling.
* **Aer seeding pitfall.** qiskit-aer's `SamplerV2` reuses one `seed_simulator` for all pubs that have
  different shot counts, which correlates their sampling errors. `AerExecutor` seeds each pub independently, and
  regression tests check this.
* **Readout symmetrization.** `NoiseModel.from_backend` uses the symmetric `readout_error` in both directions.
  Asymmetric readout (`p₀₁ ≠ p₁₀`) is therefore simulated with an explicit readout model.
* **Equal shots per pub on IBM Runtime.** Circuits are run in equal-shot chunks and truncated to their
  multinomial counts; discarded shots are recorded.

## FAQ

<details>
<summary><b>What is the incompatibility number κ?</b></summary>

For a group C of ±1-valued observables, η\*(C) is the largest sharpness at which all of them have a joint POVM
with marginals (I + η A_k)/2. One copy measured with group C gives each member the information of η\*(C)²
exact readings. A weighted cover assigns weights w_C ≥ 0 to groups so that every observable k receives
Σ_{C∋k} w_C η\*(C)² ≥ 1, and the incompatibility number κ is the smallest total weight Σ_C w_C. Groups may
overlap, so κ is at most the best partition cost Σ_g η\*(C_g)⁻²; for the 5-cycle of Pauli strings in the paper,
κ = 5/2 while the best partition costs 2.639. Splitting into G compatible contexts costs G, so 1 ≤ κ ≤ G. A
learner that spends a fraction w_C/κ of its copies on each group, measured jointly at its threshold, pays a
factor κ in copies relative to an ideal learner that could read every observable sharply on every copy. For a single anticommuting block, κ = 1/η\*² = G; for a qubit
pair at angle θ, κ = 1/η\*² = 1 + sin θ ≤ 2.
</details>

<details>
<summary><b>Is joint (unsharp) measurement better than grouping observables into compatible contexts?</b></summary>

It depends on the family. For pairwise anticommuting Pauli operators (G per block), κ = G equals the number of
contexts, so the two strategies cost the same. The paper proves that no non-adaptive single-copy learner does
better (up to constants), and that adaptive learners also pay a factor growing with G. For two qubit observables at
angle θ, κ(θ) = 1 + sin θ ≤ 2 (equality only at θ = 90°), so the joint POVM beats sharp grouping for estimating both correlations (notebook 3).
For selecting the better of the two, a sharp measurement along the contrast direction is cheaper still (notebook 6).
</details>

<details>
<summary><b>Why can selection be cheaper than κ?</b></summary>

κ prices the estimation of every candidate's correlation μ_k from binary outcomes. Selecting the best candidate needs
only the differences μ_k − μ_l. For two qubit observables A = a·σ and A′ = a′·σ, A − A′ = 2 sin(θ/2) n·σ with
n = (a − a′)/|a − a′|, so one sharp measurement along n estimates the difference with per-copy variance 4 sin²(θ/2),
far below the joint POVM (4 sin(θ/2)(cos(θ/2) + sin(θ/2))) at small θ. Notebook 6 quantifies this for the pair, the
tilted family and the coplanar family.
</details>

<details>
<summary><b>How is a joint POVM implemented on a quantum computer?</b></summary>

As a randomized single-qubit measurement: on each copy, pick a measurement axis n at random, rotate with U_n
(so that measuring Z after U_n measures n·σ), measure, and post-process the outcome into ±1 outcomes for every
observable. See `src/jointpovm/schemes.py` and notebook 4.
</details>

<details>
<summary><b>Does this repository use real quantum hardware?</b></summary>

No. All results are simulations: exact NumPy/Monte Carlo for the main text, and Qiskit Aer with a device-derived
noise model for the circuit implementation. A hardware runner is included and defaults to a dry run.
</details>

<details>
<summary><b>How are the joint-measurability thresholds computed?</b></summary>

With a semidefinite program in CVXPY (solver Clarabel): maximize η subject to a POVM {F_b} with F_b ⪰ 0, Σ F_b = I and
the required marginals. The SDP values agree with the closed forms 1/√G and 1/(cos θ/2 + sin θ/2) to solver
precision (notebook 1).
</details>

## Keywords

quantum learning theory · sample complexity · copy complexity · incompatible observables · joint measurability ·
unsharp measurement · POVM · measurement incompatibility · anticommuting Pauli operators · Jordan–Wigner ·
quantum candidate selection · empirical risk minimization · minimax lower bound · Fano inequality ·
semidefinite programming · shadow tomography · classical shadows · randomized measurements · readout error
mitigation · Qiskit · Qiskit Aer · IBM Quantum · noisy simulation · bootstrap confidence intervals

## Citation

If you use this code, please cite the preprint ([`CITATION.cff`](CITATION.cff) is also provided; GitHub shows a
"Cite this repository" button):

```bibtex
@misc{catak2026copycost,
  author       = {Catak, Ferhat {\"O}zgur},
  title        = {The Copy Cost of Incompatibility: Minimax Bounds for Supervised Quantum Learning with Single-Copy Measurements},
  year         = {2026},
  howpublished = {Preprint},
  note         = {Code: \url{https://github.com/ocatak/quantum-learning-copy-cost}}
}
```

## Author

**Ferhat Özgur Catak**, University of Stavanger, Norway.
Questions and issues are welcome via [GitHub Issues](https://github.com/ocatak/quantum-learning-copy-cost/issues).

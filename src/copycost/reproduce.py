"""Drivers that regenerate the data of paper v1 (one function per original standalone script).

The paper's v1 source shipped standalone scripts (verify_povm.py, sdp_eta.py, simulate.py,
simulate_pairs.py, kappa_cover.py, born_rule_check.py, b90_reps.py, make_figures.py). Their logic now
lives only in this package; each driver below calls the package functions in the order of the
original script, with the same seed, so that the output equals reference/<name>.json. The notebooks
and ``scripts/reproduce_v1.py`` call these drivers.

    original script        driver                     reference file
    verify_povm.py         verify_povm()              (assertions; no file)
    sdp_eta.py             sdp_eta()                  reference/sdp_eta.json
    simulate.py            sim_anticommuting()        reference/sim_anticommuting.json
    simulate_pairs.py      sim_pairs()                reference/sim_pairs.json
    kappa_cover.py         kappa_cover()              reference/kappa_cover.json
    born_rule_check.py     born_rule_check()          reference/born_rule_check.json
    b90_reps.py            b90_reps()                 reference/b90_reps.json
    make_figures.py        copycost.figures.fig_scaling / fig_b90 / fig_pairs
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import checks, kappa as kp, pairs, selection as sel
from .operators import anticommuting_set, verify_block
from .sdp import eta_star, pair_observables

BLOCKS_VERIFY = [(2, 1), (3, 1), (4, 2), (5, 2), (7, 3), (9, 4)]
BLOCKS_SDP = [(1, 1), (2, 1), (3, 1), (4, 2), (5, 2)]
GS_CURVES = [2, 3, 5, 9]
GS_B90 = [1, 2, 3, 5, 6, 9, 10, 15, 18]

SEEDS = {"verify_povm": 1, "sim_anticommuting": 20261114, "sim_pairs": 7, "kappa_cover": 11,
         "born_rule_check": 20261117}


def _say(progress, msg):
    if progress:
        print(msg, flush=True)


def verify_povm(seed: int = SEEDS["verify_povm"]) -> list[dict]:
    """Exact operator checks (i)-(iv) for the block sizes of the paper; raises on failure."""
    rng = np.random.default_rng(seed)
    return [verify_block(G, q, rng) for G, q in BLOCKS_VERIFY]


def sdp_eta() -> dict:
    """SDP thresholds of Table 3 (v2; Table 2 in v1): qubit pairs at 0, 10, ..., 90 degrees and anticommuting blocks G <= 5."""
    res = {"pair": {"theta_deg": [], "eta_sdp": []}, "block": {"G": [], "eta_sdp": []}}
    for th in np.linspace(0, 90, 10):
        res["pair"]["theta_deg"].append(float(th))
        res["pair"]["eta_sdp"].append(eta_star(pair_observables(th)))
    for G, q in BLOCKS_SDP:
        res["block"]["G"].append(G)
        res["block"]["eta_sdp"].append(eta_star(anticommuting_set(q)[:G]))
    return res


def sim_anticommuting(seed: int = SEEDS["sim_anticommuting"], T: int = 4000, T_b90: int = 6000,
                      progress: bool = False) -> dict:
    """Figs. 2-3: success curves (G = 2, 3, 5, 9 and the ideal learner) and B_0.9 for nine values of G."""
    rng = np.random.default_rng(seed)
    K, eps = sel.K_DEFAULT, sel.EPS_DEFAULT
    Bgrid = sel.budget_grid()
    res = {"eps": eps, "K": K, "T": T, "B": Bgrid.tolist(), "curves": {}}
    for G in GS_CURVES:
        for L in ["grouped", "joint"]:
            res["curves"][f"{L}_G{G}"] = [sel.success_nonadaptive(int(B), G, L, rng, T) for B in Bgrid]
        res["curves"][f"seqhalving_G{G}"] = [sel.success_seqhalving(int(B), G, rng, T) for B in Bgrid]
        _say(progress, f"curves G={G} done")
    res["curves"]["oracle"] = [sel.success_nonadaptive(int(B), 1, "oracle", rng, T) for B in Bgrid]
    b90 = {"G": GS_B90, "grouped": [], "joint": [], "seqhalving": []}
    for G in GS_B90:
        b90["grouped"].append(sel.b90(lambda B, G: sel.success_nonadaptive(B, G, "grouped", rng, T_b90), G))
        b90["joint"].append(sel.b90(lambda B, G: sel.success_nonadaptive(B, G, "joint", rng, T_b90), G))
        b90["seqhalving"].append(sel.b90(lambda B, G: sel.success_seqhalving(B, G, rng, T_b90), G))
        _say(progress, f"B_0.9 G={G:2d}: grouped {b90['grouped'][-1]}  joint {b90['joint'][-1]}  "
                       f"seq. halving {b90['seqhalving'][-1]}")
    res["b90"] = b90
    return res


def sim_pairs(seed: int = SEEDS["sim_pairs"], thetas=None, progress: bool = False) -> dict:
    """Fig. 4 (estimation of all K = 20 correlations of 10 qubit pairs): B_0.9 relative to the ideal
    learner, mean of three bisections per point."""
    rng = np.random.default_rng(seed)
    thetas = np.linspace(0, 90, 19) if thetas is None else np.asarray(thetas, float)
    out = {"theta_deg": thetas.tolist(), "oracle": [], "grouped": [], "joint": []}
    bo = np.mean([pairs.b90(0, "oracle", rng) for _ in range(3)])
    for th in thetas:
        t = np.radians(th)
        out["oracle"].append(bo)
        out["grouped"].append(np.mean([pairs.b90(t, "grouped", rng) for _ in range(3)]))
        out["joint"].append(np.mean([pairs.b90(t, "joint", rng) for _ in range(3)]))
        _say(progress, f"theta={th:4.1f}  grouped/ideal={out['grouped'][-1] / bo:.3f}  "
                       f"joint/ideal={out['joint'][-1] / bo:.3f}  kappa={1 + np.sin(t):.3f}")
    return json.loads(json.dumps(out))       # numpy scalars -> float, as in the JSON file


def kappa_cover(seed: int = SEEDS["kappa_cover"], random: bool = True, progress: bool = False) -> dict:
    """Section 5: the 5-cycle example and (random=True) the 30 random families of Open problem 2."""
    rng = np.random.default_rng(seed)
    res = {"five_cycle": kp.analyse(kp.FIVE_CYCLE, rng)}
    if random:
        res["random_families"] = kp.random_families(rng, verbose=progress)
    return res


def born_rule_check(seed: int = SEEDS["born_rule_check"]) -> dict:
    """Section 7 (v2): Born-rule check of the binomial model and typical instances (one shared generator)."""
    rng = np.random.default_rng(seed)
    out = {"hard": checks.hard_instance_check(rng)}
    out["typical"] = checks.typical_instances(rng)
    return out


def b90_reps() -> dict:
    """Section 7 (v2): repeatability of B_0.9 over five seeds (1000 + 17 r + G)."""
    reps = {"eps": sel.EPS_DEFAULT, "K": sel.K_DEFAULT, "reps": 5, "T": 6000, "G": GS_B90}
    for L in ["grouped", "joint"]:
        reps[L] = sel.b90_repeatability(L)
    return reps


DRIVERS = {"sdp_eta": sdp_eta, "sim_anticommuting": sim_anticommuting, "sim_pairs": sim_pairs,
           "kappa_cover": kappa_cover, "born_rule_check": born_rule_check, "b90_reps": b90_reps}


def compare(new, ref, path: str = "") -> list[str]:
    """Differences between two JSON-like objects (empty list = identical). Floats are compared exactly."""
    if isinstance(ref, dict):
        if not isinstance(new, dict) or set(new) != set(ref):
            return [f"{path}: keys differ"]
        return [d for k in ref for d in compare(new[k], ref[k], f"{path}/{k}")]
    if isinstance(ref, list):
        if not isinstance(new, list) or len(new) != len(ref):
            return [f"{path}: lengths differ"]
        return [d for i, (a, b) in enumerate(zip(new, ref)) for d in compare(a, b, f"{path}[{i}]")]
    if new != ref:
        return [f"{path}: {new!r} != {ref!r}"]
    return []


def load_reference(name: str, root: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2] if root is None else Path(root)
    return json.loads((root / "reference" / f"{name}.json").read_text())

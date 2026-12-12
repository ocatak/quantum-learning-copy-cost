"""Section 6 of the paper, number by number.

Fast mode (default): the committed results/*.json reproduce every number quoted in Section 6, and a sample of each
simulation (same seeds, same RNG streams) is recomputed and compared bit for bit with the committed values.
Slow mode (``pytest -m slow``): ``scripts/reproduce.py`` is rerun in full into a temporary directory and every
field of the three JSON files is compared exactly with results/ (floats compared with ==).

The committed results/*.json were verified to be bit-identical, field by field, to the values produced by the code
before the refactoring (every field that the paper uses); see reports/code_v4.md.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from copycost import simulations as sim

ROOT = Path(__file__).resolve().parents[1]
R = {n: json.loads((ROOT / "results" / f"{n}.json").read_text()) for n in ("blocks", "pairs", "tilted")}
RA = json.loads((ROOT / "results" / "blocks_adaptive.json").read_text())      # Algorithm 6 against the cover learner


def section6_numbers(blocks, pairs, tilted) -> dict:
    """Every number quoted in Section 6 of main_v4.tex, derived from the result files (unrounded)."""
    out = {}
    b = blocks["b90"]
    G = np.array(b["G"], float)
    gr, jo, sh = (np.array(b[k], float) for k in ("grouped", "joint", "seqhalving"))
    eps, K = blocks["eps"], blocks["K"]
    norm = lambda v: v * eps ** 2 / (G * np.log(K))
    out["B90_per_G"] = gr @ G / (G @ G)
    out["norm_min"] = min(norm(gr).min(), norm(jo).min())
    out["norm_max"] = max(norm(gr).max(), norm(jo).max())
    out["slope_grouped"], out["slope_grouped_sd"] = (blocks["repeats"]["grouped"][k] for k in ("slope_mean", "slope_sd"))
    out["slope_joint"], out["slope_joint_sd"] = (blocks["repeats"]["joint"][k] for k in ("slope_mean", "slope_sd"))
    out["seqhalving_factor_G1"] = sh[0] / gr[0]
    out["seqhalving_factor_G18"] = sh[-1] / gr[-1]
    th = pairs["thetas_deg"]
    i20, i5 = th.index(20), th.index(5)
    ratio = pairs["ratio_to_ideal_exact"]
    out["pair_contrast_20"], out["pair_joint_20"], out["pair_grouped_20"] = (ratio[k][i20] for k in ("contrast", "joint", "grouped"))
    out["pair_ideal_B90"] = pairs["b90_exact"]["ideal"][i20]
    s, c = np.sin(np.radians(th) / 2), np.cos(np.radians(th) / 2)
    pred = {"grouped": 2 + 0 * s, "joint": 2 * s * (c + s), "contrast": 2 * s ** 2}
    dev = np.array([np.abs(np.array(ratio[k]) / pred[k] - 1) for k in pred])
    out["pair_max_dev"] = dev.max()
    out["pair_max_dev_theta"] = th[int(np.argmax(dev.max(0)))]
    out["pair_contrast_B90_5"] = pairs["b90_exact"]["contrast"][i5]
    out["pair_mc_dev"] = max(abs(m / e - 1) for l in pairs["learners"] for m, e in zip(pairs["b90_mc"][l], pairs["b90_exact"][l]))
    cc = pairs["common_component"]
    out["cc_grouped"], out["cc_joint"], out["cc_contrast"] = (cc["ratio_to_ideal"][k] for k in ("grouped", "joint", "contrast"))
    out["cc_mu_A"], out["cc_mu_Ap"] = cc["mu_A"], cc["mu_Ap"]
    out["joint_over_contrast_20"] = cc["joint_over_contrast"]
    Ks = np.array(tilted["Ks"], float)
    m = tilted["b90_mean"]
    for l in ("contrast", "joint", "grouped"):
        out[f"b90_{l}_K4"], out[f"b90_{l}_K20"] = m[l][0], m[l][-1]
        out[f"slope_{l}"] = tilted["loglog_slope"][l]
    out["grouped_over_contrast_K20"] = tilted["ratio_grouped_over_contrast"][-1]
    rj = np.array(tilted["ratio_joint_over_contrast"])
    out["joint_over_contrast_K4"], out["joint_over_contrast_K20"] = rj[0], rj[-1]
    out["joint_ratio_vs_1_over_1mp_dev"] = np.abs(rj * (1 - np.array(tilted["p_z0"])) - 1).max()
    nc = np.array(tilted["norm_contrast_KlogK"]["contrast"])
    out["norm_contrast_min"], out["norm_contrast_max"] = nc.min(), nc.max()
    lb = Ks * (0.9 - 1 / Ks) ** 2 / tilted["t"] ** 2
    f = np.array(m["contrast"]) / lb
    out["lb_factor_min"], out["lb_factor_max"] = f.min(), f.max()
    w = tilted["worst_case_excess"]
    Bw = np.array(w["B"], float)
    fw = np.array(w["excess_over_sin_eps"]["contrast"]) / (np.sqrt(w["K"] / Bw) / 16)
    out["wc_factor_min"], out["wc_factor_max"] = fw.min(), fw.max()
    out["wc_B_min"], out["wc_B_max"] = Bw[0], Bw[-1]
    a3 = tilted["algorithm3"]
    out["alg3_B90_K4"], out["alg3_B90_K20"] = a3["b90_mean"][0], a3["b90_mean"][-1]
    out["alg3_ratio_min"], out["alg3_ratio_max"] = min(a3["ratio_to_plugin_contrast"]), max(a3["ratio_to_plugin_contrast"])
    g = np.array(a3["theorem_budget_for_1_minus_delta"]) / np.array(a3["b90_mean"])
    out["alg3_guarantee_ratio_min"], out["alg3_guarantee_ratio_max"] = g.min(), g.max()
    return out


# value as printed in the paper, number of decimals
PAPER = {
    "B90_per_G": (1507, 0), "norm_min": (3.27, 2), "norm_max": (3.40, 2),
    "slope_grouped": (1500, 0), "slope_grouped_sd": (7, 0), "slope_joint": (1498, 0), "slope_joint_sd": (14, 0),
    "seqhalving_factor_G1": (2.8, 1), "seqhalving_factor_G18": (1.5, 1),
    "pair_contrast_20": (0.0603, 4), "pair_joint_20": (0.402, 3), "pair_grouped_20": (2.00, 2),
    "pair_ideal_B90": (8212, 0), "pair_max_dev": (0.008, 3), "pair_max_dev_theta": (5, 0),
    "pair_contrast_B90_5": (31, 0), "pair_mc_dev": (0.017, 3),
    "cc_mu_A": (0.81, 2), "cc_mu_Ap": (0.79, 2), "cc_grouped": (2.00, 2), "cc_joint": (1.12, 2),
    "cc_contrast": (0.167, 3),
    "b90_contrast_K4": (262, 0), "b90_joint_K4": (787, 0), "b90_grouped_K4": (4349, 0),
    "b90_contrast_K20": (2390, 0), "b90_joint_K20": (13176, 0), "b90_grouped_K20": (976226, 0),
    "slope_contrast": (0.90, 2), "slope_joint": (1.27, 2), "slope_grouped": (2.88, 2),
    "grouped_over_contrast_K20": (409, 0), "joint_over_contrast_K20": (5.51, 2), "joint_over_contrast_K4": (3.01, 2),
    "joint_ratio_vs_1_over_1mp_dev": (0.03, 2),          # "within 3%": must be <= 0.03
    "norm_contrast_min": (3.59, 2), "norm_contrast_max": (4.25, 2),
    "lb_factor_min": (13.3, 1), "lb_factor_max": (14.9, 1), "wc_factor_min": (4.55, 2), "wc_factor_max": (6.55, 2),
    "alg3_B90_K4": (727, 0), "alg3_B90_K20": (6855, 0), "alg3_ratio_min": (2.5, 1), "alg3_ratio_max": (2.9, 1),
    "alg3_guarantee_ratio_min": (200, -1), "alg3_guarantee_ratio_max": (260, -1),
}
# KNOWN MISMATCH with the paper text: Section 6.2 prints (c+s)/s = 6.69 at 20 degrees; the value is 6.671 (6.67).
PAPER_MISMATCH = {"joint_over_contrast_20": (6.69, 6.67)}


@pytest.fixture(scope="module")
def numbers():
    return section6_numbers(R["blocks"], R["pairs"], R["tilted"])


@pytest.mark.parametrize("key", sorted(PAPER))
def test_section6_number(numbers, key):
    val, dec = PAPER[key]
    x = numbers[key]
    if key == "joint_ratio_vs_1_over_1mp_dev":
        assert x <= 0.03
    elif key.startswith("alg3_guarantee_ratio"):
        assert abs(x - val) <= 5                      # "about 200 to 260 times"
    elif key == "pair_max_dev" or key == "pair_mc_dev":
        assert round(x, 3) == val or round(x, 3) == pytest.approx(val, abs=1.5e-3)
    else:
        assert round(x, dec) == pytest.approx(val, abs=10.0 ** -dec / 2 + 1e-12), (key, x)


def test_known_paper_mismatch(numbers):
    """(c+s)/s at 20 degrees is 6.67, not the 6.69 printed in Section 6.2 (reported to the author)."""
    paper, actual = PAPER_MISMATCH["joint_over_contrast_20"]
    x = numbers["joint_over_contrast_20"]
    assert round(x, 2) == actual != paper
    th = np.radians(20 / 2)
    assert x == pytest.approx((np.cos(th) + np.sin(th)) / np.sin(th))
    assert R["pairs"]["b90_exact"]["joint"][2] / R["pairs"]["b90_exact"]["contrast"][2] == pytest.approx(actual, abs=0.01)


def test_results_have_only_used_fields():
    assert set(R["blocks"]) == {"eps", "K", "T", "B", "curves", "b90", "repeats"}
    assert "born_check" not in R["pairs"] and "born_check" not in R["tilted"]
    assert set(R["tilted"]["worst_case_excess"]) == {"K", "t_grid", "B", "T", "excess_over_sin_eps",
                                                     "lower_bound_expected_over_sin_eps"}
    assert "versions" not in R["tilted"] and "runtime_s" not in R["pairs"]


# ------------------------------------------------------------------ bit-identical recomputation (fast samples)

def test_blocks_first_curve_bit_identical():
    """First draws of the generator seeded 20261114: the grouped G = 2 curve."""
    rng = np.random.default_rng(sim.SEED_BLOCKS)
    got = [sim.success_nonadaptive(int(B), 2, "grouped", rng, 4000) for B in sim.budget_grid()]
    assert got == R["blocks"]["curves"]["grouped_G2"]


def test_blocks_repeat_run_bit_identical():
    r = sim.b90_repeatability("grouped", G_values=(1, 2), reps=2)
    assert r["b90"][0] == R["blocks"]["repeats"]["grouped"]["b90"][0][:2]


def test_pairs_smallest_angle_bit_identical():
    """theta = 5 degrees: exact B_0.9, Monte Carlo B_0.9 (own seed) and ratios for all four learners."""
    g = R["pairs"]["gap_g"]
    for j, l in enumerate(sim.LEARNERS_PAIR):
        assert sim.b90_exact(5, l, g) == R["pairs"]["b90_exact"][l][0]
        rng = sim._rng(sim.SEED_PAIRS, 0, j, 0)
        mc = int(sim.bisect_b90(lambda B, _: sim.p_correct_mc(B, 5, l, g, rng, R["pairs"]["T_mc"]), 0,
                                lo=2, hi=1e6, rel=1.01))
        assert mc == R["pairs"]["b90_mc"][l][0]
    assert sim.instance_variance_ratios(20.0, g, 0.8) == R["pairs"]["common_component"]
    Bc = R["pairs"]["curve"]["B"][:5]
    assert [sim.p_correct_exact(B, 20.0, "joint", g) for B in Bc] == R["pairs"]["curve"]["exact"]["joint"][:5]


def test_tilted_k4_bit_identical():
    T = R["tilted"]
    K, t = 4, T["t"]
    for j, l in enumerate(sim.LEARNERS_TILTED):
        rng = sim._rng(sim.SEED_TILTED, K, j, 0, 0)
        v = int(sim.bisect_b90(lambda B, _: sim.success(B, K, l, rng, T=T["T_b90"], t=t), 0, lo=10, hi=1e8, rel=1.01))
        assert v == T["b90_reps"][l][0][0]
    a3 = T["algorithm3"]
    m = sim.mom_blocks(K, a3["delta"])
    rng = sim._rng(sim.SEED_TILTED, K, 9, 0, 0)
    v = int(sim.bisect_b90(lambda B, _: sim.success_mom(B, K, rng, T=a3["T"], t=t, delta=a3["delta"]), 0,
                           lo=2 * m, hi=1e8, rel=1.01))
    assert v == a3["b90_reps"][0][0]
    w = T["worst_case_excess"]
    rng = sim._rng(sim.SEED_TILTED, w["K"], 0, 3, 0)
    ex = [(1 - sim.success(w["B"][0], w["K"], "contrast", rng, T=w["T"], t=tt)) * tt / 2 for tt in w["t_grid"]]
    assert float(max(ex)) == w["excess_over_sin_eps"]["contrast"][0]


def test_blocks_adaptive_results():
    """results/blocks_adaptive.json: the exact cover column is recomputed, and for G = 2 the committed B_0.9 of every
    rule is checked with the same seeds (the success probability is at least 0.9 there, as the bisection found)."""
    a, b = RA["fixed_K"], RA["fixed_G"]
    assert set(RA) == {"eps", "T", "rel", "seed", "fixed_K", "fixed_G"} and RA["seed"] == sim.SEED_BLOCKS_ADAPTIVE
    assert a["cover"] == [sim.b90_cover_exact(G, a["K"], RA["eps"]) for G in a["G"]]
    assert b["cover"] == [sim.b90_cover_exact(b["G"], K, RA["eps"]) for K in b["K"]]
    G, m = a["G"][0], a["K"] // a["G"][0]
    for r in sim.RULES_BLOCK:
        B = a[f"block_{r}"][0]
        B1, B2 = -(-B // 2), B // 2
        q = sim.moss_winner_stats(B1, G, sim._rng(RA["seed"], G, B1), RA["T"], RA["eps"])[r]
        assert q * sim.p_beats_nulls(B2, RA["eps"], m - 1) >= 0.9
        assert all(x <= y for x, y in zip(b[f"block_{r}"], b[f"block_{r}"][1:]))       # non-decreasing in m
    # the orderings quoted with the results
    assert all(u > l > c for u, l, c in zip(a["block_uniform"], a["block_last_half"], a["cover"]))
    assert b["block_last_half"][-1] < b["cover"][-1] and b["block_last_half"][0] > b["cover"][0]
    # the numbers quoted in Section 6.1 of the paper
    ratio = lambda k: [x / c for x, c in zip(a[k], a["cover"])]
    assert [round(x, 1) for x in (min(ratio("block_last_half")), max(ratio("block_last_half")))] == [1.7, 2.3]
    assert [round(x, 1) for x in (min(ratio("block_uniform")), max(ratio("block_uniform")))] == [5.1, 11.9]
    assert [round(x, 2) for x in (min(ratio("block_most_played")), max(ratio("block_most_played")))] == [0.73, 0.99]
    assert (b["cover"][0], b["cover"][-1]) == (4473, 13026)
    assert (min(b["block_last_half"]), max(b["block_last_half"])) == (10205, 11007)
    first = next(K for K, x, c in zip(b["K"], b["block_last_half"], b["cover"]) if x < c)
    assert first == 900000


def test_figures_are_drawn_from_results(tmp_path):
    import matplotlib
    matplotlib.use("pdf")
    from copycost import figures, style
    style.setup()
    for fn, key in ((figures.fig_scaling, "blocks"), (figures.fig_pair_selection, "pairs"),
                    (figures.fig_tilted, "tilted"), (figures.fig_blocks_adaptive, "blocks_adaptive")):
        fig = fn({**R, "blocks_adaptive": RA}[key])
        assert len(fig.axes) == 2
        fig.savefig(tmp_path / f"{key}.pdf")
        assert (tmp_path / f"{key}.pdf").stat().st_size > 10000


# ------------------------------------------------------------------ full rerun

def _diff(new, ref, path=""):
    if isinstance(ref, dict):
        if set(new) != set(ref):
            return [f"{path}: keys differ"]
        return [d for k in ref for d in _diff(new[k], ref[k], f"{path}/{k}")]
    if isinstance(ref, list):
        if len(new) != len(ref):
            return [f"{path}: lengths differ"]
        return [d for i, (a, b) in enumerate(zip(new, ref)) for d in _diff(a, b, f"{path}[{i}]")]
    return [] if new == ref else [f"{path}: {new!r} != {ref!r}"]


@pytest.mark.slow
def test_full_reproduction_is_bit_identical(tmp_path):
    """scripts/reproduce.py (about 10 minutes) regenerates results/ and figures/ exactly."""
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--quiet", "--results-dir", str(tmp_path / "r"), "--figures-dir", str(tmp_path / "f")]) == 0
    for name in ("blocks", "pairs", "tilted"):
        new = json.loads((tmp_path / "r" / f"{name}.json").read_text())
        assert _diff(new, R[name]) == [], name
    assert _diff(json.loads((tmp_path / "r" / "blocks_adaptive.json").read_text()), RA) == []
    for fig in ("fig_scaling", "fig_pair_selection", "fig_tilted", "fig_blocks_adaptive"):
        assert (tmp_path / "f" / f"{fig}.pdf").stat().st_size > 10000
    assert section6_numbers(*[json.loads((tmp_path / "r" / f"{n}.json").read_text())
                              for n in ("blocks", "pairs", "tilted")]) == section6_numbers(R["blocks"], R["pairs"], R["tilted"])

"""Drivers of the v2 experiments E1-E3, which are Q5-Q7 of the paper (called by scripts/run_contrasts.py and notebooks/06_contrasts.ipynb).

Every random part uses its own generator, seeded with np.random.default_rng([SEED_Ex, i, j, ...]) where
the integers after the base seed identify the item (angle, K, learner, repetition); the base seeds and
the item conventions are recorded in the output JSON, so any single number can be recomputed alone.

E1  pair selection (copycost.contrasts): exact per-copy variances, exact and Monte Carlo B_0.9,
    success curves at 20 degrees, Born-rule check.
E2  tilted family (copycost.tilted): Pr[select J] versus B, B_0.9 (five seeds) for K in 4..20, the lower-bound
    check of Theorem 5(iii) at t = (1/4) sqrt(K/B), worst-case expected excess risk over t, SDP thresholds.
E3  coplanar family (copycost.coplanar, copycost.estimation_cost): worst-case second moments (closed
    form, Monte Carlo, convex program), SDP thresholds, selection on random instances.
"""
from __future__ import annotations

import time

import numpy as np

from . import contrasts as C, coplanar as CP, estimation_cost as EC, selection as sel, tilted as TL

SEED_E1, SEED_E2, SEED_E3 = 20261125, 20261126, 20261127


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in key])


def _versions() -> dict:
    import importlib.metadata as md
    import sys
    out = {"python": sys.version.split()[0]}
    for p in ("numpy", "scipy", "cvxpy", "clarabel", "scs", "matplotlib"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


# ---------------------------------------------------------------- E1

E1_THETAS = [5, 10, 20, 30, 45, 60, 90]


def run_e1(thetas=E1_THETAS, g: float = 0.02, T_mc: int = 20000, curve_theta: float = 20.0,
           T_curve: int = 20000, T_born: int = 2000, progress: bool = False) -> dict:
    t0 = time.time()
    L = list(C.LEARNERS)
    res = {"experiment": "E1 (paper Q5) pair selection", "gap_g": g, "thetas_deg": list(thetas), "learners": L,
           "seed": SEED_E1, "seed_convention": "default_rng([seed, theta_index, learner_index, part]); "
                                              "part 0 = MC B_0.9, 1 = MC at exact B_0.9, 2 = curve, 3 = Born check",
           "T_mc": T_mc, "versions": _versions(),
           "r": [C.instance_r(th, g) for th in thetas],
           "variance_mixed": {l: [C.per_copy_variance(th, l) for th in thetas] for l in L},
           "variance_instance": {l: [C.per_copy_variance(th, l, g) for th in thetas] for l in L},
           "b90_exact": {l: [] for l in L}, "b90_normal": {l: [] for l in L},
           "b90_mc": {l: [] for l in L}, "p_mc_at_b90_exact": {l: [] for l in L}, "p_mc_se": {l: [] for l in L}}
    for i, th in enumerate(thetas):
        for j, l in enumerate(L):
            be = C.b90_exact(th, l, g)
            res["b90_exact"][l].append(be)
            res["b90_normal"][l].append(C.b90_normal(th, l, g))
            rng = _rng(SEED_E1, i, j, 0)
            res["b90_mc"][l].append(int(sel.b90(lambda B, _: C.p_correct_mc(B, th, l, g, rng, T_mc), 0,
                                                lo=2, hi=1e6, rel=1.01)))
            pm = C.p_correct_mc(be, th, l, g, _rng(SEED_E1, i, j, 1), T_mc)
            res["p_mc_at_b90_exact"][l].append(pm)
            res["p_mc_se"][l].append(float(np.sqrt(pm * (1 - pm) / T_mc)))
        if progress:
            print(f"E1 theta={th:3d}: " + "  ".join(f"{l} {res['b90_exact'][l][-1]}" for l in L), flush=True)
    res["ratio_to_ideal_exact"] = {l: [b / bi for b, bi in zip(res["b90_exact"][l], res["b90_exact"]["ideal"])]
                                   for l in L}
    res["ratio_to_ideal_mc"] = {l: [b / bi for b, bi in zip(res["b90_mc"][l], res["b90_mc"]["ideal"])] for l in L}
    res["variance_ratio_mixed"] = {l: [v / 2 for v in res["variance_mixed"][l]] for l in L}
    # success curves at one angle
    ic = thetas.index(curve_theta) if curve_theta in thetas else 0
    Bc = np.unique(np.round(np.logspace(np.log10(4), np.log10(6e4), 40)).astype(int)).tolist()
    curve = {"theta_deg": curve_theta, "B": Bc, "T": T_curve, "exact": {}, "mc": {}}
    for j, l in enumerate(L):
        curve["exact"][l] = [C.p_correct_exact(B, curve_theta, l, g) for B in Bc]
        rng = _rng(SEED_E1, ic, j, 2)
        curve["mc"][l] = [C.p_correct_mc(B, curve_theta, l, g, rng, T_curve) for B in Bc]
    res["curve"] = curve
    # Born-rule (copy-by-copy) check of the count laws at the exact B_0.9 of 20 and 60 degrees
    born = []
    for th in (20, 60):
        i = thetas.index(th)
        for j, l in enumerate(L):
            B = res["b90_exact"][l][i]
            if B * T_born > 1e7:                  # keep the per-copy sampling cheap (memory ~ B T)
                B = int(1e7 // T_born)
            pb = C.p_correct_born(B, th, l, g, _rng(SEED_E1, i, j, 3), T_born)
            pe = C.p_correct_exact(B, th, l, g)
            born.append({"theta_deg": th, "learner": l, "B": B, "T": T_born, "p_born": pb, "p_exact": pe,
                         "z": (pb - pe) / np.sqrt(pe * (1 - pe) / T_born)})
    res["born_check"] = born
    res["runtime_s"] = time.time() - t0
    return res


# ---------------------------------------------------------------- E2

E2_KS = [4, 6, 8, 10, 12, 16, 20]


def run_e2(Ks=E2_KS, t: float = 0.3, reps: int = 5, T_b90: int = 20000, T_curve: int = 10000,
           K_worst: int = 8, T_worst: int = 4000, T_lb: int = 20000, born_K=(4, 6), T_born: int = 2000,
           sdp_K=(4, 6), mom_delta: float = 0.1, T_mom: int = 4000, mom_reps: int = 3,
           progress: bool = False) -> dict:
    t0 = time.time()
    L = list(TL.LEARNERS)
    res = {"experiment": "E2 (paper Q6) tilted family", "t": t, "eps": "1/K", "Ks": list(Ks), "learners": L, "seed": SEED_E2,
           "seed_convention": "default_rng([seed, K, learner_index, part, rep/index]); part 0 = B_0.9 rep, "
                              "1 = curve, 2 = lower-bound check, 3 = worst-case excess, 4 = Born check",
           "T_b90": T_b90, "reps": reps, "b90_resolution": 0.01, "versions": _versions(),
           "eta_kappa_cover": [TL.kappa_cover_params(K)[0] for K in Ks],
           "p_z0": [TL.kappa_cover_params(K)[1] for K in Ks],
           "b90_reps": {l: [] for l in L}, "b90_mean": {l: [] for l in L}, "b90_sd": {l: [] for l in L}}
    for K in Ks:
        for j, l in enumerate(L):
            vals = []
            for r in range(reps):
                rng = _rng(SEED_E2, K, j, 0, r)
                vals.append(int(sel.b90(lambda B, _: TL.success(B, K, l, rng, T=T_b90, t=t), 0, lo=10, hi=1e8,
                                        rel=1.01)))
            res["b90_reps"][l].append(vals)
            res["b90_mean"][l].append(float(np.mean(vals)))
            res["b90_sd"][l].append(float(np.std(vals, ddof=1)))
        if progress:
            print(f"E2 K={K:2d}: " + "  ".join(f"{l} {res['b90_mean'][l][-1]:.0f}" for l in L)
                  + f"  ({time.time() - t0:.0f} s)", flush=True)
    Ka = np.array(Ks, float)
    eps = 1 / Ka
    res["norm_contrast_KlogK"] = {l: (np.array(res["b90_mean"][l]) * t ** 2 / (Ka * np.log(Ka))).tolist() for l in L}
    res["norm_grouped_K3logK"] = (np.array(res["b90_mean"]["grouped"]) * (t * np.sin(eps)) ** 2
                                  / (Ka * np.log(Ka))).tolist()
    res["loglog_slope"] = {l: float(np.polyfit(np.log(Ka), np.log(np.array(res["b90_mean"][l]) / np.log(Ka)), 1)[0])
                           for l in L}
    res["ratio_joint_over_contrast"] = (np.array(res["b90_mean"]["joint"]) / np.array(res["b90_mean"]["contrast"])).tolist()
    res["ratio_grouped_over_contrast"] = (np.array(res["b90_mean"]["grouped"])
                                          / np.array(res["b90_mean"]["contrast"])).tolist()
    # success curves
    curves = {}
    for K in Ks:
        Bmax = 4 * max(res["b90_mean"][l][Ks.index(K)] for l in L)
        Bg = np.unique(np.round(np.logspace(np.log10(K), np.log10(Bmax), 30)).astype(int)).tolist()
        curves[str(K)] = {"B": Bg, "T": T_curve}
        for j, l in enumerate(L):
            rng = _rng(SEED_E2, K, j, 1, 0)
            curves[str(K)][l] = [TL.success(B, K, l, rng, T=T_curve, t=t) for B in Bg]
    res["curves"] = curves
    # Theorem 5(iii) check: at t_B = (1/4) sqrt(K/B) every learner has success <= 1/K + 1/4
    lb = {"T": T_lb, "B": {}, "t_B": {}, "p_success": {}, "bound_on_success": {}, "max_success": {}}
    for K in Ks:
        Bg = [int(b) for b in np.unique(np.round(np.logspace(np.log10(max(K / 4, 4)), 6, 13)))]
        lb["B"][str(K)] = Bg
        lb["t_B"][str(K)] = [TL.lower_bound_t(B, K) for B in Bg]
        lb["bound_on_success"][str(K)] = 1 / K + 0.25
        lb["p_success"][str(K)] = {}
        for j, l in enumerate(L):
            rng = _rng(SEED_E2, K, j, 2, 0)
            lb["p_success"][str(K)][l] = [TL.success(B, K, l, rng, T=T_lb, t=TL.lower_bound_t(B, K)) for B in Bg]
        lb["max_success"][str(K)] = {l: max(v) for l, v in lb["p_success"][str(K)].items()}
    lb["all_below_bound"] = bool(all(m <= lb["bound_on_success"][k] for k, d in lb["max_success"].items()
                                     for m in d.values()))
    lb["all_below_half"] = bool(all(m <= 0.5 for d in lb["max_success"].values() for m in d.values()))
    res["lower_bound_check"] = lb
    # worst-case expected excess risk over t (instances J, y = 1, rho_J = (I + t P_J)/2^N), K = K_worst
    K = K_worst
    tg = np.logspace(-2.5, 0, 26)
    Bg = [int(b) for b in np.unique(np.round(np.logspace(np.log10(K), 6.5, 15)))]
    wc = {"K": K, "t_grid": tg.tolist(), "B": Bg, "T": T_worst, "excess_over_sin_eps": {}, "argmax_t": {}}
    for j, l in enumerate(L):
        vals, args = [], []
        for b_i, B in enumerate(Bg):
            rng = _rng(SEED_E2, K, j, 3, b_i)
            ex = [(1 - TL.success(B, K, l, rng, T=T_worst, t=tt)) * tt / 2 for tt in tg]   # / sin(eps)
            vals.append(float(max(ex)))
            args.append(float(tg[int(np.argmax(ex))]))
        wc["excess_over_sin_eps"][l] = vals
        wc["argmax_t"][l] = args
    wc["lower_bound_expected_over_sin_eps"] = [float(np.sqrt(K / B) / 16) if B >= K / 4 else None for B in Bg]
    wc["lower_bound_prob_half_over_sin_eps"] = [float(np.sqrt(K / B) / 8) if B >= K / 4 else None for B in Bg]
    res["worst_case_excess"] = wc
    # Born-rule (copy-by-copy) check of the count laws
    born = []
    for K in born_K:
        for j, l in enumerate(L):
            for B in (150, 600):
                pb = TL.success_born(B, K, l, _rng(SEED_E2, K, j, 4, B), T=T_born, t=t)
                pm = TL.success(B, K, l, _rng(SEED_E2, K, j, 5, B), T=10 * T_born, t=t)
                se = np.sqrt(max(pm * (1 - pm), 1e-4) * (1 / T_born + 1 / (10 * T_born)))
                born.append({"K": K, "learner": l, "B": B, "p_born": pb, "p_counts": pm, "z": (pb - pm) / se})
    res["born_check"] = born
    # SDP threshold of the whole family versus the kappa-cover sharpness (small K)
    from .sdp import eta_star
    res["eta_sdp"] = {str(K): eta_star(TL.candidates(K)) for K in sdp_K}
    # Algorithm 5 (median-of-means contrast learner of Theorem 5(ii)) with the random-P_k scheme
    mom = {"delta": mom_delta, "T": T_mom, "reps": mom_reps, "blocks_m": [TL.mom_blocks(K, mom_delta) for K in Ks],
           "seed_convention": "default_rng([seed, K, 9, 0, rep])", "b90_reps": [], "b90_mean": [], "b90_sd": []}
    for K in Ks:
        vals = []
        for r in range(mom_reps):
            rng = _rng(SEED_E2, K, 9, 0, r)
            m = TL.mom_blocks(K, mom_delta)
            vals.append(int(sel.b90(lambda B, _: TL.success_mom(B, K, rng, T=T_mom, t=t, delta=mom_delta), 0,
                                    lo=2 * m, hi=1e8, rel=1.01)))
        mom["b90_reps"].append(vals)
        mom["b90_mean"].append(float(np.mean(vals)))
        mom["b90_sd"].append(float(np.std(vals, ddof=1)))
        if progress:
            print(f"E2 Algorithm 5 K={K:2d}: B_0.9 {mom['b90_mean'][-1]:.0f}  ({time.time() - t0:.0f} s)", flush=True)
    Kf = np.array(Ks, float)
    mom["ratio_to_plugin_contrast"] = (np.array(mom["b90_mean"]) / np.array(res["b90_mean"]["contrast"])).tolist()
    mom["norm_KlogK"] = (np.array(mom["b90_mean"]) * t ** 2 / (Kf * np.log(Kf))).tolist()
    # budget at which the bound of Theorem 5(ii) falls below the gap t sin(eps)/2, so that it guarantees
    # success probability >= 1 - delta: B > (34/t)^2 K log(K/delta)
    mom["theorem_budget_for_1_minus_delta"] = ((34 / t) ** 2 * Kf * np.log(Kf / mom_delta)).tolist()
    res["algorithm5"] = mom
    res["eta_kappa_cover_small"] = {str(K): TL.kappa_cover_params(K)[0] for K in sdp_K}
    res["runtime_s"] = time.time() - t0
    return res


# ---------------------------------------------------------------- E3

E3_LS = [2, 3, 4, 6, 8]


def run_e3(Ls=E3_LS, m: int = 10, n_inst: int = 400, T: int = 50,
           budgets=(20, 50, 100, 200, 500, 1000, 2000, 5000), M: int = CP.M_DEFAULT, n_mc: int = 400_000,
           kappa_Ls=(2, 3, 4, 5, 6, 7, 8), progress: bool = False) -> dict:
    t0 = time.time()
    L_ = list(CP.LEARNERS)
    res = {"experiment": "E3 (paper Q7) coplanar family", "Ls": list(Ls), "m": m, "learners": L_, "M_random_axes": M,
           "seed": SEED_E3, "seed_convention": "default_rng([seed, 0]) instances; [seed, L, learner_index, 1] "
                                              "selection; [seed, L, learner_index, 2] second-moment Monte Carlo",
           "versions": _versions(),
           "eta_joint": [CP.eta_joint(L) for L in Ls], "eta_closed_form": [CP.eta_closed_form(L) for L in Ls],
           "eta_sdp": [CP.eta_sdp(L) for L in Ls],
           "second_moment": {l: [CP.second_moments(L, M)[l] for L in Ls] for l in L_}}
    # convex program: estimation cost of each measurement, restricted and unrestricted post-processing
    cost = {"grouping_own_context": [], "grouping_linear": [], "joint_binary": [], "joint_linear": [],
            "random_linear": [], "random12_linear": []}
    for L in Ls:
        A = CP.observables(L)
        Eg, lab = CP.grouping_povm(L)
        cost["grouping_own_context"].append(EC.estimation_cost(Eg, A, [[o if i == l else 0 for i, o in lab]
                                                                       for l in range(L)])["cost"])
        cost["grouping_linear"].append(EC.estimation_cost(Eg, A)["cost"])
        Ej, _ = CP.axis_povm(CP.joint_axes(L))
        tab = CP.joint_table(L)
        cost["joint_binary"].append(EC.estimation_cost(Ej, A, [list(tab[:, l]) for l in range(L)])["cost"])
        cost["joint_linear"].append(EC.estimation_cost(Ej, A)["cost"])
        Er, _ = CP.axis_povm(CP.random_axes(M))
        cost["random_linear"].append(EC.estimation_cost(Er, A)["cost"])
        Er12, _ = CP.axis_povm(CP.random_axes(12))
        cost["random12_linear"].append(EC.estimation_cost(Er12, A)["cost"])
    res["estimation_cost"] = cost
    # Monte Carlo second moments of the per-copy statistics on the state with in-plane Bloch vector
    # r = (0.3, -0.4). The squared statistics do not depend on the outcome sign, so their law (and the
    # second moment) is the same for every state; the maximum over the L candidates is reported.
    r = np.array([0.3, -0.4])
    res["n_mc"] = n_mc
    res["second_moment_mc"] = {l: [float(CP.second_moment_mc(L, l, r, _rng(SEED_E3, L, j, 2), n=n_mc, M=M).max())
                                   for L in Ls] for j, l in enumerate(L_)}
    # selection on random instances
    R = CP.instances(_rng(SEED_E3, 0), n_inst, m)
    sel_ = {"n_inst": n_inst, "T_per_instance": T, "B": list(budgets), "radius": CP.RADIUS, "mean_excess": {},
            "se": {}}
    for L in Ls:
        sel_["mean_excess"][str(L)], sel_["se"][str(L)] = {}, {}
        for j, l in enumerate(L_):
            rng = _rng(SEED_E3, L, j, 1)
            vals = [CP.mean_excess(R, B, L, l, T, rng, M) for B in budgets]
            sel_["mean_excess"][str(L)][l] = [v[0] for v in vals]
            sel_["se"][str(L)][l] = [v[1] for v in vals]
        if progress:
            print(f"E3 L={L}: " + "  ".join(f"{l} {sel_["mean_excess"][str(L)][l][-1]:.4f}" for l in L_)
                  + f" at B={budgets[-1]} ({time.time() - t0:.0f} s)", flush=True)
    res["selection"] = sel_
    # the same measurements with linear post-processing (review item: is the extra cost in the read-out?)
    lin = {"learners": list(CP.LINEAR_LEARNERS), "mean_excess": {}, "se": {},
           "note": "grouping_linear: random context n_l per copy (i.i.d.), statistic 2 y o (n_context . n_l); "
                   "joint_linear: the kappa-joint axes with the same linear statistic; seeds [seed, L, 3 + index, 1]"}
    for L in Ls:
        lin["mean_excess"][str(L)], lin["se"][str(L)] = {}, {}
        for j, l in enumerate(CP.LINEAR_LEARNERS):
            rng = _rng(SEED_E3, L, 3 + j, 1)
            vals = [CP.mean_excess(R, B, L, l, T, rng, M) for B in budgets]
            lin["mean_excess"][str(L)][l] = [v[0] for v in vals]
            lin["se"][str(L)][l] = [v[1] for v in vals]
    res["selection_linear_readout"] = lin
    # incompatibility number of one qubit's L directions: SDP threshold of every subset + covering LP
    from . import kappa as KP
    kap = {}
    for L in kappa_Ls:
        val, cover = KP.kappa_lp(L, KP.thresholds(CP.observables(L)))
        kap[str(L)] = {"kappa": val, "closed_form_L2_sin2": float((L * np.sin(np.pi / (2 * L))) ** 2),
                       "optimal_cover": [{"group": list(S), "weight": w} for S, w in cover.items()]}
        if progress:
            print(f"E3 kappa L={L}: {val:.6f}  (L^2 sin^2(pi/2L) = {kap[str(L)]['closed_form_L2_sin2']:.6f})",
                  flush=True)
    res["kappa_all_subsets"] = kap
    res["runtime_s"] = time.time() - t0
    return res

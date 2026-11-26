"""Independent reference implementations, written from the paper (main_v2.tex) only.

No code from copycost/jointpovm is imported here.
"""
from __future__ import annotations

import itertools
import math

import cvxpy as cp
import numpy as np
from scipy import optimize, stats

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron(*ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def pauli(label):
    return kron(*[PAULI[c] for c in label])


def bloch(v):
    return v[0] * X + v[1] * Y + v[2] * Z


# ---------------------------------------------------------------- Jordan-Wigner
def majoranas(N):
    """2N pairwise anticommuting Majoranas and the parity Z^{(x)N} (all pairwise anticommuting)."""
    out = []
    for j in range(N):
        for P in (X, Y):
            out.append(kron(*([Z] * j + [P] + [I2] * (N - j - 1))))
    parity = kron(*([Z] * N))
    return out, parity


# ---------------------------------------------------------------- joint sharpness SDP
def eta_sdp(A, solver="CLARABEL"):
    """max eta s.t. POVM {F_b}, b in {+-1}^n, marginals (I + eta A_k)/2.  Own formulation."""
    n = len(A)
    d = A[0].shape[0]
    if n == 1:
        return 1.0
    signs = list(itertools.product([1, -1], repeat=n))
    cplx = any(np.abs(a.imag).max() > 1e-12 for a in A)
    if cplx:
        F = [cp.Variable((d, d), hermitian=True) for _ in signs]
    else:
        F = [cp.Variable((d, d), symmetric=True) for _ in signs]
        A = [a.real for a in A]
    eta = cp.Variable()
    Id = np.eye(d)
    cons = [f >> 0 for f in F]
    cons.append(sum(F) == Id)
    for k in range(n):
        cons.append(sum(F[i] for i, b in enumerate(signs) if b[k] == 1) == (Id + eta * A[k]) / 2)
    cons += [eta <= 1, eta >= 0]
    prob = cp.Problem(cp.Maximize(eta), cons)
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(prob.status)
    return float(eta.value)


def all_thresholds(A, commute_shortcut=False):
    K = len(A)
    eta = {}
    for r in range(1, K + 1):
        for C in itertools.combinations(range(K), r):
            if r == 1:
                eta[C] = 1.0
            elif commute_shortcut and all(
                np.allclose(A[i] @ A[j], A[j] @ A[i]) for i, j in itertools.combinations(C, 2)
            ):
                eta[C] = 1.0
            else:
                eta[C] = eta_sdp([A[i] for i in C])
    return eta


def kappa_lp(K, eta):
    groups = list(eta)
    c = np.ones(len(groups))
    Aub = np.zeros((K, len(groups)))
    for j, C in enumerate(groups):
        for k in C:
            Aub[k, j] = -eta[C] ** 2
    res = optimize.linprog(c, A_ub=Aub, b_ub=-np.ones(K), bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return res.fun, {groups[j]: w for j, w in enumerate(res.x) if w > 1e-9}


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def kappa_part(K, eta):
    best = np.inf
    for p in set_partitions(list(range(K))):
        best = min(best, sum(eta[tuple(sorted(C))] ** -2 for C in p))
    return best


def Lambda_by_sphere(A, rng, starts=300):
    """Lambda = max over unit c in R^K of ||sum_k c_k A_k||^2 (equivalent form, different method)."""
    K = len(A)

    def neg(c):
        c = c / np.linalg.norm(c)
        M = sum(ci * a for ci, a in zip(c, A))
        return -np.linalg.eigvalsh(M)[-1] ** 2

    best = 0.0
    for _ in range(starts):
        c0 = rng.standard_normal(K)
        r = optimize.minimize(neg, c0, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
        best = max(best, -r.fun)
    return best


# ---------------------------------------------------------------- estimation-cost SDP (own)
def _factor(E):
    w, U = np.linalg.eigh(E)
    keep = w > 1e-12
    return U[:, keep] * np.sqrt(w[keep])  # E = V V^dag


def min_second_moment(effects, A):
    """min over unbiased f of lambda_max(sum f_o^2 E_o), via a Schur complement."""
    d = A.shape[0]
    n = len(effects)
    real = all(np.abs(E.imag).max() < 1e-12 for E in effects) and np.abs(A.imag).max() < 1e-12
    f = cp.Variable(n)
    t = cp.Variable()
    blocks = []
    for o, E in enumerate(effects):
        V = _factor(E)
        Vd = V.conj().T if not real else V.T.real
        blocks.append(f[o] * Vd)
    W = cp.vstack(blocks)  # (sum ranks) x d
    r = W.shape[0]
    Ad = A.real if real else A
    M = cp.bmat([[t * np.eye(d), W.H if not real else W.T], [W, np.eye(r)]])
    cons = [sum(f[o] * (E.real if real else E) for o, E in enumerate(effects)) == Ad]
    if real:
        cons.append((M + M.T) / 2 >> 0)
    else:
        cons.append((M + M.H) / 2 >> 0)
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver="CLARABEL")
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(prob.status)
    return float(t.value), np.asarray(f.value)


def coarse(effects, labels):
    out = {}
    for E, l in zip(effects, labels):
        out[l] = out.get(l, 0) + E
    return list(out.values())


def axis_povm_xz(angles):
    """Uniformly random axis among the given XZ-plane angles; outcomes (i, o)."""
    n = len(angles)
    eff, lab = [], []
    for i, a in enumerate(angles):
        u = np.array([math.sin(a), 0.0, math.cos(a)])
        for o in (1, -1):
            eff.append((I2 + o * bloch(u)) / (2 * n))
            lab.append((i, o))
    return eff, lab


def cr_bound(V, w=None):
    """(Tr (sum_k pi_k v_k v_k^T)^{1/2})^2 of Lemma 9."""
    V = np.asarray(V, float)
    w = np.full(len(V), 1 / len(V)) if w is None else np.asarray(w)
    M = sum(wi * np.outer(v, v) for wi, v in zip(w, V))
    ev = np.linalg.eigvalsh(M); ev = np.where(ev > 1e-12, ev, 0.0)
    return float(np.sum(np.sqrt(ev)) ** 2)


# ---------------------------------------------------------------- E1 qubit pair
def pair_effects(theta):
    """Effects of JointPair as 2x2 matrices: dict (j,k) -> E_jk, built from the randomised procedure."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    a = np.array([0.0, 0.0, 1.0])
    ap = np.array([math.sin(theta), 0.0, math.cos(theta)])
    E = {(1, 1): 0, (1, -1): 0, (-1, 1): 0, (-1, -1): 0}
    p1 = c / (c + s)
    n1 = (a + ap) / (2 * c)
    for o in (1, -1):
        E[(o, o)] = E[(o, o)] + p1 * (I2 + o * bloch(n1)) / 2
    if s > 0:
        n2 = (a - ap) / (2 * s)
        for o in (1, -1):
            E[(o, -o)] = E[(o, -o)] + (1 - p1) * (I2 + o * bloch(n2)) / 2
    return E, a, ap


def e1_variances(theta, g=0.0):
    """Exact per-copy E[Z^2]-E[Z]^2 of the four statistics, with uniform labels and
    rho_y = (I + y r n2.sigma)/2, r = g/(2 sin(theta/2)) (g = 0: maximally mixed)."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    E, a, ap = pair_effects(theta)
    n2 = (a - ap) / np.linalg.norm(a - ap) if s > 0 else np.array([1.0, 0, 0])
    r = 0.0 if g == 0 else g / (2 * s)
    eta = 1 / (c + s)
    out = {}
    m1 = m2 = None
    stats_ = {"ideal": [], "grouped": [], "joint": [], "contrast": []}
    for y in (1, -1):
        rho = (I2 + y * r * bloch(n2)) / 2
        pA = lambda o: np.real(np.trace((I2 + o * bloch(a)) / 2 @ rho))
        pAp = lambda o: np.real(np.trace((I2 + o * bloch(ap)) / 2 @ rho))
        for b in (1, -1):
            for bp in (1, -1):
                stats_["ideal"].append((0.5 * pA(b) * pAp(bp), y * (b - bp)))
        for b in (1, -1):
            stats_["grouped"].append((0.25 * pA(b), 2 * y * b))
            stats_["grouped"].append((0.25 * pAp(b), -2 * y * b))
        for (j, k), Ejk in E.items():
            stats_["joint"].append((0.5 * np.real(np.trace(Ejk @ rho)), y * (j - k) / eta))
        for o in (1, -1):
            stats_["contrast"].append((0.5 * np.real(np.trace((I2 + o * bloch(n2)) / 2 @ rho)), 2 * s * y * o))
    for k, lst in stats_.items():
        p = np.array([q for q, _ in lst])
        z = np.array([v for _, v in lst])
        assert abs(p.sum() - 1) < 1e-12
        mean = p @ z
        out[k] = (float(p @ z**2 - mean**2), float(mean))
    return out


def _trinomial_success(B, pp, pm):
    """P[S>0] + P[S=0]/2 for S = sum of B iid in {+1,0,-1} with P(+1)=pp, P(-1)=pm."""
    k = np.arange(B + 1)  # number of nonzero steps
    pn = pp + pm
    w = stats.binom.pmf(k, B, pn)
    q = pp / pn
    # given k nonzero, S = 2 N+ - k; S>0 iff N+ > k/2
    gt = stats.binom.sf(np.floor(k / 2), k, q)
    eq = np.where(k % 2 == 0, stats.binom.pmf(k // 2, k, q), 0.0)
    return float(np.sum(w * (gt + 0.5 * eq)))


def _binom_success(n, p):
    """sum of n iid +-1 with P(+1) = p: P[S>0] + P[S=0]/2."""
    gt = stats.binom.sf(math.floor(n / 2), n, p)
    eq = stats.binom.pmf(n // 2, n, p) if n % 2 == 0 else 0.0
    return float(gt + 0.5 * eq)


def e1_success(B, theta, learner, g=0.02):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    r = g / (2 * s)
    if learner == "ideal":
        # y b and -y b' are iid +-1 with mean r*s = g/2 ; sum of 2B such
        return _binom_success(2 * B, (1 + g / 2) / 2)
    if learner == "grouped":
        nA, nB = (B + 1) // 2, B // 2
        if nA == nB:
            return _binom_success(2 * nA, (1 + g / 2) / 2)
        # weighted estimator S_A/nA + S_B/nB > 0, exact by convolution
        p = (1 + g / 2) / 2
        ka = np.arange(nA + 1)
        kb = np.arange(nB + 1)
        pa = stats.binom.pmf(ka, nA, p)
        pb = stats.binom.pmf(kb, nB, p)
        SA = (2 * ka - nA) / nA
        SB = (2 * kb - nB) / nB
        tot = SA[:, None] + SB[None, :]
        P = pa[:, None] * pb[None, :]
        return float(P[tot > 1e-12].sum() + 0.5 * P[np.abs(tot) <= 1e-12].sum())
    if learner == "joint":
        p2 = s / (c + s)
        return _trinomial_success(B, p2 * (1 + r) / 2, p2 * (1 - r) / 2)
    if learner == "contrast":
        return _binom_success(B, (1 + r) / 2)
    raise ValueError(learner)


def e1_b90(theta, learner, g=0.02, start=None):
    """smallest B with success >= 0.9 (scan downward from a bracketing upper value)."""
    lo, hi = 1, 2
    while e1_success(hi, theta, learner, g) < 0.9:
        hi *= 2
    # find the smallest B with success >= 0.9 by linear scan near the threshold
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if e1_success(mid, theta, learner, g) >= 0.9:
            hi = mid
        else:
            lo = mid
    # local downward check for non-monotonicity
    b = hi
    for cand in range(max(1, hi - 40), hi):
        if e1_success(cand, theta, learner, g) >= 0.9:
            b = cand
            break
    return b


# ---------------------------------------------------------------- tilted family
def tilted_ops(K):
    N = math.ceil(K / 2)
    maj, parity = majoranas(N)
    return parity, maj[:K], N


def tilted_candidates(K, eps):
    Z0, P, N = tilted_ops(K)
    return [math.cos(eps) * Z0 + math.sin(eps) * Pk for Pk in P]


def tilted_cover_effects(K, eps):
    """kappa-cover measurement of Thm 11(i): Z_0 with prob p = eta cos eps, else the block POVM of P_1..P_K."""
    Z0, P, N = tilted_ops(K)
    d = 2**N
    Id = np.eye(d)
    eta = 1 / (math.cos(eps) + math.sqrt(K) * math.sin(eps))
    p = eta * math.cos(eps)
    F = {}
    for b in itertools.product([1, -1], repeat=K):
        Fb = (1 - p) * (Id + sum(bi * Pi for bi, Pi in zip(b, P)) / math.sqrt(K)) / 2**K
        if all(bi == b[0] for bi in b):
            Fb = Fb + p * (Id + b[0] * Z0) / 2
        F[b] = Fb
    return F, eta, p


def tilted_success_counts(B, K, learner, rng, T, t=0.3, eps=None):
    """Hard instance J = 0, y = 1, rho_J = (I + t P_J)/2^N.  Count-level simulation (own)."""
    eps = 1 / K if eps is None else eps
    if learner == "contrast":
        # number of copies per k: multinomial(B, 1/K); outcome +1 w.p. (1 + t 1[k=J])/2
        n = rng.multinomial(B, np.full(K, 1 / K), size=T)
        p = np.full(K, 0.5)
        p[0] = (1 + t) / 2
        plus = rng.binomial(n, p)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = np.where(n > 0, (2 * plus - n) / np.maximum(n, 1), 0.0)
    elif learner == "grouped":
        base = B // K
        rem = B - base * K
        n = np.full((T, K), base)
        if rem:
            for i in range(T):
                n[i, rng.choice(K, rem, replace=False)] += 1
        p = np.full(K, 0.5)
        p[0] = (1 + t * math.sin(eps)) / 2
        plus = rng.binomial(n, p)
        est = np.where(n > 0, (2 * plus - n) / np.maximum(n, 1), 0.0)
    elif learner == "joint":
        eta = 1 / (math.cos(eps) + math.sqrt(K) * math.sin(eps))
        p0 = eta * math.cos(eps)
        nj = rng.binomial(B, 1 - p0, size=T)
        # on joint-POVM copies: law 2^-K (1 + t b_J / sqrt K): b_J biased, others fair, independent
        p = np.full(K, 0.5)
        p[0] = (1 + t / math.sqrt(K)) / 2
        plus = rng.binomial(nj[:, None], p[None, :])
        est = 2 * plus - nj[:, None]  # Z_0 copies add the same to every candidate
    else:
        raise ValueError(learner)
    est = est + rng.random(est.shape) * 1e-9 * 0  # no jitter; explicit random tie-break below
    mx = est.max(axis=1, keepdims=True)
    ties = est >= mx - 1e-12
    u = rng.random(est.shape) * ties
    sel = u.argmax(axis=1)
    return float(np.mean(sel == 0))


def tilted_success_born(B, K, learner, rng, T, t=0.3, eps=None):
    """Copy-by-copy Born-rule sampling with explicit operators (own)."""
    eps = 1 / K if eps is None else eps
    Z0, P, N = tilted_ops(K)
    d = 2**N
    rho = (np.eye(d) + t * P[0]) / d
    A = tilted_candidates(K, eps)
    wins = 0
    if learner == "joint":
        F, eta, p = tilted_cover_effects(K, eps)
        keys = list(F)
        probs = np.array([np.real(np.trace(F[b] @ rho)) for b in keys])
        probs = np.clip(probs, 0, None)
        probs /= probs.sum()
        Barr = np.array(keys)
        for _ in range(T):
            idx = rng.choice(len(keys), size=B, p=probs)
            est = Barr[idx].sum(axis=0) / eta
            mx = est.max()
            wins += rng.choice(np.flatnonzero(est >= mx - 1e-9)) == 0
        return wins / T
    # sharp measurements: probability of +1
    if learner == "contrast":
        pplus = np.array([np.real(np.trace((np.eye(d) + Pk) / 2 @ rho)) for Pk in P])
    else:
        pplus = np.array([np.real(np.trace((np.eye(d) + Ak) / 2 @ rho)) for Ak in A])
    for _ in range(T):
        if learner == "contrast":
            ks = rng.integers(0, K, size=B)
        else:
            base = B // K
            ks = np.concatenate([np.repeat(np.arange(K), base), rng.choice(K, B - base * K, replace=False)])
        o = np.where(rng.random(B) < pplus[ks], 1, -1)
        s = np.bincount(ks, weights=o, minlength=K)
        n = np.bincount(ks, minlength=K)
        est = np.where(n > 0, s / np.maximum(n, 1), 0.0)
        mx = est.max()
        wins += rng.choice(np.flatnonzero(est >= mx - 1e-12)) == 0
    return wins / T


def kl_sum(effects, P, t):
    d = P[0].shape[0]
    q0 = np.array([np.real(np.trace(E)) / d for E in effects])
    tot = 0.0
    for PJ in P:
        qJ = np.array([np.real(np.trace(E @ (np.eye(d) + t * PJ))) / d for E in effects])
        m = q0 > 1e-15
        tot += float(np.sum(q0[m] * np.log(q0[m] / qJ[m])))
    return tot


def random_povm_own(d, n, rng):
    """Random POVM: Haar-ish isometry columns. V (n*d x d) with orthonormal columns; E_o = V_o^dag V_o."""
    G = rng.standard_normal((n * d, d)) + 1j * rng.standard_normal((n * d, d))
    Q, _ = np.linalg.qr(G)
    return [Q[o * d:(o + 1) * d].conj().T @ Q[o * d:(o + 1) * d] for o in range(n)]


# ---------------------------------------------------------------- H_{m,G} hard instance (Q2)
def hmg_success(B, G, learner, rng, T, K=90, eps=0.1):
    """Hard instance: h uniform, s uniform, rho = (I + s eps A_h)/d.  Per-candidate counts."""
    m = K // G
    h = rng.integers(0, K, size=T)  # candidate index = block*G + element
    if learner == "grouped":
        # round-robin: context c gets ceil/floor of B/G copies (first B mod G contexts one extra)
        nctx = np.array([B // G + (1 if c < B % G else 0) for c in range(G)])
        n = np.tile(np.repeat(nctx[None, :], m, axis=0).reshape(-1), (T, 1))  # index block*G + c
        p = np.full((T, K), 0.5)
        p[np.arange(T), h] = (1 + eps) / 2
        plus = rng.binomial(n, p)
        est = (2 * plus - n) / np.maximum(n, 1)
    elif learner == "joint":
        p = np.full((T, K), 0.5)
        p[np.arange(T), h] = (1 + eps / math.sqrt(G)) / 2
        plus = rng.binomial(B, p)
        est = 2 * plus - B
    else:
        raise ValueError(learner)
    mx = est.max(axis=1, keepdims=True)
    ties = est >= mx - 1e-12
    sel = (rng.random(est.shape) * ties).argmax(axis=1)
    return float(np.mean(sel == h))


def xyz_born_success(B, learner, rng, T, m=10, eps=0.1):
    """Born-rule copy-by-copy for H_{m,3} (X,Y,Z per qubit), hidden h = X on qubit 0.
    The three joint outcomes on each qubit are drawn together from the cube-diagonal POVM."""
    diag = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / math.sqrt(3)
    Bvec = []
    Feff = []
    for dd in diag:
        for o in (1, -1):
            Bvec.append(np.round(o * math.sqrt(3) * dd).astype(int))
            Feff.append(0.25 * (I2 + o * bloch(dd)) / 2)
    Bvec = np.array(Bvec)
    wins = 0
    K = 3 * m
    for _ in range(T):
        s = rng.choice([1, -1], size=B)
        tot = np.zeros(K)
        cnt = np.zeros(K)
        if learner == "joint":
            for sgn in (1, -1):
                idx_s = np.flatnonzero(s == sgn)
                ns = len(idx_s)
                if ns == 0:
                    continue
                for q in range(m):
                    rho = (I2 + (sgn * eps * X if q == 0 else 0 * X)) / 2
                    pr = np.array([np.real(np.trace(F @ rho)) for F in Feff])
                    cells = rng.multinomial(ns, pr)
                    tot[3 * q:3 * q + 3] += sgn * (cells @ Bvec)
            est = tot
        else:  # grouped: round-robin contexts X, Y, Z on all qubits
            ctx = np.arange(B) % 3
            for sgn in (1, -1):
                for c in range(3):
                    sel = (s == sgn) & (ctx == c)
                    ns = int(sel.sum())
                    for q in range(m):
                        rho = (I2 + (sgn * eps * X if q == 0 else 0 * X)) / 2
                        P = [X, Y, Z][c]
                        pp = np.real(np.trace((I2 + P) / 2 @ rho))
                        k = rng.binomial(ns, pp)
                        tot[3 * q + c] += sgn * (2 * k - ns)
                        cnt[3 * q + c] += ns
            est = tot / np.maximum(cnt, 1)
        mx = est.max()
        wins += rng.choice(np.flatnonzero(est >= mx - 1e-12)) == 0
    return wins / T


# ---------------------------------------------------------------- coplanar (Q7)
def coplanar_dirs(L):
    phi = np.arange(L) * np.pi / L
    return np.stack([np.sin(phi), np.cos(phi)], axis=1)  # (x, z)


def coplanar_joint_axes(L):
    beta = 0.0 if L % 2 else 0.5
    ang = (np.arange(L) + beta) * np.pi / L
    return np.stack([np.sin(ang), np.cos(ang)], axis=1)


def coplanar_eta(L):
    return 1 / (L * math.sin(math.pi / (2 * L)))


def coplanar_mean_excess(R, B, L, learner, rng, T):
    """R: (n_inst, m, 2) Bloch vectors (x, z).  mu_{j,l} = r_j . n_l.  Returns mean excess and SE over instances."""
    n_inst, m, _ = R.shape
    nl = coplanar_dirs(L)
    mu = R @ nl.T  # (n_inst, m, L)
    ex = np.zeros((n_inst, T))
    for i in range(n_inst):
        mu_i = mu[i].reshape(-1)
        if learner == "grouping":
            nctx = np.array([B // L + (1 if c < B % L else 0) for c in range(L)])
            n = np.broadcast_to(nctx[None, None, :], (T, m, L))
            plus = rng.binomial(n, (1 + mu[i][None]) / 2)
            est = (2 * plus - n) / np.maximum(n, 1)
        else:
            if learner == "joint":
                U = coplanar_joint_axes(L)
                coef = np.sign(U @ nl.T) / coplanar_eta(L)  # (L axes, L dirs)
            else:
                M = 24
                ang = np.arange(M) * np.pi / M
                U = np.stack([np.sin(ang), np.cos(ang)], axis=1)
                coef = 2 * (U @ nl.T)
            nax = len(U)
            ru = R[i] @ U.T  # (m, nax): E[y o | axis]
            pc = np.concatenate([(1 + ru) / 2, (1 - ru) / 2], axis=1) / nax  # (m, 2 nax)
            cells = np.stack([rng.multinomial(B, pc[j], size=T) for j in range(m)], axis=1)  # (T, m, 2nax)
            diff = cells[..., :nax] - cells[..., nax:]
            est = diff @ coef / B  # (T, m, L)
        est = est.reshape(T, -1)
        mx = est.max(axis=1, keepdims=True)
        ties = est >= mx - 1e-12
        sel = (rng.random(est.shape) * ties).argmax(axis=1)
        ex[i] = (mu_i.max() - mu_i[sel]) / 2
    per = ex.mean(axis=1)
    return float(per.mean()), float(per.std(ddof=1) / math.sqrt(n_inst))


def disc_instances(rng, n_inst, m, radius=0.6):
    rr = radius * np.sqrt(rng.random((n_inst, m)))
    a = 2 * np.pi * rng.random((n_inst, m))
    return np.stack([rr * np.cos(a), rr * np.sin(a)], axis=2)

"""Numerics for "The Copy Cost of Incompatibility: Minimax Bounds for Supervised Quantum Learning with
Single-Copy Measurements".

* ``operators``        anticommuting Pauli families and exact checks of the joint POVM
* ``sdp``              joint-measurability thresholds by semidefinite programming (the only SDP implementation)
* ``selection``        Monte Carlo selection experiments on the hard instances of H_{m,G}
* ``pairs``            Monte Carlo estimation experiments for weakly incompatible qubit pairs
* ``kappa``            incompatibility number: thresholds + covering LP (Algorithm 1), Lambda, 5-cycle, random families
* ``checks``           Born-rule check of the binomial model and typical (non-adversarial) instances
* ``contrasts``        E1 (paper Q5): selecting the better of two qubit observables through their contrast (exact laws)
* ``tilted``           E2 (paper Q6): tilted family cos(eps) Z_0 + sin(eps) P_k, kappa-cover measurement,
                       median-of-means contrast learner (Algorithm 5), lower bound of Theorem 5(iii)
* ``coplanar``         E3 (paper Q7): coplanar directions per qubit; grouping, kappa-joint and random-direction learners
* ``estimation_cost``  convex program: best unbiased estimators for a fixed POVM, worst-case second moment
* ``experiments``      drivers of E1-E3 = Q5-Q7 of the paper (scripts/run_contrasts.py, notebook 06)
* ``reproduce``        drivers of the v1 data (replace the v1 standalone scripts; scripts/reproduce_v1.py)
* ``figures``          paper figures; ``style`` matplotlib style (grayscale)

The appendix (noisy circuit simulation of the randomized-basis implementation) lives in
the separate ``jointpovm`` package.
"""

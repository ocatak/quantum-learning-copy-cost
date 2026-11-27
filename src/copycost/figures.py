"""The three figures of the paper (grayscale, vector PDF, 6.4 in wide, two panels each). Every function takes the
result dictionary written by ``scripts/reproduce.py`` and returns a matplotlib figure; call
``copycost.style.setup()`` first.

    fig_scaling         Fig. 1  (results/blocks.json)   success on anticommuting blocks, raw and normalised budget
    fig_pair_selection  Fig. 2  (results/pairs.json)    B_0.9 of four learners vs angle; success curve at 20 degrees
    fig_tilted          Fig. 3  (results/tilted.json)   B_0.9 vs K; worst-case expected excess risk at K = 8
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

from .style import WIDTH, panel

GRAYS = {2: '0.0', 3: '0.30', 5: '0.52', 9: '0.72'}
MK = {2: 'o', 3: 's', 5: 'D', 9: '^'}


def _usetex() -> bool:
    return bool(plt.rcParams['text.usetex'])


def fig_scaling(r: dict):
    """Fig. 1: success probability on anticommuting blocks, raw and normalised budget."""
    B = np.array(r["B"]); eps, K = r["eps"], r["K"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.45)); fig.subplots_adjust(wspace=0.30)
    ax = axs[0]
    for G in GRAYS:
        y = np.array(r['curves'][f'grouped_G{G}']); yj = np.array(r['curves'][f'joint_G{G}'])
        ax.plot(B, y, '-', color=GRAYS[G], marker=MK[G], markevery=2, mfc=GRAYS[G], mec=GRAYS[G], label=fr'$G={G}$')
        ax.plot(B, yj, ls='none', marker=MK[G], markevery=(1, 2), mfc='white', mec=GRAYS[G], mew=0.8)
    yo = np.array(r['curves']['oracle'])
    ax.plot(B, yo, '--', color='0', lw=0.9, label=r'ideal ($G\!=\!1$)')
    ax.set_xscale('log'); ax.set_xlim(50, 3e6); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r'copy budget $B$'); ax.set_ylabel(r'$\Pr[\hat k = h]$')
    leg1 = ax.legend(loc='center right', ncol=1, borderaxespad=0.2, bbox_to_anchor=(1.01, 0.58), handlelength=1.9)
    ax.add_artist(leg1)
    h2 = [Line2D([], [], ls='none', marker='o', mfc='0', mec='0', ms=3.6),
          Line2D([], [], ls='none', marker='o', mfc='white', mec='0', mew=0.8, ms=3.6)]
    ax.legend(h2, ['grouped contexts', r'joint POVM, $\eta=1/\sqrt{G}$'], loc='lower right', borderaxespad=0.2,
              handlelength=1.0, bbox_to_anchor=(1.01, 0.0))
    panel(ax, 'a')
    ax = axs[1]
    beta = lambda Bv, G: Bv * eps ** 2 / (G * np.log(K))
    bb = np.logspace(-2, 1.3, 300)
    fano = np.clip(bb + np.log(2) / np.log(K), 0, 1)       # Fano bound of Theorem 2
    ax.fill_between(bb, fano, 1.05, color='0.88', lw=0, zorder=0)
    ax.plot(bb, fano, color='0.45', lw=0.8, zorder=1)
    ax.text(0.035, 0.80, 'excluded by Thm.~2\n(any non-adaptive\nsingle-copy POVM)' if _usetex() else
            'excluded by Thm. 2\n(any non-adaptive\nsingle-copy POVM)', fontsize=7, color='0.25', ha='left', va='center')
    for G in GRAYS:
        ax.plot(beta(B, G), r['curves'][f'grouped_G{G}'], '-', color=GRAYS[G], marker=MK[G], markevery=2,
                mfc=GRAYS[G], mec=GRAYS[G])
        ax.plot(beta(B, G), r['curves'][f'joint_G{G}'], ls='none', marker=MK[G], markevery=(1, 2), mfc='white',
                mec=GRAYS[G], mew=0.8)
    ax.plot(beta(B, 1), yo, '--', color='0', lw=0.9)
    ax.set_xscale('log'); ax.set_xlim(1e-2, 2e1); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r'normalized budget $B\varepsilon^2/(G\log K)$'); ax.set_ylabel(r'$\Pr[\hat k = h]$')
    panel(ax, 'b')
    return fig


# ------------------------------------------------------------------ Fig. 2 and Fig. 3

LEARNER_STYLE = {                     # grayscale: marker, face colour, line colour, line style
    "ideal": dict(marker='D', mfc='white', color='0.55', ls=':'),
    "grouped": dict(marker='o', mfc='0.55', color='0.55', ls='--'),
    "joint": dict(marker='s', mfc='white', color='0', ls='-'),
    "contrast": dict(marker='^', mfc='0', color='0', ls='-.'),
}


def _mk(ax, x, y, key, label=None, ms=4.0, line=False, **kw):
    st = LEARNER_STYLE[key]
    ax.plot(x, y, marker=st['marker'], mfc=st['mfc'], mec=st['color'] if st['mfc'] != 'white' else '0',
            mew=0.8, ms=ms, ls=st['ls'] if line else 'none', color=st['color'], lw=0.9, label=label, **kw)


def fig_pair_selection(e1: dict):
    """Fig. 2: (a) copies to select the better of two qubit observables, relative to the ideal learner,
    versus the angle; (b) success probability versus budget at one angle."""
    th = np.array(e1["thetas_deg"], float)
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.35)); fig.subplots_adjust(wspace=0.32)
    ax = axs[0]
    tt = np.linspace(1.2, 90, 400); t = np.radians(tt)
    c, s = np.cos(t / 2), np.sin(t / 2)
    names = {"grouped": "grouped (sharp $A$, $A'$)", "joint": r"joint POVM, $\eta^\star(\theta)$",
             "contrast": r"contrast $\boldsymbol a-\boldsymbol a'$" if _usetex() else r"contrast $a-a'$"}
    curves = {"grouped": np.full_like(tt, 2.0), "joint": 2 * s * (c + s), "contrast": 2 * s ** 2}
    for k in ("grouped", "joint", "contrast"):
        st = LEARNER_STYLE[k]
        ax.plot(tt, curves[k], ls=st['ls'], color=st['color'], lw=0.9)
        _mk(ax, th, e1["ratio_to_ideal_exact"][k], k, label=names[k])
    ax.axhline(1, color='0.55', lw=0.8, ls=':', zorder=0)
    _mk(ax, th, e1["ratio_to_ideal_exact"]["ideal"], "ideal", label="ideal (independent)")
    ax.set_yscale('log'); ax.set_xlim(0, 92); ax.set_ylim(1e-3, 5)
    ax.xaxis.set_major_locator(MultipleLocator(15))
    ax.set_xlabel(r'angle $\theta$ (deg)'); ax.set_ylabel(r'$B_{0.9}$ relative to ideal')
    h, l = ax.get_legend_handles_labels()
    order = [3, 0, 1, 2]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc='lower right', borderaxespad=0.2,
              handlelength=1.6, labelspacing=0.25)
    panel(ax, 'a')
    ax = axs[1]
    cv = e1["curve"]; B = np.array(cv["B"])
    for k in ("contrast", "joint", "ideal", "grouped"):
        st = LEARNER_STYLE[k]
        ax.plot(B, cv["exact"][k], ls=st['ls'], color=st['color'], lw=0.9)
        _mk(ax, B[::3], np.array(cv["mc"][k])[::3], k, ms=3.4)
    ax.axhline(0.9, color='0.7', lw=0.6, zorder=0)
    ax.set_xscale('log'); ax.set_ylim(0.45, 1.02); ax.set_xlim(B.min(), B.max())
    ax.set_xlabel(r'copy budget $B$'); ax.set_ylabel(r'$\Pr[\text{select } A]$' if _usetex() else r'Pr[select $A$]')
    ax.text(0.03, 0.95, fr'$\theta={cv["theta_deg"]:g}^\circ$, gap $g={e1["gap_g"]:g}$', transform=ax.transAxes,
            fontsize=7.5, va='top')
    ax.text(0.97, 0.05, 'lines: exact; markers: Monte Carlo', transform=ax.transAxes, fontsize=7, ha='right',
            va='bottom', color='0.3')
    panel(ax, 'b')
    return fig


def fig_tilted(e2: dict):
    """Fig. 3: (a) B_0.9 versus K with the predicted scalings; (b) worst-case expected excess risk over the
    tilted instances versus B, with the lower bound of Theorem 4(iii)."""
    K = np.array(e2["Ks"], float); t = e2["t"]; eps = 1 / K
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.35)); fig.subplots_adjust(wspace=0.32)
    ax = axs[0]
    names = {"contrast": r"contrast (random $P_k$)", "joint": r"$\kappa$-cover POVM", "grouped": r"grouped ($G=K$)"}
    kk = np.linspace(K.min(), K.max(), 100)
    cc = np.mean(np.array(e2["b90_mean"]["contrast"]) * t ** 2 / (K * np.log(K)))
    cg = np.mean(e2["norm_grouped_K3logK"])
    ax.plot(kk, cc * kk * np.log(kk) / t ** 2, ':', color='0.4', lw=0.9)
    ax.plot(kk, cg * kk * np.log(kk) / (t * np.sin(1 / kk)) ** 2, ':', color='0.4', lw=0.9)
    for k in ("grouped", "joint", "contrast"):
        _mk(ax, K, e2["b90_mean"][k], k, label=names[k], line=False)
    ax.text(7, cc * 7 * np.log(7) / t ** 2 * 0.42, r'$\propto K\log K/t^2$', fontsize=7, ha='left', va='top',
            color='0.3')
    gline = lambda k: cg * k * np.log(k) / (t * np.sin(1 / k)) ** 2
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3.5, 23); ax.set_ylim(80, 2e7)
    fig.canvas.draw()
    p1, p2 = ax.transData.transform([(10, gline(10)), (14, gline(14))])
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    ax.text(12.5, gline(12.5) / 3.2, r'$\propto K\log K/(t\sin\varepsilon)^2$', fontsize=7, ha='center',
            va='center', color='0.3', rotation=ang, rotation_mode='anchor')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3.5, 23); ax.set_ylim(80, 2e7)
    ax.set_xticks([4, 6, 8, 10, 12, 16, 20]); ax.set_xticklabels(['4', '6', '8', '10', '12', '16', '20'])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r'number of candidates $K$ ($\varepsilon=1/K$)'); ax.set_ylabel(r'$B_{0.9}$')
    ax.legend(loc='upper left', borderaxespad=0.2, handlelength=1.2, labelspacing=0.25)
    panel(ax, 'a')
    ax = axs[1]
    wc = e2["worst_case_excess"]; B = np.array(wc["B"], float)
    ok = np.array([v is not None for v in wc["lower_bound_expected_over_sin_eps"]])
    lb = np.array([v for v in wc["lower_bound_expected_over_sin_eps"] if v is not None])
    bb = np.logspace(np.log10(B[ok].min()), np.log10(B.max()), 100)
    lbc = np.sqrt(wc["K"] / bb) / 16
    ax.fill_between(bb, 1e-6, lbc, color='0.88', lw=0, zorder=0)
    ax.plot(bb, lbc, color='0.45', lw=0.8, zorder=1)
    for k in ("grouped", "joint", "contrast"):
        _mk(ax, B, wc["excess_over_sin_eps"][k], k, line=True, ms=3.4)
    ax.text(0.04, 0.06, r'excluded by Thm.~4(iii): $\frac{1}{16}\sqrt{K/B}$' if _usetex() else r'excluded by Thm. 4(iii): $\sqrt{K/B}/16$',
            transform=ax.transAxes, fontsize=7, color='0.25')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(5e-5, 0.8); ax.set_xlim(B.min(), B.max())
    ax.set_xlabel(r'copy budget $B$' + fr' ($K={wc["K"]}$)')
    ax.set_ylabel(r'$\max_t \mathbb{E}[\text{excess risk}]/\sin\varepsilon$' if _usetex()
                  else r'$\max_t$ E[excess risk]$/\sin\varepsilon$')
    panel(ax, 'b')
    return fig

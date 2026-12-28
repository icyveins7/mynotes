#!/usr/bin/env python3
"""Tukey-window (flat-top) plateau anomalies versus L_c.

A Tukey *window* is a cosine-tapered flat-top signal shape. It is not
Tukey's *biweight*, the robust loss used by the IRLS finish.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ad import (
    mad_sigma, lambda_from_Lc, whittaker, irls_huber, huber_then_tukey,
    HUBER_K95, TUKEY_C95,
)
from signal import N, SIGMA, SEED
from texout import Macros, save, r, sci, FIG

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})

LC = 90.0
HEIGHT = 1.20
ALPHA = 0.50  # half the Tukey window is cosine taper, half is flat
CENTRE = 160  # a gently sloping stretch of the Example-2 background
WIDTHS = (24, 45, 90)  # W << L_c, W = L_c/2, W = L_c


def tukey_window(n, centre, width, alpha=ALPHA):
    """Unit-height Tukey window of total width `width`, centred at `centre`.

    alpha is the fraction of the window occupied by the two cosine tapers
    together (scipy / Wikipedia convention). alpha=0 is a rectangle;
    alpha=1 is a Hann window. The flat interior has width (1-alpha)*width.
    """
    n = np.asarray(n, float)
    W = float(width)
    if W <= 0:
        return np.zeros_like(n)
    # local coordinate u in [0, 1] across the support
    left = centre - W / 2.0
    u = (n - left) / W
    w = np.zeros_like(n)
    inside = (u >= 0.0) & (u <= 1.0)
    uu = u[inside]
    taper = alpha / 2.0
    out = np.ones_like(uu)
    if taper > 0:
        left_t = uu < taper
        right_t = uu > 1.0 - taper
        out[left_t] = 0.5 * (1.0 + np.cos(np.pi * (uu[left_t] / taper - 1.0)))
        out[right_t] = 0.5 * (1.0 + np.cos(np.pi * ((uu[right_t] - 1.0) / taper + 1.0)))
    w[inside] = out
    return w


def make_plateau_record(width, seed=SEED):
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    bg = (2.0
          + 1.1 * np.sin(2 * np.pi * n / 420.0)
          + 0.55 * np.sin(2 * np.pi * n / 190.0 + 0.4)
          + 0.0012 * n)
    noise = rng.normal(0.0, SIGMA, size=N)
    plateau = HEIGHT * tukey_window(n, CENTRE, width, alpha=ALPHA)
    x = bg + noise + plateau
    return dict(n=n, bg=bg, noise=noise, plateau=plateau, x=x)


def plateau_mask(width, interior_only=False):
    n = np.arange(N)
    win = tukey_window(n, CENTRE, width, alpha=ALPHA)
    if interior_only:
        return win >= 0.999
    return win > 1e-12


mac = Macros('ex4')
mac.add('PlatLc', r(LC, 0))
mac.add('PlatHeight', r(HEIGHT, 2))
mac.add('PlatAlpha', r(ALPHA, 2))
mac.add('PlatCentre', str(CENTRE))
mac.add('PlatN', str(N))
lam = lambda_from_Lc(LC)
mac.add('PlatLam', r(lam, 1))

# energy-balance scales quoted in the notes, using the chapter defaults
# on a representative record (narrow width) so sigma-hat is data-driven
ref = make_plateau_record(WIDTHS[0])
sig_hat = mad_sigma(ref['x'])
delta = HUBER_K95 * sig_hat
c_t = TUKEY_C95 * sig_hat
mac.add('PlatSigmaHat', r(sig_hat, 4))
mac.add('PlatDelta', r(delta, 4))
mac.add('PlatC', r(c_t, 4))

fits = {}
rows = [
    '\\begin{tabular}{lccccc}',
    '\\toprule',
    'width $W$ & $\\ell_2$ pull & Huber pull & Tukey pull & Huber centre $|r|$ & Tukey centre $|r|$\\\\',
    '\\midrule',
]
tags = {24: 'Narrow', 45: 'Mid', 90: 'Wide'}

for W in WIDTHS:
    rec = make_plateau_record(W)
    x, bg, n = rec['x'], rec['bg'], rec['n']
    # MAD on this record; thresholds stay close across widths
    sig = mad_sigma(x)
    dlt = HUBER_K95 * sig
    cc = TUKEY_C95 * sig
    b_l2 = whittaker(x, lam)
    b_h, hist_h = irls_huber(x, lam, dlt, max_iter=40, tol=1e-8)
    _, _, b_t, hist_t = huber_then_tukey(x, lam, dlt, cc, max_iter=50, tol=1e-8)
    fits[W] = dict(rec=rec, b_l2=b_l2, b_h=b_h, b_t=b_t,
                   sig=sig, delta=dlt, c=cc, hist_h=hist_h, hist_t=hist_t)

    tag = tags[W]
    pull_l2 = float(b_l2[CENTRE] - bg[CENTRE])
    pull_h = float(b_h[CENTRE] - bg[CENTRE])
    pull_t = float(b_t[CENTRE] - bg[CENTRE])
    r_h = float(abs(x[CENTRE] - b_h[CENTRE]))
    r_t = float(abs(x[CENTRE] - b_t[CENTRE]))
    # mean pull on the flat interior
    interior = plateau_mask(W, interior_only=True)
    mean_h = float(np.mean(b_h[interior] - bg[interior])) if interior.any() else pull_h
    mean_t = float(np.mean(b_t[interior] - bg[interior])) if interior.any() else pull_t
    # Tukey weights on the interior after the finish
    w_t = hist_t[-1]['w']
    mean_wt = float(np.mean(w_t[interior])) if interior.any() else float(w_t[CENTRE])

    mac.add(f'PlatW{tag}', str(W))
    mac.add(f'PlatFlat{tag}', r((1.0 - ALPHA) * W, 1))
    mac.add(f'PlatPullL{tag}', r(pull_l2, 3))
    mac.add(f'PlatPullH{tag}', r(pull_h, 3))
    mac.add(f'PlatPullT{tag}', r(pull_t, 3))
    mac.add(f'PlatMeanH{tag}', r(mean_h, 3))
    mac.add(f'PlatMeanT{tag}', r(mean_t, 3))
    mac.add(f'PlatResidH{tag}', r(r_h, 3))
    mac.add(f'PlatResidT{tag}', r(r_t, 3))
    mac.add(f'PlatWtT{tag}', r(mean_wt, 3))
    mac.add(f'PlatHuberIters{tag}', str(len(hist_h) - 1))
    mac.add(f'PlatTukeyIters{tag}', str(len(hist_t) - 1))
    mac.add(f'PlatRatio{tag}', r(LC / W, 2))

    rows.append(
        f'$W={W}$ & ${r(pull_l2, 3)}$ & ${r(pull_h, 3)}$ & ${r(pull_t, 3)}$ & '
        f'${r(r_h, 3)}$ & ${r(r_t, 3)}$\\\\'
    )

    # data-fit vs edge-bend scales for the notes
    # ell2 plateau pull scale ~ W A^2; Huber cap ~ delta * W * A? user said ~ delta W per unit height
    mac.add(f'PlatLtwoEnergy{tag}', r(W * HEIGHT ** 2, 2))
    mac.add(f'PlatHuberEnergy{tag}', r(delta * W, 2))
    # edge bend ~ lambda A^2 / W^3
    bend = lam * HEIGHT ** 2 / (W ** 3)
    mac.add(f'PlatBend{tag}', sci(bend, 2) if bend >= 100 else r(bend, 2))

rows += ['\\bottomrule', '\\end{tabular}\n']
save('ex4_pulls.tex', '\n'.join(rows))

# rule of thumb numbers
mac.add('PlatRuleLo', r(2.0 * WIDTHS[0], 0))  # not used as 2W of narrow; keep 2 and 3
mac.add('PlatTwo', '2')
mac.add('PlatThree', '3')

# figure: three widths, four curves each
fig, ax = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True)
titles = {
    24: rf'narrow plateau: $W={WIDTHS[0]}\ll L_c={int(LC)}$',
    45: rf'intermediate plateau: $W={WIDTHS[1]}\approx L_c/2$',
    90: rf'wide plateau: $W={WIDTHS[2]}\approx L_c={int(LC)}$',
}
for i, W in enumerate(WIDTHS):
    f = fits[W]
    rec = f['rec']
    n, x, bg = rec['n'], rec['x'], rec['bg']
    ax[i].plot(n, x, color='0.72', lw=0.55, label='raw $x$')
    ax[i].plot(n, bg, 'k', lw=1.0, label=r'true background $b^\star$')
    ax[i].plot(n, f['b_l2'], 'C0', lw=1.05, label=r'ordinary $\ell_2$')
    ax[i].plot(n, f['b_h'], 'C1', lw=1.05, label='Huber IRLS')
    ax[i].plot(n, f['b_t'], 'C2', lw=1.15, label=r'Huber$\to$Tukey')
    ax[i].set_xlim(CENTRE - 100, CENTRE + 100)
    ax[i].set_ylim(1.6, 5.2)
    ax[i].set_ylabel('amplitude')
    ax[i].set_title(titles[W], fontsize=9)
    # mark the plateau support
    ax[i].axvspan(CENTRE - W / 2.0, CENTRE + W / 2.0, color='C3', alpha=0.08, zorder=0)
    if i == 0:
        ax[i].legend(fontsize=6.4, loc='upper right', ncol=2)
ax[2].set_xlabel('$n$')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_plateau.pdf')
plt.close(fig)

mac.save()
print('sigma/delta/c', sig_hat, delta, c_t)
for W in WIDTHS:
    tag = tags[W]
    print(f'W={W} pull L/H/T',
          fits[W]['b_l2'][CENTRE] - fits[W]['rec']['bg'][CENTRE],
          fits[W]['b_h'][CENTRE] - fits[W]['rec']['bg'][CENTRE],
          fits[W]['b_t'][CENTRE] - fits[W]['rec']['bg'][CENTRE])

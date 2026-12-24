#!/usr/bin/env python3
"""All matplotlib figures for the Huber IRLS chapter."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from ad import (
    huber_weights, tukey_weights, lambda_from_Lc, irls_huber, huber_then_tukey,
    whittaker, mad_sigma, heatmap_neglog10p, HUBER_K95, TUKEY_C95, frequency_response,
)
from signal import make_signal, N, SPIKE_AT, BUMP_AT, OSC_AT, LC_GOOD, LC_SMALL, LC_LARGE
from texout import Macros, r

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})
mac = Macros('figs')

# ---------------------------------------------------------------------------
# Fig 1: loss functions and IRLS weights
# ---------------------------------------------------------------------------
rr = np.linspace(-6, 6, 801)
delta = 1.345
c = 4.685
rho_l2 = 0.5 * rr ** 2
rho_h = np.where(np.abs(rr) <= delta, 0.5 * rr ** 2, delta * (np.abs(rr) - 0.5 * delta))
# Tukey bisquare loss: integral of psi(r) = r (1-(r/c)^2)^2 for |r|<c
# rho(r) = (c^2/6) (1 - (1-(r/c)^2)^3) for |r|<c, else c^2/6
u = np.clip(rr / c, -1, 1)
rho_t = np.where(np.abs(rr) < c, (c ** 2 / 6.0) * (1.0 - (1.0 - (rr / c) ** 2) ** 3), c ** 2 / 6.0)
w_l2 = np.ones_like(rr)
w_h = huber_weights(rr, delta)
w_t = tukey_weights(rr, c)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.55))
ax[0].plot(rr, rho_l2, 'C0', label=r'$\ell_2$: $\frac{1}{2} r^2$')
ax[0].plot(rr, rho_h, 'C1', label=r'Huber $\rho_\delta$, $\delta=1.345$')
ax[0].plot(rr, rho_t, 'C2', label=r'Tukey, $c=4.685$')
ax[0].axvline(delta, color='C1', ls=':', lw=.7); ax[0].axvline(-delta, color='C1', ls=':', lw=.7)
ax[0].set_xlim(-6, 6); ax[0].set_ylim(0, 8)
ax[0].set_xlabel('$r$'); ax[0].set_ylabel(r'$\rho(r)$')
ax[0].set_title('loss functions (Gaussian scale $\\sigma=1$)', fontsize=9)
ax[0].legend(fontsize=7, loc='upper center')
ax[1].plot(rr, w_l2, 'C0', label=r'$\ell_2$: $w=1$')
ax[1].plot(rr, w_h, 'C1', label=r'Huber: $\min(1,\delta/|r|)$')
ax[1].plot(rr, w_t, 'C2', label=r'Tukey: $(1-(r/c)^2)^2$')
ax[1].axvline(delta, color='C1', ls=':', lw=.7); ax[1].axvline(-delta, color='C1', ls=':', lw=.7)
ax[1].axvline(c, color='C2', ls=':', lw=.7); ax[1].axvline(-c, color='C2', ls=':', lw=.7)
ax[1].set_xlim(-6, 6); ax[1].set_ylim(-0.05, 1.15)
ax[1].set_xlabel('$r$'); ax[1].set_ylabel('$w(r)$')
ax[1].set_title('IRLS weights', fontsize=9)
ax[1].legend(fontsize=7, loc='upper right')
fig.tight_layout()
fig.savefig('../figures/fig_loss_weights.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 2: effect of lambda
# ---------------------------------------------------------------------------
p = make_signal()
x, bg, n = p['x'], p['bg'], p['n']
sig = mad_sigma(x)
delta_h = HUBER_K95 * sig
fits = {}
for tag, Lc in [('small', LC_SMALL), ('good', LC_GOOD), ('large', LC_LARGE)]:
    b, _ = irls_huber(x, lambda_from_Lc(Lc), delta_h, max_iter=40, tol=1e-8)
    fits[tag] = b

fig, ax = plt.subplots(3, 2, figsize=(6.4, 5.6), sharex=True)
specs = [
    ('small', LC_SMALL, r'too small: $L_c=10$'),
    ('good', LC_GOOD, r'well chosen: $L_c=90$'),
    ('large', LC_LARGE, r'too large: $L_c=280$'),
]
for i, (tag, Lc, title) in enumerate(specs):
    b = fits[tag]
    ax[i, 0].plot(n, x, color='0.7', lw=0.6, label='raw $x$')
    ax[i, 0].plot(n, bg, 'k', lw=1.0, label='true background')
    ax[i, 0].plot(n, b, 'C3', lw=1.1, label='Huber fit')
    ax[i, 0].set_ylabel('amplitude')
    ax[i, 0].set_ylim(0.2, 5.0)
    ax[i, 0].set_title(title, fontsize=9)
    if i == 0:
        ax[i, 0].legend(fontsize=6.5, loc='upper left', ncol=3)
    ax[i, 1].plot(n, x - b, 'C0', lw=0.7)
    ax[i, 1].axhline(0, color='k', lw=0.5)
    ax[i, 1].set_title('residual $x-b$', fontsize=9)
    ax[i, 1].set_ylabel('$r$')
ax[2, 0].set_xlabel('$n$'); ax[2, 1].set_xlabel('$n$')
fig.tight_layout()
fig.savefig('../figures/fig_lambda.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 3: full comparison on the realistic signal
# ---------------------------------------------------------------------------
lam = lambda_from_Lc(LC_GOOD)
c_t = TUKEY_C95 * sig
b_l2 = whittaker(x, lam)
b_h, _ = irls_huber(x, lam, delta_h, max_iter=40, tol=1e-8)
_, _, b_t, _ = huber_then_tukey(x, lam, delta_h, c_t, max_iter=50, tol=1e-8)

fig, ax = plt.subplots(4, 1, figsize=(6.4, 6.4), sharex=True)
ax[0].plot(n, x, color='0.55', lw=0.6, label='raw $x$')
ax[0].plot(n, bg, 'k', lw=1.1, label='true background')
ax[0].set_title('raw signal and true background', fontsize=9)
ax[0].legend(fontsize=7, loc='upper left')
ax[0].set_ylim(0.2, 5.0)
for a, b, ttl, col in [
    (ax[1], b_l2, r'ordinary $\ell_2$ Whittaker: the fit is pulled into every anomaly', 'C0'),
    (ax[2], b_h, r'Huber IRLS: bounded influence, still a little pull', 'C1'),
    (ax[3], b_t, r'Huber $\to$ Tukey: outlier weights driven to zero', 'C2'),
]:
    a.plot(n, x, color='0.75', lw=0.5)
    a.plot(n, bg, 'k', lw=0.9, label='true background')
    a.plot(n, b, col, lw=1.1, label='fit')
    a.set_title(ttl, fontsize=9)
    a.legend(fontsize=7, loc='upper left')
    a.set_ylim(0.2, 5.0)
for a in ax:
    a.set_ylabel('amplitude')
    for loc in (SPIKE_AT, BUMP_AT, OSC_AT):
        a.axvline(loc, color='0.85', lw=0.6, zorder=0)
ax[3].set_xlabel('$n$')
fig.tight_layout()
fig.savefig('../figures/fig_compare.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 4: residuals and multi-scale chi-squared heatmap
# ---------------------------------------------------------------------------
r_t = x - b_t
Ls, H = heatmap_neglog10p(r_t, sig)
fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True,
                       gridspec_kw={'height_ratios': [1.15, 1.35]})
ax[0].plot(n, r_t, 'C0', lw=0.7)
ax[0].axhline(0, color='k', lw=0.5)
ax[0].axhline(3 * sig, color='C3', ls='--', lw=0.7)
ax[0].axhline(-3 * sig, color='C3', ls='--', lw=0.7)
ax[0].set_ylabel('$r = x - b$')
ax[0].set_title(r'Tukey residual, with $\pm 3\hat\sigma$ guides', fontsize=9)
# heatmap: rows = scales, y tick labels L
# interpolate NaNs for display by nearest
Hshow = np.nan_to_num(H, nan=0.0)
vmax = np.nanpercentile(Hshow, 99.5)
im = ax[1].imshow(Hshow, aspect='auto', origin='lower', cmap='magma',
                  extent=[-0.5, N - 0.5, -0.5, len(Ls) - 0.5],
                  norm=Normalize(vmin=0, vmax=max(8.0, vmax)))
ax[1].set_yticks(range(len(Ls)))
ax[1].set_yticklabels([str(int(L)) for L in Ls])
ax[1].set_ylabel('window $L$')
ax[1].set_xlabel('$n$')
ax[1].set_title(r'multi-scale $-\log_{10} p$ of the $\chi^2_L$ energy', fontsize=9)
cb = fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02)
cb.set_label(r'$-\log_{10} p$', fontsize=8)
fig.tight_layout()
fig.savefig('../figures/fig_detect.pdf')
plt.close(fig)

# frequency-response numbers used in the text
for Lc, key in [(10, 'Ten'), (90, 'Ninety'), (280, 'Large')]:
    lam = lambda_from_Lc(Lc)
    wc = 2 * np.pi / Lc
    mac.add(f'FigHcut{key}', r(frequency_response(wc, lam), 3))
    mac.add(f'FigLam{key}', r(lam, 1) if lam >= 10 else r(lam, 2))
mac.save()
print('figures written')
print('quiet/detect heatmap max', np.nanmax(H))

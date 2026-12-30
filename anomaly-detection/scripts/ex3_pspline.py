#!/usr/bin/env python3
"""P-splines, float32 conditioning, and the coarse-knot rescue.

Produces macros, tables, the small design matrix, and the two P-spline figures.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ad import (
    D2_matrix, gram_D2, lambda_from_Lc, lambda_knot_from_Lc,
    bspline_design, cox_de_boor_levels, uniform_knots,
    whittaker_dtype, pspline_whittaker, pspline_huber_then_tukey,
    raw_whittaker_matrix, pspline_matrix, condition_number_sym,
    raw_whittaker_kappa,
    assemble_pspline_matrix, bands_of_symmetric, cholesky_band_solve,
    mad_sigma, HUBER_K95, TUKEY_C95, BSPLINE_DEGREE,
)
from signal import make_signal, N, SPIKE_AT, BUMP_AT, OSC_AT, LC_GOOD
from texout import Macros, save, r, sci, FIG

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})

mac = Macros('ex3')
EPS32 = float(np.finfo(np.float32).eps)
INV_EPS32 = 1.0 / EPS32

# ---------------------------------------------------------------------------
# Eigenvalues of D2^T D2, Nyquist vector, float32 constants
# ---------------------------------------------------------------------------
Kraw = gram_D2(N)
evK = np.linalg.eigvalsh(Kraw)
v_nyq = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N)])
D2 = D2_matrix(N)
nyq_rayleigh = float((v_nyq @ Kraw @ v_nyq) / (v_nyq @ v_nyq))
d2_nyq = D2 @ v_nyq

mac.add('PsN', str(N))
mac.add('PsEpsMach', sci(EPS32, 2))
mac.add('PsInvEps', sci(INV_EPS32, 2))
mac.add('PsEminK', sci(abs(evK[0]), 1))
mac.add('PsEmaxK', r(evK[-1], 4))
mac.add('PsNyquistRayleigh', r(nyq_rayleigh, 2))
mac.add('PsDtwoNyquist', '4')

# ---------------------------------------------------------------------------
# Concrete lambda / kappa numbers quoted in the notes
# ---------------------------------------------------------------------------
def add_lc_block(tag, Lc):
    lam = lambda_from_Lc(Lc)
    A = raw_whittaker_matrix(N, lam)
    kap, lmin, lmax = condition_number_sym(A)
    six = 6.0 * lam
    mac.add(f'PsLc{tag}', r(Lc, 0))
    mac.add(f'PsLam{tag}', sci(lam, 2))
    mac.add(f'PsSixteenLam{tag}', sci(16.0 * lam, 2))
    mac.add(f'PsSixLam{tag}', sci(six, 2))
    mac.add(f'PsKappa{tag}', sci(kap, 2))
    mac.add(f'PsLamMin{tag}', r(lmin, 4))
    mac.add(f'PsLamMax{tag}', sci(lmax, 2))
    swallowed = bool(np.float32(six) + np.float32(1.0) == np.float32(six))
    mac.add(f'PsSwallow{tag}', 'yes' if swallowed else 'no')
    mac.add(f'PsFthirtyTwoSix{tag}', r(float(np.float32(six)), 1))
    mac.add(f'PsFthirtyTwoSixPlus{tag}', r(float(np.float32(six) + np.float32(1.0)), 1))
    return lam, kap, six

add_lc_block('Ninety', 90.0)
add_lc_block('OneEighty', 180.0)
add_lc_block('FiveHundred', 500.0)

# first L_c at which float32(6 lambda) + 1 rounds back to float32(6 lambda)
Lc_swallow = None
for Lc in range(20, 801):
    six = 6.0 * lambda_from_Lc(float(Lc))
    if np.float32(six) + np.float32(1.0) == np.float32(six):
        Lc_swallow = Lc
        break
mac.add('PsLcSwallow', str(Lc_swallow))
mac.add('PsTwoTwentyFour', str(2 ** 24))

# ---------------------------------------------------------------------------
# Small design matrix and Cox--de Boor worked example
# ---------------------------------------------------------------------------
N_SMALL, H_SMALL = 13, 4.0
Bsmall, knots_small = bspline_design(N_SMALL, H_SMALL)
K_SMALL = Bsmall.shape[1]
mac.add('PsSmallN', str(N_SMALL))
mac.add('PsSmallH', r(H_SMALL, 0))
mac.add('PsSmallK', str(K_SMALL))
mac.add('PsDegree', str(BSPLINE_DEGREE))

def mat_tex(M, d=3):
    rows = []
    for i in range(M.shape[0]):
        rows.append(' & '.join(r(v, d) for v in M[i]))
    body = ' \\\\\n'.join(rows)
    return '\\begin{bmatrix}\n' + body + '\n\\end{bmatrix}'

save('ex3_Bsmall.tex', mat_tex(Bsmall, 3) + '\n')
save('ex3_knots.tex', ',\\; '.join(r(v, 0) for v in knots_small) + '\n')

# Cox--de Boor at t = 5 on the same knot grid
T_COX = 5.0
levels = cox_de_boor_levels(T_COX, knots_small, degree=BSPLINE_DEGREE)
mac.add('PsCoxT', r(T_COX, 0))
# record the nonzero cubic values
cubic = levels[-1]
nz = np.where(np.abs(cubic) > 1e-14)[0]
mac.add('PsCoxNnz', str(len(nz)))
for j, val in enumerate(cubic):
    mac.add(f'PsCoxB{j}', r(val, 4))
# degree-0/1/2 nonzero values used in the hand calculation
mac.add('PsCoxDzero', r(levels[0][4], 0))  # interval [4,8)
mac.add('PsCoxDoneA', r(levels[1][3], 2))
mac.add('PsCoxDoneB', r(levels[1][4], 2))
mac.add('PsCoxDtwoA', r(levels[2][2], 5))
mac.add('PsCoxDtwoB', r(levels[2][3], 4))
mac.add('PsCoxDtwoC', r(levels[2][4], 5))

row_sums = Bsmall.sum(axis=1)
mac.add('PsSmallRowSumMin', r(row_sums.min(), 4))
mac.add('PsSmallRowSumMax', r(row_sums.max(), 4))
mac.add('PsSmallNnzMax', str(int((np.abs(Bsmall) > 1e-14).sum(axis=1).max())))

# interior diagonal scale of B^T B on the realistic record
for h, tag in [(10.0, 'Ten'), (20.0, 'Twenty'), (40.0, 'Forty')]:
    B, _ = bspline_design(N, h)
    BtB = B.T @ B
    d = np.diag(BtB)
    interior = d[3:-3] if len(d) > 8 else d
    mac.add(f'PsK{tag}', str(B.shape[1]))
    mac.add(f'PsBtBdiag{tag}', r(interior.mean(), 2))
    mac.add(f'PsH{tag}', r(h, 0))
    mac.add(f'PsHfourth{tag}', f'{int(h ** 4):,}'.replace(',', '{,}'))

# ---------------------------------------------------------------------------
# Conditioning of P-splines at L_c = 500
# ---------------------------------------------------------------------------
Araw500 = raw_whittaker_matrix(N, lambda_from_Lc(500.0))
kap_raw500, _, _ = condition_number_sym(Araw500)
mac.add('PsKappaRawFiveHundred', sci(kap_raw500, 2))
for h, tag in [(10.0, 'Ten'), (20.0, 'Twenty'), (40.0, 'Forty')]:
    A, B, _, lamk = pspline_matrix(N, 500.0, h)
    kap, lmin, lmax = condition_number_sym(A)
    mac.add(f'PsKappaPs{tag}', sci(kap, 2))
    mac.add(f'PsLamKnot{tag}', sci(lamk, 2))
    mac.add(f'PsKappaRatio{tag}', sci(kap_raw500 / kap, 2))
    mac.add(f'PsKappaEst{tag}', sci(kap_raw500 / (h ** 4), 2))

# h trade-off: L_c / 8 and L_c / 10 at the two quoted wavelengths
mac.add('PsHmaxFiveHundred', r(500.0 / 8.0, 1))
mac.add('PsHmaxNinety', r(90.0 / 8.0, 1))

# ---------------------------------------------------------------------------
# float32 vs float64 scan: raw Whittaker vs P-splines
# ---------------------------------------------------------------------------
p = make_signal()
x = p['x']
bg = p['bg']

REL_HUGE = 1e-2
Lcs = np.arange(20, 601, dtype=float)
hs = (10.0, 20.0, 40.0)

def rel_err(b32, b64):
    b32 = np.asarray(b32, float)
    b64 = np.asarray(b64, float)
    denom = np.linalg.norm(b64)
    if denom == 0.0:
        return np.inf
    return float(np.linalg.norm(b32 - b64) / denom)

scan = {
    'Lc': Lcs,
    'kappa_raw': [],
    'rel_raw': [],
    'fail_raw': [],
    'kappa_ps': {h: [] for h in hs},
    'rel_ps': {h: [] for h in hs},
    'fail_ps': {h: [] for h in hs},
}

Lc_huge = None
Lc_chol = None
Lc_fail = None  # first huge error or Cholesky failure
# cache the three P-spline designs once; only lambda_knot changes with L_c
ps_cache = {}
for h in hs:
    B, _ = bspline_design(N, h)
    ps_cache[h] = B

for Lc in Lcs:
    lam = lambda_from_Lc(Lc)
    kap, _, _ = raw_whittaker_kappa(N, lam)
    scan['kappa_raw'].append(kap)
    try:
        b64 = whittaker_dtype(x, lam, dtype=np.float64)
        b32 = whittaker_dtype(x, lam, dtype=np.float32)
        rel = rel_err(b32, b64)
        failed = False
    except np.linalg.LinAlgError:
        rel = np.inf
        failed = True
        if Lc_chol is None:
            Lc_chol = int(Lc)
    scan['rel_raw'].append(rel)
    scan['fail_raw'].append(failed or (not np.isfinite(rel)) or rel > REL_HUGE)
    if Lc_huge is None and np.isfinite(rel) and rel > REL_HUGE:
        Lc_huge = int(Lc)
    if Lc_fail is None and (failed or (not np.isfinite(rel)) or rel > REL_HUGE):
        Lc_fail = int(Lc)

    for h in hs:
        B = ps_cache[h]
        lamk = lambda_knot_from_Lc(Lc, h)
        Aps = assemble_pspline_matrix(B, np.ones(N), lamk, dtype=np.float64)
        kap_ps, _, _ = condition_number_sym(Aps)
        scan['kappa_ps'][h].append(kap_ps)
        try:
            rhs64 = B.T @ x
            theta64 = cholesky_band_solve(
                bands_of_symmetric(Aps, BSPLINE_DEGREE), rhs64, dtype=np.float64
            )
            A32 = assemble_pspline_matrix(B, np.ones(N), lamk, dtype=np.float32)
            theta32 = cholesky_band_solve(
                bands_of_symmetric(A32, BSPLINE_DEGREE),
                np.asarray(rhs64, dtype=np.float32),
                dtype=np.float32,
            )
            b64 = B @ np.asarray(theta64, float)
            b32 = B @ np.asarray(theta32, float)
            relp = rel_err(b32, b64)
            failed_p = False
        except np.linalg.LinAlgError:
            relp = np.inf
            failed_p = True
        scan['rel_ps'][h].append(relp)
        scan['fail_ps'][h].append(failed_p)

scan['kappa_raw'] = np.array(scan['kappa_raw'])
scan['rel_raw'] = np.array(scan['rel_raw'])
for h in hs:
    scan['kappa_ps'][h] = np.array(scan['kappa_ps'][h])
    scan['rel_ps'][h] = np.array(scan['rel_ps'][h])

mac.add('PsRelHuge', sci(REL_HUGE, 0))
mac.add('PsLcHuge', str(Lc_huge) if Lc_huge is not None else 'none')
mac.add('PsLcChol', str(Lc_chol) if Lc_chol is not None else 'none')
mac.add('PsLcFail', str(Lc_fail) if Lc_fail is not None else 'none')

def rel_at(Lc, series):
    i = int(np.where(Lcs == Lc)[0][0])
    return series[i]

# relative errors at the quoted wavelengths
for Lc, tag in [(90.0, 'Ninety'), (180.0, 'OneEighty'),
                (float(Lc_fail) if Lc_fail else 90.0, 'Fail'),
                (500.0, 'FiveHundred')]:
    if Lc not in Lcs:
        continue
    rel = rel_at(Lc, scan['rel_raw'])
    mac.add(f'PsRelRaw{tag}', sci(rel, 2) if np.isfinite(rel) else r'+\infty')
    for h, htag in [(10.0, 'Ten'), (20.0, 'Twenty'), (40.0, 'Forty')]:
        relp = rel_at(Lc, scan['rel_ps'][h])
        mac.add(f'PsRelPs{htag}{tag}', sci(relp, 2) if np.isfinite(relp) else r'+\infty')

# P-spline max relative error over the whole scan (should stay tiny)
for h, htag in [(10.0, 'Ten'), (20.0, 'Twenty'), (40.0, 'Forty')]:
    finite = scan['rel_ps'][h][np.isfinite(scan['rel_ps'][h])]
    mac.add(f'PsRelPs{htag}Max', sci(float(np.max(finite)), 2))
    mac.add(f'PsFailPs{htag}', str(int(np.any(scan['fail_ps'][h]))))

# banded vs dense check in float64 at L_c = 90, h = 20
lam90 = lambda_from_Lc(LC_GOOD)
b_raw_band = whittaker_dtype(x, lam90, dtype=np.float64)
b_raw_dense = np.linalg.solve(raw_whittaker_matrix(N, lam90), x)
mac.add('PsRawBandErr', sci(np.max(np.abs(b_raw_band - b_raw_dense)), 1))
b_ps, theta, B20, lamk20 = pspline_whittaker(x, LC_GOOD, 20.0, dtype=np.float64)
A20 = assemble_pspline_matrix(B20, np.ones(N), lamk20, dtype=np.float64)
theta_dense = np.linalg.solve(A20, B20.T @ x)
mac.add('PsPsBandErr', sci(np.max(np.abs(theta - theta_dense)), 1))
mac.add('PsLamKnotTwentyNinety', sci(lamk20, 2))

# smoothing quality: raw vs P-spline RMSE on clean samples, L_c = 90, h = 20
clean = np.ones(N, dtype=bool)
clean[SPIKE_AT - 6:SPIKE_AT + 7] = False
clean[BUMP_AT - 30:BUMP_AT + 31] = False
clean[OSC_AT - 35:OSC_AT + 36] = False

def rmse(b, mask):
    return float(np.sqrt(np.mean((b[mask] - bg[mask]) ** 2)))

mac.add('PsRmseRawNinety', r(rmse(b_raw_band, clean), 4))
mac.add('PsRmsePsNinety', r(rmse(b_ps, clean), 4))

# robust P-spline on the realistic record
sig = mad_sigma(x)
delta = HUBER_K95 * sig
c_t = TUKEY_C95 * sig
b_h, hist_h, b_t, hist_t, _, _ = pspline_huber_then_tukey(
    x, LC_GOOD, 20.0, delta, c_t, max_iter=40, tol=1e-8
)
mac.add('PsHuberIters', str(len(hist_h) - 1))
mac.add('PsTukeyIters', str(len(hist_t) - 1))
mac.add('PsRmseHuber', r(rmse(b_h, clean), 4))
mac.add('PsRmseTukey', r(rmse(b_t, clean), 4))
mac.add('PsBumpPullT', r(b_t[BUMP_AT] - bg[BUMP_AT], 4))
mac.add('PsLcGood', r(LC_GOOD, 0))
mac.add('PsHalfBW', '3')
mac.add('PsNdiag', '7')

# compact results table
rows = [
    '\\begin{tabular}{lcccc}',
    '\\toprule',
    '$L_c$ & raw $\\kappa$ & raw $\\mathtt{float32}$ rel.\\ err. & P-spline $h=20$ $\\kappa$ & P-spline $h=20$ rel.\\ err.\\\\',
    '\\midrule',
]
for Lc in (float(Lc_fail), 90.0, 180.0, 500.0):
    i = int(np.where(Lcs == Lc)[0][0])
    rel = scan['rel_raw'][i]
    rels = sci(rel, 2) if np.isfinite(rel) else r'\infty'
    relp = scan['rel_ps'][20.0][i]
    relps = sci(relp, 2) if np.isfinite(relp) else r'\infty'
    rows.append(
        f'${r(Lc, 0)}$ & ${sci(scan["kappa_raw"][i], 2)}$ & ${rels}$ & '
        f'${sci(scan["kappa_ps"][20.0][i], 2)}$ & ${relps}$\\\\'
    )
rows += ['\\bottomrule', '\\end{tabular}\n']
save('ex3_scan.tex', '\n'.join(rows))

# ---------------------------------------------------------------------------
# Figure: cubic B-spline bumps, partition of unity
# ---------------------------------------------------------------------------
h_fig = 20.0
Bfig, knots_fig = bspline_design(N, h_fig)
tt = np.linspace(0, 220, 900)
from ad import cox_de_boor_levels as _levels
Kfig = Bfig.shape[1]
js = list(range(4, min(Kfig - 3, 12)))
level_rows = np.vstack([_levels(t, knots_fig, degree=3)[-1] for t in tt])

fig, ax = plt.subplots(figsize=(6.4, 2.7))
for j in js:
    ax.plot(tt, level_rows[:, j], lw=1.0)
ax.plot(tt, level_rows.sum(axis=1), 'k--', lw=0.9, label=r'$\sum_j B_j(t)$')
knots_in = knots_fig[(knots_fig >= 0) & (knots_fig <= N - 1)]
for kv in knots_in:
    ax.axvline(kv, color='0.85', lw=0.5, zorder=0)
ax.set_xlim(0, 220)
ax.set_ylim(-0.05, 1.2)
ax.set_ylabel(r'$B_j(t)$')
ax.set_xlabel('$t$ (samples)')
ax.set_title(r'cubic B-splines on a coarse grid, $h=20$', fontsize=9)
if len(knots_in) >= 2:
    k0, k1 = knots_in[1], knots_in[2]
    ax.annotate('', xy=(k1, 1.08), xytext=(k0, 1.08),
                arrowprops=dict(arrowstyle='<->', color='0.2', lw=0.8))
    ax.text(0.5 * (k0 + k1), 1.11, r'$h$', ha='center', va='bottom', fontsize=8)
ax.legend(fontsize=7, loc='upper right')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_pspline_bumps.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure: subsample-and-interpolate versus a cubic B-spline curve
# A synthetic bend makes the linear-interpolant corners visible at h=20.
# ---------------------------------------------------------------------------
n = p['n']
h_sub = 20.0
n_syn = 161
t_syn = np.arange(n_syn, dtype=float)
bg_syn = 2.0 + 0.9 * np.sin(2.0 * np.pi * t_syn / 80.0)
knot_idx = np.arange(0, n_syn, int(h_sub))
lin = np.interp(t_syn, knot_idx, bg_syn[knot_idx])
Bsub, _ = bspline_design(n_syn, h_sub)
theta_sub, *_ = np.linalg.lstsq(Bsub, bg_syn, rcond=None)
cub = Bsub @ theta_sub
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(t_syn, bg_syn, color='0.75', lw=0.8, label='smooth curve')
ax.plot(t_syn, lin, 'C1--', lw=1.15, label='linear interpolant of every $h$-th sample')
ax.plot(t_syn, cub, 'C0', lw=1.2, label='cubic B-spline fit')
ax.plot(knot_idx, bg_syn[knot_idx], 'ko', ms=3.5, label='samples kept every $h=20$')
ax.set_xlim(0, n_syn - 1)
ax.set_xlabel('$n$')
ax.set_ylabel('amplitude')
ax.set_title(r'linear interpolation versus a cubic B-spline, $h=20$', fontsize=9)
ax.legend(fontsize=6.5, loc='upper right')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_pspline_subsample.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure: coarse P-spline fit on the realistic record
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(n, x, color='0.7', lw=0.55, label='raw $x$')
ax.plot(n, bg, 'k', lw=1.0, label='true background')
ax.plot(n, b_t, 'C2', lw=1.15, label=r'Huber$\to$Tukey P-spline')
ax.set_xlim(0, N - 1)
ax.set_ylim(0.2, 5.0)
ax.set_xlabel('$n$')
ax.set_ylabel('amplitude')
ax.set_title(r'coarse fit $b=B\theta$ on the realistic record', fontsize=9)
ax.legend(fontsize=7, loc='upper left', ncol=3)
for loc in (SPIKE_AT, BUMP_AT, OSC_AT):
    ax.axvline(loc, color='0.85', lw=0.6, zorder=0)
fig.tight_layout()
fig.savefig(f'{FIG}/fig_pspline_basis.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure: float32 conditioning cliff
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
ax[0].loglog(Lcs, scan['kappa_raw'], 'C3', lw=1.3, label=r'raw Whittaker, $h=1$')
for h, col in [(10.0, 'C0'), (20.0, 'C1'), (40.0, 'C2')]:
    ax[0].loglog(Lcs, scan['kappa_ps'][h], col, lw=1.15, label=rf'P-spline, $h={int(h)}$')
ax[0].axhline(INV_EPS32, color='k', ls='--', lw=0.8,
              label=r'$1/\epsilon_{\mathrm{float32}}\approx 8.4\times 10^6$')
if Lc_fail is not None:
    ax[0].axvline(Lc_fail, color='C3', ls=':', lw=0.9)
    ax[0].text(Lc_fail * 1.03, 2e3, rf'raw fail $L_c={Lc_fail}$',
               color='C3', fontsize=7, rotation=90, va='bottom')
ax[0].set_ylabel(r'condition number $\kappa$')
ax[0].set_title(r'condition number versus cutoff wavelength $L_c$', fontsize=9)
ax[0].legend(fontsize=6.5, loc='upper left')
ax[0].set_ylim(1e1, 1e10)

def rel_plot(series):
    y = np.array(series, float)
    y[~np.isfinite(y)] = 1e2
    y = np.maximum(y, 1e-16)
    return y

ax[1].loglog(Lcs, rel_plot(scan['rel_raw']), 'C3', lw=1.3, label=r'raw $\mathtt{float32}$ vs $\mathtt{float64}$')
for h, col in [(10.0, 'C0'), (20.0, 'C1'), (40.0, 'C2')]:
    ax[1].loglog(Lcs, rel_plot(scan['rel_ps'][h]), col, lw=1.15,
                 label=rf'P-spline $h={int(h)}$')
ax[1].axhline(REL_HUGE, color='k', ls='--', lw=0.8, label=r'huge-error cut $10^{-2}$')
if Lc_fail is not None:
    ax[1].axvline(Lc_fail, color='C3', ls=':', lw=0.9)
if Lc_chol is not None:
    ax[1].axvline(Lc_chol, color='0.3', ls=':', lw=0.8)
    ax[1].text(Lc_chol * 1.03, 1e-12, rf'Cholesky fail $L_c={Lc_chol}$',
               color='0.2', fontsize=7, rotation=90, va='bottom')
ax[1].set_xlabel(r'cutoff wavelength $L_c$ (samples)')
ax[1].set_ylabel('relative error')
ax[1].legend(fontsize=6.5, loc='upper left')
ax[1].set_ylim(1e-8, 2e2)
fig.tight_layout()
fig.savefig(f'{FIG}/fig_float32_cliff.pdf')
plt.close(fig)

mac.save()
print('swallow Lc', Lc_swallow)
print('huge Lc', Lc_huge, 'chol Lc', Lc_chol, 'fail Lc', Lc_fail)
print('kappa raw 500', kap_raw500)
print('rel raw 500', rel_at(500.0, scan['rel_raw']))
print('rel ps h20 500', rel_at(500.0, scan['rel_ps'][20.0]))
print('rel ps max h10/h20/h40',
      np.nanmax(scan['rel_ps'][10.0]),
      np.nanmax(scan['rel_ps'][20.0]),
      np.nanmax(scan['rel_ps'][40.0]))
print('rmse raw/ps/huber/tukey',
      rmse(b_raw_band, clean), rmse(b_ps, clean), rmse(b_h, clean), rmse(b_t, clean))
print('band errs', np.max(np.abs(b_raw_band - b_raw_dense)),
      np.max(np.abs(theta - theta_dense)))
print('small B', Bsmall.shape, 'row sums', row_sums.min(), row_sums.max())

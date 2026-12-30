#!/usr/bin/env python3
"""Moving-average and running-median backgrounds versus Huber/Tukey IRLS.

Every number, table and figure in the cheap-filter section of Chapter 2 is
written here. Window lengths are odd. Ends use a truncated window.
The primary cheap-filter window is the larger of 2W+1 and the odd moving-average
length whose -3 dB cutoff wavelength is closest to the IRLS cutoff Lc. The
same length is used for the moving average and the running median. An oracle
scan over L, which minimises RMSE against the true background, is retained
only as an upper bound.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ad import (
    mad_sigma, lambda_from_Lc, irls_huber, huber_then_tukey,
    moving_average, running_median, HUBER_K95, TUKEY_C95,
)
from signal import N, SIGMA, SEED, LC_GOOD
from texout import Macros, save, r, FIG

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})

LC = float(LC_GOOD)
SCAN_LO, SCAN_HI = 5, 201


def odd_range(lo, hi):
    lo = int(lo) if int(lo) % 2 else int(lo) + 1
    return list(range(lo, int(hi) + 1, 2))


def rmse(b, bg, mask=None):
    b = np.asarray(b, float)
    bg = np.asarray(bg, float)
    if mask is None:
        return float(np.sqrt(np.mean((b - bg) ** 2)))
    return float(np.sqrt(np.mean((b[mask] - bg[mask]) ** 2)))


def ex2_background(n):
    n = np.asarray(n, float)
    return (2.0
            + 1.1 * np.sin(2 * np.pi * n / 420.0)
            + 0.55 * np.sin(2 * np.pi * n / 190.0 + 0.4)
            + 0.0012 * n)


def rectangle(n, centre, width, height):
    n = np.asarray(n)
    a = np.zeros(len(n))
    half = int(width) // 2
    lo = max(0, int(centre) - half)
    hi = min(len(n), int(centre) + half + 1)
    a[lo:hi] = float(height)
    return a


def irls_pair(x, Lc=LC):
    sig = mad_sigma(x)
    delta = HUBER_K95 * sig
    c = TUKEY_C95 * sig
    lam = lambda_from_Lc(Lc)
    b_h, hist_h = irls_huber(x, lam, delta, max_iter=40, tol=1e-8)
    _, _, b_t, hist_t = huber_then_tukey(x, lam, delta, c, max_iter=50, tol=1e-8)
    return dict(b_h=b_h, b_t=b_t, sig=sig, delta=delta, c=c, lam=lam,
                hist_h=hist_h, hist_t=hist_t)


def scan_filter(x, bg, filt, lengths):
    best_L, best_e = None, np.inf
    curve = []
    for L in lengths:
        b = filt(x, L)
        e = rmse(b, bg)
        curve.append((L, e, b))
        if e < best_e:
            best_L, best_e = L, e
    best_b = filt(x, best_L)
    return best_L, best_e, best_b, curve


def mavg_gain(L, omega):
    omega = np.asarray(omega, float)
    return np.sin(L * omega / 2.0) / (L * np.sin(omega / 2.0))


def mavg_m3db_wavelength(L):
    """Wavelength at which the moving-average gain first falls to 1/sqrt(2)."""
    target = 1.0 / np.sqrt(2.0)
    # Gain falls monotonically from 1 to 0 between omega=0 and the first zero.
    lo, hi = 1e-6, 2.0 * np.pi / L
    if mavg_gain(L, hi) > target:
        return np.nan
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mavg_gain(L, mid) > target:
            lo = mid
        else:
            hi = mid
    return 2.0 * np.pi / (0.5 * (lo + hi))


def smooth_length(Lc):
    best = None
    for L in odd_range(3, 201):
        wave = mavg_m3db_wavelength(L)
        if not np.isfinite(wave):
            continue
        err = abs(wave - Lc)
        if best is None or err < best[0]:
            best = (err, L, wave)
    return best[1], best[2]


LSMOOTH, LSMOOTH_WAVE = smooth_length(LC)


def practical_length(W):
    return max(2 * int(W) + 1, LSMOOTH)


def fit_bundle(x, bg, W, lengths=None):
    if lengths is None:
        lengths = odd_range(SCAN_LO, SCAN_HI)
    irls = irls_pair(x)
    Lm, em, bm, curve_m = scan_filter(x, bg, running_median, lengths)
    La, ea, ba, curve_a = scan_filter(x, bg, moving_average, lengths)
    Lrule = practical_length(W)
    bm_rule = running_median(x, Lrule)
    ba_rule = moving_average(x, Lrule)
    return dict(
        irls=irls, Lm=Lm, em=em, bm=bm, curve_m=curve_m,
        La=La, ea=ea, ba=ba, curve_a=curve_a,
        Lrule=Lrule, bm_rule=bm_rule, ba_rule=ba_rule,
        em_rule=rmse(bm_rule, bg), ea_rule=rmse(ba_rule, bg),
        rmse_h=rmse(irls['b_h'], bg), rmse_t=rmse(irls['b_t'], bg),
    )


def add_fit_macros(mac, tag, bundle, bg, centres):
    mac.add(f'Chp{tag}RuleL', str(bundle['Lrule']))
    mac.add(f'Chp{tag}MedL', str(bundle['Lm']))
    mac.add(f'Chp{tag}AvgL', str(bundle['La']))
    mac.add(f'Chp{tag}RmseMedRule', r(bundle['em_rule'], 4))
    mac.add(f'Chp{tag}RmseAvgRule', r(bundle['ea_rule'], 4))
    mac.add(f'Chp{tag}RmseMed', r(bundle['em'], 4))
    mac.add(f'Chp{tag}RmseAvg', r(bundle['ea'], 4))
    mac.add(f'Chp{tag}RmseHuber', r(bundle['rmse_h'], 4))
    mac.add(f'Chp{tag}RmseTukey', r(bundle['rmse_t'], 4))
    mac.add(f'Chp{tag}SigmaHat', r(bundle['irls']['sig'], 4))
    mac.add(f'Chp{tag}Delta', r(bundle['irls']['delta'], 4))
    mac.add(f'Chp{tag}C', r(bundle['irls']['c'], 4))
    for i, c0 in enumerate(centres):
        suf = '' if len(centres) == 1 else str(i + 1)
        mac.add(f'Chp{tag}PullMedRule{suf}', r(bundle['bm_rule'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}PullAvgRule{suf}', r(bundle['ba_rule'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}PullMed{suf}', r(bundle['bm'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}PullAvg{suf}', r(bundle['ba'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}PullHuber{suf}', r(bundle['irls']['b_h'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}PullTukey{suf}', r(bundle['irls']['b_t'][c0] - bg[c0], 3))
        mac.add(f'Chp{tag}Bg{suf}', r(bg[c0], 3))


def plot_comparison(path, n, x, bg, bundle, title, vlines=(), xlim=None, ylim=None,
                    shade=None, extra_raw=None):
    b_h, b_t = bundle['irls']['b_h'], bundle['irls']['b_t']
    fig, ax = plt.subplots(5, 1, figsize=(6.4, 7.6), sharex=True)
    rows = [
        (None, None, 'raw record and true background'),
        (bundle['ba_rule'], 'C0', rf'moving average, $L={bundle["Lrule"]}$'),
        (bundle['bm_rule'], 'C1', rf'running median, $L={bundle["Lrule"]}$'),
        (b_h, 'C3', 'Huber IRLS'),
        (b_t, 'C2', r'Huber$\to$Tukey'),
    ]
    for i, (fit, col, ttl) in enumerate(rows):
        ax[i].plot(n, x, color='0.72', lw=0.5, label='raw $x$')
        ax[i].plot(n, bg, 'k', lw=1.0, label=r'true background $b^\star$')
        if i == 0 and extra_raw is not None:
            extra_raw(ax[i])
        if fit is not None:
            ax[i].plot(n, fit, col, lw=1.1, label='fit')
        if shade is not None:
            for lo, hi in shade:
                ax[i].axvspan(lo, hi, color='C3', alpha=0.08, zorder=0)
        for v in vlines:
            ax[i].axvline(v, color='0.85', lw=0.6, zorder=0)
        ax[i].set_ylabel('amplitude')
        ax[i].set_title(ttl, fontsize=9)
        if ylim is not None:
            ax[i].set_ylim(*ylim)
        if xlim is not None:
            ax[i].set_xlim(*xlim)
        if i == 0:
            ncol = 2 if extra_raw is None else 2
            ax[i].legend(fontsize=6.5, loc='upper right', ncol=ncol)
        elif i == 1:
            ax[i].legend(fontsize=6.5, loc='upper right', ncol=3)
    ax[-1].set_xlabel('$n$')
    fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


mac = Macros('ex7')
mac.add('ChpN', str(N))
mac.add('ChpSigmaTrue', r(SIGMA, 2))
mac.add('ChpLc', r(LC, 0))
mac.add('ChpLam', r(lambda_from_Lc(LC), 1))
mac.add('ChpScanLo', str(SCAN_LO))
mac.add('ChpScanHi', str(SCAN_HI))
wc = 2.0 * np.pi / LC
mac.add('ChpSmoothL', str(LSMOOTH))
mac.add('ChpSmoothWave', r(LSMOOTH_WAVE, 2))
mac.add('ChpSmoothGain', r(mavg_gain(LSMOOTH, wc), 4))
mac.add('ChpMthree', r(1.0 / np.sqrt(2.0), 4))
for Lnb in (LSMOOTH - 2, LSMOOTH + 2):
    mac.add(f'ChpSmoothGain{Lnb}', r(mavg_gain(Lnb, wc), 4))
    mac.add(f'ChpSmoothWave{Lnb}', r(mavg_m3db_wavelength(Lnb), 2))
    mac.add(f'ChpSmoothLnb{Lnb}', str(Lnb))

# ---------------------------------------------------------------------------
# Window-length toy: isolated plateau, no noise
# ---------------------------------------------------------------------------
Wtoy = 11
Atoy = 2.0
Ntoy = 81
ctoy = 40
nt = np.arange(Ntoy)
bg_toy = np.zeros(Ntoy)
x_toy = bg_toy + rectangle(nt, ctoy, Wtoy, Atoy)
L_half = Wtoy  # L = W
L_mid = 17     # about 1.5 W
L_safe = 2 * Wtoy + 1
L_long = 3 * Wtoy
mac.add('ChpToyW', str(Wtoy))
mac.add('ChpToyA', r(Atoy, 1))
mac.add('ChpToyN', str(Ntoy))
mac.add('ChpToyCentre', str(ctoy))
mac.add('ChpToyLhalf', str(L_half))
mac.add('ChpToyLmid', str(L_mid))
mac.add('ChpToyLsafe', str(L_safe))
mac.add('ChpToyLlong', str(L_long))
mac.add('ChpToyHalfCount', str(Wtoy))  # anomalous samples in a window of length W
# For L=17, anomalous count is still W=11, background count = 17-11 = 6
mac.add('ChpToyMidBgCount', str(L_mid - Wtoy))
mac.add('ChpToySafeBgCount', str(L_safe - Wtoy))
mac.add('ChpToyLongBgCount', str(L_long - Wtoy))

toy_Ls = [L_half, L_mid, L_safe, L_long]
toy_tags = {L_half: 'Half', L_mid: 'Mid', L_safe: 'Safe', L_long: 'Long'}
fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.6), sharex=True, sharey=True)
for i, L in enumerate(toy_Ls):
    med = running_median(x_toy, L)
    avg = moving_average(x_toy, L)
    tag = toy_tags[L]
    mac.add(f'ChpToyMed{tag}', r(med[ctoy], 3))
    mac.add(f'ChpToyAvg{tag}', r(avg[ctoy], 3))
    mac.add(f'ChpToyRmseMed{tag}', r(rmse(med, bg_toy), 3))
    mac.add(f'ChpToyRmseAvg{tag}', r(rmse(avg, bg_toy), 3))
    mac.add(f'ChpToyAvgBias{tag}', r(Atoy * Wtoy / L, 3))
    a = ax[i // 2, i % 2]
    a.plot(nt, x_toy, color='0.65', lw=0.8, label='record')
    a.plot(nt, bg_toy, 'k', lw=1.0, label=r'$b^\star$')
    a.plot(nt, med, 'C1', lw=1.15, label='median')
    a.plot(nt, avg, 'C0', lw=1.05, label='average')
    a.set_title(rf'$L={L}$', fontsize=9)
    a.set_ylim(-0.35, 2.45)
    if i == 0:
        a.legend(fontsize=6.4, loc='upper right', ncol=2)
    if i // 2 == 1:
        a.set_xlabel('$n$')
    if i % 2 == 0:
        a.set_ylabel('amplitude')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_cheap_window.pdf')
plt.close(fig)

# Isolated plateau self-check used by the notes: L=W sits on the plateau,
# L=2W+1 recovers the background at the centre.
assert abs(running_median(x_toy, L_half)[ctoy] - Atoy) < 1e-12
assert abs(running_median(x_toy, L_safe)[ctoy] - 0.0) < 1e-12
assert abs(moving_average(x_toy, L_safe)[ctoy] - Atoy * Wtoy / L_safe) < 1e-12

# ---------------------------------------------------------------------------
# Curvature bias of a running median, Example-2 background, no noise
# ---------------------------------------------------------------------------
n = np.arange(N)
bg_ex2 = ex2_background(n)
trough = int(np.argmin(bg_ex2))
mac.add('ChpTrough', str(trough))
mac.add('ChpTroughBg', r(bg_ex2[trough], 3))
bias_Ls = [21, 43, 63, 83]
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
ax[0].plot(n, bg_ex2, 'k', lw=1.1, label=r'$b^\star$')
cols = ['C0', 'C1', 'C2', 'C3']
for L, col in zip(bias_Ls, cols):
    med = running_median(bg_ex2, L)
    avg = moving_average(bg_ex2, L)
    mac.add(f'ChpBiasL{L}', str(L))
    mac.add(f'ChpBiasMedRmse{L}', r(rmse(med, bg_ex2), 4))
    mac.add(f'ChpBiasAvgRmse{L}', r(rmse(avg, bg_ex2), 4))
    mac.add(f'ChpBiasMedTrough{L}', r(med[trough] - bg_ex2[trough], 4))
    mac.add(f'ChpBiasAvgTrough{L}', r(avg[trough] - bg_ex2[trough], 4))
    ax[0].plot(n, med, col, lw=0.95, label=rf'median $L={L}$')
ax[0].set_xlim(240, 400)
ax[0].set_xlabel('$n$')
ax[0].set_ylabel('amplitude')
ax[0].set_title('running median on a curved background', fontsize=9)
ax[0].legend(fontsize=6.2, loc='upper right')
scan_bias = odd_range(5, 161)
rmse_med_bias = [rmse(running_median(bg_ex2, L), bg_ex2) for L in scan_bias]
rmse_avg_bias = [rmse(moving_average(bg_ex2, L), bg_ex2) for L in scan_bias]
ax[1].plot(scan_bias, rmse_med_bias, 'C1', lw=1.15, label='running median')
ax[1].plot(scan_bias, rmse_avg_bias, 'C0', lw=1.15, label='moving average')
ax[1].set_xlabel('window length $L$')
ax[1].set_ylabel(r'RMSE against $b^\star$')
ax[1].set_title('curvature error grows with $L$', fontsize=9)
ax[1].legend(fontsize=7, loc='upper left')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_cheap_bias.pdf')
plt.close(fig)

# linear-trend edge bias, no noise, slope matching the edge example
slope = 0.012
bg_line = 1.0 + slope * n
L_edge = practical_length(17)  # practical length of the edge example, W = 17
med_line = running_median(bg_line, L_edge)
avg_line = moving_average(bg_line, L_edge)
mac.add('ChpLineSlope', r(slope, 3))
mac.add('ChpLineL', str(L_edge))
mac.add('ChpLineMed0', r(med_line[0], 4))
mac.add('ChpLineAvg0', r(avg_line[0], 4))
mac.add('ChpLineBg0', r(bg_line[0], 4))
mac.add('ChpLineMedMid', r(med_line[N // 2], 4))
mac.add('ChpLineBgMid', r(bg_line[N // 2], 4))
mac.add('ChpLineMed0Bias', r(med_line[0] - bg_line[0], 4))
mac.add('ChpLineAvg0Bias', r(avg_line[0] - bg_line[0], 4))
# interior RMSE, ignoring 2L samples at each end
interior = slice(2 * L_edge, N - 2 * L_edge)
mask_int = np.zeros(N, dtype=bool)
mask_int[interior] = True
mac.add('ChpLineMedInt', r(rmse(med_line[mask_int], bg_line[mask_int]), 4))
mac.add('ChpLineAvgInt', r(rmse(avg_line[mask_int], bg_line[mask_int]), 4))
mac.add('ChpLineMedIntMax', r(np.max(np.abs(med_line[mask_int] - bg_line[mask_int])), 4))
mac.add('ChpLineAvgIntMax', r(np.max(np.abs(avg_line[mask_int] - bg_line[mask_int])), 4))

# ---------------------------------------------------------------------------
# Example A: plateau in the trough of the Example-2 background
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
noise_a = rng.normal(0.0, SIGMA, size=N)
Wa, Aa, ca = 19, 1.20, trough
anom_a = rectangle(n, ca, Wa, Aa)
xa = bg_ex2 + noise_a + anom_a
bun_a = fit_bundle(xa, bg_ex2, Wa)
mac.add('ChpCurvedW', str(Wa))
mac.add('ChpCurvedA', r(Aa, 2))
mac.add('ChpCurvedCentre', str(ca))
mac.add('ChpCurvedTwoW', str(2 * Wa + 1))
add_fit_macros(mac, 'Curved', bun_a, bg_ex2, [ca])
plot_comparison(
    f'{FIG}/fig_cheap_curved.pdf', n, xa, bg_ex2, bun_a,
    title='',
    vlines=(ca,),
    shade=[(ca - Wa / 2.0, ca + Wa / 2.0)],
    ylim=(0.2, 4.6),
)

# ---------------------------------------------------------------------------
# Example B: three nearby plateaus
# ---------------------------------------------------------------------------
rng = np.random.default_rng(3)
noise_b = rng.normal(0.0, SIGMA, size=N)
Wb, Ab, gap = 15, 1.20, 4
c1 = 210
c2 = c1 + Wb + gap
anom_b = rectangle(n, c1, Wb, Ab) + rectangle(n, c2, Wb, Ab)
xb = bg_ex2 + noise_b + anom_b
bun_b = fit_bundle(xb, bg_ex2, Wb)
span = (c2 + Wb // 2) - (c1 - Wb // 2) + 1
mac.add('ChpClustW', str(Wb))
mac.add('ChpClustA', r(Ab, 2))
mac.add('ChpClustGap', str(gap))
mac.add('ChpClustCOne', str(c1))
mac.add('ChpClustCTwo', str(c2))
mac.add('ChpClustSpan', str(span))
mac.add('ChpClustTwoW', str(2 * Wb + 1))
add_fit_macros(mac, 'Clust', bun_b, bg_ex2, [c1, c2])
# the practical window centred on the first plateau
L_rule_b = bun_b['Lrule']
med_rule_b = bun_b['bm_rule']
half_rule = L_rule_b // 2
win = slice(c1 - half_rule, c1 + half_rule + 1)
n_anom_win = int(np.sum(anom_b[win] > 0))
mac.add('ChpClustAnomInWin', str(n_anom_win))
mac.add('ChpClustWinLen', str(L_rule_b))
mac.add('ChpClustHalfWin', str(half_rule + 1))  # majority threshold: floor(L/2)+1
plot_comparison(
    f'{FIG}/fig_cheap_cluster.pdf', n, xb, bg_ex2, bun_b,
    title='',
    vlines=(c1, c2),
    shade=[(c1 - Wb / 2.0, c1 + Wb / 2.0),
           (c2 - Wb / 2.0, c2 + Wb / 2.0)],
    xlim=(150, 290),
    ylim=(1.4, 4.6),
)

# ---------------------------------------------------------------------------
# Example B2: two overlapping Gaussian bumps
# ---------------------------------------------------------------------------
def gaussian_bump(n, centre, sigma, height):
    n = np.asarray(n, float)
    return float(height) * np.exp(-0.5 * ((n - float(centre)) / float(sigma)) ** 2)


def half_height_span(anom, peak):
    idx = np.where(np.asarray(anom) >= 0.5 * float(peak))[0]
    return int(idx[-1] - idx[0] + 1), int(idx[0]), int(idx[-1])


rng = np.random.default_rng(4)
noise_g = rng.normal(0.0, SIGMA, size=N)
Sg, Ag, sepg = 6.0, 1.20, 16
cg1 = 210
cg2 = cg1 + sepg
g1 = gaussian_bump(n, cg1, Sg, Ag)
g2 = gaussian_bump(n, cg2, Sg, Ag)
anom_g = g1 + g2
Wg, g_lo, g_hi = half_height_span(g1, Ag)
Wfused, f_lo, f_hi = half_height_span(anom_g, Ag)
xg = bg_ex2 + noise_g + anom_g
bun_g = fit_bundle(xg, bg_ex2, Wg)
# isolated bump of the same shape, same noise, as a control for the one-bump window
x_iso = bg_ex2 + noise_g + g1
med_iso = running_median(x_iso, bun_g['Lrule'])
# fused-pair window: same half-height rule applied to the sum
Lfused = practical_length(Wfused)
med_fused = running_median(xg, Lfused)
avg_fused = moving_average(xg, Lfused)
cmid = (cg1 + cg2) // 2
half_cont = Sg * np.sqrt(2.0 * np.log(2.0))
dist_mid = abs(cmid - cg1)
one_at_7 = float(gaussian_bump(cg1 + 7, cg1, Sg, Ag))
one_at_8 = float(gaussian_bump(cg1 + 8, cg1, Sg, Ag))
one_at_mid = float(gaussian_bump(cmid, cg1, Sg, Ag))
mac.add('ChpBumpS', r(Sg, 0))
mac.add('ChpBumpA', r(Ag, 2))
mac.add('ChpBumpHalfHt', r(0.5 * Ag, 2))
mac.add('ChpBumpSep', str(sepg))
mac.add('ChpBumpCOne', str(cg1))
mac.add('ChpBumpCTwo', str(cg2))
mac.add('ChpBumpMid', str(cmid))
mac.add('ChpBumpW', str(Wg))
mac.add('ChpBumpLo', str(g_lo))
mac.add('ChpBumpHi', str(g_hi))
mac.add('ChpBumpFusedW', str(Wfused))
mac.add('ChpBumpFusedLo', str(f_lo))
mac.add('ChpBumpFusedHi', str(f_hi))
mac.add('ChpBumpTwoW', str(2 * Wg + 1))
mac.add('ChpBumpFusedTwoW', str(2 * Wfused + 1))
mac.add('ChpBumpSqrtTwoLnTwo', r(np.sqrt(2.0 * np.log(2.0)), 4))
mac.add('ChpBumpContHalf', r(half_cont, 3))
mac.add('ChpBumpAtSeven', r(one_at_7, 3))
mac.add('ChpBumpAtEight', r(one_at_8, 3))
mac.add('ChpBumpDistMid', str(dist_mid))
mac.add('ChpBumpOneMid', r(one_at_mid, 3))
mac.add('ChpBumpSumMid', r(anom_g[cmid], 3))
mac.add('ChpBumpNoiselessMid', r(bg_ex2[cmid] + anom_g[cmid], 3))
mac.add('ChpBumpSumCOne', r(anom_g[cg1], 3))
mac.add('ChpBumpSumCTwo', r(anom_g[cg2], 3))
mac.add('ChpBumpPeakOne', str(int((cg1 - 5) + np.argmax(anom_g[cg1 - 5:cg1 + 6]))))
mac.add('ChpBumpPeakTwo', str(int((cg2 - 5) + np.argmax(anom_g[cg2 - 5:cg2 + 6]))))
mac.add('ChpBumpPeakHt', r(float(np.max(anom_g[cg1 - 5:cg1 + 6])), 3))
add_fit_macros(mac, 'Bump', bun_g, bg_ex2, [cg1, cg2])
mac.add('ChpBumpPullMedRuleMid', r(bun_g['bm_rule'][cmid] - bg_ex2[cmid], 3))
mac.add('ChpBumpPullAvgRuleMid', r(bun_g['ba_rule'][cmid] - bg_ex2[cmid], 3))
mac.add('ChpBumpPullHuberMid', r(bun_g['irls']['b_h'][cmid] - bg_ex2[cmid], 3))
mac.add('ChpBumpPullTukeyMid', r(bun_g['irls']['b_t'][cmid] - bg_ex2[cmid], 3))
mac.add('ChpBumpBgMid', r(bg_ex2[cmid], 3))
L_rule_g = bun_g['Lrule']
half_rule_g = L_rule_g // 2
win_g = slice(cg1 - half_rule_g, cg1 + half_rule_g + 1)
n_half_win = int(np.sum(anom_g[win_g] >= 0.5 * Ag))
mac.add('ChpBumpAnomInWin', str(n_half_win))
mac.add('ChpBumpWinLen', str(L_rule_g))
mac.add('ChpBumpHalfWin', str(half_rule_g + 1))
mac.add('ChpBumpIsoRmseMed', r(rmse(med_iso, bg_ex2), 4))
mac.add('ChpBumpIsoPullMed', r(med_iso[cg1] - bg_ex2[cg1], 3))
mac.add('ChpBumpFusedL', str(Lfused))
mac.add('ChpBumpFusedRmseMed', r(rmse(med_fused, bg_ex2), 4))
mac.add('ChpBumpFusedRmseAvg', r(rmse(avg_fused, bg_ex2), 4))
mac.add('ChpBumpFusedPullMed1', r(med_fused[cg1] - bg_ex2[cg1], 3))
mac.add('ChpBumpFusedPullMed2', r(med_fused[cg2] - bg_ex2[cg2], 3))
mac.add('ChpBumpFusedPullMedMid', r(med_fused[cmid] - bg_ex2[cmid], 3))
mac.add('ChpBumpFusedPullAvg1', r(avg_fused[cg1] - bg_ex2[cg1], 3))
half_fused = Lfused // 2
win_f = slice(cg1 - half_fused, cg1 + half_fused + 1)
mac.add('ChpBumpFusedAnomInWin', str(int(np.sum(anom_g[win_f] >= 0.5 * Ag))))
mac.add('ChpBumpFusedHalfWin', str(half_fused + 1))
mac.add('ChpBumpBgOne', r(bg_ex2[cg1], 3))
mac.add('ChpBumpBgTwo', r(bg_ex2[cg2], 3))


def draw_individual_bumps(ax):
    ax.plot(n, bg_ex2 + g1, color='0.30', lw=0.85, ls='--',
            label='first bump')
    ax.plot(n, bg_ex2 + g2, color='0.45', lw=0.85, ls=':',
            label='second bump')


plot_comparison(
    f'{FIG}/fig_cheap_bumps.pdf', n, xg, bg_ex2, bun_g,
    title='',
    vlines=(cg1, cmid, cg2),
    shade=[(g_lo, g_hi), (half_height_span(g2, Ag)[1], half_height_span(g2, Ag)[2])],
    xlim=(150, 290),
    ylim=(1.4, 4.8),
    extra_raw=draw_individual_bumps,
)

# ---------------------------------------------------------------------------
# Example C: steep slope, anomaly near the left edge
# ---------------------------------------------------------------------------
rng = np.random.default_rng(5)
noise_c = rng.normal(0.0, SIGMA, size=N)
bg_c = 1.0 + slope * n
Wc, Ac, cc = 17, 1.40, 12
anom_c = rectangle(n, cc, Wc, Ac)
xc = bg_c + noise_c + anom_c
bun_c = fit_bundle(xc, bg_c, Wc, lengths=odd_range(5, 161))
mac.add('ChpEdgeW', str(Wc))
mac.add('ChpEdgeA', r(Ac, 2))
mac.add('ChpEdgeCentre', str(cc))
mac.add('ChpEdgeTwoW', str(2 * Wc + 1))
mac.add('ChpEdgeSlope', r(slope, 3))
add_fit_macros(mac, 'Edge', bun_c, bg_c, [cc])
left = slice(0, 40)
interior_c = slice(80, 560)
mac.add('ChpEdgeRmseMedLeft', r(rmse(bun_c['bm_rule'][left], bg_c[left]), 4))
mac.add('ChpEdgeRmseAvgLeft', r(rmse(bun_c['ba_rule'][left], bg_c[left]), 4))
mac.add('ChpEdgeRmseMedOracleLeft', r(rmse(bun_c['bm'][left], bg_c[left]), 4))
mac.add('ChpEdgeRmseHuberLeft', r(rmse(bun_c['irls']['b_h'][left], bg_c[left]), 4))
mac.add('ChpEdgeRmseTukeyLeft', r(rmse(bun_c['irls']['b_t'][left], bg_c[left]), 4))
mac.add('ChpEdgeRmseMedInt', r(rmse(bun_c['bm_rule'][interior_c], bg_c[interior_c]), 4))
mac.add('ChpEdgeRmseAvgInt', r(rmse(bun_c['ba_rule'][interior_c], bg_c[interior_c]), 4))
mac.add('ChpEdgeRmseHuberInt', r(rmse(bun_c['irls']['b_h'][interior_c], bg_c[interior_c]), 4))
mac.add('ChpEdgeRmseTukeyInt', r(rmse(bun_c['irls']['b_t'][interior_c], bg_c[interior_c]), 4))
mac.add('ChpEdgeMed0', r(bun_c['bm_rule'][0], 3))
mac.add('ChpEdgeBg0', r(bg_c[0], 3))
plot_comparison(
    f'{FIG}/fig_cheap_edge.pdf', n, xc, bg_c, bun_c,
    title='',
    vlines=(cc,),
    shade=[(max(0, cc - Wc / 2.0), cc + Wc / 2.0)],
    xlim=(-5, 140),
    ylim=(0.6, 4.2),
)

# ---------------------------------------------------------------------------
# Example D: wide plateau, RMSE versus L
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
noise_d = rng.normal(0.0, SIGMA, size=N)
Wd, Ad, cd = 31, 1.20, 250
anom_d = rectangle(n, cd, Wd, Ad)
xd = bg_ex2 + noise_d + anom_d
lengths_d = odd_range(11, 181)
bun_d = fit_bundle(xd, bg_ex2, Wd, lengths=lengths_d)
mac.add('ChpWideW', str(Wd))
mac.add('ChpWideA', r(Ad, 2))
mac.add('ChpWideCentre', str(cd))
mac.add('ChpWideTwoW', str(2 * Wd + 1))
add_fit_macros(mac, 'Wide', bun_d, bg_ex2, [cd])
# RMSE at L = W and at a long window
Lw = Wd if Wd % 2 else Wd + 1
mac.add('ChpWideRmseMedW', r(rmse(running_median(xd, Lw), bg_ex2), 4))
mac.add('ChpWidePullMedW', r(running_median(xd, Lw)[cd] - bg_ex2[cd], 3))
mac.add('ChpWideRmseMedLong', r(rmse(running_median(xd, 121), bg_ex2), 4))
mac.add('ChpWideLlong', '121')

plot_comparison(
    f'{FIG}/fig_cheap_wide.pdf', n, xd, bg_ex2, bun_d,
    title='',
    vlines=(cd,),
    shade=[(cd - Wd / 2.0, cd + Wd / 2.0)],
    ylim=(0.2, 5.0),
)

fig, ax = plt.subplots(figsize=(6.4, 3.1))
Lm_curve = [L for L, e, b in bun_d['curve_m']]
em_curve = [e for L, e, b in bun_d['curve_m']]
ea_curve = [e for L, e, b in bun_d['curve_a']]
ax.plot(Lm_curve, em_curve, 'C1', lw=1.2, label='running median')
ax.plot(Lm_curve, ea_curve, 'C0', lw=1.2, label='moving average')
ax.axhline(bun_d['rmse_t'], color='C2', lw=1.15, label=r'Huber$\to$Tukey')
ax.axhline(bun_d['rmse_h'], color='C3', lw=1.0, ls='--', label='Huber IRLS')
ax.axvline(Wd, color='0.5', lw=0.7, ls=':')
ax.axvline(2 * Wd + 1, color='0.5', lw=0.7, ls=':')
ax.plot([bun_d['Lrule']], [bun_d['em_rule']], 'C1', marker='s', ms=5,
        label=rf'median at practical $L={bun_d["Lrule"]}$')
ax.plot([bun_d['Lm']], [bun_d['em']], 'C1', marker='o', ms=5, mfc='none',
        label=rf'oracle median, $L={bun_d["Lm"]}$')
ax.set_xlabel('window length $L$')
ax.set_ylabel(r'background RMSE against $b^\star$')
ax.set_ylim(0.03, 0.48)
ymin, ymax = ax.get_ylim()
ax.text(Wd + 1.5, ymax - 0.02, r'$L=W$', fontsize=7, color='0.35', va='top')
ax.text(2 * Wd + 3, ymax - 0.02, r'$L=2W+1$', fontsize=7, color='0.35', va='top')
ax.set_title(rf'wide plateau $W={Wd}$: cheap-filter error versus window length', fontsize=9)
ax.legend(fontsize=6.4, loc='upper right')
fig.tight_layout()
fig.savefig(f'{FIG}/fig_cheap_wide_scan.pdf')
plt.close(fig)

# table of the scan at selected lengths
rows = [
    '\\begin{tabular}{lcccc}',
    '\\toprule',
    '$L$ & median RMSE & average RMSE & median pull & average pull\\\\',
    '\\midrule',
]
for L in [Lw, bun_d['Lrule'], bun_d['Lm'], 91, 121]:
    med = running_median(xd, L)
    avg = moving_average(xd, L)
    rows.append(
        f'${L}$ & ${r(rmse(med, bg_ex2), 4)}$ & ${r(rmse(avg, bg_ex2), 4)}$ & '
        f'${r(med[cd] - bg_ex2[cd], 3)}$ & ${r(avg[cd] - bg_ex2[cd], 3)}$\\\\'
    )
rows += ['\\bottomrule', '\\end{tabular}\n']
save('ex7_wide_scan.tex', '\n'.join(rows))

# ---------------------------------------------------------------------------
# Fair case: isolated spike on a slowly varying background
# ---------------------------------------------------------------------------
rng = np.random.default_rng(2)
noise_f = rng.normal(0.0, SIGMA, size=N)
bg_f = 2.0 + 0.15 * np.sin(2 * np.pi * n / 500.0)
cf, Af = 320, 1.55
xf = bg_f + noise_f
xf[cf] += Af
Wf = 1
bun_f = fit_bundle(xf, bg_f, Wf, lengths=odd_range(3, 121))
mac.add('ChpFairW', str(Wf))
mac.add('ChpFairCentre', str(cf))
mac.add('ChpFairA', r(Af, 2))
mac.add('ChpFairAmp', r(0.15, 2))
mac.add('ChpFairPeriod', '500')
add_fit_macros(mac, 'Fair', bun_f, bg_f, [cf])
mac.add('ChpFairAvgLeak', r(Af / bun_f['Lrule'], 4))
mac.add('ChpFairAvgLeakOracle', r(Af / bun_f['La'], 4))
# a longer window that still rejects an isolated spike, for the noise discussion
mac.add('ChpFairLlong', '11')
mac.add('ChpFairRmseMedLong', r(rmse(running_median(xf, 11), bg_f), 4))
mac.add('ChpFairRmseAvgLong', r(rmse(moving_average(xf, 11), bg_f), 4))
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(n, xf, color='0.75', lw=0.5, label='raw $x$')
ax.plot(n, bg_f, 'k', lw=1.05, label=r'true background $b^\star$')
ax.plot(n, bun_f['ba_rule'], 'C0', lw=1.05,
        label=rf'average, $L={bun_f["Lrule"]}$')
ax.plot(n, bun_f['bm_rule'], 'C1', lw=1.05,
        label=rf'median, $L={bun_f["Lrule"]}$')
ax.plot(n, bun_f['irls']['b_h'], 'C3', lw=1.05, label='Huber IRLS')
ax.plot(n, bun_f['irls']['b_t'], 'C2', lw=1.15, label=r'Huber$\to$Tukey')
ax.axvline(cf, color='0.85', lw=0.6, zorder=0)
ax.set_xlabel('$n$')
ax.set_ylabel('amplitude')
ax.set_ylim(1.45, 3.7)
ax.legend(fontsize=6.2, loc='upper right', ncol=3)
fig.tight_layout()
fig.savefig(f'{FIG}/fig_cheap_fair.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def summary_row(name, bun):
    return (f'{name} & ${bun["Lrule"]}$ & ${r(bun["ea_rule"], 4)}$ & '
            f'${r(bun["em_rule"], 4)}$ & ${r(bun["em"], 4)}$ & '
            f'${r(bun["rmse_h"], 4)}$ & ${r(bun["rmse_t"], 4)}$\\\\')

rows = [
    '\\begin{tabular}{lcccccc}',
    '\\toprule',
    'record & $L$ & avg. & median & oracle med. & Huber & Tukey\\\\',
    '\\midrule',
    summary_row('curved trough', bun_a),
    summary_row('two nearby plateaus', bun_b),
    summary_row('two overlapping bumps', bun_g),
    summary_row('slope and edge', bun_c),
    summary_row('wide plateau', bun_d),
    summary_row('isolated spike', bun_f),
    '\\bottomrule',
    '\\end{tabular}\n',
]
save('ex7_summary.tex', '\n'.join(rows))

# Window table
rows = [
    '\\begin{tabular}{lcccc}',
    '\\toprule',
    '$L$ & median at centre & average at centre & median RMSE & average RMSE\\\\',
    '\\midrule',
]
for L in toy_Ls:
    med = running_median(x_toy, L)
    avg = moving_average(x_toy, L)
    rows.append(
        f'${L}$ & ${r(med[ctoy], 3)}$ & ${r(avg[ctoy], 3)}$ & '
        f'${r(rmse(med, bg_toy), 3)}$ & ${r(rmse(avg, bg_toy), 3)}$\\\\'
    )
rows += ['\\bottomrule', '\\end{tabular}\n']
save('ex7_window.tex', '\n'.join(rows))

mac.save()

print('toy centre medians',
      [float(running_median(x_toy, L)[ctoy]) for L in toy_Ls])
def report(name, bun):
    print(name, 'rule L', bun['Lrule'],
          'RMSE avg/med', bun['ea_rule'], bun['em_rule'],
          'oracle med L/RMSE', bun['Lm'], bun['em'],
          'H/T', bun['rmse_h'], bun['rmse_t'])

report('curved', bun_a)
report('cluster', bun_b)
report('bumps', bun_g)
report('edge', bun_c)
report('wide', bun_d)
report('fair', bun_f)
print('trough', trough, 'bg', bg_ex2[trough])
print('cluster span', span, 'anom in practical window at c1', n_anom_win,
      'centres', c1, c2)
print('bumps W/fusedW', Wg, Wfused, 'valley', anom_g[cmid],
      'half-height in practical window', n_half_win,
      'fused L/RMSE', Lfused, rmse(med_fused, bg_ex2),
      'isolated med RMSE/pull', rmse(med_iso, bg_ex2), med_iso[cg1] - bg_ex2[cg1])
print('line edge bias med/avg', med_line[0] - bg_line[0], avg_line[0] - bg_line[0])

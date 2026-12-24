#!/usr/bin/env python3
"""Realistic 1D example: numbers, GCV/Morozov, detection scores."""
import numpy as np
from ad import (
    mad_sigma, lambda_from_Lc, Lc_from_lambda, irls_huber, huber_then_tukey,
    whittaker, gcv_curve, morozov_lambda, chi2_multiscale, heatmap_neglog10p,
    HUBER_K95, TUKEY_C95, robust_gcv_score,
)
from signal import make_signal, N, SIGMA, SPIKE_AT, BUMP_AT, OSC_AT, LC_GOOD, LC_SMALL, LC_LARGE
from texout import Macros, save, r, sci

p = make_signal()
x, bg = p['x'], p['bg']
mac = Macros('ex2')
sig_hat = mad_sigma(x)
delta = HUBER_K95 * sig_hat
c = TUKEY_C95 * sig_hat
lam = lambda_from_Lc(LC_GOOD)

mac.add('ExTwoN', str(N))
mac.add('ExTwoSigmaTrue', r(SIGMA, 2))
mac.add('ExTwoSigmaHat', r(sig_hat, 4))
mac.add('ExTwoDelta', r(delta, 4))
mac.add('ExTwoC', r(c, 4))
mac.add('ExTwoLc', r(LC_GOOD, 0))
mac.add('ExTwoLam', r(lam, 1))
mac.add('ExTwoLcSmall', r(LC_SMALL, 0))
mac.add('ExTwoLcLarge', r(LC_LARGE, 0))
mac.add('ExTwoLamSmall', r(lambda_from_Lc(LC_SMALL), 2))
mac.add('ExTwoLamLarge', r(lambda_from_Lc(LC_LARGE), 1))
mac.add('ExTwoSpikeAt', str(SPIKE_AT))
mac.add('ExTwoBumpAt', str(BUMP_AT))
mac.add('ExTwoOscAt', str(OSC_AT))

b_l2 = whittaker(x, lam)
b_h, hist_h = irls_huber(x, lam, delta, max_iter=40, tol=1e-8)
_, _, b_t, hist_t = huber_then_tukey(x, lam, delta, c, max_iter=50, tol=1e-8)
mac.add('ExTwoHuberIters', str(len(hist_h) - 1))
mac.add('ExTwoTukeyIters', str(len(hist_t) - 1))

clean = np.ones(N, dtype=bool)
clean[SPIKE_AT - 6:SPIKE_AT + 7] = False
clean[BUMP_AT - 30:BUMP_AT + 31] = False
clean[OSC_AT - 35:OSC_AT + 36] = False

def rmse(b, mask):
    return np.sqrt(np.mean((b[mask] - bg[mask]) ** 2))

mac.add('ExTwoRmseLtwo', r(rmse(b_l2, clean), 4))
mac.add('ExTwoRmseHuber', r(rmse(b_h, clean), 4))
mac.add('ExTwoRmseTukey', r(rmse(b_t, clean), 4))
mac.add('ExTwoRmseLtwoAll', r(rmse(b_l2, np.ones(N, bool)), 4))
mac.add('ExTwoBumpPullL', r(b_l2[BUMP_AT] - bg[BUMP_AT], 4))
mac.add('ExTwoBumpPullH', r(b_h[BUMP_AT] - bg[BUMP_AT], 4))
mac.add('ExTwoBumpPullT', r(b_t[BUMP_AT] - bg[BUMP_AT], 4))
mac.add('ExTwoSpikePullL', r(b_l2[SPIKE_AT] - bg[SPIKE_AT], 4))
mac.add('ExTwoSpikePullH', r(b_h[SPIKE_AT] - bg[SPIKE_AT], 4))
mac.add('ExTwoSpikePullT', r(b_t[SPIKE_AT] - bg[SPIKE_AT], 4))

# lambda too small / too large, Huber fits
for tag, Lc in [('Small', LC_SMALL), ('Good', LC_GOOD), ('Large', LC_LARGE)]:
    b, _ = irls_huber(x, lambda_from_Lc(Lc), delta, max_iter=30, tol=1e-10)
    mac.add(f'ExTwoRmse{tag}', r(rmse(b, clean), 4))
    mac.add(f'ExTwoResidStd{tag}', r(np.std(x - b), 4))

# GCV (ordinary, on contaminated x) and on the anomaly-free series
lams = np.logspace(0.5, 6.0, 36)
g = gcv_curve(x, lams)
i = int(np.argmin(g))
mac.add('ExTwoGcvLam', r(lams[i], 2))
mac.add('ExTwoGcvLc', r(Lc_from_lambda(lams[i]), 1))
x_clean = bg + p['noise']
g0 = gcv_curve(x_clean, lams)
i0 = int(np.argmin(g0))
mac.add('ExTwoGcvCleanLam', r(lams[i0], 1))
mac.add('ExTwoGcvCleanLc', r(Lc_from_lambda(lams[i0]), 1))

# robust GCV on a coarser grid (N banded solves per lambda)
lams_r = np.logspace(2.0, 5.5, 12)
rg = []
for lam_i in lams_r:
    score, _, _, _ = robust_gcv_score(x, lam_i, delta, sig_hat)
    rg.append(score)
rg = np.array(rg)
ir = int(np.argmin(rg))
mac.add('ExTwoRgcvLam', r(lams_r[ir], 1))
mac.add('ExTwoRgcvLc', r(Lc_from_lambda(lams_r[ir]), 1))

best, rec = morozov_lambda(x, sig_hat, np.logspace(1.0, 6.0, 30))
mac.add('ExTwoMorozovLam', r(best, 1))
mac.add('ExTwoMorozovLc', r(Lc_from_lambda(best), 1))

# detection on Tukey residual
r_t = x - b_t
scores = chi2_multiscale(r_t, sig_hat)
# pointwise
z = np.abs(r_t) / sig_hat
mac.add('ExTwoZSpike', r(z[SPIKE_AT], 2))
mac.add('ExTwoZBump', r(np.max(z[BUMP_AT - 20:BUMP_AT + 21]), 2))
mac.add('ExTwoZOscMax', r(np.max(z[OSC_AT - 30:OSC_AT + 31]), 2))
# quiet stretch
quiet = slice(140, 190)
mac.add('ExTwoZQuiet', r(np.max(z[quiet]), 2))

Ls, H = heatmap_neglog10p(r_t, sig_hat)
def max_nlp(sl):
    return float(np.nanmax(H[:, sl]))
mac.add('ExTwoNlpSpike', r(max_nlp(slice(SPIKE_AT - 8, SPIKE_AT + 9)), 1))
mac.add('ExTwoNlpBump', r(max_nlp(slice(BUMP_AT - 25, BUMP_AT + 26)), 1))
mac.add('ExTwoNlpOsc', r(max_nlp(slice(OSC_AT - 30, OSC_AT + 31)), 1))
# large windows that overlap an anomaly are supposed to light up; quiet uses L <= 32
quiet_small = H[:6, quiet]  # L = 1,2,4,8,16,32
mac.add('ExTwoNlpQuiet', r(float(np.nanmax(quiet_small)), 1))

# best scale per anomaly: L maximising -log10 p in a neighbourhood of centres
def best_scale(centre, half):
    bestL, bestv = None, -1
    for i, L in enumerate(Ls):
        sl = H[i, max(0, centre - half):centre + half + 1]
        if not np.isfinite(sl).any():
            continue
        v = np.nanmax(sl)
        if v > bestv:
            bestv, bestL = v, int(L)
    return bestL, bestv
for name, ctr, half in [('Spike', SPIKE_AT, 8), ('Bump', BUMP_AT, 25), ('Osc', OSC_AT, 30)]:
    L, v = best_scale(ctr, half)
    mac.add(f'ExTwoBestL{name}', str(L))
    mac.add(f'ExTwoBestNlp{name}', r(v, 1))

# a short table of residual peaks
rows = [
    '\\begin{tabular}{lcccc}',
    '\\toprule',
    'location & $\\ell_2$ pull $b-b^\\star$ & Huber pull & Tukey pull & Tukey $|r|/\\hat\\sigma$\\\\',
    '\\midrule',
]
for lab, idx in [('spike $n=95$', SPIKE_AT), ('bump $n=250$', BUMP_AT), ('osc.\\ peak', OSC_AT + 3)]:
    # osc peak near centre + 3 (sin)
    rows.append(
        f'{lab} & ${r(b_l2[idx]-bg[idx], 3)}$ & ${r(b_h[idx]-bg[idx], 3)}$ & ${r(b_t[idx]-bg[idx], 3)}$ & ${r(z[idx], 2)}$\\\\'
    )
rows += ['\\bottomrule', '\\end{tabular}\n']
save('ex2_pulls.tex', '\n'.join(rows))

np.savez('../generated/ex2_data.npz',
         x=x, bg=bg, noise=p['noise'], spike=p['spike'], bump=p['bump'], osc=p['osc'],
         b_l2=b_l2, b_h=b_h, b_t=b_t, r_t=r_t, sig_hat=sig_hat, lam=lam)
mac.save()
print('sigma hat', sig_hat, 'delta', delta, 'c', c, 'lam', lam)
print('rmse clean l2/huber/tukey', rmse(b_l2, clean), rmse(b_h, clean), rmse(b_t, clean))
print('GCV lam/Lc', lams[i], Lc_from_lambda(lams[i]), 'clean', lams[i0], Lc_from_lambda(lams[i0]))
print('robust GCV', lams_r[ir], Lc_from_lambda(lams_r[ir]))
print('Morozov', best, Lc_from_lambda(best))
print('nlp spike/bump/osc/quiet', max_nlp(slice(SPIKE_AT-8, SPIKE_AT+9)),
      max_nlp(slice(BUMP_AT-25, BUMP_AT+26)), max_nlp(slice(OSC_AT-30, OSC_AT+31)), max_nlp(quiet))
print('huber/tukey iters', len(hist_h)-1, len(hist_t)-1)

#!/usr/bin/env python3
"""Numerical checks for the banded solver, length-4 example, MAD scale, IRLS."""
import numpy as np
from ad import (
    D2_matrix, gram_D2, gram_bands, cholesky_pent_solve, pent_bands_of_weighted,
    whittaker, solve_dense, irls_huber, irls_tukey, huber_then_tukey,
    mad_sigma, huber_weights, tukey_weights, lambda_from_Lc, frequency_response,
    MAD_NORM, HUBER_K95, TUKEY_C95,
)

rng = np.random.default_rng(0)
ok = True

def check(name, cond, detail=''):
    global ok
    status = 'OK' if cond else 'FAIL'
    if not cond:
        ok = False
    print(f'  [{status}] {name} {detail}')

# ---- D2 annihilates straight lines
N = 17
n = np.arange(N)
D = D2_matrix(N)
line = 3.0 - 0.4 * n
check('D2 annihilates a line', np.max(np.abs(D @ line)) < 1e-14,
      f'max |D2 b|={np.max(np.abs(D @ line)):.2e}')
quad = 0.1 * n ** 2
check('D2 of a quadratic is constant 0.2', np.allclose(D @ quad, 0.2),
      f'values {np.unique(np.round(D @ quad, 12))}')

# ---- interior stencil of K is [1, -4, 6, -4, 1]
K = gram_D2(N)
row = K[8]
check('interior K row stencil',
      np.allclose(row[6:11], [1, -4, 6, -4, 1]) and np.allclose(np.delete(row, range(6, 11)), 0),
      f'row 8 = {row}')
check('K symmetric', np.allclose(K, K.T))
# boundary rows
check('K[0] starts [1,-2,1]', np.allclose(K[0, :3], [1, -2, 1]) and np.allclose(K[0, 3:], 0),
      f'K[0]={K[0]}')
check('K[1] starts [-2,5,-4,1]', np.allclose(K[1, :4], [-2, 5, -4, 1]),
      f'K[1]={K[1]}')

# ---- banded vs dense, unweighted and weighted
for N in (4, 8, 31, 64, 200):
    x = rng.standard_normal(N)
    for lam in (0.3, 10.0, 1e2, 1e3):
        b_b = whittaker(x, lam, banded=True)
        b_d = whittaker(x, lam, banded=False)
        err = np.max(np.abs(b_b - b_d))
        check(f'banded vs dense N={N} lam={lam:g}', err < 1e-13, f'max |diff|={err:.2e}')

N = 80
x = rng.standard_normal(N)
w = rng.uniform(0.05, 1.0, size=N)
rhs = w * x
lam = 25.0
d, e, f = pent_bands_of_weighted(N, w, lam)
b_b = cholesky_pent_solve(d, e, f, rhs)
b_d = solve_dense(N, w, lam, rhs)
err = np.max(np.abs(b_b - b_d))
check('weighted banded vs dense', err < 1e-13, f'max |diff|={err:.2e}')

# ---- length-4 example sanity
x4 = np.array([1.0, 2.0, 13.0, 4.0])
D4 = D2_matrix(4)
K4 = D4.T @ D4
check('N=4 D2 shape', D4.shape == (2, 4))
b_l2 = whittaker(x4, 10.0)
# the spike must pull the ell_2 fit well above the true background value 3
check('ell2 tracks the spike', b_l2[2] > 6.0, f'b_l2[2]={b_l2[2]:.4f}')
b_h, hist_h = irls_huber(x4, 10.0, 1.0, max_iter=30, tol=1e-14)
check('Huber closer to background at spike', abs(b_h[2] - 3.0) < abs(b_l2[2] - 3.0),
      f'b_h[2]={b_h[2]:.4f} vs b_l2[2]={b_l2[2]:.4f}')
b_hh, hist_hh, b_t, hist_t = huber_then_tukey(x4, 10.0, 1.0, 4.685 / 1.345)
check('Tukey weight at spike is ~0', hist_t[-1]['w'][2] < 1e-6,
      f'w[2]={hist_t[-1]["w"][2]:.2e}')
check('Huber IRLS converged', hist_h[-1]['db'] < 1e-12 or len(hist_h) < 30,
      f'iters={len(hist_h)-1} db={hist_h[-1]["db"]}')

# ---- MAD scale
sig = 1.7
z = rng.normal(0.0, sig, size=20000)
# slowly varying background should not bias first-difference MAD much
bg = 4.0 + 0.002 * np.arange(len(z)) + 0.8 * np.sin(2 * np.pi * np.arange(len(z)) / 4000)
x = bg + z
hat = mad_sigma(x)
rel = abs(hat - sig) / sig
check('MAD first-diff sigma', rel < 0.03, f'hat={hat:.4f} true={sig} rel={rel:.3%}')
# MAD of N(0,1) absolute deviations
med = np.median(np.abs(rng.normal(size=200000)))
check('Phi^{-1}(0.75) ~ 0.6745', abs(med - MAD_NORM) < 0.01, f'median |Z|={med:.4f}')

# ---- Huber / Tukey weight formulae
r = np.array([0.0, 0.5, 1.0, 2.0, -3.0])
wh = huber_weights(r, 1.0)
check('Huber weights', np.allclose(wh, [1, 1, 1, 0.5, 1.0 / 3.0]), f'{wh}')
wt = tukey_weights(np.array([0.0, 2.3425, 4.685, 5.0]), 4.685)
check('Tukey weight at 0 is 1', abs(wt[0] - 1) < 1e-15)
check('Tukey weight at c is 0', wt[2] == 0.0 and wt[3] == 0.0)

# ---- frequency response cutoff
lam = lambda_from_Lc(40.0)
# H(omega_c) with omega_c = 2 pi / Lc should be near 1/2 under the omega^4 approx
wc = 2 * np.pi / 40.0
H = frequency_response(wc, lam)
check('cutoff H near 1/2', abs(H - 0.5) < 0.08, f'H(wc)={H:.4f} lam={lam:.4f}')

# ---- 95% constants
check('Huber k 95%', abs(HUBER_K95 - 1.345) < 1e-12)
check('Tukey c 95%', abs(TUKEY_C95 - 4.685) < 1e-12)

if not ok:
    raise SystemExit('selftest FAILED')
print('selftest passed')

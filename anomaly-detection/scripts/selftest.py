#!/usr/bin/env python3
"""Numerical checks for the banded solver, length-4 example, MAD scale, IRLS."""
import numpy as np
from ad import (
    D2_matrix, gram_D2, gram_bands, cholesky_pent_solve, pent_bands_of_weighted,
    whittaker, solve_dense, irls_huber, irls_tukey, huber_then_tukey,
    mad_sigma, huber_weights, tukey_weights, lambda_from_Lc, frequency_response,
    MAD_NORM, HUBER_K95, TUKEY_C95, PH_K95,
    huber_weights_branchless, pseudo_huber_weights, pseudo_huber_rho,
    pseudo_huber_psi, pseudo_huber_psi_prime, irls_pseudo_huber,
    gaussian_m_efficiency, huber_psi_std, pseudo_huber_psi_std, efficiency_tuning,
    bspline_design, lambda_knot_from_Lc, pspline_whittaker, whittaker_dtype,
    raw_whittaker_matrix, pspline_matrix, condition_number_sym,
    assemble_pspline_matrix, bands_of_symmetric, cholesky_band_solve,
    cox_de_boor_levels, uniform_knots,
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

# ---- Pseudo-Huber / Charbonnier formulae
r_ph = np.array([0.0, 0.5, 1.0, -2.0, 4.0])
w_ph = pseudo_huber_weights(r_ph, 1.0)
check('Pseudo-Huber weight at 0 is 1', abs(w_ph[0] - 1.0) < 1e-15, f'w0={w_ph[0]}')
check('Pseudo-Huber weights match 1/sqrt(1+r^2)',
      np.allclose(w_ph, 1.0 / np.sqrt(1.0 + r_ph ** 2)), f'{w_ph}')
check('Pseudo-Huber influence is psi = w r',
      np.allclose(pseudo_huber_psi(r_ph, 1.0), w_ph * r_ph))
check('Pseudo-Huber influence stays strictly below delta',
      np.all(np.abs(pseudo_huber_psi(r_ph, 1.0)) < 1.0))
check('Pseudo-Huber curvature is positive',
      np.all(pseudo_huber_psi_prime(r_ph, 1.0) > 0.0))
check('Pseudo-Huber small-r loss matches r^2/2',
      abs(float(pseudo_huber_rho(0.02, 1.0)) - 0.5 * 0.02 ** 2) < 2e-8,
      f'rho={float(pseudo_huber_rho(0.02, 1.0)):.8f}')
check('branchless Huber matches library weights',
      np.allclose(huber_weights_branchless(r_ph, 1.0), huber_weights(r_ph, 1.0)))
b_ph, hist_ph = irls_pseudo_huber(x4, 10.0, 1.0, max_iter=40, tol=1e-12)
check('Pseudo-Huber length-4 pull below ell2',
      abs(b_ph[2] - 3.0) < abs(b_l2[2] - 3.0),
      f'b_ph[2]={b_ph[2]:.4f}')
check('Pseudo-Huber IRLS converged', hist_ph[-1]['db'] < 1e-12 or len(hist_ph) < 40,
      f'iters={len(hist_ph)-1} db={hist_ph[-1]["db"]}')

k_h, are_h = efficiency_tuning(huber_psi_std, target=0.95)
k_ph, are_ph = efficiency_tuning(pseudo_huber_psi_std, target=0.95)
check('Huber efficiency root recovers 1.345', abs(k_h - 1.345) < 5e-4,
      f'k={k_h:.6f} ARE={are_h:.6f}')
check('Pseudo-Huber 95% root rounds to PH_K95', abs(round(k_ph, 4) - PH_K95) < 1e-12,
      f'k={k_ph:.6f} ARE={are_ph:.6f}')
psi_b, dpsi_b = pseudo_huber_psi_std(PH_K95)
are_book = gaussian_m_efficiency(psi_b, dpsi_b)[0]
psi_hb, dpsi_hb = huber_psi_std(PH_K95)
are_h_phk = gaussian_m_efficiency(psi_hb, dpsi_hb, breaks=(-PH_K95, PH_K95))[0]
check('Huber ARE at the Pseudo-Huber constant', abs(are_h_phk - 0.9437) < 5e-4,
      f'ARE={are_h_phk:.6f}')
check('Pseudo-Huber ARE at PH_K95 is 95%', abs(are_book - 0.95) < 5e-5,
      f'ARE={are_book:.6f}')

# ---- B-spline partition of unity, local support, non-negativity
B, knots = bspline_design(64, 8.0)
row_sums = B.sum(axis=1)
nnz = (np.abs(B) > 1e-14).sum(axis=1)
check('B-spline partition of unity', np.allclose(row_sums, 1.0),
      f'row sums {row_sums.min():.6f}..{row_sums.max():.6f}')
check('cubic local support: at most 4 nonzeros', int(nnz.max()) <= 4,
      f'max nnz={int(nnz.max())}')
check('B-spline non-negativity', np.min(B) >= -1e-14, f'min={np.min(B):.2e}')

# Cox--de Boor at a knot: cubic values sum to 1
levels = cox_de_boor_levels(8.0, knots, degree=3)
check('Cox-de Boor cubic sums to 1', abs(levels[-1].sum() - 1.0) < 1e-12,
      f'sum={levels[-1].sum():.6f}')

# ---- P-spline banded vs dense, float64
x = rng.standard_normal(120)
b_ps, theta, B, lamk = pspline_whittaker(x, 80.0, 10.0, dtype=np.float64)
A = assemble_pspline_matrix(B, np.ones(len(x)), lamk, dtype=np.float64)
theta_d = np.linalg.solve(A, B.T @ x)
err = np.max(np.abs(theta - theta_d))
check('P-spline banded vs dense', err < 1e-12, f'max |diff|={err:.2e}')
# half-bandwidth 3: A[i,j] = 0 for |i-j| > 3
bw_ok = True
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        if abs(i - j) > 3 and abs(A[i, j]) > 1e-12:
            bw_ok = False
check('P-spline matrix half-bandwidth 3', bw_ok)

# lambda_knot scaling
check('lambda_knot = lambda_raw / h^3',
      abs(lambda_knot_from_Lc(100.0, 10.0) - lambda_from_Lc(100.0) / 1000.0) < 1e-9)

# ---- Nyquist Rayleigh quotient of D2^T D2 approaches 16
Nny = 256
K = gram_D2(Nny)
v = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(Nny)])
ray = float((v @ K @ v) / (v @ v))
check('Nyquist Rayleigh near 16', abs(ray - 16.0) < 0.2, f'rayleigh={ray:.4f}')
ev = np.linalg.eigvalsh(K)
check('D2^T D2 kernel dimension 2', np.sum(np.abs(ev) < 1e-10) == 2,
      f'smallest eigs {ev[:3]}')

# ---- float64 banded Whittaker matches the existing solver
x = rng.standard_normal(80)
lam = lambda_from_Lc(60.0)
b_old = whittaker(x, lam, banded=True)
b_new = whittaker_dtype(x, lam, dtype=np.float64)
err = np.max(np.abs(b_old - b_new))
check('dtype Whittaker matches pent solve', err < 1e-12, f'max |diff|={err:.2e}')

# P-spline condition number drops by roughly h^4 at large L_c
Nps = 320
Araw = raw_whittaker_matrix(Nps, lambda_from_Lc(400.0))
kap_raw, _, _ = condition_number_sym(Araw)
Aps, _, _, _ = pspline_matrix(Nps, 400.0, 20.0)
kap_ps, _, _ = condition_number_sym(Aps)
ratio = kap_raw / kap_ps
check('P-spline kappa drop comparable to h^4',
      0.2 * (20.0 ** 4) < ratio < 5.0 * (20.0 ** 4),
      f'ratio={ratio:.1f} h^4={20**4}')

# ---- Tukey window: flat interior, zero outside, distinct from the biweight
n = np.arange(80)
# local import kept tiny: the window lives in ex4_plateau
from ex4_plateau import tukey_window
w = tukey_window(n, centre=40, width=24, alpha=0.5)
check('Tukey window vanishes outside its support', w[20] == 0.0 and w[60] == 0.0)
check('Tukey window is flat on the interior', np.allclose(w[36:45], 1.0),
      f'interior {w[36:45]}')
check('Tukey window peak is 1', abs(w.max() - 1.0) < 1e-15)

# ---- same-width plateau: moderate height fails with edge spikes; tall height recovers
from ex5_plateau_height import (
    WIDTH as PLAT_H_W, HEIGHT_MOD, HEIGHT_TALL, HEIGHT_SCALE, LC as PLAT_H_LC,
    fit_record, summarise, CENTRE as PLAT_H_CENTRE,
)
fit_mod = fit_record(PLAT_H_W, HEIGHT_MOD)
fit_tall = fit_record(PLAT_H_W, HEIGHT_TALL)
st_mod = summarise(fit_mod)
st_tall = summarise(fit_tall)
check('moderate plateau: Huber midpoint residual below c',
      st_mod['resid_h'] < fit_mod['c'],
      f"rH={st_mod['resid_h']:.3f} c={fit_mod['c']:.3f}")
check('moderate plateau: Tukey stays on the middle',
      st_mod['pull_t'] > 0.7 * HEIGHT_MOD,
      f"pullT={st_mod['pull_t']:.3f}")
check('moderate plateau: Tukey residual is a double-horn',
      abs(st_mod['edge_t_left']) > 4.0 * abs(st_mod['resid_t'])
      and abs(st_mod['edge_t_right']) > 4.0 * abs(st_mod['resid_t']),
      f"L/mid/R={st_mod['edge_t_left']:.3f}/{st_mod['resid_t']:.3f}/{st_mod['edge_t_right']:.3f}")
check('moderate plateau: Huber residual larger on the flat-top shoulders',
      st_mod['shoulder_h_left'] > st_mod['mid_h'] and st_mod['shoulder_h_right'] > st_mod['mid_h'],
      f"shoulders {st_mod['shoulder_h_left']:.3f}, {st_mod['shoulder_h_right']:.3f} mid {st_mod['mid_h']:.3f}")
check('tall plateau: Huber midpoint residual exceeds c',
      st_tall['resid_h'] > fit_tall['c'],
      f"rH={st_tall['resid_h']:.3f} c={fit_tall['c']:.3f}")
check('tall plateau: Tukey recovers the background',
      st_tall['pull_t'] < 0.25 and st_tall['resid_t'] > 0.7 * HEIGHT_TALL,
      f"pullT={st_tall['pull_t']:.3f} rT={st_tall['resid_t']:.3f}")

fit_hi = fit_record(PLAT_H_W, HEIGHT_SCALE)
st_hi = summarise(fit_hi)
huber_ratio = st_hi['pull_h'] / st_mod['pull_h']
l2_ratio = st_hi['pull_l2'] / st_mod['pull_l2']
height_ratio = HEIGHT_SCALE / HEIGHT_MOD
check('Huber bow saturates as plateau height grows',
      huber_ratio < 0.75 * height_ratio,
      f'Huber ratio={huber_ratio:.3f} height ratio={height_ratio:.3f}')
check('ell2 bow scales with plateau height',
      abs(l2_ratio - height_ratio) / height_ratio < 0.08,
      f'ell2 ratio={l2_ratio:.3f} height ratio={height_ratio:.3f}')

fit_2lc = fit_record(PLAT_H_W, HEIGHT_TALL, lc=2.0 * PLAT_H_LC)
bow_lc = float(fit_tall['b_h'][PLAT_H_CENTRE] - fit_tall['rec']['bg'][PLAT_H_CENTRE])
bow_2lc = float(fit_2lc['b_h'][PLAT_H_CENTRE] - fit_2lc['rec']['bg'][PLAT_H_CENTRE])
check('doubling L_c reduces the Huber plateau bow',
      bow_2lc < bow_lc,
      f'bow {bow_lc:.3f} -> {bow_2lc:.3f}')

if not ok:
    raise SystemExit('selftest FAILED')
print('selftest passed')

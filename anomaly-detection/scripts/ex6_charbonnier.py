#!/usr/bin/env python3
"""Charbonnier / Pseudo-Huber chapter: efficiency constant, P-spline float32,
plateau comparison, length-4 and realistic-signal tables, and the curve figure.
"""
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ad import (
    mad_sigma, lambda_from_Lc, whittaker, irls_huber, irls_pseudo_huber,
    irls_tukey, huber_then_tukey, pseudo_huber_then_tukey,
    huber_weights, huber_weights_branchless, pseudo_huber_weights,
    pseudo_huber_rho, pseudo_huber_psi, pseudo_huber_psi_prime,
    gaussian_m_efficiency, huber_psi_std, pseudo_huber_psi_std, efficiency_tuning,
    pspline_irls, HUBER_K95, TUKEY_C95, PH_K95,
    bspline_design, assemble_pspline_matrix, bands_of_symmetric,
    cholesky_band_solve, lambda_knot_from_Lc, solve_weighted,
)
from signal import make_signal, N, SPIKE_AT, BUMP_AT, OSC_AT, LC_GOOD
from ex5_plateau_height import (
    WIDTH, HEIGHT_MOD, HEIGHT_TALL, LC, CENTRE, make_plateau_record,
)
from texout import Macros, save, r, sci, FIG

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})


def clean_mask(n):
    clean = np.ones(len(n), dtype=bool)
    clean &= np.abs(n - SPIKE_AT) > 2
    clean &= np.abs(n - BUMP_AT) > 24
    clean &= np.abs(n - OSC_AT) > 30
    return clean


def rmse(b, bg, mask):
    return float(np.sqrt(np.mean((b[mask] - bg[mask]) ** 2)))


def bench(fn, repeats):
    fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def fit_plateau(height, delta_ph, c, lam, delta_huber):
    rec = make_plateau_record(WIDTH, height)
    x, bg = rec['x'], rec['bg']
    # Huber is always the chapter default delta = 1.345 sigma-hat.
    # Only the Pseudo-Huber threshold changes between the equal-delta
    # comparison and the matched-efficiency comparison.
    b_h, hist_h = irls_huber(x, lam, delta_huber, max_iter=80, tol=1e-10)
    _, _, b_ht, hist_ht = huber_then_tukey(x, lam, delta_huber, c, max_iter=80, tol=1e-10)
    b_p, hist_p = irls_pseudo_huber(x, lam, delta_ph, max_iter=80, tol=1e-10)
    _, _, b_pt, hist_pt = pseudo_huber_then_tukey(x, lam, delta_ph, c, max_iter=80, tol=1e-10)
    return dict(rec=rec, b_h=b_h, b_ht=b_ht, b_p=b_p, b_pt=b_pt,
                hist_h=hist_h, hist_ht=hist_ht, hist_p=hist_p, hist_pt=hist_pt)


def plateau_stats(fit, delta, c):
    rec = fit['rec']
    x, bg, plat = rec['x'], rec['bg'], rec['plateau']
    supp = plat > 1e-12
    out = {}
    for tag, b, hist in (
        ('H', fit['b_h'], fit['hist_h']),
        ('P', fit['b_p'], fit['hist_p']),
        ('HT', fit['b_ht'], fit['hist_ht']),
        ('PT', fit['b_pt'], fit['hist_pt']),
    ):
        resid = x - b
        out[f'bow_{tag}'] = float(b[CENTRE] - bg[CENTRE])
        out[f'resid_{tag}'] = float(resid[CENTRE])
        out[f'w_{tag}'] = float(hist[-1]['w'][CENTRE])
        out[f'wclean_{tag}'] = float(np.mean(hist[-1]['w'][~supp]))
        out[f'psi_{tag}'] = float(resid[CENTRE] * hist[-1]['w'][CENTRE])
        out[f'nbig_{tag}'] = int(np.sum(np.abs(resid[supp]) > c))
    out['delta'] = float(delta)
    out['c'] = float(c)
    out['sig'] = float(mad_sigma(x))
    return out


def check_claims(stats):
    problems = []

    def need(cond, msg):
        if not cond:
            problems.append(msg)

    mod_eq = stats[('Mod', 'eq')]
    mod_95 = stats[('Mod', '95')]
    tall_eq = stats[('Tall', 'eq')]
    tall_95 = stats[('Tall', '95')]

    # Influence at a fixed residual is strictly smaller; the moderate bow is smaller.
    need(mod_eq['bow_P'] < mod_eq['bow_H'],
         f"moderate equal-delta PH bow {mod_eq['bow_P']:.3f} is not below Huber {mod_eq['bow_H']:.3f}")
    need(mod_95['bow_P'] < mod_eq['bow_H'],
         f"moderate 95% PH bow {mod_95['bow_P']:.3f} is not below Huber {mod_eq['bow_H']:.3f}")
    # The moderate Huber warm start is absorbed; the PH warm start is rejected.
    need(mod_eq['bow_HT'] > 0.7 * HEIGHT_MOD,
         f"moderate Huber-then-Tukey bow {mod_eq['bow_HT']:.3f} did not stay on the plateau")
    need(mod_eq['bow_PT'] < 0.35 and mod_eq['resid_PT'] > 0.7 * HEIGHT_MOD,
         f"moderate PH-then-Tukey did not recover (bow {mod_eq['bow_PT']:.3f}, r {mod_eq['resid_PT']:.3f})")
    need(mod_95['bow_PT'] < 0.35 and mod_95['resid_PT'] > 0.7 * HEIGHT_MOD,
         f"moderate 95% PH-then-Tukey did not recover (bow {mod_95['bow_PT']:.3f})")
    # Tall plateaus are rejected after either warm start.
    need(tall_eq['bow_HT'] < 0.35 and tall_eq['resid_HT'] > 0.7 * HEIGHT_TALL,
         "tall Huber-then-Tukey did not recover")
    need(tall_eq['bow_PT'] < 0.35 and tall_eq['resid_PT'] > 0.7 * HEIGHT_TALL,
         "tall equal-delta PH-then-Tukey did not recover")
    need(tall_95['bow_PT'] < 0.35 and tall_95['resid_PT'] > 0.7 * HEIGHT_TALL,
         "tall 95% PH-then-Tukey did not recover")
    # Capped influence: raising the height from 2.80 to 4.00 must not scale the PH bow
    # in proportion to the height.
    height_ratio = HEIGHT_TALL / HEIGHT_MOD
    bow_ratio = tall_eq['bow_P'] / mod_eq['bow_P']
    need(bow_ratio < 0.85 * height_ratio,
         f"PH bow scaled too much with height (ratio {bow_ratio:.3f})")

    if problems:
        raise SystemExit('charbonnier checks FAILED:\n  ' + '\n  '.join(problems))


def main():
    mac = Macros('ex6')

    # ---- 95% Gaussian efficiency ----
    k_h, are_h = efficiency_tuning(huber_psi_std, target=0.95)
    k_ph, are_ph = efficiency_tuning(pseudo_huber_psi_std, target=0.95)
    if abs(k_h - 1.345) > 5e-4:
        raise SystemExit(f'Huber 95% root {k_h:.6f} is not the textbook 1.345')
    if abs(round(k_ph, 4) - PH_K95) > 1e-12:
        raise SystemExit(f'Pseudo-Huber 95% root {k_ph:.6f} does not round to {PH_K95}')
    psi_h, dpsi_h = huber_psi_std(HUBER_K95)
    psi_p, dpsi_p = pseudo_huber_psi_std(PH_K95)
    psi_pe, dpsi_pe = pseudo_huber_psi_std(HUBER_K95)
    are_h_book = gaussian_m_efficiency(psi_h, dpsi_h, breaks=(-HUBER_K95, HUBER_K95))[0]
    are_ph_book = gaussian_m_efficiency(psi_p, dpsi_p)[0]
    are_ph_equal = gaussian_m_efficiency(psi_pe, dpsi_pe)[0]
    psi_h_at_ph, dpsi_h_at_ph = huber_psi_std(PH_K95)
    are_h_at_ph = gaussian_m_efficiency(
        psi_h_at_ph, dpsi_h_at_ph, breaks=(-PH_K95, PH_K95)
    )[0]

    mac.add('PhKExact', r(k_ph, 6))
    mac.add('PhKNinetyFive', r(PH_K95, 4))
    mac.add('PhHuberK', r(HUBER_K95, 3))
    mac.add('PhAreRoot', r(are_ph, 6))
    mac.add('PhAreBook', r(are_ph_book, 6))
    mac.add('PhHuberAreBook', r(are_h_book, 6))
    mac.add('PhAreAtHuberK', r(are_ph_equal, 4))
    mac.add('PhHuberAreAtPhK', r(are_h_at_ph, 4))
    mac.add('PhKRatio', r(PH_K95 / HUBER_K95, 4))

    # Concrete loss values used in the derivation checks, at delta = 1.
    mac.add('PhSmallR', '0.05')
    rho_small = float(pseudo_huber_rho(0.05, 1.0))
    mac.add('PhRhoSmall', r(rho_small, 6))
    mac.add('PhQuadSmall', r(0.5 * 0.05 ** 2, 6))
    mac.add('PhLargeR', '20')
    rho_large = float(pseudo_huber_rho(20.0, 1.0))
    mac.add('PhRhoLarge', r(rho_large, 4))
    mac.add('PhAsymLarge', r(20.0 - 1.0, 1))
    mac.add('PhPsiAtDelta', r(float(pseudo_huber_psi(1.0, 1.0)), 4))
    mac.add('PhCurvAtDelta', r(float(pseudo_huber_psi_prime(1.0, 1.0)), 4))
    mac.add('PhWeightAtDelta', r(float(pseudo_huber_weights(1.0, 1.0)), 4))
    # psi(delta) / delta = 1/sqrt(2)
    mac.add('PhPsiFrac', r(1.0 / np.sqrt(2.0), 4))

    # ---- length-4 example, same lambda and prescribed Huber delta as Chapter 1 ----
    x4 = np.array([1.0, 2.0, 13.0, 4.0])
    lam4 = 10.0
    d4 = 1.0
    d4_95 = PH_K95 / HUBER_K95 * d4
    c4 = TUKEY_C95 / HUBER_K95 * d4
    b_l2 = whittaker(x4, lam4)
    b_h, hist_h = irls_huber(x4, lam4, d4, max_iter=60, tol=1e-14)
    _, _, b_ht, hist_ht = huber_then_tukey(x4, lam4, d4, c4, max_iter=60, tol=1e-14)
    mac.add('PhFourDelta', r(d4, 1))
    mac.add('PhFourDeltaNinetyFive', r(d4_95, 4))
    mac.add('PhFourC', r(c4, 3))
    mac.add('PhFourPullL', r(b_l2[2] - 3.0, 4))
    mac.add('PhFourPullH', r(b_h[2] - 3.0, 4))
    mac.add('PhFourPullHT', r(b_ht[2] - 3.0, 4))
    mac.add('PhFourHuberIters', str(len(hist_h) - 1))
    mac.add('PhFourWH', r(hist_h[-1]['w'][2], 4))

    four_rows = [
        '\\begin{tabular}{lcccc}',
        '\\toprule',
        r'fit & $\delta$ & pull $b_2-3$ & spike weight & Tukey pull\\',
        '\\midrule',
        f'Huber & ${r(d4, 1)}$ & ${r(b_h[2]-3.0, 4)}$ & ${r(hist_h[-1]["w"][2], 4)}$ & ${r(b_ht[2]-3.0, 4)}$\\\\',
    ]
    for tag, delta in (('eq', d4), ('95', d4_95)):
        b_p, hist_p = irls_pseudo_huber(x4, lam4, delta, max_iter=60, tol=1e-14)
        _, _, b_pt, hist_pt = pseudo_huber_then_tukey(x4, lam4, delta, c4, max_iter=60, tol=1e-14)
        label = 'equal $\\delta$' if tag == 'eq' else r'$95\%$ $\delta_{\mathrm{PH}}$'
        four_rows.append(
            f'Pseudo-Huber, {label} & ${r(delta, 4)}$ & ${r(b_p[2]-3.0, 4)}$ & '
            f'${r(hist_p[-1]["w"][2], 4)}$ & ${r(b_pt[2]-3.0, 4)}$\\\\'
        )
        mac.add(f'PhFourPullP{tag}', r(b_p[2] - 3.0, 4))
        mac.add(f'PhFourWP{tag}', r(hist_p[-1]['w'][2], 4))
        mac.add(f'PhFourPullPT{tag}', r(b_pt[2] - 3.0, 4))
        mac.add(f'PhFourItersP{tag}', str(len(hist_p) - 1))
        mac.add(f'PhFourB{tag}', r(b_p[2], 4))
        if abs(b_pt[2] - 3.0) > 1e-6:
            raise SystemExit(f'length-4 Tukey finish after Pseudo-Huber ({tag}) did not recover')
    four_rows += ['\\bottomrule', '\\end{tabular}\n']
    save('ex6_length4.tex', '\n'.join(four_rows))

    # ---- realistic record ----
    parts = make_signal()
    x, bg, n = parts['x'], parts['bg'], parts['n']
    sig = mad_sigma(x)
    lam = lambda_from_Lc(LC_GOOD)
    d_h = HUBER_K95 * sig
    d_ph = PH_K95 * sig
    c = TUKEY_C95 * sig
    mask = clean_mask(n)
    mac.add('PhN', str(N))
    mac.add('PhLc', r(LC_GOOD, 0))
    mac.add('PhLam', r(lam, 1))
    mac.add('PhSigmaHat', r(sig, 4))
    mac.add('PhDeltaH', r(d_h, 4))
    mac.add('PhDelta', r(d_ph, 4))
    mac.add('PhC', r(c, 4))

    b_l2 = whittaker(x, lam)
    fits = {'L': b_l2}
    b_h, hist_h = irls_huber(x, lam, d_h, max_iter=60, tol=1e-8)
    _, _, b_ht, hist_ht = huber_then_tukey(x, lam, d_h, c, max_iter=70, tol=1e-8)
    fits['H'] = b_h
    fits['HT'] = b_ht
    mac.add('PhHuberIters', str(len(hist_h) - 1))
    mac.add('PhTukeyIters', str(len(hist_ht) - 1))

    real_rows = [
        '\\begin{tabular}{lccccc}',
        '\\toprule',
        r'fit & spike pull & bump pull & osc.\ pull & clean RMSE & iters\\',
        '\\midrule',
    ]

    def add_real_row(name, b, iters):
        real_rows.append(
            f'{name} & ${r(b[SPIKE_AT]-bg[SPIKE_AT], 3)}$ & ${r(b[BUMP_AT]-bg[BUMP_AT], 3)}$ & '
            f'${r(b[OSC_AT]-bg[OSC_AT], 3)}$ & ${r(rmse(b, bg, mask), 3)}$ & ${iters}$\\\\'
        )

    add_real_row(r'ordinary $\ell_2$', b_l2, '---')
    add_real_row('Huber', b_h, str(len(hist_h) - 1))
    add_real_row(r'Huber$\to$Tukey', b_ht, str(len(hist_ht) - 1))
    mac.add('PhBumpPullL', r(b_l2[BUMP_AT] - bg[BUMP_AT], 3))
    mac.add('PhBumpPullH', r(b_h[BUMP_AT] - bg[BUMP_AT], 3))
    mac.add('PhBumpPullHT', r(b_ht[BUMP_AT] - bg[BUMP_AT], 3))
    mac.add('PhRmseH', r(rmse(b_h, bg, mask), 3))
    mac.add('PhSpikePullH', r(b_h[SPIKE_AT] - bg[SPIKE_AT], 3))

    for tag, delta, label in (
        ('eq', d_h, r'Pseudo-Huber, equal $\delta$'),
        ('95', d_ph, r'Pseudo-Huber, $95\%$'),
    ):
        b_p, hist_p = irls_pseudo_huber(x, lam, delta, max_iter=60, tol=1e-8)
        _, _, b_pt, hist_pt = pseudo_huber_then_tukey(x, lam, delta, c, max_iter=70, tol=1e-8)
        short = r'PH, equal $\delta$' if tag == 'eq' else r'PH, $95\%$'
        add_real_row(short, b_p, str(len(hist_p) - 1))
        add_real_row(short + ', then Tukey', b_pt, str(len(hist_pt) - 1))
        mac.add(f'PhBumpPullP{tag}', r(b_p[BUMP_AT] - bg[BUMP_AT], 3))
        mac.add(f'PhBumpPullPT{tag}', r(b_pt[BUMP_AT] - bg[BUMP_AT], 3))
        mac.add(f'PhSpikePullP{tag}', r(b_p[SPIKE_AT] - bg[SPIKE_AT], 3))
        mac.add(f'PhOscPullP{tag}', r(b_p[OSC_AT] - bg[OSC_AT], 3))
        mac.add(f'PhRmseP{tag}', r(rmse(b_p, bg, mask), 3))
        mac.add(f'PhRmsePT{tag}', r(rmse(b_pt, bg, mask), 3))
        mac.add(f'PhItersP{tag}', str(len(hist_p) - 1))
        mac.add(f'PhItersPT{tag}', str(len(hist_pt) - 1))
        mac.add(f'PhBumpWP{tag}', r(hist_p[-1]['w'][BUMP_AT], 3))
        mac.add(f'PhSpikeWP{tag}', r(hist_p[-1]['w'][SPIKE_AT], 3))
    real_rows += ['\\bottomrule', '\\end{tabular}\n']
    save('ex6_realistic.tex', '\n'.join(real_rows))
    mac.add('PhBumpWH', r(hist_h[-1]['w'][BUMP_AT], 3))
    mac.add('PhSpikeWH', r(hist_h[-1]['w'][SPIKE_AT], 3))

    # ---- P-spline float32 versus float64 ----
    h_knot = 20.0
    mac.add('PhPsH', r(h_knot, 0))
    for Lc, key in ((90.0, 'Ninety'), (180.0, 'OneEighty'), (500.0, 'FiveHundred')):
        for name, wfn in (
            ('P', lambda rr, d=d_h: pseudo_huber_weights(rr, d)),
            ('H', lambda rr, d=d_h: huber_weights(rr, d)),
        ):
            b64, hist64, _, _ = pspline_irls(
                x, Lc, h_knot, wfn, max_iter=80, tol=1e-8, dtype=np.float64)
            # float32 cannot honour a 1e-8 background tolerance; stop at the
            # chapter scale, or at the iteration cap, and compare the fits.
            b32, hist32, _, _ = pspline_irls(
                x, Lc, h_knot, wfn, max_iter=80, tol=1e-5, dtype=np.float32)
            rel = float(np.linalg.norm(np.asarray(b32, float) - b64) / np.linalg.norm(b64))
            mac.add(f'PhRel{name}{key}', sci(rel, 2) if rel < 1e-3 else r(rel, 5))
            mac.add(f'PhRelRaw{name}{key}', f'{rel:.3e}')
            mac.add(f'PhPsIters{name}{key}', str(len(hist64) - 1))
            if Lc == 90.0 and rel > 1e-5:
                raise SystemExit(f'P-spline {name} float32 error at L_c=90 is {rel:.3e}')
            if rel > 5e-4:
                raise SystemExit(f'P-spline {name} float32 error at L_c={Lc:.0f} is {rel:.3e}')

    # ---- weight-update timing ----
    rng = np.random.default_rng(0)
    r_long = rng.normal(size=1_000_000)
    # Median of several short benches, so a single scheduler hiccup does not
    # set the quoted ratio.
    t_h = float(np.median([bench(lambda: huber_weights_branchless(r_long, HUBER_K95), 8)
                           for _ in range(7)]))
    t_p = float(np.median([bench(lambda: pseudo_huber_weights(r_long, HUBER_K95), 8)
                           for _ in range(7)]))
    mac.add('PhTimeHuberMs', r(t_h * 1e3, 2))
    mac.add('PhTimePhMs', r(t_p * 1e3, 2))
    mac.add('PhTimeRatio', r(t_p / t_h, 2))
    mac.add('PhTimeN', '10^{6}')
    # Weight of a one-sigma Gaussian residual, the typical inlier.
    mac.add('PhWOneSigmaEq', r(float(pseudo_huber_weights(1.0, HUBER_K95)), 3))
    mac.add('PhWOneSigma95', r(float(pseudo_huber_weights(1.0, PH_K95)), 3))
    # On the realistic record the K x K solve still dominates the weight line.
    B_time, _ = bspline_design(len(x), h_knot)
    w_time = pseudo_huber_weights(x - np.median(x), d_h)
    lamk_time = lambda_knot_from_Lc(LC_GOOD, h_knot)

    def _ph_w():
        return pseudo_huber_weights(x - np.median(x), d_h)

    def _hub_w():
        return huber_weights_branchless(x - np.median(x), d_h)

    def _ps_solve():
        A = assemble_pspline_matrix(B_time, w_time, lamk_time, dtype=np.float64)
        return cholesky_band_solve(bands_of_symmetric(A, 3), B_time.T @ (w_time * x))

    def _raw_solve():
        return solve_weighted(len(x), w_time, lam, w_time * x)

    t_w = float(np.median([bench(_ph_w, 40) for _ in range(5)]))
    t_hw = float(np.median([bench(_hub_w, 40) for _ in range(5)]))
    t_ps = float(np.median([bench(_ps_solve, 20) for _ in range(5)]))
    t_raw = float(np.median([bench(_raw_solve, 12) for _ in range(5)]))
    mac.add('PhUsWeight', r(t_w * 1e6, 1))
    mac.add('PhUsHuberWeight', r(t_hw * 1e6, 1))
    mac.add('PhUsSolve', r(t_ps * 1e6, 0))
    mac.add('PhUsRaw', r(t_raw * 1e6, 0))
    mac.add('PhWeightShare', r(100.0 * t_w / (t_w + t_ps), 1))
    # Branchless Huber must match the library weights.
    probe = np.array([-3.0, -1.345, -0.2, 0.0, 0.4, 1.345, 2.5])
    if np.max(np.abs(huber_weights_branchless(probe, 1.345) - huber_weights(probe, 1.345))) > 1e-15:
        raise SystemExit('branchless Huber weights do not match the library')

    # ---- plateau experiment, same record as the Huber height study ----
    mac.add('PhPlatW', str(WIDTH))
    mac.add('PhPlatLc', r(LC, 0))
    mac.add('PhPlatMod', r(HEIGHT_MOD, 2))
    mac.add('PhPlatTall', r(HEIGHT_TALL, 2))
    mac.add('PhPlatCentre', str(CENTRE))
    stats = {}
    plot_fits = {}
    for height_tag, height in (('Mod', HEIGHT_MOD), ('Tall', HEIGHT_TALL)):
        rec = make_plateau_record(WIDTH, height)
        sig_p = mad_sigma(rec['x'])
        c_p = TUKEY_C95 * sig_p
        lam_p = lambda_from_Lc(LC)
        mac.add(f'PhPlatSigma{height_tag}', r(sig_p, 4))
        mac.add(f'PhPlatDeltaH{height_tag}', r(HUBER_K95 * sig_p, 4))
        mac.add(f'PhPlatDeltaP{height_tag}', r(PH_K95 * sig_p, 4))
        mac.add(f'PhPlatC{height_tag}', r(c_p, 4))
        for delta_tag, delta in (('eq', HUBER_K95 * sig_p), ('95', PH_K95 * sig_p)):
            fit = fit_plateau(height, delta, c_p, lam_p, HUBER_K95 * sig_p)
            st = plateau_stats(fit, delta, c_p)
            # Huber columns are the same for both delta tags; store them once.
            stats[(height_tag, delta_tag)] = st
            plot_fits[(height_tag, delta_tag)] = fit
            prefix = f'PhPlat{height_tag}{delta_tag}'
            for key in ('bow_H', 'bow_P', 'bow_HT', 'bow_PT',
                        'resid_H', 'resid_P', 'resid_HT', 'resid_PT',
                        'w_H', 'w_P', 'w_HT', 'w_PT',
                        'wclean_H', 'wclean_P', 'psi_H', 'psi_P'):
                mac.add(prefix + key.replace('_', ''), r(st[key], 3))
            mac.add(prefix + 'nbigH', str(st['nbig_H']))
            mac.add(prefix + 'nbigP', str(st['nbig_P']))

    # Saturation: same width, taller plateau, equal-delta Pseudo-Huber.
    rec6 = make_plateau_record(WIDTH, 6.0)
    sig6 = mad_sigma(rec6['x'])
    b6, _ = irls_pseudo_huber(rec6['x'], lambda_from_Lc(LC), HUBER_K95 * sig6,
                              max_iter=80, tol=1e-10)
    bow6 = float(b6[CENTRE] - rec6['bg'][CENTRE])
    mac.add('PhPlatScale', '6.00')
    mac.add('PhPlatBowPScale', r(bow6, 3))
    mac.add('PhPlatBowRatioP', r(bow6 / stats[('Mod', 'eq')]['bow_P'], 2))
    mac.add('PhPlatHeightRatio', r(6.0 / HEIGHT_MOD, 2))

    plat_rows = [
        '\\begin{tabular}{llcccc}',
        '\\toprule',
        r'height & warm start & bow & midpoint $r$ & Tukey bow & Tukey midpoint $r$\\',
        '\\midrule',
    ]
    for height_tag, height in (('Mod', HEIGHT_MOD), ('Tall', HEIGHT_TALL)):
        st_eq = stats[(height_tag, 'eq')]
        st_95 = stats[(height_tag, '95')]
        plat_rows.append(
            f'${r(height, 2)}$ & Huber & ${r(st_eq["bow_H"], 3)}$ & ${r(st_eq["resid_H"], 3)}$ & '
            f'${r(st_eq["bow_HT"], 3)}$ & ${r(st_eq["resid_HT"], 3)}$\\\\'
        )
        plat_rows.append(
            f'${r(height, 2)}$ & PH, equal $\\delta$ & ${r(st_eq["bow_P"], 3)}$ & ${r(st_eq["resid_P"], 3)}$ & '
            f'${r(st_eq["bow_PT"], 3)}$ & ${r(st_eq["resid_PT"], 3)}$\\\\'
        )
        plat_rows.append(
            f'${r(height, 2)}$ & PH, $95\\%$ & ${r(st_95["bow_P"], 3)}$ & ${r(st_95["resid_P"], 3)}$ & '
            f'${r(st_95["bow_PT"], 3)}$ & ${r(st_95["resid_PT"], 3)}$\\\\'
        )
    plat_rows += ['\\bottomrule', '\\end{tabular}\n']
    save('ex6_plateau.tex', '\n'.join(plat_rows))

    check_claims(stats)

    # ---- figure: loss, influence, curvature, weights ----
    rr = np.linspace(-5.0, 5.0, 1001)
    d_plot = HUBER_K95
    d_ph_plot = PH_K95
    rho_l2 = 0.5 * rr ** 2
    rho_h = np.where(np.abs(rr) <= d_plot, 0.5 * rr ** 2, d_plot * (np.abs(rr) - 0.5 * d_plot))
    rho_pe = pseudo_huber_rho(rr, d_plot)
    rho_p = pseudo_huber_rho(rr, d_ph_plot)
    psi_l2 = rr
    psi_h = np.clip(rr, -d_plot, d_plot)
    psi_pe = pseudo_huber_psi(rr, d_plot)
    psi_p = pseudo_huber_psi(rr, d_ph_plot)
    curv_l2 = np.ones_like(rr)
    curv_h = (np.abs(rr) < d_plot).astype(float)
    curv_pe = pseudo_huber_psi_prime(rr, d_plot)
    curv_p = pseudo_huber_psi_prime(rr, d_ph_plot)
    w_l2 = np.ones_like(rr)
    w_h = huber_weights_branchless(rr, d_plot)
    w_pe = pseudo_huber_weights(rr, d_plot)
    w_p = pseudo_huber_weights(rr, d_ph_plot)

    fig, ax = plt.subplots(2, 2, figsize=(6.4, 5.15))
    panels = (
        (ax[0, 0], (rho_l2, rho_h, rho_pe, rho_p), r'$\rho(r)$', 'loss', (0.0, 6.5)),
        (ax[0, 1], (psi_l2, psi_h, psi_pe, psi_p), r'$\psi(r)$', 'influence', (-3.2, 3.2)),
        (ax[1, 0], (curv_l2, curv_h, curv_pe, curv_p), r"$\rho''(r)$", 'second derivative', (-0.05, 1.15)),
        (ax[1, 1], (w_l2, w_h, w_pe, w_p), r'$w(r)$', 'IRLS weight', (-0.05, 1.15)),
    )
    labels = (
        r'$\ell_2$',
        rf'Huber, $\delta={d_plot:.3f}$',
        rf'PH, equal $\delta={d_plot:.3f}$',
        rf'PH, $95\%$, $\delta={d_ph_plot:.4f}$',
    )
    styles = (
        dict(color='C0', lw=1.2),
        dict(color='C1', lw=1.2),
        dict(color='C3', lw=1.1, ls='--'),
        dict(color='C2', lw=1.2),
    )
    for axis, series, ylab, title, ylim in panels:
        for y, lab, sty in zip(series, labels, styles):
            axis.plot(rr, y, label=lab, **sty)
        axis.axvline(d_plot, color='0.6', ls=':', lw=0.6)
        axis.axvline(-d_plot, color='0.6', ls=':', lw=0.6)
        axis.set_xlim(-5, 5)
        axis.set_ylim(*ylim)
        axis.set_xlabel('$r$')
        axis.set_ylabel(ylab)
        axis.set_title(title, fontsize=9)
    handles, labs = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc='lower center', ncol=4, fontsize=6.4,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(f'{FIG}/fig_ph_curves.pdf')
    plt.close(fig)

    # ---- figure: plateau fits ----
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 5.4), sharex=True)
    for col, height_tag, height, title in (
        (0, 'Mod', HEIGHT_MOD, rf'moderate: $A={HEIGHT_MOD:.2f}$, $W={WIDTH}$'),
        (1, 'Tall', HEIGHT_TALL, rf'tall: $A={HEIGHT_TALL:.2f}$, $W={WIDTH}$'),
    ):
        fit = plot_fits[(height_tag, 'eq')]
        rec = fit['rec']
        nn, xx, bb = rec['n'], rec['x'], rec['bg']
        ax[0, col].plot(nn, xx, color='0.75', lw=0.5, label='raw $x$')
        ax[0, col].plot(nn, bb, 'k', lw=1.0, label=r'true $b^\star$')
        ax[0, col].plot(nn, fit['b_h'], 'C1', lw=1.0, label='Huber')
        ax[0, col].plot(nn, fit['b_p'], 'C2', lw=1.05, label=r'PH, equal $\delta$')
        ax[0, col].plot(nn, fit['b_pt'], 'C0', lw=1.15, label=r'PH$\to$Tukey')
        ax[0, col].set_xlim(CENTRE - 90, CENTRE + 90)
        ax[0, col].set_ylim(1.4, 7.6 if height_tag == 'Mod' else 8.2)
        ax[0, col].set_title(title, fontsize=9)
        ax[0, col].axvspan(CENTRE - WIDTH / 2.0, CENTRE + WIDTH / 2.0,
                           color='C3', alpha=0.08, zorder=0)
        ax[0, col].set_ylabel('amplitude')
        # Residuals of the two Tukey finishes.
        ax[1, col].plot(nn, xx - fit['b_ht'], 'C1', lw=0.8, label=r'Huber$\to$Tukey')
        ax[1, col].plot(nn, xx - fit['b_pt'], 'C0', lw=0.9, label=r'PH$\to$Tukey')
        c_p = stats[(height_tag, 'eq')]['c']
        ax[1, col].axhline(c_p, color='C3', ls='--', lw=0.7)
        ax[1, col].axhline(-c_p, color='C3', ls='--', lw=0.7)
        ax[1, col].axhline(0.0, color='k', lw=0.5)
        ax[1, col].axvspan(CENTRE - WIDTH / 2.0, CENTRE + WIDTH / 2.0,
                           color='C3', alpha=0.08, zorder=0)
        ax[1, col].set_xlim(CENTRE - 90, CENTRE + 90)
        ax[1, col].set_ylim(-3.2, 5.0)
        ax[1, col].set_xlabel('$n$')
        ax[1, col].set_ylabel(r'$r = x - b$')
        if height_tag == 'Mod':
            ax[1, col].set_title(r'Tukey residual after each warm start', fontsize=9)
        else:
            ax[1, col].set_title(r'both finishes recover the flat top', fontsize=9)
    handles, labs = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc='lower center', ncol=5, fontsize=6.3,
               frameon=False, bbox_to_anchor=(0.5, -0.012))
    h2, l2 = ax[1, 0].get_legend_handles_labels()
    ax[1, 1].legend(h2, l2, fontsize=6.2, loc='upper right')
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(f'{FIG}/fig_ph_plateau.pdf')
    plt.close(fig)

    mac.save()
    print(f'Huber 95% root {k_h:.6f}, ARE {are_h_book:.6f}')
    print(f'Pseudo-Huber 95% root {k_ph:.6f}, rounded {PH_K95}, ARE {are_ph_book:.6f}')
    print(f'PH ARE at Huber k={HUBER_K95}: {are_ph_equal:.6f}')
    print('moderate equal', {k: stats[("Mod", "eq")][k] for k in
                             ('bow_H', 'bow_P', 'bow_HT', 'bow_PT', 'resid_H', 'resid_P', 'resid_PT')})
    print('tall equal', {k: stats[("Tall", "eq")][k] for k in
                         ('bow_H', 'bow_P', 'bow_HT', 'bow_PT', 'resid_P', 'resid_PT')})
    print('moderate 95', {k: stats[("Mod", "95")][k] for k in ('bow_P', 'bow_PT', 'resid_P')})
    print('tall 95', {k: stats[("Tall", "95")][k] for k in ('bow_P', 'bow_PT', 'resid_P')})
    print('charbonnier checks passed')


if __name__ == '__main__':
    main()

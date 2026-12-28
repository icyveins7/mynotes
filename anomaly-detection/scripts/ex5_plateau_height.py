#!/usr/bin/env python3
"""Same-width plateau, two heights: moderate failure versus tall recovery.

Huber's pull on a residual larger than delta is capped at delta, so the
midpoint bow of a wide plateau saturates as the plateau grows taller.
The leftover midpoint residual therefore grows with height, and a tall
plateau can still be rejected by the Tukey finish. A moderate plateau of
the same width can drop below the Tukey cutoff in the middle while the
edges remain large, leaving a two-spike residual.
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
from texout import Macros, save, r, FIG

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})

# Same background, centre, taper and cutoff as the three-width experiment.
LC = 90.0
ALPHA = 0.50
CENTRE = 160
# Wide enough that a moderate plateau is absorbed in the middle, and still
# short of L_c so that a taller plateau of the same width can be rejected.
WIDTH = 70
HEIGHT_MOD = 2.80
HEIGHT_TALL = 4.00
# Taller plateau used only to show that the Huber bow saturates with A
# while the ordinary ell_2 bow does not.
HEIGHT_SCALE = 6.00


def tukey_window(n, centre, width, alpha=ALPHA):
    """Unit-height Tukey window. Same convention as ex4_plateau.tukey_window."""
    n = np.asarray(n, float)
    W = float(width)
    if W <= 0:
        return np.zeros_like(n)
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


def make_plateau_record(width, height, seed=SEED):
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    bg = (2.0
          + 1.1 * np.sin(2 * np.pi * n / 420.0)
          + 0.55 * np.sin(2 * np.pi * n / 190.0 + 0.4)
          + 0.0012 * n)
    noise = rng.normal(0.0, SIGMA, size=N)
    plateau = height * tukey_window(n, CENTRE, width, alpha=ALPHA)
    x = bg + noise + plateau
    return dict(n=n, bg=bg, noise=noise, plateau=plateau, x=x)


def support_thirds(plateau):
    supp = np.where(plateau > 1e-12)[0]
    L = len(supp)
    return supp[: L // 3], supp[L // 3: 2 * L // 3], supp[2 * L // 3:]


def fit_record(width, height, lc=LC):
    rec = make_plateau_record(width, height)
    x, bg = rec['x'], rec['bg']
    lam = lambda_from_Lc(lc)
    sig = mad_sigma(x)
    delta = HUBER_K95 * sig
    c = TUKEY_C95 * sig
    b_l2 = whittaker(x, lam)
    b_h, hist_h = irls_huber(x, lam, delta, max_iter=60, tol=1e-8)
    _, _, b_t, hist_t = huber_then_tukey(x, lam, delta, c, max_iter=70, tol=1e-8)
    return dict(rec=rec, lam=lam, sig=sig, delta=delta, c=c,
                b_l2=b_l2, b_h=b_h, b_t=b_t, hist_h=hist_h, hist_t=hist_t)


def summarise(fit):
    rec = fit['rec']
    x, bg, plateau = rec['x'], rec['bg'], rec['plateau']
    b_h, b_t, b_l2 = fit['b_h'], fit['b_t'], fit['b_l2']
    r_h = x - b_h
    r_t = x - b_t
    left, mid, right = support_thirds(plateau)
    # Flat-top shoulders: outer fifth of the samples where the window is flat.
    height = float(np.max(plateau))
    flat = np.where(plateau >= 0.999 * height)[0]
    k = max(2, len(flat) // 5)
    sh_left, sh_right = flat[:k], flat[-k:]

    def extreme(vals):
        j = int(np.argmax(np.abs(vals)))
        return float(vals[j])

    return dict(
        pull_l2=float(b_l2[CENTRE] - bg[CENTRE]),
        pull_h=float(b_h[CENTRE] - bg[CENTRE]),
        pull_t=float(b_t[CENTRE] - bg[CENTRE]),
        resid_h=float(r_h[CENTRE]),
        resid_t=float(r_t[CENTRE]),
        resid_l2=float(x[CENTRE] - b_l2[CENTRE]),
        # Huber residual on the flat-top shoulders, where the fit is still
        # held down by the clean samples just outside the plateau.
        shoulder_h_left=float(np.median(r_h[sh_left])),
        shoulder_h_right=float(np.median(r_h[sh_right])),
        mid_h=float(r_h[CENTRE]),
        # Tukey residual: most extreme value on each outer third of the support.
        edge_t_left=extreme(r_t[left]),
        edge_t_right=extreme(r_t[right]),
        mid_abs_t=float(np.max(np.abs(r_t[mid]))),
        w_mid=float(fit['hist_t'][-1]['w'][CENTRE]),
        w_left=float(np.mean(fit['hist_t'][-1]['w'][left])),
        w_right=float(np.mean(fit['hist_t'][-1]['w'][right])),
    )


def check_outcomes(mod, tall, scale_lo, scale_hi, bow_lc, bow_2lc):
    """Qualitative claims quoted in the notes. Raises on failure."""
    problems = []

    def need(cond, msg):
        if not cond:
            problems.append(msg)

    # Moderate: Huber midpoint residual stays below c; Tukey absorbs the middle
    # and leaves larger residuals at the two edges.
    need(mod['resid_h'] < mod['c'],
         f"moderate Huber midpoint residual {mod['resid_h']:.3f} is not below c={mod['c']:.3f}")
    need(mod['pull_t'] > 0.7 * HEIGHT_MOD,
         f"moderate Tukey midpoint pull {mod['pull_t']:.3f} did not stay on the plateau")
    need(abs(mod['edge_t_left']) > 4.0 * abs(mod['resid_t'])
         and abs(mod['edge_t_right']) > 4.0 * abs(mod['resid_t']),
         f"moderate Tukey residual is not a double-horn "
         f"(L/mid/R={mod['edge_t_left']:.3f}/{mod['resid_t']:.3f}/{mod['edge_t_right']:.3f})")
    need(mod['shoulder_h_left'] > mod['mid_h'] and mod['shoulder_h_right'] > mod['mid_h'],
         "moderate Huber residual is not larger on the flat-top shoulders than at the midpoint")
    need(mod['w_mid'] > 0.5,
         f"moderate Tukey midpoint weight {mod['w_mid']:.3f} is not inlier-like")

    # Tall: Huber midpoint residual exceeds c; Tukey recovers the background
    # and the residual recovers the flat top.
    need(tall['resid_h'] > tall['c'],
         f"tall Huber midpoint residual {tall['resid_h']:.3f} does not exceed c={tall['c']:.3f}")
    need(tall['pull_t'] < 0.25,
         f"tall Tukey midpoint pull {tall['pull_t']:.3f} did not return to the background")
    need(tall['resid_t'] > 0.7 * HEIGHT_TALL,
         f"tall Tukey midpoint residual {tall['resid_t']:.3f} did not recover the plateau")
    need(tall['w_mid'] < 0.05,
         f"tall Tukey midpoint weight {tall['w_mid']:.3f} is not near zero")

    # Huber bow saturates with height; ell_2 bow stays proportional to height.
    huber_ratio = scale_hi['pull_h'] / scale_lo['pull_h']
    l2_ratio = scale_hi['pull_l2'] / scale_lo['pull_l2']
    height_ratio = HEIGHT_SCALE / HEIGHT_MOD
    need(huber_ratio < 0.75 * height_ratio,
         f"Huber bow grew too much with height (ratio {huber_ratio:.3f})")
    need(abs(l2_ratio - height_ratio) / height_ratio < 0.08,
         f"ell_2 bow did not scale with height (ratio {l2_ratio:.3f} vs {height_ratio:.3f})")

    # Doubling L_c reduces the Huber bow of a tall plateau.
    need(bow_2lc < bow_lc,
         f"doubling L_c did not reduce the Huber bow ({bow_lc:.3f} -> {bow_2lc:.3f})")

    if problems:
        raise SystemExit('plateau-height checks FAILED:\n  ' + '\n  '.join(problems))


def main():
    mac = Macros('ex5')
    mac.add('PlatHLc', r(LC, 0))
    mac.add('PlatHW', str(WIDTH))
    mac.add('PlatHAlpha', r(ALPHA, 2))
    mac.add('PlatHCentre', str(CENTRE))
    mac.add('PlatHMod', r(HEIGHT_MOD, 2))
    mac.add('PlatHTall', r(HEIGHT_TALL, 2))
    mac.add('PlatHScale', r(HEIGHT_SCALE, 2))
    mac.add('PlatHRatio', r(LC / WIDTH, 2))
    lam = lambda_from_Lc(LC)
    mac.add('PlatHLam', r(lam, 1))

    fits = {}
    stats = {}
    for tag, height in (('Mod', HEIGHT_MOD), ('Tall', HEIGHT_TALL)):
        fit = fit_record(WIDTH, height)
        st = summarise(fit)
        st['c'] = fit['c']
        st['delta'] = fit['delta']
        st['sig'] = fit['sig']
        fits[tag] = fit
        stats[tag] = st

    # Thresholds from the moderate-height record; the tall record is close.
    mac.add('PlatHSigmaHat', r(stats['Mod']['sig'], 4))
    mac.add('PlatHDelta', r(stats['Mod']['delta'], 4))
    mac.add('PlatHC', r(stats['Mod']['c'], 4))
    mac.add('PlatHSigmaHatTall', r(stats['Tall']['sig'], 4))
    mac.add('PlatHDeltaTall', r(stats['Tall']['delta'], 4))
    mac.add('PlatHCTall', r(stats['Tall']['c'], 4))

    for tag in ('Mod', 'Tall'):
        st = stats[tag]
        height = HEIGHT_MOD if tag == 'Mod' else HEIGHT_TALL
        mac.add(f'PlatHPullL{tag}', r(st['pull_l2'], 3))
        mac.add(f'PlatHPullH{tag}', r(st['pull_h'], 3))
        mac.add(f'PlatHPullT{tag}', r(st['pull_t'], 3))
        mac.add(f'PlatHResidH{tag}', r(st['resid_h'], 3))
        mac.add(f'PlatHResidT{tag}', r(st['resid_t'], 3))
        mac.add(f'PlatHResidL{tag}', r(st['resid_l2'], 3))
        mac.add(f'PlatHShoulderHL{tag}', r(st['shoulder_h_left'], 3))
        mac.add(f'PlatHShoulderHR{tag}', r(st['shoulder_h_right'], 3))
        mac.add(f'PlatHEdgeTL{tag}', r(st['edge_t_left'], 3))
        mac.add(f'PlatHEdgeTR{tag}', r(st['edge_t_right'], 3))
        mac.add(f'PlatHMidAbsT{tag}', r(st['mid_abs_t'], 3))
        mac.add(f'PlatHWtT{tag}', r(st['w_mid'], 3))
        mac.add(f'PlatHWtL{tag}', r(st['w_left'], 3))
        mac.add(f'PlatHWtR{tag}', r(st['w_right'], 3))
        # A - h_bow, the residual the scaling argument predicts before noise
        mac.add(f'PlatHGap{tag}', r(height - st['pull_h'], 3))

    # Saturation check: same width, moderate height versus a taller plateau.
    fit_lo = fits['Mod']
    fit_hi = fit_record(WIDTH, HEIGHT_SCALE)
    st_lo = stats['Mod']
    st_hi = summarise(fit_hi)
    st_hi['c'] = fit_hi['c']
    mac.add('PlatHPullHScale', r(st_hi['pull_h'], 3))
    mac.add('PlatHPullLScale', r(st_hi['pull_l2'], 3))
    mac.add('PlatHResidHScale', r(st_hi['resid_h'], 3))
    mac.add('PlatHResidLScale', r(st_hi['resid_l2'], 3))
    mac.add('PlatHBowRatioH', r(st_hi['pull_h'] / st_lo['pull_h'], 2))
    mac.add('PlatHBowRatioL', r(st_hi['pull_l2'] / st_lo['pull_l2'], 2))
    mac.add('PlatHHeightRatio', r(HEIGHT_SCALE / HEIGHT_MOD, 2))

    # Doubling L_c on a tall plateau of the same width.
    fit_lc = fit_record(WIDTH, HEIGHT_TALL, lc=LC)
    fit_2lc = fit_record(WIDTH, HEIGHT_TALL, lc=2.0 * LC)
    bow_lc = float(fit_lc['b_h'][CENTRE] - fit_lc['rec']['bg'][CENTRE])
    bow_2lc = float(fit_2lc['b_h'][CENTRE] - fit_2lc['rec']['bg'][CENTRE])
    mac.add('PlatHBowLc', r(bow_lc, 3))
    mac.add('PlatHBowTwoLc', r(bow_2lc, 3))
    mac.add('PlatHBowLcRatio', r(bow_lc / bow_2lc, 2))
    mac.add('PlatHTwoLc', r(2.0 * LC, 0))
    # Continuum prediction quoted in the notes: lambda scales as L_c^4, so the
    # bow scales as L_c^{-4}. Doubling L_c is a factor of 16.
    mac.add('PlatHFourth', '16')

    rows = [
        '\\begin{tabular}{lcccccc}',
        '\\toprule',
        r'height $A$ & Huber bow & Huber mid.\ $r$ & Tukey mid.\ pull & '
        r'Tukey mid.\ $r$ & left edge $r$ & right edge $r$\\',
        '\\midrule',
    ]
    for tag, height in (('Mod', HEIGHT_MOD), ('Tall', HEIGHT_TALL)):
        st = stats[tag]
        rows.append(
            f'${r(height, 2)}$ & ${r(st["pull_h"], 3)}$ & ${r(st["resid_h"], 3)}$ & '
            f'${r(st["pull_t"], 3)}$ & ${r(st["resid_t"], 3)}$ & '
            f'${r(st["edge_t_left"], 3)}$ & ${r(st["edge_t_right"], 3)}$\\\\'
        )
    rows += ['\\bottomrule', '\\end{tabular}\n']
    save('ex5_height.tex', '\n'.join(rows))

    check_outcomes(stats['Mod'], stats['Tall'], st_lo, st_hi, bow_lc, bow_2lc)

    # Figure: left = moderate height, right = tall height.
    # Top: signal and fits. Bottom: Tukey residual.
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 5.5), sharex=True)
    panels = (
        (0, 'Mod', HEIGHT_MOD, rf'moderate: $A={HEIGHT_MOD:.2f}$, $W={WIDTH}$'),
        (1, 'Tall', HEIGHT_TALL, rf'tall: $A={HEIGHT_TALL:.2f}$, $W={WIDTH}$'),
    )
    for col, tag, height, title in panels:
        fit = fits[tag]
        rec = fit['rec']
        n, x, bg = rec['n'], rec['x'], rec['bg']
        ax[0, col].plot(n, x, color='0.72', lw=0.55, label='raw $x$')
        ax[0, col].plot(n, bg, 'k', lw=1.0, label=r'true background $b^\star$')
        ax[0, col].plot(n, fit['b_h'], 'C1', lw=1.05, label='Huber IRLS')
        ax[0, col].plot(n, fit['b_t'], 'C2', lw=1.15, label=r'Huber$\to$Tukey')
        ax[0, col].set_xlim(CENTRE - 90, CENTRE + 90)
        ax[0, col].set_ylim(1.5, 8.0)
        ax[0, col].set_title(title, fontsize=9)
        ax[0, col].axvspan(CENTRE - WIDTH / 2.0, CENTRE + WIDTH / 2.0,
                           color='C3', alpha=0.08, zorder=0)
        ax[0, col].set_ylabel('amplitude')

        r_t = x - fit['b_t']
        ax[1, col].plot(n, r_t, 'C0', lw=0.75)
        ax[1, col].axhline(0.0, color='k', lw=0.5)
        ax[1, col].axhline(fit['c'], color='C3', ls='--', lw=0.7)
        ax[1, col].axhline(-fit['c'], color='C3', ls='--', lw=0.7)
        ax[1, col].axvspan(CENTRE - WIDTH / 2.0, CENTRE + WIDTH / 2.0,
                           color='C3', alpha=0.08, zorder=0)
        ax[1, col].set_xlim(CENTRE - 90, CENTRE + 90)
        ax[1, col].set_ylim(-3.0, 5.2)
        ax[1, col].set_ylabel(r'$r = x - b$')
        ax[1, col].set_xlabel('$n$')
        if tag == 'Mod':
            ax[1, col].set_title(r'Tukey residual: middle absorbed, two edge lobes', fontsize=9)
        else:
            ax[1, col].set_title(r'Tukey residual: flat-top recovered', fontsize=9)

    ax[0, 0].legend(fontsize=6.2, loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(f'{FIG}/fig_plateau_height.pdf')
    plt.close(fig)

    mac.save()
    print('moderate', {k: stats['Mod'][k] for k in
                       ('sig', 'delta', 'c', 'pull_h', 'resid_h', 'pull_t', 'resid_t',
                        'edge_t_left', 'edge_t_right', 'w_mid')})
    print('tall', {k: stats['Tall'][k] for k in
                   ('sig', 'delta', 'c', 'pull_h', 'resid_h', 'pull_t', 'resid_t',
                    'edge_t_left', 'edge_t_right', 'w_mid')})
    print('bow ratios H/L', st_hi['pull_h'] / st_lo['pull_h'], st_hi['pull_l2'] / st_lo['pull_l2'])
    print('Lc bow', bow_lc, '2Lc bow', bow_2lc)
    print('plateau-height checks passed')


if __name__ == '__main__':
    main()

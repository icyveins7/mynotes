#!/usr/bin/env python3
"""All matplotlib figures for the matrix-methods notes."""
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import LogFormatterMathtext, NullFormatter
from mm import (
    random_spd, cholesky_unblocked, cholesky_blocked, cholesky_banded,
    whittaker_matrix,
)
from texout import Macros, r, sci

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})
mac = Macros('figs')
rng = np.random.default_rng(1)

# ---------------------------------------------------------------------------
# Fig 1: SPD quadratic bowl vs indefinite saddle
# ---------------------------------------------------------------------------
Aspd = np.array([[2.0, 0.4], [0.4, 1.0]])
Aindef = np.array([[1.0, 1.6], [1.6, 1.0]])
g = np.linspace(-2.2, 2.2, 241)
X, Y = np.meshgrid(g, g)
Qspd = Aspd[0, 0] * X ** 2 + 2 * Aspd[0, 1] * X * Y + Aspd[1, 1] * Y ** 2
Qindef = Aindef[0, 0] * X ** 2 + 2 * Aindef[0, 1] * X * Y + Aindef[1, 1] * Y ** 2

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.85))
cs0 = ax[0].contour(X, Y, Qspd, levels=[0.4, 1.0, 2.0, 3.5, 5.5], colors='C0', linewidths=1.0)
ax[0].clabel(cs0, fmt='%1.1f', fontsize=7)
ax[0].set_aspect('equal')
ax[0].set_xlabel(r'$x_1$'); ax[0].set_ylabel(r'$x_2$')
ax[0].set_title(r'SPD: $x^T A x$ is a bowl', fontsize=9)
ax[0].axhline(0, color='0.8', lw=0.5); ax[0].axvline(0, color='0.8', lw=0.5)
cs1 = ax[1].contour(X, Y, Qindef, levels=[-3, -1.5, -0.5, 0.5, 1.5, 3], colors='C3', linewidths=1.0)
ax[1].clabel(cs1, fmt='%1.1f', fontsize=7)
ax[1].contour(X, Y, Qindef, levels=[0], colors='k', linewidths=0.8)
ax[1].set_aspect('equal')
ax[1].set_xlabel(r'$x_1$'); ax[1].set_ylabel(r'$x_2$')
ax[1].set_title(r'indefinite: $x^T A x$ is a saddle', fontsize=9)
ax[1].axhline(0, color='0.8', lw=0.5); ax[1].axvline(0, color='0.8', lw=0.5)
fig.tight_layout()
fig.savefig('../figures/fig_spd_geometry.pdf')
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 2: sparsity patterns, banded zero fill-in vs general sparse fill-in
# ---------------------------------------------------------------------------
def spy_panel(ax, M, title):
    n = M.shape[0]
    pat = (np.abs(M) > 1e-14).astype(float)
    ax.imshow(pat, cmap=ListedColormap(['#f4f4f4', '#1f4e79']), vmin=0, vmax=1,
              interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8.5)
    for k in range(n + 1):
        ax.axhline(k - 0.5, color='white', lw=0.3)
        ax.axvline(k - 0.5, color='white', lw=0.3)

n = 18
A_band = whittaker_matrix(n, 2.0)
L_band = cholesky_banded(A_band, p=2)

# arrow matrix: dense first row/column plus diagonal, SPD after a diagonal boost
A_arrow = np.eye(n)
A_arrow[0, :] = 0.35
A_arrow[:, 0] = 0.35
A_arrow[0, 0] = 2.0
A_arrow = A_arrow + 0.15 * np.eye(n)
# a few extra off-band entries
A_arrow[5, 12] = A_arrow[12, 5] = 0.2
A_arrow[8, 14] = A_arrow[14, 8] = 0.2
# make SPD
w = np.linalg.eigvalsh(A_arrow)[0]
if w <= 0.05:
    A_arrow = A_arrow + (0.1 - w) * np.eye(n)
L_arrow = cholesky_unblocked(A_arrow)

fig, ax = plt.subplots(2, 2, figsize=(6.4, 5.4))
spy_panel(ax[0, 0], A_band, r'pentadiagonal $A=I+\lambda D_2^T D_2$')
spy_panel(ax[0, 1], L_band, r'Cholesky $L$: still half-bandwidth $2$')
spy_panel(ax[1, 0], A_arrow, r'general sparse SPD $A$ (arrow + extras)')
spy_panel(ax[1, 1], L_arrow, r'Cholesky $L$: fill-in below the arrow')
fig.tight_layout()
fig.savefig('../figures/fig_banded_sparsity.pdf')
plt.close(fig)

nnz_Ab = int(np.sum(np.abs(A_band) > 1e-14))
nnz_Lb = int(np.sum(np.abs(L_band) > 1e-14))
nnz_Aa = int(np.sum(np.abs(A_arrow) > 1e-14))
nnz_La = int(np.sum(np.abs(L_arrow) > 1e-14))
mac.add('FigNspy', str(n))
mac.add('FigNnzAband', str(nnz_Ab))
mac.add('FigNnzLband', str(nnz_Lb))
mac.add('FigNnzAarrow', str(nnz_Aa))
mac.add('FigNnzLarrow', str(nnz_La))

# ---------------------------------------------------------------------------
# Fig 3: blocked right-looking Cholesky panels
# ---------------------------------------------------------------------------
def draw_blocked(ax, n, nb, k, title):
    ax.set_xlim(0, n); ax.set_ylim(n, 0)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    # already factored region
    if k > 0:
        ax.add_patch(Rectangle((0, 0), k, n, facecolor='#d9d9d9', edgecolor='none'))
        ax.add_patch(Rectangle((0, 0), n, k, facecolor='#d9d9d9', edgecolor='none'))
    kb = min(nb, n - k)
    # A11 / L11 POTRF
    ax.add_patch(Rectangle((k, k), kb, kb, facecolor='#f4a261', edgecolor='k', lw=0.6))
    ax.text(k + kb / 2, k + kb / 2, 'POTRF\n$A_{11}$', ha='center', va='center', fontsize=6.5)
    if k + kb < n:
        rest = n - k - kb
        # L21 TRSM
        ax.add_patch(Rectangle((k, k + kb), kb, rest, facecolor='#2a9d8f', edgecolor='k', lw=0.6))
        ax.text(k + kb / 2, k + kb + rest / 2, 'TRSM\n$L_{21}$', ha='center', va='center',
                fontsize=6.5, color='white')
        # A22 SYRK
        ax.add_patch(Rectangle((k + kb, k + kb), rest, rest, facecolor='#e9c46a', edgecolor='k', lw=0.6))
        ax.text(k + kb + rest / 2, k + kb + rest / 2, 'SYRK\n$A_{22}$', ha='center', va='center', fontsize=6.5)
        # unused upper triangle of the active block (symmetric storage)
        ax.add_patch(Rectangle((k + kb, k), rest, kb, facecolor='#eeeeee', edgecolor='k', lw=0.4, ls='--'))
    ax.add_patch(Rectangle((0, 0), n, n, fill=False, edgecolor='k', lw=0.8))

nblk, nb = 12, 3
fig, ax = plt.subplots(1, 4, figsize=(6.4, 2.15))
for i, k in enumerate([0, 3, 6, 9]):
    draw_blocked(ax[i], nblk, nb, k, f'panel start $k={k}$')
fig.tight_layout()
fig.savefig('../figures/fig_blocked_dpotrf.pdf')
plt.close(fig)
mac.add('FigBlockN', str(nblk))
mac.add('FigBlockNb', str(nb))

# ---------------------------------------------------------------------------
# Fig 4: runtime scaling
# ---------------------------------------------------------------------------
def time_call(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best

# dense vs banded on pentadiagonal Whittaker matrices
Ns_band = np.array([40, 80, 120, 180, 250, 350])
t_dense = []
t_band = []
for N in Ns_band:
    A = whittaker_matrix(int(N), 1.5)
    t_dense.append(time_call(lambda A=A: cholesky_unblocked(A), repeats=2))
    t_band.append(time_call(lambda A=A: cholesky_banded(A, p=2), repeats=3))
t_dense = np.array(t_dense); t_band = np.array(t_band)

# unblocked Python vs blocked Python vs LAPACK
from scipy.linalg import cholesky as scipy_cholesky
Ns_dense = np.array([32, 64, 96, 128, 192, 256])
t_unb = []; t_blk = []; t_lap = []
for N in Ns_dense:
    A = random_spd(int(N), rng)
    t_unb.append(time_call(lambda A=A: cholesky_unblocked(A), repeats=2))
    t_blk.append(time_call(lambda A=A: cholesky_blocked(A, nb=32), repeats=2))
    t_lap.append(time_call(lambda A=A: scipy_cholesky(A, lower=True), repeats=4))
t_unb = np.array(t_unb); t_blk = np.array(t_blk); t_lap = np.array(t_lap)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.75))
ax[0].loglog(Ns_band, t_dense, 'o-', color='C0', ms=4, label='dense unblocked')
ax[0].loglog(Ns_band, t_band, 's-', color='C2', ms=4, label='banded $p=2$')
ax[0].set_xlabel('$n$'); ax[0].set_ylabel('seconds')
ax[0].set_title('pentadiagonal: dense vs banded', fontsize=9)
ax[0].legend(fontsize=7)
ax[0].grid(True, which='both', ls=':', lw=0.4)
ax[0].xaxis.set_major_formatter(LogFormatterMathtext())
ax[0].yaxis.set_major_formatter(LogFormatterMathtext())
ax[0].xaxis.set_minor_formatter(NullFormatter())

ax[1].loglog(Ns_dense, t_unb, 'o-', color='C0', ms=4, label='Python scalar loop')
ax[1].loglog(Ns_dense, t_blk, 's-', color='C1', ms=4, label='Python blocked, $n_b=32$')
ax[1].loglog(Ns_dense, t_lap, '^-', color='C3', ms=4, label='LAPACK dpotrf')
ax[1].set_xlabel('$n$'); ax[1].set_ylabel('seconds')
ax[1].set_title('dense: scalar vs blocked vs LAPACK', fontsize=9)
ax[1].legend(fontsize=7)
ax[1].grid(True, which='both', ls=':', lw=0.4)
ax[1].xaxis.set_major_formatter(LogFormatterMathtext())
ax[1].yaxis.set_major_formatter(LogFormatterMathtext())
ax[1].xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout()
fig.savefig('../figures/fig_runtime.pdf')
plt.close(fig)

mac.add('FigBandNmax', str(int(Ns_band[-1])))
mac.add('FigBandDenseT', r(t_dense[-1], 4))
mac.add('FigBandBandT', r(t_band[-1], 4))
mac.add('FigBandSpeedup', r(t_dense[-1] / t_band[-1], 1))
mac.add('FigLapNmax', str(int(Ns_dense[-1])))
mac.add('FigLapUnbT', r(t_unb[-1], 4))
mac.add('FigLapBlkT', r(t_blk[-1], 4))
mac.add('FigLapLapT', sci(t_lap[-1], 2) if t_lap[-1] < 1e-3 else r(t_lap[-1], 4))
mac.add('FigLapSpeedup', r(t_unb[-1] / t_lap[-1], 0))
mac.save()
print('figures written')
print('sparsity nnz A/L band', nnz_Ab, nnz_Lb, 'arrow', nnz_Aa, nnz_La)
print('band times', t_dense[-1], t_band[-1], 'speedup', t_dense[-1] / t_band[-1])
print('lapack times', t_unb[-1], t_blk[-1], t_lap[-1], 'speedup', t_unb[-1] / t_lap[-1])

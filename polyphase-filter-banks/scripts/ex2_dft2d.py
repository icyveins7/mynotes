"""Section 2 worked example: 4x4 = 16-channel separable polyphase DFT bank on a 64x64 image."""
import numpy as np, time
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from fb import *
from texout import *
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})

M, L, N = 4, 12, 64
h = windowed_sinc(M, L)
mac = Macros('ex2')

def test_image(N=64):
    n1 = np.arange(N)[:, None]; n2 = np.arange(N)[None, :]
    G = [(1.0, 1/16, 5/16), (1.0, 3/16, 3/16), (0.7, 3/16, -3/16), (0.5, 7/16, 1/16)]
    img = sum(A * np.cos(2 * np.pi * (f1 * n1 + f2 * n2)) for A, f1, f2 in G)
    return img, G
img, G = test_image(N)
np.save('../generated/test_image.npy', img)

t0 = time.time(); Yn = dft_bank_2d_naive(img, h, M); tn = time.time() - t0
t0 = time.time(); Yp = dft_bank_2d_polyphase(img, h, M); tp = time.time() - t0
t0 = time.time(); Ys = dft_bank_2d_separable(img, h, M); ts = time.time() - t0
mac.add('ExTwoErrPoly', sci(abs(Yn - Yp).max()))
mac.add('ExTwoErrSep', sci(abs(Yn - Ys).max()))
# conjugate symmetry  y_{-k1,-k2} = conj(y_{k1,k2})
neg = (-np.arange(M)) % M
Yc = Ys[np.ix_(neg, neg)]
mac.add('ExTwoErrConj', sci(abs(Yc - np.conj(Ys)).max()))
selfconj = max(abs(Ys[k1, k2].imag).max() for k1 in (0, 2) for k2 in (0, 2))
mac.add('ExTwoSelfConjImag', sci(selfconj))

# subband RMS table
rms = np.sqrt((abs(Ys) ** 2).mean(axis=(2, 3)))
t = "\\begin{tabular}{c|cccc}\n\\toprule\n & $k_2=0$ & $k_2=1$ & $k_2=2$ & $k_2=3$\\\\\n\\midrule\n"
for k1 in range(M):
    cells = []
    for k2 in range(M):
        s = r(rms[k1, k2], 3)
        cells.append(f"$\\mathbf{{{s}}}$" if rms[k1, k2] > 0.2 else f"${s}$")
    t += f"$k_1={k1}$ & " + " & ".join(cells) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex2_rms.tex', t)

# predicted amplitude of each exponential in its channel: (A/2)|H(dw1)||H(dw2)|
def Hf(w):
    n = np.arange(L); return np.sum(h * np.exp(-1j * w * n))
def chan(f):  # nearest DFT channel
    return int(np.round(f * M)) % M
pred = {}
for A, f1, f2 in G:
    for s in (1, -1):
        k1, k2 = chan(s * f1), chan(s * f2)
        d1 = 2 * np.pi * (s * f1 - np.round(s * f1 * M) / M); d2 = 2 * np.pi * (s * f2 - np.round(s * f2 * M) / M)
        pred[(k1, k2)] = pred.get((k1, k2), 0) + (A / 2 * abs(Hf(d1)) * abs(Hf(d2))) ** 2  # powers add (distinct tones)
lines = []
for (k1, k2), v in sorted(pred.items()):
    v = np.sqrt(v)
    lines.append(f"$({k1},{k2})$ & ${r(v,3)}$ & ${r(rms[k1,k2],3)}$\\\\")
save('ex2_pred.tex', "\\begin{tabular}{ccc}\n\\toprule\nchannel $(k_1,k_2)$ & predicted RMS & measured RMS\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
mac.add('ExTwoHedge', r(abs(Hf(np.pi / 8)), 4))
mac.add('ExTwoHedgeSq', r(abs(Hf(np.pi / 8)) ** 2, 4))
mac.add('ExTwoHedgeThreeSixteen', r(abs(Hf(-np.pi / 8)) * abs(Hf(np.pi / 8)), 4))
mac.add('ExTwoTimeNaive', f"{tn:.2f}"); mac.add('ExTwoTimeSep', f"{ts:.3f}")

# complexity per input pixel (multiplications)
def c2(M, L):
    naive2d = M * M * (L * L + 1)
    naivesep = M * M * (2 * L + 1)
    poly2d_fft = L * L / M ** 2 + np.log2(M)
    sep = 2 * L / M + np.log2(M)
    return naive2d, naivesep, poly2d_fft, sep
def fmt(v):
    s = f"{v:,.1f}" if abs(v - round(v)) > 1e-9 else f"{v:,.0f}"
    return s.replace(',', '{,}')
for tag, (Mv, Lv) in {'A': (4, 12), 'B': (8, 64), 'C': (16, 128)}.items():
    a, b, cc, d = c2(Mv, Lv)
    mac.add(f'TwoCostNaive{tag}', fmt(a)); mac.add(f'TwoCostNaiveSep{tag}', fmt(b))
    mac.add(f'TwoCostPoly{tag}', fmt(cc)); mac.add(f'TwoCostSep{tag}', fmt(d))
mac.save()

# ---------------- figures
# (1) image + spectrum with 4x4 tiling
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.1))
ax[0].imshow(img, cmap='gray', interpolation='nearest'); ax[0].set_title('test image $x[n_1,n_2]$ ($64\\times 64$)')
ax[0].set_xlabel('$n_2$ (column, left$\\to$right)'); ax[0].set_ylabel('$n_1$ (row, top$\\to$bottom)')
S = np.fft.fftshift(abs(np.fft.fft2(img))) / N ** 2
fr = (np.arange(N) - N // 2) / N
ax[1].imshow(np.log10(S + 1e-3), extent=[fr[0] - .5 / N, fr[-1] + .5 / N, fr[-1] + .5 / N, fr[0] - .5 / N], cmap='magma')
PK = np.argwhere(S > 0.05)
ax[1].scatter(fr[PK[:, 1]], fr[PK[:, 0]], s=28, facecolors='none', edgecolors='yellow', lw=1)
for b in (-3 / 8, -1 / 8, 1 / 8, 3 / 8):
    ax[1].axhline(b, color='c', lw=.8); ax[1].axvline(b, color='c', lw=.8)
for k1 in range(M):
    for k2 in range(M):
        c1 = ((k1 + 2) % 4 - 2) / 4; c2_ = ((k2 + 2) % 4 - 2) / 4
        if k1 == 2: c1 = -0.5 + 0.06
        if k2 == 2: c2_ = -0.5 + 0.06
        ax[1].text(c2_, c1, f'{k1}{k2}', color='w', fontsize=6.5, ha='center', va='center')
ax[1].set_xlim(-.5, .5); ax[1].set_ylim(.5, -.5)
ax[1].set_xlabel('$f_2=\\omega_2/2\\pi$'); ax[1].set_ylabel('$f_1=\\omega_1/2\\pi$')
ax[1].set_title('$\\log_{10}|X(f_1,f_2)|$ with $4\\times4$ channel tiles')
fig.tight_layout(); fig.savefig('../figures/ex2_image_spectrum.pdf'); plt.close(fig)

# (2) 16 subband magnitudes
fig, axs = plt.subplots(4, 4, figsize=(5.6, 5.6))
vmax = abs(Ys).max()
for k1 in range(M):
    for k2 in range(M):
        a = axs[k1, k2]
        a.imshow(abs(Ys[k1, k2]), cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f'$|y_{{{k1}{k2}}}|$  rms {rms[k1,k2]:.2f}', fontsize=7)
fig.suptitle('complex DFT bank: magnitudes of the 16 subbands ($16\\times16$ each, common colour scale)', fontsize=8)
fig.tight_layout(); fig.savefig('../figures/ex2_subbands_dft.pdf'); plt.close(fig)

# (3) real part of a couple of subbands to show oscillation
fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.2))
for a, (k1, k2) in zip(axs, [(1, 1), (1, 3), (0, 1)]):
    a.imshow(Ys[k1, k2].real, cmap='RdBu', interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
    a.set_title(f'Re $y_{{{k1}{k2}}}[m_1,m_2]$', fontsize=8)
fig.tight_layout(); fig.savefig('../figures/ex2_subbands_real.pdf'); plt.close(fig)
print('ex2 done', abs(Yn-Ys).max(), abs(Yn-Yp).max()); print(np.round(rms,3)); print(pred)

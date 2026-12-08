"""Section 3 worked examples: cosine-modulated filter bank / MDCT, M = 4."""
import numpy as np, itertools
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import firwin, freqz
from fb import *
from texout import *
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})
mac = Macros('ex3')
M = 4; L = 2 * M
h = sine_window(M)
Hk, Fk = cmfb_filters(h, M)
s = cmfb_sign(M)

# ---- window and Princen-Bradley
t = "\\begin{tabular}{c|" + "c" * L + "}\n\\toprule\n$n$ & " + " & ".join(f"${n}$" for n in range(L)) + "\\\\\n\\midrule\n"
t += "$h[n]$ & " + " & ".join(f"${r(v)}$" for v in h) + "\\\\\n"
for k in range(M):
    t += f"$h_{k}[n]$ & " + " & ".join(f"${r(v)}$" for v in Hk[k]) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_filters.tex', t)
pb = h[:M] ** 2 + h[M:] ** 2
mac.add('ExThreePBerr', sci(abs(pb - 1).max()))
for n in range(M):
    mac.add(f'ExThreePB{n}', f"{r(h[n])}^2 + {r(h[n+M])}^2 = {r(pb[n])}")
mac.add('ExThreeSigns', ", ".join(f"{int(v):+d}" for v in s))

# ---- 1D input
Nx = 32; n = np.arange(Nx); nout = 10
x = np.cos(2 * np.pi * 3 / 16 * n) + 0.5 * np.cos(2 * np.pi * 7 / 16 * n + 0.3)
yn = cmfb_analysis_naive(x, Hk, M, nout)
yf = cmfb_analysis_fast(x, h, M, nout)
mac.add('ExThreeErrFast', sci(abs(yn - yf).max()))
t = "\\begin{tabular}{c|" + "r" * nout + "}\n\\toprule\n & " + " & ".join(f"$m={m}$" for m in range(nout)) + "\\\\\n\\midrule\n"
for k in range(M):
    t += f"$y_{k}[m]$ & " + " & ".join(f"${r(v,3)}$" for v in yf[k]) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_outputs.tex', t)

# ---- one block in detail, m = 5
m0 = 5; start = m0 * M - 2 * M + 1
blk = x[start:start + 2 * M]
z = h * blk
u = mdct_fold(z)
X, st = dct4_fft(u, return_steps=True)
Xd = dct4_direct(u)
mac.add('ExThreeStart', str(start)); mac.add('ExThreeEnd', str(start + 2 * M - 1))
def row(name, arr, f=r, d=4):
    return name + " & " + " & ".join(f"${f(v, d)}$" for v in arr) + "\\\\\n"
t = "\\begin{tabular}{l|" + "c" * 8 + "}\n\\toprule\n$i$ & " + " & ".join(f"${i}$" for i in range(8)) + "\\\\\n\\midrule\n"
t += row(f"$x[{start}+i]$", blk) + row("$h[i]$", h) + row(f"$z_i$", z)
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_block.tex', t)
t = "\\begin{tabular}{l|cccc}\n\\toprule\n$i$ or $k$ & $0$ & $1$ & $2$ & $3$\\\\\n\\midrule\n"
t += row("$u_i$ (folded)", u) + row("$X_k$, direct DCT-IV", Xd) + row("$X_k$, via 2-point FFT", X)
t += row("$s_k$", s, lambda v, d: f"{int(v):+d}") + row("$y_k[5]=2s_kX_k$", 2 * s * X) + row("$y_k[5]$, naive filters", yn[:, m0])
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_fold.tex', t)
mac.add('ExThreeUzero', f"-z_5 - z_6 = -({r(z[5])}) - ({r(z[6])}) = {r(u[0])}")
mac.add('ExThreeUone', f"-z_4 - z_7 = -({r(z[4])}) - ({r(z[7])}) = {r(u[1])}")
mac.add('ExThreeUtwo', f"z_0 - z_3 = {r(z[0])} - ({r(z[3])}) = {r(u[2])}")
mac.add('ExThreeUthree', f"z_1 - z_2 = {r(z[1])} - ({r(z[2])}) = {r(u[3])}")
t = "\\begin{tabular}{l|cc}\n\\toprule\n & $r$ or $k=0$ & $r$ or $k=1$\\\\\n\\midrule\n"
t += row("$v[r]=u_{2r}+j\\,u_{3-2r}$", st['v'], c) + row("$\\tilde v[r]=v[r]\\,e^{-j\\pi r/4}$", st['vt'], c)
t += row("$V[k]=\\mathrm{FFT}_2\\{\\tilde v\\}[k]$", st['V'], c) + row("$C[k]=V[k]\\,e^{-j\\pi(k+1/4)/4}$", st['C'], c)
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_dct4fft.tex', t)
mac.add('ExThreeErrDCTfour', sci(abs(X - Xd).max()))

# ---- perfect reconstruction & role of the phase
xr = cmfb_synthesis_naive(yn, Fk, M, Nx + 2 * M)
d = L - 1
mac.add('ExThreeErrPR', sci(abs(xr[d:d + Nx - 2 * M] - 2 * M * x[:Nx - 2 * M]).max()))
rng = np.random.default_rng(1)
xl = rng.standard_normal(400)
def recon_err(HH, FF, Lf):
    y = cmfb_analysis_naive(xl, HH, M, 110)
    xr = cmfb_synthesis_naive(y, FF, M, 460)
    dd = Lf - 1
    ref = xl[:360]; est = xr[dd:dd + 360]
    g = np.dot(est, ref) / np.dot(ref, ref)
    e = (est - g * ref)[40:-40]
    return g, np.sqrt(np.mean(e ** 2) / np.mean((g * ref[40:-40]) ** 2))
g1, e1 = recon_err(Hk, Fk, L)
H0, F0 = cmfb_filters(h, M, phase=False); g0, e0 = recon_err(H0, F0, L)
nn = np.arange(L)
Hc = np.array([2 * h * np.cos(np.pi / M * (k + .5) * (nn - (L - 1) / 2) + np.pi / 4) for k in range(M)])
Fc = np.array([2 * h * np.cos(np.pi / M * (k + .5) * (nn - (L - 1) / 2) - np.pi / 4) for k in range(M)])
gc, ec = recon_err(Hc, Fc, L)
mac.add('ExThreeGain', r(g1, 4)); mac.add('ExThreeRelErrGood', sci(e1))
mac.add('ExThreeRelErrZero', r(e0, 3)); mac.add('ExThreeRelErrConst', r(ec, 3))

# ---- pseudo-QMF with a longer prototype (L = 8M = 32): approximate cancellation
Lq = 32
best = None
for fc in np.linspace(0.4, 0.8, 161):
    hp = firwin(Lq, fc / M, window=('kaiser', 6.0))   # cutoff fc*pi/M
    w, Hp = freqz(hp, worN=4096)
    idx = w <= np.pi / M
    Hm = np.interp(np.pi / M - w[idx], w, abs(Hp))
    pc = abs(Hp[idx]) ** 2 + Hm ** 2
    dev = np.max(abs(pc / pc[0] - 1))
    if best is None or dev < best[0]: best = (dev, fc, hp)
dev, fcq, hq = best
Hq, Fq = cmfb_filters(hq, M)
_, eq = recon_err(Hq, Fq, Lq)
Hq0, Fq0 = cmfb_filters(hq, M, phase=False); _, eq0 = recon_err(Hq0, Fq0, Lq)
mac.add('ExThreeQMFfc', r(fcq, 3)); mac.add('ExThreeQMFdev', r(dev, 4))
mac.add('ExThreeQMFerr', sci(eq)); mac.add('ExThreeQMFerrZero', r(eq0, 3))
mac.add('ExThreeQMFsnr', r(-20 * np.log10(eq), 1))
np.save('../generated/pqmf_proto.npy', hq)

# ---- general L = 2qM: polyphase with 2M branches, C = 2 S DCT4 F with F in {0, +-1}
def cmat(M, q):
    Lg = 2 * q * M; p = np.arange(2 * M)
    return np.array([2 * np.cos(np.pi / M * (k + .5) * (p - (Lg - 1) / 2) + ((-1) ** k) * np.pi / 4) for k in range(M)])
def dct4mat(M):
    i = np.arange(M); return np.cos(np.pi / M * (i[None, :] + .5) * (i[:, None] + .5))
found = []
for Mv in (4, 8):
    for q in (1, 2, 3):
        C = cmat(Mv, q); Di = np.linalg.inv(dct4mat(Mv)); ok = None
        for sg in itertools.product((1, -1), repeat=Mv):
            F = Di @ (np.array(sg)[:, None] * C) / 2
            if np.allclose(F, F.round(), atol=1e-9) and set(np.unique(F.round())) <= {-1, 0, 1} and np.all(abs(F.round()).sum(axis=1) == 2):
                ok = sg; break
        found.append((Mv, q, ok is not None, ok))
mac.add('ExThreeFactorOK', 'yes' if all(f[2] for f in found) else 'no')
mac.add('ExThreeFactorCases', ", ".join(f"$(M,q)=({a},{b})$" for a, b, _, _ in found))
q = 2; Lg = 2 * q * M
hg = np.sin(np.pi * (np.arange(Lg) + .5) / Lg)
Hg, _ = cmfb_filters(hg, M)
yng = cmfb_analysis_naive(x, Hg, M, nout)
Cg = cmat(M, q)
xpad = np.concatenate([np.zeros(Lg), x, np.zeros(Lg + nout * M)])
v = np.zeros((2 * M, nout))
for m in range(nout):
    for p in range(2 * M):
        for rr in range(q):
            v[p, m] += (-1) ** rr * hg[2 * M * rr + p] * xpad[Lg + m * M - 2 * M * rr - p]
yfg = Cg @ v
mac.add('ExThreeErrGeneralQ', sci(abs(yng - yfg).max()))

# ---- 2D
img = np.load('../generated/test_image.npy')
Yf = cmfb_2d(img, h, M, fast=True)
Yn = cmfb_2d(img, h, M, fast=False)
Rc = cmfb_2d_synth(Yf, h, M)
mac.add('ExThreeTwoErrFast', sci(abs(Yf - Yn).max()))
mac.add('ExThreeTwoErrPR', sci(abs(Rc - (2 * M) ** 2 * np.roll(img, (d, d), axis=(0, 1))).max()))
Yo = Yf / (2 * M)                       # orthonormal scaling: y/sqrt(2M) per dimension
mac.add('ExThreeTwoParseval', sci(abs((Yo ** 2).sum() - (img ** 2).sum()) / (img ** 2).sum()))
en = (Yo ** 2).sum(axis=(2, 3)); pct = 100 * en / en.sum()
rms = np.sqrt((Yo ** 2).mean(axis=(2, 3)))
for (a_, b_) in [(1, 1), (0, 2), (3, 0)]:
    mac.add(f'ExThreePct{a_}{b_}', r(pct[a_, b_], 1))
Gs = [(1.0, 1/16, 5/16, (0, 2)), (1.0, 3/16, 3/16, (1, 1)), (0.7, 3/16, -3/16, (1, 1)), (0.5, 7/16, 1/16, (3, 0))]
etot = sum(A ** 2 / 2 for A, *_ in Gs)
for key in [(1, 1), (0, 2), (3, 0)]:
    mac.add(f'ExThreeIdeal{key[0]}{key[1]}', r(100 * sum(A ** 2 / 2 for A, _, _, kk in Gs if kk == key) / etot, 1))
mac.add('ExThreePctMain', r(pct[1, 1] + pct[0, 2] + pct[3, 0], 1))
t = "\\begin{tabular}{c|cccc}\n\\toprule\n & $k_2=0$ & $k_2=1$ & $k_2=2$ & $k_2=3$\\\\\n\\midrule\n"
for k1 in range(M):
    cells = []
    for k2 in range(M):
        sv = r(pct[k1, k2], 1)
        cells.append(f"$\\mathbf{{{sv}}}$" if pct[k1, k2] > 5 else f"${sv}$")
    t += f"$k_1={k1}$ & " + " & ".join(cells) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex3_rms2d.tex', t)
mac.save()

fig, axs = plt.subplots(4, 4, figsize=(5.6, 5.6))
vmax = abs(Yf).max()
for k1 in range(M):
    for k2 in range(M):
        a = axs[k1, k2]
        a.imshow(Yf[k1, k2], cmap='RdBu', vmin=-vmax, vmax=vmax, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f'$c_{{{k1}{k2}}}$  {pct[k1,k2]:.1f}% energy', fontsize=7)
fig.suptitle('cosine (MDCT) bank: the 16 real subbands ($16\\times16$ each, signed values)', fontsize=8)
fig.tight_layout(); fig.savefig('../figures/ex3_subbands_cos.pdf'); plt.close(fig)

N = img.shape[0]
fig, ax = plt.subplots(figsize=(3.4, 3.2))
S = np.fft.fftshift(abs(np.fft.fft2(img))) / N ** 2
fr = (np.arange(N) - N // 2) / N
ax.imshow(np.log10(S + 1e-3), extent=[fr[0] - .5 / N, fr[-1] + .5 / N, fr[-1] + .5 / N, fr[0] - .5 / N], cmap='magma')
PK = np.argwhere(S > 0.05)
ax.scatter(fr[PK[:, 1]], fr[PK[:, 0]], s=28, facecolors='none', edgecolors='yellow', lw=1)
for b in np.arange(-4, 5) / 8:
    ax.axhline(b, color='c', lw=.5); ax.axvline(b, color='c', lw=.5)
for k1 in range(M):
    for k2 in range(M):
        for s1 in (1, -1):
            for s2 in (1, -1):
                ax.text(s2 * (k2 + .5) / 8, s1 * (k1 + .5) / 8, f'{k1}{k2}', color='w', fontsize=5.5, ha='center', va='center')
ax.set_xlim(-.5, .5); ax.set_ylim(.5, -.5)
ax.set_xlabel('$f_2$'); ax.set_ylabel('$f_1$'); ax.set_title('cosine bank tiling: $(k_1,k_2)$ owns 4 tiles', fontsize=8)
fig.tight_layout(); fig.savefig('../figures/ex3_cos_tiling.pdf'); plt.close(fig)
print('ex3 done', abs(yn-yf).max(), e1, e0, ec, 'qmf', fcq, dev, eq, eq0, found, abs(yng-yfg).max())
print(np.round(pct,1))

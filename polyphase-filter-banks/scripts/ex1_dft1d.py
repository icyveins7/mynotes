"""Section 1 worked example: 4-channel polyphase DFT filter bank (1D)."""
import numpy as np
from fb import *
from texout import *

M, L = 4, 12
R = L // M
h = windowed_sinc(M, L)
E = polyphase_components(h, M)
mac = Macros('ex1')

# ---- prototype table and polyphase matrix
save('ex1_proto.tex', "\\begin{tabular}{c|" + "c" * 6 + "}\n\\toprule\n"
     + "$n$ & " + " & ".join(f"${n}$" for n in range(6)) + "\\\\\n"
     + "$h[n]$ & " + " & ".join(f"${r(v)}$" for v in h[:6]) + "\\\\\n\\midrule\n"
     + "$n$ & " + " & ".join(f"${n}$" for n in range(6, 12)) + "\\\\\n"
     + "$h[n]$ & " + " & ".join(f"${r(v)}$" for v in h[6:]) + "\\\\\n\\bottomrule\n\\end{tabular}\n")
t = "\\begin{tabular}{c|ccc}\n\\toprule\n & $r=0$ & $r=1$ & $r=2$\\\\\n\\midrule\n"
for p in range(M):
    t += f"$e_{p}[r]=h[4r+{p}]$ & " + " & ".join(f"${r(E[p, q])}$" for q in range(R)) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_polymat.tex', t)
mac.add('ExOneSumH', r(h.sum(), 4))

def Hf(w):
    n = np.arange(L); return np.sum(h * np.exp(-1j * w * n))
mac.add('ExOneHmagPiSixteen', r(abs(Hf(np.pi / 16)), 4))
mac.add('ExOneHmagPiQuarter', r(abs(Hf(np.pi / 4)), 4))
mac.add('ExOneHmagPiHalf', r(abs(Hf(np.pi / 2)), 4))
mac.add('ExOneHdBPiHalf', r(20 * np.log10(abs(Hf(np.pi / 2))), 1))
mac.add('ExOneHmagSevenPiSixteen', r(abs(Hf(7 * np.pi / 16)), 4))

# ---- input
Nx = 32; nout = 8
n = np.arange(Nx)
f2 = 3 / 4 + 1 / 32
x = np.exp(2j * np.pi * n / 4) + 0.5 * np.exp(2j * np.pi * f2 * n)

y_naive = dft_bank_naive_modin(x, h, M, nout)
y_filt = dft_bank_naive_modfilt(x, h, M, nout)
y_fast, u, xp = dft_bank_polyphase(x, h, M, nout, use_fft=True)
y_dft, _, _ = dft_bank_polyphase(x, h, M, nout, use_fft=False)
mac.add('ExOneErrModFilt', sci(abs(y_naive - y_filt).max()))
mac.add('ExOneErrFast', sci(abs(y_naive - y_fast).max()))
mac.add('ExOneErrDFT', sci(abs(y_naive - y_dft).max()))

# oversampled D = 2: phase factor exp(j 2 pi k m D / M)
D = 2
nout2 = 2 * nout
yin_D = np.zeros((M, nout2), complex)
for k in range(M):
    v = x * np.exp(-2j * np.pi * k * n / M)
    w = np.concatenate([np.convolve(v, h), np.zeros(nout2 * D)])
    yin_D[k] = w[::D][:nout2]
yfl_D = dft_bank_naive_modfilt(x, h, M, nout2, D=D)
mm = np.arange(nout2)[None, :]; kk = np.arange(M)[:, None]
mac.add('ExOneErrPhaseD', sci(abs(yfl_D - np.exp(2j * np.pi * kk * mm * D / M) * yin_D).max()))
mac.add('ExOneDiffNoPhaseD', r(abs(yfl_D - yin_D).max(), 3))

# ---- commutator table, m = 0..4
t = "\\begin{tabular}{c|" + "c" * 5 + "}\n\\toprule\n & " + " & ".join(f"$m={m}$" for m in range(5)) + "\\\\\n\\midrule\n"
for p in range(M):
    t += f"$x_{p}[m]=x[4m-{p}]$ & " + " & ".join(
        (f"$x[{4*m-p}]$" if 4 * m - p >= 0 else "$0$") for m in range(5)) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_commutator.tex', t)

# ---- input samples table (first 12)
t = "\\begin{tabular}{c|l}\n\\toprule\n$n$ & $x[n]$\\\\\n\\midrule\n"
for i in range(12):
    t += f"${i}$ & ${c(x[i])}$\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_input.tex', t)

# ---- branch outputs u_p[m] at m = 4
m0 = 4
t = "\\begin{tabular}{c|l}\n\\toprule\n$p$ & $u_p[4]$\\\\\n\\midrule\n"
for p in range(M):
    t += f"${p}$ & ${c(u[p, m0])}$\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_branch_m4.tex', t)
mac.add('ExOneUzeroTerms', " + ".join(f"({r(E[0, q])})({c(x[16 - 4 * q])})" for q in range(R)))
mac.add('ExOneUzero', c(u[0, m0]))
for p in range(M):
    mac.add(f'ExOneU{p}', c(u[p, m0]))

# ---- output tables
t = "\\begin{tabular}{c|llll}\n\\toprule\n$m$ & $y_0[m]$ & $y_1[m]$ & $y_2[m]$ & $y_3[m]$\\\\\n\\midrule\n"
for m in range(nout):
    t += f"${m}$ & " + " & ".join(f"${c(y_fast[k, m], 3)}$" for k in range(M)) + "\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_outputs.tex', t)
t = "\\begin{tabular}{c|ll}\n\\toprule\n$k$ & naive (shift, filter, discard) & polyphase $+$ IFFT\\\\\n\\midrule\n"
for k in range(M):
    t += f"${k}$ & ${c(y_naive[k, m0], 6)}$ & ${c(y_fast[k, m0], 6)}$\\\\\n"
t += "\\bottomrule\n\\end{tabular}\n"
save('ex1_compare_m4.tex', t)

H32 = Hf(2 * np.pi / 32)
mac.add('ExOneHthree', c(H32, 4))
mac.add('ExOneHthreeMag', r(abs(H32), 4))
pred = 0.5 * H32 * np.exp(1j * np.pi * np.arange(nout) / 4)
mac.add('ExOneErrPredThree', sci(abs(y_fast[3, 3:] - pred[3:]).max()))
mac.add('ExOneYthreeMfive', c(y_fast[3, 5], 4))
mac.add('ExOnePredThreeMfive', c(pred[5], 4))
mac.add('ExOneYoneMfive', c(y_fast[1, 5], 4))
mac.add('ExOneMaxLeak', r(max(abs(y_fast[0, 3:]).max(), abs(y_fast[2, 3:]).max()), 4))

# ---- complexity
def costs(M, L):
    return M * (L + 1), M + L, L / M + M, L / M + 0.5 * np.log2(M)
def fmt(v):
    s = f"{v:,.1f}" if abs(v - round(v)) > 1e-9 else f"{v:,.0f}"
    return s.replace(',', '{,}')
for tag, (Mv, Lv) in {'A': (4, 12), 'B': (64, 1024), 'C': (1024, 16384)}.items():
    a, b, cc, d = costs(Mv, Lv)
    mac.add(f'CostNaive{tag}', fmt(a)); mac.add(f'CostSmart{tag}', fmt(b))
    mac.add(f'CostPolyDFT{tag}', fmt(cc)); mac.add(f'CostPolyFFT{tag}', fmt(d))
    mac.add(f'CostRatio{tag}', fmt(round(a / d)))
# ---- synthesis bank & the critically sampled PR obstruction
def dft_synth(y, g, M):
    """xhat[n] = sum_k sum_m y_k[m] g[n - mM] exp(+j 2 pi k n / M)"""
    K, Nm = y.shape; Lg = len(g); Nn = Nm * M + Lg
    xh = np.zeros(Nn, complex); nn = np.arange(Nn)
    for k in range(M):
        up = np.zeros(Nn, complex); up[:Nm * M:M] = y[k]
        xh += np.convolve(up, g)[:Nn] * np.exp(2j * np.pi * k * nn / M)
    return xh
rng = np.random.default_rng(3)
xs = rng.standard_normal(64) + 1j * rng.standard_normal(64)
hr = np.ones(M); gr = np.r_[0, np.ones(M)]            # rect analysis on 0..M-1, rect synthesis on 1..M
yr = dft_bank_naive_modin(xs, hr, M, 16)
xh = dft_synth(yr, gr, M)
mac.add('ExOneRectPR', sci(abs(xh[M:M + 60] - M * xs[:60]).max()))
yh = dft_bank_naive_modin(xs, h, M, 16)
xh2 = dft_synth(yh, h, M)
best = 1e9
for dd in range(0, 24):                  # best delay and best complex gain: still far from PR
    ref = xs[4:44]; est = xh2[dd + 4:dd + 44]
    gfit = np.vdot(ref, est) / np.vdot(ref, ref)
    best = min(best, np.linalg.norm(est - gfit * ref) / np.linalg.norm(gfit * ref))
mac.add('ExOneHammingPRerr', r(best, 3))
mac.save()
np.savez('../generated/ex1_data.npz', h=h, x=x, y=y_fast)
print('ex1 done: err fast', abs(y_naive - y_fast).max(), 'leak', abs(y_fast[0,3:]).max(), abs(y_fast[2,3:]).max())
print('y1 steady', np.round(y_fast[1,3:],4))
print('H(pi/2) dB', 20*np.log10(abs(Hf(np.pi/2))))

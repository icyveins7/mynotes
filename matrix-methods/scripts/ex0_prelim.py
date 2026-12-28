#!/usr/bin/env python3
"""Preliminary-reading numbers: 3x3 triangular solve, SPD diagnostics, flop counts."""
import numpy as np
from mm import (
    forward_sub, backward_sub, flop_forward, flop_cholesky, flop_lu,
    cholesky_unblocked, D2_matrix, whittaker_matrix,
)
from texout import Macros, save, mat_tex, vec_tex, r, ir, sci

mac = Macros('ex0')

# ---- 3x3 triangular worked example: A = L U, then Ly = b and Ux = y
L = np.array([[1.0, 0.0, 0.0],
              [2.0, 1.0, 0.0],
              [3.0, 2.0, 1.0]])
U = np.array([[1.0, 2.0, 3.0],
              [0.0, 1.0, 2.0],
              [0.0, 0.0, 1.0]])
A = L @ U
x_true = np.array([1.0, 1.0, 1.0])
b = A @ x_true
y = forward_sub(L, b)
x = backward_sub(U, y)
assert np.array_equal(A, L @ U)
assert np.array_equal(y, [6.0, 3.0, 1.0])
assert np.array_equal(x, x_true)
assert np.array_equal(A @ x, b)

save('ex0_L.tex', mat_tex(L) + '\n')
save('ex0_U.tex', mat_tex(U) + '\n')
save('ex0_A.tex', mat_tex(A) + '\n')
save('ex0_b.tex', vec_tex(b) + '\n')
save('ex0_y.tex', vec_tex(y) + '\n')
save('ex0_x.tex', vec_tex(x) + '\n')

for i in range(3):
    mac.add(f'PrelimL{i+1}{i+1}', ir(L[i, i]))
    mac.add(f'PrelimU{i+1}{i+1}', ir(U[i, i]))
    mac.add(f'PrelimB{i+1}', ir(b[i]))
    mac.add(f'PrelimY{i+1}', ir(y[i]))
    mac.add(f'PrelimX{i+1}', ir(x[i]))
    mac.add(f'PrelimA{i+1}1', ir(A[i, 0]))
    mac.add(f'PrelimA{i+1}2', ir(A[i, 1]))
    mac.add(f'PrelimA{i+1}3', ir(A[i, 2]))
mac.add('PrelimLTwentyOne', ir(L[1, 0]))
mac.add('PrelimLThirtyOne', ir(L[2, 0]))
mac.add('PrelimLThirtyTwo', ir(L[2, 1]))
mac.add('PrelimUTwelve', ir(U[0, 1]))
mac.add('PrelimUThirteen', ir(U[0, 2]))
mac.add('PrelimUTwentyThree', ir(U[1, 2]))

# forward-substitution arithmetic traces
mac.add('PrelimFwdYone', ir(b[0] / L[0, 0]))
mac.add('PrelimFwdYtwoNum', ir(b[1] - L[1, 0] * y[0]))
mac.add('PrelimFwdYthreeNum', ir(b[2] - L[2, 0] * y[0] - L[2, 1] * y[1]))
# backward substitution against the upper-triangular factor U
mac.add('PrelimBwdXthree', ir(y[2] / U[2, 2]))
mac.add('PrelimBwdXtwoNum', ir(y[1] - U[1, 2] * x[2]))
mac.add('PrelimBwdXoneNum', ir(y[0] - U[0, 1] * x[1] - U[0, 2] * x[2]))
# verification A x = b
for i in range(3):
    mac.add(f'PrelimAx{i+1}', ir((A @ x)[i]))

# ---- SPD diagnostics on a 2x2 used in the contour figure
Aspd = np.array([[2.0, 0.4], [0.4, 1.0]])
Aindef = np.array([[1.0, 1.6], [1.6, 1.0]])
ev_spd = np.linalg.eigvalsh(Aspd)
ev_indef = np.linalg.eigvalsh(Aindef)
mac.add('SpdEigOne', r(ev_spd[0], 3))
mac.add('SpdEigTwo', r(ev_spd[1], 3))
mac.add('IndefEigOne', r(ev_indef[0], 3))
mac.add('IndefEigTwo', r(ev_indef[1], 3))
mac.add('SpdDet', r(np.linalg.det(Aspd), 2))
mac.add('IndefDet', r(np.linalg.det(Aindef), 2))
mac.add('SpdA Eleven', r(Aspd[0, 0], 1))
mac.add('SpdA Twelve', r(Aspd[0, 1], 1))
mac.add('SpdA Twentytwo', r(Aspd[1, 1], 1))
save('ex0_Aspd.tex', mat_tex(Aspd, d=1, integer=False) + '\n')
save('ex0_Aindef.tex', mat_tex(Aindef, d=1, integer=False) + '\n')

# quadratic form samples
# f(x) = x^T A x at a few points
pts = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
for k, (u, v) in enumerate(pts, start=1):
    xs = np.array([u, v])
    mac.add(f'SpdQuad{k}', r(xs @ Aspd @ xs, 2))
    mac.add(f'IndefQuad{k}', r(xs @ Aindef @ xs, 2))

# ---- Gram / Whittaker SPD illustration, N=4, lam=1
N = 4
K = D2_matrix(N).T @ D2_matrix(N)
Aw = whittaker_matrix(N, 1.0)
save('ex0_K4.tex', mat_tex(K) + '\n')
save('ex0_W4.tex', mat_tex(Aw) + '\n')
mac.add('WhittakerN', '4')
mac.add('WhittakerLam', '1')
Lw = cholesky_unblocked(Aw)
mac.add('WhittakerLogdet', r(2.0 * np.sum(np.log(np.diag(Lw))), 4))

# ---- flop counts quoted in the text
for n, tag in [(3, 'Three'), (4, 'Four'), (10, 'Ten'), (100, 'Hundred'), (1000, 'Thousand')]:
    mac.add(f'FlopFwd{tag}', str(flop_forward(n)))
    mac.add(f'FlopChol{tag}', str(flop_cholesky(n)))
    mac.add(f'FlopLuLead{tag}', ir(flop_lu(n)) if n >= 10 else r(flop_lu(n), 1))
mac.add('FlopCholHundredExact', str(flop_cholesky(100)))
# ratio of leading terms
mac.add('FlopCholVsLu', r(0.5, 1))  # (1/3) / (2/3) = 1/2

# leading principal minors of the 3x3 A
minors = [np.linalg.det(A[:k, :k]) for k in range(1, 4)]
for k, m in enumerate(minors, start=1):
    mac.add(f'PrelimMinor{k}', ir(m))

mac.save()
print('prelim numbers written')
print('A3=\n', A)
print('b=', b, 'y=', y, 'x=', x)
print('SPD eigs', ev_spd, 'indef eigs', ev_indef)
print('flop chol 100', flop_cholesky(100), 'fwd 100', flop_forward(100))

#!/usr/bin/env python3
"""Banded Cholesky example: a small pentadiagonal SPD matrix with an integer factor."""
import numpy as np
from mm import (
    cholesky_banded, cholesky_unblocked, forward_sub, backward_sub,
    forward_sub_banded, backward_sub_banded, pack_lower_band, unpack_lower_band,
    flop_forward_banded, whittaker_matrix,
)
from texout import Macros, save, mat_tex, vec_tex, r, ir, sci

mac = Macros('ex2')

# Integer lower-triangular factor of half-bandwidth 2
L_true = np.array([
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 2.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 2.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 1.0, 2.0],
])
A = L_true @ L_true.T
# confirm pentadiagonal
for i in range(6):
    for j in range(6):
        if abs(i - j) > 2:
            assert A[i, j] == 0.0

L = cholesky_banded(A, p=2)
Ld = cholesky_unblocked(A)
assert np.allclose(L, L_true)
assert np.max(np.abs(L - Ld)) < 1e-14

x_true = np.array([1.0, -1.0, 2.0, 0.0, 1.0, -2.0])
b = A @ x_true
y = forward_sub_banded(L, b, p=2)
x = backward_sub_banded(L, y, p=2)
assert np.allclose(x, x_true)
assert np.allclose(y, forward_sub(L, b))
assert np.allclose(x, backward_sub(L.T, y))
assert np.array_equal(A @ x, b)

save('ex2_A.tex', mat_tex(A) + '\n')
save('ex2_L.tex', mat_tex(L) + '\n')
save('ex2_b.tex', vec_tex(b) + '\n')
save('ex2_x.tex', vec_tex(x) + '\n')
save('ex2_y.tex', vec_tex(y) + '\n')

for i in range(6):
    for j in range(6):
        mac.add(f'ExTwoA{i+1}{j+1}', ir(A[i, j]))
        mac.add(f'ExTwoL{i+1}{j+1}', ir(L[i, j]))
    mac.add(f'ExTwoB{i+1}', ir(b[i]))
    mac.add(f'ExTwoY{i+1}', ir(y[i]))
    mac.add(f'ExTwoX{i+1}', ir(x[i]))

# banded forward substitution traces, p=2
# y_i = (b_i - sum_{k=max(1,i-p)}^{i-1} L_ik y_k) / L_ii
fwd_num = []
for i in range(6):
    k0 = max(0, i - 2)
    num = b[i] - np.dot(L[i, k0:i], y[k0:i])
    fwd_num.append(num)
    mac.add(f'ExTwoFwdNum{i+1}', ir(num))
    mac.add(f'ExTwoFwdK0{i+1}', str(k0 + 1))  # 1-based start of the truncated sum
# backward traces
bwd_num = []
for i in range(5, -1, -1):
    k1 = min(6, i + 2 + 1)
    num = y[i] - np.dot(L[i + 1:k1, i], x[i + 1:k1])
    bwd_num.append((i, num))
    mac.add(f'ExTwoBwdNum{i+1}', ir(num))
    mac.add(f'ExTwoBwdK1{i+1}', str(k1))  # 1-based last index of the truncated sum
Ax = A @ x
for i in range(6):
    mac.add(f'ExTwoAx{i+1}', ir(Ax[i]))
mac.add('ExTwoSolveResid', '0' if np.max(np.abs(Ax - b)) == 0 else sci(np.max(np.abs(Ax - b)), 1))

# first few banded recurrences, written out
mac.add('ExTwoL11', ir(L[0, 0]))
mac.add('ExTwoL21', ir(L[1, 0]))
mac.add('ExTwoL22arg', ir(A[1, 1] - L[1, 0] ** 2))
mac.add('ExTwoL22', ir(L[1, 1]))
mac.add('ExTwoL31', ir(L[2, 0]))
mac.add('ExTwoL32num', ir(A[2, 1] - L[2, 0] * L[1, 0]))
mac.add('ExTwoL32', ir(L[2, 1]))
mac.add('ExTwoL33arg', ir(A[2, 2] - L[2, 0] ** 2 - L[2, 1] ** 2))
mac.add('ExTwoL33', ir(L[2, 2]))

# Whittaker pentadiagonal connection, N=6, lam=1
N = 6
Aw = whittaker_matrix(N, 1.0)
Lw = cholesky_banded(Aw, p=2)
save('ex2_W6.tex', mat_tex(Aw, d=0, integer=True) + '\n')
save('ex2_LW6.tex', mat_tex(Lw, d=4, integer=False) + '\n')
mac.add('ExTwoWhitN', '6')
mac.add('ExTwoWhitLam', '1')
mac.add('ExTwoWhitFill', ir(np.max(np.abs(np.tril(Lw, -3)))))
# interior stencil of K = D2^T D2 is [1,-4,6,-4,1]; A = I+K has interior diagonal 7
mac.add('ExTwoWhitDiag', ir(Aw[2, 2]))
mac.add('ExTwoWhitOffOne', ir(Aw[2, 3]))
mac.add('ExTwoWhitOffTwo', ir(Aw[2, 4]))

# flop estimate: pentadiagonal, ~9 flops per column
mac.add('ExTwoBandP', '2')
mac.add('ExTwoN', '6')
mac.add('ExTwoDenseFlops', str(6 * 7 * 13 // 6))
# rough banded: for each of n columns, O(p^2) work
mac.add('ExTwoBandFlopsOrder', 'O(n p^2)')
mac.add('ExTwoBandSolveFlops', str(flop_forward_banded(6, 2)))
mac.add('ExTwoBandSolveFlopsTotal', str(2 * flop_forward_banded(6, 2)))
mac.add('ExTwoTwoNp', str(2 * 6 * 2))
mac.add('ExTwoFourNp', str(4 * 6 * 2))

# packed lower-band storage of L, map (i,j) -> (i-j, j)
Lb = pack_lower_band(L, p=2)
assert np.allclose(unpack_lower_band(Lb), L + np.tril(L, -1).T)
save('ex2_Lband.tex', mat_tex(Lb) + '\n')
for d in range(3):
    for j in range(6):
        mac.add(f'ExTwoLband{d+1}{j+1}', ir(Lb[d, j]))

# dense vs banded agreement on Whittaker N=6
agree = float(np.max(np.abs(Lw - cholesky_unblocked(Aw))))
mac.add('ExTwoWhitAgree', '0' if agree == 0.0 else sci(agree, 1))

mac.save()
print('banded example written')
print('A=\n', A)
print('L=\n', L)
print('b=', b, 'y=', y, 'x=', x)
print('packed L=\n', pack_lower_band(L, p=2))
print('banded solve flops per sweep', flop_forward_banded(6, 2))
print('Whittaker A=\n', Aw)
print('Whittaker L=\n', Lw)

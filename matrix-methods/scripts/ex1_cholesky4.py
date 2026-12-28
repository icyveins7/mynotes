#!/usr/bin/env python3
"""Worked 4x4 Cholesky example with an integer factor, plus every arithmetic step."""
import numpy as np
from mm import cholesky_unblocked, forward_sub, backward_sub, logdet_from_chol, flop_cholesky
from texout import Macros, save, mat_tex, vec_tex, r, ir

mac = Macros('ex1')

L_true = np.array([[2.0, 0.0, 0.0, 0.0],
                   [1.0, 2.0, 0.0, 0.0],
                   [1.0, 1.0, 2.0, 0.0],
                   [1.0, 1.0, 1.0, 2.0]])
A = L_true @ L_true.T
x_true = np.array([1.0, 1.0, 1.0, 1.0])
b = A @ x_true
L = cholesky_unblocked(A)
assert np.array_equal(L, L_true)
assert np.array_equal(A, np.array([[4, 2, 2, 2],
                                   [2, 5, 3, 3],
                                   [2, 3, 6, 4],
                                   [2, 3, 4, 7]], dtype=float))
assert np.array_equal(b, [10.0, 13.0, 15.0, 16.0])

y = forward_sub(L, b)
x = backward_sub(L.T, y)
assert np.allclose(x, x_true)

save('ex1_A.tex', mat_tex(A) + '\n')
save('ex1_L.tex', mat_tex(L) + '\n')
save('ex1_LT.tex', mat_tex(L.T) + '\n')
save('ex1_b.tex', vec_tex(b) + '\n')
save('ex1_y.tex', vec_tex(y) + '\n')
save('ex1_x.tex', vec_tex(x) + '\n')

# every entry of A and L
for i in range(4):
    for j in range(4):
        mac.add(f'ExOneA{i+1}{j+1}', ir(A[i, j]))
        mac.add(f'ExOneL{i+1}{j+1}', ir(L[i, j]))
    mac.add(f'ExOneB{i+1}', ir(b[i]))
    mac.add(f'ExOneY{i+1}', ir(y[i]))
    mac.add(f'ExOneX{i+1}', ir(x[i]))
    mac.add(f'ExOneXtrue{i+1}', ir(x_true[i]))

# column-by-column arithmetic, written out
# j=1
mac.add('ExOneStepL11sq', ir(A[0, 0]))
mac.add('ExOneStepL11', ir(L[0, 0]))
# j=2
mac.add('ExOneStepL22arg', ir(A[1, 1] - L[1, 0] ** 2))
mac.add('ExOneStepL22', ir(L[1, 1]))
mac.add('ExOneStepL32num', ir(A[2, 1] - L[2, 0] * L[1, 0]))
mac.add('ExOneStepL42num', ir(A[3, 1] - L[3, 0] * L[1, 0]))
# j=3
mac.add('ExOneStepL33arg', ir(A[2, 2] - L[2, 0] ** 2 - L[2, 1] ** 2))
mac.add('ExOneStepL33', ir(L[2, 2]))
mac.add('ExOneStepL43num', ir(A[3, 2] - L[3, 0] * L[2, 0] - L[3, 1] * L[2, 1]))
# j=4
mac.add('ExOneStepL44arg', ir(A[3, 3] - L[3, 0] ** 2 - L[3, 1] ** 2 - L[3, 2] ** 2))
mac.add('ExOneStepL44', ir(L[3, 3]))

# reconstruction checks A_ij = sum_k L_ik L_jk
recon = L @ L.T
for i in range(4):
    for j in range(i + 1):
        mac.add(f'ExOneRecon{i+1}{j+1}', ir(recon[i, j]))

# forward substitution traces
mac.add('ExOneFwdY1', ir(y[0]))
mac.add('ExOneFwdY2num', ir(b[1] - L[1, 0] * y[0]))
mac.add('ExOneFwdY3num', ir(b[2] - L[2, 0] * y[0] - L[2, 1] * y[1]))
mac.add('ExOneFwdY4num', ir(b[3] - L[3, 0] * y[0] - L[3, 1] * y[1] - L[3, 2] * y[2]))
# backward traces
mac.add('ExOneBwdX4', ir(x[3]))
mac.add('ExOneBwdX3num', ir(y[2] - L[3, 2] * x[3]))
mac.add('ExOneBwdX2num', ir(y[1] - L[2, 1] * x[2] - L[3, 1] * x[3]))
mac.add('ExOneBwdX1num', ir(y[0] - L[1, 0] * x[1] - L[2, 0] * x[2] - L[3, 0] * x[3]))

# A x verification
Ax = A @ x
for i in range(4):
    mac.add(f'ExOneAx{i+1}', ir(Ax[i]))

mac.add('ExOneLogdet', r(logdet_from_chol(L), 4))
mac.add('ExOneDet', ir(np.linalg.det(A)))
mac.add('ExOneFlops', str(flop_cholesky(4)))
mac.add('ExOneResid', sci(np.max(np.abs(Ax - b)), 1) if np.max(np.abs(Ax - b)) else '0')

# leading principal minors
for k in range(1, 5):
    mac.add(f'ExOneMinor{k}', ir(np.linalg.det(A[:k, :k])))

# eigenvalues
ev = np.linalg.eigvalsh(A)
for i, lam in enumerate(ev, start=1):
    mac.add(f'ExOneEig{i}', r(lam, 4))

mac.save()
print('4x4 example written')
print('A=\n', A)
print('L=\n', L)
print('b=', b, 'y=', y, 'x=', x)
print('det A', np.linalg.det(A), 'eigs', ev)

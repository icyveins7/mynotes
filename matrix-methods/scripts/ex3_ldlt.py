#!/usr/bin/env python3
"""Worked LDL^T examples, flop counts, float32 residuals, and an optional C timing."""
import os
import platform
import subprocess
import numpy as np
from mm import (
    cholesky_unblocked, cholesky_banded, ldlt_unblocked, ldlt_banded,
    ldlt_pentadiagonal, ldlt_solve, chol_from_ldlt, logdet_from_ldlt,
    forward_sub_unit, backward_sub_unit, forward_sub_unit_banded,
    backward_sub_unit_banded, flop_cholesky, flop_cholesky_ops, flop_ldlt,
    flop_ldlt_solve, flop_chol_solve, flop_ldlt_banded, flop_chol_banded,
    flop_ldlt_banded_column, flop_chol_banded_column, flop_ldlt_unit_banded_sweep,
    pentadiagonal_from_dense, pack_lower_band, half_bandwidth, whittaker_matrix,
)
from texout import Macros, save, mat_tex, vec_tex, r, ir, sci

mac = Macros('ex3')
here = os.path.dirname(os.path.abspath(__file__))


def add_mat(prefix, M, integer=True):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            mac.add(f'{prefix}{i+1}{j+1}', ir(M[i, j]) if integer else r(M[i, j], 4))


def add_vec(prefix, v, integer=True):
    for i, x in enumerate(v, start=1):
        mac.add(f'{prefix}{i}', ir(x) if integer else r(x, 4))


def fmt_num(v):
    v = float(v)
    if abs(v - round(v)) < 1e-12:
        return ir(v)
    return r(v, 4)


# ---------------------------------------------------------------------------
# 4x4 dense example: unit L, D not the identity, integer A
# ---------------------------------------------------------------------------
L_true = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0],
    [2.0, 1.0, 1.0, 0.0],
    [1.0, 1.0, 2.0, 1.0],
])
d_true = np.array([2.0, 3.0, 1.0, 4.0])
A = L_true @ np.diag(d_true) @ L_true.T
L, d = ldlt_unblocked(A)
assert np.allclose(L, L_true)
assert np.allclose(d, d_true)
assert np.allclose(L @ np.diag(d) @ L.T, A)
Lchol = cholesky_unblocked(A)
assert np.allclose(chol_from_ldlt(L, d), Lchol)

x_true = np.array([1.0, -1.0, 2.0, 0.0])
b = A @ x_true
x, _, _, y, z = ldlt_solve(A, b)
assert np.allclose(x, x_true)
assert np.array_equal(A @ np.round(x), b)

save('ex3_A.tex', mat_tex(A) + '\n')
save('ex3_L.tex', mat_tex(L) + '\n')
save('ex3_LT.tex', mat_tex(L.T) + '\n')
save('ex3_D.tex', mat_tex(np.diag(d)) + '\n')
save('ex3_b.tex', vec_tex(b) + '\n')
save('ex3_y.tex', vec_tex(y) + '\n')
save('ex3_z.tex', vec_tex(z) + '\n')
save('ex3_x.tex', vec_tex(x) + '\n')
save('ex3_Lchol.tex', mat_tex(Lchol, d=4, integer=False) + '\n')

add_mat('ExThreeA', A)
add_mat('ExThreeL', L)
add_vec('ExThreeD', d)
add_vec('ExThreeB', b)
add_vec('ExThreeY', y)
add_vec('ExThreeZ', z)
add_vec('ExThreeX', x)
mac.add('ExThreeDet', ir(np.prod(d)))
mac.add('ExThreeLogdet', r(logdet_from_ldlt(d), 4))
ev = np.linalg.eigvalsh(A)
for i, lam in enumerate(ev, start=1):
    mac.add(f'ExThreeEig{i}', r(lam, 4))
for k in range(1, 5):
    mac.add(f'ExThreeMinor{k}', ir(np.linalg.det(A[:k, :k])))

# column-by-column traces, with the v_k = L_jk D_k products
# column 1
mac.add('ExThreeD1', ir(A[0, 0]))
mac.add('ExThreeL21', ir(A[1, 0] / d[0]))
mac.add('ExThreeL31', ir(A[2, 0] / d[0]))
mac.add('ExThreeL41', ir(A[3, 0] / d[0]))
# column 2
v21 = L[1, 0] * d[0]
mac.add('ExThreeVTwentyOne', ir(v21))
mac.add('ExThreeD2', ir(A[1, 1] - L[1, 0] * v21))
mac.add('ExThreeL32num', ir(A[2, 1] - L[2, 0] * v21))
mac.add('ExThreeL42num', ir(A[3, 1] - L[3, 0] * v21))
# column 3
v31 = L[2, 0] * d[0]
v32 = L[2, 1] * d[1]
mac.add('ExThreeVThirtyOne', ir(v31))
mac.add('ExThreeVThirtyTwo', ir(v32))
mac.add('ExThreeD3', ir(A[2, 2] - L[2, 0] * v31 - L[2, 1] * v32))
mac.add('ExThreeL43num', ir(A[3, 2] - L[3, 0] * v31 - L[3, 1] * v32))
# column 4
v41 = L[3, 0] * d[0]
v42 = L[3, 1] * d[1]
v43 = L[3, 2] * d[2]
mac.add('ExThreeVFortyOne', ir(v41))
mac.add('ExThreeVFortyTwo', ir(v42))
mac.add('ExThreeVFortyThree', ir(v43))
mac.add('ExThreeD4', ir(A[3, 3] - L[3, 0] * v41 - L[3, 1] * v42 - L[3, 2] * v43))

# reconstruction (L D L^T)_ij
recon = L @ np.diag(d) @ L.T
for i in range(4):
    for j in range(i + 1):
        mac.add(f'ExThreeRecon{i+1}{j+1}', ir(recon[i, j]))

# three-step solve traces
mac.add('ExThreeFwdY1', ir(b[0]))
mac.add('ExThreeFwdY2', ir(b[1] - L[1, 0] * y[0]))
mac.add('ExThreeFwdY3', ir(b[2] - L[2, 0] * y[0] - L[2, 1] * y[1]))
mac.add('ExThreeFwdY4', ir(b[3] - L[3, 0] * y[0] - L[3, 1] * y[1] - L[3, 2] * y[2]))
for i in range(4):
    mac.add(f'ExThreeInvD{i+1}', r(1.0 / d[i], 4) if abs(1.0 / d[i] - round(1.0 / d[i])) > 1e-12 else ir(1.0 / d[i]))
    mac.add(f'ExThreeDivZ{i+1}', ir(y[i] / d[i]) if abs(y[i] / d[i] - round(y[i] / d[i])) < 1e-12 else r(y[i] / d[i], 4))
mac.add('ExThreeBwdX4', ir(z[3]))
mac.add('ExThreeBwdX3', ir(z[2] - L[3, 2] * x[3]))
mac.add('ExThreeBwdX2', ir(z[1] - L[2, 1] * x[2] - L[3, 1] * x[3]))
mac.add('ExThreeBwdX1', ir(z[0] - L[1, 0] * x[1] - L[2, 0] * x[2] - L[3, 0] * x[3]))
Ax = A @ x
add_vec('ExThreeAx', Ax)
mac.add('ExThreeResid', '0' if np.max(np.abs(Ax - b)) == 0 else sci(np.max(np.abs(Ax - b)), 1))

# Cholesky bridge on this matrix
for i in range(4):
    mac.add(f'ExThreeSqrtD{i+1}', r(np.sqrt(d[i]), 4))
    mac.add(f'ExThreeLchol{i+1}{i+1}', r(Lchol[i, i], 4))

# ---------------------------------------------------------------------------
# 6x6 pentadiagonal example
# ---------------------------------------------------------------------------
n6 = 6
Lp_true = np.eye(n6)
for i in range(n6 - 1):
    Lp_true[i + 1, i] = 1.0
for i in range(n6 - 2):
    Lp_true[i + 2, i] = 1.0
dp_true = np.array([4.0, 2.0, 3.0, 2.0, 4.0, 1.0])
Ap = Lp_true @ np.diag(dp_true) @ Lp_true.T
assert half_bandwidth(Ap) == 2
Lp, dp = ldlt_banded(Ap, p=2)
assert np.allclose(Lp, Lp_true)
assert np.allclose(dp, dp_true)
diag, off1, off2 = pentadiagonal_from_dense(Ap)
d_u, e1, e2 = ldlt_pentadiagonal(diag, off1, off2)
assert np.allclose(d_u, dp)
assert np.allclose(e1, [Lp[i + 1, i] for i in range(n6 - 1)])
assert np.allclose(e2, [Lp[i + 2, i] for i in range(n6 - 2)])

xp_true = np.array([1.0, 0.0, -1.0, 2.0, 1.0, -2.0])
bp = Ap @ xp_true
yp = forward_sub_unit_banded(Lp, bp, p=2)
zp = yp / dp
xp = backward_sub_unit_banded(Lp, zp, p=2)
assert np.allclose(xp, xp_true)
assert np.array_equal(Ap @ np.round(xp), bp)

save('ex3_Ap.tex', mat_tex(Ap) + '\n')
save('ex3_Lp.tex', mat_tex(Lp) + '\n')
save('ex3_Dp.tex', mat_tex(np.diag(dp)) + '\n')
save('ex3_bp.tex', vec_tex(bp) + '\n')
save('ex3_yp.tex', vec_tex(yp) + '\n')
save('ex3_zp.tex', vec_tex(zp) + '\n')
save('ex3_xp.tex', vec_tex(xp) + '\n')
Lp_band = pack_lower_band(np.tril(Lp, -1) + np.diag(dp), p=2)
save('ex3_Lpband.tex', mat_tex(Lp_band) + '\n')

add_mat('ExThreeAp', Ap)
add_mat('ExThreeLp', Lp)
add_vec('ExThreeDp', dp)
add_vec('ExThreeBp', bp)
add_vec('ExThreeYp', yp)
add_vec('ExThreeZp', zp)
add_vec('ExThreeXp', xp)
mac.add('ExThreeBandP', '2')
mac.add('ExThreeBandN', '6')

# unrolled pentadiagonal traces
# column j uses v_{j-1} = L[j,j-1] D[j-1] wait: L[j, j-1] = ell1[j-1]
# D_j = A_jj - L[j,j-1]^2 D[j-1] - L[j,j-2]^2 D[j-2]
for j in range(n6):
    mac.add(f'ExThreePDj{j+1}', ir(dp[j]))
    if j >= 1:
        mac.add(f'ExThreePEllOne{j}', ir(Lp[j, j - 1]))  # L_{j+1?} wait 1-based: L_{j, j-1} stored as EllOne of column j-1
# store L subdiagonals by column (1-based column index)
for j in range(n6 - 1):
    mac.add(f'ExThreePOffOne{j+1}', ir(Lp[j + 1, j]))
for j in range(n6 - 2):
    mac.add(f'ExThreePOffTwo{j+1}', ir(Lp[j + 2, j]))

# explicit arithmetic for each column
# j=1
mac.add('ExThreePD1', ir(Ap[0, 0]))
mac.add('ExThreePL21', ir(Ap[1, 0] / dp[0]))
mac.add('ExThreePL31', ir(Ap[2, 0] / dp[0]))
# j=2
mac.add('ExThreePv21', ir(Lp[1, 0] * dp[0]))
mac.add('ExThreePD2arg', ir(Ap[1, 1] - Lp[1, 0] * (Lp[1, 0] * dp[0])))
mac.add('ExThreePD2', ir(dp[1]))
mac.add('ExThreePL32num', ir(Ap[2, 1] - Lp[2, 0] * (Lp[1, 0] * dp[0])))
mac.add('ExThreePL32', ir(Lp[2, 1]))
mac.add('ExThreePL42', ir(Ap[3, 1] / dp[1]))
# j=3
v31p = Lp[2, 0] * dp[0]
v32p = Lp[2, 1] * dp[1]
mac.add('ExThreePv31', ir(v31p))
mac.add('ExThreePv32', ir(v32p))
mac.add('ExThreePD3', ir(dp[2]))
mac.add('ExThreePL43num', ir(Ap[3, 2] - Lp[3, 1] * v32p))
mac.add('ExThreePL43', ir(Lp[3, 2]))
mac.add('ExThreePL53', ir(Ap[4, 2] / dp[2]))
# j=4
v42p = Lp[3, 1] * dp[1]
v43p = Lp[3, 2] * dp[2]
mac.add('ExThreePv42', ir(v42p))
mac.add('ExThreePv43', ir(v43p))
mac.add('ExThreePD4', ir(dp[3]))
mac.add('ExThreePL54num', ir(Ap[4, 3] - Lp[4, 2] * v43p))
mac.add('ExThreePL54', ir(Lp[4, 3]))
mac.add('ExThreePL64', ir(Ap[5, 3] / dp[3]))
# j=5
v53p = Lp[4, 2] * dp[2]
v54p = Lp[4, 3] * dp[3]
mac.add('ExThreePv53', ir(v53p))
mac.add('ExThreePv54', ir(v54p))
mac.add('ExThreePD5', ir(dp[4]))
mac.add('ExThreePL65num', ir(Ap[5, 4] - Lp[5, 3] * v54p))
mac.add('ExThreePL65', ir(Lp[5, 4]))
# j=6
v64p = Lp[5, 3] * dp[3]
v65p = Lp[5, 4] * dp[4]
mac.add('ExThreePv64', ir(v64p))
mac.add('ExThreePv65', ir(v65p))
mac.add('ExThreePD6', ir(dp[5]))

# banded three-step solve traces
for i in range(n6):
    k0 = max(0, i - 2)
    mac.add(f'ExThreePFwd{i+1}', ir(bp[i] - np.dot(Lp[i, k0:i], yp[k0:i])))
    mac.add(f'ExThreePDivZ{i+1}', fmt_num(yp[i] / dp[i]))
for i in range(n6 - 1, -1, -1):
    k1 = min(n6, i + 3)
    mac.add(f'ExThreePBwd{i+1}', ir(zp[i] - np.dot(Lp[i + 1:k1, i], xp[i + 1:k1])))
Axp = Ap @ xp
add_vec('ExThreePAx', Axp)
mac.add('ExThreePResid', '0' if np.max(np.abs(Axp - bp)) == 0 else sci(np.max(np.abs(Axp - bp)), 1))
mac.add('ExThreePDet', ir(np.prod(dp)))

# packed storage entries
for drow in range(3):
    for j in range(6):
        mac.add(f'ExThreePband{drow+1}{j+1}', ir(Lp_band[drow, j]))

# ---------------------------------------------------------------------------
# flop counts
# ---------------------------------------------------------------------------
def add_ops(prefix, triple):
    flops, sqrts, divs = triple
    mac.add(prefix + 'Flops', str(int(flops)))
    mac.add(prefix + 'Sqrts', str(int(sqrts)))
    mac.add(prefix + 'Divs', str(int(divs)))

add_ops('ExThreeCholFour', flop_cholesky_ops(4))
add_ops('ExThreeLdltFour', flop_ldlt(4))
add_ops('ExThreeCholHundred', flop_cholesky_ops(100))
add_ops('ExThreeLdltHundred', flop_ldlt(100))
add_ops('ExThreeCholThousand', flop_cholesky_ops(1000))
add_ops('ExThreeLdltThousand', flop_ldlt(1000))
mac.add('ExThreeCholFourFlopsExact', str(flop_cholesky(4)))

add_ops('ExThreeCholSolveFour', flop_chol_solve(4))
add_ops('ExThreeLdltSolveFour', flop_ldlt_solve(4))
add_ops('ExThreeCholSolveHundred', flop_chol_solve(100))
add_ops('ExThreeLdltSolveHundred', flop_ldlt_solve(100))

# interior column counts, n large enough that column j is interior
n_int, p2, p8, j_int = 40, 2, 8, 20
add_ops('ExThreeCholPtwoCol', flop_chol_banded_column(j_int, n_int, p2))
add_ops('ExThreeLdltPtwoCol', flop_ldlt_banded_column(j_int, n_int, p2))
add_ops('ExThreeCholPeightCol', flop_chol_banded_column(j_int, n_int, p8))
add_ops('ExThreeLdltPeightCol', flop_ldlt_banded_column(j_int, n_int, p8))
# dense column j=20, n=40: Cholesky (2j-1)(n-j+1)
j, n = 20, 40
mac.add('ExThreeCholDenseColFlops', str((2 * j - 1) * (n - j + 1)))
mac.add('ExThreeCholDenseColSqrts', '1')
mac.add('ExThreeCholDenseColDivs', str(n - j))
# LDLT dense column: (j-1) + 2(j-1) + (n-j)(2j-1)
mac.add('ExThreeLdltDenseColFlops', str((j - 1) + 2 * (j - 1) + (n - j) * (2 * j - 1)))
mac.add('ExThreeLdltDenseColSqrts', '0')
mac.add('ExThreeLdltDenseColDivs', str(n - j))
mac.add('ExThreeIntN', str(n_int))
mac.add('ExThreeIntJ', str(j_int))

add_ops('ExThreeCholBandSix', flop_chol_banded(6, 2))
add_ops('ExThreeLdltBandSix', flop_ldlt_banded(6, 2))
add_ops('ExThreeCholBandThousand', flop_chol_banded(1000, 2))
add_ops('ExThreeLdltBandThousand', flop_ldlt_banded(1000, 2))
mac.add('ExThreeUnitSweepSix', str(flop_ldlt_unit_banded_sweep(6, 2)))
mac.add('ExThreeLdltBandSolveSix', str(2 * flop_ldlt_unit_banded_sweep(6, 2) + 6))

# leading dense LDLT: same n^3/3
mac.add('ExThreeLdltLeadThousand', str(int(round((1000 ** 3) / 3.0))))

# ---------------------------------------------------------------------------
# float32 / float64 residuals on Whittaker matrices
# ---------------------------------------------------------------------------
def factor_solve_resid(A64, b64, dtype, method):
    A = A64.astype(dtype)
    b = b64.astype(dtype)
    if method == 'chol':
        L = cholesky_banded(A.astype(float), p=2).astype(dtype)
        # run the banded Cholesky and solve in the working dtype
        n = A.shape[0]
        Lf = np.zeros((n, n), dtype=dtype)
        for j in range(n):
            k0 = max(0, j - 2)
            s = A[j, j] - np.dot(Lf[j, k0:j], Lf[j, k0:j])
            Lf[j, j] = np.sqrt(s)
            for i in range(j + 1, min(n, j + 3)):
                kk = max(0, i - 2)
                Lf[i, j] = (A[i, j] - np.dot(Lf[i, kk:j], Lf[j, kk:j])) / Lf[j, j]
        y = np.empty(n, dtype=dtype)
        for i in range(n):
            k0 = max(0, i - 2)
            y[i] = (b[i] - np.dot(Lf[i, k0:i], y[k0:i])) / Lf[i, i]
        x = np.empty(n, dtype=dtype)
        for i in range(n - 1, -1, -1):
            k1 = min(n, i + 3)
            x[i] = (y[i] - np.dot(Lf[i + 1:k1, i], x[i + 1:k1])) / Lf[i, i]
        recon = (Lf @ Lf.T).astype(np.float64)
    else:
        n = A.shape[0]
        Lf = np.eye(n, dtype=dtype)
        d = np.zeros(n, dtype=dtype)
        for j in range(n):
            k0 = max(0, j - 2)
            v = Lf[j, k0:j] * d[k0:j]
            d[j] = A[j, j] - np.dot(Lf[j, k0:j], v)
            for i in range(j + 1, min(n, j + 3)):
                kk = max(0, i - 2)
                Lf[i, j] = (A[i, j] - np.dot(Lf[i, kk:j], v[kk - k0:])) / d[j]
        y = np.empty(n, dtype=dtype)
        for i in range(n):
            k0 = max(0, i - 2)
            y[i] = b[i] - np.dot(Lf[i, k0:i], y[k0:i])
        z = y / d
        x = np.empty(n, dtype=dtype)
        for i in range(n - 1, -1, -1):
            k1 = min(n, i + 3)
            x[i] = z[i] - np.dot(Lf[i + 1:k1, i], x[i + 1:k1])
        recon = (Lf @ np.diag(d) @ Lf.T).astype(np.float64)
    x64 = x.astype(np.float64)
    resid = np.max(np.abs(A64 @ x64 - b64))
    rel = resid / np.max(np.abs(b64))
    recon_err = np.max(np.abs(recon - A64))
    return resid, rel, recon_err, x64

rng = np.random.default_rng(3)
Nwhit = 64
lam = 8.0
Awhit = whittaker_matrix(Nwhit, lam)
bwhit = rng.standard_normal(Nwhit)
mac.add('ExThreeWhitN', str(Nwhit))
mac.add('ExThreeWhitLam', ir(lam) if lam == int(lam) else r(lam, 1))

for dtype, tag in [(np.float64, 'Fsixtyfour'), (np.float32, 'Fthirtytwo')]:
    for method, mtag in [('chol', 'Chol'), ('ldlt', 'Ldlt')]:
        resid, rel, recon_err, _ = factor_solve_resid(Awhit, bwhit, dtype, method)
        mac.add(f'ExThree{tag}{mtag}Resid', sci(resid, 2))
        mac.add(f'ExThree{tag}{mtag}Rel', sci(rel, 2))
        mac.add(f'ExThree{tag}{mtag}Recon', sci(recon_err, 2))

# a second, longer record
Nlong = 512
Along = whittaker_matrix(Nlong, 25.0)
blong = rng.standard_normal(Nlong)
mac.add('ExThreeLongN', str(Nlong))
mac.add('ExThreeLongLam', '25')
for dtype, tag in [(np.float64, 'LongSixtyfour'), (np.float32, 'LongThirtytwo')]:
    for method, mtag in [('chol', 'Chol'), ('ldlt', 'Ldlt')]:
        resid, rel, recon_err, _ = factor_solve_resid(Along, blong, dtype, method)
        mac.add(f'ExThree{tag}{mtag}Resid', sci(resid, 2))
        mac.add(f'ExThree{tag}{mtag}Rel', sci(rel, 2))
        mac.add(f'ExThree{tag}{mtag}Recon', sci(recon_err, 2))

# unit roundoff
mac.add('ExThreeUSixtyfour', sci(np.finfo(np.float64).eps / 2, 1))
mac.add('ExThreeUThirtytwo', sci(np.finfo(np.float32).eps / 2, 1))

# ---------------------------------------------------------------------------
# C microbenchmark
# ---------------------------------------------------------------------------
bench_src = os.path.join(here, 'bench_ldlt.c')
bench_bin = os.path.join(here, 'bench_ldlt')
subprocess.run(
    ['gcc', '-O3', '-march=native', '-o', bench_bin, bench_src, '-lm'],
    check=True,
)
n_bench, repeats = 200000, 31
out = subprocess.check_output([bench_bin, str(n_bench), str(repeats)], text=True)
vals = dict(line.split() for line in out.strip().splitlines())
mac.add('ExThreeBenchN', vals['n'])
mac.add('ExThreeBenchRepeats', vals['repeats'])
mac.add('ExThreeBenchLam', r(float(vals['lam']), 1))
mac.add('ExThreeBenchCholThirtytwo', sci(float(vals['chol32']), 2))
mac.add('ExThreeBenchLdltThirtytwo', sci(float(vals['ldlt32']), 2))
mac.add('ExThreeBenchRatioThirtytwo', r(float(vals['ratio32']), 2))
mac.add('ExThreeBenchCholSixtyfour', sci(float(vals['chol64']), 2))
mac.add('ExThreeBenchLdltSixtyfour', sci(float(vals['ldlt64']), 2))
mac.add('ExThreeBenchRatioSixtyfour', r(float(vals['ratio64']), 2))
cpu = platform.processor() or platform.machine()
try:
    with open('/proc/cpuinfo') as f:
        for line in f:
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
except OSError:
    pass
mac.add('ExThreeBenchCpu', cpu.replace('_', r'\_'))
mac.add('ExThreeBenchCc', 'gcc -O3 -march=native')

mac.save()
print('LDL^T examples written')
print('4x4 A=\n', A)
print('4x4 L=\n', L, 'd=', d)
print('4x4 b=', b, 'y=', y, 'z=', z, 'x=', x)
print('penta A=\n', Ap)
print('penta L=\n', Lp, 'd=', dp)
print('penta b=', bp, 'x=', xp)
print('flops dense n=4 chol/ldlt', flop_cholesky_ops(4), flop_ldlt(4))
print('interior p=2 chol/ldlt', flop_chol_banded_column(20, 40, 2), flop_ldlt_banded_column(20, 40, 2))
print('bench', vals)
print('float32 whit residuals chol/ldlt',
      factor_solve_resid(Awhit, bwhit, np.float32, 'chol')[0],
      factor_solve_resid(Awhit, bwhit, np.float32, 'ldlt')[0])

#!/usr/bin/env python3
"""Numerical checks: unblocked / blocked / SciPy Cholesky, banded vs dense, worked examples."""
import numpy as np
from scipy.linalg import (
    cholesky as scipy_cholesky, cholesky_banded as scipy_cholesky_banded,
    cho_solve_banded, solveh_banded,
)
from mm import (
    random_spd, cholesky_unblocked, cholesky_blocked, cholesky_banded,
    forward_sub, backward_sub, cholesky_solve, logdet_from_chol,
    forward_sub_banded, backward_sub_banded, cholesky_banded_solve,
    pack_lower_band, unpack_lower_band, whittaker_matrix,
    flop_cholesky, flop_forward, flop_forward_banded,
    ldlt_unblocked, ldlt_banded, ldlt_solve, chol_from_ldlt, logdet_from_ldlt,
    ldlt_pentadiagonal, pentadiagonal_from_dense, flop_ldlt, flop_ldlt_banded,
    flop_chol_banded_column, flop_ldlt_banded_column,
)

rng = np.random.default_rng(0)
ok = True
TOL = 1e-13


def check(name, cond, detail=''):
    global ok
    status = 'OK' if cond else 'FAIL'
    if not cond:
        ok = False
    print(f'  [{status}] {name} {detail}')


# ---- triangular solves on a hand-traceable 3x3
L3 = np.array([[1.0, 0.0, 0.0],
               [2.0, 1.0, 0.0],
               [3.0, 2.0, 1.0]])
b3 = np.array([6.0, 15.0, 25.0])
y3 = forward_sub(L3, b3)
x3 = backward_sub(L3.T, y3)
check('forward substitution 3x3 exact', np.array_equal(y3, [6.0, 3.0, 1.0]), f'y={y3}')
check('backward substitution 3x3 exact', np.array_equal(x3, [1.0, 1.0, 1.0]), f'x={x3}')
A3 = L3 @ L3.T
check('3x3 A x = b exact', np.array_equal(A3 @ x3, b3), f'A x={(A3 @ x3)}')

# ---- worked 4x4 Cholesky example
L4_true = np.array([[2.0, 0.0, 0.0, 0.0],
                    [1.0, 2.0, 0.0, 0.0],
                    [1.0, 1.0, 2.0, 0.0],
                    [1.0, 1.0, 1.0, 2.0]])
A4 = L4_true @ L4_true.T
x4 = np.array([1.0, 1.0, 1.0, 1.0])
b4 = A4 @ x4
L4 = cholesky_unblocked(A4)
check('4x4 L matches the integer factor', np.array_equal(L4, L4_true), f'\n{L4}')
check('4x4 L L^T = A exact', np.array_equal(L4 @ L4.T, A4))
x4h, _, y4 = cholesky_solve(A4, b4)
check('4x4 solve recovers x', np.allclose(x4h, x4, atol=1e-14), f'x={x4h}')
check('4x4 A x = b', np.allclose(A4 @ x4h, b4, atol=1e-12), f'residual={np.max(np.abs(A4 @ x4h - b4))}')
check('4x4 logdet', abs(logdet_from_chol(L4) - np.log(np.linalg.det(A4))) < 1e-12)

# ---- Crout vs Banachiewicz
A = random_spd(12, rng)
Lc = cholesky_unblocked(A, 'crout')
Lb = cholesky_unblocked(A, 'banachiewicz')
err = np.max(np.abs(Lc - Lb))
check('Crout vs Banachiewicz', err < TOL, f'max |diff|={err:.2e}')

# ---- unblocked == blocked == scipy, several sizes and block sizes
for n, nb in [(1, 1), (5, 2), (8, 3), (16, 4), (31, 8), (40, 7), (64, 16)]:
    A = random_spd(n, rng)
    Lu = cholesky_unblocked(A)
    Lblk = cholesky_blocked(A, nb=nb)
    Lsp = scipy_cholesky(A, lower=True)
    e1 = np.max(np.abs(Lu - Lblk))
    e2 = np.max(np.abs(Lu - Lsp))
    e3 = np.max(np.abs(Lu @ Lu.T - A))
    check(f'unblocked vs blocked n={n} nb={nb}', e1 < TOL, f'max |diff|={e1:.2e}')
    check(f'unblocked vs scipy n={n}', e2 < TOL, f'max |diff|={e2:.2e}')
    check(f'reconstruction n={n}', e3 < 1e-12, f'max |LL^T-A|={e3:.2e}')

# ---- banded Cholesky on pentadiagonal Whittaker matrices
for N, lam in [(4, 1.0), (6, 1.0), (8, 10.0), (31, 25.0), (64, 0.3), (120, 4.0)]:
    A = whittaker_matrix(N, lam)
    Ld = cholesky_unblocked(A)
    Lbnd = cholesky_banded(A, p=2)
    e = np.max(np.abs(Ld - Lbnd))
    fill = np.max(np.abs(np.tril(Lbnd, -3)))  # below the second subdiagonal
    check(f'banded vs dense N={N} lam={lam:g}', e < TOL, f'max |diff|={e:.2e}')
    check(f'zero fill-in N={N}', fill == 0.0, f'max |L below band|={fill:.2e}')

# ---- banded forward/backward solve vs SciPy cho_solve_banded and dense solve
for N, lam in [(4, 1.0), (6, 1.0), (8, 10.0), (31, 25.0), (64, 0.3), (120, 4.0)]:
    A = whittaker_matrix(N, lam)
    b = rng.standard_normal(N)
    x_b, L_b, y_b = cholesky_banded_solve(A, b, p=2)
    x_dense = np.linalg.solve(A, b)
    ab = pack_lower_band(A, p=2)
    cb = scipy_cholesky_banded(ab, lower=True)
    x_sp = cho_solve_banded((cb, True), b)
    e_dense = np.max(np.abs(x_b - x_dense))
    e_sp = np.max(np.abs(x_b - x_sp))
    e_y = np.max(np.abs(y_b - forward_sub(L_b, b)))
    e_x = np.max(np.abs(x_b - backward_sub(L_b.T, y_b)))
    check(f'banded solve vs numpy N={N}', e_dense < TOL, f'max |diff|={e_dense:.2e}')
    check(f'banded solve vs cho_solve_banded N={N}', e_sp < TOL, f'max |diff|={e_sp:.2e}')
    check(f'banded vs dense triangular N={N}', e_y < TOL and e_x < TOL,
          f'fwd {e_y:.2e} bwd {e_x:.2e}')
    # pack/unpack round trip on the lower triangle of A
    e_pack = np.max(np.abs(unpack_lower_band(ab) - A))
    check(f'pack/unpack N={N}', e_pack == 0.0, f'max |diff|={e_pack:.2e}')

# ---- solveh_banded vs notes banded solve and numpy
# p=2 (ab.shape[0]==3) exercises LAPACK dpbsv; p=1 (ab.shape[0]==2) exercises dptsv.
for N, lam in [(6, 1.0), (31, 25.0), (64, 0.3), (120, 4.0)]:
    A = whittaker_matrix(N, lam)
    b = rng.standard_normal(N)
    x_b, _, _ = cholesky_banded_solve(A, b, p=2)
    x_np = np.linalg.solve(A, b)
    ab = pack_lower_band(A, p=2)
    check(f'pentadiagonal packed rows N={N}', ab.shape[0] == 3, f'shape={ab.shape}')
    x_sh = solveh_banded(ab, b, lower=True)
    e_notes = np.max(np.abs(x_sh - x_b))
    e_np = np.max(np.abs(x_sh - x_np))
    check(f'solveh_banded vs banded solve p=2 N={N}', e_notes < TOL, f'max |diff|={e_notes:.2e}')
    check(f'solveh_banded vs numpy p=2 N={N}', e_np < TOL, f'max |diff|={e_np:.2e}')

for n in (4, 8, 31, 64, 120):
    # Diagonally dominant SPD tridiagonal: 4 on the diagonal, -1 on the off-diagonals.
    A = np.diag(np.full(n, 4.0))
    A += np.diag(np.full(n - 1, -1.0), 1) + np.diag(np.full(n - 1, -1.0), -1)
    b = rng.standard_normal(n)
    x_b, _, _ = cholesky_banded_solve(A, b, p=1)
    x_np = np.linalg.solve(A, b)
    ab = pack_lower_band(A, p=1)
    check(f'tridiagonal packed rows n={n}', ab.shape[0] == 2, f'shape={ab.shape}')
    x_sh = solveh_banded(ab, b, lower=True)
    e_notes = np.max(np.abs(x_sh - x_b))
    e_np = np.max(np.abs(x_sh - x_np))
    check(f'solveh_banded vs banded solve p=1 n={n}', e_notes < TOL, f'max |diff|={e_notes:.2e}')
    check(f'solveh_banded vs numpy p=1 n={n}', e_np < TOL, f'max |diff|={e_np:.2e}')

# worked 6x6 pentadiagonal solve is exact
L6 = np.array([
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 2.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 2.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 1.0, 2.0],
])
A6 = L6 @ L6.T
x6 = np.array([1.0, -1.0, 2.0, 0.0, 1.0, -2.0])
b6 = A6 @ x6
x6h, _, y6 = cholesky_banded_solve(A6, b6, p=2)
check('6x6 banded solve exact', np.array_equal(x6h, x6) and np.array_equal(A6 @ x6h, b6),
      f'x={x6h} y={y6}')

# ---- general banded p=3
n = 20
A = np.diag(np.full(n, 6.0))
for k, val in [(1, -1.5), (2, -0.7), (3, -0.2)]:
    A += np.diag(np.full(n - k, val), k) + np.diag(np.full(n - k, val), -k)
Ld = cholesky_unblocked(A)
Lbnd = cholesky_banded(A, p=3)
e = np.max(np.abs(Ld - Lbnd))
check('banded p=3 vs dense', e < TOL, f'max |diff|={e:.2e}')

# ---- flop formulae
check('forward flops n=3', flop_forward(3) == 9)
check('banded forward flops n=6 p=2', flop_forward_banded(6, 2) == 24)
check('banded forward leading 2np', flop_forward_banded(100, 2) == 2 * 100 * 2 + 100 - 2 * 3)
check('Cholesky flops n=4', flop_cholesky(4) == 4 * 5 * 9 // 6)
check('Cholesky flops n=1', flop_cholesky(1) == 1)

# ---- non-SPD detection
try:
    cholesky_unblocked(np.array([[1.0, 2.0], [2.0, 1.0]]))
    check('indefinite matrix rejected', False)
except np.linalg.LinAlgError:
    check('indefinite matrix rejected', True)

# ---- LDL^T vs Cholesky, dense and banded
A = random_spd(10, rng)
L_ldlt, d_ldlt = ldlt_unblocked(A)
L_chol = cholesky_unblocked(A)
e = np.max(np.abs(chol_from_ldlt(L_ldlt, d_ldlt) - L_chol))
check('LDL^T bridge to Cholesky', e < TOL, f'max |diff|={e:.2e}')
e = np.max(np.abs(L_ldlt @ np.diag(d_ldlt) @ L_ldlt.T - A))
check('LDL^T reconstruction', e < 1e-12, f'max |LDL^T-A|={e:.2e}')
check('LDL^T logdet', abs(logdet_from_ldlt(d_ldlt) - np.log(np.linalg.det(A))) < 1e-12)
b = rng.standard_normal(10)
x_ldlt, _, _, _, _ = ldlt_solve(A, b)
x_np = np.linalg.solve(A, b)
e = np.max(np.abs(x_ldlt - x_np))
check('LDL^T solve vs numpy', e < TOL, f'max |diff|={e:.2e}')
x_rec, _, _, _, _ = ldlt_solve(A, b, reciprocal=True)
e = np.max(np.abs(x_rec - x_ldlt))
check('LDL^T reciprocal diagonal solve', e < TOL, f'max |diff|={e:.2e}')

for N, lam in [(6, 1.0), (31, 25.0), (64, 0.3)]:
    A = whittaker_matrix(N, lam)
    Lb, db = ldlt_banded(A, p=2)
    Ld, dd = ldlt_unblocked(A)
    e = np.max(np.abs(Lb - Ld)) + np.max(np.abs(db - dd))
    fill = np.max(np.abs(np.tril(Lb, -3)))
    check(f'banded LDL^T vs dense N={N}', e < TOL, f'max |diff|={e:.2e}')
    check(f'banded LDL^T zero fill-in N={N}', fill == 0.0, f'max |L below band|={fill:.2e}')
    diag, off1, off2 = pentadiagonal_from_dense(A)
    d_u, e1, e2 = ldlt_pentadiagonal(diag, off1, off2)
    e = np.max(np.abs(d_u - db))
    e += np.max(np.abs(e1 - np.array([Lb[i + 1, i] for i in range(N - 1)])))
    e += np.max(np.abs(e2 - np.array([Lb[i + 2, i] for i in range(N - 2)])))
    check(f'unrolled pentadiagonal LDL^T N={N}', e < 1e-12, f'max |diff|={e:.2e}')
    b = rng.standard_normal(N)
    x_b, _, _, _, _ = ldlt_solve(A, b, method='banded', p=2)
    e = np.max(np.abs(x_b - np.linalg.solve(A, b)))
    check(f'banded LDL^T solve N={N}', e < TOL, f'max |diff|={e:.2e}')

# worked 4x4 LDL^T example
L4 = np.array([[1.0, 0.0, 0.0, 0.0],
               [1.0, 1.0, 0.0, 0.0],
               [2.0, 1.0, 1.0, 0.0],
               [1.0, 1.0, 2.0, 1.0]])
d4 = np.array([2.0, 3.0, 1.0, 4.0])
A4 = L4 @ np.diag(d4) @ L4.T
Lh, dh = ldlt_unblocked(A4)
check('4x4 LDL^T matches the integer factor', np.allclose(Lh, L4) and np.allclose(dh, d4))
x4 = np.array([1.0, -1.0, 2.0, 0.0])
b4 = A4 @ x4
x4h, _, _, _, _ = ldlt_solve(A4, b4)
check('4x4 LDL^T solve recovers x', np.allclose(x4h, x4), f'x={x4h}')

try:
    ldlt_unblocked(np.array([[1.0, 2.0], [2.0, 1.0]]))
    check('indefinite matrix rejected by LDL^T', False)
except np.linalg.LinAlgError:
    check('indefinite matrix rejected by LDL^T', True)

flops, sqrts, divs = flop_ldlt(4)
check('LDL^T n=4 has no square roots', sqrts == 0)
check('LDL^T n=4 divisions', divs == 6)
f, s, d = flop_chol_banded_column(20, 40, 2)
check('pentadiagonal Cholesky interior sqrts', s == 1)
f, s, d = flop_ldlt_banded_column(20, 40, 2)
check('pentadiagonal LDL^T interior sqrts', s == 0)
fb, sb, db = flop_ldlt_banded(6, 2)
check('banded LDL^T n=6 p=2 sqrts', sb == 0)

if not ok:
    raise SystemExit('selftest FAILED')
print('selftest passed')
print(f'tolerance used: {TOL}')

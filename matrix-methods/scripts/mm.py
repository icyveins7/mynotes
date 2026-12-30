"""Generic matrix-method kernels used by the notes: Cholesky variants and triangular solves.

Indexing in this module is 0-based, matching NumPy. The notes themselves use 1-based
mathematical indices. Every factorisation returns a lower-triangular L with positive
diagonal, so that A = L L^T.
"""
import numpy as np
from math import sqrt
from numpy.linalg import LinAlgError


def symmetrise(A):
    A = np.asarray(A, dtype=float)
    return 0.5 * (A + A.T)


def random_spd(n, rng, jitter=1.0):
    """Well-conditioned SPD matrix: B B^T + jitter * n * I."""
    B = rng.standard_normal((n, n))
    return B @ B.T + (jitter * n) * np.eye(n)


def cholesky_unblocked(A, order='crout'):
    """Unblocked Cholesky A = L L^T.

    order='crout'         column-by-column (Cholesky--Crout)
    order='banachiewicz'  row-by-row (Cholesky--Banachiewicz)
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError('A must be square')
    L = np.zeros((n, n), dtype=float)
    if order == 'crout':
        for j in range(n):
            s = A[j, j] - np.dot(L[j, :j], L[j, :j])
            if s <= 0.0:
                raise LinAlgError(f'Cholesky failed at diagonal {j}: pivot {s}')
            L[j, j] = sqrt(s)
            for i in range(j + 1, n):
                L[i, j] = (A[i, j] - np.dot(L[i, :j], L[j, :j])) / L[j, j]
        return L
    if order == 'banachiewicz':
        for i in range(n):
            for j in range(i):
                L[i, j] = (A[i, j] - np.dot(L[i, :j], L[j, :j])) / L[j, j]
            s = A[i, i] - np.dot(L[i, :i], L[i, :i])
            if s <= 0.0:
                raise LinAlgError(f'Cholesky failed at diagonal {i}: pivot {s}')
            L[i, i] = sqrt(s)
        return L
    raise ValueError("order must be 'crout' or 'banachiewicz'")


def cholesky_blocked(A, nb=32):
    """Blocked right-looking Cholesky, the organisation used by LAPACK dpotrf.

    For each panel of width nb:
      1. unblocked Cholesky of the diagonal block (POTRF)
      2. triangular solve for the tall panel below (TRSM)
      3. symmetric rank-nb update of the trailing submatrix (SYRK)
    """
    A = np.array(A, dtype=float, copy=True)
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    nb = max(int(nb), 1)
    for k in range(0, n, nb):
        kb = min(nb, n - k)
        L11 = cholesky_unblocked(A[k:k + kb, k:k + kb], order='crout')
        L[k:k + kb, k:k + kb] = L11
        if k + kb < n:
            A21 = A[k + kb:, k:k + kb]
            # L21 L11^T = A21  =>  L11 L21^T = A21^T
            L21 = np.linalg.solve(L11, A21.T).T
            L[k + kb:, k:k + kb] = L21
            trailing = A[k + kb:, k + kb:]
            trailing -= L21 @ L21.T
            A[k + kb:, k + kb:] = 0.5 * (trailing + trailing.T)
    return L


def forward_sub(L, b):
    """Solve L y = b for lower-triangular L with nonzero diagonal."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    y = np.empty(n, dtype=float)
    for i in range(n):
        s = b[i] - np.dot(L[i, :i], y[:i])
        if L[i, i] == 0.0:
            raise LinAlgError(f'zero diagonal in forward substitution at {i}')
        y[i] = s / L[i, i]
    return y


def backward_sub(U, y):
    """Solve U x = y for upper-triangular U with nonzero diagonal."""
    U = np.asarray(U, dtype=float)
    y = np.asarray(y, dtype=float)
    n = U.shape[0]
    x = np.empty(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = y[i] - np.dot(U[i, i + 1:], x[i + 1:])
        if U[i, i] == 0.0:
            raise LinAlgError(f'zero diagonal in backward substitution at {i}')
        x[i] = s / U[i, i]
    return x


def cholesky_solve(A, b, method='unblocked', nb=32):
    """Factor A = L L^T and solve A x = b by forward then backward substitution."""
    if method == 'blocked':
        L = cholesky_blocked(A, nb=nb)
    else:
        L = cholesky_unblocked(A)
    y = forward_sub(L, b)
    x = backward_sub(L.T, y)
    return x, L, y


def half_bandwidth(A, tol=0.0):
    """Smallest p such that A[i,j] = 0 whenever |i-j| > p."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    p = 0
    for i in range(n):
        for j in range(n):
            if abs(A[i, j]) > tol:
                p = max(p, abs(i - j))
    return p


def cholesky_banded(A, p=None):
    """Banded Cholesky: L has the same half-bandwidth p as A, with zero fill-in."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if p is None:
        p = half_bandwidth(A)
    L = np.zeros((n, n), dtype=float)
    for j in range(n):
        k0 = max(0, j - p)
        s = A[j, j] - np.dot(L[j, k0:j], L[j, k0:j])
        if s <= 0.0:
            raise LinAlgError(f'banded Cholesky failed at diagonal {j}: pivot {s}')
        L[j, j] = sqrt(s)
        i_max = min(n, j + p + 1)
        for i in range(j + 1, i_max):
            kk = max(0, i - p)
            L[i, j] = (A[i, j] - np.dot(L[i, kk:j], L[j, kk:j])) / L[j, j]
    return L


def pack_lower_band(A, p=None):
    """Pack the lower triangle of a banded matrix into a (p+1) x n array.

    The map is (i, j) -> (i - j, j) in 0-based indexing, matching SciPy's
    lower-triangular banded storage and LAPACK dpbtrf with UPLO='L'
    (LAPACK uses the 1-based row index i-j+1).
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if p is None:
        p = half_bandwidth(A)
    ab = np.zeros((p + 1, n), dtype=float)
    for j in range(n):
        for i in range(j, min(n, j + p + 1)):
            ab[i - j, j] = A[i, j]
    return ab


def unpack_lower_band(ab):
    """Unpack a (p+1) x n lower-band array into a dense symmetric matrix."""
    ab = np.asarray(ab, dtype=float)
    p1, n = ab.shape
    p = p1 - 1
    A = np.zeros((n, n), dtype=float)
    for j in range(n):
        for d in range(min(p + 1, n - j)):
            A[j + d, j] = ab[d, j]
            A[j, j + d] = ab[d, j]
    return A


def forward_sub_banded(L, b, p=None):
    """Banded forward substitution L y = b.

    Only the at most p entries L[i, max(0, i-p):i] are read.
    """
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    if p is None:
        p = half_bandwidth(L)
    y = np.empty(n, dtype=float)
    for i in range(n):
        k0 = max(0, i - p)
        s = b[i] - np.dot(L[i, k0:i], y[k0:i])
        if L[i, i] == 0.0:
            raise LinAlgError(f'zero diagonal in banded forward substitution at {i}')
        y[i] = s / L[i, i]
    return y


def backward_sub_banded(L, y, p=None):
    """Banded backward substitution L^T x = y.

    Only the at most p entries L[min(n-1, i+p):i, i] of column i of L
    (equivalently row i of L^T) are read. L is the lower-triangular factor.
    """
    L = np.asarray(L, dtype=float)
    y = np.asarray(y, dtype=float)
    n = L.shape[0]
    if p is None:
        p = half_bandwidth(L)
    x = np.empty(n, dtype=float)
    for i in range(n - 1, -1, -1):
        k1 = min(n, i + p + 1)
        s = y[i] - np.dot(L[i + 1:k1, i], x[i + 1:k1])
        if L[i, i] == 0.0:
            raise LinAlgError(f'zero diagonal in banded backward substitution at {i}')
        x[i] = s / L[i, i]
    return x


def cholesky_banded_solve(A, b, p=None):
    """Banded Cholesky factorisation followed by banded forward/backward solves."""
    if p is None:
        p = half_bandwidth(A)
    L = cholesky_banded(A, p=p)
    y = forward_sub_banded(L, b, p=p)
    x = backward_sub_banded(L, y, p=p)
    return x, L, y


def flop_forward_banded(n, p):
    """Exact flop count of one banded triangular sweep, counting mul/add/div as 1.

    Row i costs 2*min(p, i-1) + 1 flops, so the total is
        sum_{k=0}^{min(p,n)-1} (2k+1) + max(n-p, 0)*(2p+1)
      = 2 n p + n - p(p+1)     when n >= p.
    The leading term is 2 n p.
    """
    total = 0
    for i in range(1, n + 1):
        total += 2 * min(p, i - 1) + 1
    return total


def logdet_from_chol(L):
    """log det A = 2 sum_i log L_ii for A = L L^T with L_ii > 0."""
    d = np.diag(np.asarray(L, dtype=float))
    if np.any(d <= 0):
        raise LinAlgError('Cholesky diagonal must be positive')
    return 2.0 * np.sum(np.log(d))


def D2_matrix(N):
    """Second-difference matrix used by the anomaly-detection notes.

    (D2 b)[n] = b[n] - 2 b[n+1] + b[n+2], n = 0, ..., N-3, so D2 is (N-2) x N.
    """
    D = np.zeros((N - 2, N))
    for i in range(N - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def whittaker_matrix(N, lam=1.0):
    """SPD pentadiagonal A = I + lam * D2^T D2."""
    D = D2_matrix(N)
    return np.eye(N) + lam * (D.T @ D)


def flop_forward(n):
    """Exact flop count of forward substitution: n^2 (mul, add, div each count as 1)."""
    return n * n


def flop_cholesky(n):
    """Exact flop count of unblocked Cholesky, counting mul/add/div/sqrt as 1 flop.

    Equals n(n+1)(2n+1)/6.
    """
    return n * (n + 1) * (2 * n + 1) // 6


def flop_lu(n):
    """Leading-term LU flop count 2 n^3 / 3, returned as a float for comparison."""
    return (2.0 / 3.0) * n ** 3


def ldlt_unblocked(A):
    """Unblocked LDL^T: A = L D L^T with L unit lower triangular.

    Uses the column-wise v_k = L_{jk} D_k trick. Returns (L, d) with d the
    diagonal of D. Raises LinAlgError at the first non-positive pivot.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError('A must be square')
    L = np.eye(n, dtype=float)
    d = np.zeros(n, dtype=float)
    for j in range(n):
        v = L[j, :j] * d[:j]
        d[j] = A[j, j] - np.dot(L[j, :j], v)
        if d[j] <= 0.0:
            raise LinAlgError(f'LDL^T failed at diagonal {j}: pivot {d[j]}')
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - np.dot(L[i, :j], v)) / d[j]
    return L, d


def ldlt_banded(A, p=None):
    """Banded LDL^T: L has the same half-bandwidth p as A, with zero fill-in."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if p is None:
        p = half_bandwidth(A)
    L = np.eye(n, dtype=float)
    d = np.zeros(n, dtype=float)
    for j in range(n):
        k0 = max(0, j - p)
        v = L[j, k0:j] * d[k0:j]
        d[j] = A[j, j] - np.dot(L[j, k0:j], v)
        if d[j] <= 0.0:
            raise LinAlgError(f'banded LDL^T failed at diagonal {j}: pivot {d[j]}')
        i_max = min(n, j + p + 1)
        for i in range(j + 1, i_max):
            kk = max(0, i - p)
            # v is aligned with columns k0..j-1; slice from kk
            L[i, j] = (A[i, j] - np.dot(L[i, kk:j], v[kk - k0:])) / d[j]
    return L, d


def ldlt_pentadiagonal(diag, off1, off2):
    """Unrolled pentadiagonal LDL^T.

    diag[i] = A[i,i], off1[i] = A[i+1,i], off2[i] = A[i+2,i].
    Returns (d, ell1, ell2) with ell1[i] = L[i+1,i], ell2[i] = L[i+2,i].
    """
    diag = np.asarray(diag, dtype=float)
    off1 = np.asarray(off1, dtype=float)
    off2 = np.asarray(off2, dtype=float)
    n = diag.shape[0]
    d = np.zeros(n, dtype=float)
    ell1 = np.zeros(max(n - 1, 0), dtype=float)
    ell2 = np.zeros(max(n - 2, 0), dtype=float)
    for j in range(n):
        dj = diag[j]
        if j >= 1:
            dj -= ell1[j - 1] * ell1[j - 1] * d[j - 1]
        if j >= 2:
            dj -= ell2[j - 2] * ell2[j - 2] * d[j - 2]
        if dj <= 0.0:
            raise LinAlgError(f'pentadiagonal LDL^T failed at diagonal {j}: pivot {dj}')
        d[j] = dj
        if j + 1 < n:
            num = off1[j]
            if j >= 1:
                num -= ell1[j - 1] * ell2[j - 1] * d[j - 1]
            ell1[j] = num / d[j]
        if j + 2 < n:
            ell2[j] = off2[j] / d[j]
    return d, ell1, ell2


def forward_sub_unit(L, b):
    """Solve L y = b for unit lower-triangular L (no diagonal division)."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    y = np.empty(n, dtype=float)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
    return y


def backward_sub_unit(L, z):
    """Solve L^T x = z for unit lower-triangular L (no diagonal division)."""
    L = np.asarray(L, dtype=float)
    z = np.asarray(z, dtype=float)
    n = L.shape[0]
    x = np.empty(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = z[i] - np.dot(L[i + 1:, i], x[i + 1:])
    return x


def forward_sub_unit_banded(L, b, p=None):
    """Banded unit forward substitution L y = b."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    if p is None:
        p = half_bandwidth(L)
    y = np.empty(n, dtype=float)
    for i in range(n):
        k0 = max(0, i - p)
        y[i] = b[i] - np.dot(L[i, k0:i], y[k0:i])
    return y


def backward_sub_unit_banded(L, z, p=None):
    """Banded unit backward substitution L^T x = z."""
    L = np.asarray(L, dtype=float)
    z = np.asarray(z, dtype=float)
    n = L.shape[0]
    if p is None:
        p = half_bandwidth(L)
    x = np.empty(n, dtype=float)
    for i in range(n - 1, -1, -1):
        k1 = min(n, i + p + 1)
        x[i] = z[i] - np.dot(L[i + 1:k1, i], x[i + 1:k1])
    return x


def ldlt_solve(A, b, method='unblocked', p=None, reciprocal=False):
    """Factor A = L D L^T and solve by Ly=b, Dz=y, L^T x=z."""
    if method == 'banded':
        if p is None:
            p = half_bandwidth(A)
        L, d = ldlt_banded(A, p=p)
        y = forward_sub_unit_banded(L, b, p=p)
        z = y * (1.0 / d) if reciprocal else y / d
        x = backward_sub_unit_banded(L, z, p=p)
    else:
        L, d = ldlt_unblocked(A)
        y = forward_sub_unit(L, b)
        z = y * (1.0 / d) if reciprocal else y / d
        x = backward_sub_unit(L, z)
    return x, L, d, y, z


def chol_from_ldlt(L, d):
    """Cholesky factor L_chol = L D^{1/2} from an LDL^T factorisation."""
    L = np.asarray(L, dtype=float)
    d = np.asarray(d, dtype=float)
    return L * np.sqrt(d)[np.newaxis, :]


def logdet_from_ldlt(d):
    """log det A = sum_i log D_ii for A = L D L^T with D_ii > 0."""
    d = np.asarray(d, dtype=float)
    if np.any(d <= 0):
        raise LinAlgError('LDL^T diagonal must be positive')
    return float(np.sum(np.log(d)))


def flop_ldlt(n):
    """Exact flop count of dense LDL^T with the v_k trick.

    Column j (1-based) costs (j-1) multiplies for v, 2(j-1) flops for D_j,
    and (n-j) rows at 2(j-1)+1 flops each.
    """
    total = 0
    sqrts = 0
    divs = 0
    for j in range(1, n + 1):
        total += (j - 1) + 2 * (j - 1) + (n - j) * (2 * (j - 1) + 1)
        divs += n - j
    return total, sqrts, divs


def flop_cholesky_ops(n):
    """Dense Cholesky: flop count, square roots, divisions."""
    flops = flop_cholesky(n)
    sqrts = n
    divs = n * (n - 1) // 2
    return flops, sqrts, divs


def flop_ldlt_solve(n):
    """Three-step LDL^T solve: unit Ly=b, Dz=y, unit L^T x=z.

    Each unit sweep costs n(n-1) flops; the diagonal solve costs n divisions.
    """
    unit = n * (n - 1)
    return 2 * unit + n, 0, n


def flop_chol_solve(n):
    """Two Cholesky triangular solves: 2 n^2 flops, 2n divisions."""
    return 2 * n * n, 0, 2 * n


def flop_ldlt_banded_column(j, n, p):
    """Flops, sqrts, divs in banded LDL^T column j (1-based), with the v trick."""
    m = min(p, j - 1)  # previous band entries of row j
    flops = m + 2 * m  # v and D_j
    divs = 0
    i_max = min(n, j + p)
    for i in range(j + 1, i_max + 1):
        t = j - max(1, i - p)
        if t < 0:
            t = 0
        flops += 2 * t + 1
        divs += 1
    return flops, 0, divs


def flop_chol_banded_column(j, n, p):
    """Flops, sqrts, divs in banded Cholesky column j (1-based)."""
    m = min(p, j - 1)
    flops = 2 * m + 1  # squares, subtracts, sqrt
    divs = 0
    i_max = min(n, j + p)
    for i in range(j + 1, i_max + 1):
        t = j - max(1, i - p)
        if t < 0:
            t = 0
        flops += 2 * t + 1
        divs += 1
    return flops, 1, divs


def flop_ldlt_banded(n, p):
    flops = sqrts = divs = 0
    for j in range(1, n + 1):
        f, s, d = flop_ldlt_banded_column(j, n, p)
        flops += f
        sqrts += s
        divs += d
    return flops, sqrts, divs


def flop_chol_banded(n, p):
    flops = sqrts = divs = 0
    for j in range(1, n + 1):
        f, s, d = flop_chol_banded_column(j, n, p)
        flops += f
        sqrts += s
        divs += d
    return flops, sqrts, divs


def flop_ldlt_unit_banded_sweep(n, p):
    """One banded unit-triangular sweep: row i costs 2 min(p, i-1) flops."""
    total = 0
    for i in range(1, n + 1):
        total += 2 * min(p, i - 1)
    return total


def pentadiagonal_from_dense(A):
    """Extract (diag, off1, off2) from a pentadiagonal matrix."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    diag = np.diag(A).copy()
    off1 = np.array([A[i + 1, i] for i in range(n - 1)], dtype=float)
    off2 = np.array([A[i + 2, i] for i in range(n - 2)], dtype=float)
    return diag, off1, off2


def dense_from_pentadiagonal(diag, off1, off2):
    n = len(diag)
    A = np.diag(diag)
    for i in range(n - 1):
        A[i + 1, i] = A[i, i + 1] = off1[i]
    for i in range(n - 2):
        A[i + 2, i] = A[i, i + 2] = off2[i]
    return A


def ldlt_factor_from_pentadiagonal(n, d, ell1, ell2):
    L = np.eye(n, dtype=float)
    for i in range(n - 1):
        L[i + 1, i] = ell1[i]
    for i in range(n - 2):
        L[i + 2, i] = ell2[i]
    return L, np.asarray(d, dtype=float)

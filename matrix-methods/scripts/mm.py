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

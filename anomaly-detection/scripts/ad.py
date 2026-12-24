"""Robust Whittaker smoothing, MAD noise scale, and multi-scale chi-squared scoring.

All arrays are 1D real. Indexing is 0-based. The second-difference operator is
    (D2 b)[n] = b[n] - 2 b[n+1] + b[n+2],    n = 0, ..., N-3
so D2 is (N-2) x N. The Gram matrix K = D2^T D2 is symmetric pentadiagonal.
"""
import numpy as np
from math import sqrt

# Phi^{-1}(0.75) and the two classic 95%-efficiency tuning constants
MAD_NORM = 0.6744897501960817
HUBER_K95 = 1.345
TUKEY_C95 = 4.685


def D2_matrix(N):
    D = np.zeros((N - 2, N))
    for i in range(N - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def gram_D2(N):
    """K = D2^T D2, dense."""
    D = D2_matrix(N)
    return D.T @ D


def gram_bands(N):
    """Main, first and second superdiagonals of K = D2^T D2."""
    K = gram_D2(N)
    d = np.diag(K).copy()
    e = np.diag(K, 1).copy()
    f = np.diag(K, 2).copy()
    return d, e, f


def pent_bands_of_weighted(N, w, lam):
    """Bands of A = diag(w) + lam * D2^T D2."""
    d, e, f = gram_bands(N)
    return w + lam * d, lam * e, lam * f


def cholesky_pent_solve(diag, od1, od2, rhs):
    """Solve A x = rhs for SPD pentadiagonal A, O(N) flops.

    diag[i] = A[i,i], od1[i] = A[i,i+1], od2[i] = A[i,i+2].
    Factor A = L L^T with L lower-triangular of bandwidth 2, then forward/back solve.
    """
    n = len(diag)
    l0 = np.empty(n)
    l1 = np.empty(max(n - 1, 0))
    l2 = np.empty(max(n - 2, 0))
    for i in range(n):
        s = diag[i]
        if i >= 1:
            s -= l1[i - 1] ** 2
        if i >= 2:
            s -= l2[i - 2] ** 2
        if s <= 0:
            raise np.linalg.LinAlgError(f'pentadiagonal Cholesky failed at i={i}, pivot={s}')
        l0[i] = sqrt(s)
        if i + 1 < n:
            t = od1[i]
            if i >= 1:
                t -= l1[i - 1] * l2[i - 1]
            l1[i] = t / l0[i]
        if i + 2 < n:
            l2[i] = od2[i] / l0[i]
    y = np.empty(n)
    for i in range(n):
        s = rhs[i]
        if i >= 1:
            s -= l1[i - 1] * y[i - 1]
        if i >= 2:
            s -= l2[i - 2] * y[i - 2]
        y[i] = s / l0[i]
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        s = y[i]
        if i + 1 < n:
            s -= l1[i] * x[i + 1]
        if i + 2 < n:
            s -= l2[i] * x[i + 2]
        x[i] = s / l0[i]
    return x


def solve_dense(N, w, lam, rhs):
    A = np.diag(w) + lam * gram_D2(N)
    return np.linalg.solve(A, rhs)


def solve_weighted(N, w, lam, rhs, banded=True):
    if banded:
        d, e, f = pent_bands_of_weighted(N, np.asarray(w, float), lam)
        return cholesky_pent_solve(d, e, f, np.asarray(rhs, float))
    return solve_dense(N, np.asarray(w, float), lam, np.asarray(rhs, float))


def whittaker(x, lam, banded=True):
    """Ordinary (ell_2) Whittaker smoother: (I + lam D2^T D2) b = x."""
    x = np.asarray(x, float)
    N = len(x)
    w = np.ones(N)
    return solve_weighted(N, w, lam, x, banded=banded)


def huber_weights(r, delta):
    a = np.abs(r)
    w = np.ones_like(a)
    mask = a > delta
    w[mask] = delta / a[mask]
    return w


def tukey_weights(r, c):
    a = np.abs(r)
    w = np.zeros_like(a)
    mask = a < c
    u = r[mask] / c
    w[mask] = (1.0 - u ** 2) ** 2
    return w


def irls(x, lam, weights_fn, b0=None, max_iter=40, tol=1e-12, banded=True, floor=0.0):
    """IRLS for a redescending or Huber data term plus lam ||D2 b||^2.

    Starts from the ordinary Whittaker fit unless b0 is given.
    Returns (b, history) where history is a list of dicts, one per iterate
    including the start (iter 0).
    """
    x = np.asarray(x, float)
    N = len(x)
    b = whittaker(x, lam, banded=banded) if b0 is None else np.asarray(b0, float).copy()
    hist = []
    r = x - b
    w = np.maximum(weights_fn(r), floor)
    hist.append({'iter': 0, 'b': b.copy(), 'r': r.copy(), 'w': w.copy(),
                 'db': np.nan})
    for k in range(1, max_iter + 1):
        b_new = solve_weighted(N, w, lam, w * x, banded=banded)
        db = np.max(np.abs(b_new - b))
        b = b_new
        r = x - b
        w = np.maximum(weights_fn(r), floor)
        hist.append({'iter': k, 'b': b.copy(), 'r': r.copy(), 'w': w.copy(),
                     'db': db})
        if db < tol:
            break
    return b, hist


def irls_huber(x, lam, delta, **kw):
    return irls(x, lam, lambda r: huber_weights(r, delta), **kw)


def irls_tukey(x, lam, c, b0=None, **kw):
    # Tukey IRLS can stall if a weight is exactly 0 and the remaining samples
    # still leave a 2-dimensional kernel of D2; a tiny floor keeps A SPD.
    kw.setdefault('floor', 1e-12)
    return irls(x, lam, lambda r: tukey_weights(r, c), b0=b0, **kw)


def huber_then_tukey(x, lam, delta, c, **kw):
    b_h, hist_h = irls_huber(x, lam, delta, **kw)
    b_t, hist_t = irls_tukey(x, lam, c, b0=b_h, **kw)
    return b_h, hist_h, b_t, hist_t


def mad_sigma(x):
    """Robust noise scale from first differences: median(|dx|) / (0.6745 * sqrt(2))."""
    dx = np.diff(np.asarray(x, float))
    return np.median(np.abs(dx)) / (MAD_NORM * np.sqrt(2.0))


def hat_trace(N, lam):
    """tr(H) for H = (I + lam K)^{-1}, via eigenvalues of K (N small/medium)."""
    mu = np.linalg.eigvalsh(gram_D2(N))
    return np.sum(1.0 / (1.0 + lam * mu))


def hat_trace_weighted(N, w, lam):
    """tr( (W + lam K)^{-1} W ) by N banded solves against W e_i. O(N^2)."""
    w = np.asarray(w, float)
    tr = 0.0
    for i in range(N):
        e = np.zeros(N)
        e[i] = w[i]
        col = solve_weighted(N, w, lam, e, banded=True)
        tr += col[i]
    return tr


def gcv_score(x, lam):
    """Ordinary GCV for the linear Whittaker smoother."""
    x = np.asarray(x, float)
    N = len(x)
    b = whittaker(x, lam)
    rss = np.sum((x - b) ** 2)
    trH = hat_trace(N, lam)
    denom = (1.0 - trH / N) ** 2
    return (rss / N) / denom, rss, trH


def gcv_curve(x, lams):
    return np.array([gcv_score(x, lam)[0] for lam in lams])


def morozov_lambda(x, sigma, lams, delta=None, weights='huber'):
    """Pick the smallest lam whose inlier residual RMS is at least sigma.

    Too-small lam overfits (RMS << sigma); too-large lam leaves background
    in the residual (RMS >> sigma). We scan lams in increasing order.
    """
    x = np.asarray(x, float)
    target = sigma
    best = lams[0]
    records = []
    for lam in lams:
        if weights == 'huber':
            d = HUBER_K95 * sigma if delta is None else delta
            b, _ = irls_huber(x, lam, d, max_iter=25, tol=1e-10)
        else:
            b = whittaker(x, lam)
        r = x - b
        if delta is None:
            inlier = np.abs(r) <= 3.0 * sigma
        else:
            inlier = np.abs(r) <= max(delta, 3.0 * sigma)
        if inlier.sum() < 4:
            inlier = np.ones_like(r, dtype=bool)
        rms = np.sqrt(np.mean(r[inlier] ** 2))
        records.append((lam, rms, b))
        if rms >= target:
            best = lam
            break
        best = lam
    return best, records


def chi2_multiscale(r, sigma, lengths=None):
    """Prefix-sum multi-scale energy E(n, L) = sum_{k=n}^{n+L-1} (r_k/sigma)^2.

    Returns dict L -> (E[n], p[n], n0) where n0 is the start index of each window
    (valid starts 0 .. N-L). p is the chi^2_L survival function.
    """
    from scipy.stats import chi2
    r = np.asarray(r, float)
    N = len(r)
    z2 = (r / sigma) ** 2
    prefix = np.concatenate([[0.0], np.cumsum(z2)])
    if lengths is None:
        lengths = []
        L = 1
        while L <= N:
            lengths.append(L)
            L *= 2
    out = {}
    for L in lengths:
        if L > N:
            continue
        E = prefix[L:] - prefix[:-L]
        p = chi2.sf(E, L)
        out[L] = (E, p, np.arange(N - L + 1))
    return out


def heatmap_neglog10p(r, sigma, lengths=None):
    """Map of -log10 p with one column per window centre, shape (n_L, N).

    For each scale L the score of the window starting at s is written at the
    centre index s + L//2. Cells with no window stay NaN.
    """
    scores = chi2_multiscale(r, sigma, lengths=lengths)
    N = len(r)
    Ls = list(scores.keys())
    H = np.full((len(Ls), N), np.nan)
    for i, L in enumerate(Ls):
        E, p, n0 = scores[L]
        nlp = -np.log10(np.clip(p, 1e-300, 1.0))
        centres = n0 + L // 2
        H[i, centres] = nlp
    return np.array(Ls), H


def robust_gcv_score(x, lam, delta, sigma):
    """GCV of the weighted smoother at the converged Huber weights."""
    x = np.asarray(x, float)
    N = len(x)
    b, hist = irls_huber(x, lam, delta, max_iter=25, tol=1e-10)
    w = hist[-1]['w']
    r = x - b
    # effective residual: weighted RSS
    rss = np.sum(w * r ** 2)
    trH = hat_trace_weighted(N, w, lam)
    # use the effective sample size sum(w) rather than N
    neff = np.sum(w)
    denom = (1.0 - trH / N) ** 2
    return (rss / max(neff, 1.0)) / denom, rss, trH, b


def lambda_from_Lc(Lc):
    return (Lc / (2.0 * np.pi)) ** 4


def Lc_from_lambda(lam):
    return 2.0 * np.pi * lam ** 0.25


def frequency_response(omega, lam):
    return 1.0 / (1.0 + lam * (2.0 - 2.0 * np.cos(omega)) ** 2)

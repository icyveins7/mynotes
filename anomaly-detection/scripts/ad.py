"""Robust Whittaker smoothing, MAD noise scale, and multi-scale chi-squared scoring.

All arrays are 1D real. Indexing is 0-based. The second-difference operator is
    (D2 b)[n] = b[n] - 2 b[n+1] + b[n+2],    n = 0, ..., N-3
so D2 is (N-2) x N. The Gram matrix K = D2^T D2 is symmetric pentadiagonal.
"""
import numpy as np
from math import sqrt

# Phi^{-1}(0.75) and the classic 95%-efficiency tuning constants.
# PH_K95 is the Pseudo-Huber root of the asymptotic-efficiency equation,
# computed by scripts/ex6_charbonnier.py and checked in selftest.py.
MAD_NORM = 0.6744897501960817
HUBER_K95 = 1.345
TUKEY_C95 = 4.685
PH_K95 = 1.2871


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


_GRAM_BANDS_CACHE = {}


def gram_bands(N):
    """Main, first and second superdiagonals of K = D2^T D2."""
    cached = _GRAM_BANDS_CACHE.get(N)
    if cached is not None:
        return tuple(b.copy() for b in cached)
    K = gram_D2(N)
    d = np.diag(K).copy()
    e = np.diag(K, 1).copy()
    f = np.diag(K, 2).copy()
    _GRAM_BANDS_CACHE[N] = (d, e, f)
    return d.copy(), e.copy(), f.copy()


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


def huber_weights_branchless(r, delta):
    """Branchless Huber weights: delta / max(|r|, delta). Equals 1 at r = 0."""
    a = np.abs(np.asarray(r, float))
    return float(delta) / np.maximum(a, float(delta))


def pseudo_huber_rho(r, delta):
    """Pseudo-Huber loss delta^2 (sqrt(1+(r/delta)^2) - 1)."""
    r = np.asarray(r, float)
    d = float(delta)
    return d * d * (np.sqrt(1.0 + (r / d) ** 2) - 1.0)


def pseudo_huber_psi(r, delta):
    """Influence r / sqrt(1+(r/delta)^2)."""
    r = np.asarray(r, float)
    d = float(delta)
    return r / np.sqrt(1.0 + (r / d) ** 2)


def pseudo_huber_psi_prime(r, delta):
    """Second derivative (1+(r/delta)^2)^{-3/2}."""
    r = np.asarray(r, float)
    d = float(delta)
    return (1.0 + (r / d) ** 2) ** (-1.5)


def pseudo_huber_weights(r, delta):
    """IRLS weights 1/sqrt(1+(r/delta)^2). Defined at r = 0, no guard."""
    r = np.asarray(r, float)
    d = float(delta)
    return 1.0 / np.sqrt(1.0 + (r / d) ** 2)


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


def irls_pseudo_huber(x, lam, delta, **kw):
    return irls(x, lam, lambda r: pseudo_huber_weights(r, delta), **kw)


def irls_tukey(x, lam, c, b0=None, **kw):
    # Tukey IRLS can stall if a weight is exactly 0 and the remaining samples
    # still leave a 2-dimensional kernel of D2; a tiny floor keeps A SPD.
    kw.setdefault('floor', 1e-12)
    return irls(x, lam, lambda r: tukey_weights(r, c), b0=b0, **kw)


def huber_then_tukey(x, lam, delta, c, **kw):
    b_h, hist_h = irls_huber(x, lam, delta, **kw)
    b_t, hist_t = irls_tukey(x, lam, c, b0=b_h, **kw)
    return b_h, hist_h, b_t, hist_t


def pseudo_huber_then_tukey(x, lam, delta, c, **kw):
    b_p, hist_p = irls_pseudo_huber(x, lam, delta, **kw)
    b_t, hist_t = irls_tukey(x, lam, c, b0=b_p, **kw)
    return b_p, hist_p, b_t, hist_t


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


# ---------------------------------------------------------------------------
# B-splines, P-splines, and dtype-aware banded Cholesky
# ---------------------------------------------------------------------------

BSPLINE_DEGREE = 3


def lambda_knot_from_Lc(Lc, h):
    """Knot-space penalty matching a physical cutoff L_c on spacing h.

    The balance derived in the notes is lam_knot / h ≈ lam_raw / h^4,
    hence lam_knot = lam_raw / h^3.
    """
    return lambda_from_Lc(Lc) / (float(h) ** 3)


def uniform_knots(N, h, degree=BSPLINE_DEGREE):
    """Uniform knots of spacing h covering samples 0..N-1, extended by `degree`."""
    p = int(degree)
    t_max = float(N - 1)
    n_int = int(np.ceil(t_max / float(h) - 1e-12))
    return float(h) * np.arange(-p, n_int + p + 1, dtype=float)


def cox_de_boor_levels(t, knots, degree=BSPLINE_DEGREE):
    """Cox--de Boor values at t, as a list of arrays for degrees 0..degree.

    The last knot is treated as belonging to the last nonempty interval, so
    a sample that lands on the right endpoint of the knot span is defined.
    """
    knots = np.asarray(knots, float)
    p = int(degree)
    last = knots[-1]
    tt = float(t)
    if tt >= last:
        tt = np.nextafter(last, -np.inf)
    N = np.zeros(len(knots) - 1)
    for i in range(len(N)):
        if knots[i] <= tt < knots[i + 1]:
            N[i] = 1.0
    levels = [N.copy()]
    for d in range(1, p + 1):
        Nnew = np.zeros(len(knots) - 1 - d)
        for i in range(len(Nnew)):
            den1 = knots[i + d] - knots[i]
            den2 = knots[i + d + 1] - knots[i + 1]
            a = 0.0 if den1 == 0.0 else (tt - knots[i]) / den1 * N[i]
            b = 0.0 if den2 == 0.0 else (knots[i + d + 1] - tt) / den2 * N[i + 1]
            Nnew[i] = a + b
        N = Nnew
        levels.append(N.copy())
    return levels


_BSPLINE_CACHE = {}


def bspline_design(N, h, degree=BSPLINE_DEGREE):
    """Design matrix B[n, j] = B_j(n) for samples n = 0..N-1."""
    key = (int(N), float(h), int(degree))
    cached = _BSPLINE_CACHE.get(key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy()
    knots = uniform_knots(N, h, degree=degree)
    K = len(knots) - int(degree) - 1
    B = np.zeros((N, K))
    for n in range(N):
        B[n] = cox_de_boor_levels(float(n), knots, degree=degree)[-1]
    _BSPLINE_CACHE[key] = (B, knots)
    return B.copy(), knots.copy()


def bands_of_symmetric(A, bw):
    """Main diagonal and the first `bw` superdiagonals of a symmetric matrix."""
    A = np.asarray(A)
    bands = [np.diag(A).copy()]
    for k in range(1, bw + 1):
        bands.append(np.diag(A, k).copy())
    return bands


def cholesky_band_solve(bands, rhs, dtype=np.float64):
    """Banded Cholesky solve for an SPD matrix of half-bandwidth bw.

    bands[0] is the main diagonal; bands[k] is the k-th superdiagonal.
    Arithmetic is carried out entirely in `dtype` (float32 or float64).
    """
    dtype = np.dtype(dtype)
    bands = [np.asarray(b, dtype=dtype) for b in bands]
    rhs = np.asarray(rhs, dtype=dtype)
    n = len(bands[0])
    bw = len(bands) - 1
    Ldiag = np.empty(n, dtype=dtype)
    Loff = [np.empty(max(n - k, 0), dtype=dtype) for k in range(1, bw + 1)]
    for i in range(n):
        s = bands[0][i]
        for k in range(1, bw + 1):
            if i >= k:
                s = s - Loff[k - 1][i - k] ** 2
        if not (s > 0):
            raise np.linalg.LinAlgError(
                f'banded Cholesky failed at i={i}, pivot={s}'
            )
        Ldiag[i] = np.sqrt(s)
        for k in range(1, bw + 1):
            if i + k < n:
                t = bands[k][i]
                for m in range(1, bw - k + 1):
                    if i >= m:
                        t = t - Loff[m - 1][i - m] * Loff[m + k - 1][i - m]
                Loff[k - 1][i] = t / Ldiag[i]
    y = np.empty(n, dtype=dtype)
    for i in range(n):
        s = rhs[i]
        for k in range(1, bw + 1):
            if i >= k:
                s = s - Loff[k - 1][i - k] * y[i - k]
        y[i] = s / Ldiag[i]
    x = np.empty(n, dtype=dtype)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(1, bw + 1):
            if i + k < n:
                s = s - Loff[k - 1][i] * x[i + k]
        x[i] = s / Ldiag[i]
    return x


def pent_bands_dtype(N, w, lam, dtype=np.float64):
    """Bands of A = diag(w) + lam * D2^T D2, cast to `dtype`."""
    d, e, f = pent_bands_of_weighted(N, np.asarray(w, float), float(lam))
    return [np.asarray(d, dtype=dtype), np.asarray(e, dtype=dtype),
            np.asarray(f, dtype=dtype)]


def whittaker_dtype(x, lam, dtype=np.float64):
    """Ordinary Whittaker smoother solved by banded Cholesky in `dtype`."""
    x = np.asarray(x, dtype=dtype)
    N = len(x)
    w = np.ones(N, dtype=dtype)
    bands = pent_bands_dtype(N, np.ones(N), lam, dtype=dtype)
    return cholesky_band_solve(bands, x, dtype=dtype)


def assemble_pspline_matrix(B, w, lam_knot, dtype=np.float64):
    """Dense A = B^T W B + lam_knot D2^T D2, formed in float64 then cast."""
    B = np.asarray(B, float)
    w = np.asarray(w, float)
    K = B.shape[1]
    BtWB = B.T @ (w[:, None] * B)
    A = BtWB + float(lam_knot) * gram_D2(K)
    return np.asarray(A, dtype=dtype)


def pspline_whittaker(x, Lc, h, dtype=np.float64, degree=BSPLINE_DEGREE):
    """Ordinary P-spline Whittaker fit b = B theta, banded Cholesky in `dtype`.

    Returns (b, theta, B, lam_knot).
    """
    x = np.asarray(x, float)
    N = len(x)
    B, _ = bspline_design(N, h, degree=degree)
    K = B.shape[1]
    lam_knot = lambda_knot_from_Lc(Lc, h)
    w = np.ones(N)
    A = assemble_pspline_matrix(B, w, lam_knot, dtype=dtype)
    rhs = np.asarray(B.T @ x, dtype=dtype)
    bands = bands_of_symmetric(A, degree)
    theta = cholesky_band_solve(bands, rhs, dtype=dtype)
    b = B @ np.asarray(theta, float)
    return b, theta, B, lam_knot


def pspline_irls(x, Lc, h, weights_fn, theta0=None, max_iter=40, tol=1e-12,
                 floor=0.0, degree=BSPLINE_DEGREE, dtype=np.float64):
    """IRLS for a robust P-spline: sample weights, K x K banded solve."""
    x = np.asarray(x, float)
    N = len(x)
    B, _ = bspline_design(N, h, degree=degree)
    K = B.shape[1]
    lam_knot = lambda_knot_from_Lc(Lc, h)
    if theta0 is None:
        _, theta, _, _ = pspline_whittaker(x, Lc, h, dtype=np.float64, degree=degree)
    else:
        theta = np.asarray(theta0, float).copy()
    hist = []
    b = B @ theta
    r = x - b
    w = np.maximum(weights_fn(r), floor)
    hist.append({'iter': 0, 'b': b.copy(), 'theta': theta.copy(),
                 'r': r.copy(), 'w': w.copy(), 'db': np.nan})
    for k in range(1, max_iter + 1):
        A = assemble_pspline_matrix(B, w, lam_knot, dtype=dtype)
        rhs = np.asarray(B.T @ (w * x), dtype=dtype)
        bands = bands_of_symmetric(A, degree)
        theta = np.asarray(cholesky_band_solve(bands, rhs, dtype=dtype), float)
        b_new = B @ theta
        db = np.max(np.abs(b_new - b))
        b = b_new
        r = x - b
        w = np.maximum(weights_fn(r), floor)
        hist.append({'iter': k, 'b': b.copy(), 'theta': theta.copy(),
                     'r': r.copy(), 'w': w.copy(), 'db': db})
        if db < tol:
            break
    return b, hist, B, lam_knot


def pspline_huber(x, Lc, h, delta, **kw):
    return pspline_irls(x, Lc, h, lambda r: huber_weights(r, delta), **kw)


def pspline_pseudo_huber(x, Lc, h, delta, **kw):
    return pspline_irls(x, Lc, h, lambda r: pseudo_huber_weights(r, delta), **kw)


def pspline_tukey(x, Lc, h, c, theta0=None, **kw):
    kw.setdefault('floor', 1e-12)
    return pspline_irls(x, Lc, h, lambda r: tukey_weights(r, c),
                        theta0=theta0, **kw)


def pspline_huber_then_tukey(x, Lc, h, delta, c, **kw):
    b_h, hist_h, B, lam_knot = pspline_huber(x, Lc, h, delta, **kw)
    b_t, hist_t, _, _ = pspline_tukey(
        x, Lc, h, c, theta0=hist_h[-1]['theta'], **kw
    )
    return b_h, hist_h, b_t, hist_t, B, lam_knot


def gaussian_m_efficiency(psi, dpsi, breaks=()):
    """Asymptotic efficiency of a location M-estimator versus the Gaussian MLE.

    For Z ~ N(0, 1),
        ARE = (E[psi'(Z)])^2 / E[psi(Z)^2].
    The inputs are callables on a NumPy array of standardised residuals.
    `breaks` lists discontinuities, such as the Huber threshold, so the
    quadrature does not step across a jump in psi'.
    """
    from scipy.integrate import quad
    from scipy.stats import norm

    def psi2_density(z):
        return float(np.asarray(psi(np.array([z]))).reshape(-1)[0] ** 2) * norm.pdf(z)

    def dpsi_density(z):
        return float(np.asarray(dpsi(np.array([z]))).reshape(-1)[0]) * norm.pdf(z)

    def integrate(fn):
        edges = [-np.inf, *sorted(float(b) for b in breaks), np.inf]
        total, err = 0.0, 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            if a == b:
                continue
            val, e = quad(fn, a, b, epsabs=1e-12, limit=400)
            total += val
            err += e
        return total, err

    e_psi2, err_psi2 = integrate(psi2_density)
    e_dpsi, err_dpsi = integrate(dpsi_density)
    are = (e_dpsi ** 2) / e_psi2
    return float(are), float(e_dpsi), float(e_psi2), float(err_psi2), float(err_dpsi)


def huber_psi_std(k):
    def psi(z):
        z = np.asarray(z, float)
        return np.clip(z, -k, k)

    def dpsi(z):
        z = np.asarray(z, float)
        return (np.abs(z) <= k).astype(float)

    return psi, dpsi


def pseudo_huber_psi_std(k):
    def psi(z):
        return pseudo_huber_psi(z, k)

    def dpsi(z):
        return pseudo_huber_psi_prime(z, k)

    return psi, dpsi


def efficiency_tuning(psi_std_factory, target=0.95, lo=0.2, hi=8.0, steps=60):
    """Smallest-bracket root of ARE(k) = target, by bisection.

    ARE increases with k for Huber and Pseudo-Huber on the bracket used here.
    """
    def are_at(k):
        psi, dpsi = psi_std_factory(k)
        # Huber's psi' jumps at +/- k. Pseudo-Huber is smooth, and passing the
        # same points does not change a smooth integral.
        return gaussian_m_efficiency(psi, dpsi, breaks=(-k, k))[0]

    a_lo, a_hi = are_at(lo), are_at(hi)
    if not (a_lo < target < a_hi):
        raise ValueError(f'efficiency bracket failed: ARE({lo})={a_lo}, ARE({hi})={a_hi}')
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if are_at(mid) < target:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    return k, are_at(k)


def condition_number_sym(A):
    ev = np.linalg.eigvalsh(np.asarray(A, float))
    return float(ev[-1] / ev[0]), float(ev[0]), float(ev[-1])


_RAW_EIG_CACHE = {}


def raw_whittaker_kappa(N, lam):
    """kappa(I + lam D2^T D2) from the cached eigenvalues of D2^T D2."""
    evK = _RAW_EIG_CACHE.get(N)
    if evK is None:
        evK = np.linalg.eigvalsh(gram_D2(N))
        _RAW_EIG_CACHE[N] = evK
    ev = 1.0 + float(lam) * evK
    return float(ev[-1] / ev[0]), float(ev[0]), float(ev[-1])


def raw_whittaker_matrix(N, lam, w=None):
    if w is None:
        w = np.ones(N)
    return np.diag(np.asarray(w, float)) + float(lam) * gram_D2(N)


def pspline_matrix(N, Lc, h, w=None, degree=BSPLINE_DEGREE):
    B, knots = bspline_design(N, h, degree=degree)
    if w is None:
        w = np.ones(N)
    lam_knot = lambda_knot_from_Lc(Lc, h)
    A = assemble_pspline_matrix(B, w, lam_knot, dtype=np.float64)
    return A, B, knots, lam_knot


def _odd_window(L):
    L = int(L)
    if L < 1 or L % 2 == 0:
        raise ValueError(f'window length must be a positive odd integer, got {L}')
    return L


def moving_average(x, L):
    """Centred moving average of odd length L.

    At the ends the window is truncated to the samples that exist, so the
    first and last estimates use fewer than L observations.
    """
    x = np.asarray(x, float)
    L = _odd_window(L)
    N = len(x)
    h = L // 2
    out = np.empty(N)
    for n in range(N):
        lo = max(0, n - h)
        hi = min(N, n + h + 1)
        out[n] = np.mean(x[lo:hi])
    return out


def running_median(x, L):
    """Centred running median of odd length L.

    At the ends the window is truncated to the samples that exist. For an
    even count the median is the average of the two central order statistics,
    matching numpy.median.
    """
    x = np.asarray(x, float)
    L = _odd_window(L)
    N = len(x)
    h = L // 2
    out = np.empty(N)
    for n in range(N):
        lo = max(0, n - h)
        hi = min(N, n + h + 1)
        out[n] = np.median(x[lo:hi])
    return out

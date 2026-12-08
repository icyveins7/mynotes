"""
fb.py -- small, readable reference implementations of the filter banks used in
the lecture notes "Polyphase Filter Banks: from 1D channelisers to 2D image
subbands".

Conventions (identical to the notes):
  * analysis output of channel k:  y_k[m] = sum_n x[n] h[mM - n] exp(-j 2 pi k n / M)
  * polyphase components (Type 1):   e_p[r] = h[rM + p],  p = 0..M-1
  * commutated inputs:               x_p[m] = x[mM - p]
  * fast form:                       y_k[m] = sum_p u_p[m] exp(+j 2 pi k p / M)
                                            = M * IDFT_M{u_p[m]}[k]
Every routine is written for clarity, not speed.
"""
import numpy as np

# ----------------------------------------------------------------------------
# Prototype filters
# ----------------------------------------------------------------------------
def windowed_sinc(M, L):
    """Hamming-windowed sinc lowpass, cutoff pi/M, normalised to DC gain 1."""
    n = np.arange(L)
    c = (L - 1) / 2
    h = np.sinc((n - c) / M) / M * np.hamming(L)
    return h / h.sum()

def sine_window(M):
    """Length-2M sine window: h[n] = sin(pi (n+1/2) / (2M)).  Princen-Bradley."""
    n = np.arange(2 * M)
    return np.sin(np.pi * (n + 0.5) / (2 * M))

# ----------------------------------------------------------------------------
# 1D complex (DFT) filter bank, linear convolution, zero initial state
# ----------------------------------------------------------------------------
def dft_bank_naive_modin(x, h, M, nout):
    """Shift each band to DC (modulate the INPUT), lowpass, keep every M-th."""
    n = np.arange(len(x))
    y = np.zeros((M, nout), complex)
    for k in range(M):
        v = x * np.exp(-2j * np.pi * k * n / M)
        w = np.convolve(v, h)          # w[n] = sum_l h[l] v[n-l]
        w = np.concatenate([w, np.zeros(nout * M)])
        y[k] = w[::M][:nout]           # w[mM]
    return y

def dft_bank_naive_modfilt(x, h, M, nout, D=None):
    """Bandpass filters h_k[n] = h[n] exp(+j2pi kn/M) (modulate the FILTER),
    then keep every D-th output (D = M by default)."""
    D = M if D is None else D
    L = len(h); n = np.arange(L)
    y = np.zeros((M, nout), complex)
    for k in range(M):
        hk = h * np.exp(2j * np.pi * k * n / M)
        w = np.convolve(x, hk)
        w = np.concatenate([w, np.zeros(nout * D)])
        y[k] = w[::D][:nout]
    return y

def commutate(x, M, nout):
    """x_p[m] = x[mM - p] (zero outside the record)."""
    xp = np.zeros((M, nout), x.dtype if np.iscomplexobj(x) else float)
    for p in range(M):
        for m in range(nout):
            i = m * M - p
            if 0 <= i < len(x):
                xp[p, m] = x[i]
    return xp

def polyphase_components(h, M):
    """E[p, r] = h[rM + p]   (pads h with zeros to a multiple of M)."""
    L = len(h); R = -(-L // M)
    hp = np.concatenate([h, np.zeros(R * M - L)])
    return hp.reshape(R, M).T.copy()

def dft_bank_polyphase(x, h, M, nout, use_fft=True):
    E = polyphase_components(h, M)
    xp = commutate(x, M, nout)
    u = np.zeros((M, nout), complex)
    for p in range(M):
        u[p] = np.convolve(xp[p], E[p])[:nout]
    if use_fft:
        y = M * np.fft.ifft(u, axis=0)
    else:
        k = np.arange(M)[:, None]; p = np.arange(M)[None, :]
        F = np.exp(2j * np.pi * k * p / M)
        y = F @ u
    return y, u, xp

# ----------------------------------------------------------------------------
# Circular (periodic) 1D DFT bank along one axis -- used for images
# ----------------------------------------------------------------------------
def dft_bank_circ_naive_1d(x, h, M):
    N = len(x); L = len(h)
    n = np.arange(N)
    y = np.zeros((M, N // M), complex)
    for k in range(M):
        v = x * np.exp(-2j * np.pi * k * n / M)
        w = np.zeros(N, complex)
        for l in range(L):
            w += h[l] * np.roll(v, l)     # v[(n-l) mod N]
        y[k] = w[::M]
    return y

def dft_bank_circ_fast_1d(x, h, M):
    """Polyphase + FFT, periodic boundary.  x: (..., N) along last axis.
    returns (..., M, N/M)"""
    x = np.asarray(x)
    N = x.shape[-1]; Nm = N // M
    E = polyphase_components(h, M); R = E.shape[1]
    m = np.arange(Nm)
    u = np.zeros(x.shape[:-1] + (M, Nm), complex)
    for p in range(M):
        xp = x[..., (m * M - p) % N]               # commutator
        for r in range(R):                          # circular branch filter
            u[..., p, :] += E[p, r] * np.roll(xp, r, axis=-1)
    return M * np.fft.ifft(u, axis=-2)

# ----------------------------------------------------------------------------
# 2D complex bank (periodic)
# ----------------------------------------------------------------------------
def dft_bank_2d_naive(img, h, M):
    N1, N2 = img.shape; L = len(h)
    n1 = np.arange(N1)[:, None]; n2 = np.arange(N2)[None, :]
    h2 = np.outer(h, h)
    Y = np.zeros((M, M, N1 // M, N2 // M), complex)
    for k1 in range(M):
        for k2 in range(M):
            v = img * np.exp(-2j * np.pi * (k1 * n1 + k2 * n2) / M)
            w = np.zeros_like(v)
            for l1 in range(L):
                for l2 in range(L):
                    w += h2[l1, l2] * np.roll(v, (l1, l2), axis=(0, 1))
            Y[k1, k2] = w[::M, ::M]
    return Y

def dft_bank_2d_polyphase(img, h, M):
    """Non-separable view: M^2 polyphase branches and an M x M 2D IDFT."""
    N1, N2 = img.shape
    E = polyphase_components(h, M); R = E.shape[1]
    m1 = np.arange(N1 // M); m2 = np.arange(N2 // M)
    U = np.zeros((M, M, N1 // M, N2 // M), complex)
    for p1 in range(M):
        for p2 in range(M):
            xp = img[np.ix_((m1 * M - p1) % N1, (m2 * M - p2) % N2)]
            e = np.outer(E[p1], E[p2])
            for r1 in range(R):
                for r2 in range(R):
                    U[p1, p2] += e[r1, r2] * np.roll(xp, (r1, r2), axis=(0, 1))
    return M * M * np.fft.ifft2(U, axes=(0, 1))

def dft_bank_2d_separable(img, h, M):
    """Rows first (along n2), then columns (along n1)."""
    A = dft_bank_circ_fast_1d(img, h, M)          # (N1, M[k2], N2/M)
    A = np.moveaxis(A, 0, -1)                       # (M[k2], N2/M, N1)
    B = dft_bank_circ_fast_1d(A, h, M)              # (M[k2], N2/M, M[k1], N1/M)
    return np.transpose(B, (2, 0, 3, 1))            # (k1, k2, m1, m2)

# ----------------------------------------------------------------------------
# Cosine-modulated filter bank (CMFB) and MDCT
# ----------------------------------------------------------------------------
def cmfb_filters(h, M, phase=True):
    L = len(h); n = np.arange(L)
    th = lambda k: ((-1) ** k) * np.pi / 4 if phase else 0.0
    H = np.array([2 * h * np.cos(np.pi / M * (k + .5) * (n - (L - 1) / 2) + th(k)) for k in range(M)])
    F = np.array([2 * h * np.cos(np.pi / M * (k + .5) * (n - (L - 1) / 2) - th(k)) for k in range(M)])
    return H, F

def cmfb_analysis_naive(x, Hk, M, nout):
    y = np.zeros((len(Hk), nout))
    for k, hk in enumerate(Hk):
        w = np.convolve(x, hk)
        w = np.concatenate([w, np.zeros(nout * M)])
        y[k] = w[::M][:nout]
    return y

def cmfb_synthesis_naive(y, Fk, M, nlen):
    xr = np.zeros(nlen + M * y.shape[1] + Fk.shape[1])
    for k, fk in enumerate(Fk):
        up = np.zeros(M * y.shape[1]); up[::M] = y[k]
        w = np.convolve(up, fk)
        xr[:len(w)] += w
    return xr[:nlen]

def dct4_direct(u):
    N = len(u); n = np.arange(N); k = n[:, None]
    return np.cos(np.pi / N * (n[None, :] + .5) * (k + .5)) @ u

def dct4_fft(u, return_steps=False):
    """DCT-IV of even length N via an N/2-point complex FFT (see notes)."""
    N = len(u); K = N // 2; r = np.arange(K)
    v = u[0::2][:K] + 1j * u[N - 1 - 2 * r]           # v[r] = u[2r] + j u[N-1-2r]
    vt = v * np.exp(-1j * np.pi * r / N)               # pre-twiddle
    V = np.fft.fft(vt)                                  # K-point FFT
    C = V * np.exp(-1j * np.pi * (r + .25) / N)        # post-twiddle
    X = np.zeros(N)
    X[0::2] = C.real                                    # X[2k]     =  Re C[k]
    X[N - 1 - 2 * r] = -C.imag                          # X[N-1-2k] = -Im C[k]
    if return_steps:
        return X, dict(v=v, vt=vt, V=V, C=C)
    return X

def mdct_fold(z):
    """MDCT input fold: z = [a b c d] (each M/2) -> u = [-c_r - d, a - b_r]."""
    N2 = len(z); N = N2 // 2; h = N // 2
    a, b, c, d = z[:h], z[h:N], z[N:N + h], z[N + h:]
    return np.concatenate([-c[::-1] - d, a - b[::-1]])

def mdct_direct(z):
    N = len(z) // 2; n = np.arange(2 * N); k = np.arange(N)[:, None]
    return np.cos(np.pi / N * (n[None, :] + .5 + N / 2) * (k + .5)) @ z

def imdct_direct(X):
    N = len(X); n = np.arange(2 * N)[:, None]; k = np.arange(N)[None, :]
    return np.cos(np.pi / N * (n + .5 + N / 2) * (k + .5)) @ X

def cmfb_sign(M):
    """s_k with y_k = 2 s_k MDCT_k  (derived in the notes): pattern -,+,+,-."""
    return np.array([np.cos(3 * np.pi * (k + .5) / 2 + ((-1) ** k) * np.pi / 4) for k in range(M)]).round()

def cmfb_analysis_fast(x, h, M, nout):
    """L = 2M only: window -> fold -> DCT-IV (via FFT) -> signs."""
    s = cmfb_sign(M)
    xpad = np.concatenate([np.zeros(2 * M), x, np.zeros(nout * M + 2 * M)])
    y = np.zeros((M, nout))
    for m in range(nout):
        start = m * M - 2 * M + 1                       # block x[mM-2M+1 .. mM]
        blk = xpad[start + 2 * M: start + 4 * M]
        z = h * blk
        y[:, m] = 2 * s * dct4_fft(mdct_fold(z))
    return y

# periodic versions along last axis (for images); L = 2M
def cmfb_circ_naive_1d(x, Hk, M):
    N = x.shape[-1]; L = Hk.shape[1]
    out = np.zeros(x.shape[:-1] + (M, N // M))
    for k in range(M):
        w = np.zeros(x.shape)
        for l in range(L):
            w += Hk[k, l] * np.roll(x, l, axis=-1)
        out[..., k, :] = w[..., ::M]
    return out

def cmfb_circ_fast_1d(x, h, M):
    N = x.shape[-1]; s = cmfb_sign(M)
    out = np.zeros(x.shape[:-1] + (M, N // M))
    flat = x.reshape(-1, N)
    o = out.reshape(-1, M, N // M)
    for row in range(flat.shape[0]):
        for m in range(N // M):
            idx = (m * M - 2 * M + 1 + np.arange(2 * M)) % N
            o[row, :, m] = 2 * s * dct4_fft(mdct_fold(h * flat[row, idx]))
    return out

def cmfb_circ_synth_1d(y, Fk, M):
    """periodic synthesis along last axes (..., M, N/M) -> (..., N)"""
    Nm = y.shape[-1]; N = Nm * M; L = Fk.shape[1]
    xr = np.zeros(y.shape[:-2] + (N,))
    for k in range(M):
        up = np.zeros(y.shape[:-2] + (N,)); up[..., ::M] = y[..., k, :]
        for l in range(L):
            xr += Fk[k, l] * np.roll(up, l, axis=-1)
    return xr

def cmfb_2d(img, h, M, fast=True):
    Hk, _ = cmfb_filters(h, M)
    f = (lambda a: cmfb_circ_fast_1d(a, h, M)) if fast else (lambda a: cmfb_circ_naive_1d(a, Hk, M))
    A = f(img)                       # (N1, k2, m2)
    A = np.moveaxis(A, 0, -1)        # (k2, m2, N1)
    B = f(A)                         # (k2, m2, k1, m1)
    return np.transpose(B, (2, 0, 3, 1))

def cmfb_2d_synth(Y, h, M):
    _, Fk = cmfb_filters(h, M)
    # Y: (k1,k2,m1,m2). undo columns first: put k1,m1 last
    A = np.transpose(Y, (1, 3, 0, 2))           # (k2, m2, k1, m1)
    A = cmfb_circ_synth_1d(A, Fk, M)            # (k2, m2, N1)
    A = np.moveaxis(A, -1, 0)                   # (N1, k2, m2)
    return cmfb_circ_synth_1d(A, Fk, M)         # (N1, N2)

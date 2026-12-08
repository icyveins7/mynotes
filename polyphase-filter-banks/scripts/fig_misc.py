"""Explanatory figures (frequency responses, extensions, aliasing, TDAC)."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import freqz
from fb import *
from texout import *
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 9, 'font.family': 'serif'})
cols = ['C0', 'C1', 'C2', 'C3']
M = 4
mac = Macros('figs')

# 1. prototype
L = 12; h = windowed_sinc(M, L)
w, H = freqz(h, worN=2048, whole=False)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
ax[0].stem(np.arange(L), h, basefmt='k-'); ax[0].set_xlabel('$n$'); ax[0].set_title('prototype $h[n]$, $L=12$')
ax[1].plot(w / np.pi, 20 * np.log10(abs(H) + 1e-12), 'k')
for v, lab in [(1 / 4, '$\\pi/M$'), (1 / 2, '$2\\pi/M$')]:
    ax[1].axvline(v, color='gray', ls='--', lw=.7); ax[1].text(v + .01, 2, lab, fontsize=8)
ax[1].set_ylim(-70, 8); ax[1].set_xlim(0, 1); ax[1].set_xlabel('$\\omega/\\pi$'); ax[1].set_ylabel('dB')
ax[1].set_title('$|H(e^{j\\omega})|$ (Hamming-windowed sinc)')
fig.tight_layout(); fig.savefig('../figures/fig_proto.pdf'); plt.close(fig)

# 2. DFT bank channel responses over [-pi, pi)
fig, ax = plt.subplots(figsize=(6.4, 2.3))
ww = np.linspace(-np.pi, np.pi, 2001)
n = np.arange(L)
for k in range(M):
    hk = h * np.exp(2j * np.pi * k * n / M)
    Hk = np.array([np.sum(hk * np.exp(-1j * x * n)) for x in ww])
    ax.plot(ww / np.pi, abs(Hk), color=cols[k], label=f'$k={k}$')
    ax.fill_between(ww / np.pi, abs(Hk), color=cols[k], alpha=.12)
for b in (-3 / 4, -1 / 4, 1 / 4, 3 / 4):
    ax.axvline(b, color='gray', ls=':', lw=.7)
ax.set_xlim(-1, 1); ax.set_xlabel('$\\omega/\\pi$'); ax.set_ylabel('$|H_k(e^{j\\omega})|$')
ax.set_title('4-channel DFT bank: channel $k$ centred at $2\\pi k/4$', fontsize=9)
ax.set_ylim(0, 1.32)
ax.legend(ncol=4, fontsize=7, loc='upper center', framealpha=0.9)
fig.tight_layout(); fig.savefig('../figures/fig_dft_resp.pdf'); plt.close(fig)

# 3. cosine bank band stacking
hs = sine_window(M); hq = np.load('../generated/pqmf_proto.npy')
fig, ax = plt.subplots(3, 1, figsize=(6.4, 5.4))
for k in range(M):
    lo, hi = k / M, (k + 1) / M
    for sgn in (1, -1):
        xs = np.array([lo, lo + .02, hi - .02, hi]) * sgn
        ax[0].fill(np.r_[xs, xs[::-1]], [0, 1, 1, 0, 0, 0, 0, 0], color=cols[k], alpha=.35 if sgn > 0 else .18)
    ax[0].text((k + .5) / M, 1.05, f'$k={k}$', ha='center', fontsize=8)
    ax[0].text(-(k + .5) / M, 1.05, f'$k={k}$', ha='center', fontsize=8, color='gray')
ax[0].set_xlim(-1, 1); ax[0].set_ylim(0, 1.3); ax[0].set_yticks([])
ax[0].set_title('ideal cosine bank, $M=4$: channel $k$ owns $\\pm[k\\pi/M,(k+1)\\pi/M]$', fontsize=9)
for a, proto, ttl in [(ax[1], hs, 'MDCT, sine window, $L=2M=8$'), (ax[2], hq, 'pseudo-QMF prototype, $L=8M=32$')]:
    Hk_, _ = cmfb_filters(proto, M)
    for k in range(M):
        ww2, Hr = freqz(Hk_[k], worN=4096, whole=True)
        ww2 = np.where(ww2 >= np.pi, ww2 - 2 * np.pi, ww2); o = np.argsort(ww2)
        mag = abs(Hr[o]) / np.max(abs(Hr))
        a.plot(ww2[o] / np.pi, 20 * np.log10(mag + 1e-9), color=cols[k])
    a.set_ylim(-60, 5); a.set_xlim(-1, 1); a.set_ylabel('dB'); a.set_title(ttl, fontsize=9)
    for b in np.arange(-4, 5) / 4: a.axvline(b, color='gray', ls=':', lw=.6)
ax[2].set_xlabel('$\\omega/\\pi$')
fig.tight_layout(); fig.savefig('../figures/fig_cos_bands.pdf'); plt.close(fig)

# 4. aliasing transfer functions A_l and distortion T for the pseudo-QMF prototype
def Afuncs(proto, phase):
    Hk_, Fk_ = cmfb_filters(proto, M, phase=phase)
    ww3 = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
    def resp(f, wv):
        nn = np.arange(len(f)); return np.exp(-1j * np.outer(wv, nn)) @ f
    A = []
    for l in range(M):
        A.append(sum(resp(Fk_[k], ww3) * resp(Hk_[k], ww3 - 2 * np.pi * l / M) for k in range(M)) / M)
    return ww3, A
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
for a, ph, ttl in [(ax[0], True, '$\\theta_k=(-1)^k\\pi/4$'), (ax[1], False, '$\\theta_k=0$')]:
    ww3, A = Afuncs(hq, ph)
    g = np.mean(abs(A[0]))
    a.plot(ww3 / np.pi, 20 * np.log10(abs(A[0]) / g), 'k', label='$|T|$ ($l=0$)')
    for l in range(1, M):
        a.plot(ww3 / np.pi, 20 * np.log10(abs(A[l]) / g + 1e-9), color=cols[l], label=f'$|A_{l}|$')
    a.set_title(ttl); a.set_xlabel('$\\omega/\\pi$'); a.set_xlim(0, 2); a.set_ylim(-90, 10)
    if ph:
        mac.add('FigAliasGood', r(max(20 * np.log10(abs(A[l]).max() / g) for l in range(1, M)), 1))
        mac.add('FigTripple', r(20 * np.log10(abs(A[0]).max() / abs(A[0]).min()), 3))
    else:
        mac.add('FigAliasBad', r(max(20 * np.log10(abs(A[l]).max() / g) for l in range(1, M)), 1))
ax[0].set_ylabel('dB (rel. mean $|T|$)'); ax[1].legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig('../figures/fig_alias.pdf'); plt.close(fig)

# 5. implied boundary extensions
N = 8
x = np.array([1.0, 2.0, 3.4, 4.0, 4.4, 5.0, 5.4, 6.2])
def ext(kind, nn):
    out = []
    for t in nn:
        if kind == 'DFT':
            out.append(x[t % N])
        elif kind == 'DCT-I':
            P = 2 * N - 2; tt = t % P; out.append(x[tt] if tt < N else x[P - tt])
        elif kind == 'DCT-II':
            P = 2 * N; tt = t % P; out.append(x[tt] if tt < N else x[P - 1 - tt])
        elif kind == 'DCT-IV':
            P = 4 * N; tt = t % P
            # [x, -x_rev, -x, x_rev]  (even at -1/2, odd at N-1/2)
            seg, i = divmod(tt, N)
            out.append([x[i], -x[N - 1 - i], -x[i], x[N - 1 - i]][seg])
    return np.array(out)
nn = np.arange(-N, 2 * N)
fig, ax = plt.subplots(4, 1, figsize=(6.4, 5.6), sharex=True)
for a, kind, note in zip(ax, ['DFT', 'DCT-I', 'DCT-II', 'DCT-IV'],
        ['periodic: jump at every block edge', 'even about the end samples (period $2N-2$)',
         'even about the half-sample points (period $2N$)', 'even at $n=-\\frac{1}{2}$, odd at $n=N-\\frac{1}{2}$ (period $4N$)']):
    e = ext(kind, nn)
    inside = (nn >= 0) & (nn < N)
    a.stem(nn[~inside], e[~inside], linefmt='C7-', markerfmt='C7o', basefmt='k-')
    a.stem(nn[inside], e[inside], linefmt='C0-', markerfmt='C0o', basefmt='k-')
    a.axvspan(-.5, N - .5, color='C0', alpha=.07)
    a.set_title(f'{kind}: {note}', fontsize=8.5); a.set_ylim(-7.5, 7.5)
ax[-1].set_xlabel('$n$ (blue: the $N=8$ samples actually given; grey: what the transform implicitly assumes)')
fig.tight_layout(); fig.savefig('../figures/fig_extensions.pdf'); plt.close(fig)

# 6. TDAC illustration: two overlapping MDCT blocks
M2 = 16; hh = sine_window(M2)
t = np.arange(3 * M2)
sig = np.sin(2 * np.pi * t / 40) + 0.4 * np.cos(2 * np.pi * t / 9) + 0.02 * t
def block_out(start):
    z = hh * sig[start:start + 2 * M2]
    X = mdct_direct(z)
    return hh * imdct_direct(X) * 2 / M2     # windowed, scaled IMDCT
o1 = np.full(3 * M2, np.nan); o2 = np.full(3 * M2, np.nan)
b1 = block_out(0); b2 = block_out(M2)
o1[:2 * M2] = b1; o2[M2:3 * M2] = b2
tot = np.nan_to_num(o1) + np.nan_to_num(o2)
fig, ax = plt.subplots(3, 1, figsize=(6.4, 4.6), sharex=True)
ax[0].plot(t, sig, 'k', lw=1); ax[0].set_title('input; blocks $[0,2M)$ and $[M,3M)$ overlap on $[M,2M)$', fontsize=8.5)
ax[0].axvspan(M2 - .5, 2 * M2 - .5, color='C2', alpha=.1)
ax[1].plot(t, o1, 'C0', label='block 1: windowed IMDCT (signal + odd/even time-aliased copies)')
ax[1].plot(t, o2, 'C1', label='block 2')
ax[1].axvspan(M2 - .5, 2 * M2 - .5, color='C2', alpha=.1); ax[1].set_ylim(-1.9, 1.3); ax[1].legend(fontsize=6.5, loc='lower left')
ax[2].plot(t, sig, 'k', lw=3, alpha=.25, label='input')
ax[2].plot(t[M2:2 * M2], tot[M2:2 * M2], 'C3', lw=1.2, label='overlap-add on $[M,2M)$')
ax[2].legend(fontsize=7); ax[2].set_xlabel('$n$')
ax[2].set_title('time-domain aliasing cancels in the overlap: exact reconstruction', fontsize=8.5)
mac.add('FigTDACerr', sci(abs(tot[M2:2 * M2] - sig[M2:2 * M2]).max()))
fig.tight_layout(); fig.savefig('../figures/fig_tdac.pdf'); plt.close(fig)
mac.save()
print(open('../generated/figs_macros.tex').read())

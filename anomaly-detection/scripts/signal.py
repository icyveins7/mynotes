"""The realistic 1D test signal used by Example 2 and the figures."""
import numpy as np

N = 640
SIGMA = 0.18
SEED = 7
# anomaly locations (sample index of the peak / centre)
SPIKE_AT = 95
BUMP_AT = 250
OSC_AT = 430
# well-chosen cutoff wavelength for this background
LC_GOOD = 90.0
LC_SMALL = 10.0
LC_LARGE = 280.0


def make_signal(seed=SEED):
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    bg = (2.0
          + 1.1 * np.sin(2 * np.pi * n / 420.0)
          + 0.55 * np.sin(2 * np.pi * n / 190.0 + 0.4)
          + 0.0012 * n)
    noise = rng.normal(0.0, SIGMA, size=N)
    spike = np.zeros(N)
    spike[SPIKE_AT] = 1.55
    # moderately wide Gaussian bump: wider than the spike, still narrower than L_c
    bump = 1.20 * np.exp(-0.5 * ((n - BUMP_AT) / 6.0) ** 2)
    env = np.exp(-0.5 * ((n - OSC_AT) / 11.0) ** 2)
    osc = 0.70 * np.sin(2 * np.pi * (n - OSC_AT) / 12.0) * env
    osc = osc - osc.mean()
    x = bg + noise + spike + bump + osc
    parts = dict(n=n, bg=bg, noise=noise, spike=spike, bump=bump, osc=osc, x=x)
    return parts

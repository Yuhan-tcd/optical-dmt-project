"""Synthetic optical IM/DD DMT channels for the experiments.

Each channel realization gives the gain-to-noise ratio of every data
subcarrier, g_i = |H(f_i)|**2 / noise_i, from three effects:

1. Electrical/optical component bandwidth: first-order low-pass rolloff,
   |H_bw(f)|**2 = 1 / (1 + (f / f_3dB)**2).
2. Chromatic-dispersion power fading in intensity-modulated, directly detected
   double-sideband links: |H_cd(f)|**2 = cos(pi * lambda**2 * D * L * f**2 / c)**2.
   This gives deep notches. A synthetic notch floor eps (set in the config in
   dB) keeps every g positive: fading = eps + (1 - eps) * cos(...)**2.
3. Noise that varies a little across frequency (log-normal ripple in dB).

All observations are synthetic. Random parameters are drawn per realization
from the ranges in the config, so different seeds give independent channels.
The physical band is fixed; a larger n samples the same band more densely.

g_i is the SNR per unit allocated energy (actual SNR = g_i * E_i), and the
channel is assumed perfectly known at the transmitter. Both factors above are
power ratios already, so they are multiplied, not squared again.
"""

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0  # m/s
WAVELENGTH = 1550e-9            # m
DISPERSION = 17e-6              # s/m^2, i.e. 17 ps/(nm km) for standard fibre


def subcarrier_frequencies(n, max_freq_ghz):
    """Electrical frequencies of the n data subcarriers in GHz, shape (n,)."""
    return np.arange(1, n + 1) / n * max_freq_ghz


def make_channel(n, seed, channel):
    """Draw one channel realization.

    n: number of data subcarriers.
    seed: integer or sequence of integers for np.random.default_rng.
    channel: dict of parameter ranges (see configs/*.json).
    Returns (g, params): g has shape (n,), all finite and positive; params
    records the drawn values so a case can be reproduced and plotted.
    """
    rng = np.random.default_rng(seed)
    f3db_ghz = rng.uniform(*channel["f3db_ghz"])
    fibre_km = rng.uniform(*channel["fibre_km"])
    snr0_db = rng.uniform(*channel["snr0_db"])

    f_ghz = subcarrier_frequencies(n, channel["max_freq_ghz"])
    bandwidth = 1.0 / (1.0 + (f_ghz / f3db_ghz) ** 2)
    phase = (np.pi * WAVELENGTH**2 * DISPERSION * fibre_km * 1e3
             * (f_ghz * 1e9) ** 2 / SPEED_OF_LIGHT)
    eps = 10 ** (-channel["notch_floor_db"] / 10)
    fading = eps + (1 - eps) * np.cos(phase) ** 2
    noise = 10 ** (rng.normal(0.0, channel["noise_ripple_db"], size=n) / 10)

    g = 10 ** (snr0_db / 10) * bandwidth * fading / noise
    params = {"f3db_ghz": f3db_ghz, "fibre_km": fibre_km, "snr0_db": snr0_db}
    return g, params


def db_to_ratio(value_db):
    """Convert a power ratio in dB to linear scale, e.g. a 9.8 dB gap -> 9.55."""
    return 10 ** (value_db / 10)


def case_seed(split_seed, n, case):
    """Seed for one (split, size, case); splits use different base seeds."""
    return [split_seed, n, case]

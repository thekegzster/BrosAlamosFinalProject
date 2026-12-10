"""
shocks.py
Generating shocks with the team's generator, and turning shocks into features.

Needs basis_functions.py and generate_time_series.py in the same folder.
catch22 features need the pycatch22 package.
"""
import importlib
import os
import sys
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert

# Windows + Anaconda: torch and numpy each load their own Intel OpenMP, which kills
# the Jupyter kernel ("OMP: Error #15"). This lets both load.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_HERE = Path(__file__).resolve().parent
PROJECT_DIR = _HERE if (_HERE / "generate_time_series.py").exists() else _HERE.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

NAMES = ("decayed_sine", "morlet_wavelet", "sawtooth", "rbf")
SHORT = {"decayed_sine": "sine", "morlet_wavelet": "morlet", "sawtooth": "saw", "rbf": "rbf"}
SAMPLE_RATE = 32_768
TS_LENGTH = 9_000


# ------------------------------------------------------------------ generator
# Load the generator: the copies next to this file first (they have the fixed and
# balanced modes), else an installed gen_srs_public package.
def _import_generator():
    if (PROJECT_DIR / "generate_time_series.py").exists():
        # generate_time_series.py does `from .basis_functions import ...`, so it must
        # be loaded as part of a package. Make a throwaway package over the folder.
        if "_capstone_gen" not in sys.modules:
            pkg = types.ModuleType("_capstone_gen")
            pkg.__path__ = [str(PROJECT_DIR)]
            sys.modules["_capstone_gen"] = pkg
        bf = importlib.import_module("_capstone_gen.basis_functions")
        gts = importlib.import_module("_capstone_gen.generate_time_series")
        return bf, gts
    from gen_srs_public.Data import basis_functions as bf
    from gen_srs_public.Data import generate_time_series as gts
    return bf, gts


# Default per-type settings (same as GenerateData.ipynb)
DEFAULT_OPTIONS = {
    "decayed_sine": {"freq_range": (10, 4_096), "decay_range": (2.0, 100.0)},
    "morlet_wavelet": {"freq_range": (10, 4_096), "damp_range": (0.01, 10.0)},
    "sawtooth": {},
    "rbf": {"frac_range": (1.5, 25.0), "decay_frac": 0.01},
}


# Generator settings: per-type parameter ranges, amplitude, noise, bases per shock and mode.
@dataclass(frozen=True)
class GeneratorSettings:
    options: dict = field(default_factory=lambda: DEFAULT_OPTIONS)
    amp_range: tuple = (0.25, 10.0)
    noise_std_range: tuple = (0.005, 0.05)
    max_bases_per_shock: int = 10
    start_frac_range: tuple = (0.0, 0.75)
    mode: str = "random"            # "random" (original), "fixed", "balanced"
    fixed_bases_per_shock: int = 8


# Generate n_shocks peak-normalized shocks for a mix. Returns (X, basis counts per shock).
def generate(settings: GeneratorSettings, probabilities, n_shocks, seed):
    import torch
    bf, gts = _import_generator()
    torch.manual_seed(int(seed))
    gcfg = bf.BasisGeneratorConfig(device="cpu", ts_length=TS_LENGTH, sample_rate=SAMPLE_RATE,
                                   amp_range=settings.amp_range,
                                   noise_std_range=settings.noise_std_range,
                                   fixed_noise_std=False, noise_device="cpu")
    p = np.asarray(probabilities, dtype=float)
    p = p / p.sum()
    bcfg = bf.BasisSetConfig(generator=gcfg, names=NAMES,
                             probabilities=tuple(float(x) for x in p),
                             options={k: settings.options[k] for k in NAMES})
    scfg = gts.ShockGenerationConfig(num_shocks=int(n_shocks),
                                     max_bases_per_shock=settings.max_bases_per_shock,
                                     start_frac_range=settings.start_frac_range,
                                     mode=settings.mode,
                                     fixed_bases_per_shock=settings.fixed_bases_per_shock)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # "probabilities don't sum to 1" float noise
        res = gts.generate_shocks(scfg, bcfg, verbose=False)
    return res.shocks.cpu().numpy().astype(np.float64), res.basis_counts.cpu().numpy()


# Mix as text, e.g. '0.25 / 0.25 / 0.50 / 0.00'.
def label(p):
    return " / ".join(f"{x:.2f}" for x in p)


# ------------------------------------------------------------------ our 25 scalar features
# Same formulas as shock_features.py, computed for all shocks at once.
FEATURE_COLUMNS = ["log_energy", "central_time", "rms_duration", "temporal_skewness", "temporal_kurtosis",
                   "rms_amplitude", "crest_factor", "t_energy_05", "energy_duration_90", "rise_fraction",
                   "decay_rate", "zero_cross_rate", "dc_fraction", "value_kurtosis", "peak_freq",
                   "spectral_centroid", "spectral_bandwidth", "spectral_skewness", "spectral_kurtosis",
                   "spectral_rolloff95", "spectral_flatness", "harmonic_ratio", "time_bandwidth",
                   "cycles_in_duration", "noise_std_est"]
# The 20 used for the NN method: drops amplitude, start time and noise level.
CHARLIE20 = [c for c in FEATURE_COLUMNS
             if c not in ("log_energy", "rms_amplitude", "central_time", "t_energy_05", "noise_std_est")]


# Noise variance per shock: mean power of the quietest 10% of 256-sample blocks.
def _noise_var(X, block=256, frac=0.1):
    N, L = X.shape
    n = L // block
    if n < 2:
        return np.zeros(N)
    v = np.sort((X[:, :n * block].reshape(N, n, block) ** 2).mean(axis=2), axis=1)
    return v[:, :max(1, int(n * frac))].mean(axis=1)


# Weighted centroid, spread, skewness and kurtosis along an axis, row by row.
def _weighted_moments(W, axis):
    total = W.sum(axis=1)
    ok = total > 0
    P = W / np.where(ok, total, 1.0)[:, None]
    mu = P @ axis
    d = axis[None, :] - mu[:, None]
    Pd2 = P * d
    Pd2 *= d                                   # P*d^2 (multiplications, not slow pow)
    var = Pd2.sum(axis=1)
    m3 = np.einsum("ij,ij->i", Pd2, d)
    d *= d
    m4 = np.einsum("ij,ij->i", Pd2, d)
    sd = np.sqrt(var)
    safe = np.where(sd > 0, sd, 1.0)
    skew = np.where(sd > 0, m3 / safe ** 3, np.nan)
    kurt = np.where(sd > 0, m4 / safe ** 4, np.nan)
    sd = np.where(sd > 0, sd, 0.0)
    nan = np.full(len(W), np.nan)
    return (np.where(ok, mu, nan), np.where(ok, sd, nan),
            np.where(ok, skew, nan), np.where(ok, kurt, nan))


# Power within +/- half bins of each index, read off a cumulative spectrum.
def _band_power(CS, idx, n, half=2):
    lo = np.clip(idx - half, 0, n)
    hi = np.clip(idx + half + 1, 0, n)
    hi = np.maximum(hi, lo)
    r = np.arange(len(idx))
    return CS[r, hi] - CS[r, lo]


# The 25 scalar features for a block of shocks (vectorized).
def _features_chunk(X, fs, denoise):
    X = np.asarray(X, dtype=np.float64)
    N, L = X.shape
    r = np.arange(N)
    t = np.arange(L) / fs
    noise_var = _noise_var(X) if denoise else np.zeros(N)

    # temporal moments
    W = np.clip(X ** 2 - noise_var[:, None], 0, None)
    E = W.sum(axis=1) / fs
    T, D, S, K = _weighted_moments(W, t)

    # energy window
    C = np.cumsum(W, axis=1)
    last = C[:, -1]
    C = np.where(last[:, None] > 0, C / np.where(last > 0, last, 1.0)[:, None], np.linspace(0, 1, L)[None, :])
    i05 = (C < 0.05).sum(axis=1)
    i95 = np.maximum((C < 0.95).sum(axis=1), i05 + 2)
    end = np.minimum(i95, L)
    j = np.arange(L)[None, :]
    M = (j >= i05[:, None]) & (j < end[:, None])
    n_seg = M.sum(axis=1)

    peak_idx = np.abs(X).argmax(axis=1)
    peak = np.abs(X[r, peak_idx])
    with np.errstate(divide="ignore", invalid="ignore"):
        rms_amp = np.where(D > 0, np.sqrt(E / np.where(D > 0, D, 1.0)), np.nan)
    win_len = (i95 - i05) / fs

    # shape inside the energy window
    sb = np.signbit(X)
    Mpair = M[:, :-1] & M[:, 1:]
    zc = ((sb[:, 1:] != sb[:, :-1]) & Mpair).sum(axis=1)
    zcr = np.where(win_len > 0, zc / np.where(win_len > 0, win_len, 1.0), np.nan)
    seg = np.where(M, X, 0.0)
    dc_fraction = np.abs(seg.sum(axis=1)) / (np.abs(seg).sum(axis=1) + 1e-12)
    mean_seg = seg.sum(axis=1) / np.maximum(n_seg, 1)
    segc = np.where(M, X - mean_seg[:, None], 0.0)
    m2 = (segc ** 2).sum(axis=1) / np.maximum(n_seg, 1)
    m4 = np.einsum("ij,ij->i", segc ** 2, segc ** 2) / np.maximum(n_seg, 1)
    value_kurt = m4 / (m2 ** 2 + 1e-12)
    rise_fraction = (peak_idx - i05) / (i95 - i05)

    # envelope decay after the peak (least-squares slope of log envelope)
    env = np.abs(hilbert(X, axis=1))
    tail_end = np.minimum(np.maximum(i95, peak_idx + 8), L)
    Mt = (j >= peak_idx[:, None]) & (j < tail_end[:, None])
    nt = Mt.sum(axis=1)
    le = np.log(env + 1e-12)
    ntd = np.maximum(nt, 1)
    tm = (Mt * t[None, :]).sum(axis=1) / ntd
    lm = (Mt * le).sum(axis=1) / ntd
    tc = np.where(Mt, t[None, :] - tm[:, None], 0.0)
    slope = (tc * np.where(Mt, le - lm[:, None], 0.0)).sum(axis=1) / np.maximum((tc ** 2).sum(axis=1), 1e-300)
    decay_rate = np.where(nt >= 8, -slope, np.nan)

    # spectral moments
    F = np.fft.rfft(X, axis=1)
    f = np.fft.rfftfreq(L, 1 / fs)
    P = np.clip(np.abs(F) ** 2 - L * noise_var[:, None], 0, None)
    fc, bw, f_skew, f_kurt = _weighted_moments(P, f)
    kpk = P.argmax(axis=1)
    f_peak = f[kpk]
    cP = np.cumsum(P, axis=1)
    tot = cP[:, -1]
    ridx = (cP / np.where(tot > 0, tot, 1.0)[:, None] < 0.95).sum(axis=1)
    rolloff = np.where(tot > 0, f[np.minimum(ridx, len(f) - 1)], np.nan)
    Pn = P[:, 1:] + 1e-20
    flatness = np.exp(np.log(Pn).mean(axis=1)) / Pn.mean(axis=1)
    nP = P.shape[1]
    CS = np.concatenate([np.zeros((N, 1)), cP], axis=1)
    p1 = _band_power(CS, kpk, nP)
    harm = np.where(kpk > 0, (_band_power(CS, 2 * kpk, nP) + _band_power(CS, 3 * kpk, nP)) / (p1 + 1e-20), np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        crest = np.where((rms_amp != 0) & ~np.isnan(rms_amp), peak / rms_amp,
                         np.where(np.isnan(rms_amp), np.nan, np.nan))
    return pd.DataFrame({
        "log_energy": np.log10(E + 1e-20), "central_time": T, "rms_duration": D,
        "temporal_skewness": S, "temporal_kurtosis": K, "rms_amplitude": rms_amp,
        "crest_factor": crest, "t_energy_05": i05 / fs, "energy_duration_90": win_len,
        "rise_fraction": rise_fraction, "decay_rate": decay_rate, "zero_cross_rate": zcr,
        "dc_fraction": dc_fraction, "value_kurtosis": value_kurt, "peak_freq": f_peak,
        "spectral_centroid": fc, "spectral_bandwidth": bw, "spectral_skewness": f_skew,
        "spectral_kurtosis": f_kurt, "spectral_rolloff95": rolloff, "spectral_flatness": flatness,
        "harmonic_ratio": harm, "time_bandwidth": D * bw, "cycles_in_duration": D * f_peak,
        "noise_std_est": np.sqrt(noise_var),
    })[FEATURE_COLUMNS]


# The 25 scalar features for every shock, computed in chunks.
def scalar_features(X, fs=SAMPLE_RATE, denoise=True, chunk=100):
    X = np.asarray(X, dtype=np.float64)
    parts = [_features_chunk(X[i:i + chunk], fs, denoise) for i in range(0, len(X), chunk)]
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ Sam's features
# Noise-robust zero-crossing rate and spike ratio (formerly zcr_sa_features.py).

# Scale each shock so its peak magnitude is 1 (so the features also work on unnormalized shocks).
def _peak_normalize(X):
    X = np.asarray(X, dtype=np.float64)
    peak = np.abs(X).max(axis=1, keepdims=True)
    return X / np.where(peak == 0, 1.0, peak)


# Noise level per shock: the q-th percentile of the RMS of win-sample windows.
def _noise_sigma(X, win=64, q=10):
    N, L = X.shape
    n_win = L // win
    W = X[:, :n_win * win].reshape(N, n_win, win)
    return np.percentile(np.sqrt((W ** 2).mean(axis=2)), q, axis=1)


# Replace each 0 in a (-1, 0, +1) array with the most recent nonzero value; leading zeros stay 0.
def _hold_last_state(s):
    idx = np.where(s != 0, np.arange(s.shape[1]), 0)
    idx = np.maximum.accumulate(idx, axis=1)        # index of the last nonzero so far
    return np.take_along_axis(s, idx, axis=1)


# Zero-crossing rate that ignores crossings inside the noise, in Hz.
# k_sigma: dead-band half-width in noise levels; h_max: the band is never wider than this share of the peak.
def zcr_features(X, fs, k_sigma=5.0, win=64, q=10, h_max=0.5):
    X = _peak_normalize(X)
    h = np.minimum(k_sigma * _noise_sigma(X, win, q), h_max)[:, None] + 1e-12   # dead band per shock
    s = np.where(X > h, 1, np.where(X < -h, -1, 0)).astype(np.int8)            # side of the band
    state = _hold_last_state(s)                     # samples inside the band keep the last side
    n_cross = (state[:, 1:] * state[:, :-1] == -1).sum(axis=1)
    above = np.abs(X) > h                           # active region: first to last sample outside the band
    any_above = above.any(axis=1)
    first = np.argmax(above, axis=1)
    last = X.shape[1] - 1 - np.argmax(above[:, ::-1], axis=1)
    span = np.where(any_above, last - first + 1, 1)
    return {"n_cross": n_cross, "zcr_hz": 0.5 * n_cross * fs / span,
            "active_frac": any_above * span / X.shape[1]}


# Spike ratio: largest one-sample step vs. the p-th percentile step (log10; < 0.3 smooth, > 1 abrupt).
def abruptness_features(X, p=99):
    a = np.abs(np.diff(_peak_normalize(X), axis=1))
    j_max = a.max(axis=1)
    return {"jump_frac": j_max, "log_spike_ratio": np.log10(j_max / (np.percentile(a, p, axis=1) + 1e-12))}


# Sam's two features used by the NN method: log zero-crossing rate and log spike ratio.
def zcr_sa_features(X):
    out = []
    for chunk in np.array_split(X, max(1, len(X) // 250)):   # chunks keep memory low
        z = zcr_features(chunk, SAMPLE_RATE)
        a = abruptness_features(chunk)
        out.append(pd.DataFrame({"log_zcr": np.log10(z["zcr_hz"] + 1.0),
                                 "log_spike_ratio": a["log_spike_ratio"]}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ catch22
# catch22 for a list of shocks (one worker's share).
def _c22_chunk(rows):
    import pycatch22
    out = []
    for x in rows:
        r = pycatch22.catch22_all(x.tolist())
        out.append(r["values"])
    return out, r["names"]


# All 22 catch22 features per shock (pycatch22).
def catch22_features(X, n_jobs=1):
    chunks = np.array_split(X, max(1, len(X) // 100))
    if n_jobs == 1:
        res = [_c22_chunk(c) for c in chunks]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(_c22_chunk)(c) for c in chunks)
    names = res[0][1]
    return pd.DataFrame([v for vals, _ in res for v in vals], columns=names)


# The only catch22 features Sam's final9 / final14 use. Computing just these is
# ~4.5 ms per shock instead of ~19 ms for all 22.
C22_SELECTED = ["DN_OutlierInclude_n_001_mdrmd", "CO_Embed2_Dist_tau_d_expfit_meandiff",
                "PD_PeriodicityWang_th0_01"]


# The 3 selected catch22 features for a list of shocks.
def _c22sel_chunk(rows):
    import pycatch22
    fns = [getattr(pycatch22, n) for n in C22_SELECTED]
    return [[f(x.tolist()) for f in fns] for x in rows]


# Only the 3 catch22 features in C22_SELECTED (used by final9/final14).
def catch22_selected_features(X, n_jobs=1):
    chunks = np.array_split(X, max(1, len(X) // 100))
    if n_jobs == 1:
        res = [_c22sel_chunk(c) for c in chunks]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(_c22sel_chunk)(c) for c in chunks)
    return pd.DataFrame([v for r in res for v in r], columns=C22_SELECTED)



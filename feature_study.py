"""
single-file version of Sam's capstone work
same order as demo_notebook.ipynb:

  1. The two features I developed + regression test
  2. Generator, perturbations, sensitivity, select_features      
  3. Parameter-recovery study + ExtraTrees forward selection      
  4. gap-based forward selection            
  5. Gap validation: known-value checks, planted contamination
"""
import os
import sys
import time
import pickle
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.spatial.distance import cdist
FS = 32768          
SAMPLE_RATE = FS
# cache helpers
def save_pkl(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# Section 1: Regression + zcr, sa feature implementation
NAMES = ("decayed_sine", "morlet_wavelet", "sawtooth", "rbf")
BASE = dict(
    probs=(0.25, 0.25, 0.25, 0.25),     
    max_bases=10,                        
    start_frac_range=(0.0, 0.75),       
    amp_range=(0.25, 10.0),              
    noise_std_range=(0.005, 0.05),       
    fixed_noise_std=False,
    ds_freq=(2, 6000), ds_decay=(2.0, 100.0),       
    mo_freq=(2, 6000), mo_damp=(0.01, 10.0),        
    rbf_frac=(1.5, 25.0), rbf_decay_frac=0.01,      
)

def add_repo_to_path():
    """
    Search upward from the working folder for the folder that contains
    gen_srs_public, and put it on sys.path
    """
    here = Path.cwd().resolve()
    for parent in [here, *here.parents]:
        if (parent / "gen_srs_public").is_dir():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise FileNotFoundError(f"gen_srs_public not found above {here}")

def _generator_imports():
    """
    Import gen_srs_public so this module can be imported before the
    repo is on the path
    """
    try:
        import torch
        from gen_srs_public.Data.basis_functions import BasisGeneratorConfig, BasisSetConfig
        from gen_srs_public.Data.generate_time_series import ShockGenerationConfig, generate_shocks
    except ImportError:
        add_repo_to_path()
        import torch
        from gen_srs_public.Data.basis_functions import BasisGeneratorConfig, BasisSetConfig
        from gen_srs_public.Data.generate_time_series import ShockGenerationConfig, generate_shocks
    return torch, BasisGeneratorConfig, BasisSetConfig, ShockGenerationConfig, generate_shocks

def generate(over=None, n_shocks=500, seed=0):

    unknown = set(over or {}) - set(BASE)
    if unknown:
        raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
    p = {**BASE, **(over or {})}

    torch, GenCfg, SetCfg, ShockCfg, generate_shocks = _generator_imports()
    torch.manual_seed(seed)

    gcfg = GenCfg(
        device="cpu", ts_length=9_000, sample_rate=FS,
        amp_range=p["amp_range"], noise_std_range=p["noise_std_range"],
        fixed_noise_std=p["fixed_noise_std"], noise_device="cpu")
    options = {
        "decayed_sine":   {"freq_range": p["ds_freq"], "decay_range": p["ds_decay"]},
        "morlet_wavelet": {"freq_range": p["mo_freq"], "damp_range": p["mo_damp"]},
        "sawtooth": {},
        "rbf": {"frac_range": p["rbf_frac"], "decay_frac": p["rbf_decay_frac"]},
    }
    bcfg = SetCfg(generator=gcfg, names=NAMES,
                  probabilities=tuple(float(x) for x in p["probs"]),
                  options=options)
    scfg = ShockCfg(num_shocks=n_shocks, max_bases_per_shock=p["max_bases"],
                    start_frac_range=p["start_frac_range"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      
        res = generate_shocks(scfg, bcfg, verbose=False)
    return res.shocks.cpu().numpy().astype(np.float64)

MY_FEATURES = ["log_zcr", "log_spike_ratio"]

def _peak_normalize(X):
    """
    Scale shocks to |1|
    """
    X = np.asarray(X, dtype = np.float64)
    peak = np.abs(X).max(axis = 1, keepdims = True)
    return X / np.where(peak == 0, 1.0, peak) #to avoid dividing by 0

def estimate_noise_sigma(X, win = 64, q = 10):
    """
    noise level estimate function
    goal: cut the shock into windows (win = samples per window) and compute RMS
    to find typical size and taking (q = 10) 10% RMS as noise level
    """
    N, L = X.shape
    #num windows equal to sample size over samples per window
    #number of desired windows influences win, number of windows influences q
    n_win = L // win 
    #drop odd samples, reshape to (N, windows, win)
    W = X[:, : n_win * win].reshape(N, n_win, win)
    rms = np.sqrt((W ** 2).mean(axis = 2))
    return np.percentile(rms, q, axis = 1) # "qth" lowest rms score of the shock's(X's) windows

def _hold_last_state(s):
    """
    s is (N, L) of (-1, 0, +1), 0 being within dead band(returned rms)
    next stuff is hard to understand, so i pasted explanation

    Replace each 0 with the most recent nonzero value, so the signal "remembers"
    which side it was last on. Leading zeros (before the first nonzero) stay 0.

    Trick: for each position, find the index of the last nonzero entry so far
    (np.maximum.accumulate), then look the value up at that index.
    """
    # where s is nonzero keep index, else 0 
    idx = np.where(s != 0, np.arange(s.shape[1]), 0)
    # running maximum = idx of last nonzero so far
    idx = np.maximum.accumulate(idx, axis = 1)
    #fetch remembered values
    return np.take_along_axis(s, idx, axis = 1)

def zcr_features(X, fs, k_sigma = 5.0, win = 64, q =10, h_max = 0.5):
    """ 
    compute a noise-ignorant zero-cross-rate feature per shock
    fs: SAMPLE_RATE
    k_sigma: dead band half-width in noise levels, larger = stricter

    h_max : maximum ignorance level: h = 0.5, up to 50% of the maximum peak can be ignored,
    which prevents a full-window wave from inflating the noise rating

    returns dict of N length arrays:
        n_cross : number of clear sign changes
        zcr_hz  : dominant frequency estimate in Hz
        active_frac : fraction of the window between the first and last clear sign changes
    """
    X = _peak_normalize(X)
    # 1: dead band half-width per shock, (N, 1)
    h = h = np.minimum(k_sigma * estimate_noise_sigma(X, win, q), h_max)[:, None] + 1e-12
    # 2: label each sample (-1,0,1)
    s = np.where(X > h, 1, np.where(X < -h, -1, 0)).astype(np.int8)
    # 3: let band samples inherit last sign, then flip count
    state = _hold_last_state(s)
    #adjacent samples multiply to -1 when sign flips
    n_cross = (state[:, 1:] * state[:, :-1] == -1).sum(axis = 1)

    # 4: active region between first and last significant sample
    above = np.abs(X) > h #boolean above (N, L)
    any_above = above.any(axis = 1)
    first = np.argmax(above, axis = 1) #first true
    last = X.shape[1] - 1 - np.argmax(above[:, :: -1], axis = 1) #last true
    span = np.where(any_above, last - first + 1, 1) #active length in samples
    # 5: convert to Hz
    zcr_hz = 0.5 * n_cross * fs / span
    return {
        "n_cross" : n_cross,
        "zcr_hz" : zcr_hz,
        "active_frac" : any_above * span / X.shape[1],
    }

# Compare the biggest step/(uniquely abrupt step) to a high percentile - step inside the same shock 
def abruptness_features(X, p = 99):
    """  
    X : (N,L)
    p : turnable, identifies what percent of the step sizes count as a "high percentile step"

    returns dict of N length arrays:
        jump_frac: biggest one-sample step in normalized shock
        log_spike_ratio : ratio of the biggest one-sample step to the p-th percentile step
                        log10(bs/pps) - <0.3 is smooth, >1 is abrupt
    """
    X = _peak_normalize(X)
    # ignore direction, take size of each one-sample change
    a = np.abs(np.diff(X, axis = 1))
    #biggest step per shock
    j_max = a.max(axis = 1)
    ref = np.percentile(a, p, axis = 1)
    return {
        "jump_frac" : j_max, #normalizing counts as dividing by peak
        "log_spike_ratio": np.log10(j_max / (ref + 1e-12)) #doesnt divide by zero if shock is flat
    }

def my_extract_features(X, fs=FS, k_sigma=5.0, h_max=0.5, p=99, **_ignored):
    """
    Same call signature as shock_features.extract_features.
    Returns a DataFrame, one row per shock, columns = MY_FEATURES
    **_ignored swallows any extra keyword his code might pass
    """
    X = np.asarray(X, dtype=float)

    z = pd.DataFrame(zcr_features(X, fs, k_sigma=k_sigma, h_max=h_max))
    a = pd.DataFrame(abruptness_features(X, p=p))

    return pd.DataFrame({
        "log_zcr": np.log10(z["zcr_hz"].to_numpy() + 1.0),
        "log_spike_ratio": a["log_spike_ratio"].to_numpy(),
    })

# regression test
# Each dataset -> 5x5 histogram of (zero-cross rate, spike ratio) -> ridge -> 4 mix shares.
ZCR_EDGES = np.linspace(0.0, 3.8, 6)      # 5 bins on log10(zcr_hz + 1)
ABR_EDGES = np.linspace(0.0, 2.8, 6)      # 5 bins on log_spike_ratio

def random_mix(rng, k=4):
    """
    Random process mix: pick 1..k processes, split 1.0 between them at random
    """
    m = rng.integers(1, k + 1)
    active = rng.choice(k, size=m, replace=False)
    pi = np.zeros(k)
    pi[active] = rng.dirichlet(np.ones(m))
    return pi

def dataset_summary(X, fs=FS, k_sigma=5.0, h_max=0.5, p=99):
    """
    (n_shocks, 9000) -> 25 cell fractions of the (ZCR, abruptness) grid
    """
    z = zcr_features(X, fs, k_sigma=k_sigma, h_max=h_max)["zcr_hz"]
    a = abruptness_features(X, p=p)["log_spike_ratio"]
    zl = np.clip(np.log10(z + 1), ZCR_EDGES[0], ZCR_EDGES[-1])
    al = np.clip(a, ABR_EDGES[0], ABR_EDGES[-1])
    H, _, _ = np.histogram2d(zl, al, bins=[ZCR_EDGES, ABR_EDGES])
    return (H / H.sum()).ravel()

def simulate_summaries(n_datasets, seed, n_shocks=500, verbose=True):
    """
    Generate datasets with random known mixes; return (summaries, true mixes)
    """
    rng = np.random.default_rng(seed)
    S, PI = [], []
    for i in range(n_datasets):
        pi = random_mix(rng)
        X = generate({"probs": tuple(float(x) for x in pi)}, n_shocks=n_shocks, seed=seed + i)
        S.append(dataset_summary(X))
        PI.append(pi)
        if verbose and (i + 1) % 10 == 0:
            print(f"{i + 1}/{n_datasets}")
    return np.array(S), np.array(PI)

def to_simplex(P):
    """
    Clip negatives to 0 and rescale each row to sum to 1
    """
    P = np.clip(P, 0.0, None)
    s = P.sum(axis=1, keepdims=True)
    return P / np.where(s == 0, 1.0, s)

def mix_accuracy(pred, true):
    """
    1 - half the total absolute error across the four shares
    """
    return 1.0 - 0.5 * np.abs(np.asarray(pred) - np.asarray(true)).sum(axis=-1)

def fit_mix_regression(S_train, pi_train, S_test, pi_test):
    """
    Ridge regression summaries -> mix, Returns model, predictions, accuracy, baseline accuracy
    """
    from sklearn.linear_model import RidgeCV
    model = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(S_train, pi_train)
    pred = to_simplex(model.predict(S_test))
    base = to_simplex(np.tile(pi_train.mean(axis=0), (len(pi_test), 1)))
    return model, pred, mix_accuracy(pred, pi_test), mix_accuracy(base, pi_test)

# SECTION 2: perturbations, sensitivity alg, select_features

# Charlie's 25 features (from shock_features.py), needed because the library holds both extractors
SCALE_FEATURES = ["log_energy", "rms_amplitude", "peak_abs"]
SHIFT_FEATURES = ["central_time", "t_energy_05"]

def _weighted_moments(w, axis):
    """
    Centroid, std, skewness, kurtosis of `axis` weighted by nonneg `w`
    """
    total = w.sum()
    if total <= 0:
        return np.nan, np.nan, np.nan, np.nan
    p = w / total
    mu = p @ axis
    d = axis - mu
    var = p @ d**2
    sd = np.sqrt(var)
    if sd == 0:
        return mu, 0.0, np.nan, np.nan
    return mu, sd, (p @ d**3) / sd**3, (p @ d**4) / sd**4

def estimate_noise_var(x, block=256, frac=0.1):
    """
    Noise variance from the quietest blocks
    """
    n = len(x) // block
    if n < 2:
        return 0.0
    v = np.sort((x[: n * block].reshape(n, block) ** 2).mean(axis=1))
    return float(v[: max(1, int(n * frac))].mean())

def _band_power(P, idx, half=2):
    lo, hi = max(idx - half, 0), min(idx + half + 1, len(P))
    return P[lo:hi].sum() if lo < hi else 0.0

def shock_features(x, fs=SAMPLE_RATE, denoise=True):
    """
    Charlies 20 simple scalar feature implementation
    """
    x = np.asarray(x, dtype=np.float64)
    L = len(x)
    t = np.arange(L) / fs
    noise_var = estimate_noise_var(x) if denoise else 0.0

    # ---- temporal moments (Smallwood): weights = x^2 minus noise floor
    w = np.clip(x**2 - noise_var, 0, None)
    E = w.sum() / fs                                   # energy  ∫x² dt
    T, D, S, K = _weighted_moments(w, t)               # central time, RMS duration, skew, kurt

    # ---- energy window (5%..95% cumulative energy)
    c = np.cumsum(w)
    c = c / c[-1] if c[-1] > 0 else np.linspace(0, 1, L)
    i05, i95 = np.searchsorted(c, 0.05), np.searchsorted(c, 0.95)
    i95 = max(i95, i05 + 2)
    seg = x[i05:i95]

    peak_idx = int(np.argmax(np.abs(x)))
    peak = abs(x[peak_idx])
    rms_amp = np.sqrt(E / D) if D > 0 else np.nan     # Smallwood RMS amplitude
    win_len = (i95 - i05) / fs

    # ---- shape inside the energy window
    zc = np.count_nonzero(np.diff(np.signbit(seg)))
    zcr = zc / win_len if win_len > 0 else np.nan      # zero crossings per second
    dc_fraction = abs(seg.sum()) / (np.abs(seg).sum() + 1e-12)   # ~1 one-sided pulse, ~0 oscillation
    seg_c = seg - seg.mean()
    value_kurt = np.mean(seg_c**4) / (np.mean(seg_c**2) ** 2 + 1e-12)  # sine≈1.5, ramp≈1.8, pulse high
    rise_fraction = (peak_idx - i05) / (i95 - i05)     # 0 = instant attack, 0.5 = symmetric

    # envelope decay after the peak: slope of log envelope (1/s)
    env = np.abs(hilbert(x))
    tail = slice(peak_idx, max(i95, peak_idx + 8))
    te, le = t[tail], np.log(env[tail] + 1e-12)
    decay_rate = -np.polyfit(te, le, 1)[0] if len(te) >= 8 else np.nan

    # ---- spectral moments: weights = |X(f)|^2 minus white-noise floor
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(L, 1 / fs)
    P = np.clip(np.abs(X) ** 2 - L * noise_var, 0, None)
    fc, bw, f_skew, f_kurt = _weighted_moments(P, f)
    kpk = int(np.argmax(P))
    f_peak = f[kpk]
    cP = np.cumsum(P)
    rolloff95 = f[np.searchsorted(cP / cP[-1], 0.95)] if cP[-1] > 0 else np.nan
    Pn = P[1:] + 1e-20
    flatness = np.exp(np.mean(np.log(Pn))) / np.mean(Pn)
    # harmonic content: power near 2f0 and 3f0 relative to f0 (sawtooth has strong harmonics)
    p1 = _band_power(P, kpk)
    harm = (_band_power(P, 2 * kpk) + _band_power(P, 3 * kpk)) / (p1 + 1e-20) if kpk > 0 else np.nan

    return {
        # temporal moments
        "log_energy": np.log10(E + 1e-20),
        "central_time": T,
        "rms_duration": D,
        "temporal_skewness": S,
        "temporal_kurtosis": K,
        "rms_amplitude": rms_amp,
        # amplitude / shape
        "crest_factor": peak / rms_amp if rms_amp else np.nan,
        "t_energy_05": i05 / fs,
        "energy_duration_90": win_len,
        "rise_fraction": rise_fraction,
        "decay_rate": decay_rate,
        "zero_cross_rate": zcr,
        "dc_fraction": dc_fraction,
        "value_kurtosis": value_kurt,
        # spectral
        "peak_freq": f_peak,
        "spectral_centroid": fc,
        "spectral_bandwidth": bw,
        "spectral_skewness": f_skew,
        "spectral_kurtosis": f_kurt,
        "spectral_rolloff95": rolloff95,
        "spectral_flatness": flatness,
        "harmonic_ratio": harm,
        # cross-domain (dimensionless)
        "time_bandwidth": D * bw,
        "cycles_in_duration": D * f_peak,
        "noise_std_est": np.sqrt(noise_var),
    }

def extract_features(X, fs=SAMPLE_RATE, denoise=True):
    X = np.asarray(X)
    return pd.DataFrame([shock_features(row, fs, denoise) for row in X])

def default_model_features(feats, include_scale=False, include_shift=False):
    drop = {"dataset", "noise_std_est"}
    if not include_scale:
        drop |= set(SCALE_FEATURES)
    if not include_shift:
        drop |= set(SHIFT_FEATURES)
    return [c for c in feats.columns if c not in drop]

PERTURBATIONS = {
    "base_0": {}, "base_1": {}, "base_2": {},
    # mix: a 15-point shift, and a pure dataset per process
    "mix_ds_only":  dict(probs=(1, 0, 0, 0)),
    "mix_mo_only":  dict(probs=(0, 1, 0, 0)),
    "mix_sw_only":  dict(probs=(0, 0, 1, 0)),
    "mix_rbf_only": dict(probs=(0, 0, 0, 1)),
    # global settings
    "bases_3": dict(max_bases=3),
    "bases_20": dict(max_bases=20),
    "start_early": dict(start_frac_range=(0.0, 0.25)),
    "start_late":  dict(start_frac_range=(0.5, 0.75)),
    "amp_narrow": dict(amp_range=(1.0, 2.0)),
    "amp_wide":   dict(amp_range=(0.05, 20.0)),
    "noise_low":  dict(noise_std_range=(0.001, 0.005)),
    "noise_high": dict(noise_std_range=(0.05, 0.2)),
    "noise_fixed": dict(fixed_noise_std=True),
    # decayed sine
    "ds_freq_low":   dict(ds_freq=(2, 1500)),
    "ds_freq_high":  dict(ds_freq=(4500, 6000)),
    "ds_decay_low":  dict(ds_decay=(2, 26)),
    "ds_decay_high": dict(ds_decay=(76, 100)),
    # morlet
    "mo_freq_low":  dict(mo_freq=(2, 1500)),
    "mo_freq_high": dict(mo_freq=(4500, 6000)),
    "mo_damp_low":  dict(mo_damp=(0.01, 2.5)),
    "mo_damp_high": dict(mo_damp=(7.5, 10.0)),
    # rbf
    "rbf_frac_low":  dict(rbf_frac=(1.5, 7.4)),
    "rbf_frac_high": dict(rbf_frac=(19.1, 25.0)),
}

def extract_catch22(X, fs=None, catch24=False, prefix="c22_"):
    """
    Compute the 22 catch22 features for every row of n_shocks, n_samples
    fs is accepted only so the call matches the other extractors; catch22
    works on sample index, not seconds
    """
    import pycatch22
    X = np.asarray(X, dtype=np.float64)

    rows, names = [], None
    for x in X:
        out = pycatch22.catch22_all(x, catch24=True) if catch24 \
            else pycatch22.catch22_all(x)
        if names is None:
            names = [prefix + n for n in out["names"]]
        rows.append(out["values"])
    return pd.DataFrame(rows, columns=names).replace([np.inf, -np.inf], np.nan)

def build_library(perturbations=None, extractors=None, n_shocks=500,
                  seed0=7000, verbose=True):
    """
    Generate one dataset per perturbation and extract features from it.
    Each dataset gets its own seed (seed0 + position)
    Returns {perturbation_name: DataFrame}, one row per shock
    """
    perturbations = PERTURBATIONS if perturbations is None else perturbations
    extractors = default_extractors() if extractors is None else extractors

    library, t0 = {}, time.time()
    for i, (name, over) in enumerate(perturbations.items()):
        X = generate(over, n_shocks=n_shocks, seed=seed0 + i)
        tables = [fn(X, FS) for fn in extractors.values()]
        table = pd.concat(tables, axis=1)
        dup = table.columns[table.columns.duplicated()].tolist()
        if dup:
            raise ValueError(f"extractors share column names: {dup}")
        library[name] = table
        if verbose:
            print(f"{name:16s} done  ({time.time() - t0:5.1f}s)")
    return library

BASELINES = ("base_0", "base_1", "base_2")

def _feature_scale(library, baselines=BASELINES):
    """
    Median and IQR of every feature
    """
    pool = pd.concat([library[b] for b in baselines], ignore_index=True)
    pool = pool.replace([np.inf, -np.inf], np.nan)
    med = pool.median()
    iqr = pool.quantile(0.75) - pool.quantile(0.25)
    iqr = iqr.where(iqr > 0, pool.std())      
    iqr = iqr.where(iqr > 0, np.nan)          
    return med, iqr

def sensitivity_matrix(library, reference="base_0", baselines=BASELINES,
                       features=None, floor_min=0.005):
    """
    feature's distribution per pertubation

    arcsinh((x - median) / IQR)
    The distance between two distributions is the 1-D Wasserstein distance
    average amount a value has to move to turn one into the other

    Returns 
      effect : DataFrame, rows = features, columns = perturbations
      floor  : Series, per feature, the largest distance seen between any two
               baseline replicates
               how much two datasets differ by chance alone
               """
    import itertools
    from scipy.stats import wasserstein_distance

    med, iqr = _feature_scale(library, baselines)
    feats = list(med.index) if features is None else list(features)

    # transformed copy of every dataset
    Z = {name: np.arcsinh((df[feats].replace([np.inf, -np.inf], np.nan)
                           - med[feats]) / iqr[feats])
         for name, df in library.items()}

    def w1(a, b, col):
        x = Z[a][col].dropna().to_numpy()
        y = Z[b][col].dropna().to_numpy()
        return np.nan if len(x) == 0 or len(y) == 0 else wasserstein_distance(x, y)

    names = [n for n in library if n not in baselines]
    effect = pd.DataFrame({n: {c: w1(reference, n, c) for c in feats}
                           for n in names})
    floor = pd.DataFrame({f"{a}|{b}": {c: w1(a, b, c) for c in feats}
                          for a, b in itertools.combinations(baselines, 2)}
                         ).max(axis=1).clip(lower=floor_min)
    return effect, floor

def detection_table(snr, k=2.0):
    return snr > k

def blind_perturbations(seen):
    return [c for c in seen.columns if not seen[c].any()]

def select_features(seen, n_features, max_unseen=0, ignore = None, include = None):
    """
    seen: bool DataFrame
    n_features: number of desired features
    max_unseen: how many perturbations we are willing to leave unseen
    ignore: list of specific pertubations to be left unseen, default None
    include : features that must be in the set

    1: repeatedly take the feature that covers the most perturbations 
    not chosen until max_unseen or all covered
    2: remaining slots go to the features with the largest
    totals
    Returns chosen features, uncovered pertubations
    """
    seen = seen.astype(bool)
    if ignore:
        unknown = [p for p in ignore if p not in seen.columns]
        if unknown:
            raise KeyError(f"unknown perturbation(s) in ignore: {unknown}")
        seen = seen.drop(columns=list(ignore))
    include = list(include or [])
    unknown = [f for f in include if f not in seen.index]
    if unknown:
        raise KeyError(f"unknown feature(s) in include: {unknown}")
    if len(include) > n_features:
        raise ValueError(f"include has {len(include)} features but n_features is {n_features}")

    total = seen.sum(axis=1)
    chosen = list(include)
    covered = pd.Series(False, index=seen.columns)
    for f in chosen:
        covered |= seen.loc[f]
    while len(chosen) < n_features and (~covered).sum() > max_unseen:
        pool = [f for f in seen.index if f not in chosen]
        gain = {f: int((seen.loc[f] & ~covered).sum()) for f in pool}
        best = max(pool, key=lambda f: (gain[f], total[f]))
        if gain[best] == 0:
            break
        chosen.append(best)
        covered |= seen.loc[best]
    rest = [f for f in total.sort_values(ascending=False, kind="stable").index if f not in chosen]
    chosen += rest[: max(0, n_features - len(chosen))]
    uncovered = list(seen.columns[(~seen.loc[chosen].any(axis=0)).to_numpy()])
    return chosen, uncovered

def default_extractors(catch22=False):
    """label -> function(X, fs) -> DataFrame.  his = Charlie's 25, mine = my two, c22 = catch22."""
    ex = {"his": extract_features, "mine": my_extract_features}
    if catch22:
        ex["c22"] = extract_catch22
    return ex

# SECTION 3: setting recovery, extraTrees forward selection

RANGE_KEYS = ["start_frac_range", "amp_range", "noise_std_range",
              "ds_freq", "ds_decay", "mo_freq", "mo_damp", "rbf_frac"]
LOG_KEYS = {"amp_range", "noise_std_range", "ds_freq", "ds_decay", "mo_freq", "mo_damp", "rbf_frac"}
PROCESS_OF = {"ds_freq": 0, "ds_decay": 0, "mo_freq": 1, "mo_damp": 1, "rbf_frac": 3}

def draw_params(n, seed=0, min_width=0.2):
    """
    n random generator settings, each range is a random sub-range of its baseline range
    Returns (list of override dicts, targets DataFrame)
    targets are in the units the model predicts: probabilities, max_bases, and lo/hi of each range
    """
    rng = np.random.default_rng(seed)
    over, rows = [], []
    for _ in range(n):
        o, t = {}, {}
        p = rng.dirichlet(np.ones(len(NAMES)))
        o["probs"] = tuple(float(x) for x in p)
        for i, nm in enumerate(NAMES):
            t[f"p_{nm}"] = p[i]
        mb = int(rng.integers(1, BASE["max_bases"] + 1))
        o["max_bases"] = mb
        t["max_bases"] = mb
        for key in RANGE_KEYS:
            lo0, hi0 = BASE[key]
            fwd = np.log10 if key in LOG_KEYS else (lambda x: x)
            inv = (lambda x: 10 ** x) if key in LOG_KEYS else (lambda x: x)
            a, b = fwd(lo0), fwd(hi0)
            w = rng.uniform(min_width, 1.0) * (b - a)
            s = rng.uniform(a, b - w)
            o[key] = (float(inv(s)), float(inv(s + w)))
            t[f"{key}_lo"], t[f"{key}_hi"] = s, s + w
        over.append(o)
        rows.append(t)
    return over, pd.DataFrame(rows)


def _build_chunk(idx, over, extractors, n_shocks, seed0):
    """
    Build one chunk of datasets
    """
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    add_repo_to_path()
    perts = {f"s{i}": over[i] for i in idx}
    # build_library seeds by position, so offsetting by the first index keeps seeds identical to a serial run.
    lib = build_library(perts, extractors=extractors, n_shocks=n_shocks,
                        seed0=seed0 + int(idx[0]), verbose=False)
    return [lib[f"s{i}"] for i in idx]

def build_param_study(n_sets=500, n_shocks=500, seed=0, seed0=20000, extractors=None,
                      verbose=True, n_jobs=1, chunk=25, checkpoint=None):
    """
    Generate n_sets datasets with random settings
    Returns (tables list, targets DataFrame).
    n_jobs     : worker processes 1 = serial, -1 = all cores
    checkpoint : file name; finished chunks are saved there and skipped on a rerun
    """
    import pickle
    from joblib import Parallel, delayed

    over, targets = draw_params(n_sets, seed=seed)
    extractors = extractors or default_extractors(catch22=True)
    chunks = [np.arange(i, min(i + chunk, n_sets)) for i in range(0, n_sets, chunk)]

    done = {}
    if checkpoint and Path(checkpoint).exists():
        with open(checkpoint, "rb") as f:
            done = pickle.load(f)
        if verbose:
            print(f"resuming: {len(done)} of {len(chunks)} chunks already done")

    todo = [c for c in chunks if int(c[0]) not in done]
    t0 = time.perf_counter()
    # Run in batches of n_jobs chunks so a checkpoint can be written between batches.
    step = max(1, n_jobs if n_jobs > 0 else (os.cpu_count() or 1))
    for b in range(0, len(todo), step):
        batch = todo[b:b + step]
        res = Parallel(n_jobs=n_jobs)(
            delayed(_build_chunk)(c, over, extractors, n_shocks, seed0) for c in batch)
        for c, r in zip(batch, res):
            done[int(c[0])] = r
        if checkpoint:
            with open(checkpoint, "wb") as f:
                pickle.dump(done, f)
        if verbose:
            n_done = sum(len(v) for v in done.values())
            print(f"{n_done}/{n_sets} datasets ({time.perf_counter() - t0:.0f} s)")

    tables = [t for k in sorted(done) for t in done[k]]
    return tables, targets

def dataset_summaries(tables, features, q=(0.1, 0.5, 0.9)):
    """
    One row per dataset, columns = the quantiles of each transformed feature
    Scale is fit once on all datasets pooled
    """
    features = list(features)
    pooled = pd.concat(tables, ignore_index=True)[features].astype(float)
    pooled = pooled.replace([np.inf, -np.inf], np.nan)
    med = pooled.median()
    iqr = pooled.quantile(0.75) - pooled.quantile(0.25)
    scale = iqr.where(iqr > 0, pooled.std())
    scale = scale.where(scale > 0, 1.0).fillna(1.0)
    rows = []
    for df in tables:
        z = np.arcsinh((df[features].astype(float).replace([np.inf, -np.inf], np.nan) - med) / scale)
        rows.append(z.quantile(list(q)).to_numpy().ravel())
    cols = pd.MultiIndex.from_product([list(q), features], names=["q", "feature"])
    return pd.DataFrame(np.vstack(rows), columns=cols).fillna(0.0)


def param_accuracy(S, targets, feature_sets, model="trees", n_folds=5, seed=0, min_prob=0.2):
    """
    Out-of-fold R2 for every target and feature set.
    model = "trees" (ExtraTrees, handles nonlinear) or "ridge" (linear baseline)
    Process parameters (ds_*, mo_*, rbf_*) are scored only on datasets where that process
    has probability >= min_prob 
    Returns a long table: set, n_features, fold, target, r2.
    """
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Y = targets.to_numpy(float)
    Y = (Y - Y.mean(axis=0)) / Y.std(axis=0)
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    folds = list(kf.split(Y))
    names = list(targets.columns)

    def eligible(name):
        for key, i in PROCESS_OF.items():
            if name.startswith(key + "_"):
                return (targets[f"p_{NAMES[i]}"] >= min_prob).to_numpy()
        return np.ones(len(targets), bool)

    elig = {nm: eligible(nm) for nm in names}
    rows = []
    for label, feats in feature_sets.items():
        keep = set(feats)
        cols = [c for c in S.columns if c[1] in keep]
        X = S[cols].to_numpy(float)
        pred = np.zeros_like(Y)
        for tr, te in folds:
            if model == "trees":
                m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
            else:
                m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
            m.fit(X[tr], Y[tr])
            pred[te] = m.predict(X[te])
        for f, (tr, te) in enumerate(folds):
            for j, nm in enumerate(names):
                idx = te[elig[nm][te]]
                if len(idx) < 5:
                    continue
                y, yh = Y[idx, j], pred[idx, j]
                sst = ((y - y.mean()) ** 2).sum()
                rows.append({"set": label, "n_features": len(feats), "fold": f, "target": nm,
                             "r2": 1 - ((y - yh) ** 2).sum() / sst if sst > 0 else np.nan})
    return pd.DataFrame(rows)

def _feature_cols(S):
    """
    feature -> positions of its columns in the summary matrix (one per quantile)
    """
    pos = {}
    for j, (q, f) in enumerate(S.columns):
        pos.setdefault(f, []).append(j)
    return pos

def _split(n, holdout, seed):
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(holdout * n))
    return perm[k:], perm[:k]          # search rows, held-out rows

def _elig_masks(targets, cols, min_prob):
    out = []
    for nm in cols:
        mask = np.ones(len(targets), bool)
        for key, i in PROCESS_OF.items():
            if nm.startswith(key + "_"):
                mask = (targets[f"p_{NAMES[i]}"] >= min_prob).to_numpy()
        out.append(mask)
    return out

def _fit_eval(X, pos, feats, Y, elig, tr, te, n_estimators, seed, n_jobs):
    """
    Fit on rows tr with the given features, return held-out R2 per target (NaN if not scored)
    """
    from sklearn.ensemble import ExtraTreesRegressor
    cols = [j for f in feats for j in pos[f]]
    m = ExtraTreesRegressor(n_estimators=n_estimators, min_samples_leaf=2,
                            n_jobs=n_jobs, random_state=seed)
    m.fit(X[np.ix_(tr, cols)], Y[tr])
    P = m.predict(X[np.ix_(te, cols)])
    r2 = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        ok = elig[j][te]
        if ok.sum() < 5:
            continue
        y, yh = Y[te][ok, j], P[ok, j]
        sst = ((y - y.mean()) ** 2).sum()
        if sst > 0:
            r2[j] = 1 - ((y - yh) ** 2).sum() / sst
    return r2

def _prep(S, targets, target_cols, holdout, min_prob, seed):
    search, hold = _split(len(targets), holdout, seed)
    Y = targets[list(target_cols)].to_numpy(float)
    Y = (Y - Y.mean(axis=0)) / Y.std(axis=0)       # equal weight per target in the tree splits
    return (S.to_numpy(float), _feature_cols(S), Y,
            _elig_masks(targets, target_cols, min_prob), search, hold)

def forward_select(S, targets, target_cols, start=(), max_features=12, candidates=None,
                   n_folds=3, n_estimators=100, holdout=0.2, min_prob=0.2, seed=0, n_jobs=3,
                   refine_passes=0, swap_tol=0.005, size_tol=0.01, verbose=True):
    """
    forward selection by recovery of target_cols.
      start         : features forced in first (the include handle)
      candidates    : features allowed to be added (default: all in S)
      refine_passes : after the forward pass, try swapping each non-forced feature for any
                      unused one, keeping a swap only if it gains more than swap_tol
    Returns dict: chosen, trace (per step: cv and held-out R2), per_target (held-out R2 of
    the final set), suggested_n (smallest size within size_tol of the best cv score).
    """
    from sklearn.model_selection import KFold
    X, pos, Y, elig, search, hold = _prep(S, targets, target_cols, holdout, min_prob, seed)
    folds = [(search[a], search[b])
             for a, b in KFold(n_folds, shuffle=True, random_state=seed).split(search)]
    pool = list(candidates) if candidates is not None else list(pos)
    bad = [f for f in list(start) + pool if f not in pos]
    if bad:
        raise KeyError(f"not in the summary table: {bad}")

    def cv(feats):
        return float(np.mean([np.nanmean(_fit_eval(X, pos, feats, Y, elig, tr, te,
                                                   n_estimators, seed, n_jobs)) for tr, te in folds]))

    def held(feats):
        r = _fit_eval(X, pos, feats, Y, elig, search, hold, n_estimators, seed, n_jobs)
        return float(np.nanmean(r)), r

    chosen, trace = list(start), []
    t0 = time.perf_counter()
    while len(chosen) < max_features:
        scores = {f: cv(chosen + [f]) for f in pool if f not in chosen}
        best = max(scores, key=scores.get)
        chosen.append(best)
        trace.append({"n": len(chosen), "added": best, "cv_r2": scores[best],
                      "holdout_r2": held(chosen)[0]})
        if verbose:
            print(f"{len(chosen):>2}  +{best:<45} cv {scores[best]:.3f}  "
                  f"hold {trace[-1]['holdout_r2']:.3f}  ({time.perf_counter() - t0:.0f} s)")

    for _ in range(refine_passes):
        changed = False
        for i, f in enumerate(list(chosen)):
            if f in start:
                continue
            base = cv(chosen)
            trials = {g: cv(chosen[:i] + [g] + chosen[i + 1:]) for g in pool if g not in chosen}
            g = max(trials, key=trials.get) if trials else None
            if g is not None and trials[g] > base + swap_tol:
                if verbose:
                    print(f"swap {f} -> {g}  ({base:.3f} -> {trials[g]:.3f})")
                chosen[i] = g
                changed = True
        if not changed:
            break

    final_hold, r = held(chosen)
    trace = pd.DataFrame(trace)
    if len(trace):
        ok = trace[trace["cv_r2"] >= trace["cv_r2"].max() - size_tol]
        suggested = int(ok["n"].min())
    else:
        suggested = len(chosen)
    return {"chosen": chosen, "trace": trace,
            "per_target": pd.Series(r, index=list(target_cols)),
            "final_holdout_r2": final_hold, "suggested_n": suggested}


def holdout_scores(S, targets, target_cols, feature_sets, holdout=0.2, min_prob=0.2,
                   n_estimators=100, seed=0, n_jobs=3):
    """
    Held-out R2 per target for any named feature sets, on the SAME split forward_select uses
    """
    X, pos, Y, elig, search, hold = _prep(S, targets, target_cols, holdout, min_prob, seed)
    out = {label: pd.Series(_fit_eval(X, pos, list(f), Y, elig, search, hold, n_estimators, seed, n_jobs),
                            index=list(target_cols))
           for label, f in feature_sets.items()}
    table = pd.DataFrame(out)
    table.loc["MEAN"] = table.mean()
    return table


def fresh_test_scores(S_tr, tg_tr, S_te, tg_te, target_cols, feature_sets,
                      min_prob=0.2, n_estimators=100, seed=0, n_jobs=3):
    """
    Train on all datasets in (S_tr, tg_tr), score on completely fresh datasets (S_te, tg_te)
    Targets are standardized with the training mean/std, Returns held-out R2 per target and set
    S_tr and S_te must come from one dataset_summaries call so they share a scale
    """
    both = pd.concat([tg_tr, tg_te], ignore_index=True)
    X = np.vstack([S_tr.to_numpy(float), S_te.to_numpy(float)])
    pos = _feature_cols(S_tr)
    Ytr = tg_tr[list(target_cols)].to_numpy(float)
    Y = (both[list(target_cols)].to_numpy(float) - Ytr.mean(axis=0)) / Ytr.std(axis=0)
    elig = _elig_masks(both, target_cols, min_prob)
    tr = np.arange(len(tg_tr))
    te = np.arange(len(tg_tr), len(both))
    out = {label: pd.Series(_fit_eval(X, pos, list(f), Y, elig, tr, te, n_estimators, seed, n_jobs),
                            index=list(target_cols))
           for label, f in feature_sets.items()}
    table = pd.DataFrame(out)
    table.loc["MEAN"] = table.mean()
    return table


# Section 4, nearest-neighbor gaps and forward selection

# nn_geometry.py (Charlie), the parts the gaps need

class FeatureSpace:
    """
    Turns a feature table into points where Euclidean distance is meaningful.

      1. keep the chosen feature columns
      2. fill missing values with the reference median
      3. robust-scale each feature: (x - median) / IQR
      4. arcsinh: compresses extreme values so one heavy-tailed feature can't dominate
      5. optional PCA: rotate to uncorrelated axes and keep enough to explain
    """

    def __init__(self, features=None, pca_variance=None):
        self.features = features
        self.pca_variance = pca_variance

    def fit(self, ref_feats):
        if self.features is None:
            self.features = default_model_features(ref_feats.assign(dataset=""))
        X = self._clean(ref_feats)
        self.median_ = X.median()
        X = X.fillna(self.median_)
        iqr = X.quantile(0.75) - X.quantile(0.25)
        std = X.std()
        # a feature that barely varies in the reference has IQR 0: fall back to
        # the standard deviation, then to 1, to avoid dividing by zero
        self.scale_ = iqr.where(iqr > 0, std).where(lambda s: s > 0, 1.0)
        Z = self._scale(X)

        self.pca_ = None
        if self.pca_variance:
            from sklearn.decomposition import PCA
            self.pca_ = PCA(n_components=self.pca_variance, svd_solver="full").fit(Z)
        return self

    def transform(self, feats):
        X = self._clean(feats).fillna(self.median_)
        Z = self._scale(X)
        return self.pca_.transform(Z) if self.pca_ is not None else Z

    @property
    def n_dims(self):
        return self.pca_.n_components_ if self.pca_ is not None else len(self.features)

    def _clean(self, feats):
        return feats[self.features].astype(float).replace([np.inf, -np.inf], np.nan)

    def _scale(self, X):
        return np.arcsinh(((X - self.median_) / self.scale_).to_numpy())


def knn_radius(R, k):
    """
    Distance from each point in R to its k-th nearest OTHER point in R.
    This is each reference shock's neighborhood size
    """
    D = cdist(R, R)
    np.fill_diagonal(D, np.inf)             
    return np.sort(D, axis=1)[:, k - 1]


def geometry(R1, Q, k=5):
    """
    Score query set Q against reference points R1.
    precision : fraction of Q that falls inside at least one reference
                neighborhood (ball of radius knn_radius around a reference shock)
    coverage  : fraction of reference neighborhoods that contain at least
                one Q point
    """
    r_k = knn_radius(R1, k)                   
    D = cdist(Q, R1)# D[q, i] = distance from query q to reference i

    inside = D <= r_k[None, :]                 
    precision = inside.any(axis=1).mean()      
    coverage = inside.any(axis=0).mean()       

    return {"precision": precision, "coverage": coverage}


def mixing_score(A, B, k=5):
    """
    Nearest-neighbor two-sample statistic

    Pool A and B, For every point, look at its k nearest neighbors in the pool
    and count how many come from its own group
    If A and B come from the same distribution the neighbors are well mixed 
    and the own-group fraction is the chance level e = (m-1)/(2m-1) (~0.5)
    
    If they differ, points cluster with their own group and the fraction rises toward 1
    Rescaled so chance = 0 and perfect separation = 1
    """
    P = np.vstack([A, B])
    group = np.r_[np.zeros(len(A)), np.ones(len(B))]
    D = cdist(P, P)
    np.fill_diagonal(D, np.inf)
    neighbors = np.argsort(D, axis=1)[:, :k]
    own = (group[neighbors] == group[:, None]).mean()
    m = len(A)
    chance = (m - 1) / (2 * m - 1)
    return (own - chance) / (1 - chance)

GAP_ROWS = ["distribution_gap", "fidelity_gap", "coverage_gap"]

def compare(ref_feats, gen_feats, space=None, k=5, n_rounds=200,
            seed=0, return_rounds=False, gaps_only=False):
    """
    Compare a generated feature table to a reference feature table

    Each round:
      - split the reference randomly in half
      - draw a generated subsample G the same size as R2
      - score both R2 and G against R1 with the same geometry
      - gap = how much worse G does than R2
    Over n_rounds, report the mean gap and the 2.5-97.5 percentile range
    """
    space = space or FeatureSpace().fit(ref_feats)
    R = space.transform(ref_feats)
    G = space.transform(gen_feats)
    m = min(len(R) // 2, len(G))
    rng = np.random.default_rng(seed)

    rows = []
    for _ in range(n_rounds):
        perm = rng.permutation(len(R))
        R1, R2 = R[perm[:len(R) - m]], R[perm[len(R) - m:]]
        Gs = G[rng.choice(len(G), m, replace=False)]
        base = geometry(R1, R2, k)
        gen = geometry(R1, Gs, k)
        rows.append({
            "distribution_gap": mixing_score(R2, Gs, k),
            "fidelity_gap": base["precision"] - gen["precision"],
            "coverage_gap": base["coverage"] - gen["coverage"],
            "precision_gen": gen["precision"], "precision_ref": base["precision"],
            "coverage_gen": gen["coverage"], "coverage_ref": base["coverage"],
        })
    rounds = pd.DataFrame(rows)
    summary = pd.DataFrame({
        "estimate": rounds.mean(),
        "ci_low": rounds.quantile(0.025),
        "ci_high": rounds.quantile(0.975),
    })
    if gaps_only:                              
        summary = summary.loc[GAP_ROWS]
    summary.attrs.update(n_ref=len(R), n_gen=len(G), half=m, k=k, dims=space.n_dims)
    return (summary, rounds) if return_rounds else summary


def self_check(ref_feats, **kw):
    """
    Compare two random halves of the same dataset
    """
    idx = np.random.default_rng(kw.get("seed", 0)).permutation(len(ref_feats))
    half = len(idx) // 2
    a = ref_feats.iloc[idx[:half]].reset_index(drop=True)
    b = ref_feats.iloc[idx[half:]].reset_index(drop=True)
    return compare(a, b, **kw)

GOAL_METRIC = {"similarity": "distribution_gap", "diversity": "coverage_gap", "novelty": "fidelity_gap"}

def make_ladders():
    """
    Controlled ladders of 4 levels each
    Diversity ladders narrow the generator inside its baseline range; novelty ladders go beyond it.
    """
    over, lad = {}, {}

    def add(name, goal, items):
        names = [f"{name}_{i + 1}" for i in range(len(items))]
        for n, o in zip(names, items):
            over[n] = o
        lad[name] = {"goal": goal, "levels": names}

    u = np.full(len(NAMES), 1.0 / len(NAMES))
    add("D_bases", "diversity", [{"max_bases": m} for m in (7, 5, 3, 2)])
    add("D_mix", "diversity",
        [{"probs": tuple(float(x) for x in (1 - t) * u + t * np.eye(len(NAMES))[0])}
         for t in (0.25, 0.5, 0.75, 1.0)])
    lo, hi = BASE["amp_range"]
    c, span = float(np.sqrt(lo * hi)), hi / lo
    add("D_amp", "diversity",
        [{"amp_range": (c / span ** (f / 2), c * span ** (f / 2))} for f in (0.75, 0.5, 0.25, 0.1)])
    add("N_freq", "novelty",
        [{"ds_freq": (BASE["ds_freq"][0], h), "mo_freq": (BASE["mo_freq"][0], h)}
         for h in (8000, 10000, 12500, 15500)])
    add("N_noise", "novelty",
        [{"noise_std_range": (BASE["noise_std_range"][0], h)} for h in (0.1, 0.2, 0.4, 0.8)])
    return over, lad


def goal_response(library, features, reference="base_0", k=5, n_rounds=100,
                  perturbations=None, seed=0):
    """
    For every dataset except the reference, run nn_geometry.compare against the reference
    using only `features`
    One row per dataset with distribution_gap, fidelity_gap and
    coverage_gap, each with a 95% interval (_lo / _hi)
    Positive = worse than a fresh sample of the reference, 0 = indistinguishable
    """
    features = list(features)
    ref = library[reference]
    space = FeatureSpace(features=features).fit(ref)
    names = [n for n in (perturbations or library.keys()) if n != reference]
    rows = {}
    for n in names:
        s = compare(ref, library[n], space=space, k=k, n_rounds=n_rounds,
                        seed=seed, gaps_only=True)
        rows[n] = {}
        for g in GAP_ROWS:
            rows[n][g] = s.loc[g, "estimate"]
            rows[n][g + "_lo"] = s.loc[g, "ci_low"]
            rows[n][g + "_hi"] = s.loc[g, "ci_high"]
    return pd.DataFrame(rows).T

def _z(gap, lo, hi, cap=5.0):
    """
    Gap in standard errors
    """
    se = np.maximum((hi - lo) / 3.92, 1e-6)
    return np.clip(gap / se, -cap, cap)


def goal_objective(library, features, ladders, k=5, n_rounds=30, seed=0):
    """
    Score a feature set on the ladders
    For each goal, the mean capped z-score of its gap over its levels
    score is the mean of the three
    """
    levels = {g: [n for s in ladders.values() if g == "similarity" or s["goal"] == g
                  for n in s["levels"]] for g in GOAL_METRIC}
    every = sorted(set(sum(levels.values(), [])))
    r = goal_response(library, features, k=k, n_rounds=n_rounds, perturbations=every, seed=seed)
    out = {}
    for goal, metric in GOAL_METRIC.items():
        lv = levels[goal]
        out[goal] = float(np.mean(_z(r.loc[lv, metric], r.loc[lv, metric + "_lo"], r.loc[lv, metric + "_hi"])))
    out["score"] = float(np.mean([out[g] for g in GOAL_METRIC]))
    return out


def forward_select_goals(library, ladders, start, candidates, max_features,
                         k=5, n_rounds=30, seed=0, verbose=True):
    """
    Greedy forward selection on goal_objective Starts from `start` (the include handle) and adds
    the candidate that most raises the three-goal score, until max_features
    Returns {"chosen": [...], "trace": DataFrame with the score after each addition}
    """
    chosen = list(start)
    trace = [{"n": len(chosen), "added": None, **goal_objective(library, chosen, ladders, k, n_rounds, seed)}]
    if verbose:
        print("start", {g: round(v, 2) for g, v in trace[0].items() if g not in ("n", "added")})
    t0 = time.perf_counter()
    while len(chosen) < max_features:
        scores = {c: goal_objective(library, chosen + [c], ladders, k, n_rounds, seed)
                  for c in candidates if c not in chosen}
        best = max(scores, key=lambda c: scores[c]["score"])
        chosen.append(best)
        trace.append({"n": len(chosen), "added": best, **scores[best]})
        if verbose:
            print(f"{len(chosen):>2} +{best:<45} score {scores[best]['score']:.2f}  "
                  f"(sim {scores[best]['similarity']:.2f}, div {scores[best]['diversity']:.2f}, "
                  f"nov {scores[best]['novelty']:.2f})  {time.perf_counter() - t0:.0f} s")
    return {"chosen": chosen, "trace": pd.DataFrame(trace)}

# Section 5: gap validation

class _IdentitySpace:
    """
    A feature space that leaves points unchanged
    """
    def __init__(self, cols):
        self.cols = list(cols)
        self.n_dims = len(self.cols)

    def transform(self, df):
        return df[self.cols].to_numpy(float)

def synthetic_check(n_per=250, dim=9, sep=1.0, sd=0.05, k=5, n_rounds=100, seed=0):
    """
    Literal known values, Scenarios:
      null      : a fresh sample of the same clouds                    -> all gaps ~ 0
      coverage  : generated set keeps m of the 4 clouds                -> coverage gap ~ coverage_ref * (1 - m/4)
      fidelity  : a share lam of points come from a far-away cloud     -> fidelity gap ~ precision_ref * lam
    """
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(dim)]

    def cloud(j, n, dist=sep):
        c = np.zeros(dim)
        c[j] = dist
        return rng.normal(c, sd, size=(n, dim))

    def frame(arr):
        return pd.DataFrame(arr, columns=cols)

    ref = frame(np.vstack([cloud(j, n_per) for j in range(4)]))
    space = _IdentitySpace(cols)
    n_gen = 2 * n_per

    def run(gen):
        return compare(ref, gen, space=space, k=k, n_rounds=n_rounds, seed=seed, gaps_only=False)

    rows = []
    s = run(frame(np.vstack([cloud(j, n_gen // 4) for j in range(4)])))
    for g in GAP_ROWS:
        rows.append({"scenario": "null", "planted": 0.0, "metric": g, "expected": 0.0,
                     "measured": s.loc[g, "estimate"]})
    for m in (3, 2, 1):
        gen = frame(np.vstack([cloud(j, n_gen // m) for j in range(m)]))
        s = run(gen)
        rows.append({"scenario": "coverage", "planted": 1 - m / 4, "metric": "coverage_gap",
                     "expected": s.loc["coverage_ref", "estimate"] * (1 - m / 4),
                     "measured": s.loc["coverage_gap", "estimate"]})
    for lam in (0.1, 0.25, 0.5):
        k_far = int(round(lam * n_gen))
        parts = [cloud(j, (n_gen - k_far) // 4) for j in range(4)] + [cloud(dim - 1, k_far, dist=4 * sep)]
        s = run(frame(np.vstack(parts)))
        rows.append({"scenario": "fidelity", "planted": lam, "metric": "fidelity_gap",
                     "expected": s.loc["precision_ref", "estimate"] * lam,
                     "measured": s.loc["fidelity_gap", "estimate"]})
    out = pd.DataFrame(rows)
    out["abs_error"] = (out["measured"] - out["expected"]).abs()
    return out

def contaminate(clean, frac, rng, foreign=None, collapse=0):
    """
    Replace a share `frac` of the clean dataset's shocks:
      with shocks drawn from `foreign` (novelty / similarity tests), or
      with repeated copies of `collapse` randomly chosen shocks (mode collapse, diversity test)
    """
    n = len(clean)
    k = int(round(frac * n))
    idx = rng.permutation(n)
    keep = clean.iloc[idx[k:]]
    if k == 0:
        return keep.reset_index(drop=True)
    if collapse:
        seeds = clean.iloc[rng.choice(n, collapse, replace=False)]
        planted = seeds.iloc[rng.integers(collapse, size=k)]
    else:
        planted = foreign.iloc[rng.choice(len(foreign), k, replace=False)]
    return pd.concat([keep, planted], ignore_index=True)

def contamination_validation(library, kinds, features, fracs=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
                             reps=3, reference="base_0", clean="base_1", k=5, n_rounds=50, seed=0):
    """
    kinds = {label: (goal, foreign_table_or_None)}; goal is similarity / diversity / novelty, and a
    foreign_table of None means mode collapse
    Every cell of (kind, frac, rep) is one contaminated dataset compared with the reference
    Returns one row per dataset with all three gaps and their lower bounds
    """
    rng = np.random.default_rng(seed)
    ref = library[reference]
    space = FeatureSpace(features=list(features)).fit(ref)
    rows = []
    for label, (goal, foreign) in kinds.items():
        for f in fracs:
            for r in range(reps):
                g = contaminate(library[clean], f, rng, foreign=foreign,
                                collapse=5 if foreign is None else 0)
                s = compare(ref, g, space=space, k=k, n_rounds=n_rounds, seed=seed, gaps_only=True)
                rec = {"kind": label, "goal": goal, "frac": f, "rep": r}
                for m in GAP_ROWS:
                    rec[m] = s.loc[m, "estimate"]
                    rec[m + "_lo"] = s.loc[m, "ci_low"]
                rows.append(rec)
    return pd.DataFrame(rows)


def validation_summary(df):
    """
    Per kind, using the gap that belongs to its goal:
      rho         : Spearman correlation of gap with the planted share 
      slope       : gap per unit planted share, fitted through the origin
      r2_linear   : how straight the response is
      min_detect  : smallest planted share whose interval clears 0 in at least 2/3 of repeats
      false_alarm : share of unplanted datasets whose interval clears 0
    """
    from scipy.stats import spearmanr
    rows = []
    for kind, d in df.groupby("kind", sort=False):
        metric = GOAL_METRIC[d["goal"].iloc[0]]
        x, y = d["frac"].to_numpy(float), d[metric].to_numpy(float)
        slope = (x * y).sum() / (x * x).sum()
        sst = ((y - y.mean()) ** 2).sum()
        hit = d.assign(hit=d[metric + "_lo"] > 0).groupby("frac")["hit"].mean()
        rows.append({"kind": kind, "metric": metric,
                     "rho": spearmanr(x, y)[0], "slope": slope,
                     "r2_linear": 1 - ((y - slope * x) ** 2).sum() / sst if sst > 0 else np.nan,
                     "min_detect": next((f for f in hit.index if f > 0 and hit[f] >= 2 / 3), np.nan),
                     "false_alarm": float(hit.get(0.0, np.nan))})
    return pd.DataFrame(rows).set_index("kind")



def ladder_table(library, features, ladder_levels, reference="base_0", k=5, n_rounds=50, seed=0):
    """
    Gaps for a list of datasets against the reference
    """
    return goal_response(library, features, reference=reference, k=k, n_rounds=n_rounds,
                         perturbations=list(ladder_levels), seed=seed)


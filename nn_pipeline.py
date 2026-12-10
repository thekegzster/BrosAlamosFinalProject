"""
nn_pipeline.py
Datasets, caching and scoring for the nearest-neighbor (NN) geometry method.

Everything slow is saved under the cache folder and reused: candidate and test
datasets (features only, each with its mix, generator settings and seed so the
shocks can be regenerated exactly) and every candidate-vs-test comparison.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import shocks as cm  # noqa: E402

# let joblib workers find these modules and the team's generator files
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
    [str(_HERE), str(cm.PROJECT_DIR)] + os.environ.get("PYTHONPATH", "").split(os.pathsep))).strip(os.pathsep)


NAMES = cm.NAMES
SHORT = cm.SHORT
P_COLS = [f"p_{SHORT[n]}" for n in NAMES]
GAPS = ("distribution_gap", "fidelity_gap", "coverage_gap")
FEATURE_SET_VERSION = 1   # bump to force every stored feature set to be recomputed


# =====================================================================
# 1) Generator settings as one flat dict (easy to vary and to store)
# =====================================================================
BASELINE = {
    "amp_range": (0.25, 10.0),
    "noise_std_range": (0.005, 0.05),
    "max_bases_per_shock": 10,
    "start_frac_range": (0.0, 0.75),
    "mode": "random",
    "sine_freq_range": (10, 4_096),
    "sine_decay_range": (2.0, 100.0),
    "morlet_freq_range": (10, 4_096),
    "morlet_damp_range": (0.01, 10.0),
    "rbf_frac_range": (1.5, 25.0),
    "rbf_decay_frac": 0.01,
}


# Turn a flat settings dict (BASELINE keys) into the generator's settings object.
def make_settings(flat):
    f = {**BASELINE, **flat}
    options = {
        "decayed_sine": {"freq_range": tuple(f["sine_freq_range"]), "decay_range": tuple(f["sine_decay_range"])},
        "morlet_wavelet": {"freq_range": tuple(f["morlet_freq_range"]), "damp_range": tuple(f["morlet_damp_range"])},
        "sawtooth": {},
        "rbf": {"frac_range": tuple(f["rbf_frac_range"]), "decay_frac": float(f["rbf_decay_frac"])},
    }
    return cm.GeneratorSettings(options=options, amp_range=tuple(f["amp_range"]),
                                noise_std_range=tuple(f["noise_std_range"]),
                                max_bases_per_shock=int(f["max_bases_per_shock"]),
                                start_frac_range=tuple(f["start_frac_range"]), mode=f["mode"])


# Short stable hash of any JSON-able object, used for cache file names.
def _key(obj, n=12):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


# Normalize a mix to sum to 1 and round it, so equal mixes get equal ids.
def _norm_recipe(p):
    p = np.asarray(p, float)
    p = p / p.sum()
    return tuple(round(float(x), 6) for x in p)


# =====================================================================
# 2) Feature sets stored for every dataset
# =====================================================================
DEFAULT_SETS = ("charlie25", "zcr_sa", "pca50", "c22sel")


# Fixed 50-component PCA basis, fit once on uniform-mix shocks and saved.
class PCABasis:
    # Fit PCA on raw shocks from a uniform mix once, then load it from the cache.
    def __init__(self, cache_dir, n_fit=2000, n_max=50, seed=777, base=None, verbose=True):
        base = {**BASELINE, **(base or {})}
        self.key = _key({"n_fit": n_fit, "n_max": n_max, "seed": seed, "base": base, "v": FEATURE_SET_VERSION})
        path = Path(cache_dir) / f"pca_basis_{self.key}.pkl"
        if path.exists():
            self.pca = pickle.loads(path.read_bytes())
        else:
            from sklearn.decomposition import PCA
            t0 = time.perf_counter()
            X, _ = cm.generate(make_settings(base), (0.25,) * 4, n_fit, seed)
            self.pca = PCA(n_components=n_max, svd_solver="randomized", random_state=0).fit(X.astype(np.float32))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(self.pca))
            if verbose:
                print(f"PCA basis fit on {n_fit} shocks in {time.perf_counter() - t0:.0f} s "
                      f"({self.pca.explained_variance_ratio_.sum():.0%} of variance in {n_max} components)")

    # Project raw shocks onto the first 50 components.
    def transform(self, X):
        Z = self.pca.transform(X.astype(np.float32))
        return pd.DataFrame(Z, columns=[f"pc{i + 1:02d}" for i in range(Z.shape[1])])


# Compute the requested feature sets for a batch of shocks.
def compute_sets(X, sets, pca_basis=None, n_jobs=1):
    out = {}
    if "charlie25" in sets:
        out["charlie25"] = cm.scalar_features(X)
    if "zcr_sa" in sets:
        out["zcr_sa"] = cm.zcr_sa_features(X)
    if "pca50" in sets:
        out["pca50"] = pca_basis.transform(X)
    if "catch22" in sets:
        out["catch22"] = cm.catch22_features(X, n_jobs=n_jobs)
    if "c22sel" in sets:
        out["c22sel"] = (out["catch22"][cm.C22_SELECTED] if "catch22" in out
                         else cm.catch22_selected_features(X, n_jobs=n_jobs))
    return out


# =====================================================================
# 3) DatasetStore: datasets on disk, generated and featurized once
# =====================================================================
# Folder of datasets: each stores its mix, settings, seed and feature sets.
class DatasetStore:
    # Open (or create) a folder of datasets and its index.
    def __init__(self, root, pca_basis=None, sets=DEFAULT_SETS, n_jobs=1, verbose=True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pca_basis, self.sets, self.n_jobs, self.verbose = pca_basis, tuple(sets), n_jobs, verbose
        self._mem = {}
        ip = self.root / "index.pkl"
        self.index = pd.read_pickle(ip) if ip.exists() else pd.DataFrame()
        # a different PCA basis makes stored pca50 features stale -> recompute on demand
        meta_p = self.root / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        pca_key = pca_basis.key if pca_basis is not None else None
        if len(self.index) and meta.get("pca_key") != pca_key:
            self.index["sets"] = self.index["sets"].apply(lambda s: tuple(x for x in s if x != "pca50"))
            self._save_index()
        if meta.get("version", FEATURE_SET_VERSION) != FEATURE_SET_VERSION and len(self.index):
            self.index["sets"] = [()] * len(self.index)
            self._save_index()
        meta_p.write_text(json.dumps({"pca_key": pca_key, "version": FEATURE_SET_VERSION}))

    # Number of stored datasets.
    def __len__(self):
        return len(self.index)

    # Id of a dataset: hash of its mix, generator settings, seed and size.
    @staticmethod
    def spec_id(spec):
        flat = {**BASELINE, **spec.get("overrides", {})}
        return _key({"recipe": _norm_recipe(spec["recipe"]), "settings": flat,
                     "seed": int(spec["seed"]), "n": int(spec["n_shocks"])})

    # Generate and featurize every spec that isn't stored yet. Returns the ids.
    def add(self, specs, sets=None):
        sets = tuple(sets or self.sets)
        ids, todo = [], []
        for s in specs:
            i = self.spec_id(s)
            ids.append(i)
            if i not in self.index.index or not set(sets) <= set(self.index.at[i, "sets"]):
                todo.append((i, s))
        t0 = time.perf_counter()
        for j, (i, s) in enumerate(todo):
            if i in self.index.index:
                self.ensure(i, sets)
                continue
            flat = {**BASELINE, **s.get("overrides", {})}
            recipe = _norm_recipe(s["recipe"])
            X, C = cm.generate(make_settings(flat), recipe, s["n_shocks"], s["seed"])
            feats = compute_sets(X, sets, self.pca_basis, self.n_jobs)
            (self.root / f"{i}.pkl").write_bytes(pickle.dumps(feats))
            realized = C.sum(0) / max(C.sum(), 1)
            row = {"variant": s.get("variant", "baseline"), "source": s.get("source", "custom"),
                   **dict(zip(P_COLS, recipe)),
                   **{f"realized_{SHORT[n]}": float(v) for n, v in zip(NAMES, realized)},
                   "seed": int(s["seed"]), "n_shocks": int(s["n_shocks"]),
                   "overrides": json.dumps(s.get("overrides", {}), default=str),
                   **{k: str(v) for k, v in flat.items()},
                   "sets": tuple(sets)}
            self.index = pd.concat([self.index, pd.DataFrame([row], index=pd.Index([i], name="id"))])
            if (j + 1) % 10 == 0 or j + 1 == len(todo):
                self._save_index()
                if self.verbose:
                    el = time.perf_counter() - t0
                    print(f"  {self.root.name}: {j + 1}/{len(todo)} new datasets "
                          f"({el:.0f} s, ~{el / (j + 1) * (len(todo) - j - 1) / 60:.1f} min left)")
        self._save_index()
        return ids

    # Add missing feature sets to a stored dataset (regenerates its shocks from the seed).
    def ensure(self, i, sets):
        have = set(self.index.at[i, "sets"])
        missing = [s for s in sets if s not in have]
        if not missing:
            return
        path = self.root / f"{i}.pkl"
        if missing == ["c22sel"] and "catch22" in have:     # cut it out of the full catch22, no regenerating
            feats = pickle.loads(path.read_bytes())
            feats["c22sel"] = feats["catch22"][cm.C22_SELECTED]
            path.write_bytes(pickle.dumps(feats))
            self.index.at[i, "sets"] = tuple(sorted(set(feats)))
            self._save_index()
            return
        r = self.index.loc[i]
        flat = {**BASELINE, **json.loads(r["overrides"])}
        X, _ = cm.generate(make_settings(flat), self.recipe(i), int(r["n_shocks"]), int(r["seed"]))
        path = self.root / f"{i}.pkl"
        feats = pickle.loads(path.read_bytes()) if path.exists() else {}
        feats = {k: v for k, v in feats.items() if k in have}
        feats.update(compute_sets(X, missing, self.pca_basis, self.n_jobs))
        path.write_bytes(pickle.dumps(feats))
        self.index.at[i, "sets"] = tuple(sorted(set(feats)))
        self._save_index()
        for s in missing:
            self._mem.pop((i, s), None)

    # Write the index to disk, plus a readable CSV copy.
    def _save_index(self):
        self.index.to_pickle(self.root / "index.pkl")
        self.index.drop(columns=["sets"]).to_csv(self.root / "index.csv")   # human-readable copy

    # Feature tables for one dataset, cached in memory after the first read.
    def features(self, i, sets):
        need = [s for s in sets if (i, s) not in self._mem]
        if need:
            self.ensure(i, need)
            feats = pickle.loads((self.root / f"{i}.pkl").read_bytes())
            for s in need:
                self._mem[(i, s)] = feats[s]
        return {s: self._mem[(i, s)] for s in sets}

    # The mix a dataset was generated with.
    def recipe(self, i):
        return tuple(float(self.index.at[i, c]) for c in P_COLS)

    # Ids of the datasets matching a pandas query on the index.
    def select(self, query=None):
        if len(self.index) == 0:
            return []
        return list(self.index.index if not query else self.index.query(query).index)


# =====================================================================
# 4) Which datasets to build
# =====================================================================


# Every mix of the 4 types on a grid with the given step (0.25 -> 35 mixes, 0.125 -> 165).
def probability_grid(step=0.25):
    n = round(1 / step)
    return [tuple(c / n for c in combo) for combo in product(range(n + 1), repeat=len(NAMES)) if sum(combo) == n]


# Seed for a candidate, derived from its mix and variant so it never changes.
def _seed_for(recipe, variant, base_seed, mode):
    if mode == "common":     # same seed everywhere: common random numbers
        return base_seed
    return base_seed + int(_key({"r": _norm_recipe(recipe), "v": variant}, 8), 16) % 1_000_000


# Specs for every mix on the grid, once per settings variant.
def grid_specs(step=0.25, variants=None, n_shocks=400, seed_mode="distinct", base_seed=20_000):
    variants = variants or {"baseline": {}}
    return [{"recipe": p, "variant": v, "overrides": ov, "n_shocks": n_shocks, "source": "grid",
             "seed": _seed_for(p, v, base_seed, seed_mode)}
            for p in probability_grid(step) for v, ov in variants.items()]


# =====================================================================
# 5) Feature spaces for the NN method
# =====================================================================


# name -> stored sets to join, and which columns to keep (None = all).
# "pca" keeps the first cfg["pca_components"] components.
FEATURE_SPACES = {
    "charlie20": {"sets": ("charlie25",), "columns": "charlie20"},   # current method
    "pca":       {"sets": ("pca50",), "columns": "pca"},             # benchmark: Basic PCA
    "catch22":   {"sets": ("catch22",), "columns": None},            # benchmark: catch22
    # Sam's forward-selected features: 8 features + t_energy_05
    "final9":    {"sets": ("charlie25", "zcr_sa", "c22sel"), "columns": "final9"},
    # final9 + the 5 features Sam's goal-driven forward selection added (NN-gap ladders)
    "final14":   {"sets": ("charlie25", "zcr_sa", "c22sel"), "columns": "final14"},
}

FINAL_9 = ["temporal_skewness", "log_spike_ratio", "log_zcr", "rise_fraction",
           "c22_DN_OutlierInclude_n_001_mdrmd", "c22_CO_Embed2_Dist_tau_d_expfit_meandiff",
           "value_kurtosis", "noise_std_est", "t_energy_05"]
GOAL_5 = ["time_bandwidth", "spectral_rolloff95", "decay_rate", "c22_PD_PeriodicityWang_th0_01", "rms_duration"]
NAMED_COLUMNS = {"final9": FINAL_9, "final14": FINAL_9 + GOAL_5}


# The feature columns a feature space uses.
def space_columns(cfg):
    fs = FEATURE_SPACES[cfg["feature_space"]]
    c = fs["columns"]
    if c == "charlie20":
        return list(cm.CHARLIE20)
    if c == "pca":
        return [f"pc{i + 1:02d}" for i in range(int(cfg.get("pca_components", 10)))]
    if isinstance(c, str):
        return list(NAMED_COLUMNS[c])
    return list(c) if c is not None else None


# Feature table for one dataset in the given feature space.
def space_frame(store, i, cfg):
    fs = FEATURE_SPACES[cfg["feature_space"]]
    parts = store.features(i, fs["sets"])
    # catch22 columns get a "c22_" prefix to match the names in FINAL_9 / GOAL_5
    df = pd.concat([v.add_prefix("c22_") if k in ("catch22", "c22sel") else v for k, v in parts.items()], axis=1)
    cols = space_columns(cfg)
    return df if cols is None else df[cols]


# Robust-scaled feature space: (x - median) / IQR, then arcsinh, fit on the candidates.
class Space:
    # Columns to use (None = all) and the scaling rule.
    def __init__(self, features, scaling="robust_arcsinh"):
        self.features = features
        self.scaling = scaling

    # Learn each feature's median and IQR from the candidates.
    def fit(self, ref_feats):
        if self.features is None:
            self.features = list(ref_feats.columns)
        X = self._clean(ref_feats)
        self.median_ = X.median()
        X = X.fillna(self.median_)
        iqr = X.quantile(0.75) - X.quantile(0.25)
        self.scale_ = iqr.where(iqr > 0, X.std()).where(lambda s: s > 0, 1.0)
        return self

    # Scale a feature table with the fitted median and IQR.
    def transform(self, feats):
        X = self._clean(feats).fillna(self.median_)
        Z = (X - self.median_) / self.scale_
        return np.arcsinh(Z.to_numpy()) if self.scaling == "robust_arcsinh" else Z.to_numpy()

    # Keep the chosen columns as floats, with infinities as missing.
    def _clean(self, feats):
        return feats[self.features].astype(float).replace([np.inf, -np.inf], np.nan)


# =====================================================================
# 6) Experiments: score every test against every candidate (cached)
# =====================================================================
DEFAULT_CONFIG = {
    "feature_space": "charlie20",
    "k": 5,                       # neighbors (neighborhood radius = distance to k-th neighbor)
    "n_rounds": 50,               # random reference splits per comparison
    "screen_rounds": 10,          # quick first pass over ALL candidates (None = off: full rounds for all)
    "screen_keep": 8,             # best N per gap from the quick pass get the full n_rounds
    "scaling": "robust_arcsinh",
    "pca_components": 10,         # only for feature_space="pca"
    "candidates": "source == 'initial35'",   # which library candidates to search (None = all)
    "space_fit": "source == 'initial35'",    # which candidates the scaling is learned from
    "plausible_rule": "ci_overlap",          # or "top_n" (uses plausible_top_n)
    "plausible_top_n": 3,
    "seed": 0,
}


# The three gaps between a candidate R and a test G, averaged over n_rounds random splits, with 95% intervals.
def fast_gaps(R, G, k=5, n_rounds=200, seed=0):
    from scipy.spatial.distance import cdist
    m = min(len(R) // 2, len(G))
    rng = np.random.default_rng(seed)
    out = np.empty((n_rounds, 3))
    g_lab = np.r_[np.zeros(m), np.ones(m)]
    chance = (m - 1) / (2 * m - 1)
    for r in range(n_rounds):
        perm = rng.permutation(len(R))
        R1, R2 = R[perm[:len(R) - m]], R[perm[len(R) - m:]]
        Gs = G[rng.choice(len(G), m, replace=False)]
        D11 = cdist(R1, R1)
        np.fill_diagonal(D11, np.inf)
        r_k = np.partition(D11, k - 1, axis=1)[:, k - 1]
        in_b = cdist(R2, R1) <= r_k[None, :]
        in_g = cdist(Gs, R1) <= r_k[None, :]
        P = np.vstack([R2, Gs])
        D = cdist(P, P)
        np.fill_diagonal(D, np.inf)
        nb = np.argpartition(D, k - 1, axis=1)[:, :k]
        own = (g_lab[nb] == g_lab[:, None]).mean()
        out[r] = [(own - chance) / (1 - chance),
                  in_b.any(axis=1).mean() - in_g.any(axis=1).mean(),
                  in_b.any(axis=0).mean() - in_g.any(axis=0).mean()]
    res = {}
    for j, g in enumerate(GAPS):
        res[g] = out[:, j].mean()
        res[f"{g}_low"], res[f"{g}_high"] = np.quantile(out[:, j], [0.025, 0.975])
    return res


# Scores tests against candidates in a feature space and caches every score.
class Runner:
    # Scores tests against candidates and caches every comparison.
    def __init__(self, library, tests, cache_dir, verbose=True, n_jobs=-1):
        self.lib, self.tests, self.cache = library, tests, Path(cache_dir)
        self.verbose = verbose
        self.n_jobs = n_jobs   # processes for the comparisons (-1 = all cores, 1 = no parallelism)
        self._spaces = {}

    # Fitted feature space for a config (cached per config).
    def _space(self, cfg):
        fit_ids = self.lib.select(cfg["space_fit"])
        key = _key({"fs": cfg["feature_space"], "cols": space_columns(cfg), "scaling": cfg["scaling"],
                    "fit": sorted(fit_ids)})
        if key not in self._spaces:
            ref = pd.concat([space_frame(self.lib, i, cfg) for i in fit_ids], ignore_index=True)
            cols = list(ref.columns)
            self._spaces[key] = (Space(cols, cfg["scaling"]).fit(ref), key)
        return self._spaces[key]

    # Gaps for these candidates at n_rounds, computing only the ones not cached yet.
    def _raw_scores(self, cfg, n_rounds, test_id, cand_ids, source):
        space, space_key = self._space(cfg)
        skey = _key({"space": space_key, "k": cfg["k"], "n_rounds": n_rounds, "seed": cfg["seed"],
                     "v": FEATURE_SET_VERSION})
        path = self.cache / "scores" / skey / f"{test_id}.pkl"
        have = pd.read_pickle(path) if path.exists() else pd.DataFrame()
        missing = [c for c in cand_ids if c not in have.index]
        if missing:
            G = space.transform(space_frame(source or self.tests, test_id, cfg))
            Rs = [space.transform(space_frame(self.lib, c, cfg)) for c in missing]
            args = dict(k=cfg["k"], n_rounds=n_rounds, seed=cfg["seed"])
            if self.n_jobs == 1 or len(missing) < 4:
                res = [fast_gaps(R, G, **args) for R in Rs]
            else:
                from joblib import Parallel, delayed
                res = Parallel(n_jobs=self.n_jobs)(delayed(fast_gaps)(R, G, **args) for R in Rs)
            rows = [{"id": c, **r} for c, r in zip(missing, res)]
            have = pd.concat([have, pd.DataFrame(rows).set_index("id")])
            path.parent.mkdir(parents=True, exist_ok=True)
            have.to_pickle(path)
        return have.loc[cand_ids]

    # Two-stage scoring: a quick pass over all candidates, then full rounds for the best few per gap.
    def scores(self, cfg, test_id, cand_ids=None, source=None):
        cand_ids = self.lib.select(cfg["candidates"]) if cand_ids is None else list(cand_ids)
        n_rounds = cfg["n_rounds"]
        sr, keep = cfg.get("screen_rounds"), int(cfg.get("screen_keep") or 0)
        if sr and sr < n_rounds and keep and len(cand_ids) > keep:
            screen = self._raw_scores(cfg, sr, test_id, cand_ids, source)
            finalists = []
            for g in GAPS:
                for c in screen.sort_values(g).index[:keep]:
                    if c not in finalists:
                        finalists.append(c)
            out = self._raw_scores(cfg, n_rounds, test_id, finalists, source)
            out.attrs["n_screened"] = len(cand_ids)
            return out
        out = self._raw_scores(cfg, n_rounds, test_id, cand_ids, source)
        out.attrs["n_screened"] = len(cand_ids)
        return out

    # Estimate every test's mix with every config. One row per test, gap and estimate.
    def run(self, experiments, test_ids, gaps=GAPS):
        rows = []
        t0 = time.perf_counter()
        for n_e, (name, cfg) in enumerate(experiments):
            for t in test_ids:
                S = self.scores(cfg, t)
                truth = np.array(self.tests.recipe(t))
                t_variant = self.tests.index.at[t, "variant"]
                for g in gaps:
                    ranked = S.sort_values(g)
                    best = ranked.iloc[0]
                    if cfg["plausible_rule"] == "top_n":
                        plaus = ranked.iloc[:cfg["plausible_top_n"]]
                    else:
                        plaus = ranked[ranked[f"{g}_low"] <= best[f"{g}_high"]]
                    best_variant = self.lib.index.at[best.name, "variant"]
                    for est_name, est in [("best", np.array(self.lib.recipe(best.name))),
                                          ("plausible", np.array([self.lib.recipe(i) for i in plaus.index]).mean(0))]:
                        l1 = float(np.abs(est - truth).sum())
                        rows.append({"experiment": name, **{k: cfg[k] for k in ("feature_space", "k", "n_rounds", "scaling")},
                                     "candidates": cfg["candidates"] or "all", "n_candidates": S.attrs.get("n_screened", len(S)),
                                     "n_finalists": len(S),
                                     "test": t, "test_variant": t_variant,
                                     "true_mix": cm.label(truth), "gap": g, "estimate": est_name,
                                     "method": f"NN [{name}] {g.replace('_gap', '')} / {est_name}",
                                     **{f"est_{SHORT[n]}": v for n, v in zip(NAMES, est)},
                                     "l1_error": l1, "mix_accuracy": 1 - l1 / 2,
                                     "best_candidate": best.name, "best_variant": best_variant,
                                     "variant_match": best_variant == t_variant,
                                     "n_plausible": len(plaus),
                                     "floor": best[g], "floor_ci_low": best[f"{g}_low"],
                                     "floor_ci_high": best[f"{g}_high"],
                                     "match_found": bool(best[f"{g}_low"] <= 0)})
            if self.verbose:
                print(f"experiment {n_e + 1}/{len(experiments)} '{name}' done "
                      f"({time.perf_counter() - t0:.0f} s total)")
        return pd.DataFrame(rows)


# =====================================================================
# 7) Comparison tables
# =====================================================================
# One row per method: mean accuracy and L1 error with a bootstrap 95% CI.
def summarize(results, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    best = results.loc[results.groupby("test")["l1_error"].idxmin(), "method"].value_counts()
    rows = []
    for m, g in results.groupby("method", sort=False):
        e = g["l1_error"].to_numpy()
        boot = rng.choice(e, (n_boot, len(e))).mean(1)
        row = {"method": m, "mix_accuracy": 1 - e.mean() / 2, "mean_l1_error": e.mean(),
               "l1_low_2.5%": np.quantile(boot, 0.025), "l1_high_97.5%": np.quantile(boot, 0.975),
               "worst_l1_error": e.max(), "times_best": int(best.get(m, 0)), "of": g["test"].nunique()}
        if "match_found" in g and g["match_found"].notna().any():
            row["match_found_rate"] = g["match_found"].astype(float).mean()
            if "variant_match" in g:
                row["variant_match_rate"] = g["variant_match"].astype(float).mean()
            if "floor" in g:
                row["mean_floor"] = g["floor"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").sort_values("mean_l1_error")


# =====================================================================
# 8) Objective for a future refinement search
# =====================================================================
# Generate one new mix, store it, and score it against a test (used by the searches).
def score_recipe(runner, cfg, test_id, recipe, overrides=None, seed=None, n_shocks=400, variant="search"):
    spec = {"recipe": recipe, "variant": variant, "overrides": overrides or {}, "n_shocks": n_shocks, "source": "search",
            "seed": seed if seed is not None else _seed_for(recipe, variant, 40_000, "distinct")}
    sets = FEATURE_SPACES[cfg["feature_space"]]["sets"]
    verbose, runner.lib.verbose = runner.lib.verbose, False
    try:
        (i,) = runner.lib.add([spec], sets=sets)
    finally:
        runner.lib.verbose = verbose
    return runner.scores(cfg, test_id, cand_ids=[i]).iloc[0]


# =====================================================================
# 9) Your own dataset (unknown or known mix)
# =====================================================================
# A dataset you bring (array of shocks) that can be scored like a test.
class ExternalData:
    # Wrap a dataset you bring (e.g. a CSV of shocks) so it can be scored like a test.
    def __init__(self, X, pca_basis=None, n_jobs=1):
        self.X = np.asarray(X, dtype=np.float64)
        self.id = "ext_" + hashlib.md5(self.X.tobytes()).hexdigest()[:12]
        self.pca_basis, self.n_jobs, self._f = pca_basis, n_jobs, {}

    # Feature sets for the external dataset, computed on first use.
    def features(self, i, sets):
        need = [s for s in sets if s not in self._f]
        if need:
            self._f.update(compute_sets(self.X, need, self.pca_basis, self.n_jobs))
        return {s: self._f[s] for s in sets}


# Estimated mix of an external dataset from every NN version.
def estimate_external(runner, data, experiments, gaps=GAPS, estimate="plausible", baselines=(),
                      true_mix=None, use_catch22=False):
    rows = []
    for name, cfg in experiments:
        S = runner.scores(cfg, data.id, source=data)
        for g in gaps:
            ranked = S.sort_values(g)
            best = ranked.iloc[0]
            if cfg["plausible_rule"] == "top_n":
                plaus = ranked.iloc[:cfg["plausible_top_n"]]
            else:
                plaus = ranked[ranked[f"{g}_low"] <= best[f"{g}_high"]]
            est = (np.array(runner.lib.recipe(best.name)) if estimate == "best"
                   else np.array([runner.lib.recipe(i) for i in plaus.index]).mean(0))
            rows.append({"method": f"NN [{name}] {g.replace('_gap', '')} / {estimate}",
                         **dict(zip(NAMES, est)), "floor": best[g], "match_found": bool(best[f"{g}_low"] <= 0),
                         "best_variant": runner.lib.index.at[best.name, "variant"]})
    if baselines:
        f = _cm_feats(data, None, use_catch22)
        for e in baselines:
            for m, est in e.estimate(None, f).items():
                rows.append({"method": m, **dict(zip(NAMES, est))})
    out = pd.DataFrame(rows).set_index("method")
    if true_mix is not None:
        out["l1_error"] = (out[list(NAMES)] - np.asarray(true_mix, float)).abs().sum(1)
        out = out.sort_values("l1_error")
    return out

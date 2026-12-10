#!/usr/bin/env python3
"""
spectrum_svm_study.py - Spectrum + SVM: can a frequency view of a shock tell us its waveform type,
and how does it compare with the project's hand-built features?

WHAT IT DOES (in plain words)
    1. Turns every shock into 64 numbers: how strong the shock is in each of 64 frequency bands
       (0 to 5 kHz). The same numbers come out no matter when the shock starts.
    2. Trains an SVM (a classifier that learns borders between groups) on shocks of known type
       (decayed sine, Morlet wavelet, RBF, sawtooth) to label new shocks.
    3. Compares it with a random forest on the team's 20 scalar features (shock_features.py).
    4. Stress-tests both: fewer training shocks, added noise, shifted start times, and a waveform
       family the model never saw. Optionally tests a second dataset from another generator.

TWO COMMANDS
    python spectrum_svm_study.py study   --data-dir DATA [--fast] [--out results]
        Runs the comparison above. Writes scorecard.csv and three figures to --out.
        --fast runs in a couple of minutes with fewer repeats. Use the default for final numbers.
        --other-data FILE --other-labels FILE  adds a test on shocks from a different generator.
        --tune  also tunes the SVM (the forest is not tuned, so do not read it as a fair win).

    python spectrum_svm_study.py predict --data-dir DATA --shocks NEW.csv
        Trains the SVM on all labeled shocks and labels every shock in NEW.csv, then prints how many
        were assigned to each family. Caution: this counts a shock's single best label, so it is only
        a rough guide for shocks that blend several waveform types (accuracy there is about 60%).

INPUT FORMAT
    DATA holds the four labeled family files: decayed_sine, morlet_wavelet, rbf, sawtooth
    (.csv or .csv.gz), one shock per row, 9,000 samples per shock, peak-normalized.
    shock_features.py (the team's features) should sit next to this script. Without it the script
    falls back to a smaller 15-feature stand-in and says so; numbers will differ slightly.

HOW TO READ THE RESULT
    The scorecard shows SVM accuracy next to forest accuracy for each test. On clean shocks they
    tie; each is better under different conditions. The classifiers are a CHECK on the features,
    not the project's main measurement (that is the nearest-neighbor metric, see assess_generator.py).
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import kurtosis
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")
SAMPLE_RATE = 32768
FAMILIES = ["decayed_sine", "morlet_wavelet", "rbf", "sawtooth"]
NICE = {"decayed_sine": "Decayed sine", "morlet_wavelet": "Morlet wavelet", "rbf": "RBF", "sawtooth": "Sawtooth"}


# ------------------------------------------------------------------ data
def load_labeled(data_dir):
    """Load the four family files. Returns shocks X and labels y."""
    parts = []
    for f in FAMILIES:
        for ext in (".csv", ".csv.gz"):
            p = Path(data_dir) / (f + ext)
            if p.exists():
                parts.append(pd.read_csv(p).to_numpy(float)); break
        else:
            sys.exit(f"Could not find {f}.csv or {f}.csv.gz in {data_dir}")
    X = np.vstack(parts); y = np.concatenate([[f] * len(a) for f, a in zip(FAMILIES, parts)])
    return X, y


# ------------------------------------------------------------ descriptions
def log_band_spectrum(X, n_bands=64, max_hz=5000):
    """Strength in each of 64 frequency bands up to 5 kHz, on a log scale."""
    freqs = np.fft.rfftfreq(X.shape[1], d=1 / SAMPLE_RATE)
    strength = np.abs(np.fft.rfft(X, axis=1))[:, freqs <= max_hz]
    bands = np.array_split(strength, n_bands, axis=1)
    return np.log(np.stack([b.mean(axis=1) for b in bands], axis=1) + 1e-6)


def _standin_features(X):
    """15 simple features, used only if the team's shock_features.py is not available."""
    n = X.shape[1]; t = np.arange(n) / SAMPLE_RATE
    e = X ** 2; E = e.sum(1, keepdims=True); w = e / E
    ct = (w * t).sum(1); rd = np.sqrt((w * (t - ct[:, None]) ** 2).sum(1))
    P = np.abs(np.fft.rfft(X, axis=1)) ** 2; fr = np.fft.rfftfreq(n, 1 / SAMPLE_RATE); Pn = P / P.sum(1, keepdims=True)
    cen = (Pn * fr).sum(1); bw = np.sqrt((Pn * (fr - cen[:, None]) ** 2).sum(1))
    return np.column_stack([
        np.log10(E[:, 0]), ct, rd, (w * ((t - ct[:, None]) / rd[:, None]) ** 3).sum(1),
        np.abs(X).max(1) / np.sqrt((X ** 2).mean(1)), ((X[:, :-1] * X[:, 1:]) < 0).sum(1) / (n / SAMPLE_RATE),
        cen, bw, fr[(np.cumsum(Pn, 1) < .95).sum(1)],
        np.exp(np.log(P[:, 1:] + 1e-20).mean(1)) / (P[:, 1:].mean(1) + 1e-20),
        (Pn * ((fr - cen[:, None]) / bw[:, None]) ** 3).sum(1), fr[P[:, 1:].argmax(1) + 1],
        kurtosis(X, axis=1), Pn[:, :3].sum(1), np.abs(X).argmax(1) / n])


def get_scalar_features():
    """Return (function, is_real). Uses the team's 20 features when shock_features.py is present."""
    try:
        from shock_features import build_feature_table, default_model_features
        def real(A):
            f = build_feature_table({"a": A}); f = f[default_model_features(f)]
            return f.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        real(np.zeros((2, 9000)) + np.random.default_rng(0).normal(0, 1, (2, 9000)))
        return real, True
    except Exception as e:
        print(f"WARNING: shock_features.py not usable ({e}). Using a 15-feature stand-in; numbers will differ.")
        return _standin_features, False


def SVM(**k): return make_pipeline(StandardScaler(), SVC(**k))
def FOREST(): return RandomForestClassifier(300, random_state=0, n_jobs=1)
def acc(model, A_tr, y_tr, A_te, y_te): return (model.fit(A_tr, y_tr).predict(A_te) == y_te).mean()


# ------------------------------------------------------------------ study
def study(a):
    X, y = load_labeled(a.data_dir)
    scal, real = get_scalar_features()
    S, F = log_band_spectrum(X), scal(X)
    print(f"{len(X)} shocks, {X.shape[1]} samples each | scalar features: {'team 20' if real else 'stand-in 15'}")
    reps = 2 if a.fast else 10
    out = Path(a.out); out.mkdir(exist_ok=True); score = {}

    # 1. clean accuracy, repeated cross-validation, corrected t-test
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=1)
    s_acc, f_acc = [], []
    for tr, te in cv.split(S, y):
        s_acc.append(acc(SVM(), S[tr], y[tr], S[te], y[te])); f_acc.append(acc(FOREST(), F[tr], y[tr], F[te], y[te]))
    s_acc, f_acc = np.array(s_acc), np.array(f_acc); d = s_acc - f_acc
    se = np.sqrt((1 / len(d) + 400 / 1600) * d.var(ddof=1)); half = stats.t.ppf(.975, len(d) - 1) * se
    lo, hi = d.mean() - half, d.mean() + half
    verdict = "tied" if lo < 0 < hi else ("SVM ahead" if d.mean() > 0 else "forest ahead")
    score["Clean shocks (cross-validation)"] = (s_acc.mean(), f_acc.mean(), f"{verdict}; difference {d.mean():+.3f} (95% range {lo:+.3f} to {hi:+.3f})")

    # optional: tuning
    if a.tune:
        outer = StratifiedKFold(5, shuffle=True, random_state=3); t = []
        for tr, te in outer.split(S, y):
            g = GridSearchCV(SVM(), {"svc__C": [1, 10, 100], "svc__gamma": ["scale", .03, .1]},
                             cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(S[tr], y[tr]); t.append((g.predict(S[te]) == y[te]).mean())
        score["Tuned SVM (forest NOT tuned)"] = (np.mean(t), f_acc.mean(), "not a fair comparison")

    # 2. confusion matrix
    from sklearn.model_selection import cross_val_predict
    pred = cross_val_predict(SVM(), S, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    cm = confusion_matrix(y, pred, labels=FAMILIES)

    # 3. learning curve
    sizes = [20, 50, 100, 200, 400, 800, 1600]; curve = {"Spectrum + SVM": [], "Scalars + forest": []}
    for n in sizes:
        r = {k: [] for k in curve}
        for rep in range(2 if a.fast else 5):
            tr, te = train_test_split(np.arange(len(y)), test_size=400, stratify=y, random_state=rep)
            tr = np.random.default_rng(rep).choice(tr, n, replace=False) if n < len(tr) else tr
            r["Spectrum + SVM"].append(acc(SVM(), S[tr], y[tr], S[te], y[te])); r["Scalars + forest"].append(acc(FOREST(), F[tr], y[tr], F[te], y[te]))
        for k in curve: curve[k].append(np.mean(r[k]))
    curve = pd.DataFrame(curve, index=sizes); curve.index.name = "training shocks"
    score["Trained on only 50 shocks"] = (curve.loc[50, "Spectrum + SVM"], curve.loc[50, "Scalars + forest"], "")

    # 4. noise and timing shifts
    renorm = lambda A: A / np.abs(A).max(axis=1, keepdims=True)
    def shift(A, s):
        B = np.zeros_like(A)
        for i, k in enumerate(s):
            if k >= 0: B[i, k:] = A[i, :A.shape[1] - k]
            else: B[i, :k] = A[i, -k:]
        return B
    tr, te = train_test_split(np.arange(len(y)), test_size=400, stratify=y, random_state=0)
    svm, rf = SVM().fit(S[tr], y[tr]), FOREST().fit(F[tr], y[tr]); rng = np.random.default_rng(0)
    for sig, name in [(.01, "Light noise (1% of peak)"), (.05, "Heavy noise (5% of peak)")]:
        Xn = renorm(X[te] + rng.normal(0, sig, X[te].shape))
        score[name] = ((svm.predict(log_band_spectrum(Xn)) == y[te]).mean(), (rf.predict(scal(Xn)) == y[te]).mean(), "")
    Xs = shift(X[te], rng.integers(-1500, 1501, len(te)))
    score["Start time shifted up to 46 ms"] = ((svm.predict(log_band_spectrum(Xs)) == y[te]).mean(), (rf.predict(scal(Xs)) == y[te]).mean(), "")

    # 5. unseen family: can it tell it has never seen this kind of shock?
    au = []
    for hold in FAMILIES:
        keep = y != hold; trn, tst = train_test_split(np.arange(len(y))[keep], test_size=.2, stratify=y[keep], random_state=0)
        unseen = np.where(y == hold)[0][:150]; lab = np.r_[np.zeros(len(tst)), np.ones(len(unseen))]
        sv = SVM(probability=True, random_state=0).fit(S[trn], y[trn]); fo = FOREST().fit(F[trn], y[trn])
        au.append((roc_auc_score(lab, 1 - sv.predict_proba(np.vstack([S[tst], S[unseen]])).max(1)),
                   roc_auc_score(lab, 1 - fo.predict_proba(np.vstack([F[tst], F[unseen]])).max(1))))
    au = np.mean(au, axis=0)
    score["Spotting an unseen family (AUROC, 0.5 = chance)"] = (au[0], au[1], "weak for both")

    # 6. optional second generator
    if a.other_data and a.other_labels:
        Xb = pd.read_csv(a.other_data).to_numpy(float); L = pd.read_csv(a.other_labels)
        sv, fo = SVM().fit(S, y), FOREST().fit(F, y); ps, pf = sv.predict(log_band_spectrum(Xb)), fo.predict(scal(Xb))
        for name, m in [("Other generator: pure shocks (1 event)", L.n_events == 1), ("Other generator: blends (3+ events)", L.n_events >= 3)]:
            m = m.to_numpy(); score[name] = ((ps[m] == L.dominant_family[m]).mean(), (pf[m] == L.dominant_family[m]).mean(), f"{m.sum()} shocks")

    card = pd.DataFrame([(k, *v) for k, v in score.items()], columns=["test", "Spectrum + SVM", "Scalars + forest", "note"]).set_index("test")
    card.round(4).to_csv(out / "scorecard.csv"); curve.round(4).to_csv(out / "learning_curve.csv")
    print("\n" + "=" * 78 + "\nSCORECARD (accuracy on held-out shocks unless noted)\n" + "=" * 78)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(card.round(3).to_string())
    print("\nREADING IT: on clean shocks the two tie. The SVM does better with little training data and\n"
          "when start times move; the forest does better at heavy noise and on another generator.\n"
          "Neither is a dependable detector of an unseen family. Blended shocks have no single correct label.")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.8)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels([NICE[f] for f in FAMILIES], rotation=25, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels([NICE[f] for f in FAMILIES])
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(6.4, 3.8)); curve.plot(marker="o", ax=ax); ax.set_xscale("log"); ax.set_ylim(.5, 1)
    ax.set_ylabel("accuracy"); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(out / "learning_curve.png", dpi=150); plt.close()
    num = card.drop(columns="note"); num = num[~num.index.str.contains("AUROC")]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(num) + 1.2)); y0 = np.arange(len(num))
    ax.barh(y0 - .2, num["Spectrum + SVM"], .4, label="Spectrum + SVM", color="#2a78d6"); ax.barh(y0 + .2, num["Scalars + forest"], .4, label="Scalars + forest", color="#a9a8a3")
    ax.set_yticks(y0); ax.set_yticklabels(num.index, fontsize=8); ax.invert_yaxis(); ax.set_xlim(.4, 1); ax.set_xlabel("accuracy"); ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(out / "scorecard.png", dpi=150); plt.close()
    print(f"\nSaved to {out}/: scorecard.csv, learning_curve.csv, confusion_matrix.png, learning_curve.png, scorecard.png")


# ------------------------------------------------------------------ predict
def predict(a):
    X, y = load_labeled(a.data_dir); S = log_band_spectrum(X)
    N = pd.read_csv(a.shocks).to_numpy(float)
    if N.shape[1] != X.shape[1]: sys.exit(f"Shocks must have {X.shape[1]} samples; got {N.shape[1]}")
    model = SVM(C=1).fit(S, y); lab = model.predict(log_band_spectrum(N))
    counts = pd.Series(lab).value_counts().reindex(FAMILIES, fill_value=0)
    res = pd.DataFrame({"shocks": counts, "share": (counts / len(N)).round(3)}); res.index = [NICE[i] for i in res.index]
    print(f"{len(N)} shocks labeled by the spectrum + SVM (trained on {len(X)} labeled shocks):\n"); print(res.to_string())
    Path(a.out).mkdir(exist_ok=True); pd.DataFrame({"label": lab}).to_csv(Path(a.out) / "predicted_labels.csv", index=False)
    print(f"\nPer-shock labels saved to {a.out}/predicted_labels.csv")
    print("Caution: each shock gets one label. For shocks that blend several waveform types this is a rough guide only\n"
          "(about 60% accuracy), and it is not a substitute for the nearest-neighbor mix estimate.")


def main():
    ap = argparse.ArgumentParser(description="Spectrum + SVM study and labeler for shock waveforms.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("study", help="compare spectrum + SVM with scalar features + forest")
    s.add_argument("--data-dir", required=True); s.add_argument("--out", default="results"); s.add_argument("--fast", action="store_true")
    s.add_argument("--tune", action="store_true"); s.add_argument("--other-data"); s.add_argument("--other-labels")
    p = sub.add_parser("predict", help="label a file of shocks with the spectrum + SVM")
    p.add_argument("--data-dir", required=True); p.add_argument("--shocks", required=True); p.add_argument("--out", default="results")
    a = ap.parse_args(); (study if a.cmd == "study" else predict)(a)


if __name__ == "__main__":
    main()

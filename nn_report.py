"""
nn_report.py
Data generation figures, the fair NN comparison used by nn_experiments.ipynb, and its figures.

The comparison is fair by construction: every generation mode gets the same test
mixes, seeds and number of shocks; test mixes come from the same grid as the
candidates; candidates are generated in the same mode as the tests; and every NN
version is scored with the same error (mix accuracy = 1 - L1/2).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import shocks as cm
import nn_pipeline as nnp

# ------------------------------------------------------------------ names used in the report
# Waveform types as the report writes them, in the fixed order of every mix.
TYPE_LABELS = dict(zip(cm.NAMES, ["decayed sine", "Morlet wavelet", "sawtooth", "RBF"]))


# A mix as the report writes it: percentages in the order decayed sine / Morlet wavelet / sawtooth / RBF.
def mix_label(mix):
    mix = np.asarray(mix, float)
    return "/".join(f"{round(100 * x, 1):g}" for x in mix / mix.sum())


# "Number of features" column of Table 1 for one NN config.
def n_features_label(cfg):
    if cfg["feature_space"] == "pca":
        return f"{int(cfg.get('pca_components', 10))} components"
    cols = nnp.space_columns(cfg)
    return str(len(cols)) if cols is not None else "22"


# ------------------------------------------------------------------ data
# Every mix on the grid, generated once per mode.
def candidate_specs(step, modes, n_shocks):
    return nnp.grid_specs(step, {f"mode_{m}": {"mode": m} for m in modes}, n_shocks)


# Pick n_mixes test mixes from the grid; same mixes and seeds in every mode.
def test_mix_specs(step, modes, n_mixes, n_shocks, seed=0):
    grid = nnp.probability_grid(step)
    pick = np.random.default_rng(seed + 42).choice(len(grid), min(n_mixes, len(grid)), replace=False)
    return [{"recipe": grid[j], "variant": f"mode_{m}", "overrides": {"mode": m}, "n_shocks": n_shocks,
             "seed": 7000 + i, "source": "test"} for m in modes for i, j in enumerate(sorted(pick))]


# Query that selects one mode's grid candidates.
def candidate_query(mode):
    return f"source == 'grid' and variant == 'mode_{mode}'"


# (name, config) for every NN version, searching this mode's candidates.
def nn_configs(nn_methods, nn_base, mode):
    base = {k: v for k, v in nn_base.items() if k not in ("gap", "estimate")}
    q = candidate_query(mode)
    return [(name, {**nnp.DEFAULT_CONFIG, **base, **over, "candidates": q, "space_fit": q})
            for name, over in nn_methods.items()]


# Score every NN version on every test in every mode. One row per (method, mode, test).
def run_all(runner, tests, modes, test_ids, nn_methods, nn_base):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it
    # 1) make sure every dataset has the features the methods need (slow part, e.g. catch22),
    #    with its own progress bar. Saved per dataset, so an interrupted run resumes here.
    need = sorted({s for over in nn_methods.values()
                   for s in nnp.FEATURE_SPACES[{**nn_base, **over}["feature_space"]]["sets"]})
    todo = [(store, i) for m in modes
            for store, ids in ((runner.lib, runner.lib.select(candidate_query(m))), (tests, test_ids[m]))
            for i in ids if not set(need) <= set(store.index.at[i, "sets"])]
    for store, i in tqdm(todo, desc="computing features", unit="dataset"):
        store.ensure(i, need)
    # 2) the comparisons
    jobs = [(m, exp, t) for m in modes for exp in nn_configs(nn_methods, nn_base, m) for t in test_ids[m]]
    rows = []
    bar = tqdm(jobs, desc="NN comparisons", unit="test")
    for m, exp, t in bar:
        bar.set_postfix_str(f"{m} | {exp[0]}", refresh=False)
        r = runner.run([exp], [t], gaps=[nn_base["gap"]])
        rows.append(r[r.estimate == nn_base["estimate"]].assign(label=lambda d: d["experiment"], mode=m))
    out = pd.concat(rows, ignore_index=True)
    truth = np.array([tests.recipe(t) for t in out["test"]])
    for j, n in enumerate(cm.NAMES):
        out[f"true_{cm.SHORT[n]}"] = truth[:, j]
    out["n_types"] = (truth > 1e-9).sum(1)
    out["family"] = out["label"].map(family)
    return out


# Which feature family a feature space belongs to.
def family(label):
    if "PCA" in label or "catch22" in label:
        return "outside features"
    if "Selected" in label:
        return "selected features"
    return "hand-built features"


# Table 1 of the report: one row per feature space, all modes pooled, with a 95% CI.
# Also keeps accuracy in each mode and how often each feature space was closest (for the CSV).
def summary_table(res, modes, nn_methods=None, nn_base=None):
    rng = np.random.default_rng(0)
    res = res.assign(case=res["mode"] + "|" + res["test"].astype(str))
    winners = res.loc[res.groupby("case")["l1_error"].idxmin(), "label"].value_counts()
    rows = []
    for lab, g in res.groupby("label"):
        e = g["l1_error"].to_numpy()
        boot = rng.choice(e, (2000, len(e))).mean(1)
        lo, hi = 1 - np.quantile(boot, 0.975) / 2, 1 - np.quantile(boot, 0.025) / 2
        row = {"Feature space": lab, "family": family(lab)}
        if nn_methods is not None:
            row["Number of features"] = n_features_label({**(nn_base or {}), **nn_methods[lab]})
        row.update({"Mix accuracy": 1 - e.mean() / 2, "95% CI": f"{100 * lo:.0f}–{100 * hi:.0f}%"})
        for m in modes:
            row[m] = 1 - g.loc[g["mode"] == m, "l1_error"].mean() / 2
        row["times best"] = f"{int(winners.get(lab, 0))} of {res['case'].nunique()}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Feature space").sort_values("Mix accuracy", ascending=False)


# ------------------------------------------------------------------ figures
MODE_COLORS = {"random": "#257de0", "fixed": "#f47230", "balanced": "#00b894"}
TYPE_COLORS = dict(zip(cm.NAMES, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# Plain matplotlib style used by every figure.
def _style():
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9})


# Show an axis as percentages.
def _pct(ax, axis="x"):
    f = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


# Save a figure (if a path is given) and show it.
def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show()


# True mix next to each method's estimate for a few test mixes.
def fig_true_vs_estimated(res, summary, tests, mode, n_panels=6, path=None):
    _style()
    r = res[res["mode"] == mode]
    best_of_family = summary.reset_index().groupby("family", sort=False)["Feature space"].first().tolist()
    tids = list(dict.fromkeys(r["test"]))[:n_panels]
    ncol = 3; nrow = int(np.ceil(len(tids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, (0.4 * (len(best_of_family) + 1) + 0.9) * nrow),
                             squeeze=False)
    for ax, t in zip(axes.flat, tids):
        bars = [("true mix", np.array(tests.recipe(t)))]
        for lab in best_of_family:
            g = r[(r["label"] == lab) & (r["test"] == t)].iloc[0]
            bars.append((f"{lab}  (L1 {g['l1_error']:.2f})", np.array([g[f"est_{cm.SHORT[n]}"] for n in cm.NAMES])))
        for y, (_, v) in enumerate(bars[::-1]):
            left = 0
            for n, x in zip(cm.NAMES, v):
                ax.barh(y, x, left=left, height=0.7, color=TYPE_COLORS[n], edgecolor="white", linewidth=2)
                if x >= 0.15:
                    ax.text(left + x / 2, y, f"{x:.2f}", ha="center", va="center", fontsize=7, color="white")
                left += x
        ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars[::-1]], fontsize=7.5, color=INK)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_xlim(0, 1); ax.set_xticks([])
        ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
        ax.set_title(f"test: {mix_label(tests.recipe(t))}", loc="left", fontsize=9, color=INK)
    for ax in axes.flat[len(tids):]:
        ax.axis("off")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in TYPE_COLORS.values()], list(TYPE_LABELS.values()),
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"True mix vs. the best feature space of each family ({mode} mode; segment = share of each waveform type)",
                 y=1.06, color=INK, fontsize=11)
    plt.tight_layout()
    _save(fig, path)


# ------------------------------------------------------------------ data generation
# Generate shocks for one mix in one mode with the project's baseline settings.
def generate_shocks(mix, mode="random", n_shocks=100, seed=0):
    return cm.generate(nnp.make_settings({"mode": mode}), mix, n_shocks, seed)


# Time axis in milliseconds for n samples.
def _time_ms(n):
    return np.arange(n) / cm.SAMPLE_RATE * 1000


# 4 shock types x 3 example shocks; the top row zooms in on 30 ms around the peak.
def fig_waveform_grid(seed=0, path=None):
    _style()
    fig, axes = plt.subplots(3, 4, figsize=(15, 6.6))
    rng = np.random.default_rng(seed)
    for j, name in enumerate(cm.NAMES):
        X, _ = generate_shocks(np.eye(4)[j], "random", 100, seed + j)
        for i, idx in enumerate(rng.choice(len(X), 3, replace=False)):
            ax, x = axes[i, j], X[idx]
            t = _time_ms(len(x))
            if i == 0:
                w = int(0.030 * cm.SAMPLE_RATE)
                a = int(np.clip(np.argmax(np.abs(x)) - w // 3, 0, len(x) - w))
                t, x = t[a:a + w], x[a:a + w]
            ax.plot(t, x, color=TYPE_COLORS[name], lw=0.8)
            ax.set_title(f"{TYPE_LABELS[name]} #{idx}", fontsize=9, color=INK)
            if i == 2:
                ax.set_xlabel("time (ms)")
    fig.tight_layout()
    _save(fig, path)


# Same mix in each mode: components per shock (left) and the mix the generator actually produced (right).
def fig_modes(mix, modes=("random", "fixed", "balanced"), n_shocks=400, seed=0, path=None):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    w = 0.8 / len(modes)
    real = {}
    for k, m in enumerate(modes):
        _, C = generate_shocks(mix, m, n_shocks, seed)
        nb = C.sum(1).astype(int)
        v = np.bincount(nb, minlength=11)[1:11] / len(nb)
        axes[0].bar(np.arange(1, 11) + (k - (len(modes) - 1) / 2) * w, v, width=w, color=MODE_COLORS[m], label=m)
        real[m] = C.sum(0) / C.sum()
    axes[0].set_xlabel("components per shock")
    axes[0].set_ylabel("share of shocks")
    axes[0].set_xticks(range(1, 11))
    axes[0].legend(frameon=False, fontsize=8)
    rows = [("recipe", np.asarray(mix, float) / np.sum(mix))] + [(m, real[m]) for m in modes]
    for y, (lab, v) in enumerate(rows[::-1]):
        left = 0
        for nm, x in zip(cm.NAMES, v):
            axes[1].barh(y, x, left=left, color=TYPE_COLORS[nm], edgecolor="white", height=0.7,
                         label=TYPE_LABELS[nm] if y == 0 else None)
            if x > 0.08:
                axes[1].text(left + x / 2, y, f"{x:.0%}", color="white", ha="center", va="center", fontsize=8)
            left += x
    axes[1].set_yticks(range(len(rows)))
    axes[1].set_yticklabels([r[0] for r in rows[::-1]])
    axes[1].set_xticks([])
    axes[1].set_xlim(0, 1)
    axes[1].spines["bottom"].set_visible(False)
    axes[1].legend(ncol=4, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    _save(fig, path)


# ------------------------------------------------------------------ more figures
# Bootstrap 95% CI of a mean.
def _boot_ci(e, n=2000, seed=0):
    b = np.random.default_rng(seed).choice(e, (n, len(e))).mean(1)
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


# Overall accuracy for each generation mode, all methods pooled.
def fig_mode_overall(res, modes, path=None):
    _style()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for j, m in enumerate(modes):
        e = 1 - res.loc[res["mode"] == m, "l1_error"].to_numpy() / 2
        lo, hi = _boot_ci(e)
        ax.bar(j, e.mean(), width=0.6, color=MODE_COLORS.get(m, INK2))
        ax.errorbar(j, e.mean(), yerr=[[e.mean() - lo], [hi - e.mean()]], fmt="none", ecolor=INK2, capsize=4)
        ax.text(j, hi + 0.015, f"{e.mean():.1%}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(modes))); ax.set_xticklabels(modes, color=INK)
    ax.set_ylim(0, 1.08); _pct(ax, "y"); ax.set_ylabel("mix accuracy")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    n = res.groupby("mode").size().iloc[0]
    ax.set_title(f"Overall accuracy by generation mode (all feature spaces, {n} estimates per mode, 95% CI)",
                 loc="left", color=INK, fontsize=10)
    _save(fig, path)


# 2D PCA view of each feature space: the four pure candidates and one test.
def fig_feature_map(runner, library, tests, nn_methods, nn_base, mode, test_id, n_per=250, path=None):
    from sklearn.decomposition import PCA
    _style()
    cfgs = nn_configs(nn_methods, nn_base, mode)
    ncol = min(3, len(cfgs)); nrow = int(np.ceil(len(cfgs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax in axes.flat[len(cfgs):]:
        ax.axis("off")
    idx = library.index
    for ax, (name, cfg) in zip(axes.flat, cfgs):
        space = runner._space(cfg)[0]
        pure = {}
        for j, n in enumerate(cm.NAMES):
            q = idx[(idx["source"] == "grid") & (idx["variant"] == f"mode_{mode}") & (idx[nnp.P_COLS[j]].astype(float) > 0.999)]
            Z = space.transform(nnp.space_frame(library, q.index[0], cfg))
            pure[n] = Z[np.random.default_rng(j).choice(len(Z), min(n_per, len(Z)), replace=False)]
        T = space.transform(nnp.space_frame(tests, test_id, cfg))
        T = T[np.random.default_rng(9).choice(len(T), min(n_per, len(T)), replace=False)]
        pca = PCA(2).fit(np.vstack(list(pure.values())))
        for n, Z in pure.items():
            P = pca.transform(Z)
            ax.scatter(P[:, 0], P[:, 1], s=8, color=TYPE_COLORS[n], alpha=0.45, linewidths=0, label=TYPE_LABELS[n])
        P = pca.transform(T)
        ax.scatter(P[:, 0], P[:, 1], s=8, color=INK, alpha=0.7, linewidths=0, label="test mix")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=9, color=INK, loc="left")
    axes.flat[0].legend(frameon=False, fontsize=7, markerscale=2, loc="best")
    fig.suptitle(f"What the NN sees: each feature space in 2D (test mix {mix_label(tests.recipe(test_id))}, {mode} mode)",
                 x=0.01, ha="left", color=INK, fontsize=11, y=1.03)
    plt.tight_layout()
    _save(fig, path)


# Mean absolute error in each shock type's share, per method.
def fig_error_by_type(res, summary, path=None):
    _style()
    labs = list(summary.index)
    M = np.array([[res.loc[res["label"] == l, f"est_{cm.SHORT[n]}"].sub(res.loc[res["label"] == l, f"true_{cm.SHORT[n]}"]).abs().mean()
                   for n in cm.NAMES] for l in labs])
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(labs) + 1.5))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.15, M.max()), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 * max(0.15, M.max()) else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([TYPE_LABELS[n] for n in cm.NAMES], color=INK)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("mean |estimated − true| share")
    ax.set_title("Which waveform types are hardest to get right?", loc="left", color=INK, fontsize=11)
    _save(fig, path)


# ------------------------------------------------------------------ worked example
# display() in a notebook, print() otherwise.
def _display(x):
    try:
        from IPython.display import display
        display(x)
    except ImportError:
        print(x)


# One unknown dataset, step by step: prints the numbers and makes the report's Figures 5 and 6.
def worked_example(runner, library, tests, nn_methods, nn_base, method, mode="random", seed=2026,
                   n_shocks=400, grid_step=0.125, fig_dir=None):
    _style()
    from sklearn.decomposition import PCA

    # ---- 1) the "unknown" reference: a random mix, NOT on the candidate grid ----
    true_mix = tuple(np.round(np.random.default_rng(seed).dirichlet(np.ones(4)), 3))
    true_mix = tuple(np.array(true_mix) / sum(true_mix))
    (ref_id,) = tests.add([{"recipe": true_mix, "variant": f"mode_{mode}", "overrides": {"mode": mode},
                            "n_shocks": n_shocks, "seed": 9000 + seed, "source": "worked"}])
    truth = np.array(tests.recipe(ref_id))
    cfg = dict(nn_configs(nn_methods, nn_base, mode))[method]
    g = nn_base["gap"]
    cand = library.select(cfg["candidates"])
    rec = pd.DataFrame([library.recipe(c) for c in cand], index=cand, columns=cm.NAMES)
    order = " / ".join(TYPE_LABELS.values())
    print(f"STEP 1  unknown reference: {n_shocks} shocks, {mode} mode, true mix ({order}) = {mix_label(truth)}")
    print(f"        candidates: {len(cand)} datasets ({grid_step}-step grid, {n_shocks} shocks each); "
          f"feature space: {method}")

    # ---- 2) score every candidate: quick pass for all, full pass for the best ----
    quick = runner._raw_scores(cfg, cfg.get("screen_rounds") or cfg["n_rounds"], ref_id, cand, None)
    full = runner.scores(cfg, ref_id)
    ranked = full.sort_values(g)
    best = ranked.iloc[0]
    if cfg.get("plausible_rule") == "top_n":
        plaus = ranked.iloc[:int(cfg.get("plausible_top_n", 5))]
    else:
        plaus = ranked[ranked[f"{g}_low"] <= best[f"{g}_high"]]
    rule_txt = (f"average of the {len(plaus)} lowest gaps" if cfg.get("plausible_rule") == "top_n"
                else "average of every candidate whose interval overlaps the best one's")
    estimate = rec.loc[plaus.index].mean().to_numpy()
    best_mix = rec.loc[best.name].to_numpy()

    # L1 error and accuracy of a mix against the truth.
    def _scores(mix):
        l1 = np.abs(np.asarray(mix) - truth).sum()
        return l1, 1 - l1 / 2, 100 * l1 / 4
    nearest = rec.index[np.abs(rec.to_numpy() - truth).sum(1).argmin()]
    print(f"STEP 2  quick pass ({cfg.get('screen_rounds')} splits) on all {len(cand)} candidates; "
          f"full pass ({cfg['n_rounds']} splits) on the best {len(full)}")
    tab = ranked.head(10).copy()
    tab.insert(0, "mix", [mix_label(library.recipe(i)) for i in tab.index])
    tab["averaged"] = tab.index.isin(plaus.index)
    cols = ["mix"] + [c for gg in nnp.GAPS for c in (gg, f"{gg}_low", f"{gg}_high")] + ["averaged"]
    _display(tab[cols].round(3).reset_index(drop=True).rename_axis("rank"))
    print(f"STEP 3  best candidate {mix_label(best_mix)}: {g.replace('_', ' ')} = {best[g]:.3f} "
          f"(95% CI {best[f'{g}_low']:.3f} to {best[f'{g}_high']:.3f}; includes 0: {best[f'{g}_low'] <= 0})")
    for gg in nnp.GAPS:
        if gg != g:
            print(f"        {gg.replace('_', ' ')} = {best[gg]:.3f}")
    print(f"        candidates averaged ({rule_txt}): {len(plaus)}")
    for i in plaus.index:
        print(f"          {mix_label(library.recipe(i))}   {g.replace('_', ' ')} {full.at[i, g]:.3f}")
    print(f"        grid point closest to the truth: {mix_label(library.recipe(nearest))} "
          f"(ranked #{list(quick.sort_values(g).index).index(nearest) + 1} of {len(cand)} in the quick pass)")
    for lab, mix in [("best candidate", best_mix), (f"estimate (average of the top {len(plaus)})", estimate)]:
        l1, acc, mae = _scores(mix)
        print(f"STEP 4  {lab}: {mix_label(mix)}   L1 = {l1:.3f}, "
              f"mix accuracy = {acc:.1%}, mean abs. error = {mae:.1f} percentage points per type")

    # ---- Figure 5: the reference vs. its best and worst candidate in feature space ----
    space = runner._space(cfg)[0]
    Zr = space.transform(nnp.space_frame(tests, ref_id, cfg))
    far = quick.sort_values(g).index[-1]
    Zb = space.transform(nnp.space_frame(library, best.name, cfg))
    Zf = space.transform(nnp.space_frame(library, far, cfg))
    pca = PCA(2).fit(np.vstack([Zr, Zb, Zf]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, Z, cid, col, lab in [(axes[0], Zb, best.name, "#257de0", f"best candidate {mix_label(best_mix)}"),
                                 (axes[1], Zf, far, "#f47230", f"worst candidate {mix_label(library.recipe(far))}")]:
        P, Q = pca.transform(Zr), pca.transform(Z)
        ax.scatter(P[:, 0], P[:, 1], s=7, color=INK, alpha=0.5, linewidths=0, label="unknown dataset")
        ax.scatter(Q[:, 0], Q[:, 1], s=7, color=col, alpha=0.5, linewidths=0, label=lab)
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(frameon=False, fontsize=8, markerscale=2.5, loc="upper right")
        ax.set_title(f"{g.replace('_', ' ')} = {quick.at[cid, g]:.2f}", loc="left", fontsize=9)
    plt.tight_layout(); _save(fig, fig_dir / "Fig5_feature_space.png" if fig_dir else None)

    # ---- Figure 6: true mix vs. the best candidate and the estimate ----
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    rows = [("true mix", truth), ("best candidate", best_mix), (f"estimate (avg. of top {len(plaus)})", estimate)]
    for yi, (lab, v) in enumerate(rows[::-1]):
        left = 0
        for n, x in zip(cm.NAMES, v):
            ax.barh(yi, x, left=left, height=0.7, color=TYPE_COLORS[n], edgecolor="white", linewidth=2,
                    label=TYPE_LABELS[n] if yi == 0 else None)
            if x >= 0.07:
                ax.text(left + x / 2, yi, f"{x:.0%}", ha="center", va="center", fontsize=8, color="white")
            left += x
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.spines[["bottom", "left"]].set_visible(False)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    _save(fig, fig_dir / "Fig6_estimate.png" if fig_dir else None)
    if fig_dir:
        print("Figures 5 and 6 saved to", fig_dir)


# Table 2 of the report: accuracy of each estimation rule over random mixes that fall between grid points.
def compare_plausible_rules(runner, library, tests, nn_methods, nn_base, method, mode="random", n_refs=20,
                            threshold=0.05, n_shocks=400, fig_dir=None):
    _style()
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it
    cfg = dict(nn_configs(nn_methods, nn_base, mode))[method]
    g = nn_base["gap"]
    cand = library.select(cfg["candidates"])
    rec_all = pd.DataFrame([library.recipe(c) for c in cand], index=cand)

    # (Weighted) average mix of the given candidates.
    def _avg(ids, w=None):
        return np.average(rec_all.loc[ids].to_numpy(), axis=0, weights=w)

    best_rule, ceiling = "Single best candidate", "Closest grid point (needs the answer)"
    rules = {   # name (as in Table 2) -> function(ranked scores) -> estimated mix
        "Average of the 5 lowest gaps": lambda S: _avg(S.index[:5]),
        "Average of every candidate whose interval overlaps the best one's":
            lambda S: _avg(S.index[S[f"{g}_low"] <= S[f"{g}_high"].iloc[0]]),
        "Average of the 3 lowest gaps": lambda S: _avg(S.index[:3]),
        best_rule: lambda S: _avg(S.index[:1]),
    }

    rng = np.random.default_rng(123)
    specs = [{"recipe": tuple(rng.dirichlet(np.ones(4))), "variant": f"mode_{mode}", "overrides": {"mode": mode},
              "n_shocks": n_shocks, "seed": 9100 + i, "source": "rule_test"} for i in range(n_refs)]
    ref_ids = tests.add(specs)
    rows = []
    for t in tqdm(ref_ids, desc="random unknown mixes"):
        S = runner.scores(cfg, t).sort_values(g)
        truth = np.array(tests.recipe(t))
        for name, f in rules.items():
            rows.append({"rule": name, "test": t, "l1": np.abs(f(S) - truth).sum()})
        oracle = np.abs(rec_all.to_numpy() - truth).sum(1).min()
        rows.append({"rule": ceiling, "test": t, "l1": oracle})
    R = pd.DataFrame(rows)
    R["accuracy"] = 1 - R["l1"] / 2

    base = R[R.rule == best_rule].set_index("test")["accuracy"]
    boot_rng = np.random.default_rng(0)
    tab = []
    for name, d in R.groupby("rule", sort=False):
        a = d.set_index("test")["accuracy"]
        b = boot_rng.choice(a.to_numpy(), (2000, len(a))).mean(1)
        diff = (a - base).to_numpy()
        lo, hi = np.quantile(b, 0.025), np.quantile(b, 0.975)
        tab.append({"Estimation rule": name, "Mix accuracy": a.mean(), "95% CI": f"{100 * lo:.1f}–{100 * hi:.1f}%",
                    "CI low": lo, "CI high": hi,
                    "vs single best (pp)": 100 * diff.mean(), "beats single best": f"{(diff > 1e-9).sum()} of {len(a)}",
                    "mean abs. error (pp per type)": 100 * d["l1"].mean() / 4})
    tab = pd.DataFrame(tab).set_index("Estimation rule")
    # usable rules by accuracy, then the ceiling last (it needs the true answer)
    tab = pd.concat([tab.drop(index=ceiling).sort_values("Mix accuracy", ascending=False), tab.loc[[ceiling]]])
    _display(tab[["Mix accuracy", "95% CI"]].style.format({"Mix accuracy": "{:.1%}"}))

    # ---- figure: simple horizontal bars with 95% CI ----
    T = tab.loc[[r for r in tab.index if r in rules]].iloc[::-1]
    T = T.rename(index={"Average of every candidate whose interval overlaps the best one's":
                        "Average of every candidate whose\ninterval overlaps the best one's"})
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(T) + 1.2))
    y = np.arange(len(T))
    ax.barh(y, T["Mix accuracy"], height=0.6, color="#257de0")
    ax.errorbar(T["Mix accuracy"], y, xerr=[T["Mix accuracy"] - T["CI low"], T["CI high"] - T["Mix accuracy"]],
                fmt="none", ecolor="#666666", capsize=3, elinewidth=1)
    ax.set_xlim(max(0, T["CI low"].min() - 0.05), 1.0)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_yticks(y); ax.set_yticklabels(T.index, color="#191919")
    ax.set_xlabel("mix accuracy (95% CI)")
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.axvline(tab.at[ceiling, "Mix accuracy"], color=INK2, lw=1, ls="--")
    ax.set_title("Which candidates to average? (dashed = closest grid point, needs the answer)",
                 loc="left", fontsize=10)
    _save(fig, fig_dir / "W5_plausible_rules.png" if fig_dir else None)
    return tab

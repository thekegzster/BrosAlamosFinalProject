# Characterization of AI-Generated Time-Series Data

Bros Alamos (Charlie Keglovitz, Samuel Carter, Ronith Dulam), with Dr. Samuel Myren and Mr. Adam Watts, Los Alamos National Laboratory.

Code for the nearest-neighbor (NN) geometry metric from our final report. The metric compares a generated set of shocks with a reference set and reports three gaps (distribution, fidelity and coverage), each with a 95% confidence interval. The notebook uses it to estimate the mix of the four waveform types (decayed sine / Morlet wavelet / sawtooth / RBF) in a dataset, and reproduces the report's Figures 1, 5, 6 and 7 and Tables 1 and 2.

## Setup

Python 3.10 or newer. Install the packages:

```
pip install -r requirements.txt
```

Keep every file in the same folder. Then open `nn_experiments.ipynb` and choose *Run All*.

The first run generates every dataset and computes its features. On the 1/8 grid (165 candidates per mode) this takes about 35 minutes; later runs load everything from `cache/` and take seconds. Delete `cache/` to start over. The settings are in the notebook's **Knobs** cell; `GRID_STEP = 0.25` gives a faster, coarser first run.

## Files

| File | What it does |
|---|---|
| `nn_experiments.ipynb` | Runs the whole comparison and makes the figures and tables |
| `nn_report.py` | The comparison, figures, worked example and averaging-rule table used by the notebook |
| `nn_pipeline.py` | Dataset storage and caching, feature spaces, and the nearest-neighbor gaps |
| `shocks.py` | Generates shocks and computes the features |
| `generate_time_series.py` | The shock generator, with our added `fixed` and `balanced` modes |
| `basis_functions.py` | The four waveform types the generator sums |
| `zcr_sa_features.py` | Noise-robust zero-crossing rate and spike ratio features |
| `feature_study.py` | Condensed file containing full implementation of feature selection methods, and gap validation
| `demo_notebook.ipynb` | Demonstration of feature selection process and gap validation

`generate_time_series.py` and `basis_functions.py` come from the Los Alamos Machine Learning Shock Time-Series framework. 

## Your own data

Set `HANDED_CSV` in the Knobs cell to a CSV of shocks (one shock per row, 9,000 samples at 32,768 Hz) to estimate its mix with every feature space. Set `HANDED_TRUE_MIX` too if you know the mix.

## Scope

The metric was validated only on peak-normalized shocks from this generator, and it compares shape, not severity. Rerun the validation before using it on new data or after changing the generator (see Sections 2 and 7 of the report).

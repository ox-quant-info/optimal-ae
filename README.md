# Optimal and Practical Amplitude Estimation at Any Depth

Numerical experiments for the paper by **Jona Erle and Bálint Koczor**.

This repository contains the classical simulations, trial data and plotting code for Figures 1–6. The simulations sample the measurement outcomes directly using Pr(+1 | m, λ) = cos²(mλ). No quantum hardware or quantum SDK is needed.

## Reproduce the paper

From the repository root, create a Python environment. The commands below use macOS or Linux. The pinned analysis environment was tested with Python 3.14.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The plots use Computer Modern via LaTeX. Install a full TeX Live distribution (MacTeX on macOS) with `latex`, `dvipng` and the Type 1 Computer Modern fonts on your path. To check the numbers without a TeX installation, run `python reproduce.py --no-plots`.

The default command reads the archived trials, recomputes the statistics, checks them against the reference CSVs and writes six PDFs to `output/figures/`. The corresponding tables are saved to `output/data/`. No simulation is launched by this command.

| Figure | Comparison | Recomputed CSV files |
| --- | --- | --- |
| 1 | Error versus depth at Q = 100,000 and λ = 0.5 | depth |
| 2 | Median and 95th-percentile errors at the Heisenberg limit | budget_variants, budget_scores |
| 3 | Hard query budgets and uniformly sampled angles | depth_checks |
| 4 | Entropic windows, fixed and depth-dependent tilt | entropic_fixed_ls, depth_variants_p95, ratio_intervals |
| 5 | Estimator and schedule variants | depth_variants_p95, ratio_intervals, budget_variants |
| 6 | Six normalised windows at M = 1,000 | Computed analytically in [figure6.py](plots/figure6.py) |

The additional file `budget_check_hae.csv` gives the hard-budget results for HAE at each budget in Figure 2.

## Rerun simulations

```bash
# Repeat one batch for each method and experiment group, then compare with the archive.
python simulate.py --verify

# Run one complete design (HAE, Q = 100,000, D = 32).
python simulate.py --run run0005

# Full rerun. This is a substantial computation.
python simulate.py --group all --workers 4
python reproduce.py --replay
```

Each completed design is checkpointed in `replay/`. Repeating a command skips completed designs. Remove the corresponding checkpoints before changing simulation settings. The groups `calibration`, `depth`, `pooled` and `budget` can also be run separately. Start with one worker on memory-constrained machines. The largest likelihood grids can require substantial memory per worker.

`--replay` requires all four groups and uses the new trials for all tables and figures. It overwrites the generated output only. Run `python reproduce.py` again to restore the results from the archived trials.

### Numerical environments

The original runs used two environments. The calibration, main comparisons, random angles and low-depth modified GAE used Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1. The fixed and dynamic entropic windows, HAE–MLE and Heisenberg-limit modified GAE used Python 3.14.2, NumPy 2.4.6 and SciPy 1.18.0. The archive stores the original batch seeds and sampled angles. Random variate generation and floating-point operations can differ between machines and library versions.

`--verify` checks resource bounds and local repeatability, and reports which batches match the archived errors and query counts. Use `--strict` to fail on any batch discrepancy. In the pinned analysis environment on macOS, 35 of 41 representative batches matched. Differences occurred for low-depth power-law AE, ULSAE, GAE and modified GAE, and for pooled-angle ULSAE and GAE. Use the archived trials for the exact paper numbers.

## Experimental design

- **Calibration.** At each of five budgets Q = 1,000 × 4ʲ, j = 0,…,4, the algorithms share 5,000 uniformly sampled angles. We score each feasible configuration by its largest Qε₉₅ over the five budgets. See `calibration_scores.csv` and [the candidate definitions](data/candidates.json). The original feasibility screening and shortlist are fixed inputs.
- **Depth sweep.** The permitted depths are M = 2ʲ, j = 0,…,20. The internal depth cap is the smaller of M and the rounded-down depth rule in Table I. Figure 1 uses the calibrated settings with the GAE localisation fraction increased from 0.25 to 0.5. Identical fixed-angle designs reuse observations. The random-angle experiment uses the same vector of 10,000 angles for each method and cap.
- **Budget sweep.** Q = 2ʲ, j = 10,…,20. Among the shortlisted configurations we minimise mean Qε₉₅ using the same fixed-angle trials as the plot. This selection is specific to the benchmark. Figure 2 shows eight methods. Figure 5 includes HAE–MLE and modified GAE. The confidence bands do not account for selection.
- **Errors.** Each evaluation uses 10,000 trials. We report the absolute angular error in radians and take empirical quantiles at one-based rank 1 + ceil((n−1)p). Quantile intervals use binomial ranks. For ratios, [intervals.py](ae/intervals.py) evaluates the discrete percentile bootstrap distribution for independent samples. The HAE self-ratio is exactly one.
- **Query counts.** Randomised schedules use an expected budget. HAE redraws schedules costing more than twice their expected cost before measurement. Hard-budget comparisons retain only trials with realised cost at most Q. The original measurements are reused.

## Code and data

- [ae/algorithms.py](ae/algorithms.py) implements the measurement model, schedules and batch simulator. [ae/estimators.py](ae/estimators.py) and [ae/mle.py](ae/mle.py) implement the classical estimators. Adaptive algorithms are in [ae/adaptive.py](ae/adaptive.py) and appendix variants are in [ae/variants.py](ae/variants.py).
- [runs.json](data/runs.json) lists 1,228 distinct simulation runs. Each record specifies the method, budget Q, design cap D, batch size and a zero-based index into [settings.json](data/settings.json). An empty settings entry uses the variant-specific settings in `ae/variants.py`. [points.json](data/points.json) maps displayed caps and candidate IDs to runs. Equivalent designs can share a run, for example when two caps permit the same odd depths.
- The four group archives in `data/` contain 8,945,000 pairs of absolute errors and realised query counts. For example, `np.load("data/depth.npz")["run0005_errors"]` gives the errors for the example above. Replace `_errors` by `_queries` to read the corresponding costs. The keys in `seeds.npz` are run IDs. The keys in `angles.npz` are `calibration` and `pooled`.
- In the files, `uniform` and `gaussian` denote ULSAE and GLSAE. The labels `t2`, `t4` and `t8` denote fixed entropic tilts. The dynamic EAE variants are `tilt_ls` and `tilt_mle`. Modified GAE is called `gae_mod` in the depth sweep and `gae_combined` in the budget sweep.
- [reference/](reference/) contains independent exports of the original numerical summaries for regression checks. Generated tables and PDFs are excluded from Git.

## Attribution

The ChebAE implementation adapts [Rall and Fuller's code](https://github.com/qiskit-community/ChebAE). See [the implementation notes](ae/adaptive.py) and [the third-party Apache 2.0 licence](THIRD_PARTY_LICENSE.txt).

# esvm-polar-symmetry

## Revised experiments for manuscript symmetry-4731370

- [Download the revised reproduction archive](https://github.com/ivanpeleshchak/esvm-polar-symmetry/releases/download/v1.0.0/esvm-polar-symmetry_symmetry-4731370_revised_experiments.zip)
- [View the revised results, diagnostics, figures, and reproduction instructions](revision/README.md)

The revised archive includes the original experiment code and baseline results
under `src/` and `results/`, and the updated analysis and results under `revision/`.
The original baseline archive remains available on the [v1.0.0 release page](https://github.com/ivanpeleshchak/esvm-polar-symmetry/releases/tag/v1.0.0).

## Original v1.0.0 baseline

The commands and manuscript references below describe the original baseline.

Code and results for the computational experiments (Section 6) of

> I. Peleshchak, V. Lytvyn, Y. Maturin, R. Peleshchak, M. Nazarkevych.
> *Equivariant Support Vector Machines with Polar Features for Classification of Linearly
> Nonseparable Classes with Cyclic and Dihedral Symmetry.* Prepared for submission to *Symmetry* (MDPI), 2026.

The package regenerates every number in Tables 1–6 and Figures 1–4 from fixed random seeds.
All data are simulated; **no measured radar data are read or used**. The drone RCS
measurements of Semkin et al. (IEEE DataPort, doi:10.21227/m8xk-dr55) only motivated the
signature model and are not needed.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r environment/requirements.txt
bash scripts/reproduce.sh                              # Windows: scripts\reproduce.bat
```

`reproduce.sh` runs, in order:

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/run_all.py --jobs 2` | `results/raw/*.json`, `results/per_run/*.csv`, `results/logs/*.log`, `results/environment.json`, `results/config_used.json` |
| 2 | `scripts/make_tables.py` | `results/tables/table1.csv` … `table6.csv`, `tables.md`, `text_numbers.json` |
| 3 | `scripts/make_figures.py` | `results/figures/figure1…figure4` (PNG 300 dpi and PDF) |
| 4 | `scripts/sanity_checks.py` | `results/sanity_checks.md`, `results/sanity_checks.json` (exit code 1 if any check fails) |

Run time of the whole pipeline: about 10 minutes on two logical CPUs (Intel Xeon 2.1 GHz);
E1–E2 at N = 1600 take most of it. A single series can be run with
`python scripts/run_all.py --only E1` (choices: `E1`, `E2`, `THM2`, `E34`).

## What reproduces what

| Manuscript | Code | Per-run file |
|---|---|---|
| Equations (22)–(24), Figure 1 | `src/esvm/sim.py` | — |
| Table 1, Table 2, Figure 2 (E1–E2, models M1–M5) | `src/esvm/classification.py` | `E1_per_run.csv`, `E2_per_run.csv` |
| Table 3 (orbit augmentation vs projected kernel, Theorem 2) | `src/esvm/orbit_check.py` | `table3_orbit_vs_projection.csv` |
| Table 4 (annuli, Propositions 2–4) | `geometry.e3a_one` | `E3a_annuli_per_run.csv` |
| Table 5 (dihedral sectors, Theorem 3) | `geometry.e3c` | `E3c_sectors.csv` |
| Figure 3 (rose classes, Theorem 4) | `geometry.e3b` | `E3b_rose_lambda.csv` |
| Section 6.4 thresholds (Theorem 5, Corollary 2) | `geometry.e4a` | `E4a_separability_grid.csv` |
| Section 6.4 complete-class recovery (Theorem 6) | `geometry.e4b` | `E4b_recovery_lambda.csv` |
| Table 6, Figure 4 (finite-sample centre error) | `geometry.e4c_one` | `E4c_centre_error_per_run.csv` |
| Equation (25) (symmetry diagnostic, illustration only) | `scripts/sanity_checks.py` | `sanity_checks.json` |

All fixed settings (grids, discretizations, solver tolerances, model parameters) and the
seed rules are in `src/esvm/config.py`; a copy is written to `results/config_used.json`.

## Seeds

| Series | Generator | Seed |
|---|---|---|
| E1, E2 (run `rep` = 0…19) | `numpy.random.default_rng` | `1000*rep + N` (E1), `1000*rep + N + 7` (E2); training set drawn first, then the 10^4-point test set |
| Cross-validation | `StratifiedKFold(5, shuffle=True)` | `random_state=0` |
| Table 3 | `default_rng` | `N`; training set, then 4000 test points |
| E3a (rep = 0…49) | `default_rng` | `10**5 + 97*N + rep` |
| E4c (rep = 0…49) | `default_rng` | `7*10**5 + 13*N + int(1000*sigma_n) + rep` |
| E3b, E3c, E4a, E4b | deterministic grids | — |

## Implementation notes that the manuscript relies on

* **No feature standardization.** The radial variable of M3–M5 is `s = 10 log10(sigma_obs)` (dB).
  The 20 Gaussian radial bases `exp(-(s - c_l)^2 / (2 w^2))` have centres at the empirical
  quantiles of the training `s` at 20 equally spaced levels from 0.02 to 0.98 and a common
  width `w = (c_20 - c_1)/19`. They are computed once per run from the training sample (not
  re-estimated inside CV folds) and never from test data. Angular components `cos k phi`,
  `sin k phi` are unnormalized.
* **M4** keeps only `cos 4q phi` (q = 0…6) in E1 and `sin 3q phi` (q = 1…8) in E2; in E2 the
  intercept is fixed at 0 and the model is fitted with LIBLINEAR (`LinearSVC`, hinge loss).
  **M2** uses the projected kernel but a free intercept (see Table 2).
* **M5** uses `(s, cos n phi, sin n phi)` with lambda = 1, n = 4 (E1) and n = 3 (E2).
* **Training time** = CV + final fit + test-set decision function; feature construction is
  timed separately (`time_features`).
* **Table 3**: LIBSVM objective `0.5||h||^2 + C * sum hinge`; with complete D4 orbits,
  `C_aug = C_proj / |G|` (10 and 80). Relative error = `max|f_aug - f_chi| / max|f_aug|`
  over 4000 test points.
* **Hard margin** (E3–E4): LIBSVM, linear kernel, C = 1e7, tol = 1e-7, max_iter = 1e8;
  margin = 1/||w||. **Separability** (E4a): LP feasibility `y_i (w.F_i + b) >= 1` solved by
  HiGHS (`scipy.optimize.linprog`).
* **Noise** (E1–E2): `xi ~ Gamma(shape=32, scale=1/32)`; azimuth error 2 degrees, converted
  to radians. **E4c**: radial noise added about the true centre after labelling; negative
  radii are not truncated (their number is reported in `text_numbers.json`).

## Verified environment

The values in `results/` were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
scikit-learn 1.9.1 (bundled LIBSVM/LIBLINEAR), joblib 1.6.0 and Matplotlib 3.11.2 on Linux
x86-64 (`results/environment.json`). With these versions `sanity_checks.py` confirms that all
printed values of Tables 1–6 are reproduced exactly. Other library versions can change the
last digit of individual entries, mainly through LIBSVM stopping behaviour; timings depend
on hardware.

## License

MIT (see `LICENSE`).

## Versioned availability

Repository: https://github.com/ivanpeleshchak/esvm-polar-symmetry

Release v1.0.0: https://github.com/ivanpeleshchak/esvm-polar-symmetry/releases/tag/v1.0.0

The release archive contains the source code, configurations, supplied numerical results and figures. The publication preflight checked Python syntax and consistency of the saved tables with the supplied manuscript-value file; it did not rerun the complete experiment pipeline.

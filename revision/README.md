# Revised experiments for manuscript symmetry-4731370

Run the commands below from the repository root (`esvm-polar-symmetry`).
The archive includes the original generators, parameter configurations, and
replication seeds. The directories `src/` and `results/raw/` supply the inputs
for the revised analyses. Files under `results/` contain the original baseline.
The revised results and diagnostics are in this `revision/` directory.

The numerical environment is recorded in `revision_environment.json`.
With Python 3.11.9, install the required packages with:

```bash
python -m pip install -r revision/requirements.txt
```

To regenerate the revised results and figures, use a writable output directory:

```bash
python revision/revision_analysis.py . output class
python revision/revision_analysis.py . output geometry
python revision/sensitivity_e12.py . output/sensitivity_E12.json
python revision/revision_figures.py . output output/figures
python revision/figure1_axes.py . output/figures
python revision/recovery_margin_grid.py
```

`revision_figures.py` generates Figures 1–4 at 600 dpi. Run `figure1_axes.py`
after it to add the marked reflection axes to Figure 1. The `figures/` directory
here contains the versions embedded in the revised manuscript.

## Contents and provenance

The revised E1/E2 results include rerun M3/M4 fits and the archived M1/M2/M5
comparisons. Each changed model includes the original and revised C and accuracy,
all 20 fold/candidate diagnostics, and the final-fit diagnostics. The paired files
contain separate 95% t intervals for differences in accuracy across 20 paired runs.
No adjustment for multiple comparisons was applied.

E3a includes both full-circle and old grid deficits, 400 direct hard-margin fits
and their diagnostics. In `res_E34.json`, the rose, sector and centre-recovery grid
results were recomputed. The separate LP separability check and the E4c estimates
come from the baseline. `geometry_diagnostics.json` holds the ordered diagnostics
for the rose, sector and centre-recovery grid fits. The fixed-hyperparameter orbit
check appears in the revised manuscript as Table 4, and its results are archived
under `results/`. `sensitivity.json` contains the neutral geometric XOR study.

### Sensitivity study (Section 6.5 and Table 8)

It repeats E1 and E2 at N = 100 with the 20 replication seeds of Table 1, changing one
setting at a time (class rotation or mirror-axis misalignment, an asymmetric lobe in E1,
the chirality of the E2 class -1 profile, the speckle order M, the azimuth-error standard
deviation and kL), and also fits M5 at lambda = 0.25, 1 and 4. The baseline condition
reproduces the N = 100 accuracies of Table 1 exactly. sensitivity_E12.json holds the
summary with paired 95% t intervals and all per-run accuracies.

## Final manuscript cross-references

Paired contrasts are reported in Table 2, and the sensitivity results are reported in Table 8. The E2 rotation parameter is alpha, so the reflected class uses an axis offset alpha/2. The electrical-length perturbation varies the scalar kL in the simulator at fixed geometry.

recovery_margin_grid.py reproduces the one-dimensional numerical comparison in Section 6.4. Run `python revision/recovery_margin_grid.py` with SciPy installed. The script evaluates the gap in (17) over the full angular interval and numerically maximizes the one-dimensional margin from the proof of Theorem 6. It reports the analytic threshold in (18), the earlier sufficient threshold and the numerical centre-recovery errors for the listed angular scales. The separate finite-grid quadratic-program results remain in res_E34.json.

The original release’s Table 3 refers to the fixed-hyperparameter comparison displayed as Table 4 in the final manuscript. The final annulus, sector and centre results are Tables 5, 6 and 7, respectively.

"""All fixed settings and random-seed rules used for the published numbers.

Nothing in this file is tuned at run time. scripts/run_all.py writes a copy of these
values to results/config_used.json so that every result file can be traced back to them.
"""

# ----------------------------------------------------------------- E1-E2 (Section 6.1-6.2)
# Simulated RCS signatures, Equations (22)-(24) of the manuscript.
TARGETS = {
    # D4: two straight rods through the centre (X-frame, 4 arms) -> m = 2 in (22)
    'quad_small': dict(n_rods=2, kL=9.0, A=0.8, s0=0.12),    # E1 class -1 ("quadrotor A")
    'quad_large': dict(n_rods=2, kL=24.0, A=1.8, s0=0.08),   # E1 class +1 ("quadrotor B")
}
CHIRAL = dict(n=3, kL=5.0, A=2.0, s0=0.1, kappa=0.9)         # E2, Equation (23)
GAMMA_SHAPE_M = 32          # xi ~ Gamma(shape=M, scale=1/M), E[xi] = 1
PHI_ERR_DEG = 2.0           # s.d. of azimuth error delta, converted to radians in code
R0_EMBED = 30.0             # Gaussian-kernel embedding radius s + 30 (s in dB)

N_RADIAL_BASES = 20         # L + 1 Gaussian radial bases
Q_LO, Q_HI = 0.02, 0.98     # centres = equally spaced quantile levels of training s
KMAX = 24                   # harmonic cutoff
N_TEST = 10000
TRAIN_SIZES = (100, 400, 1600)
N_REPS_E12 = 20

C_GRID_RBF = [0.1, 1, 10, 100]
GAMMA_GRID_RBF = [0.005, 0.02, 0.08, 0.3]
C_GRID_LIN = [0.01, 0.1, 1, 10]
CV_FOLDS = 5
CV_SEED = 0                 # StratifiedKFold(shuffle=True, random_state=CV_SEED)
LIBLINEAR_MAX_ITER = 20000  # M4 in E2 (no intercept), LinearSVC(loss='hinge')
LIBLINEAR_INTERCEPT_SCALING = 10


def seed_e12(which, N, rep):
    """Seed of the generator used for one E1/E2 run (training set first, then test set)."""
    return 1000 * rep + N + (0 if which == 'E1' else 7)


# ----------------------------------------------------------------- Table 3 (orbit augmentation)
THM2_SIZES = (100, 200, 400)
THM2_N_TEST = 4000
THM2_GAMMA = 0.08
THM2_C_AUG = 10.0           # C of the orbit-augmented problem
# C of the projected-kernel problem: C_proj = |G| * C_aug (sum-of-hinge objective)
THM2_TOL = 1e-6


def seed_thm2(N):
    return N


# ----------------------------------------------------------------- E3-E4 (Sections 6.3-6.4)
HARD_C = 1e7                # hard margin approximated by LIBSVM with large C
HARD_TOL = 1e-7
HARD_MAX_ITER = 10 ** 8

E3A = dict(a_m=0.4, b_m=1.0, a_p=1.3, b_p=1.9, n=4, lam=1.0,
           sizes=(50, 100, 200, 400, 800, 1600, 3200, 6400), reps=50, n_dirs=1440)
E3B = dict(R0=1.25, rho=0.2, g=0.3, n=4, R1_extra=0.3, n_angles=1440,
           r_inner=0.02, lam_lo=0.02, lam_hi=1.0, n_lam=22)
E3C = dict(configs=[(0.5, 1.2, 4, 1.0), (0.3, 2.0, 3, 0.7), (1.0, 1.4, 6, 2.0)],
           n_points=2000, radii=(1.0, 2.0))
E4A = dict(a_m=0.1, b_m=0.9, a_p=1.0, b_p=1.2, eps_lo=0.0, eps_hi=0.6, n_eps=31,
           centre_angle=0.7, lam=1.0, n_angles=720)
E4B = dict(a_m=0.05, b_m=0.5, a_p=1.0, b_p=1.2, eps=0.25, centre_angle=0.6,
           lam_lo=0.03, lam_hi=3.0, n_lam=25, n_angles=720)
E4C = dict(a_m=0.05, b_m=0.5, a_p=1.0, b_p=1.2, eps=0.25, sizes=(100, 400, 1600),
           noise=(0.0, 0.05), reps=50, C=100.0, lams=(0.1, 1.0))


def seed_e3a(N, rep):
    return 10 ** 5 + 97 * N + rep


def seed_e4c(N, noise, rep):
    return 7 * 10 ** 5 + 13 * N + int(1000 * noise) + rep

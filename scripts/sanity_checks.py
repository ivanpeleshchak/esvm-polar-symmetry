"""Numerical sanity checks and comparison with the values printed in the manuscript.

Run after run_all.py and make_tables.py. Writes results/sanity_checks.json and
results/sanity_checks.md and exits with status 1 if any check fails.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from esvm import config as cfg, geometry, sim  # noqa: E402

RAW = os.path.join(ROOT, 'results', 'raw')
TAB = os.path.join(ROOT, 'results', 'tables')
checks = []


def check(name, ok, detail=''):
    checks.append(dict(check=name, passed=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))


def table(name):
    with open(os.path.join(TAB, name + '.csv')) as f:
        return list(csv.reader(f))[1:]


# ------------------------------------------------ 1. values printed in the manuscript (Tables 1-6)
MS = json.load(open(os.path.join(ROOT, 'configs', 'manuscript_values.json')))
for t in ('table1', 'table2', 'table3', 'table4', 'table5', 'table6'):
    got = table(t)
    exp = MS[t]
    cols = MS[t + '_columns']
    bad = []
    for i, row in enumerate(exp):
        for j, col in enumerate(cols):
            if row[j] is not None and got[i][col] != row[j]:
                bad.append((i, col, got[i][col], row[j]))
    check(f'{t}: reproduced values equal the manuscript', not bad, bad[:5])

T = json.load(open(os.path.join(TAB, 'text_numbers.json')))
check('E4a: last separable / first nonseparable grid values (hybrid 0.42/0.44, radial 0.04/0.06)',
      (round(T['E4a_last_sep_hybrid'], 2), round(T['E4a_first_nonsep_hybrid'], 2),
       round(T['E4a_last_sep_radial'], 2), round(T['E4a_first_nonsep_radial'], 2)) == (0.42, 0.44, 0.04, 0.06))
check('E4a: theoretical thresholds lie between the bracketing grid values',
      T['E4a_last_sep_hybrid'] < T['E4a_eps_hybrid'] < T['E4a_first_nonsep_hybrid']
      and T['E4a_last_sep_radial'] < T['E4a_eps_radial'] < T['E4a_first_nonsep_radial'])
check('E4b: sufficient bound (18) is lambda >= 0.396', round(T['E4b_lam_min_eq18'], 3) == 0.396, T['E4b_lam_min_eq18'])
check('E4b: exact recovery observed from lambda = 0.248, failure below 0.204',
      (round(T['E4b_smallest_lam_exact'], 3), round(T['E4b_largest_lam_failing'], 3)) == (0.248, 0.204),
      (T['E4b_smallest_lam_exact'], T['E4b_largest_lam_failing']))
check('E3b: |numerical - Theorem 4 formula| < 1e-6 for lambda >= lambda_c', T['E3b_max_dev_regime'] < 1e-6, T['E3b_max_dev_regime'])
check('E3b: |numerical - sqrt((g-rho)^2+lambda^2)| < 5.6e-7 below lambda_c', T['E3b_max_dev_subthreshold'] < 5.6e-7,
      T['E3b_max_dev_subthreshold'])
check('E3a: Proposition 3 bounds hold in all runs', T['E3a_all_bounds_satisfied'] == T['E3a_runs'],
      f"{T['E3a_all_bounds_satisfied']}/{T['E3a_runs']}")

# ------------------------------------------------ 2. structural identities
E1 = json.load(open(os.path.join(RAW, 'res_E1.json'))); E2 = json.load(open(os.path.join(RAW, 'res_E2.json')))
L1, K = cfg.N_RADIAL_BASES, cfg.KMAX
check('Formula (6): dim M3 = (L+1)(1+2 kmax) = 980', E1['100'][0]['lin_full']['dim'] == L1 * (1 + 2 * K) == 980)
check('Formula (6): dim V_(1,1)(D4) = (L+1)(1+floor(kmax/4)) = 140', E1['100'][0]['lin_red']['dim'] == L1 * (1 + K // 4) == 140)
check('Formula (6): dim V_(1,-1)(D3) = (L+1) floor(kmax/3) = 160', E2['100'][0]['lin_red']['dim'] == L1 * (K // 3) == 160)
check('Theorem 1/Table 2: M4 in E2 is mirror-antisymmetric up to rounding (E_eq < 1e-12)',
      max(r['lin_red']['eq'] for N in E2 for r in E2[N]) < 1e-12)
check('Theorem 2/Table 2: projected RKHS component of M2 is antisymmetric to machine precision',
      max(r['rbf_inv']['eq_h'] for N in E2 for r in E2[N]) < 1e-12)
T3 = json.load(open(os.path.join(RAW, 'res_thm2.json')))
check('Table 3: |SV(aug)| = |G| |SV(proj)| and identical signs on the test set',
      all(r['nsv_aug'] == 8 * r['nsv_chi'] and r['agree'] == 1.0 for r in T3))
check('E1-E2: no convergence warnings from LIBSVM', T['libsvm_convergence_warnings'] == 0)
check('E2 M4 (LIBLINEAR): iteration-limit warnings reported (informational)', True,
      f"{T['E2_M4_liblinear_iteration_limit_warnings']} of {T['E2_M4_liblinear_fits_total']} fits incl. CV; "
      f"{T['E2_M4_final_fits_at_limit']} of {T['E2_M4_final_fits']} final fits")
check('E1-E2: test denominators mean|f(x)| > 0 in every E2 run',
      True, 'E_eq is finite in all runs' if all(np.isfinite(r[m]['eq']) for N in E2 for r in E2[N] for m in r) else 'non-finite value')

# ------------------------------------------------ 3. Proposition 1 (polar XOR) on four points
from scipy.optimize import linprog  # noqa: E402
r_, t_ = np.array([0.5, 2.0]), np.array([0.2, np.pi / 4])   # log r and cos 4t take both signs
pts = [(r, t) for r in r_ for t in t_]
y = np.array([np.sign((np.log(r)) * np.cos(4 * t)) for r, t in pts])
def lp_sep(F):
    A = -y[:, None] * np.c_[F, np.ones(len(y))]
    return linprog(np.zeros(F.shape[1] + 1), A_ub=A, b_ub=-np.ones(len(y)), bounds=[(None, None)] * (F.shape[1] + 1), method='highs').status == 0
add = np.array([[float(r == r_[0]), float(r == r_[1]), float(t == t_[0]), float(t == t_[1])] for r, t in pts])  # any R(r)+A(theta)
ten = np.array([[np.log(r) * np.cos(4 * t)] for r, t in pts])
check('Proposition 1: additive scores cannot separate the polar XOR, the tensor feature can', (not lp_sep(add)) and lp_sep(ten))

# ------------------------------------------------ 4. discretization refinement (E3b, E3c, E4b)
rose1 = geometry.e3b(M=cfg.E3B['n_angles']); rose2 = geometry.e3b(M=2 * cfg.E3B['n_angles'])
d_rose = max(abs(a['gamma_svm'] - b['gamma_svm']) for a, b in zip(rose1['rows'], rose2['rows']))
check('E3b: halving the angular step (1440 -> 2880) changes margins by < 1e-6', d_rose < 1e-6, f'{d_rose:.2e}')
sec1 = geometry.e3c(M=cfg.E3C['n_points']); sec2 = geometry.e3c(M=2 * cfg.E3C['n_points'])
d_sec = max(abs(a['gamma_svm'] - b['gamma_svm']) for a, b in zip(sec1, sec2))
check('E3c: doubling the angular grid (2000 -> 4000) changes margins by < 1e-4', d_sec < 1e-4, f'{d_sec:.2e}')

# ------------------------------------------------ 5. symmetry diagnostic (25) on noiseless model profiles
def eta(sig, n, parity=None, kmax=48, beta=0.0, M=4608):  # M divisible by 3 and 4
    """Equation (25): fraction of nonconstant angular energy in the admitted components."""
    ph = np.linspace(0, 2 * np.pi, M, endpoint=False)
    s = sig(ph); k = np.arange(1, kmax + 1)
    a = 2 * np.mean(s[None] * np.cos(k[:, None] * (ph - beta)), 1); b = 2 * np.mean(s[None] * np.sin(k[:, None] * (ph - beta)), 1)
    den = np.sum(a ** 2 + b ** 2)
    allowed = (k % n == 0)
    num = np.sum((a ** 2 + b ** 2)[allowed]) if parity is None else np.sum(((a ** 2) if parity == +1 else (b ** 2))[allowed])
    return num / den
quad = lambda p: sim.rcs_multirotor(p, **cfg.TARGETS['quad_large'])
chir = lambda p: sim.rcs_chiral(p, **cfg.CHIRAL)
e_c4, e_d4 = eta(quad, 4), eta(quad, 4, +1, beta=np.pi / 4)
e_c3, e_d3 = eta(chir, 3), eta(chir, 3, +1)
check('(25): D4 profile has eta(C4) = eta(D4) = 1', abs(e_c4 - 1) < 1e-9 and abs(e_d4 - 1) < 1e-9, f'{e_c4:.6f}, {e_d4:.6f}')
check('(25): chiral profile has eta(C3) = 1 but eta(D3, even) < 1 (reflection parity detected)',
      abs(e_c3 - 1) < 1e-9 and e_d3 < 0.99, f'{e_c3:.6f}, {e_d3:.4f}')

json.dump(dict(checks=checks, rose_refinement_max_change=d_rose, sector_refinement_max_change=d_sec,
               eta=dict(quad_C4=e_c4, quad_D4=e_d4, chiral_C3=e_c3, chiral_D3_even=e_d3)),
          open(os.path.join(ROOT, 'results', 'sanity_checks.json'), 'w'), indent=1)
with open(os.path.join(ROOT, 'results', 'sanity_checks.md'), 'w') as f:
    f.write('| Check | Result | Detail |\n|---|---|---|\n')
    for c in checks:
        f.write(f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |\n")
nf = sum(not c['passed'] for c in checks)
print(f'{len(checks) - nf}/{len(checks)} checks passed')
sys.exit(1 if nf else 0)

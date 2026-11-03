"""Regenerate Figures 1-4 of Section 6 (PNG 300 dpi and PDF) into results/figures/."""
import collections
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from esvm import config as cfg, sim  # noqa: E402

RAW = os.path.join(ROOT, 'results', 'raw')
OUT = os.path.join(ROOT, 'results', 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.25})


def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300)
    plt.close(fig)


# Figure 1: modelled E1 profiles, Equation (22)
phi = np.linspace(0, 2 * np.pi, 3601)
fig, ax = plt.subplots(figsize=(6.5, 3.3))
for key, lab in (('quad_small', 'Quadrotor A (model, E1 class $-1$)'), ('quad_large', 'Quadrotor B (model, E1 class $+1$)')):
    ax.plot(np.degrees(phi), sim.rcs_multirotor(phi, **cfg.TARGETS[key]), lw=1.6, label=lab)
ax.set_xlim(0, 360); ax.set_ylim(0, None)
ax.set_xlabel('Azimuth (degrees)'); ax.set_ylabel('Modelled RCS (linear units)')
ax.legend(fontsize=8, frameon=False, loc='upper right')
save(fig, 'figure1_e1_profiles')

# Figure 2: mean E1 accuracy versus N
E1 = json.load(open(os.path.join(RAW, 'res_E1.json')))
Ns = [int(n) for n in E1]
fig, ax = plt.subplots(figsize=(6.5, 3.45))
for m, lab in (('rbf', 'M1: conventional RBF'), ('rbf_inv', 'M2: projected RBF'),
               ('lin_full', 'M3: full harmonic'), ('lin_red', 'M4: selected harmonic')):
    ax.plot(Ns, [100 * np.mean([r[m]['acc'] for r in E1[str(n)]]) for n in Ns], marker='o', lw=1.6, label=lab)
ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels(Ns); ax.set_ylim(69, 92)
ax.set_xlabel('Training sample size $N$'); ax.set_ylabel('Mean test accuracy (%)')
ax.legend(fontsize=8, frameon=False, loc='lower right', ncol=2)
save(fig, 'figure2_e1_accuracy')

# Figure 3: rose margin versus lambda (Theorem 4) with the numerical hard-margin values of E3
R = json.load(open(os.path.join(RAW, 'res_E34.json')))
b = R['E3b']; g, rho, lc = b['g'], b['rho'], b['lam_c']
lo, hi = np.linspace(0.02, lc, 200), np.linspace(lc, 1.0, 400)
fig, ax = plt.subplots(figsize=(6.5, 3.45))
ax.plot(hi, g / np.sqrt(1 + rho ** 2 / hi ** 2), lw=1.8, label='Theorem 4 (optimal-margin regime)')
ax.plot(lo, np.sqrt((g - rho) ** 2 + lo ** 2), ls='--', lw=1.8, label='Numerical subthreshold expression')
pts = sorted(b['rows'], key=lambda r: r['lam'])
ax.plot([r['lam'] for r in pts], [r['gamma_svm'] for r in pts], 'k.', ms=5, label='Numerical hard-margin solution')
ax.axvline(lc, ls=':', lw=1.6, label=r'Threshold $\lambda_c$')
ax.set_xlim(0.02, 1.0); ax.set_xlabel(r'Angular feature scale $\lambda$'); ax.set_ylabel('Geometric margin')
ax.legend(fontsize=8, frameon=False, loc='lower right')
save(fig, 'figure3_rose_margin')

# Figure 4: E4 centre error for sigma_n = 0.05
c = collections.defaultdict(list)
for r in R['E4c']: c[(r['N'], r['noise'])].append(r)
Ns = sorted({k[0] for k in c})
fig, ax = plt.subplots(figsize=(6.5, 3.45))
for key, lab, mk in (('svm_lam1.0', r'SVM normal inversion, $\lambda = 1$', 'o'), ('kasa_outer', 'Kåsa circle fit (outer class)', 's')):
    m = [np.mean([x[key] for x in c[(N, 0.05)]]) for N in Ns]; s = [np.std([x[key] for x in c[(N, 0.05)]]) for N in Ns]
    ax.errorbar(Ns, m, yerr=s, marker=mk, capsize=3, lw=1.6, label=lab)
ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels(Ns); ax.set_ylim(0, 0.08)
ax.set_xlabel('Training sample size $N$'); ax.set_ylabel(r'Mean centre error $\|\hat c - c\|$')
ax.legend(fontsize=8, frameon=False, loc='upper right')
save(fig, 'figure4_e4_centre_error')
print('figures written to', OUT)

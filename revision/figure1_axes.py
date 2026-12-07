"""Figure 1 with the common D4 reflection axes marked (dashed lines every 45 degrees)."""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'src'))
from esvm import config as cfg, sim

plt.rcParams.update({'font.size': 10, 'axes.grid': False})
phi = np.linspace(0, 2 * np.pi, 3601)
fig, ax = plt.subplots(figsize=(6.5, 3.45))
for a in range(0, 361, 45):
    ax.axvline(a, color='0.55', lw=0.7, ls=(0, (4, 3)), zorder=0)
for key, lab in (('quad_small', 'Quadrotor A (E1 class $-1$)'), ('quad_large', 'Quadrotor B (E1 class $+1$)')):
    ax.plot(np.degrees(phi), sim.rcs_multirotor(phi, **cfg.TARGETS[key]), lw=1.6, label=lab)
ax.plot([], [], color='0.55', lw=0.7, ls=(0, (4, 3)), label='Reflection axes')
ax.set_xlim(0, 360); ax.set_ylim(0, None); ax.set_xticks(range(0, 361, 45))
ax.set_xlabel('Azimuth (degrees)'); ax.set_ylabel('Modelled RCS (linear units)')
ax.legend(fontsize=8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'figure1_e1_profiles.png'), dpi=600)

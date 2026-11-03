"""Run every experiment of Section 6 and write raw results, per-run CSV files and logs.

Usage (from the repository root):
    python scripts/run_all.py [--jobs 2] [--only E1,E2,THM2,E34] [--reps-e12 20]

Outputs
    results/raw/*.json          complete raw results
    results/per_run/*.csv       one row per run (and per model for E1-E2)
    results/logs/*.log          progress, timing and solver diagnostics
    results/environment.json    interpreter, library versions, CPU
    results/config_used.json    copy of src/esvm/config.py values
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from esvm import classification, config as cfg, geometry, orbit_check  # noqa: E402

RES = os.path.join(ROOT, 'results')
for d in ('raw', 'per_run', 'logs'):
    os.makedirs(os.path.join(RES, d), exist_ok=True)


def log(name, *msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(m) for m in msg)
    print(line, flush=True)
    with open(os.path.join(RES, 'logs', f'{name}.log'), 'a') as f:
        f.write(line + '\n')


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def environment():
    import joblib, scipy, sklearn, matplotlib
    cpu = platform.processor()
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    cpu = line.split(':', 1)[1].strip(); break
    except OSError:
        pass
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__, joblib=joblib.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count())


def config_dump():
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()
            if k.isupper()} | {'E3A': cfg.E3A, 'E3B': cfg.E3B, 'E3C': cfg.E3C, 'E4A': cfg.E4A, 'E4B': cfg.E4B, 'E4C': cfg.E4C}


def run_e12(which, reps, jobs):
    out, rows = {}, []
    for N in cfg.TRAIN_SIZES:
        t0 = time.time()
        rs = Parallel(n_jobs=jobs)(delayed(classification.experiment)(which, N, r) for r in range(reps))
        out[str(N)] = rs
        for r, res in enumerate(rs):
            for model, d in res.items():
                rows.append(dict(series=which, N=N, rep=r, seed=cfg.seed_e12(which, N, r), model=model, **d))
        acc = {k: round(100 * np.mean([r[k]['acc'] for r in rs]), 2) for k in rs[0]}
        log(which, f'N={N} reps={reps} wall={time.time() - t0:.1f}s mean acc (%)', acc)
        for k in rs[0]:
            log(which, f'  N={N} {k}: mean train time {np.mean([r[k]["time"] for r in rs]):.3f}s, '
                       f'solver={rs[0][k]["solver"]}, mean n_iter={np.mean([r[k]["n_iter"] for r in rs]):.0f}, '
                       f'convergence warnings={sum(r[k]["conv_warnings"] for r in rs)}')
    json.dump(out, open(os.path.join(RES, 'raw', f'res_{which}.json'), 'w'))
    write_csv(os.path.join(RES, 'per_run', f'{which}_per_run.csv'), rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--only', default='E1,E2,THM2,E34')
    ap.add_argument('--reps-e12', type=int, default=cfg.N_REPS_E12)
    a = ap.parse_args()
    todo = a.only.split(',')
    env = environment()
    json.dump(env, open(os.path.join(RES, 'environment.json'), 'w'), indent=1)
    json.dump(config_dump(), open(os.path.join(RES, 'config_used.json'), 'w'), indent=1, default=str)
    log('run_all', 'environment', env)
    T = time.time()
    if 'THM2' in todo:
        t0 = time.time(); r = orbit_check.run()
        json.dump(r, open(os.path.join(RES, 'raw', 'res_thm2.json'), 'w'), indent=1)
        write_csv(os.path.join(RES, 'per_run', 'table3_orbit_vs_projection.csv'), r)
        for x in r: log('THM2', x)
        log('THM2', f'wall {time.time() - t0:.1f}s')
    for which in ('E1', 'E2'):
        if which in todo:
            run_e12(which, a.reps_e12, a.jobs)
    if 'E34' in todo:
        out = {}
        t0 = time.time()
        out['E3a'] = Parallel(n_jobs=a.jobs)(delayed(geometry.e3a_one)(N, r) for N in cfg.E3A['sizes'] for r in range(cfg.E3A['reps']))
        log('E34', f'E3a done ({time.time() - t0:.1f}s)')
        out['E3b'] = geometry.e3b(); log('E34', 'E3b done')
        out['E3c'] = geometry.e3c(); log('E34', 'E3c done', out['E3c'])
        out['E4a'] = geometry.e4a(); log('E34', 'E4a done')
        out['E4b'] = geometry.e4b(); log('E34', 'E4b done')
        out['E4c'] = Parallel(n_jobs=a.jobs)(delayed(geometry.e4c_one)(N, nz, r) for N in cfg.E4C['sizes']
                                             for nz in cfg.E4C['noise'] for r in range(cfg.E4C['reps']))
        log('E34', f'E4c done ({time.time() - t0:.1f}s total)')
        json.dump(out, open(os.path.join(RES, 'raw', 'res_E34.json'), 'w'))
        write_csv(os.path.join(RES, 'per_run', 'E3a_annuli_per_run.csv'), out['E3a'])
        write_csv(os.path.join(RES, 'per_run', 'E3b_rose_lambda.csv'), out['E3b']['rows'])
        write_csv(os.path.join(RES, 'per_run', 'E3c_sectors.csv'), out['E3c'])
        write_csv(os.path.join(RES, 'per_run', 'E4a_separability_grid.csv'), out['E4a']['rows'])
        write_csv(os.path.join(RES, 'per_run', 'E4b_recovery_lambda.csv'), out['E4b']['rows'])
        write_csv(os.path.join(RES, 'per_run', 'E4c_centre_error_per_run.csv'), out['E4c'])
    log('run_all', f'finished in {time.time() - T:.1f}s')


if __name__ == '__main__':
    main()

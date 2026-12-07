"""Sensitivity of the E1-E2 classifiers (M1-M5) to departures from the assumed labelled symmetry
and to the main simulation parameters. Training size N = 100, 20 replications per condition,
with the same replication seeds as Table 1 (common random numbers across conditions).

M1-M2 follow the archived v1.0.0 procedure; M3-M4 follow the revision protocol (fold-specific
radial bases; E2 M4 by the explicit slack-variable QP with b = 0). M5 uses lambda in {0.25, 1, 4}.

Usage: python sensitivity_e12.py ORIGINAL_ROOT OUTPUT_JSON
"""
from pathlib import Path
import json, sys, platform
import numpy as np
from scipy import sparse
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
import sklearn, scipy, clarabel
from joblib import Parallel, delayed

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / 'src'))
from esvm import classification as cl, config as cfg, sim

N = 100
REPS = cfg.N_REPS_E12


def qp_b0(x, y, C):
    """L2-regularized hinge SVM with b = 0 (slack-variable QP, Clarabel), as in the revision."""
    n, d = x.shape
    z = sparse.csc_matrix(-y[:, None] * x)
    eye = sparse.eye(n, format='csc')
    A = sparse.vstack([sparse.hstack([z, -eye]), sparse.hstack([sparse.csc_matrix((n, d)), -eye])], format='csc')
    P = sparse.diags(np.r_[np.ones(d), np.zeros(n)], format='csc')
    q = np.r_[np.zeros(d), np.full(n, C)]
    s = clarabel.DefaultSettings(); s.verbose = False; s.max_threads = 1
    sol = clarabel.DefaultSolver(P, q, A, np.r_[-np.ones(n), np.zeros(n)], [clarabel.NonnegativeConeT(2 * n)], s).solve()
    assert str(sol.status) == 'Solved', sol.status
    return np.asarray(sol.x[:d])


# ------------------------------------------------------------------ perturbed generators
def sample_e1(n_tot, rng, rot_deg=0.0, body=0.0, M=cfg.GAMMA_SHAPE_M, phi_err=cfg.PHI_ERR_DEG, kl_scale=1.0):
    """Same random-number sequence as sim.sample_pair. rot_deg rotates the class +1 profile, so
    its reflection axes no longer coincide with those of class -1; body adds the asymmetric
    camera/gimbal lobe of sim.rcs_multirotor to both classes (direction 0.3 rad)."""
    out = []
    for name, lab in (('quad_small', -1), ('quad_large', 1)):
        n = n_tot // 2
        phi = rng.uniform(0, 2 * np.pi, n)
        par = dict(cfg.TARGETS[name]); par['kL'] *= kl_scale
        a = np.radians(rot_deg) if lab == 1 else 0.0
        sig = sim.rcs_multirotor(phi - a, body=body, body_dir=0.3, **par)
        sdb = 10 * np.log10(sim.observe(sig, rng, M))
        phi_o = (phi + np.radians(phi_err) * rng.standard_normal(n)) % (2 * np.pi)
        out.append((phi_o, sdb, np.full(n, lab)))
    return tuple(np.concatenate(z) for z in zip(*out))


def sample_e2(n_tot, rng, rot_deg=0.0, kappa_neg=None, M=cfg.GAMMA_SHAPE_M, phi_err=cfg.PHI_ERR_DEG, kl_scale=1.0):
    """Same random-number sequence as sim.sample_chiral. Class -1 is the mirror image about the
    axis rot_deg/2 instead of 0, and may use a different chirality kappa_neg."""
    C = cfg.CHIRAL
    out = []
    for lab, sgn in ((1, 1), (-1, -1)):
        k = n_tot // 2
        phi = rng.uniform(0, 2 * np.pi, k)
        kap = C['kappa'] if (lab == 1 or kappa_neg is None) else kappa_neg
        arg = phi if lab == 1 else np.radians(rot_deg) - phi
        sig = sim.rcs_chiral(arg, C['n'], C['kL'] * kl_scale, C['A'], C['s0'], kap)
        sdb = 10 * np.log10(sim.observe(sig, rng, M))
        phi_o = (phi + np.radians(phi_err) * rng.standard_normal(k)) % (2 * np.pi)
        out.append((phi_o, sdb, np.full(k, lab)))
    return tuple(np.concatenate(z) for z in zip(*out))


CONDITIONS = {
    'E1': [('baseline', {}),
           ('rotation 2.5 deg', dict(rot_deg=2.5)), ('rotation 5 deg', dict(rot_deg=5.0)), ('rotation 10 deg', dict(rot_deg=10.0)),
           ('asymmetric lobe 0.1', dict(body=0.1)), ('asymmetric lobe 0.3', dict(body=0.3)),
           ('M = 8', dict(M=8)), ('M = 128', dict(M=128)),
           ('azimuth error 5 deg', dict(phi_err=5.0)), ('azimuth error 10 deg', dict(phi_err=10.0)),
           ('kL x 0.9', dict(kl_scale=0.9)), ('kL x 1.1', dict(kl_scale=1.1))],
    'E2': [('baseline', {}),
           ('rotation 2.5 deg', dict(rot_deg=2.5)), ('rotation 5 deg', dict(rot_deg=5.0)), ('rotation 10 deg', dict(rot_deg=10.0)),
           ('kappa(-1) = 0.8', dict(kappa_neg=0.8)), ('kappa(-1) = 0.6', dict(kappa_neg=0.6)),
           ('M = 8', dict(M=8)), ('M = 128', dict(M=128)),
           ('azimuth error 5 deg', dict(phi_err=5.0)), ('azimuth error 10 deg', dict(phi_err=10.0)),
           ('kL x 0.9', dict(kl_scale=0.9)), ('kL x 1.1', dict(kl_scale=1.1))],
}


def one(series, label, kw, rep, lam_list):
    rng = np.random.default_rng(cfg.seed_e12(series, N, rep))
    samp = (lambda m: sample_e1(m, rng, **kw)) if series == 'E1' else (lambda m: sample_e2(m, rng, **kw))
    p, s, y = samp(N); pt, st, yt = samp(cfg.N_TEST)
    G, red, nh = (cl.group('D4'), 'D4', 4) if series == 'E1' else (cl.group('D3'), 'D3odd', 3)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=cfg.CV_SEED).split(s, y))
    res = {}
    # M1, M2: archived procedure (v1.0.0 run_rbf)
    Xtr, Xte = cl.cart(p, s), cl.cart(pt, st)
    for name, GG in (('M1', None), ('M2', G)):
        f, info = cl.run_rbf(Xtr, y, Xte, GG)
        res[name] = float(np.mean(np.sign(f(Xte)) == yt))
    # M3, M4: revision protocol with fold-specific radial bases
    for name, kind in (('M3', 'full'), ('M4', red)):
        use_qp = kind == 'D3odd'
        def design(tr, pa, sa):
            c = np.quantile(s[tr], np.linspace(cfg.Q_LO, cfg.Q_HI, cl.L1)); w = (c[-1] - c[0]) / (cl.L1 - 1)
            return cl.feats(pa, sa, kind, c, w)
        def learn(F, z, C):
            if use_qp:
                w = qp_b0(F, z, C); return lambda T: T @ w
            m = SVC(kernel='linear', C=C).fit(F, z); return m.decision_function
        sc = np.zeros((len(cl.CL), 5))
        for i, (tr, va) in enumerate(folds):
            X, V = design(tr, p[tr], s[tr]), design(tr, p[va], s[va])
            for j, C in enumerate(cl.CL):
                sc[j, i] = np.mean(np.where(learn(X, y[tr], C)(V) > 0, 1, -1) == y[va])
        C = cl.CL[np.argmax(sc.mean(1))]
        tr = np.arange(N)
        pred = learn(design(tr, p, s), y, C)(design(tr, pt, st))
        res[name] = float(np.mean(np.where(pred > 0, 1, -1) == yt))
    # M5 at several angular scales (archived procedure: LIBSVM with intercept, C grid by CV)
    for lam in lam_list:
        Ftr = cl.feats(p, s, 'hybrid', None, None, lam=lam, n=nh); Fte = cl.feats(pt, st, 'hybrid', None, None, lam=lam, n=nh)
        m, _ = cl.run_lin(Ftr, y, True)
        res[f'M5 lam={lam}'] = float(m.score(Fte, yt))
    return series, label, rep, res


def main():
    jobs = []
    for series, conds in CONDITIONS.items():
        for label, kw in conds:
            lam_list = (0.25, 1.0, 4.0) if label == 'baseline' else (1.0,)
            jobs += [(series, label, kw, rep, lam_list) for rep in range(REPS)]
    out = Parallel(n_jobs=4, verbose=5)(delayed(one)(*j) for j in jobs)
    rows = [dict(series=a, condition=b, rep=c, **{k: v for k, v in r.items()}) for a, b, c, r in out]
    summary = []
    for series, conds in CONDITIONS.items():
        for label, kw in conds:
            rs = [r for r in rows if r['series'] == series and r['condition'] == label]
            entry = dict(series=series, condition=label, settings=kw)
            for k in rs[0]:
                if k.startswith('M'):
                    a = 100 * np.array([r[k] for r in rs]); entry[k] = dict(mean=a.mean(), sd=a.std())
            for a_, b_ in (('M2', 'M1'), ('M4', 'M3')):
                d = 100 * np.array([r[a_] - r[b_] for r in rs])
                half = 2.093024054408263 * d.std(ddof=1) / np.sqrt(len(d))  # t_{0.975, 19}
                entry[f'{a_}-{b_}'] = dict(mean=d.mean(), lo=d.mean() - half, hi=d.mean() + half)
            summary.append(entry)
            print(series, label, {k: round(v['mean'], 2) for k, v in entry.items() if isinstance(v, dict) and 'mean' in v}, flush=True)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, clarabel=clarabel.__version__)
    Path(sys.argv[2]).write_text(json.dumps(dict(N=N, reps=REPS, environment=env, summary=summary, per_run=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

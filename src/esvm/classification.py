"""E1 (D4, trivial character) and E2 (chiral targets, D3 with chi(R) = 1, chi(S) = -1).

Models (Section 6.1 of the manuscript):
  M1 'rbf'      Gaussian RBF SVM on the Cartesian embedding (s + 30)(cos phi, sin phi)
  M2 'rbf_inv'  the same with the chi-projected kernel K_chi, Equation (5); intercept free
  M3 'lin_full' linear SVM, 20 Gaussian radial bases x all harmonics k <= 24 (980 features)
  M4 'lin_red'  linear SVM, only the harmonics allowed by Corollary 1 (E1: 140, E2: 160);
                in E2 the intercept is fixed at b = 0 (Fix(chi) = {0})
  M5 'lin_hyb'  linear SVM on the three additive hybrid features (s, cos n phi, sin n phi),
                lambda = 1, n = 4 in E1 and n = 3 in E2

Preprocessing: none. No standardization or rescaling of any feature is performed. The radial
variable is s = 10 log10(sigma_obs) in dB; the radial-basis centres and width are computed
once from the training sample of the run (see `experiment`), not re-estimated inside the
cross-validation folds, and never from test data.

Training time: wall-clock time of hyperparameter cross-validation + final fit + evaluation of
the decision function on the 10^4 test points. Feature construction is timed separately
(`time_features`). RBF kernels (Gram matrices) are computed inside the timed block.
"""
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC, LinearSVC

from . import config as cfg
from . import sim

R0 = cfg.R0_EMBED
L1 = cfg.N_RADIAL_BASES
KMAX = cfg.KMAX
NTEST = cfg.N_TEST
CG, GG, CL = cfg.C_GRID_RBF, cfg.GAMMA_GRID_RBF, cfg.C_GRID_LIN


def cart(phi, s):
    """Cartesian embedding used by the Gaussian kernels: radius s + 30 (s in dB)."""
    r = s + R0
    return np.c_[r * np.cos(phi), r * np.sin(phi)]


def group(kind):
    """List of (2x2 matrix, chi(g)). 'D4': trivial character. 'D3': chi(R) = 1, chi(S) = -1,
    with S = diag(1, -1) the reflection theta -> -theta (axis beta = 0)."""
    n, chis = (4, 1) if kind == 'D4' else (3, -1)
    G = []
    for j in range(n):
        a = 2 * np.pi * j / n
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        S = np.diag([1, -1])
        G.append((R, 1)); G.append((R @ S, chis))
    return G


def rbf(X, Y, g):
    d = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * X @ Y.T
    return np.exp(-g * np.maximum(d, 0))


def kchi(X, Y, g, G):
    """Projected kernel K_chi(x, x') = |G|^-1 sum_g chi(g) K(g^-1 x, x') for finite G."""
    return sum(c * rbf(X @ M.T, Y, g) for M, c in G) / len(G)


def harm_list(kind):
    """Angular components t_k: (k, 'c') = cos k phi, (k, 's') = sin k phi (unnormalized)."""
    full = [(0, 'c')] + [(k, t) for k in range(1, KMAX + 1) for t in 'cs']
    if kind == 'full': return full                                        # 49 components
    if kind == 'D4': return [(k, 'c') for k in range(0, KMAX + 1, 4)]      # 7 components
    if kind == 'D3odd': return [(k, 's') for k in range(3, KMAX + 1, 3)]   # 8 components
    if kind == 'hybrid': return None


def feats(phi, s, kind, cen, w, lam=1.0, n=4):
    """Tensor features B_l(s) t_k(phi) with B_l(s) = exp(-(s - c_l)^2 / (2 w^2)), or the
    additive hybrid features (s, lam cos n phi, lam sin n phi)."""
    if kind == 'hybrid':
        return np.c_[s, lam * np.cos(n * phi), lam * np.sin(n * phi)]
    B = np.exp(-0.5 * ((s[:, None] - cen[None]) / w) ** 2)
    T = np.stack([np.cos(k * phi) if t == 'c' else np.sin(k * phi) for k, t in harm_list(kind)], 1)
    return (B[:, :, None] * T[:, None, :]).reshape(len(s), -1)


def cv_select(fit_score, grid, y, folds=cfg.CV_FOLDS, seed=cfg.CV_SEED):
    """Five-fold stratified CV on the training sample only; first maximum of mean accuracy."""
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    best, bs = None, -1
    for p in grid:
        sc = np.mean([fit_score(p, tr, va) for tr, va in skf.split(np.zeros(len(y)), y)])
        if sc > bs: bs, best = sc, p
    return best


def run_rbf(Xtr, ytr, Xte, G=None):
    Kf = (lambda A, B, g: kchi(A, B, g, G)) if G else rbf
    cache = {g: Kf(Xtr, Xtr, g) for g in GG}
    def fs(p, tr, va):
        C, g = p; K = cache[g]
        m = SVC(kernel='precomputed', C=C).fit(K[np.ix_(tr, tr)], ytr[tr])
        return m.score(K[np.ix_(va, tr)], ytr[va])
    C, g = cv_select(fs, [(c, g) for c in CG for g in GG], ytr)
    m = SVC(kernel='precomputed', C=C).fit(cache[g], ytr)
    f = lambda Z: m.decision_function(Kf(Z, Xtr, g))
    return f, dict(C=C, gamma=g, b=float(m.intercept_[0]), solver='LIBSVM',
                   n_iter=int(np.sum(m.n_iter_)), n_sv=int(m.n_support_.sum()), fit_status=int(m.fit_status_))


def run_lin(Ftr, ytr, intercept=True):
    if intercept:
        # LIBSVM with a linear kernel; CV uses the equivalent precomputed linear Gram matrix
        K = Ftr @ Ftr.T
        def fs(C, tr, va):
            m = SVC(kernel='precomputed', C=C).fit(K[np.ix_(tr, tr)], ytr[tr])
            return m.score(K[np.ix_(va, tr)], ytr[va])
        C = cv_select(fs, CL, ytr)
        m = SVC(kernel='linear', C=C).fit(Ftr, ytr)
        return m, dict(C=C, b=float(m.intercept_[0]), solver='LIBSVM',
                       n_iter=int(np.sum(m.n_iter_)), n_sv=int(m.n_support_.sum()), fit_status=int(m.fit_status_))
    # no intercept (M4 in E2): LIBLINEAR, L2-regularized hinge loss, dual solver
    kw = dict(loss='hinge', fit_intercept=intercept, intercept_scaling=cfg.LIBLINEAR_INTERCEPT_SCALING,
              max_iter=cfg.LIBLINEAR_MAX_ITER)
    def fs(C, tr, va):
        m = LinearSVC(C=C, **kw).fit(Ftr[tr], ytr[tr])
        return m.score(Ftr[va], ytr[va])
    C = cv_select(fs, CL, ytr)
    m = LinearSVC(C=C, **kw).fit(Ftr, ytr)
    return m, dict(C=C, b=float(m.intercept_[0]) if intercept else 0.0, solver='LIBLINEAR',
                   n_iter=int(np.max(m.n_iter_)), n_sv=-1, fit_status=0)


def experiment(which, N, rep):
    """One run of E1 or E2 for training size N and repetition rep. Returns a dict per model."""
    rng = np.random.default_rng(cfg.seed_e12(which, N, rep))
    if which == 'E1':
        samp = lambda m: sim.sample_pair('quad_small', 'quad_large', m, rng)
        G, red = group('D4'), 'D4'
    else:
        samp = lambda m: sim.sample_chiral(m, rng)
        G, red = group('D3'), 'D3odd'
    p, s, y = samp(N); pt, st, yt = samp(NTEST)
    # radial-basis centres: 20 equally spaced quantile levels 0.02..0.98 of the training s;
    # common width w = spacing between the extreme centres / 19
    cen = np.quantile(s, np.linspace(cfg.Q_LO, cfg.Q_HI, L1)); w = (cen[-1] - cen[0]) / (L1 - 1)
    res = {}
    Xtr, Xte = cart(p, s), cart(pt, st)
    S = np.diag([1, -1])  # reflection S_0: theta -> -theta
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter('always', ConvergenceWarning)
        for name, GG_ in (('rbf', None), ('rbf_inv', G)):
            nw = len(wlist)
            t0 = time.time(); f, info = run_rbf(Xtr, y, Xte, GG_)
            dte = f(Xte)
            res[name] = dict(acc=float(np.mean(np.sign(dte) == yt)), time=time.time() - t0, time_features=0.0, **info)
            if which == 'E2':
                dr = f(Xte @ S.T); b = info['b']
                res[name]['eq'] = float(np.mean(np.abs(dr + dte)) / np.mean(np.abs(dte)))
                res[name]['eq_h'] = float(np.mean(np.abs(dr + dte - 2 * b)) / np.mean(np.abs(dte - b)))
            res[name]['conv_warnings'] = sum(issubclass(x.category, ConvergenceWarning) for x in wlist[nw:])
        for name, kind, ic in (('lin_full', 'full', True), ('lin_red', red, which == 'E1'), ('lin_hyb', 'hybrid', True)):
            nw = len(wlist)
            tf = time.time()
            if which == 'E2' and kind == 'hybrid':
                Ftr = feats(p, s, 'hybrid', cen, w, n=3); Fte = feats(pt, st, 'hybrid', cen, w, n=3)
            else:
                Ftr, Fte = feats(p, s, kind, cen, w), feats(pt, st, kind, cen, w)
            tf = time.time() - tf
            t0 = time.time(); m, info = run_lin(Ftr, y, ic)
            dte = m.decision_function(Fte)
            res[name] = dict(acc=float(m.score(Fte, yt)), dim=Ftr.shape[1], time=time.time() - t0, time_features=tf, **info)
            if which == 'E2':
                if kind == 'hybrid':
                    Fr = feats(-pt % (2 * np.pi), st, 'hybrid', cen, w, n=3)
                else:
                    Fr = feats((-pt) % (2 * np.pi), st, kind, cen, w)
                res[name]['eq'] = float(np.mean(np.abs(m.decision_function(Fr) + dte)) / np.mean(np.abs(dte)))
            res[name]['conv_warnings'] = sum(issubclass(x.category, ConvergenceWarning) for x in wlist[nw:])
    return res

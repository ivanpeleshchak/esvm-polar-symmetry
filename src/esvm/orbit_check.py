"""Table 3: direct check of Theorem 2 in E1 (D4, trivial character).

Two objectives are compared (LIBSVM, Gaussian kernel gamma = 0.08):
  orbit-augmented:  0.5||h||^2 + C_aug * sum_{i,g} hinge(y_i f(g x_i)),  |S_aug| = |G| N = 8N
  projected kernel: 0.5||h||^2 + C_proj * sum_i hinge(y_i f(x_i)) with K_chi, Equation (5)
With complete orbits and equal weights the two problems coincide when C_proj = |G| C_aug,
i.e. C_aug = C_proj / |G| (here C_aug = 10, C_proj = 80). Because chi is trivial, the
intercept is free in both problems.

Reported quantities on an independent test set of 4000 points from the same generator:
  max_abs_diff = max_j |f_aug(x_j) - f_chi(x_j)|
  rel          = max_abs_diff / max_j |f_aug(x_j)|   ("Relative error" in Table 3)
  agree        = fraction of test points with sign(f_aug) = sign(f_chi)
"""
import numpy as np
from sklearn.svm import SVC

from . import config as cfg
from . import sim
from .classification import cart, group, kchi


def one(N):
    rng = np.random.default_rng(cfg.seed_thm2(N))
    p, s, y = sim.sample_pair('quad_small', 'quad_large', N, rng)
    pt, st, yt = sim.sample_pair('quad_small', 'quad_large', cfg.THM2_N_TEST, rng)
    X, Xt = cart(p, s), cart(pt, st); G = group('D4'); g = cfg.THM2_GAMMA; C = cfg.THM2_C_AUG
    Xa = np.vstack([X @ M.T for M, _ in G]); ya = np.concatenate([y * c for _, c in G])
    ma = SVC(kernel='rbf', gamma=g, C=C, tol=cfg.THM2_TOL).fit(Xa, ya); fa = ma.decision_function(Xt)
    K = kchi(X, X, g, G)
    mc = SVC(kernel='precomputed', C=len(G) * C, tol=cfg.THM2_TOL).fit(K, y)
    fc = mc.decision_function(kchi(Xt, X, g, G))
    return dict(N=N, naug=len(ya), C_aug=C, C_proj=len(G) * C, gamma=g, tol=cfg.THM2_TOL,
                max_abs_diff=float(np.max(np.abs(fa - fc))), rel=float(np.max(np.abs(fa - fc)) / np.max(np.abs(fa))),
                agree=float(np.mean(np.sign(fa) == np.sign(fc))), nsv_aug=int(ma.n_support_.sum()),
                nsv_chi=int(mc.n_support_.sum()), b_aug=float(ma.intercept_[0]), b_chi=float(mc.intercept_[0]),
                n_iter_aug=int(np.sum(ma.n_iter_)), n_iter_chi=int(np.sum(mc.n_iter_)))


def run():
    return [one(N) for N in cfg.THM2_SIZES]

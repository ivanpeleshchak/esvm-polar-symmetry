"""E3 (margins for annuli, sectors and roses) and E4 (unknown centre).

Hard-margin solutions are approximated by LIBSVM (linear kernel) with C = 1e7, tol = 1e-7 and
max_iter = 1e8. The geometric margin is reported as 1/||w|| for the returned canonical weight
vector w (no further normalization); unit normals are w/||w||.

Complete (population) class sets are represented by their extreme points in feature space:
for a fixed angle the feature map is affine in r, so the convex hull of an annular or rose
class image is the convex hull of the images of its radial endpoints. Only the angular
variable is discretized; the grid sizes are given in config.py and stored with the results.
Linear separability (E4a) is decided by an LP feasibility problem
    find (w, b) with y_i (w . F_i + b) >= 1 for all i,
solved by scipy.optimize.linprog(method='highs'); 'separable' means solver status 0 (a
feasible point found), 'nonseparable' means status 2 (infeasible).
"""
import numpy as np
from scipy.optimize import linprog
from sklearn.svm import SVC

from . import config as cfg


def hard(F, y, C=cfg.HARD_C):
    m = SVC(kernel='linear', C=C, tol=cfg.HARD_TOL, max_iter=cfg.HARD_MAX_ITER).fit(F, y)
    w = m.coef_[0]
    return 1 / np.linalg.norm(w), w, m.intercept_[0]


def phi_map(r, th, n, lam):
    """Phi_{id,n,lambda}(x) = (r, lambda cos n theta, lambda sin n theta), Equation (1)."""
    return np.c_[r, lam * np.cos(n * th), lam * np.sin(n * th)]


# ------------------------------------------------------------- E3a: finite samples (Props 3-4)
_A = cfg.E3A
am, bm, ap, bp, n, lam = _A['a_m'], _A['b_m'], _A['a_p'], _A['b_p'], _A['n'], _A['lam']
V = np.linspace(0, 2 * np.pi, _A['n_dirs'], endpoint=False)     # 1440 directions v in S^1
VV = np.c_[np.cos(V), np.sin(V)]


def e3a_one(N, rep):
    """N//2 points per class; angles uniform; radii uniform in r (not in area) on each annulus."""
    rng = np.random.default_rng(cfg.seed_e3a(N, rep))
    k = N // 2
    th = rng.uniform(0, 2 * np.pi, N)
    r = np.r_[rng.uniform(am, bm, k), rng.uniform(ap, bp, N - k)]
    y = np.r_[-np.ones(k), np.ones(N - k)]
    g, w, b = hard(phi_map(r, th, n, lam), y)
    wn = w / np.linalg.norm(w)
    bh, ah = r[y < 0].max(), r[y > 0].min(); dh = ah - bh
    U = np.c_[np.cos(n * th), np.sin(n * th)]; P = U @ VV.T  # N x |V|
    rin = np.where((y[:, None] < 0) & (P >= 0), r[:, None], -np.inf).max(0)
    rout = np.where((y[:, None] > 0) & (P <= 0), r[:, None], np.inf).min(0)
    DN = float(np.max(np.maximum(bh - rin, rout - ah)))   # discretized version of (8)
    wth = float(np.linalg.norm(wn[1:]))
    return dict(N=N, rep=rep, seed=cfg.seed_e3a(N, rep), gamma=float(g), dh=float(dh), DN=DN, wr=float(wn[0]), wth=wth,
                b9_low=bool(dh / 2 <= g + 1e-6), b9_up=bool(g <= dh / 2 + DN + 1e-6),
                b9_wr=bool(wn[0] >= dh / (dh + 2 * DN) - 1e-6),
                b10=bool(wth <= 2 * np.sqrt(DN * (dh + DN)) / (dh + 2 * DN) + 1e-6))


# ------------------------------------------------------------- E3b: rose classes (Theorem 4)
def rose_pop(R0, rho, g, R1, n, lam, M=cfg.E3B['n_angles']):
    """M equally spaced angles (step 360/M deg); for each angle the four radial endpoints:
    inner-class boundary, inner circle r = 0.02, outer-class boundary, outer circle R1."""
    t = np.linspace(0, 2 * np.pi, M, endpoint=False)
    bm_ = R0 + rho * np.cos(n * t) - g; bp_ = R0 + rho * np.cos(n * t) + g
    r = np.r_[bm_, cfg.E3B['r_inner'] * np.ones(M), bp_, R1 * np.ones(M)]
    th = np.r_[t, t, t, t]; y = np.r_[-np.ones(2 * M), np.ones(2 * M)]
    return phi_map(r, th, n, lam), y


def e3b(M=cfg.E3B['n_angles']):
    B = cfg.E3B
    R0, rho, g, n = B['R0'], B['rho'], B['g'], B['n']
    R1 = R0 + rho + g + B['R1_extra']
    lc = np.sqrt(g * rho - rho ** 2)
    out = []
    for lam in np.r_[np.geomspace(B['lam_lo'], B['lam_hi'], B['n_lam']), lc]:
        F, y = rose_pop(R0, rho, g, R1, n, lam, M)
        gs, w, b = hard(F, y)
        wn = w / np.linalg.norm(w); wt = np.array([1, -rho / lam, 0]); wt /= np.linalg.norm(wt)
        out.append(dict(lam=float(lam), gamma_svm=float(gs), gamma_mid=float(g / np.sqrt(1 + rho ** 2 / lam ** 2)),
                        gamma_hyp=float(np.sqrt((g - rho) ** 2 + lam ** 2)), regime=bool(g * rho <= lam ** 2 + rho ** 2),
                        angle_deg=float(np.degrees(np.arccos(min(1, abs(wn @ wt)))))))
    return dict(R0=R0, rho=rho, g=g, n=n, R1=R1, lam_c=float(lc), n_angles=M, rows=out)


# ------------------------------------------------------------- E3c: dihedral sectors (Theorem 3)
def e3c(M=cfg.E3C['n_points']):
    """phi = n theta on M equally spaced points of [-pi, pi] plus the sector edges +-phi1,
    +-phi2; radii at the endpoints r = 1 and r = 2 of the common interval I = [1, 2]."""
    rows = []
    r1, r2 = cfg.E3C['radii']
    for (p1, p2, n, lam) in cfg.E3C['configs']:
        t = np.linspace(-np.pi, np.pi, M)
        tp = np.r_[t[np.abs(t) <= p1], -p1, p1]; tm = np.r_[t[np.abs(t) >= p2], -p2, p2]
        th = np.r_[tp, tp, tm, tm] / n
        r = np.r_[np.full(len(tp), r1), np.full(len(tp), r2), np.full(len(tm), r1), np.full(len(tm), r2)]
        y = np.r_[np.ones(2 * len(tp)), -np.ones(2 * len(tm))]
        gs, w, b = hard(phi_map(r, th, n, lam), y)
        pst = np.arccos((np.cos(p1) + np.cos(p2)) / 2)
        ray = np.arccos(np.clip(-b / (w[1] * lam), -1, 1))   # boundary ray: w2 lam cos(phi) + b = 0
        rows.append(dict(phi1=p1, phi2=p2, n=n, lam=lam, gamma_svm=float(gs), gamma_thm=float(lam / 2 * (np.cos(p1) - np.cos(p2))),
                         w_r=float(abs(w[0]) / np.linalg.norm(w)), phistar_thm=float(pst), phistar_svm=float(ray)))
    return rows


# ------------------------------------------------------------- E4: unknown centre (Section 5)
def ring_pop(c, a, b, M=cfg.E4A['n_angles']):
    """Complete annulus about c: M angles on each of the circles of radius a, b and (a+b)/2."""
    t = np.linspace(0, 2 * np.pi, M, endpoint=False); U = np.c_[np.cos(t), np.sin(t)]
    return np.vstack([c + a * U, c + b * U, c + (a + b) / 2 * U])


def feats_c(X, lam):
    """Phi_lambda(x) = (r, lambda u1, lambda u2) about the chosen origin."""
    r = np.linalg.norm(X, axis=1)
    return np.c_[r, lam * X / r[:, None]]


def separable(F, y):
    A = -y[:, None] * np.c_[F, np.ones(len(y))]
    res = linprog(np.zeros(F.shape[1] + 1), A_ub=A, b_ub=-np.ones(len(y)), bounds=[(None, None)] * (F.shape[1] + 1), method='highs')
    return res.status == 0


def e4a():
    E = cfg.E4A
    am_, bm_, ap_, bp_ = E['a_m'], E['b_m'], E['a_p'], E['b_p']
    rows = []
    for eps in np.r_[np.linspace(E['eps_lo'], E['eps_hi'], E['n_eps'])]:   # step 0.02
        c = eps * np.array([np.cos(E['centre_angle']), np.sin(E['centre_angle'])])
        Xm, Xp = ring_pop(c, am_, bm_), ring_pop(c, ap_, bp_)
        X = np.vstack([Xm, Xp]); y = np.r_[-np.ones(len(Xm)), np.ones(len(Xp))]
        rows.append(dict(eps=float(eps), hybrid=bool(separable(feats_c(X, E['lam']), y)),
                         radial=bool(separable(np.linalg.norm(X, axis=1)[:, None], y))))
    return dict(a_m=am_, b_m=bm_, a_p=ap_, b_p=bp_, eps_hybrid=float(np.sqrt(ap_ ** 2 - bm_ ** 2)), eps_radial=float((ap_ - bm_) / 2), rows=rows)


def e4b():
    E = cfg.E4B
    am_, bm_, ap_, bp_ = E['a_m'], E['b_m'], E['a_p'], E['b_p']
    eps = E['eps']; c = eps * np.array([np.cos(E['centre_angle']), np.sin(E['centre_angle'])])
    de = np.sqrt(ap_ ** 2 - eps ** 2) - bm_
    lam_min = np.sqrt(max(de ** 2 - eps ** 2, 0))          # (18) <=> lambda >= lam_min
    rows = []
    Xm, Xp = ring_pop(c, am_, bm_, E['n_angles']), ring_pop(c, ap_, bp_, E['n_angles'])
    X = np.vstack([Xm, Xp]); y = np.r_[-np.ones(len(Xm)), np.ones(len(Xp))]
    for lam_ in np.r_[np.geomspace(E['lam_lo'], E['lam_hi'], E['n_lam']), lam_min]:
        g, w, b = hard(feats_c(X, lam_), y)
        ch = -lam_ * w[1:] / w[0]                          # Equation (19)
        rows.append(dict(lam=float(lam_), err=float(np.linalg.norm(ch - c)), cond18=bool(de <= np.sqrt(lam_ ** 2 + eps ** 2) + 1e-12),
                         gamma=float(g), gamma16=float(de / (2 * np.sqrt(1 + eps ** 2 / lam_ ** 2)))))
    return dict(c=c.tolist(), eps=eps, d_eps=float(de), lam_min=float(lam_min), d=ap_ - bm_, rows=rows)


def kasa(X):
    """Kasa algebraic circle fit: least squares for 2 c.x + k = |x|^2; returns the centre."""
    A = np.c_[2 * X, np.ones(len(X))]; z = (X ** 2).sum(1)
    sol = np.linalg.lstsq(A, z, rcond=None)[0]; return sol[:2]


def e4c_one(N, noise, rep):
    """Finite-sample centre estimation. Labels are fixed by the generating annulus before noise.
    Each point: random angle t, radius sqrt(U(a^2, b^2)) (uniform in area) plus Gaussian noise
    of s.d. `noise` added to the radius about the TRUE centre c. Negative perturbed radii are
    not truncated or resampled (the point then lies on the opposite ray through c)."""
    E = cfg.E4C
    am_, bm_, ap_, bp_ = E['a_m'], E['b_m'], E['a_p'], E['b_p']
    rng = np.random.default_rng(cfg.seed_e4c(N, noise, rep))
    ang = rng.uniform(0, 2 * np.pi); c = E['eps'] * np.array([np.cos(ang), np.sin(ang)])
    k = N // 2
    nneg = [0]
    def ann(m, a, b):
        t = rng.uniform(0, 2 * np.pi, m); rr = np.sqrt(rng.uniform(a ** 2, b ** 2, m)) + noise * rng.standard_normal(m)
        nneg[0] += int(np.sum(rr < 0))
        return c + rr[:, None] * np.c_[np.cos(t), np.sin(t)]
    Xm, Xp = ann(k, am_, bm_), ann(N - k, ap_, bp_)
    X = np.vstack([Xm, Xp]); y = np.r_[-np.ones(k), np.ones(N - k)]
    res = dict(N=N, noise=noise, rep=rep, seed=cfg.seed_e4c(N, noise, rep), n_negative_radii=nneg[0])
    for lam_ in E['lams']:
        m = SVC(kernel='linear', C=E['C']).fit(feats_c(X, lam_), y); w = m.coef_[0]
        res[f'svm_lam{lam_}'] = float(np.linalg.norm(-lam_ * w[1:] / w[0] - c))
    res['kasa_all'] = float(np.linalg.norm(kasa(X) - c))
    res['kasa_outer'] = float(np.linalg.norm(kasa(Xp) - c))
    return res

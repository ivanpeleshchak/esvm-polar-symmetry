"""Phenomenological simulator of the azimuthal RCS dependence (E1-E2, Equations (22)-(24)).

The model is a band-averaged (26-40 GHz) description motivated by the drone RCS data of
Semkin et al.: each straight frame rod through the centre produces a specular lobe
sinc^2(kL cos(phi - alpha_j)) perpendicular to the rod, and the body/motors give a constant
contribution sigma_0. Observation variability is incoherent averaging of M looks (Gamma)
plus an error of the estimated aspect angle. All RCS values are in arbitrary linear units.

No measured radar data are read or used anywhere in this package.
"""
import numpy as np

from . import config as cfg


def sinc2(x):
    """sinc^2(x) with sinc(x) = sin(x)/x and sinc(0) = 1 (numpy.sinc uses sin(pi t)/(pi t))."""
    return np.sinc(x / np.pi) ** 2


def rcs_multirotor(phi, n_rods, kL, A, s0, body=0.0, body_dir=0.0):
    """Equation (22). n_rods = m straight rods through the centre (2m arms) at angles
    alpha_j = pi/(2m) + pi*j/m. Returns linear RCS. body > 0 would break the symmetry
    (camera/gimbal); body = 0 in every reported experiment."""
    off = np.pi / (2 * n_rods)
    s = np.full_like(phi, s0, dtype=float)
    for j in range(n_rods):
        a = off + np.pi * j / n_rods
        s += A * sinc2(kL * np.cos(phi - a))
    s += body * np.exp(-0.5 * (np.angle(np.exp(1j * (phi - body_dir))) / 0.35) ** 2)
    return s


def rcs_chiral(phi, n, kL, A, s0, kappa):
    """Equation (23): chiral target with n blades; kappa is the lobe asymmetry (chirality).
    u_j is reduced to (-pi, pi] by np.angle."""
    s = np.full_like(phi, s0, dtype=float)
    for j in range(n):
        u = np.angle(np.exp(1j * (phi - 2 * np.pi * j / n)))
        s += A * sinc2(kL * np.sin(u)) * (1 + kappa * np.tanh(3 * u)) * (np.abs(u) < np.pi / 2)
    return s


def observe(sig, rng, M=cfg.GAMMA_SHAPE_M):
    """Equation (24): sigma_obs = sigma * xi, xi ~ Gamma(shape=M, scale=1/M) (numpy
    shape-scale parameterization, mean 1, variance 1/M)."""
    return sig * rng.gamma(M, 1.0 / M, size=sig.shape)


TARGETS = cfg.TARGETS


def sample_pair(name_neg, name_pos, N, rng, M=cfg.GAMMA_SHAPE_M, phi_err_deg=cfg.PHI_ERR_DEG, body=0.0):
    """E1 sample. Returns (phi_obs, s_dB, y) with N//2 points per class.

    The true azimuth phi is uniform on [0, 2*pi); the RCS is evaluated at the true phi; the
    observed azimuth is phi + delta (mod 2*pi), delta ~ N(0, (2 deg)^2) converted to radians.
    """
    out = []
    for name, lab in ((name_neg, -1), (name_pos, 1)):
        n = N // 2
        phi = rng.uniform(0, 2 * np.pi, n)
        sig = rcs_multirotor(phi, body=body, **TARGETS[name])
        sdb = 10 * np.log10(observe(sig, rng, M))
        phi_o = (phi + np.radians(phi_err_deg) * rng.standard_normal(n)) % (2 * np.pi)
        out.append((phi_o, sdb, np.full(n, lab)))
    return tuple(np.concatenate(z) for z in zip(*out))


def sample_chiral(N, rng, n=cfg.CHIRAL['n'], kL=cfg.CHIRAL['kL'], A=cfg.CHIRAL['A'],
                  s0=cfg.CHIRAL['s0'], kappa=cfg.CHIRAL['kappa'], M=cfg.GAMMA_SHAPE_M,
                  phi_err_deg=cfg.PHI_ERR_DEG):
    """E2 sample: class +1 uses sigma_chi(phi), class -1 its mirror twin sigma_chi(-phi)."""
    phis, sdbs, ys = [], [], []
    for lab, sgn in ((1, 1), (-1, -1)):
        k = N // 2
        phi = rng.uniform(0, 2 * np.pi, k)
        sig = rcs_chiral(sgn * phi, n, kL, A, s0, kappa)
        sdbs.append(10 * np.log10(observe(sig, rng, M)))
        phis.append((phi + np.radians(phi_err_deg) * rng.standard_normal(k)) % (2 * np.pi))
        ys.append(np.full(k, lab))
    return np.concatenate(phis), np.concatenate(sdbs), np.concatenate(ys)

"""Reproduce the 81-point lossless, periodic beam scan.

This benchmark assumes the original empirical temperature law. It does
not predict the performance of a manufactured device or finite array.
"""

import math
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


@dataclass(frozen=True)
class NominalBridgeParams:
    L: float = 20.0
    b: float = 0.20
    h: float = 0.70
    E0: float = 200.0e9
    rho: float = 7850.0
    nu: float = 0.30
    zeta_beam: float = 0.01
    # Exact COMSOL 6.1 bare first bending frequency used for resonator tuning reference
    f_tune_ref: float = 4.005414580389411
    T0: float = 20.0

    @property
    def A(self) -> float:
        return self.b * self.h

    @property
    def I(self) -> float:
        return self.b * (self.h**3) / 12.0

    @property
    def EI0(self) -> float:
        return self.E0 * self.I

    @property
    def M_host(self) -> float:
        return self.rho * self.A * self.L

    @property
    def f1_analytical(self) -> float:
        return (math.pi / (2.0 * self.L**2)) * math.sqrt(self.EI0 / (self.rho * self.A))

    @property
    def f2_analytical(self) -> float:
        return 4.0 * self.f1_analytical

    @property
    def rayleigh_alpha_beta(self) -> tuple[float, float]:
        w1 = 2.0 * math.pi * self.f1_analytical
        w2 = 4.0 * w1
        alpha = 2.0 * self.zeta_beam * w1 * w2 / (w1 + w2)
        beta = 2.0 * self.zeta_beam / (w1 + w2)
        return alpha, beta


NOMINAL_BRIDGE = NominalBridgeParams()
ELL = NOMINAL_BRIDGE.L / 6


def eta_EI_host(
    T: np.ndarray | float, include_deck_asphalt: bool = True
) -> np.ndarray | float:
    """
    Effective host flexural rigidity multiplier eta_EI(T) = (EI)_eff(T) / (EI)_0.
    Anchored strictly to 1.0 at T0 = +20.0 C.

    Components:
    1) Steel thermoelasticity: alpha_E ~ -3.5e-4 / K
    2) Composite wearing-course / deck asphalt glass-transition stiffening below T_g = -5 C
       modeled via smooth logistic transition calibrated to ~+18% composite EI stiffening at -40 C
       (consistent with Z24 bridge bilinear sub-zero stiffening, Peeters & De Roeck 2001, ~8-18% frequency rise).
    """
    T_arr = np.asarray(T, dtype=float)
    T0 = 20.0
    # Pure steel linear coefficient
    steel_term = 1.0 - 3.5e-4 * (T_arr - T0)
    if not include_deck_asphalt:
        out = steel_term
    else:
        # Smooth logistic deck-asphalt composite transition anchored to 0 at T0 = +20 C
        Tg = -5.0
        scale = 8.5
        sig_T = 1.0 / (1.0 + np.exp((T_arr - Tg) / scale))
        sig_T0 = 1.0 / (1.0 + math.exp((T0 - Tg) / scale))
        out = steel_term + 0.165 * (sig_T - sig_T0)
    return float(out) if np.ndim(T) == 0 else out


class BlochTransferMatrixSolver:
    """
    Exact 4x4 Euler-Bernoulli unit-cell transfer-matrix Bloch-Floquet dispersion solver.
    Unit cell of length ell = L / 6 = 3.333333 m (matching N=5 interior resonators at spacing L/6):
    Half-span bare segment (ell/2) -> point resonator dynamic stiffness S_res(om) -> half-span bare segment (ell/2).
    """

    def __init__(
        self, p: NominalBridgeParams = NOMINAL_BRIDGE, ell: float | None = None
    ):
        self.p = p
        self.ell = (p.L / 6.0) if ell is None else ell

    @staticmethod
    def _beam_segment_tm(
        length: float, EI: float, rhoA: float, omega: float
    ) -> np.ndarray:
        """
        Exact 4x4 state transfer matrix for state s = [w, theta, M, V]^T where:
        theta = w', M = EI*w'', V = -EI*w''' (shear convention satisfying s(L) = T * s(0)).
        """
        if omega <= 0.0:
            return np.eye(4, dtype=complex)
        beta4 = rhoA * (omega**2) / EI
        lam = beta4**0.25  # wavenumber
        a = lam * length
        c, s = np.cos(a), np.sin(a)
        ch, sh = np.cosh(a), np.sinh(a)

        H0 = 0.5 * (ch + c)
        H1 = 0.5 * (sh + s)
        H2 = 0.5 * (ch - c)
        H3 = 0.5 * (sh - s)

        # Governing ODE: w'''' - lam^4 w = 0 -> M = EI w'', V = -EI w''' (so V' = -EI w'''' = -rhoA*om^2*w)
        # Derivatives of basis functions satisfy d/dx [H0, H1/lam, H2/lam^2, H3/lam^3]:
        # Let state = [w, theta, M/(EI), V/(EI)]^T -> scale cleanly to [w, theta, M, V]^T
        T = np.array(
            [
                [H0, H1 / lam, H2 / (EI * lam**2), -H3 / (EI * lam**3)],
                [lam * H3, H0, H1 / (EI * lam), -H2 / (EI * lam**2)],
                [EI * (lam**2) * H2, EI * lam * H3, H0, -H1 / lam],
                [-EI * (lam**3) * H1, -EI * (lam**2) * H2, -lam * H3, H0],
            ],
            dtype=complex,
        )
        return T

    def dispersion(
        self,
        freq_Hz: np.ndarray,
        m_r: float,
        k_r: float,
        c_r: float = 0.0,
        eta_EI: float = 1.0,
        delta_m: float = 0.0,
    ) -> dict[str, np.ndarray]:
        f = np.atleast_1d(np.asarray(freq_Hz, dtype=float))
        om = 2.0 * math.pi * f
        EI = self.p.EI0 * eta_EI
        rhoA = self.p.rho * self.p.A * (1.0 + delta_m)

        mu_real_prop = np.zeros(
            len(f), dtype=float
        )  # real propagation phase Re(q*ell) in [0, pi]
        mu_imag_atten = np.zeros(
            len(f), dtype=float
        )  # min spatial attenuation |Im(q*ell)| of propagating branch
        mu_imag_second = np.zeros(len(f), dtype=float)  # evanescent branch attenuation

        for idx, om_k in enumerate(om):
            T_half = self._beam_segment_tm(0.5 * self.ell, EI, rhoA, om_k)
            # State jump for an attached resonator with V = -EI w'''.
            s_res = k_r + 1j * om_k * c_r
            K_dyn = (m_r * (om_k**2) * s_res) / (s_res - m_r * (om_k**2) + 1e-30j)
            P_res = np.eye(4, dtype=complex)
            P_res[3, 0] = -K_dyn
            T_cell = T_half @ P_res @ T_half

            evals = np.linalg.eigvals(T_cell)
            # q*ell = -i * ln(lambda) -> Re(q*ell) = angle(lambda), Im(q*ell) = -ln|lambda|
            ql_all = -1j * np.log(evals)
            atten = np.abs(np.imag(ql_all))
            order = np.argsort(atten)
            # Take the two propagating / least-attenuated reciprocal eigenvalues (smaller |Im(q*ell)|)
            ql_prop = ql_all[order[:2]]
            ql_evan = ql_all[order[2:]]
            mu_imag_atten[idx] = float(np.min(np.abs(np.imag(ql_prop))))
            mu_real_prop[idx] = float(np.max(np.abs(np.real(ql_prop))))
            mu_imag_second[idx] = float(np.min(np.abs(np.imag(ql_evan))))

        return {
            "freq_Hz": f,
            "mu_real": mu_real_prop,
            "mu_imag": mu_imag_atten,
            "mu_evan": mu_imag_second,
        }


def cell_modes(EI, mass_per_length, kr, mr, ne, angles):
    length = ELL / ne
    a = length
    stiffness = (
        EI
        / a**3
        * np.array(
            [
                [12, 6 * a, -12, 6 * a],
                [6 * a, 4 * a * a, -6 * a, 2 * a * a],
                [-12, -6 * a, 12, -6 * a],
                [6 * a, 2 * a * a, -6 * a, 4 * a * a],
            ]
        )
    )
    mass = (
        mass_per_length
        * a
        / 420
        * np.array(
            [
                [156, 22 * a, 54, -13 * a],
                [22 * a, 4 * a * a, 13 * a, -3 * a * a],
                [54, 13 * a, 156, -22 * a],
                [-13 * a, -3 * a * a, -22 * a, 4 * a * a],
            ]
        )
    )
    nd = 2 * (ne + 1) + 1
    K = np.zeros((nd, nd))
    M = np.zeros_like(K)
    for i in range(ne):
        span = slice(2 * i, 2 * i + 4)
        K[span, span] += stiffness
        M[span, span] += mass
    h = np.zeros(nd)
    h[ne] = 1
    h[-1] = -1
    K += kr * np.outer(h, h)
    M[-1, -1] = mr
    # Keep the left-end DOFs and map the right end to their Bloch images.
    P = np.zeros((nd, nd - 2), complex)
    P[: 2 * ne, : 2 * ne] = np.eye(2 * ne)
    P[-1, -1] = 1
    out = []
    errors = []
    for angle in angles:
        P[2 * ne : 2 * ne + 2, :2] = np.eye(2) * np.exp(1j * angle)
        kk = P.conj().T @ K @ P
        mm = P.conj().T @ M @ P
        vals, vecs = eigh(kk, mm, subset_by_index=[0, 1])
        for i in range(2):
            v = vecs[:, i]
            error = np.linalg.norm(kk @ v - vals[i] * (mm @ v)) / (
                np.linalg.norm(kk, ord="fro") * np.linalg.norm(v)
            )
            errors.append(error)
        out.append(np.sqrt(np.maximum(vals, 0)) / (2 * np.pi))
    return np.array(out), max(errors)


def edges(temperature):
    """Return transfer edges, bare mode and independent FE edge estimates in Hz."""
    p = NOMINAL_BRIDGE
    mr = 0.10 * p.M_host / 5
    eta = eta_EI_host(temperature)
    change = (20.0 - temperature) / 60.0
    kappa = max(0.60, math.exp(0.90 * change + 0.16 * max(change, 0.0) ** 2))
    k = mr * (2 * np.pi * p.f_tune_ref) ** 2 * kappa
    bare = p.f_tune_ref * math.sqrt(eta)
    modes, _ = cell_modes(
        p.EI0 * eta, p.rho * p.A, k, mr, 12, np.linspace(0, np.pi, 31)
    )
    fe = (modes[:, 0].max(), modes[:, 1].min())
    periodic = BlochTransferMatrixSolver(p)

    def objective(f):
        return periodic.dispersion([f], m_r=mr, k_r=k, eta_EI=eta)["mu_imag"][0] - 1e-6

    transfer = tuple(
        brentq(objective, edge - 0.025, edge + 0.025, xtol=1e-11) for edge in fe
    )
    return (*transfer, bare, *fe)

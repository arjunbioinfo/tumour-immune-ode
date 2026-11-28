"""Minimal tumour-immune ODE model.

State
    T : tumour burden, as a fraction of carrying capacity K (dimensionless)
    I : effector immune-cell density (arbitrary units)

Equations
    dT/dt = r*T*(1 - T/K)  -  k*I*T / (h + T)         logistic growth, immune killing
    dI/dt = s  +  p*I*T / (g + T)  -  d*I              baseline supply, tumour-driven
                                                       expansion, turnover

Both interaction terms saturate (Michaelis-Menten form):
  * killing per immune cell is capped at k/h-fold per tumour cell at low T and at k at high T,
    so a large tumour can outrun the immune response ("immune escape");
  * recruitment/expansion of immune cells saturates with tumour burden.

Parameters are illustrative. They are NOT fitted to patient or experimental data.
Time is in arbitrary units (read them as days if you like).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class Params:
    r: float = 0.25   # tumour growth rate
    K: float = 1.0    # carrying capacity
    k: float = 0.5    # maximal immune killing rate
    h: float = 0.02   # tumour size at half-maximal killing
    s: float = 0.01   # baseline immune-cell supply
    p: float = 0.5    # maximal tumour-driven immune expansion
    g: float = 0.3    # tumour size at half-maximal expansion
    d: float = 0.5    # immune-cell turnover

    def but(self, **changes) -> "Params":
        """Return a copy with some parameters changed (e.g. P.but(k=2.0))."""
        return replace(self, **changes)

    @property
    def immune_baseline(self) -> float:
        """Immune density with no tumour present: I* = s / d."""
        return self.s / self.d


def rhs(t, y, P: Params):
    T, I = y
    dT = P.r * T * (1 - T / P.K) - P.k * I * T / (P.h + T)
    dI = P.s + P.p * I * T / (P.g + T) - P.d * I
    return [dT, dI]


def simulate(P: Params, y0, t_end: float, n_points: int = 600, t_eval=None):
    """Integrate the model from t=0 to t_end. Returns (t, T, I)."""
    if t_eval is None:
        t_eval = np.linspace(0, t_end, n_points)
    sol = solve_ivp(rhs, (0, t_end), y0, args=(P,), method="Radau",
                    rtol=1e-9, atol=1e-12, t_eval=t_eval)
    if not sol.success:
        raise RuntimeError(sol.message)
    T = np.clip(sol.y[0], 0.0, None)  # remove solver round-off just below zero
    return sol.t, T, sol.y[1]


def simulate_with_intervention(P: Params, y0, t_switch: float, t_end: float, changes: dict,
                               n_points: int = 600):
    """Run with parameters P until t_switch, then with P.but(**changes) until t_end.

    A 'treatment' is modelled as a change of parameters (for example k up = stronger
    killing, s up = more immune cells supplied). Returns (t, T, I) on one time axis.
    """
    t1 = np.linspace(0, t_switch, max(2, int(n_points * t_switch / t_end)))
    t2 = np.linspace(t_switch, t_end, n_points)
    ta, Ta, Ia = simulate(P, y0, t_switch, t_eval=t1)
    tb, Tb, Ib = simulate(P.but(**changes), [Ta[-1], Ia[-1]], t_end - t_switch, t_eval=t2 - t_switch)
    return np.concatenate([ta, tb[1:] + t_switch]), np.concatenate([Ta, Tb[1:]]), np.concatenate([Ia, Ib[1:]])


# --------------------------------------------------------------------------------------
# Nullclines and equilibria
# --------------------------------------------------------------------------------------

def T_nullcline(T, P: Params):
    """I on the dT/dt = 0 curve (for T > 0)."""
    return P.r * (1 - T / P.K) * (P.h + T) / P.k


def I_nullcline(T, P: Params):
    """I on the dI/dt = 0 curve; NaN where no positive solution exists."""
    denom = P.d - P.p * T / (P.g + T)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = P.s / denom
    return np.where(denom > 0, I, np.nan)


def jacobian(y, P: Params, eps: float = 1e-7):
    y = np.asarray(y, float)
    J = np.zeros((2, 2))
    for j in range(2):
        dy = np.zeros(2)
        dy[j] = eps * max(1.0, abs(y[j]))
        J[:, j] = (np.array(rhs(0, y + dy, P)) - np.array(rhs(0, y - dy, P))) / (2 * dy[j])
    return J


def _classify(y, P: Params) -> str:
    ev = np.linalg.eigvals(jacobian(y, P))
    if np.all(ev.real < 0):
        return "stable"
    if np.all(ev.real > 0):
        return "unstable"
    return "saddle"


def equilibria(P: Params, n_grid: int = 4000):
    """All equilibria with T in [0, K], as a list of dicts {T, I, kind}."""
    out = [{"T": 0.0, "I": P.immune_baseline}]  # tumour-free state
    T = np.linspace(1e-6, P.K, n_grid)
    f = T_nullcline(T, P) - I_nullcline(T, P)
    for i in np.where(np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:])))[0]:
        Tstar = brentq(lambda x: T_nullcline(x, P) - float(I_nullcline(x, P)), T[i], T[i + 1])
        out.append({"T": Tstar, "I": float(T_nullcline(Tstar, P))})
    for e in out:
        e["kind"] = _classify([e["T"], e["I"]], P)
    return out

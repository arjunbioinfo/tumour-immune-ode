"""Run the four demos and write figures to ./figures.

    python run_demo.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from tumour_immune import (Params, equilibria, I_nullcline, T_nullcline, simulate,
                           simulate_with_intervention)

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
P = Params()
I0 = P.immune_baseline
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
C = {"T": "#C0392B", "I": "#2471A3", "grey": "#7F8C8D"}


def separatrix(P: Params, lo=0.001, hi=0.5, t_end=600):
    """Smallest initial tumour burden (with baseline immunity) that escapes, by bisection."""
    for _ in range(40):
        mid = (lo + hi) / 2
        _, T, _ = simulate(P, [mid, P.immune_baseline], t_end, n_points=50)
        lo, hi = (mid, hi) if T[-1] < 0.01 else (lo, mid)
    return hi


# 1 -- bistability: same model, same parameters, different starting size ------------------
def fig_bistability(t_star):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for T0, ls in [(0.01, "-"), (0.05, "--"), (0.30, ":")]:
        t, T, I = simulate(P, [T0, I0], 120)
        ax[0].plot(t, T, ls, color=C["T"], label=f"T(0) = {T0}")
        ax[1].plot(t, I, ls, color=C["I"], label=f"T(0) = {T0}")
    ax[0].set(xlabel="time", ylabel="tumour burden T  (fraction of K)",
              title="Tumour: eliminated or escapes")
    ax[1].set(xlabel="time", ylabel="immune density I", title="Immune response")
    ax[0].legend(frameon=False)
    fig.suptitle(f"Bistability: tumours smaller than T(0) ≈ {t_star:.3f} are cleared, larger ones escape",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_bistability.png")
    plt.close(fig)


# 2 -- phase portrait ---------------------------------------------------------------------
def fig_phase():
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    T = np.linspace(1e-4, 1.0, 600)
    ax.plot(T, T_nullcline(T, P), color=C["T"], lw=2, label="dT/dt = 0")
    ax.plot(T, I_nullcline(T, P), color=C["I"], lw=2, label="dI/dt = 0")
    for T0, I_start in [(0.01, I0), (0.03, I0), (0.1, I0), (0.5, I0), (0.9, 0.2), (0.3, 0.0)]:
        _, Tt, It = simulate(P, [T0, I_start], 300, n_points=800)
        ax.plot(Tt, It, color=C["grey"], lw=0.9, alpha=0.8)
        ax.annotate("", xy=(Tt[40], It[40]), xytext=(Tt[30], It[30]),
                    arrowprops=dict(arrowstyle="->", color=C["grey"], lw=0.9))
    style = {"stable": dict(marker="o", color="k", ms=8), "saddle": dict(marker="s", color="w", mec="k", ms=8),
             "unstable": dict(marker="^", color="w", mec="k", ms=8)}
    seen = set()
    for e in equilibria(P):
        ax.plot(e["T"], e["I"], ls="", label=None if e["kind"] in seen else e["kind"] + " equilibrium",
                **style[e["kind"]])
        seen.add(e["kind"])
    ax.set(xlim=(-0.03, 1), ylim=(0, 0.25), xlabel="tumour burden T", ylabel="immune density I",
           title="Phase portrait: two stable outcomes")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_phase_portrait.png")
    plt.close(fig)


# 3 -- treatment what-ifs ------------------------------------------------------------------
def fig_therapy():
    t_on, t_end = 100, 300
    scenarios = [("no treatment", {}, C["grey"]),
                 ("killing × 2  (k = 1.0)", {"k": 1.0}, "#E67E22"),
                 ("killing × 4  (k = 2.0)", {"k": 2.0}, C["T"]),
                 ("immune supply × 5  (s = 0.05)", {"s": 0.05}, C["I"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    results = []
    for name, ch, col in scenarios:
        t, T, I = simulate_with_intervention(P, [0.3, I0], t_on, t_end, ch)
        ax.plot(t, T, color=col, lw=2, label=name)
        results.append((name, T[-1]))
    ax.axvline(t_on, color="k", ls=":", lw=1)
    ax.text(t_on + 3, 0.93, "treatment starts", fontsize=8)
    ax.set(xlabel="time", ylabel="tumour burden T", ylim=(0, 1.0),
           title="What-if: treating an established tumour (T(0) = 0.3)")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_therapy_whatif.png")
    plt.close(fig)
    return results


# 4 -- fitting parameters to (synthetic) data ----------------------------------------------
def fig_fit(seed=1):
    rng = np.random.default_rng(seed)
    t_obs = np.arange(0, 60, 3.0)
    _, T_true, _ = simulate(P, [0.3, I0], 60, t_eval=t_obs)
    T_obs = T_true * np.exp(rng.normal(0, 0.05, t_obs.size))  # 5 % multiplicative noise

    def residuals(theta):
        _, T, _ = simulate(P.but(r=theta[0], k=theta[1]), [0.3, I0], 60, t_eval=t_obs)
        return np.log(np.clip(T, 1e-9, None)) - np.log(T_obs)

    fit = least_squares(residuals, x0=[0.15, 0.3], bounds=([0.01, 0.01], [1.0, 3.0]))
    dof = t_obs.size - 2
    cov = np.linalg.inv(fit.jac.T @ fit.jac) * (fit.fun @ fit.fun / dof)
    se = np.sqrt(np.diag(cov))
    corr = cov[0, 1] / (se[0] * se[1])

    t, T_fit, _ = simulate(P.but(r=fit.x[0], k=fit.x[1]), [0.3, I0], 60)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(t_obs, T_obs, "o", color=C["grey"], label="synthetic data (5 % noise)")
    ax.plot(t, T_fit, color=C["T"], lw=2, label="fitted model")
    ax.set(xlabel="time", ylabel="tumour burden T",
           title=f"Fit: r = {fit.x[0]:.3f} ± {se[0]:.3f} (true {P.r}),  k = {fit.x[1]:.3f} ± {se[1]:.3f} (true {P.k})")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_parameter_fit.png")
    plt.close(fig)
    return fit.x, se, corr


if __name__ == "__main__":
    t_star = separatrix(P)
    print(f"Tumour-free immune baseline I* = s/d = {I0:.3f}")
    print(f"Escape threshold (T(0) with baseline immunity): {t_star:.4f}")
    print("Equilibria:")
    for e in equilibria(P):
        print(f"  T = {e['T']:.4f}  I = {e['I']:.4f}  {e['kind']}")
    fig_bistability(t_star)
    fig_phase()
    print("Treatment starting at t = 100 on an established tumour (T = 0.3 at t = 0):")
    for name, T_end in fig_therapy():
        print(f"  {name:<32s} T(300) = {T_end:.3f}")
    theta, se, corr = fig_fit()
    print(f"Fit: r = {theta[0]:.3f} ± {se[0]:.3f} (true {P.r}), k = {theta[1]:.3f} ± {se[1]:.3f} (true {P.k}); "
          f"correlation of estimates = {corr:.2f}")
    print(f"Figures written to {OUT}")

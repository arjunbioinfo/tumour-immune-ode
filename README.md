# tumour-immune-ode

A small, self-contained **mechanistic model** of tumour–immune interaction in Python: two coupled ordinary differential equations (ODEs), simulated with SciPy. It shows the core ideas of mechanistic modelling in about 150 lines of code:

- writing down *how* a system works as equations,
- finding its **equilibria** and their stability,
- asking **what-if** treatment questions by changing a parameter and re-simulating,
- **fitting** parameters to data and checking how well they are determined.

> **Scope.** This is a teaching / portfolio example. Parameters are illustrative and are **not** fitted to patient or experimental data, and the results say nothing about any real tumour.

## The model

State: tumour burden `T` (fraction of carrying capacity) and effector immune-cell density `I` (arbitrary units).

```
dT/dt = r·T·(1 − T/K)  −  k·I·T / (h + T)        logistic growth − immune killing
dI/dt = s  +  p·I·T / (g + T)  −  d·I             baseline supply + tumour-driven expansion − turnover
```

| Symbol | Meaning | Value |
|---|---|---|
| `r`, `K` | tumour growth rate, carrying capacity | 0.25, 1.0 |
| `k`, `h` | maximal killing rate, tumour size at half-maximal killing | 0.5, 0.02 |
| `s`, `d` | baseline immune supply, immune turnover (so `I* = s/d = 0.02`) | 0.01, 0.5 |
| `p`, `g` | maximal tumour-driven immune expansion, tumour size at half-maximum | 0.5, 0.3 |

Both interaction terms **saturate**. A small tumour is killed efficiently (rate ≈ `k·I/h` per tumour cell), but killing per immune cell is capped as the tumour grows, so a large tumour can outrun the immune response. This produces *bistability*. (A simpler mass-action killing term `k·I·T` is the natural first model, but it did not give this behaviour in the one parameter set I tried, so I used the saturating form.)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py          # prints the numbers below and writes figures/
pytest                      # 9 tests
```

## What it shows

**1. Bistability — the same parameters give two outcomes** ([figure](figures/fig1_bistability.png), [phase portrait](figures/fig2_phase_portrait.png)).
The model has two stable states: tumour-free (`T = 0`) and an escaped tumour (`T ≈ 0.82`), separated by a saddle at `T ≈ 0.024`. With baseline immunity, a tumour that starts below ≈ 0.024 is cleared; one that starts above it grows to the escaped state, with the immune response rising to `I ≈ 0.075` but failing to control it.

![bistability](figures/fig1_bistability.png)
![phase portrait](figures/fig2_phase_portrait.png)

**2. What-if treatment on an established tumour** ([figure](figures/fig3_therapy_whatif.png)).
Treatment is a parameter change at t = 100:

| Change | Tumour burden at t = 300 |
|---|---|
| none | 0.822 |
| killing × 2 (`k` = 1.0) | 0.616 (shrinks, does not clear) |
| killing × 4 (`k` = 2.0) | 0.000 |
| immune supply × 5 (`s` = 0.05) | 0.000 |

In this toy model, a modest boost in killing only moves the tumour to a smaller steady state, whereas a larger boost, or supplying more immune cells, removes it. The point is that a mechanistic model lets you *ask* this question; the answer here depends entirely on the assumed form and parameters.

![therapy](figures/fig3_therapy_whatif.png)

**3. Parameter estimation** ([figure](figures/fig4_parameter_fit.png)).
Synthetic tumour-burden data (5 % multiplicative noise, fixed seed) are generated from the model and `r` and `k` are re-estimated by non-linear least squares: `r = 0.256 ± 0.010` (true 0.25) and `k = 0.518 ± 0.033` (true 0.5), standard errors from the Jacobian. The two estimates are strongly correlated (ρ ≈ 0.86), a reminder that **parameters are only as well determined as the data allow**. Here only `T` is observed and the other parameters are fixed; with real data you would also need immune measurements.

![fit](figures/fig4_parameter_fit.png)

## Files

| File | Purpose |
|---|---|
| `tumour_immune.py` | model, simulation, interventions, nullclines, equilibria and stability |
| `run_demo.py` | the four demos; writes `figures/` |
| `test_tumour_immune.py` | tests: equilibria, bistability, positivity, treatment scenarios |

## Limitations and possible extensions

- Two variables only; no spatial structure, no delays, no immune suppression or exhaustion, no stochasticity.
- Time and densities are in arbitrary units; no calibration to real data.
- Natural next steps: add a second compartment (for example a distant organ or niche) to model spread between sites; add checkpoint-like suppression of killing; estimate parameters in a Bayesian framework (for example approximate Bayesian computation or MCMC) with uncertainty; use data-driven models (multi-omics, survival models) to inform which components and interactions belong in the mechanistic model.

## References for the modelling approach

- Kuznetsov VA et al. (1994). Nonlinear dynamics of immunogenic tumors: parameter estimation and global bifurcation analysis. *Bulletin of Mathematical Biology* 56:295–321. (A classic tumour–immune ODE model with saturating terms.)
- Alon U (2019). *An Introduction to Systems Biology: Design Principles of Biological Circuits*, 2nd ed. CRC Press.

## License

Add a licence of your choice (for example MIT) before publishing.

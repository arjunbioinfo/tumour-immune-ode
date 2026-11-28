import numpy as np
import pytest

from tumour_immune import Params, equilibria, rhs, simulate, simulate_with_intervention

P = Params()
I0 = P.immune_baseline


def test_tumour_free_state_is_an_equilibrium():
    assert np.allclose(rhs(0, [0.0, I0], P), 0.0, atol=1e-12)


def test_small_tumour_is_cleared_large_tumour_escapes():
    _, T_small, _ = simulate(P, [0.01, I0], 500)
    _, T_large, _ = simulate(P, [0.30, I0], 500)
    assert T_small[-1] < 1e-3
    assert T_large[-1] > 0.5


def test_equilibria_two_stable_one_saddle():
    kinds = sorted(e["kind"] for e in equilibria(P))
    assert kinds == ["saddle", "stable", "stable"]


def test_found_equilibria_have_zero_derivative():
    for e in equilibria(P):
        assert np.allclose(rhs(0, [e["T"], e["I"]], P), 0.0, atol=1e-8)


def test_states_stay_non_negative_and_bounded():
    t, T, I = simulate(P, [0.5, 0.0], 400)
    assert T.min() >= 0 and I.min() >= -1e-9
    assert T.max() <= P.K * 1.001


@pytest.mark.parametrize("change,cured", [({"k": 1.0}, False), ({"k": 2.0}, True), ({"s": 0.05}, True)])
def test_treatment_what_ifs(change, cured):
    _, T, _ = simulate_with_intervention(P, [0.3, I0], 100, 300, change)
    assert (T[-1] < 0.01) == cured


def test_intervention_time_axis_is_monotonic():
    t, T, I = simulate_with_intervention(P, [0.3, I0], 100, 300, {"k": 2.0})
    assert np.all(np.diff(t) > 0) and t[0] == 0 and abs(t[-1] - 300) < 1e-9
    assert len(t) == len(T) == len(I)

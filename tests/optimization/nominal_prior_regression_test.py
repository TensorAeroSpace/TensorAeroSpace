"""Numerical checks for the healthy F-16 prior and objective aggregation."""

import numpy as np
import pytest

from tensoraerospace.aerospacemodel.f16.nonlinear.damage import (
    DamageEvent,
    DamageProfile,
)
from tensoraerospace.optimization import ControllerTuner, ControlOptimizer, Int, Step


def prior(model, event_time=None):
    angular = model == "Angular"
    kwargs = dict(
        initial_state=[0.1] + [0.0] * (13 if angular else 3), integrator="rk4", dt=0.01
    )
    if not angular:
        kwargs["state_space"] = ["alpha", "wz", "stab", "dstab"]
    if event_time is not None:
        kwargs["damage_profile"] = DamageProfile(
            events=[
                DamageEvent(
                    event_time,
                    "section_loss",
                    {"section": "left_tip", "loss_fraction": 1.0},
                )
            ]
        )
    tuner = ControllerTuner(
        env=f"Nonlinear{model}F16-v0",
        env_kwargs=kwargs,
        reference={"alpha": Step(0.1, at=0.1, unit="deg")},
        duration=0.3,
        controller="mpc",
        controller_options={"iters": 2},
    )
    with tuner.environment.open(0) as phys:
        state = phys.state.copy()
        Jz = phys.model.param.Jz
        A, B = phys.nominal_discrete(list(range(len(phys.bias))))
        np.testing.assert_array_equal(phys.state, state)
        assert phys.model.param.Jz == Jz
        return state, Jz, A, B


@pytest.mark.parametrize("model", ["Longitudinal", "Angular"])
@pytest.mark.parametrize("event_time", [0.0, 0.1])
def test_healthy_prior_independent_of_damage(model, event_time):
    healthy, baseline, A, B = prior(model)
    actual, Jz, A1, B1 = prior(model, event_time)
    np.testing.assert_array_equal(actual, healthy)
    assert (Jz != baseline) == (event_time == 0.0)
    dA = np.max(np.abs(A1 - A))
    dB = np.max(np.abs(B1 - B))
    assert (
        max(dA, dB) < 1.0e-9
    ), f"{model}, Jz={Jz} (baseline={baseline}), max delta A={dA}, max delta B={dB}"


def test_mean_preserves_finite_objective():
    opt = ControlOptimizer({"p": Int(0, 1)}, lambda params, seed: 1.0e308, seeds=(0, 1))
    opt.optimize(n_trials=1)
    result = opt.validate(seeds=(4, 5))
    assert result["feasible"] and result["value"] == 1.0e308
    assert opt.study.best_value == 1.0e308

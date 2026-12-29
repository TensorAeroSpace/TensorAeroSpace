"""Damage geometry, pitch dynamics and longitudinal observations."""

import numpy as np
import pytest

from tensoraerospace.aerospacemodel.f16.nonlinear.angular.dynamics import f16_ode_6dof
from tensoraerospace.aerospacemodel.f16.nonlinear.angular.params import (
    F16AngularParameters,
)
from tensoraerospace.aerospacemodel.f16.nonlinear.damage import aero_corrections as ac
from tensoraerospace.aerospacemodel.f16.nonlinear.damage.events import (
    DamageEvent,
    DamageProfile,
)
from tensoraerospace.aerospacemodel.f16.nonlinear.damage.manager import DamageManager
from tensoraerospace.aerospacemodel.f16.nonlinear.damage.presets import (
    load_f16_geometry,
)
from tensoraerospace.aerospacemodel.f16.nonlinear.damage.state import DamageState
from tensoraerospace.aerospacemodel.f16.nonlinear.longitudinal.aero import get_cy
from tensoraerospace.aerospacemodel.f16.nonlinear.longitudinal.dynamics import (
    f16_ode_long,
)
from tensoraerospace.aerospacemodel.f16.nonlinear.longitudinal.model import (
    LongitudinalF16,
)
from tensoraerospace.aerospacemodel.f16.nonlinear.longitudinal.params import (
    F16LongParameters,
)
from tensoraerospace.envs.f16.nonlinear_angular import NonlinearAngularF16
from tensoraerospace.envs.f16.nonlinear_longitudinal import NonlinearLongitudinalF16


def test_symmetric_pitch():
    geo = load_f16_geometry()
    damage = DamageState.healthy(geo)
    p = F16AngularParameters(damage_state=damage, damage_geometry=geo)
    x = np.zeros(14)
    x[0] = 0.1

    def rates():
        return f16_ode_6dof(x, np.zeros(3), 0.0, p)[2:5]

    healthy = rates()
    for section in ("stab_left", "stab_right"):
        damage.set_section_loss(section, 1.0)
    # Hold the inertia fixed to isolate the correction applied in the ODE.
    pitch = ac.delta_my(0.1, 0.0, geo, damage)
    assert pitch > 0
    expected = [0.0, 0.0, p.q * p.S * p.bA * pitch / p.Jz]
    np.testing.assert_allclose(rates() - healthy, expected, atol=1e-10)


@pytest.mark.parametrize("tip", ["left_tip", "right_tip"])
def test_roll_sign(tip):
    geo = load_f16_geometry()
    damage = DamageState.healthy(geo)
    damage.set_section_loss(tip, 1.0)
    y = next(s.span_position for s in geo.sections if s.name == tip)
    lift_delta = ac.delta_cy(0.1, 0.0, geo, damage)
    assert lift_delta < 0
    # In geometry coordinates x is forward, y right and z down.
    expected = np.cross([0.0, y, 0.0], [0.0, 0.0, -lift_delta])[0]
    actual = ac.delta_mx(0.1, 0.0, geo, damage)
    assert np.sign(actual) == np.sign(expected), (tip, actual, expected)


def first_roll(**kwargs):
    x = np.zeros(14)
    x[0] = 0.1
    env = NonlinearAngularF16(x, 400, **kwargs)
    try:
        env.reset()
        env.step([0, 5, 0])
        return env.model.current_state[2]
    finally:
        env.close()


@pytest.mark.parametrize("option", ["damage_observable", "damage_profile"])
def test_no_damage(option):
    value = True if option == "damage_observable" else DamageProfile(events=[])
    assert first_roll(**{option: value}) == pytest.approx(first_roll(), abs=1e-12)


def test_live_pressure():
    live, fresh = (LongitudinalF16(np.array([0.1, 0.0, 0.0, 0.0])) for _ in range(2))
    live.get_param().V = 300.0
    fresh.set_param(F16LongParameters(V=300.0))

    def advance(model):
        rate = model.run_step([0]).ravel()[1]
        return [model.get_param().q, rate]

    np.testing.assert_allclose(advance(live), advance(fresh))


def test_reward_permutation():
    def first_step(order):
        env = NonlinearLongitudinalF16(
            np.array([0.1, 0.0, 0.0, 0.0]),
            np.zeros((1, 10)),
            10,
            tracking_states=["alpha"],
            state_space=order,
        )
        try:
            env.reset()
            _, reward, *_ = env.step([0])
            return env.model.current_state, reward
        finally:
            env.close()

    x, reward = first_step(["alpha", "wz"])
    x2, reward2 = first_step(["wz", "alpha"])
    np.testing.assert_allclose(x, x2)
    assert reward == pytest.approx(-abs(x[0]) - 0.1 * abs(x[1]))
    assert reward2 == pytest.approx(reward)


def shifted_parameters(shift):
    p = F16LongParameters()
    manager = DamageManager(load_f16_geometry(), p)
    manager.reset()
    manager.inject_event(DamageEvent(1.0, "structural_change", {"cg_shift_m": shift}))
    assert len(manager.update(1.0, 0.0)) == 1
    assert manager.state.structural.extra_cg_shift_m == shift
    return p


def test_cg_lever_arm():
    def moment(p):
        x = np.array([0.1, 0.0, 0.0, 0.0])
        return p.Jz * f16_ode_long(x, np.zeros(1), 0.0, p)[1]

    front = shifted_parameters((0.1, 0.0, 0.0))
    back = shifted_parameters((-0.1, 0.0, 0.0))
    p = front
    force = p.q * p.S * get_cy(0.1, 0.0, 0.0, p.lef, 0.0, p.V, p.bA, p.sb)
    # Moving the origin forward by 0.2 m shortens the signed moment arm.
    assert moment(front) - moment(back) == pytest.approx(-0.2 * force)


def test_pitch_inertia():
    base = shifted_parameters((0.0, 0.0, 0.0))
    lateral = shifted_parameters((0.0, 0.1, 0.0))
    vertical = shifted_parameters((0.0, 0.0, 0.1))
    # The pitch axis points right: geometric y, longitudinal model z.
    actual = [lateral.Jz - base.Jz, vertical.Jz - base.Jz]
    np.testing.assert_allclose(actual, [0.0, base.m * 0.1**2], atol=1e-8)


def test_yaw_from_asymmetric_drag_has_no_pitch():
    geo = load_f16_geometry()
    damage = DamageState.healthy(geo)
    p = F16AngularParameters(damage_state=damage, damage_geometry=geo)
    x = np.zeros(14)
    base = f16_ode_6dof(x, np.zeros(3), 0.0, p)[2:5]
    damage.set_section_loss("left_tip", 1.0)
    delta = f16_ode_6dof(x, np.zeros(3), 0.0, p)[2:5] - base
    inertia = np.array([[p.Jx, -p.Jxy, 0], [-p.Jxy, p.Jy, 0], [0, 0, p.Jz]])
    yaw = ac.delta_mz(0.0, 0.0, geo, damage)
    assert yaw > 0
    np.testing.assert_allclose(
        inertia @ delta, [0.0, -p.q * p.S * p.l * yaw, 0.0], atol=1e-10
    )


@pytest.mark.parametrize("cls", [F16LongParameters, F16AngularParameters])
def test_live_flight_conditions_and_geometry(cls):
    p = cls()
    p.Oy = 1200.0
    p.V = 192.0
    p.g = 9.81
    p.bA = 4.0
    fresh = cls(Oy=p.Oy, V=p.V, g=p.g, bA=p.bA)
    assert p.q == fresh.q
    assert p.rcgx == fresh.rcgx


def test_manager_preserves_custom_nominal_parameters():
    p = F16AngularParameters(m=9200, bA=4.0, S=27.0, l=9.0, Jz=70000.0)
    p.rcgx = -0.12
    fields = ("m", "bA", "S", "l", "Jz", "rcgx")
    nominal = tuple(getattr(p, key) for key in fields)
    manager = DamageManager(load_f16_geometry(), p)
    manager.inject_event(DamageEvent(1.0, "engine_failure", {"thrust_factor": 0.5}))
    manager.update(1.0, 0.0)
    assert tuple(getattr(p, key) for key in fields) == nominal
    manager.inject_event(
        DamageEvent(2.0, "section_loss", {"section": "left_tip", "loss_fraction": 1.0})
    )
    manager.update(2.0, 1.0)
    assert p.m < nominal[0]
    manager.reset()
    assert tuple(getattr(p, key) for key in fields) == nominal


@pytest.mark.parametrize("shift", np.eye(3) * 0.1)
def test_moment_transfer_in_all_axes(shift):
    from tensoraerospace.aerospacemodel.f16.nonlinear.angular.aero import (
        get_cx,
        get_cy,
        get_cz,
    )

    def moment(offset):
        p = F16AngularParameters()
        manager = DamageManager(load_f16_geometry(), p)
        manager.inject_event(
            DamageEvent(1.0, "structural_change", {"cg_shift_m": tuple(offset)})
        )
        manager.update(1.0, 0.0)
        x = np.zeros(14)
        x[0] = 0.1
        dw = f16_ode_6dof(x, np.zeros(3), 0.0, p)[2:5]
        return np.array([[p.Jx, -p.Jxy, 0], [-p.Jxy, p.Jy, 0], [0, 0, p.Jz]]) @ dw

    p = F16AngularParameters()
    force = (
        p.q
        * p.S
        * np.array(
            [
                -get_cx(0.1, 0.0, 0.0, p.lef, 0.0, p.V, p.bA, p.sb),
                get_cy(0.1, 0.0, 0.0, p.lef, 0.0, p.V, p.bA, p.sb),
                get_cz(0.1, 0.0, 0.0, 0.0, p.lef, 0.0, 0.0, p.V, p.l),
            ]
        )
    )
    arm = -2 * np.array([shift[0], -shift[2], shift[1]])
    np.testing.assert_allclose(
        moment(shift) - moment(-shift), np.cross(arm, force), atol=1e-9
    )

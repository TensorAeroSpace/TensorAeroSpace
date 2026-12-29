"""Per-axis holds must survive checkpoints and release independently."""

import numpy as np

from tensoraerospace.agent.aidi import AIDIAgent, AIDIConfig, PseudoControlHedge
from tensoraerospace.agent.aidi.onboard_ce import LinearOnboardCE


def test_aidi_roll_command_stays_frozen_with_immobile_actuator():
    agent = AIDIAgent(3, 3, LinearOnboardCE(np.eye(3)), AIDIConfig(pch_freeze_after=2))
    obs = dict(
        omega=np.zeros(3), alpha=0.0, beta=0.0, theta=0.0, phi=0.0, V=200.0, n_z=1.0
    )
    refs = dict(C_star=1.0, phi_cmd=0.1, beta_cmd=0.0, V_cmd=200.0)
    frozen = []
    for _ in range(6):
        cmd = agent.predict(obs, refs)
        metrics = agent.learn(obs, refs, applied_action=np.zeros(3), adapt=False)
        if metrics["frozen_axes"]:
            frozen.append(cmd[0])
    assert len(frozen) == 4
    np.testing.assert_allclose(frozen, frozen[0])


def test_only_saturated_references_are_held_and_resume_after_checkpoint(tmp_path):
    ce = LinearOnboardCE(np.eye(3))
    agent = AIDIAgent(3, 3, ce, AIDIConfig(pch_freeze_after=1))
    obs = dict(
        omega=np.zeros(3), alpha=0.0, beta=0.0, theta=0.0, phi=0.0, V=200.0, n_z=1.0
    )
    refs = dict(C_star=1.1, phi_cmd=0.0, beta_cmd=0.1, V_cmd=200.0)
    agent.predict(obs, refs)
    agent.learn(obs, refs, applied_action=np.zeros(3), adapt=False)
    held = agent._last_omega_des.copy()
    integrals = agent.cstar._int_err, agent.sideslip._int_err
    agent = AIDIAgent._load_from_dir(agent.save(tmp_path), ce)
    refs.update(phi_cmd=0.1, C_star=1.2, beta_cmd=0.2)
    agent.predict(obs, refs)
    np.testing.assert_array_equal(agent.pch.is_frozen, [False, True, True])
    np.testing.assert_array_equal(agent._last_omega_des[1:], held[1:])
    assert agent._last_omega_des[0] != held[0]
    assert (agent.cstar._int_err, agent.sideslip._int_err) == integrals
    agent.learn(obs, refs, applied_action=np.zeros(3), adapt=False)
    agent._omega_dot_cached = agent._last_nu_des.copy()
    agent.predict(obs, refs)
    assert not agent.pch.is_frozen.any()
    assert agent.cstar._int_err != integrals[0]
    assert agent.sideslip._int_err != integrals[1]


def test_progress_releases_only_the_actuator_moving_toward_demand():
    hedge = PseudoControlHedge(3, freeze_after=2)
    demand = np.array([0.3, -0.3, 0.3])
    for _ in range(2):
        hedge.update(demand, np.zeros(3), control_effect=np.zeros(3))
    assert hedge.is_frozen.all()
    actual = hedge.update(demand, np.zeros(3), control_effect=np.array([0.1, 0.1, 0.0]))
    np.testing.assert_array_equal(actual, demand)
    np.testing.assert_array_equal(hedge.is_frozen, [False, True, True])

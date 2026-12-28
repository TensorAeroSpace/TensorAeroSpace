"""Closed-loop stability and command feasibility."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensoraerospace.agent.lqr import LQRMRACAgent, LQRPMRACAgent
from tensoraerospace.agent.mpc.mpc import MPC, MPCConstraints, MPCWeights
from tensoraerospace.agent.pid import PID


def solve_mpc(targets, constraints, previous=None):
    mpc = MPC(
        dynamics=(
            (lambda x, u: x + u) if len(targets) == 1 else (lambda x, u: 0 * x + u)
        ),
        state_dim=1,
        action_dim=1,
        horizon=len(targets),
        weights=MPCWeights(Q_diag=[1.0], R_diag=[0.0], terminal_weight=0.0),
        constraints=constraints,
        optimizer="sgd",
        lr=0.5,
        iters=100,
        dtype=torch.float64,
    )
    return mpc.solve(x0=[0.0], x_ref=[[r] for r in targets], u_prev=previous)


def test_unconstrained_mpc():
    assert solve_mpc([0.85], None, [0.8]).u0[0] == pytest.approx(0.85)


def test_mpc_feasible_optimum():
    constraints = MPCConstraints(u_min=[-1.0], u_max=[1.0], du_min=[-0.1], du_max=[0.1])
    result = solve_mpc([0.85], constraints, [0.8])
    assert result.u0[0] == pytest.approx(0.85), result.final_cost


def test_mpc_rate_bound():
    constraints = MPCConstraints(u_min=[0.0], u_max=[1.0], du_min=[0.2], du_max=[0.4])
    result = solve_mpc([1.0, 1.0], constraints)
    delta = np.diff(result.u_seq[:, 0]).item()
    assert 0.2 - 1e-6 <= delta <= 0.4 + 1e-6, result.u_seq


@pytest.mark.parametrize("agent_class", [LQRMRACAgent, LQRPMRACAgent])
def test_unit_circle(agent_class):
    # The unpenalized 2x2 submatrix is a rotation since 84**2 + 13**2 = 85**2.
    a = np.array([[0.9, 0, 0], [0, 84 / 85, 13 / 85], [0, -13 / 85, 84 / 85]])
    # Specify the baseline directly so the test is independent of the
    # platform-specific DARE solver on the marginally stable block.
    baseline = SimpleNamespace(A=a, B=np.eye(3), K=np.diag([0.5, 0, 0]))
    with pytest.raises(ValueError, match="strictly stable"):
        agent_class(baseline)


@pytest.mark.parametrize(
    ("targets", "previous"),
    [
        ([1.0, 1.0, 1.0, 1.0], None),
        ([1.0], [0.9]),
    ],
)
def test_mpc_rejects_infeasible_bounds(targets, previous):
    constraints = MPCConstraints(u_min=[0.0], u_max=[1.0], du_min=[0.4])
    with pytest.raises(ValueError, match="Infeasible"):
        solve_mpc(targets, constraints, previous)


def test_mpc_reserves_travel_for_negative_rate():
    constraints = MPCConstraints(u_min=[-1.0], u_max=[0.0], du_max=[-0.2])
    result = solve_mpc([-1.0, -1.0], constraints)
    np.testing.assert_allclose(result.u_seq[:, 0], [-0.8, -1.0])


class StaticPlant:
    dt = 0.1
    number_time_steps = 10
    use_reward = True
    action_space = SimpleNamespace(low=np.array([-5.0]), high=np.array([5.0]))

    def reset(self):
        self.u = []
        return np.zeros(1), {}

    def step(self, action):
        self.u.append(float(np.asarray(action).ravel()[0]))
        return np.zeros(1), 0.0, False, False, {}


def test_pid_tuner():
    params = dict(kp=1, ki=0, kd=0)
    settings = dict(dt=0.1, output_limits=(-0.5, 0.5), rate_limit=1)
    plant = StaticPlant()
    metrics = PID(plant, **params, **settings)._simulate_closed_loop(
        **params, reference_signal=np.ones(6), track_state_idx=0
    )
    assert metrics["sat_frac"] == 1.0
    real = PID(**params, **settings)
    np.testing.assert_allclose(
        plant.u, [real.select_action(1.0, 0.0) for _ in range(6)]
    )


def test_rate_constraint_shares_correction_between_neighbors():
    constraints = MPCConstraints(u_min=[-1.0], u_max=[1.0], du_min=[-0.1], du_max=[0.1])
    result = solve_mpc([0.0, 1.0], constraints)
    np.testing.assert_allclose(result.u_seq[:, 0], [0.45, 0.55])
    assert result.final_cost == pytest.approx(0.405)


def test_mandatory_ramp_exactly_fills_box():
    constraints = MPCConstraints(u_min=[0.1], u_max=[1.0], du_min=[0.1], du_max=[0.2])
    result = solve_mpc([1.0] * 10, constraints)
    np.testing.assert_allclose(result.u_seq[:, 0], np.arange(1, 11) * 0.1)

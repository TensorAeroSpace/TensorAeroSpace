"""Cost admissibility in Konatala (2024), Eqs. (3), (5), and (11)."""

import numpy as np
import pytest

from tensoraerospace.agent.iadp import IADPAgent, IADPConfig


@pytest.mark.parametrize("name", ["Q", "R"])
@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[-1.0, 0.0], [0.0, 1.0]]),
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([[1.0, 0.5], [0.0, 1.0]]),
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
        np.array([[np.inf, 0.0], [0.0, 1.0]]),
    ],
)
def test_invalid_quadratic_cost_rejected(name, matrix):
    with pytest.raises(ValueError, match=name):
        IADPAgent(2, 2, IADPConfig(**{name: matrix}))


@pytest.mark.parametrize("gamma", [-0.1, 0.0, 1.0, 1.01, np.inf, np.nan])
def test_invalid_discount_rejected(gamma):
    with pytest.raises(ValueError, match="gamma"):
        IADPAgent(1, 1, IADPConfig(gamma=gamma))


def test_semidefinite_tracking_cost_and_zero_input_weight_are_allowed():
    q = np.diag([0.0, 1.0])
    r = np.zeros((1, 1))
    agent = IADPAgent(2, 1, IADPConfig(Q=q, R=r))
    np.testing.assert_array_equal(agent.Q, q)
    np.testing.assert_array_equal(agent.R, r)


def test_policy_increment_minimizes_admissible_quadratic_cost():
    rng = np.random.default_rng(341)
    f = rng.normal(size=(4, 4)) * 0.1
    g = rng.normal(size=(4, 2))
    z = rng.normal(size=(4, 4))
    p = z.T @ z + np.eye(4)
    r = np.array([[2.0, 0.5], [0.5, 1.0]])
    agent = IADPAgent(2, 2, IADPConfig(F_init=f, G_init=g, P_init=p, R=r))
    x, dx = rng.normal(size=(2, 4))
    agent._delta_prev = np.array([0.1, -0.2])
    du = agent._compute_policy_increment(x, dx)

    def cost(action):
        u = agent._delta_prev + action
        following = x + f @ dx + g @ action
        return u @ r @ u + agent.cfg.gamma * following @ p @ following

    # Independent finite-difference stationary-point and neighborhood check.
    eps = 1e-5
    for axis in np.eye(2):
        derivative = (cost(du + eps * axis) - cost(du - eps * axis)) / (2 * eps)
        assert derivative == pytest.approx(0, abs=1e-8)
    for offset in rng.normal(size=(30, 2)) * 0.1:
        assert cost(du + offset) >= cost(du) - 1e-12


@pytest.mark.parametrize(
    "obsolete", ["policy_eval_blend", "policy_eval_regularization", "enforce_psd"]
)
def test_removed_critic_extensions_are_rejected(obsolete):
    with pytest.raises(TypeError, match=obsolete):
        IADPConfig(**{obsolete: 0})


def test_iadp_avoids_strict_local_maximum():
    # Nominal x_{k+1}=0.5x_k+u_k, constant reference=1, Q=R=1.
    ag = IADPAgent(
        1,
        1,
        IADPConfig(
            F_init=np.diag([0.5, 1.0]),
            G_init=np.array([[1.0], [0.0]]),
            policy_eval_window=4,
            policy_eval_warmup_updates=0,
            policy_eval_every=4,
        ),
    )
    initial = ag.P.copy()
    x = 0.5
    for _ in range(4):
        u = ag.predict([x], 1.0)[0]
        x = 0.5 * x + u
        ag.learn([x], 1.0)
    # This first window would give a negative action quadratic. Keep
    # the previous kernel and verify the applied action locally.
    np.testing.assert_array_equal(ag.P, initial)
    X = np.array([x, 1.0])
    dX = X - ag._X_prev
    previous = ag._delta_prev[0]

    def cost(u):
        z = X + ag.F @ dX + ag.G[:, 0] * (u - previous)
        return ag.R.item() * u * u + ag.cfg.gamma * z @ ag.P @ z

    u = ag.predict([x], 1.0)[0]
    assert cost(u) <= min(cost(u + 0.01), cost(u - 0.01))


def test_changed_identifier_cannot_turn_policy_minimum_into_saddle():
    agent = IADPAgent(1, 2, IADPConfig(G_init=np.eye(2)))
    agent.P = np.diag([1.0, -2.0])
    with pytest.raises(np.linalg.LinAlgError):
        agent.predict([0.0], 1.0)


def test_iadp_requires_one_prediction_per_measurement():
    agent = IADPAgent(1, 1)
    agent.predict([0.0], 1.0)
    agent.learn([0.1], 1.0)
    with pytest.raises(RuntimeError, match="predict"):
        agent.learn([0.2], 1.0)
    assert agent._step == 1
    assert len(agent._window) == 1

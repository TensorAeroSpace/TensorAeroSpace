"""Rewards refer to physical state names, regardless of observation order."""

import numpy as np
import pytest

from tensoraerospace.envs.comsat import ComSatEnv
from tensoraerospace.envs.elv import LinearLongitudinalELVRocket
from tensoraerospace.envs.rocket import LinearLongitudinalMissileModel
from tensoraerospace.envs.x15 import LinearLongitudinalX15


def make_env(cls, **kw):
    state = (
        [[0.0], [0.0], [0.1], [0.2]]
        if cls in (LinearLongitudinalMissileModel, LinearLongitudinalX15)
        else [[0.0], [0.1], [0.2]]
    )
    return cls(
        initial_state=state,
        reference_signal=np.zeros((1, 10)),
        number_time_steps=10,
        **kw,
    )


@pytest.mark.parametrize(
    "cls",
    [
        LinearLongitudinalMissileModel,
        LinearLongitudinalX15,
        ComSatEnv,
        LinearLongitudinalELVRocket,
    ],
)
def test_default_observation_space(cls):
    env = make_env(cls)
    obs, _ = env.reset()
    next_obs, *_ = env.step(np.zeros(env.action_space.shape))
    assert obs.shape == next_obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs) and env.observation_space.contains(
        next_obs
    )


@pytest.mark.parametrize(
    "cls",
    [
        LinearLongitudinalMissileModel,
        LinearLongitudinalX15,
        ComSatEnv,
        LinearLongitudinalELVRocket,
    ],
)
def test_reward_channel(cls):
    if cls is LinearLongitudinalMissileModel:
        kw = {}
    elif cls is LinearLongitudinalX15:
        kw = dict(output_space=["q", "theta"], tracking_states=["theta"])
    elif cls is ComSatEnv:
        kw = dict(
            output_space=["rho", "theta_dot", "rho_dot"], tracking_states=["rho_dot"]
        )
    else:
        kw = dict(
            state_space=["theta"], output_space=["theta"], tracking_states=["theta"]
        )
    env = make_env(cls, **kw)
    env.reset()
    _, reward, *_ = env.step(np.zeros(env.action_space.shape))
    tracked = env.tracking_states[0]
    idx = env.model.selected_states.index(tracked)
    value = np.asarray(env.model.xt).reshape(-1)[idx]
    assert reward == pytest.approx(-abs(value)), f"{tracked}={value}, reward={reward}"


@pytest.mark.parametrize(
    "cls,channel",
    [
        (LinearLongitudinalX15, "theta"),
        (LinearLongitudinalMissileModel, "theta"),
        (ComSatEnv, "rho_dot"),
        (LinearLongitudinalELVRocket, "theta"),
    ],
)
def test_subset_observation(cls, channel):
    env = make_env(cls, tracking_states=[channel], output_space=[channel])
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape == (1,)
    assert env.observation_space.contains(obs)
    next_obs, *_ = env.step(np.zeros(env.action_space.shape))
    assert env.observation_space.contains(next_obs)


@pytest.mark.parametrize(
    "cls",
    [
        LinearLongitudinalX15,
        LinearLongitudinalMissileModel,
        ComSatEnv,
        LinearLongitudinalELVRocket,
    ],
)
def test_hidden_tracking_channel_and_time_limit(cls):
    tracked, observed = ("theta", "q") if cls is not ComSatEnv else ("rho_dot", "rho")
    env = make_env(cls, tracking_states=[tracked], output_space=[observed])
    env.reset()
    indices = env.model.selected_states
    for _ in range(9):
        obs, reward, terminated, truncated, _ = env.step(
            np.zeros(env.action_space.shape)
        )
        state = np.asarray(env.model.xt).reshape(-1)
        np.testing.assert_allclose(obs, state[[indices.index(observed)]])
        assert reward == pytest.approx(-abs(state[indices.index(tracked)]))
    assert truncated and not terminated


def test_multichannel_reward_uses_tracking_order():
    env = make_env(
        LinearLongitudinalX15, output_space=["q"], tracking_states=["theta", "q"]
    )
    env.reference_signal = np.tile([[0.5], [-0.5]], (1, 10))
    env.reset()
    _, reward, *_ = env.step(np.zeros(env.action_space.shape))
    _, _, q, theta = np.asarray(env.model.xt).reshape(-1)
    assert reward == pytest.approx(-(abs(theta - 0.5) + abs(q + 0.5)) / 2)

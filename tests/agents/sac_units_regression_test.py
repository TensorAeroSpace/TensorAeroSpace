"""SAC target shapes, action units and minimal replay capacity."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from tensoraerospace.agent.sac.model import GaussianPolicy
from tensoraerospace.agent.sac.sac import SAC


class BoxEnv(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, shape=(1,), dtype=np.float32)

    def __init__(self, scale=1.0):
        self.action_space = gym.spaces.Box(-scale, scale, shape=(1,), dtype=np.float32)

    def reset(self, **kw):
        return np.ones(1, np.float32), {}

    def step(self, action):
        return np.ones(1, np.float32), 1.0, False, False, {}


@pytest.mark.parametrize("column", [False, True])
@pytest.mark.parametrize("done_column", [False, True])
def test_column_reward_targets(tmp_path, column, done_column):
    a = SAC(BoxEnv(), hidden_size=4, batch_size=2, log_dir=tmp_path)
    try:
        # Q1 = Q2 = s for s>0. Every terminal transition has reward s.
        with torch.no_grad():
            for p in a.critic.parameters():
                p.zero_()
            for i in range(1, 7):
                getattr(a.critic, f"linear{i}").weight[0, 0] = 1.0
        for r in (1.0, 3.0):
            s = np.array([r], np.float32)
            a.memory.push(
                s,
                np.zeros(1, np.float32),
                s.copy() if column else r,
                s,
                np.array([True]) if done_column else True,
            )
        losses = a.update_parameters(a.memory, 2, 0)
        assert losses[:2] == pytest.approx((0.0, 0.0))
    finally:
        a.close()


def test_entropy_update_is_invariant_to_action_units(tmp_path):
    def one_update(scale):
        a = SAC(
            BoxEnv(scale),
            hidden_size=4,
            batch_size=2,
            log_dir=tmp_path,
            automatic_entropy_tuning=True,
            lr=0.01,
            alpha=0.2,
            seed=10,
        )
        try:
            s = np.zeros(1, np.float32)
            for _ in range(2):
                a.memory.push(s, s, 0.0, s, True)
            return a.update_parameters(a.memory, 2, 0)[4]
        finally:
            a.close()

    assert one_update(1e-3) == pytest.approx(one_update(1.0))


def test_gaussian_at_exact_box_limit():
    space = gym.spaces.Box(-0.1, 1.0, shape=(1,), dtype=np.float32)
    policy = GaussianPolicy(1, 1, 4, space)
    with torch.no_grad():
        policy.mean_linear.bias.fill_(-20.0)
        policy.log_std_linear.bias.fill_(-20.0)
        s = torch.zeros(1, 1)
        action, _, mean = policy.sample(s)
        for out in (action, mean, policy.deterministic(s)):
            assert space.contains(out.numpy()[0])


def test_scalar_full_batch_can_learn(tmp_path):
    a = SAC(BoxEnv(), hidden_size=4, batch_size=2, memory_capacity=2, log_dir=tmp_path)
    try:
        a.train(num_episodes=1, max_steps=2, verbose=False)
        assert a.total_updates == 0
        result = a.train(num_episodes=1, max_steps=5, verbose=False)
        assert result["updates"] == 5
    finally:
        a.close()


def test_vector_reward_is_rejected_before_broadcast(tmp_path):
    agent = SAC(BoxEnv(), hidden_size=4, batch_size=2, log_dir=tmp_path)
    try:
        s = np.zeros(1, np.float32)
        for _ in range(2):
            agent.memory.push(s, s, np.ones(2), s, False)
        with pytest.raises(ValueError, match="one reward"):
            agent.update_parameters(agent.memory, 2, 0)
    finally:
        agent.close()

"""PPO value units, evaluation and Gymnasium vector rollouts."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from tensoraerospace.agent.ppo.model import PPO


class EndingEnv(gym.Env):
    def __init__(self, timeout=True, dims=1):
        self.timeout = timeout
        self.observation_space = gym.spaces.Box(-1, 1, shape=(dims,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-0.1, 0.1, shape=(dims,), dtype=np.float32)

    def reset(self, **kwargs):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        self.last = action
        return (
            np.ones(self.observation_space.shape, np.float32),
            4.0,
            False,
            self.timeout,
            {},
        )


@pytest.fixture
def make_agent(tmp_path):
    agents = []

    def make(env, **options):
        agent = PPO(
            env,
            gamma=0.5,
            normalize_obs=options.pop("normalize_obs", False),
            device="cpu",
            actor_hidden_dim=4,
            critic_hidden_dim=4,
            save_best_model=False,
            log_dir=tmp_path,
            num_epochs=1,
            batch_size=2,
            eval_freq=99,
            **options,
        )
        with torch.no_grad():
            for param in agent.actor.parameters():
                param.zero_()
            agent.actor.mu.bias.fill_(np.arctanh(0.8))
            for param in agent.critic.parameters():
                param.zero_()
            agent.critic.v.bias.fill_(1)
        agents.append(agent)
        return agent

    yield make
    for agent in agents:
        agent.close()
        agent.env.close()


def test_evaluation_respects_box(make_agent):
    env = EndingEnv()
    agent = make_agent(env)
    agent.test_reward()
    np.testing.assert_allclose(env.last, [0.1])


def test_normalized_value_units(make_agent):
    agent = make_agent(EndingEnv(), normalize_reward=True)
    agent.ret_rms.mean = np.array(10.0)
    agent.ret_rms.var = np.array(4.0)
    agent.ret_rms.count = 1e12
    learn = agent.learn
    targets = []

    def capture(*args):
        targets.extend(args[4].detach().cpu().flatten().tolist())
        return learn(*args)

    agent.learn = capture
    agent.train(num_episodes=1, max_steps=2, verbose=False)
    # V_raw = 10 + 2 * 1. R = 4 + 0.5 * 12. R_normalized = (10 - 10) / 2.
    assert targets == pytest.approx([0.0, 0.0], abs=1e-5)


def test_train_reports_rewards(make_agent):
    agent = make_agent(EndingEnv())
    result = agent.train(num_episodes=1, max_steps=2, verbose=False)
    assert result["episode_rewards"] == [4.0, 4.0]
    assert result["avg_rewards"] and result["avg_rewards"][-1] == pytest.approx(4.0)


def test_vector_final_observations(make_agent):
    env = gym.vector.SyncVectorEnv(
        [lambda: EndingEnv(True, 2), lambda: EndingEnv(False, 2)]
    )
    agent = make_agent(env)
    env.reset()
    obs, _, terminated, truncated, info = env.step(np.zeros((2, 2), np.float32))
    result = agent._timeout_bootstrap(obs, terminated, truncated, info, vector=True)
    torch.testing.assert_close(result, torch.tensor([[0.5], [0.0]]))


def test_vector_space_dims(make_agent):
    env = gym.vector.SyncVectorEnv([lambda: gym.make("Pendulum-v1") for _ in range(2)])
    agent = make_agent(env)
    state, _ = env.reset()
    action, _, _ = agent.act(state, deterministic=True)
    assert action.shape == env.action_space.shape


def test_raw_bootstrap(make_agent):
    env = EndingEnv()
    agent = make_agent(env, normalize_reward=False)
    obs, _ = env.reset()
    assert agent._timeout_bootstrap(obs, False, True, {}).item() == pytest.approx(0.5)
    assert agent._timeout_bootstrap(obs, True, False, {}).item() == 0.0


def test_return_statistics_preserve_predictions_and_clipping_anchors(make_agent):
    agent = make_agent(EndingEnv(), normalize_reward=True)
    states = torch.tensor([[0.0], [1.0]])
    with torch.no_grad():
        for param in agent.critic.parameters():
            param.fill_(0.25)
        before = agent._rollout_value(states)
        _, anchors = agent._critic_targets(torch.tensor([[3.0], [7.0]]), before)
        torch.testing.assert_close(agent._rollout_value(states), before)
        torch.testing.assert_close(agent.critic(states), anchors)


def test_vector_training_mixed_timeouts(make_agent):
    env = gym.vector.SyncVectorEnv([lambda: EndingEnv(True), lambda: EndingEnv(False)])
    agent = make_agent(env, normalize_obs=True, normalize_reward=True)
    assert agent.obs_rms.mean.shape == (1,)
    result = agent.train(num_episodes=1, max_steps=2, verbose=False)
    assert result["episode_rewards"] == [4.0, 4.0]
    assert result["avg_rewards"] == [4.0]
    assert all(env.action_space.contains(env.last) for env in env.envs)


@pytest.mark.parametrize("shape", [(3,), (3, 3)])
def test_vector_act_accepts_other_batch_sizes(make_agent, shape):
    env = gym.vector.SyncVectorEnv([lambda: gym.make("Pendulum-v1") for _ in range(2)])
    agent = make_agent(env)
    action, mean, logp = agent.act(np.zeros(shape), deterministic=True)
    expected = (1 if len(shape) == 1 else shape[0], 1)
    assert action.shape == mean.shape == logp.shape == expected


def test_registered_vector_checkpoint(make_agent, tmp_path):
    env = gym.vector.SyncVectorEnv(
        [lambda: gym.make("Pendulum-v1", max_episode_steps=2) for _ in range(2)]
    )
    agent = make_agent(env, normalize_reward=True)
    agent.train(num_episodes=1, max_steps=2)
    restored = PPO.from_pretrained(str(agent.save(tmp_path / "vector")))
    try:
        assert restored.env.num_envs == 2
        assert restored.env.envs[0].spec.max_episode_steps == 2
        state = torch.ones((2, 3))
        torch.testing.assert_close(
            restored._rollout_value(state.to(restored.device)).cpu(),
            agent._rollout_value(state),
        )
    finally:
        restored.close()
        restored.env.close()


def test_custom_vector_checkpoint_accepts_supplied_env(make_agent, tmp_path):
    env = gym.vector.SyncVectorEnv([EndingEnv, EndingEnv])
    agent = make_agent(env)
    path = str(agent.save(tmp_path / "custom"))
    with pytest.raises(ValueError, match="env="):
        PPO.from_pretrained(path)
    restored = PPO.from_pretrained(path, env=env)
    try:
        assert restored.env is env
    finally:
        restored.close()


@pytest.mark.parametrize("key", ["final_obs", "terminal_observation"])
def test_timeout_respects_alternate_final_observation_masks(make_agent, key):
    agent = make_agent(EndingEnv())
    agent._rollout_value = lambda x: x
    info = {key: np.array([[4.0], [8.0]], np.float32), "_" + key: [True, False]}
    result = agent._timeout_bootstrap(
        np.zeros((2, 1)), [False, False], [True, True], info, vector=True
    )
    torch.testing.assert_close(result, torch.tensor([[2.0], [0.0]]))

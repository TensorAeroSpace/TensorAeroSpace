"""A2C training utilities with NARX-style features.

This module provides helper classes and functions used to train A2C agents with
NARX (Nonlinear AutoRegressive with eXogenous inputs) representations.
"""

import datetime
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union, cast

import numpy as np
import torch
from gymnasium import Env
from torch import nn
from torch.nn import functional as F

# Lazy tensorboard import (see tensoraerospace.agent.metrics)
from .._transitions import transition_observation
from ..metrics import MetricWriter, create_metric_writer, schema  # noqa: E402


def clip_grad_norm_(module: torch.optim.Optimizer, max_grad_norm: float) -> None:
    """Clip gradients to prevent exploding gradients.

    Args:
        module (torch.optim.Optimizer): Optimizer whose parameter gradients will
            be clipped.
        max_grad_norm (float): Maximum gradient norm.
    """
    nn.utils.clip_grad_norm_(
        [p for g in module.param_groups for p in g["params"]], max_grad_norm
    )


def mish(input: torch.Tensor) -> torch.Tensor:
    """Apply the Mish activation function."""
    return input * torch.tanh(F.softplus(input))


class Mish(nn.Module):
    """PyTorch module implementing the Mish activation."""

    def __init__(self):
        """Initialize Mish activation module."""
        super().__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return mish(input)


def t(x, device: torch.device | str | None = None) -> torch.Tensor:
    """Convert input to a float PyTorch tensor.

    Args:
        x: Array-like input.
        device: Target device. If None, tensor stays on default device (CPU).
    """
    x = np.array(x) if not isinstance(x, np.ndarray) else x
    out = torch.from_numpy(x).float()
    if device is not None:
        out = out.to(device)
    return out


class Actor(nn.Module):
    """Actor network for an actor-critic algorithm.

    Args:
        state_dim (int): State dimension.
        n_actions (int): Action dimension.
        activation (torch.nn.Module): Activation class (e.g., ``nn.Tanh``).
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        activation: type[nn.Module] = nn.Tanh,
    ):
        """Initialize the actor network."""
        super().__init__()
        self.n_actions = n_actions
        self.model = nn.Sequential(
            nn.Linear(state_dim, 64),
            activation(),
            nn.Linear(64, 64),
            activation(),
            nn.Linear(64, n_actions),
        )

        self.logstds = nn.Parameter(torch.full((n_actions,), 0.1))

    def forward(self, X: torch.Tensor) -> torch.distributions.Normal:
        """Compute an action distribution for a batch of states."""
        means = self.model(X)
        stds = torch.clamp(self.logstds.exp(), 1e-3, 50)

        return torch.distributions.Normal(means, stds)


class Critic(nn.Module):
    """Critic network for an actor-critic algorithm.

    Args:
        state_dim (int): State dimension.
        activation (torch.nn.Module): Activation class (e.g., ``nn.Tanh``).
    """

    def __init__(self, state_dim: int, activation: type[nn.Module] = nn.Tanh):
        """Build critic network layers.

        Args:
            state_dim: State dimension.
            activation: Activation module class.
        """
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim + state_dim, 64),
            activation(),
            nn.Linear(64, 64),
            activation(),
            nn.Linear(64, 1),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Estimate state value for input features."""
        return cast(torch.Tensor, self.model(X))


def discounted_rewards(
    rewards: Sequence[float], dones: Sequence[float], gamma: float
) -> list[float]:
    """Compute discounted returns for a sequence of rewards."""
    ret = 0.0
    discounted: list[float] = []
    for reward, done in zip(rewards[::-1], dones[::-1]):
        ret = reward + ret * gamma * (1 - done)
        discounted.append(ret)

    return discounted[::-1]


class NARXTransition(tuple):
    """Five-item transition with termination and lag metadata.

    Unpacking remains ``(action, reward, state, next_state, done)``. ``done``
    marks either episode boundary, while ``terminated`` controls bootstrapping.
    Legacy five-tuples are accepted by the learner and treat done as terminal.
    """

    terminated: bool
    previous_state: np.ndarray

    def __new__(
        cls, action, reward, state, next_state, done, *, terminated, previous_state
    ):
        obj = super().__new__(cls, (action, reward, state, next_state, done))
        obj.terminated = bool(terminated)
        obj.previous_state = np.array(previous_state, copy=True).reshape(-1)
        return obj

    def __getnewargs_ex__(self):
        return tuple(self), {
            "terminated": self.terminated,
            "previous_state": self.previous_state,
        }


def process_memory_narx(
    memory: Sequence[tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]],
    gamma: float = 0.99,
    discount_rewards: bool = True,
    device: torch.device | str | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Convert collected transitions into tensors suitable for training.

    The function also builds an augmented critic input that concatenates the
    current state with a lagged state (previous step) to mimic a NARX-style
    representation.

    Args:
        memory (list[tuple]): ``NARXTransition`` records or legacy tuples
            ``(action, reward, state, next_state, done)``. Records retain lagged
            state across rollout batches; legacy tuples start with a zero lag.
        gamma (float): Discount factor. Defaults to ``0.99``.
        discount_rewards (bool): If True, uses discounted returns. Defaults to True.

    Returns:
        tuple: ``(actions, rewards, states, next_states, dones, critic_states)``.
    """
    actions: list[np.ndarray] = []
    states: list[np.ndarray] = []
    next_states: list[np.ndarray] = []
    rewards: list[float] = []
    dones: list[bool] = []
    critic_states: list[np.ndarray] = []
    if not memory:
        raise ValueError("memory must contain at least one transition")
    prev_state = np.zeros(np.asarray(memory[0][2]).size)
    for transition in memory:
        action, reward, state, next_state, done = transition
        state = np.asarray(state).reshape(-1)
        actions.append(np.asarray(action).reshape(-1))
        rewards.append(reward)
        states.append(state)
        next_states.append(np.concatenate((np.asarray(next_state).reshape(-1), state)))
        dones.append(done)
        lag = getattr(transition, "previous_state", prev_state)
        critic_states.append(np.concatenate((state, lag)))
        prev_state = np.zeros_like(state) if done else state
    if discount_rewards:
        rewards = discounted_rewards(rewards, dones, gamma)

    actions_tensor = t(actions, device=device).reshape(len(memory), -1)
    states_tensor = t(states, device=device)
    next_states_tensor = t(next_states, device=device)
    rewards_tensor = t(rewards, device=device).view(-1, 1)
    dones_tensor = t(dones, device=device).view(-1, 1)
    critic_states_tensor = t(
        critic_states, device=device
    )  # Преобразование списка в тензор

    return (
        actions_tensor,
        rewards_tensor,
        states_tensor,
        next_states_tensor,
        dones_tensor,
        critic_states_tensor,
    )


class A2CLearner:
    """Learner implementing Advantage Actor-Critic (A2C) updates."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        gamma: float = 0.9,
        entropy_beta: float = 0.01,
        actor_lr: float = 4e-4,
        critic_lr: float = 4e-3,
        max_grad_norm: float = 0.5,
        device: torch.device | str | None = None,
        log_dir: str | None = None,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        wandb_tags: Optional[Sequence[str]] = None,
        wandb_config: Optional[Mapping[str, Any]] = None,
    ):
        """Initialize learner with optimizers and hyperparameters.

        Args:
            actor: Policy network.
            critic: Value network.
            gamma: Discount factor.
            entropy_beta: Entropy regularization weight.
            actor_lr: Learning rate for actor.
            critic_lr: Learning rate for critic.
            max_grad_norm: Gradient clipping norm.
            log_dir: TensorBoard log directory. If None, the default
                ``runs/`` directory of ``SummaryWriter`` is used.
        """
        self.gamma = gamma
        self.max_grad_norm = max_grad_norm
        self.actor = actor
        self.critic = critic
        self.device = (
            torch.device(device)
            if device is not None
            else next(self.actor.parameters()).device
        )
        # Ensure networks are on the same device as the learner
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.entropy_beta = entropy_beta
        self.actor_optim = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_optim = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.log_dir = log_dir
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.wandb_run_name = wandb_run_name
        self.wandb_tags = wandb_tags
        self.wandb_config = wandb_config
        self.writer = create_metric_writer(
            tb_log_dir=log_dir,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_run_name=wandb_run_name,
            wandb_tags=wandb_tags,
            wandb_config=wandb_config,
            algo="a2c-narx",
        )
        self.update_count = 0

    def learn(
        self,
        memory: Sequence[tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]],
        steps: int,
        discount_rewards: bool = True,
    ) -> None:
        """Update actor/critic using a batch of collected transitions.

        Args:
            memory (list): Collected transitions.
            steps (int): Global step index used for logging.
            discount_rewards (bool): If True, uses discounted returns as TD target.
        """
        (
            actions,
            rewards,
            states,
            next_states,
            dones,
            critic_states,
        ) = process_memory_narx(
            memory, self.gamma, discount_rewards=False, device=self.device
        )

        # Targets are constants for the critic update (semi-gradient TD).
        # Stop returns at episode boundaries, but bootstrap time limits and
        # incomplete rollouts from their actual final observation.
        with torch.no_grad():
            terminal = t(
                [getattr(item, "terminated", item[4]) for item in memory],
                device=self.device,
            ).view(-1, 1)
            next_values = self.critic(next_states) * (1 - terminal)
            td_target = rewards + self.gamma * next_values
            if discount_rewards:
                running = next_values[-1]
                for i in reversed(range(len(memory))):
                    if bool(dones[i]):
                        running = next_values[i]
                    running = rewards[i] + self.gamma * running
                    td_target[i] = running
        value = self.critic(critic_states)
        advantage = td_target - value

        # actor
        norm_dists = self.actor(states)
        logs_probs = norm_dists.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = norm_dists.entropy().sum(dim=-1).mean()

        actor_loss = (
            -logs_probs * advantage.detach()
        ).mean() - entropy * self.entropy_beta
        self.actor_optim.zero_grad()
        actor_loss.backward()

        clip_grad_norm_(self.actor_optim, self.max_grad_norm)
        actor_grads = [
            p.grad.view(-1) for p in self.actor.parameters() if p.grad is not None
        ]
        if actor_grads:
            self.writer.add_histogram(
                "grads/actor/all",
                torch.cat(actor_grads).detach().cpu(),
                env_step=steps,
            )
        self.writer.add_histogram(
            "weights/actor/all",
            torch.cat([p.data.view(-1) for p in self.actor.parameters()])
            .detach()
            .cpu(),
            env_step=steps,
        )
        self.actor_optim.step()

        # critic
        critic_loss = F.mse_loss(value, td_target)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        clip_grad_norm_(self.critic_optim, self.max_grad_norm)
        critic_grads = [
            p.grad.view(-1) for p in self.critic.parameters() if p.grad is not None
        ]
        if critic_grads:
            self.writer.add_histogram(
                "grads/critic/all",
                torch.cat(critic_grads).detach().cpu(),
                env_step=steps,
            )
        self.writer.add_histogram(
            "weights/critic/all",
            torch.cat([p.data.view(-1) for p in self.critic.parameters()])
            .detach()
            .cpu(),
            env_step=steps,
        )
        self.critic_optim.step()

        # Reports (canonical TB metrics).
        self.writer.add_scalar(
            schema.LOSS_ENTROPY, float(entropy.detach()), env_step=steps
        )
        self.writer.add_scalar(
            schema.A2C.ENTROPY_BETA, float(self.entropy_beta), env_step=steps
        )
        self.writer.add_scalar(
            schema.LOSS_ACTOR, float(actor_loss.detach()), env_step=steps
        )
        self.writer.add_scalar(
            schema.A2C.ADVANTAGE_MEAN,
            float(advantage.detach().mean()),
            env_step=steps,
        )
        self.writer.add_scalar(
            schema.LOSS_CRITIC, float(critic_loss.detach()), env_step=steps
        )

        # Training counters (mandatory minimum tier).
        self.update_count += 1
        self.writer.add_scalar(
            schema.TRAIN_UPDATES, int(self.update_count), env_step=steps
        )
        self.writer.add_scalar(
            schema.TRAIN_LR,
            float(self.actor_optim.param_groups[0]["lr"]),
            env_step=steps,
        )

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def get_param_env(self) -> dict:
        """Return serializable configuration needed to reconstruct the learner."""
        class_name = self.__class__.__name__
        module_name = self.__class__.__module__
        agent_name = f"{module_name}.{class_name}"

        # Infer dimensions from the actor network
        first_linear = None
        for m in self.actor.modules():
            if isinstance(m, nn.Linear):
                first_linear = m
                break
        state_dim = first_linear.in_features if first_linear is not None else 0
        n_actions = self.actor.n_actions

        policy_params = {
            "gamma": self.gamma,
            "entropy_beta": self.entropy_beta,
            "actor_lr": self.actor_optim.defaults["lr"],
            "critic_lr": self.critic_optim.defaults["lr"],
            "max_grad_norm": self.max_grad_norm,
            "state_dim": state_dim,
            "n_actions": n_actions,
            "device": str(self.device),
        }

        return {
            "policy": {"name": agent_name, "params": policy_params},
        }

    def save(
        self,
        path: Union[str, Path, None] = None,
        save_gradients: bool = False,
    ) -> Path:
        """Save A2CLearner model to the specified directory.

        Saves actor network, critic network, and configuration.
        Optionally saves optimizer states for resuming training.

        Args:
            path (str | Path | None): Base save directory.  If *None*, saves
                to the current working directory.
            save_gradients (bool): If True, also persist optimizer state dicts.

        Returns:
            Path: The directory where the model was saved.
        """
        if path is None:
            path = Path.cwd()
        else:
            path = Path(path)

        date_str = datetime.datetime.now().strftime("%b%d_%H-%M-%S")
        save_dir = path / f"{date_str}_{self.__class__.__name__}"
        save_dir.mkdir(parents=True, exist_ok=True)

        config_path = save_dir / "config.json"
        actor_path = save_dir / "actor.pth"
        critic_path = save_dir / "critic.pth"
        actor_optim_path = save_dir / "actor_optim.pth"
        critic_optim_path = save_dir / "critic_optim.pth"

        config = self.get_param_env()
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)

        if save_gradients:
            torch.save(self.actor_optim.state_dict(), actor_optim_path)
            torch.save(self.critic_optim.state_dict(), critic_optim_path)

        return save_dir

    @classmethod
    def _load(
        cls,
        path: Union[str, Path],
        env: Optional[Env] = None,
        load_gradients: bool = False,
    ) -> "A2CLearner":
        """Load an A2CLearner from a checkpoint directory.

        Args:
            path: Directory containing saved model files.
            env: Optional environment (used to infer dimensions when the
                config does not contain them).
            load_gradients: If True, restore optimizer states.

        Returns:
            A2CLearner: Reconstructed learner.
        """
        path = Path(path)
        config_path = path / "config.json"
        actor_path = path / "actor.pth"
        critic_path = path / "critic.pth"
        actor_optim_path = path / "actor_optim.pth"
        critic_optim_path = path / "critic_optim.pth"

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        policy_params = config["policy"]["params"]

        state_dim = policy_params["state_dim"]
        n_actions = policy_params["n_actions"]
        dev = policy_params.get("device", "cpu")

        # Device fallback
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        if dev == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            dev = "cpu"

        actor = Actor(state_dim, n_actions)
        critic = Critic(state_dim)

        # Restore weights
        actor.load_state_dict(
            torch.load(actor_path, map_location=dev, weights_only=False)
        )
        critic.load_state_dict(
            torch.load(critic_path, map_location=dev, weights_only=False)
        )

        new_agent = cls(
            actor=actor,
            critic=critic,
            gamma=policy_params.get("gamma", 0.9),
            entropy_beta=policy_params.get("entropy_beta", 0.01),
            actor_lr=policy_params.get("actor_lr", 4e-4),
            critic_lr=policy_params.get("critic_lr", 4e-3),
            max_grad_norm=policy_params.get("max_grad_norm", 0.5),
            device=dev,
        )

        if load_gradients:
            if actor_optim_path.exists():
                new_agent.actor_optim.load_state_dict(
                    torch.load(actor_optim_path, map_location=dev, weights_only=False)
                )
            if critic_optim_path.exists():
                new_agent.critic_optim.load_state_dict(
                    torch.load(critic_optim_path, map_location=dev, weights_only=False)
                )

        return new_agent

    @classmethod
    def from_pretrained(
        cls,
        repo_name: str,
        env: Optional[Env] = None,
        access_token: Optional[str] = None,
        version: Optional[str] = None,
        load_gradients: bool = False,
    ) -> "A2CLearner":
        """Load pretrained model from a local directory or Hugging Face Hub.

        Args:
            repo_name: Path to a local folder **or** a Hugging Face repo id
                (e.g. ``"namespace/repo_name"``).
            env: Optional environment instance.
            access_token: Hugging Face access token for private repos.
            version: Revision / branch / tag on Hugging Face.
            load_gradients: Restore optimizer states for continued training.

        Returns:
            A2CLearner: Initialized learner.
        """
        p = Path(str(repo_name)).expanduser()
        if p.is_dir():
            return cls._load(p, env=env, load_gradients=load_gradients)

        pathlike_prefixes = ("./", "../", "/", "~")
        if str(repo_name).startswith(pathlike_prefixes):
            raise FileNotFoundError(f"Local directory not found: '{repo_name}'.")

        from huggingface_hub import snapshot_download

        folder_path = snapshot_download(
            repo_id=repo_name, token=access_token, revision=version
        )
        return cls._load(folder_path, env=env, load_gradients=load_gradients)

    def publish_to_hub(
        self,
        repo_name: str,
        folder_path: Union[str, Path],
        access_token: Optional[str] = None,
    ) -> None:
        """Upload a saved model folder to Hugging Face Hub.

        Args:
            repo_name: Repository id on Hugging Face (e.g. ``"user/my-a2c"``).
            folder_path: Local folder produced by :meth:`save`.
            access_token: Hugging Face access token.
        """
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(folder_path),
            repo_id=repo_name,
            repo_type="model",
            token=access_token,
        )


class Runner:
    """Environment interaction loop used to collect training data."""

    def __init__(self, env: Env, actor: nn.Module, writer: MetricWriter):
        """Create runner for data collection.

        Args:
            env: Environment instance.
            actor: Policy network used to select actions.
            writer: TensorBoard writer for logging rewards.
        """
        self.env = env
        self.actor = actor
        action_shape = self.env.action_space.shape
        observation_shape = self.env.observation_space.shape
        if action_shape is None or observation_shape is None:
            raise TypeError(
                "Runner requires observation and action spaces with shapes."
            )
        self.action_shape = action_shape
        action_space = getattr(self.env, "action_space")
        self.action_low = np.asarray(action_space.low, dtype=np.float32)
        self.action_high = np.asarray(action_space.high, dtype=np.float32)
        self.state = np.zeros(observation_shape, dtype=np.float32).reshape(-1)
        self.done = True
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_length = 0
        self.episode_rewards: list[float] = []
        # Initialize previous action as zeros; adjust the size based on your action space
        self.prev_action = np.zeros(self.action_shape)
        self.writer = writer
        self.device = next(self.actor.parameters()).device

    @staticmethod
    def _flatten_observation(observation: np.ndarray | Iterable[float]) -> np.ndarray:
        """Flatten environment observations to shape ``(n,)``."""
        return np.array(observation, dtype=np.float32, copy=True).reshape(-1)

    def reset(self) -> None:
        """Reset environment and episode state."""
        self.episode_reward = 0.0
        self.episode_length = 0
        self.done = False
        self.state, info = self.env.reset()
        self.state = self._flatten_observation(self.state)
        self.previous_state = np.zeros_like(self.state)
        # Reset previous action at the start of each episode
        self.prev_action = np.zeros(self.action_shape)

    def run(
        self,
        max_steps: int,
        memory: (
            list[tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]] | None
        ) = None,
    ) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]]:
        """Run the environment for a fixed number of steps and collect transitions.

        Args:
            max_steps (int): Number of environment steps to execute.
            memory (list, optional): Existing list to append transitions to.

        Returns:
            list: Collected transitions.
        """
        if memory is None:
            memory = []

        for i in range(max_steps):
            if self.done:
                self.reset()

            state_t = torch.as_tensor(
                self.state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            dists = self.actor(state_t)
            actions = dists.sample().detach().cpu().numpy()
            actions_clipped = np.clip(actions, self.action_low, self.action_high)

            next_state, reward, terminated, truncated, info = self.env.step(
                actions_clipped[0]
            )
            self.done = terminated or truncated
            reward_float = float(reward)
            next_state = self._flatten_observation(
                transition_observation(next_state, self.done, info)
            )

            memory.append(
                NARXTransition(
                    actions,
                    reward_float,
                    self.state.copy(),
                    next_state.copy(),
                    self.done,
                    terminated=terminated,
                    previous_state=self.previous_state,
                )
            )
            self.previous_state = self.state.copy()
            self.prev_action = actions_clipped[0]  # Update the previous action
            self.state = next_state
            self.steps += 1
            self.episode_length += 1
            self.episode_reward += reward_float

            if self.done:
                self.episode_rewards.append(self.episode_reward)
                self.writer.log_episode(
                    reward=float(self.episode_reward),
                    length=int(self.episode_length),
                    env_step=int(self.steps),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )

        return memory

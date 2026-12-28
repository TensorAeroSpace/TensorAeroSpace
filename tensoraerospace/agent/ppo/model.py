"""Proximal Policy Optimization (PPO) algorithm implementation module.

This module contains the PPO algorithm implementation for reinforcement learning,
including actor and critic neural networks, batch iteration functions
and the main PPO agent class for aerospace system control.
"""

import copy
import datetime
import inspect
import json
import math
import os
import queue
import threading
import warnings
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Dict,
    Generator,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..base import (
    BaseRLModel,
    TheEnvironmentDoesNotMatch,
    deserialize_env_params,
    get_class_from_string,
    serialize_env,
)
from ..metrics import create_metric_writer, schema


def _vector_env_params(env: gym.vector.SyncVectorEnv) -> dict[str, Any]:
    """Describe registered environments without pickling arbitrary factories."""
    children = []
    for child in env.envs:
        spec = child.spec
        if spec is None or spec.additional_wrappers:
            return {}
        children.append(
            {
                **spec.kwargs,
                "id": spec.id,
                "max_episode_steps": spec.max_episode_steps,
            }
        )
    try:
        json.dumps(children)
    except (TypeError, ValueError):
        return {}
    return {"vector_children": children}


def _state_dict_cpu(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Snapshot a module state_dict into CPU tensors (safe for async saving)."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in module.state_dict().items():
        # Clone to decouple from the live parameters/buffers.
        out[k] = v.detach().cpu().clone()
    return out


def _to_cpu_detached(obj: Any) -> Any:
    """Recursively convert torch tensors to detached CPU clones."""
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_detached(v) for v in obj)
    return obj


def _optimizer_state_dict_cpu(opt: torch.optim.Optimizer) -> Dict[str, Any]:
    """Snapshot optimizer state_dict into CPU tensors (safe for async saving)."""
    sd = copy.deepcopy(opt.state_dict())
    # Convert any tensor values inside optimizer state to CPU clones
    sd["state"] = _to_cpu_detached(sd.get("state", {}))
    return sd


def _optimizer_state_to_device(
    opt: torch.optim.Optimizer, device: torch.device
) -> None:
    """Move optimizer state tensors to a target device after load_state_dict()."""
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON atomically via a temp file + os.replace()."""
    tmp_path = Path(str(path) + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp_path, path)


def _atomic_torch_save(path: Path, obj: Any) -> None:
    """torch.save atomically via a temp file + os.replace()."""
    tmp_path = Path(str(path) + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _atomic_np_savez(path: Path, **kwargs: Any) -> None:
    """np.savez atomically via a temp file + os.replace()."""
    tmp_path = Path(str(path) + ".tmp")
    with open(tmp_path, "wb") as f:
        np.savez(f, **kwargs)
    os.replace(tmp_path, path)


def _write_best_checkpoint(job: Mapping[str, Any]) -> None:
    """Persist a complete best checkpoint for either saving mode."""
    model_dir = Path(job["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_json(model_dir / "config.json", job["config"])
    _atomic_torch_save(model_dir / "actor.pth", job["actor_state"])
    _atomic_torch_save(model_dir / "critic.pth", job["critic_state"])
    if job.get("actor_opt_state") is not None:
        _atomic_torch_save(model_dir / "actor_opt.pth", job["actor_opt_state"])
    if job.get("critic_opt_state") is not None:
        _atomic_torch_save(model_dir / "critic_opt.pth", job["critic_opt_state"])
    if job.get("train_state") is not None:
        _atomic_write_json(model_dir / "train_state.json", job["train_state"])

    if job.get("obs_rms") is not None:
        d = job["obs_rms"]
        _atomic_np_savez(
            model_dir / "obs_rms.npz",
            mean=d["mean"],
            var=d["var"],
            count=d["count"],
        )
    if job.get("ret_rms") is not None:
        d = job["ret_rms"]
        _atomic_np_savez(
            model_dir / "ret_rms.npz",
            mean=d["mean"],
            var=d["var"],
            count=d["count"],
        )

    # Extra metadata (optional)
    if job.get("meta") is not None:
        _atomic_write_json(model_dir / "best_meta.json", job["meta"])


class _AsyncBestCheckpointSaver:
    """Background writer for best-model checkpoints (non-blocking training).

    Uses a single daemon thread and a queue of size 1. If a newer checkpoint
    arrives while a previous one is pending, the older one is dropped (safe,
    because "best" is monotonic by definition).
    """

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._worker, name="ppo-best-checkpoint-saver", daemon=True
        )
        self._thread.start()

    def submit(self, job: dict[str, Any]) -> None:
        """Submit a checkpoint save job without blocking the caller."""
        try:
            self._q.put_nowait(job)
        except queue.Full:
            # Drop the older pending job and enqueue the newer one.
            try:
                _ = self._q.get_nowait()
                self._q.task_done()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(job)
            except queue.Full:
                # If still full, drop (training must never block here).
                return

    def flush(self, timeout: Optional[float] = None) -> None:
        """Wait until all queued save jobs are completed."""
        # queue.join() has no timeout; approximate via polling.
        if timeout is None:
            self._q.join()
            return
        end = float(timeout) + float(datetime.datetime.now().timestamp())
        while True:
            if self._q.unfinished_tasks == 0:
                return
            if float(datetime.datetime.now().timestamp()) >= end:
                return
            # Avoid tight loop
            self._stop.wait(0.05)

    def close(self, timeout: Optional[float] = 5.0) -> None:
        """Stop the worker thread (best-effort)."""
        self._stop.set()
        # Wake the worker if it's waiting.
        try:
            self._q.put_nowait(None)
        except queue.Full:
            try:
                _ = self._q.get_nowait()
                self._q.task_done()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass
        self._thread.join(timeout=timeout)

    def _worker(self) -> None:
        while not self._stop.is_set():
            job = None
            try:
                job = self._q.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                if job is None:
                    break

                _write_best_checkpoint(job)
            except Exception as exc:
                # Never crash training due to background saving, but do not
                # hide a broken checkpoint path or serialization issue.
                warnings.warn(
                    f"PPO async checkpoint save failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                self._q.task_done()


class RunningMeanStd:
    """Tracks the running mean and standard deviation of observations for normalization.

    This class implements Welford's online algorithm for computing running mean and variance,
    which is numerically stable and memory efficient.

    Attributes:
        mean: Running mean of the data.
        var: Running variance of the data.
        count: Number of samples processed.
    """

    def __init__(self, epsilon: float = 1e-4, shape: Tuple = ()):
        """Initialize running statistics.

        Args:
            epsilon: Small value to avoid division by zero. Defaults to 1e-4.
            shape: Shape of the data to track. Defaults to scalar (empty tuple).
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        """Update running statistics with new batch of data.

        Args:
            x: New data batch.
        """
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        """Update statistics from batch moments.

        Args:
            batch_mean: Mean of the batch.
            batch_var: Variance of the batch.
            batch_count: Number of samples in batch.
        """
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count


def init_layer_uniform(layer: nn.Linear, init_w: float = 3e-3) -> nn.Linear:
    """Initialize layer weights and biases using uniform distribution.

    Args:
        layer (nn.Linear): Neural network layer to be initialized.
        init_w (float, optional): Half interval for uniform distribution. Defaults to 3e-3.

    Returns:
        nn.Linear: Layer with initialized weights and biases.

    Examples:
        >>> layer = nn.Linear(10, 5)
        >>> init_layer_uniform(layer)
        Linear(in_features=10, out_features=5, bias=True)
    """
    layer.weight.data.uniform_(-init_w, init_w)
    layer.bias.data.uniform_(-init_w, init_w)
    return layer


class Critic(nn.Module):
    """Value function network for PPO algorithm.

    The critic estimates the expected return (value) from a given state,
    which is used to compute advantages for policy updates.

    Architecture:
        - Two hidden layers with ReLU activation
        - Final linear layer outputs scalar value estimate

    Attributes:
        d1: First hidden layer.
        d2: Second hidden layer.
        v: Value output layer.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        """Initialize critic network.

        Args:
            input_dim: Dimension of input observations.
            hidden_dim: Number of units in hidden layers. Defaults to 256.
        """
        super(Critic, self).__init__()
        self.d1 = nn.Linear(input_dim, hidden_dim)
        self.d2 = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1)
        self.v = init_layer_uniform(self.v)

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        """Perform forward pass to compute state value.

        Args:
            input_data: Input observation tensor of shape (batch_size, input_dim).

        Returns:
            Value estimates of shape (batch_size, 1).
        """
        x = F.relu(self.d1(input_data))
        x = F.relu(self.d2(x))
        v = self.v(x)
        return cast(torch.Tensor, v)


class Actor(nn.Module):
    """Policy network for PPO algorithm with continuous action spaces.

    The actor implements a Gaussian policy that outputs mean and standard deviation
    for continuous action distributions.

    Architecture:
        - Two hidden layers with ReLU activation
        - Separate output heads for mean (mu) and log std (delta)
        - Tanh activation on outputs to bound actions

    Attributes:
        d1: First hidden layer.
        d2: Second hidden layer.
        mu: Mean output layer for action distribution.
        delta: Log standard deviation output layer.
        r: Optional reward prediction head sharing the policy's hidden layers.
        log_std_min: Minimum allowed log std value.
        log_std_max: Maximum allowed log std value.
    """

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        *,
        log_std_min: float = -20.0,
        log_std_max: float = 0.0,
        reward_prediction: bool = False,
    ):
        """Initialize actor network.

        Args:
            input_dim: Dimension of input observations.
            out_dim: Dimension of action space.
            hidden_dim: Number of units in hidden layers. Defaults to 256.
            reward_prediction: Whether to create a scalar reward prediction head.
        """
        super(Actor, self).__init__()
        self.d1 = nn.Linear(input_dim, hidden_dim)
        self.d2 = nn.Linear(hidden_dim, hidden_dim)
        # Mean of the action distribution
        self.mu = nn.Linear(hidden_dim, out_dim)
        self.mu = init_layer_uniform(self.mu)
        # Log std of the action distribution
        self.delta = nn.Linear(hidden_dim, out_dim)
        self.delta = init_layer_uniform(self.delta)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        width = self.log_std_max - self.log_std_min
        if not math.isfinite(width) or width <= 0:
            raise ValueError("log_std bounds must be finite and strictly increasing")
        # A zero head maps to the midpoint of [-20, 0], giving std≈4e-5.
        # Initialize at log(std)≈-0.5 instead, retaining the existing parameter
        # names and forward mapping so saved policies load without conversion.
        initial_log_std = float(
            np.clip(
                -0.5,
                self.log_std_min + 0.001 * width,
                self.log_std_max - 0.001 * width,
            )
        )
        head_bias = math.atanh(2.0 * (initial_log_std - self.log_std_min) / width - 1.0)
        nn.init.constant_(self.delta.bias, head_bias)
        # Keep the default parameter layout compatible with existing checkpoints.
        self.r = nn.Linear(hidden_dim, 1) if reward_prediction else None

    def predict_reward(self, input_data: torch.Tensor) -> torch.Tensor:
        """Predict immediate rewards from policy inputs without sampling actions.

        Args:
            input_data: Policy inputs of shape ``(batch_size, input_dim)``.

        Returns:
            Reward predictions of shape ``(batch_size, 1)``.

        Raises:
            RuntimeError: If the reward prediction head was not enabled.
        """
        if self.r is None:
            raise RuntimeError("Reward prediction requires reward_prediction=True.")
        x = F.relu(self.d1(input_data))
        x = F.relu(self.d2(x))
        return cast(torch.Tensor, self.r(x))

    def forward(
        self,
        input_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.distributions.Normal]:
        """Perform forward pass to compute action distribution and sample action.

        Args:
            input_data: Input observation tensor of shape (batch_size, input_dim).

        Returns:
            Tuple containing:
                - Sampled action tensor of shape (batch_size, action_dim).
                - Normal distribution object representing the action distribution.
        """
        x = F.relu(self.d1(input_data))
        x = F.relu(self.d2(x))

        # Continuous action space: Gaussian policy
        mu = torch.tanh(self.mu(x))
        log_std = torch.tanh(self.delta(x))
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            log_std + 1
        )
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        action = dist.sample()
        return action, dist


def ppo_iter(
    epoch: int,
    mini_batch_size: int,
    states: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
) -> Generator[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    None,
    None,
]:
    """Create mini-batch iterator for PPO training with shuffled indices.

    This function generates mini-batches by randomly shuffling the data indices
    for each epoch, which helps prevent overfitting and improves generalization.

    Args:
        epoch: Number of epochs to iterate over the data.
        mini_batch_size: Size of each mini-batch.
        states: State tensor of shape (batch_size, state_dim).
        actions: Action tensor of shape (batch_size, action_dim).
        log_probs: Log probability tensor of shape (batch_size, 1).
        returns: Return tensor of shape (batch_size, 1).
        advantages: Advantage tensor of shape (batch_size, 1).
        rewards: Reward tensor of shape (batch_size, 1).
        values: Old value estimates of shape (batch_size, 1).

    Yields:
        Tuple containing mini-batches of (states, actions, log_probs, returns,
        advantages, rewards, values) for each iteration.
    """
    batch_size = states.size(0)
    for _ in range(epoch):
        # Shuffle indices for each epoch
        indices = np.random.permutation(batch_size)
        # Iterate over mini-batches without replacement
        for start in range(0, batch_size, mini_batch_size):
            end = start + mini_batch_size
            if end > batch_size:
                end = batch_size
            batch_indices = indices[start:end]
            yield states[batch_indices, :], actions[batch_indices], log_probs[
                batch_indices
            ], returns[batch_indices], advantages[batch_indices], rewards[
                batch_indices
            ], values[
                batch_indices
            ]


class PPO(BaseRLModel):
    """Proximal Policy Optimization (PPO) reinforcement learning agent.

    PPO is a policy gradient method that uses a clipped objective function to ensure
    stable and monotonic policy improvements. This implementation includes:
        - Actor-Critic architecture with separate networks
        - Generalized Advantage Estimation (GAE)
        - Observation and reward normalization
        - Value function clipping
        - Gradient clipping for stability
        - KL divergence early stopping
        - TensorBoard logging

    The agent is designed for continuous control tasks in aerospace applications.

    Attributes:
        actor: Policy network that outputs action distributions.
        critic: Value network that estimates state values.
        gamma: Discount factor for future rewards.
        clip_pram: PPO clipping parameter epsilon.
        gae_lambda: GAE lambda for advantage estimation.
        max_grad_norm: Maximum gradient norm for clipping.
        target_kl: Target KL divergence for early stopping.
        normalize_obs: Whether to normalize observations.
        normalize_reward: Whether to normalize rewards.
        auxiliary_coef: Weight of the optional immediate-reward prediction loss.
        obs_rms: Running statistics for observation normalization.
        ret_rms: Running statistics for return normalization.
        writer: TensorBoard summary writer.
    """

    def __init__(
        self,
        env: Any,
        gamma: float = 0.99,
        max_episodes: int = 30,
        rollout_len: int = 2048,
        clip_pram: float = 0.2,
        num_epochs: int = 64,
        batch_size: int = 64,
        entropy_coef: float = 0.005,
        actor_lr: float = 0.001,
        critic_lr: float = 0.005,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = None,
        normalize_obs: bool = True,
        normalize_reward: bool = False,
        actor_hidden_dim: int = 256,
        critic_hidden_dim: int = 256,
        actor_log_std_min: float = -20.0,
        actor_log_std_max: float = 0.0,
        eval_freq: int = 10,
        seed: int = 336699,
        device: Union[str, torch.device, None] = None,
        log_dir: Union[str, Path, None] = None,
        save_best_model: bool = True,
        best_model_dir: Union[str, Path, None] = None,
        save_best_async: bool = True,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        wandb_tags: Optional[Sequence[str]] = None,
        wandb_config: Optional[Mapping[str, Any]] = None,
        auxiliary_coef: float = 0.0,
    ) -> None:
        """Initialize agent with given environment and discount coefficient.

        Args:
            env: Environment object with which agent will interact.
            gamma: Discount coefficient. Defaults to 0.99.
            max_episodes: Maximum number of training episodes.
            rollout_len: Number of steps per rollout.
            clip_pram: PPO clipping parameter epsilon.
            num_epochs: Number of optimization epochs per rollout.
            batch_size: Mini-batch size for SGD.
            entropy_coef: Entropy bonus coefficient.
            actor_lr: Learning rate for actor network.
            critic_lr: Learning rate for critic network.
            gae_lambda: GAE lambda parameter for advantage estimation.
            max_grad_norm: Maximum gradient norm for clipping.
            target_kl: Target KL divergence for early stopping.
            normalize_obs: Whether to normalize observations.
            normalize_reward: Whether to normalize rewards.
            actor_hidden_dim: Hidden layer size for actor network.
            critic_hidden_dim: Hidden layer size for critic network.
            eval_freq: Frequency (in episodes) for evaluation.
            seed: Random seed.
            device: Torch device to run the training on. If None, the agent will
                auto-select CUDA (if available), else MPS (if available), else CPU.
            save_best_model: Whether to save the best checkpoint during training.
            best_model_dir: Directory for the best checkpoint (config.json + weights).
                If None, defaults to "{cwd}/best_model_PPO/".
            save_best_async: If True, save best checkpoint in a background thread
                (recommended to avoid slowing training).
            auxiliary_coef: Non-negative, finite weight of the reward prediction
                MSE added to the actor objective. Zero disables the reward head
                and preserves the parameter layout of existing checkpoints.
        """
        self.auxiliary_coef = float(auxiliary_coef)
        if not math.isfinite(self.auxiliary_coef) or self.auxiliary_coef < 0:
            raise ValueError("auxiliary_coef must be finite and non-negative.")
        self.gamma = gamma
        self.env = env
        self.device = (
            torch.device(
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
            if device is None
            else torch.device(device)
        )
        # Seed before creating either network so initial weights are reproducible.
        torch.manual_seed(seed)
        # Gymnasium vector spaces include the batch axis. Networks and
        # running statistics always describe a single transition.
        obs_space = getattr(env, "single_observation_space", env.observation_space)
        act_space = getattr(env, "single_action_space", env.action_space)
        self.actor = Actor(
            obs_space.shape[0],
            act_space.shape[0],
            hidden_dim=actor_hidden_dim,
            log_std_min=actor_log_std_min,
            log_std_max=actor_log_std_max,
            reward_prediction=self.auxiliary_coef > 0,
        ).to(self.device)
        self.critic = Critic(obs_space.shape[0], hidden_dim=critic_hidden_dim).to(
            self.device
        )
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.seed = seed
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)
        self.clip_pram = clip_pram
        self.gae_lambda = gae_lambda
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward
        self.eval_freq = eval_freq
        self.rollout_len = rollout_len
        self.max_episodes = max_episodes
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.ep_reward: list = []
        self.total_avgr: list = []
        self.target = False
        self.best_reward = float("-inf")
        self.avg_rewards_list: list = []
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.wandb_run_name = wandb_run_name
        self.wandb_tags = wandb_tags
        self.wandb_config = wandb_config
        self.writer = create_metric_writer(
            tb_log_dir=self.log_dir,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_run_name=wandb_run_name,
            wandb_tags=wandb_tags,
            wandb_config=wandb_config,
            algo="ppo",
        )
        # Cumulative env-step counter for canonical TB metric x-axis. Incremented
        # after every self.env.step() call (per parallel env for vector envs).
        self.global_env_step = 0

        # Best-checkpoint saving (optional, async by default)
        self.save_best_model = bool(save_best_model)
        self.best_model_dir = (
            Path(best_model_dir)
            if best_model_dir is not None
            else (Path.cwd() / "best_model_PPO")
        )
        self.save_best_async = bool(save_best_async)
        # Lazy-init background saver only when a new best checkpoint is found.
        self._best_saver: Optional[_AsyncBestCheckpointSaver] = None

        # Observation and reward normalization
        if self.normalize_obs:
            self.obs_rms = RunningMeanStd(shape=obs_space.shape)
        if self.normalize_reward:
            self.ret_rms = RunningMeanStd(shape=())

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observations using running statistics.

        Args:
            obs: Raw observation.

        Returns:
            Normalized observation.
        """
        if self.normalize_obs:
            return np.asarray(
                np.clip(
                    (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8),
                    -10.0,
                    10.0,
                )
            )
        return obs

    def act(
        self, state: np.ndarray | torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        """Select action for given state.

        Args:
            state: Current environment state.
            deterministic: If True, use mean action (no sampling).

        Returns:
            tuple: Tuple containing action, mean action and log probability.
        """
        # Support both single states (obs_dim,) and batched states (N, obs_dim)
        if torch.is_tensor(state):
            is_batched = state.ndim == 2
        else:
            is_batched = np.asarray(state).ndim == 2

        if is_batched:
            action_t, mean_action_t, log_prob_t = self._act_tensor_batch(
                state=state, deterministic=deterministic
            )
            # Return CPU outputs to match existing public API
            return (
                action_t.detach().cpu(),
                mean_action_t.detach().cpu().numpy(),
                log_prob_t.detach().cpu(),
            )

        action_t, mean_action_t, log_prob_t = self._act_tensor(
            state=np.asarray(state, dtype=np.float32), deterministic=deterministic
        )

        # Public API (tests + notebooks) expects CPU tensors for action/log_prob
        # so that `.numpy()` works without manual `.cpu()`.
        return (
            action_t.detach().cpu(),
            mean_action_t.detach().cpu().numpy(),
            log_prob_t.detach().cpu(),
        )

    def _act_tensor(
        self, state: np.ndarray, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal version of `act()` that keeps tensors on `self.device`.

        Returns:
            (action_t, mean_action_t, log_prob_t) on `self.device`.
        """
        if self.normalize_obs:
            state = self._normalize_obs(state)
        state_t = torch.as_tensor(
            np.array([state]), dtype=torch.float32, device=self.device
        )
        space = getattr(self.env, "single_action_space", self.env.action_space)
        low = torch.as_tensor(space.low, device=self.device, dtype=torch.float32)
        high = torch.as_tensor(space.high, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            action_t, dist = self.actor(state_t)
            mean_action_t = dist.mean
            if deterministic:
                action_t = mean_action_t
            action_exec_t = torch.clamp(action_t, low, high)
            # Compute log_prob from the UNCLAMPED sampled action to avoid biased
            # gradients when actions saturate at the bounds.
            log_prob_t = dist.log_prob(action_t).sum(dim=-1, keepdim=True)
        return action_exec_t, mean_action_t, log_prob_t

    def _act_tensor_batch(
        self, state: np.ndarray | torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched version of _act_tensor for vectorized envs."""
        if torch.is_tensor(state):
            state_t = state.to(self.device, dtype=torch.float32)
        else:
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)

        # Optional obs normalization (rarely needed for already-normalized envs)
        if self.normalize_obs:
            # Convert running stats to torch on the correct device
            mean_t = torch.as_tensor(
                self.obs_rms.mean, dtype=torch.float32, device=self.device
            )
            var_t = torch.as_tensor(
                self.obs_rms.var, dtype=torch.float32, device=self.device
            )
            state_t = torch.clamp(
                (state_t - mean_t) / torch.sqrt(var_t + 1e-8), -10.0, 10.0
            )

        space = getattr(self.env, "single_action_space", self.env.action_space)
        low = torch.as_tensor(space.low, device=self.device, dtype=torch.float32)
        high = torch.as_tensor(space.high, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            action_t, dist = self.actor(state_t)
            mean_action_t = dist.mean
            if deterministic:
                action_t = mean_action_t
            action_exec_t = torch.clamp(action_t, low, high)
            # Compute log_prob from the UNCLAMPED sampled action to avoid biased
            # gradients when actions saturate at the bounds.
            log_prob_t = dist.log_prob(action_t).sum(dim=-1, keepdim=True)
        return action_exec_t, mean_action_t, log_prob_t

    def _is_vector_env(self, obs: Any) -> bool:
        try:
            if hasattr(self.env, "num_envs") and int(getattr(self.env, "num_envs")) > 1:
                return True
        except (TypeError, ValueError):
            warnings.warn(
                "Ignoring non-integer env.num_envs while detecting vector env.",
                RuntimeWarning,
                stacklevel=2,
            )
        if torch.is_tensor(obs):
            return obs.ndim == 2
        try:
            return np.asarray(obs).ndim == 2
        except (TypeError, ValueError):
            return False

    def _to_tensor(self, x: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if torch.is_tensor(x):
            return x.to(self.device, dtype=dtype)
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def _normalize_tensor_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Apply the same frozen observation statistics during collection and inference."""
        if not self.normalize_obs:
            return obs
        mean = self._to_tensor(self.obs_rms.mean)
        var = self._to_tensor(self.obs_rms.var)
        return torch.clamp((obs - mean) / torch.sqrt(var + 1e-8), -10.0, 10.0)

    def _rollout_value(self, state: torch.Tensor) -> torch.Tensor:
        """Return V in the same units as environment rewards throughout GAE."""
        value: torch.Tensor = self.critic(state)
        if self.normalize_reward:
            value = value * math.sqrt(self.ret_rms.var + 1e-8) + float(
                self.ret_rms.mean
            )
        return value

    @torch.no_grad()
    def _critic_targets(
        self, returns: torch.Tensor, old_values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Put predictions, clipping anchors and targets in the same new scale."""
        if not self.normalize_reward:
            return returns, old_values

        old_mean = float(self.ret_rms.mean)
        old_std = math.sqrt(self.ret_rms.var + 1e-8)
        self.ret_rms.update(returns.detach().cpu().numpy().reshape(-1))
        mean = float(self.ret_rms.mean)
        std = math.sqrt(self.ret_rms.var + 1e-8)

        # Preserve the unnormalized prediction when running statistics change.
        # Only the final affine layer needs to change (PopArt).
        head = self.critic.v
        head.weight.mul_(old_std / std)
        head.bias.mul_(old_std / std).add_((old_mean - mean) / std)
        targets = torch.clamp((returns - mean) / std, -10.0, 10.0)
        return targets, (old_values - mean) / std

    def _timeout_bootstrap(
        self,
        next_obs: Any,
        terminated: Any,
        truncated: Any,
        info: Any,
        *,
        vector: bool = False,
    ) -> torch.Tensor:
        """Return gamma*V(final observation) for time limits, zero for terminals.

        The episode boundary still stops GAE recursion. Keep this correction
        separate from actual rewards used by metrics and the auxiliary head.
        Legacy auto-reset environments without final observations cannot safely
        bootstrap: their returned observation belongs to a different episode.
        """
        timeout = self._to_tensor(truncated, dtype=torch.bool).reshape(-1)
        timeout = timeout & ~self._to_tensor(terminated, dtype=torch.bool).reshape(-1)
        bonus = torch.zeros((timeout.numel(), 1), device=self.device)
        if not torch.any(timeout):
            return bonus
        final_obs = info.get("final_observation") if isinstance(info, dict) else None
        if final_obs is not None:
            next_obs = final_obs
            if vector and "_final_observation" in info:
                timeout = timeout & self._to_tensor(
                    info["_final_observation"], dtype=torch.bool
                ).reshape(-1)
        elif bool(getattr(self.env, "auto_reset", False)):
            return bonus
        if torch.any(timeout):
            if vector and isinstance(next_obs, np.ndarray) and next_obs.dtype == object:
                # Gymnasium uses None for environments without a final state.
                selected = np.stack(next_obs[timeout.cpu().numpy()])
                final_t = self._to_tensor(selected).reshape(len(selected), -1)
            else:
                final_t = self._to_tensor(next_obs).reshape(timeout.numel(), -1)[
                    timeout
                ]
            with torch.no_grad():
                bonus[timeout] = self.gamma * self._rollout_value(
                    self._normalize_tensor_obs(final_t)
                )
        return bonus

    def _train_vector(self, initial_obs: Any) -> None:
        """Training loop for vectorized environments (batched obs/action)."""
        # Force batched initial obs
        obs = self._to_tensor(initial_obs, dtype=torch.float32)
        n_envs = int(obs.shape[0])
        numpy_actions = hasattr(
            self.env, "single_action_space"
        ) and not torch.is_tensor(initial_obs)

        # Precompute action bounds for clamping on device
        try:
            low = torch.as_tensor(
                self.env.action_space.low, device=self.device, dtype=torch.float32
            )
            high = torch.as_tensor(
                self.env.action_space.high, device=self.device, dtype=torch.float32
            )
        except (AttributeError, TypeError, ValueError):
            low = torch.full(
                (self.env.action_space.shape[0],),
                -1.0,
                device=self.device,
                dtype=torch.float32,
            )
            high = torch.full(
                (self.env.action_space.shape[0],),
                1.0,
                device=self.device,
                dtype=torch.float32,
            )

        for episode in tqdm(range(self.max_episodes)):
            if self.target:
                break

            # For vector env we assume env.reset() already returns batched obs
            reset_return = self.env.reset()
            if type(reset_return) is tuple:
                obs, info = reset_return
            else:
                obs = reset_return
            obs = self._to_tensor(obs, dtype=torch.float32)

            # Rollout buffers (time-major)
            buf_states: list[torch.Tensor] = []
            buf_actions: list[torch.Tensor] = []
            buf_logp: list[torch.Tensor] = []
            buf_rewards: list[torch.Tensor] = []
            buf_dones: list[torch.Tensor] = []
            buf_values: list[torch.Tensor] = []
            buf_timeouts: list[torch.Tensor] = []
            raw_states: list[torch.Tensor] = []

            # Episode bookkeeping for logging
            ep_ret = torch.zeros((n_envs,), device=self.device, dtype=torch.float32)
            ep_len = torch.zeros((n_envs,), device=self.device, dtype=torch.int64)
            scores: list[float] = []
            episode_lengths: list[int] = []
            term_events = 0.0
            trunc_events = 0.0

            for _ in range(self.rollout_len):
                # Snapshot before step(): an environment may reuse its obs buffer.
                if self.normalize_obs:
                    raw_states.append(obs.clone())
                state_t = self._normalize_tensor_obs(obs).clone()
                with torch.no_grad():
                    value = self._rollout_value(state_t)
                    action, dist = self.actor(state_t)
                    env_action = torch.clamp(action, low, high)
                    # Compute log_prob from the UNCLAMPED sampled action to avoid
                    # biased gradients when actions saturate at the bounds.
                    logp = dist.log_prob(action).sum(dim=-1, keepdim=True)
                step_return = self.env.step(
                    env_action.cpu().numpy() if numpy_actions else env_action
                )
                # Vector env: env.step() advances n_envs steps in parallel.
                self.global_env_step += int(n_envs)
                if len(step_return) > 4:
                    next_obs, reward, terminated, truncated, info = step_return
                    terminated_t = self._to_tensor(
                        terminated, dtype=torch.float32
                    ).view(-1, 1)
                    truncated_t = self._to_tensor(truncated, dtype=torch.float32).view(
                        -1, 1
                    )
                    done_t = torch.clamp(terminated_t + truncated_t, 0.0, 1.0)
                    # For diagnostics: how often we crash vs truncate
                    term_events += float(terminated_t.sum().detach().cpu().item())
                    trunc_events += float(truncated_t.sum().detach().cpu().item())
                else:
                    next_obs, reward, terminated, info = step_return
                    done_t = self._to_tensor(terminated, dtype=torch.float32).view(
                        -1, 1
                    )
                    terminated_t = done_t
                    truncated_t = torch.zeros_like(done_t)

                buf_timeouts.append(
                    self._timeout_bootstrap(
                        next_obs, terminated_t, truncated_t, info, vector=True
                    )
                )
                next_obs_t = self._to_tensor(next_obs, dtype=torch.float32)
                reward_t = self._to_tensor(reward, dtype=torch.float32).view(-1, 1)

                buf_states.append(state_t)
                # Store the UNCLAMPED sampled action so that old/new log-probs
                # are computed w.r.t. the same point in the distribution's
                # support (matching the unclamped log_prob computed above).
                buf_actions.append(action)
                buf_logp.append(logp)
                buf_rewards.append(reward_t.clone())
                buf_dones.append(done_t)
                buf_values.append(value)

                # Logging accumulation
                ep_ret = ep_ret + reward_t.view(-1)
                ep_len = ep_len + 1
                done_mask = done_t.view(-1) > 0.5
                if torch.any(done_mask):
                    done_idx = torch.where(done_mask)[0]
                    scores.extend(ep_ret[done_idx].detach().cpu().numpy().tolist())
                    episode_lengths.extend(
                        ep_len[done_idx].detach().cpu().numpy().tolist()
                    )
                    ep_ret[done_idx] = 0.0
                    ep_len[done_idx] = 0

                obs = next_obs_t

            # Bootstrap value for last state
            with torch.no_grad():
                next_value = self._rollout_value(self._normalize_tensor_obs(obs))
            if self.normalize_obs:
                self.obs_rms.update(torch.cat(raw_states).cpu().numpy())

            # Stack buffers
            states = torch.stack(buf_states, dim=0)  # (T, N, obs_dim)
            actions = torch.stack(buf_actions, dim=0)  # (T, N, act_dim)
            old_logp = torch.stack(buf_logp, dim=0)  # (T, N, 1)
            rewards = torch.stack(buf_rewards, dim=0)  # (T, N, 1)
            dones = torch.stack(buf_dones, dim=0)  # (T, N, 1)
            values = torch.stack(buf_values + [next_value], dim=0)  # (T+1, N, 1)

            # GAE advantages
            T = rewards.shape[0]
            gae = torch.zeros((n_envs, 1), device=self.device, dtype=torch.float32)
            adv = torch.zeros((T, n_envs, 1), device=self.device, dtype=torch.float32)
            for t in reversed(range(T)):
                delta = (
                    rewards[t]
                    + buf_timeouts[t]
                    + self.gamma * values[t + 1] * (1.0 - dones[t])
                    - values[t]
                )
                gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
                adv[t] = gae
            returns = adv + values[:-1]

            # Keep raw GAE for the policy, normalize only the critic loss.
            returns, old_values = self._critic_targets(returns, values[:-1])

            # Explained variance (diagnostic for critic quality)
            with torch.no_grad():
                y_true = returns
                y_pred = old_values
                var_y = torch.var(y_true, unbiased=False)
                explained_var = (
                    (1.0 - torch.var(y_true - y_pred, unbiased=False) / (var_y + 1e-8))
                    .detach()
                    .cpu()
                    .item()
                )

            # Flatten time and env dims for SGD
            states_f = states.reshape(T * n_envs, -1)
            actions_f = actions.reshape(T * n_envs, -1)
            old_logp_f = old_logp.reshape(T * n_envs, 1)
            returns_f = returns.reshape(T * n_envs, 1).detach()
            adv_f = adv.reshape(T * n_envs, 1).detach()
            rewards_f = rewards.reshape(T * n_envs, 1)
            old_values_f = old_values.reshape(T * n_envs, 1).detach()

            # Advantage normalization
            adv_f = (adv_f - adv_f.mean()) / (adv_f.std(unbiased=False) + 1e-8)

            # Train epochs
            all_aloss = []
            all_closs = []
            all_auxiliary_losses = []
            all_entropies = []
            all_approx_kl = []
            all_clip_fractions = []
            for _ in range(self.num_epochs):
                epoch_kls = []
                for (
                    mb_states,
                    mb_actions,
                    mb_old_logp,
                    mb_returns,
                    mb_adv,
                    mb_rewards,
                    mb_old_values,
                ) in ppo_iter(
                    epoch=1,
                    mini_batch_size=self.batch_size,
                    states=states_f,
                    actions=actions_f,
                    log_probs=old_logp_f,
                    returns=returns_f,
                    advantages=adv_f,
                    rewards=rewards_f,
                    values=old_values_f,
                ):
                    metrics = self.learn(
                        mb_states,
                        mb_actions,
                        mb_adv,
                        mb_old_logp,
                        mb_returns,
                        mb_rewards,
                        mb_old_values,
                    )
                    all_aloss.append(metrics["actor_loss"])
                    all_closs.append(metrics["critic_loss"])
                    if self.auxiliary_coef > 0:
                        all_auxiliary_losses.append(metrics["auxiliary_loss"])
                    all_entropies.append(metrics["entropy"])
                    all_approx_kl.append(metrics["approx_kl"])
                    all_clip_fractions.append(metrics["clip_fraction"])
                    epoch_kls.append(metrics["approx_kl"])

                if self.target_kl is not None and len(epoch_kls) > 0:
                    if float(np.mean(epoch_kls)) > float(self.target_kl):
                        break

            avg_reward = (
                float(np.mean(scores))
                if scores
                else float(rewards_f.mean().detach().cpu().item())
            )
            self.ep_reward.extend(scores)
            self.avg_rewards_list.append(avg_reward)
            avg_aloss = float(np.mean(all_aloss)) if all_aloss else 0.0
            avg_closs = float(np.mean(all_closs)) if all_closs else 0.0
            avg_entropy = float(np.mean(all_entropies)) if all_entropies else 0.0
            avg_episode_length = (
                float(np.mean(episode_lengths)) if episode_lengths else 0.0
            )
            avg_kl = float(np.mean(all_approx_kl)) if all_approx_kl else 0.0
            avg_clipfrac = (
                float(np.mean(all_clip_fractions)) if all_clip_fractions else 0.0
            )

            # Robust reward statistics (reduces "jumpiness" in what's considered "best")
            if scores:
                s = np.asarray(scores, dtype=np.float64)
                reward_median = float(np.median(s))
                reward_p10 = float(np.percentile(s, 10))
                reward_p90 = float(np.percentile(s, 90))
            else:
                reward_median = float(avg_reward)
                reward_p10 = float(avg_reward)
                reward_p90 = float(avg_reward)

            # Log canonical TB metrics. PPO logs per-rollout-epoch *aggregates*
            # (mean across the rollout's finished episodes), not per individual
            # finished episode -- so we write rollout/* tags directly instead of
            # using log_episode() which would force terminated/truncated to 0/1.
            env_step = int(self.global_env_step)
            self.writer.add_scalar(
                schema.ROLLOUT_EPISODE_REWARD, float(avg_reward), env_step=env_step
            )
            self.writer.add_scalar(
                schema.ROLLOUT_EPISODE_LENGTH,
                float(avg_episode_length),
                env_step=env_step,
            )
            self.writer.add_scalar(
                schema.ROLLOUT_TOTAL_STEPS, env_step, env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.REWARD_MEDIAN, float(reward_median), env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.REWARD_P10, float(reward_p10), env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.REWARD_P90, float(reward_p90), env_step=env_step
            )
            self.writer.add_scalar(
                schema.LOSS_ACTOR, float(avg_aloss), env_step=env_step
            )
            self.writer.add_scalar(
                schema.LOSS_CRITIC, float(avg_closs), env_step=env_step
            )
            if all_auxiliary_losses:
                self.writer.add_scalar(
                    schema.PPO.LOSS_AUXILIARY,
                    float(np.mean(all_auxiliary_losses)),
                    env_step=env_step,
                )
            self.writer.add_scalar(
                schema.POLICY_ENTROPY, float(avg_entropy), env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.APPROX_KL, float(avg_kl), env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.CLIP_FRACTION, float(avg_clipfrac), env_step=env_step
            )
            self.writer.add_scalar(
                schema.PPO.EXPLAINED_VARIANCE,
                float(explained_var),
                env_step=env_step,
            )
            self.writer.add_scalar(
                schema.DIAG_TERMINATED_COUNT,
                float(term_events),
                env_step=env_step,
            )
            self.writer.add_scalar(
                schema.DIAG_TRUNCATED_COUNT,
                float(trunc_events),
                env_step=env_step,
            )
            # Per-epoch training counters. We use ``episode + 1`` (rollout-epoch
            # index) as a proxy for the number of training updates -- the exact
            # number of mini-batch SGD steps per epoch depends on KL early
            # stopping which is hard to track exactly here.
            self.writer.add_scalar(
                schema.TRAIN_UPDATES, int(episode + 1), env_step=env_step
            )
            self.writer.add_scalar(
                schema.TRAIN_LR,
                float(self.a_opt.param_groups[0]["lr"]),
                env_step=env_step,
            )

            # Periodic "evaluation" for vector env:
            # We don't run a separate single-env rollout here (would require an eval env).
            # Instead we use mean episodic return observed during rollout collection.
            if (episode + 1) % int(self.eval_freq) == 0:
                # Use median as a more stable evaluation metric than mean (robust to rare crashes)
                eval_reward = float(reward_median)
                self.writer.add_scalar(
                    schema.EVAL_EPISODE_REWARD,
                    float(eval_reward),
                    env_step=env_step,
                )
                if eval_reward > self.best_reward:
                    self.best_reward = float(eval_reward)
                    print(
                        f"\nNew best model! Reward: {eval_reward:.2f} "
                        f"(episode {episode + 1})"
                    )
                    self._save_best_checkpoint(
                        eval_reward=float(eval_reward),
                        episode=int(episode + 1),
                    )

    def actor_loss(
        self,
        probs: torch.Tensor,
        entropy: torch.Tensor,
        actions: torch.Tensor,
        adv: torch.Tensor,
        old_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate actor losses.

        Args:
            probs: Action probabilities of new policy.
            entropy: Action entropy.
            actions: Actions taken.
            adv: Advantages.
            old_probs: Action probabilities of old policy.

        Returns:
            Tensor: Actor loss function value.
        """
        ratios = torch.exp(probs - old_probs)
        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 1.0 - self.clip_pram, 1.0 + self.clip_pram) * adv
        # Encourage higher entropy (exploration)
        loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
        return loss

    def _save_best_checkpoint(self, eval_reward: float, episode: int) -> None:
        """Save best checkpoint (async if enabled).

        This is designed to have minimal impact on training speed: a small CPU
        snapshot is created in the training thread, and disk I/O happens in a
        background thread when `save_best_async=True`.
        """
        if not bool(self.save_best_model):
            return

        model_dir = Path(self.best_model_dir)
        # Build a stable, loadable checkpoint directory.
        model_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot weights + stats (CPU) to avoid races with ongoing training.
        actor_state = _state_dict_cpu(self.actor)
        critic_state = _state_dict_cpu(self.critic)
        actor_opt_state = _optimizer_state_dict_cpu(self.a_opt)
        critic_opt_state = _optimizer_state_dict_cpu(self.c_opt)

        obs_rms = None
        if self.normalize_obs and hasattr(self, "obs_rms"):
            obs_rms = {
                "mean": np.array(self.obs_rms.mean, copy=True),
                "var": np.array(self.obs_rms.var, copy=True),
                "count": float(self.obs_rms.count),
            }
        ret_rms = None
        if self.normalize_reward and hasattr(self, "ret_rms"):
            ret_rms = {
                "mean": np.array(self.ret_rms.mean, copy=True),
                "var": np.array(self.ret_rms.var, copy=True),
                "count": float(self.ret_rms.count),
            }

        meta = {
            "eval_reward": float(eval_reward),
            "episode": int(episode),
            "saved_at": datetime.datetime.now().isoformat(),
        }
        train_state = {
            "best_reward": float(self.best_reward),
            "last_eval_reward": float(eval_reward),
            "episode": int(episode),
            "saved_at": meta["saved_at"],
        }

        config = self.get_param_env()
        job = {
            "model_dir": str(model_dir),
            "config": config,
            "actor_state": actor_state,
            "critic_state": critic_state,
            "actor_opt_state": actor_opt_state,
            "critic_opt_state": critic_opt_state,
            "obs_rms": obs_rms,
            "ret_rms": ret_rms,
            "train_state": train_state,
            "meta": meta,
        }

        # Prefer async saving (minimal impact on training loop).
        if self.save_best_async and self._best_saver is None:
            self._best_saver = _AsyncBestCheckpointSaver()

        if self._best_saver is not None:
            self._best_saver.submit(job)
            return

        # Use the same checkpoint contents as the background worker.
        _write_best_checkpoint(job)

    def eval(self) -> "PPO":
        """Switch actor and critic networks to evaluation mode.

        Returns:
            self for method chaining.
        """
        self.actor.eval()
        self.critic.eval()
        return self

    def close(self) -> None:
        """Finish checkpoint writes and metrics (safe to call multiple times)."""
        try:
            if self._best_saver is not None:
                try:
                    # Ensure the last best checkpoint is fully written.
                    self._best_saver.flush(timeout=30.0)
                finally:
                    self._best_saver.close(timeout=5.0)
                    self._best_saver = None
        finally:
            self.writer.close()

    def auxiliary_task(
        self, states: torch.Tensor, rewards: torch.Tensor
    ) -> torch.Tensor:
        """Compute differentiable immediate-reward prediction MSE.

        Args:
            states: Batched policy inputs ``(batch_size, obs_dim)``. Apply the
                same observation preprocessing as the policy; rollout batches
                passed to :meth:`learn` already have that representation.
            rewards: Immediate rewards, shaped ``(batch_size,)`` or
                ``(batch_size, 1)``. These are not discounted returns. Targets
                are detached so gradients only train the actor and reward head.

        Returns:
            Scalar, unweighted loss. This method does not step the optimizer.

        Raises:
            RuntimeError: If ``auxiliary_coef`` was zero at construction.
            ValueError: If the batch dimensions do not match.
        """
        if self.actor.r is None:
            raise RuntimeError(
                "Create PPO with auxiliary_coef > 0 to enable this task."
            )
        states = self._to_tensor(states)
        rewards = self._to_tensor(rewards).detach()
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError("states must be a non-empty (batch_size, obs_dim) batch.")
        predictions = self.actor.predict_reward(states)
        if rewards.shape == predictions.shape[:-1]:
            rewards = rewards.unsqueeze(-1)
        if rewards.shape != predictions.shape:
            raise ValueError(
                "rewards must have shape (batch_size,) or (batch_size, 1)."
            )
        return F.mse_loss(predictions, rewards)

    def auxillary_task(
        self, states: torch.Tensor, rewards: torch.Tensor
    ) -> torch.Tensor:
        """Compatibility spelling for :meth:`auxiliary_task`."""
        return self.auxiliary_task(states, rewards)

    def learn(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        adv: torch.Tensor,
        old_probs: torch.Tensor,
        discnt_rewards: torch.Tensor,
        rewards: torch.Tensor,
        old_values: torch.Tensor,
    ) -> Dict[str, float]:
        """Agent training procedure.

        Args:
            states: States experienced by agent.
            actions: Actions taken by agent.
            adv: Advantages.
            old_probs: Log probabilities of previous actions.
            discnt_rewards: Discounted rewards.
            rewards: Immediate rewards used as auxiliary prediction targets.
            old_values: Previous value function estimates.

        Returns:
            dict: Training metrics; ``auxiliary_loss`` is the unweighted reward
                MSE when enabled. ``actor_loss`` remains the PPO policy loss.
        """
        # Tests may pass CPU tensors even if agent is on CUDA.
        # Always move the full mini-batch to the agent device.
        states = states.to(self.device)
        actions = actions.to(self.device)
        adv = adv.to(self.device)
        old_probs = old_probs.to(self.device)
        discnt_rewards = discnt_rewards.to(self.device)
        rewards = rewards.to(self.device)
        old_values = old_values.to(self.device)

        self.a_opt.zero_grad()
        self.c_opt.zero_grad()
        new_actions, new_distr = self.actor(states)
        # Sum log-probabilities across action dimensions
        new_probs = new_distr.log_prob(actions).sum(dim=-1, keepdim=True)
        # Entropy summed across action dimensions, averaged across batch
        entropy = new_distr.entropy().sum(dim=-1).mean()

        # Calculate approximate KL divergence
        with torch.no_grad():
            log_ratio = new_probs - old_probs
            approx_kl = ((torch.exp(log_ratio) - 1) - log_ratio).mean()

        # Calculate value function with clipping
        v = self.critic(states)
        v_clipped = old_values + torch.clamp(
            v - old_values, -self.clip_pram, self.clip_pram
        )
        # Unclipped value loss
        v_loss_unclipped = (v.squeeze() - discnt_rewards.squeeze()).pow(2)
        # Clipped value loss
        v_loss_clipped = (v_clipped.squeeze() - discnt_rewards.squeeze()).pow(2)
        # Take maximum for conservative updates
        c_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

        # Calculate clip fraction (for diagnostics)
        with torch.no_grad():
            ratio = torch.exp(new_probs - old_probs)
            clip_fraction = (torch.abs(ratio - 1.0) > self.clip_pram).float().mean()

        # Actor loss
        a_loss = self.actor_loss(new_probs, entropy, actions, adv.detach(), old_probs)
        auxiliary_loss = (
            self.auxiliary_task(states, rewards) if self.auxiliary_coef > 0 else None
        )
        actor_objective = a_loss
        if auxiliary_loss is not None:
            actor_objective = a_loss + self.auxiliary_coef * auxiliary_loss

        # Backward passes
        actor_objective.backward()
        c_loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

        # Optimizer steps
        self.a_opt.step()
        self.c_opt.step()

        metrics = {
            "actor_loss": a_loss.item(),
            "critic_loss": c_loss.item(),
            "entropy": float(entropy.detach().cpu().item()),
            "approx_kl": float(approx_kl.cpu().item()),
            "clip_fraction": float(clip_fraction.cpu().item()),
        }
        if auxiliary_loss is not None:
            metrics["auxiliary_loss"] = auxiliary_loss.item()
        return metrics

    def test_reward(self) -> float:
        """Test model by executing one episode with deterministic actions.

        Returns:
            float: Total reward per episode.
        """
        total_reward = 0
        reset_return = self.env.reset()
        if type(reset_return) is tuple:
            state, info = reset_return
        else:
            state = reset_return
        done = False
        while not done:
            # Use deterministic actions for evaluation (no sampling)
            action, _, _ = self.act(state, deterministic=True)
            step_return = self.env.step(action[0].numpy())
            # Single-env evaluation step: advance counter by 1.
            self.global_env_step += 1
            if len(step_return) > 4:
                next_state, reward, terminated, truncated, info = step_return
                done = terminated or truncated
            else:
                next_state, reward, terminated, info = step_return
                done = terminated
            state = next_state
            total_reward += reward
        return total_reward

    def preprocess1(
        self,
        states: list[torch.Tensor],
        actions: list[torch.Tensor],
        rewards: list[torch.Tensor],
        dones: list[torch.Tensor],
        values: list[torch.Tensor],
        probs: list[torch.Tensor],
        gamma: float,
        timeout_bootstraps: Optional[list[torch.Tensor]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Preprocess transitions for buffer.

        Args:
            states: List of states.
            actions: List of actions.
            rewards: List of rewards.
            dones: List of boolean values indicating episode termination.
            values: State values.
            probs: Log probabilities of actions.
            gamma: Discount coefficient.
            timeout_bootstraps: Optional gamma*V(final state) at time limits.

        Returns:
            tuple: Tuple containing processed states, actions, rewards, advantages and probabilities.
        """

        # Use environment observation dimension instead of a hardcoded value
        states2 = torch.stack(states)
        actions2 = torch.stack(actions).detach()
        rewards2 = torch.cat(rewards)
        dones2 = torch.cat(dones)
        # Explicitly build a 1D tensor of values so rollout_len=1 does not
        # collapse into a scalar (which would break indexing below).
        values2 = torch.cat([v.view(1) for v in values])
        probs2 = torch.cat(probs).detach()

        returns2: list[torch.Tensor] = []
        g2 = torch.zeros_like(values2[0])
        for i in reversed(range(len(rewards))):
            delta2 = rewards2[i] + gamma * values2[i + 1] * (1 - dones2[i]) - values2[i]
            if timeout_bootstraps is not None:
                delta2 = delta2 + timeout_bootstraps[i].reshape_as(delta2)
            g2 = delta2 + gamma * self.gae_lambda * (1 - dones2[i]) * g2
            returns2.insert(0, g2 + values2[i].view(-1, 1))

        # Compute advantages without recreating a tensor from a list of tensors.
        # Use view(-1) to preserve the batch dim when rollout_len == 1
        # (bare .squeeze() would turn a 1-elem tensor into a 0-d scalar).
        returns_tensor = torch.cat(returns2).detach().view(-1)
        adv2 = returns_tensor - values2[:-1]
        # adv = (adv - adv.mean()) / (adv.std() + 1e-10)

        return states2, actions2, returns2, adv2, rewards2, probs2

    def train(
        self,
        num_episodes: Optional[int] = None,
        *,
        max_steps: Optional[int] = None,
        save_best: bool = False,
        save_path: Optional[str] = None,
        verbose: bool = True,
        **kwargs: Any,
    ) -> dict:
        """Train the PPO agent through interaction with the environment.

        This method implements the complete PPO training loop:
            1. Collect rollout data by interacting with environment
            2. Compute advantages using GAE
            3. Update policy and value function using mini-batch SGD
            4. Log metrics to TensorBoard
            5. Periodically evaluate policy performance

        Args:
            num_episodes: Number of training episodes. When ``None``
                (the default), PPO falls back to ``self.max_episodes``
                which was set at construction time. This preserves the
                original no-argument call style.
            max_steps: Optional override for ``self.rollout_len`` so
                callers can shorten each rollout via the unified API.
            save_best: Reserved for unified interface; PPO already
                handles best-model saving via its internal background
                saver, so this flag is currently a no-op.
            save_path: Reserved for unified interface (see
                ``save_best``).
            verbose: Reserved for symmetry with other agents.
            **kwargs: Additional algorithm-specific keyword arguments
                (currently ignored by PPO).

        Returns:
            dict: Training metrics dictionary with episode rewards
            collected so far, the final running average and any
            early-stopping flag PPO may have triggered.

        Training can be stopped early using KL divergence thresholds
        (``target_kl``) or by setting ``self.target = True``.

        Note:
            All metrics are logged to TensorBoard including actor/critic
            losses, rewards, entropy, KL divergence, clip fraction, and
            explained variance.
        """
        _ = (save_best, save_path, verbose, kwargs)
        if num_episodes is not None:
            self.max_episodes = int(num_episodes)
        if max_steps is not None:
            self.rollout_len = int(max_steps)
        try:
            # Detect vector env and use batched training loop
            reset_return = self.env.reset()
            if type(reset_return) is tuple:
                state0, _info0 = reset_return
            else:
                state0 = reset_return
            if self._is_vector_env(state0):
                self._train_vector(initial_obs=state0)
                return {
                    "episode_rewards": list(getattr(self, "ep_reward", []) or []),
                    "avg_rewards": list(getattr(self, "avg_rewards_list", []) or []),
                    "best_reward": float(getattr(self, "best_reward", float("-inf"))),
                }

            # Non-vector env fallback (original loop)
            for episode in tqdm(range(self.max_episodes)):
                # print("Episode", episode)
                if self.target:
                    break

                reset_return = self.env.reset()
                if type(reset_return) is tuple:
                    state, info = reset_return
                else:
                    state = reset_return
                done = False
                all_aloss = []
                all_entropies = []
                episode_lengths = []
                all_closs = []
                all_auxiliary_losses = []
                rewards = []
                states = []
                actions = []
                probs = []
                # mus = []
                # deltas = []
                dones = []
                timeout_bootstraps = []
                values = []
                scores = []
                score = 0

                curr_ep_len = 0
                rollout_states = []  # For obs normalization update
                for step in range(self.rollout_len):
                    rollout_states.append(np.array(state, copy=True))
                    # Inline actor forward so we can store the UNCLAMPED sampled
                    # action alongside its log-prob. Storing the clamped action
                    # while computing log-prob from the unclamped sample (or
                    # vice versa) produces inconsistent old/new log-probs in the
                    # PPO ratio and biases the policy gradient when actions
                    # saturate at the bounds.
                    state_normalized = np.array(
                        self._normalize_obs(state) if self.normalize_obs else state,
                        copy=True,
                    )
                    state_t = torch.as_tensor(
                        np.array([state_normalized]),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    with torch.no_grad():
                        action_raw_t, dist_t = self.actor(state_t)
                        # `action_raw_t` is the unclamped sampled action; this is
                        # the point at which we compute log_prob for PPO.
                        prob = dist_t.log_prob(action_raw_t).sum(dim=-1, keepdim=True)
                        value = self._rollout_value(state_t)
                    action = action_raw_t  # unclamped, stored in buffer
                    # Clip action to environment bounds to avoid invalid controls
                    env_action = action.detach().cpu().numpy()[0]
                    try:
                        low, high = (
                            self.env.action_space.low,
                            self.env.action_space.high,
                        )
                        env_action = np.clip(env_action, low, high)
                    except (AttributeError, TypeError, ValueError) as exc:
                        warnings.warn(
                            f"PPO could not clip action to env.action_space bounds: {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    step_return = self.env.step(env_action)
                    # Single-env training step: advance counter by 1.
                    self.global_env_step += 1
                    if len(step_return) > 4:
                        next_state, reward, terminated, truncated, info = step_return
                        done = terminated or truncated
                    else:
                        next_state, reward, terminated, info = step_return
                        truncated = False
                        done = terminated
                    timeout_bootstraps.append(
                        self._timeout_bootstrap(next_state, terminated, truncated, info)
                    )
                    score += reward
                    curr_ep_len += 1
                    dones.append(
                        torch.as_tensor(
                            np.reshape(done, (1, -1)),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                    rewards.append(
                        torch.as_tensor(
                            np.reshape(reward, (1, -1)),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                    states.append(
                        torch.as_tensor(
                            state_normalized, dtype=torch.float32, device=self.device
                        )
                    )
                    actions.append(action[0])
                    probs.append(prob)
                    values.append(value)

                    state = next_state
                    if done:
                        scores.append(score)
                        episode_lengths.append(curr_ep_len)
                        score = 0
                        curr_ep_len = 0
                        reset_return = self.env.reset()
                        if type(reset_return) is tuple:
                            state, info = reset_return
                        else:
                            state = reset_return

                # Bootstrap with the same statistics used throughout the rollout.
                next_state_normalized = (
                    self._normalize_obs(next_state)
                    if self.normalize_obs
                    else next_state
                )
                with torch.no_grad():
                    next_value = self._rollout_value(
                        torch.as_tensor(
                            np.array([next_state_normalized]),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                values.append(next_value)
                if self.normalize_obs:
                    self.obs_rms.update(np.array(rollout_states))

                _, _, returns_list, _, _, _ = self.preprocess1(
                    states,
                    actions,
                    rewards,
                    dones,
                    values,
                    probs,
                    self.gamma,
                    timeout_bootstraps=timeout_bootstraps,
                )
                states_tensor = torch.stack(states)
                actions_tensor = torch.stack(actions)
                rewards_tensor = torch.cat(rewards)
                returns_tensor = torch.cat(returns_list).detach()
                values_tensor = torch.cat(values).detach()
                probs_tensor = torch.cat(probs).detach()

                advantages = returns_tensor - values_tensor[:-1]
                returns_tensor, old_values = self._critic_targets(
                    returns_tensor, values_tensor[:-1]
                )

                # Calculate explained variance (quality of value function)
                with torch.no_grad():
                    y_pred = old_values
                    y_true = returns_tensor
                    var_y = torch.var(y_true, unbiased=False)
                    explained_var = (
                        1 - torch.var(y_true - y_pred, unbiased=False) / (var_y + 1e-8)
                    ).item()

                # Normalize advantages for stability
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1e-8
                )

                # Train for a number of epochs with KL early stopping
                all_approx_kl = []
                all_clip_fractions = []
                for epoch in range(self.num_epochs):
                    epoch_kls = []
                    for (
                        state,
                        action,
                        old_log_prob,
                        return_,
                        adv,
                        reward,
                        old_val,
                    ) in ppo_iter(
                        epoch=1,  # Inner loop already handles epochs
                        mini_batch_size=self.batch_size,
                        states=states_tensor,
                        actions=actions_tensor,
                        log_probs=probs_tensor,
                        returns=returns_tensor,
                        advantages=advantages,
                        rewards=rewards_tensor,
                        values=old_values,
                    ):
                        metrics = self.learn(
                            state,
                            action,
                            adv,
                            old_log_prob,
                            return_,
                            reward,
                            old_val,
                        )
                        all_aloss.append(metrics["actor_loss"])
                        all_closs.append(metrics["critic_loss"])
                        if self.auxiliary_coef > 0:
                            all_auxiliary_losses.append(metrics["auxiliary_loss"])
                        all_entropies.append(metrics["entropy"])
                        all_approx_kl.append(metrics["approx_kl"])
                        all_clip_fractions.append(metrics["clip_fraction"])
                        epoch_kls.append(metrics["approx_kl"])

                    # KL early stopping
                    if self.target_kl is not None:
                        if np.mean(epoch_kls) > self.target_kl:
                            break

                avg_reward = np.mean(scores) if scores else 0.0
                self.ep_reward.extend(scores)
                self.avg_rewards_list.append(float(avg_reward))
                avg_aloss = np.mean(all_aloss)
                avg_closs = np.mean(all_closs)
                avg_entropy = np.mean(all_entropies)
                avg_episode_length = (
                    np.mean(episode_lengths) if episode_lengths else 0.0
                )
                avg_approx_kl = np.mean(all_approx_kl)
                avg_clip_fraction = np.mean(all_clip_fractions)

                # Log canonical TB metrics. As in vector training we write
                # rollout/* directly because these are per-rollout-epoch
                # aggregates rather than per finished-episode events.
                env_step = int(self.global_env_step)
                self.writer.add_scalar(
                    schema.ROLLOUT_EPISODE_REWARD,
                    float(avg_reward),
                    env_step=env_step,
                )
                self.writer.add_scalar(
                    schema.ROLLOUT_EPISODE_LENGTH,
                    float(avg_episode_length),
                    env_step=env_step,
                )
                self.writer.add_scalar(
                    schema.ROLLOUT_TOTAL_STEPS, env_step, env_step=env_step
                )
                self.writer.add_scalar(
                    schema.LOSS_ACTOR, float(avg_aloss), env_step=env_step
                )
                self.writer.add_scalar(
                    schema.LOSS_CRITIC, float(avg_closs), env_step=env_step
                )
                if all_auxiliary_losses:
                    self.writer.add_scalar(
                        schema.PPO.LOSS_AUXILIARY,
                        float(np.mean(all_auxiliary_losses)),
                        env_step=env_step,
                    )
                self.writer.add_scalar(
                    schema.POLICY_ENTROPY, float(avg_entropy), env_step=env_step
                )
                self.writer.add_scalar(
                    schema.PPO.APPROX_KL,
                    float(avg_approx_kl),
                    env_step=env_step,
                )
                self.writer.add_scalar(
                    schema.PPO.CLIP_FRACTION,
                    float(avg_clip_fraction),
                    env_step=env_step,
                )
                self.writer.add_scalar(
                    schema.PPO.EXPLAINED_VARIANCE,
                    float(explained_var),
                    env_step=env_step,
                )
                # Per-epoch training counters (rollout-epoch index as proxy
                # for the number of optimizer updates).
                self.writer.add_scalar(
                    schema.TRAIN_UPDATES, int(episode + 1), env_step=env_step
                )
                self.writer.add_scalar(
                    schema.TRAIN_LR,
                    float(self.a_opt.param_groups[0]["lr"]),
                    env_step=env_step,
                )

                # Periodic evaluation
                if (episode + 1) % self.eval_freq == 0:
                    eval_reward = self.test_reward()
                    self.writer.add_scalar(
                        schema.EVAL_EPISODE_REWARD,
                        float(eval_reward),
                        env_step=int(self.global_env_step),
                    )
                    # Save best model
                    if eval_reward > self.best_reward:
                        self.best_reward = eval_reward
                        print(
                            f"\nNew best model! Reward: {eval_reward:.2f} "
                            f"(episode {episode + 1})"
                        )
                        self._save_best_checkpoint(
                            eval_reward=float(eval_reward),
                            episode=int(episode + 1),
                        )
        finally:
            # Flush + assert canonical metrics contract before ensuring any
            # pending best-checkpoint write is completed.
            try:
                self.writer.flush()
                self.writer.assert_contract_satisfied()
            finally:
                self.close()

        # print("Training completed. Average rewards list:", self.avg_rewards_list)
        return {
            "episode_rewards": list(getattr(self, "ep_reward", []) or []),
            "avg_rewards": list(getattr(self, "avg_rewards_list", []) or []),
            "best_reward": float(getattr(self, "best_reward", float("-inf"))),
        }

    def get_param_env(self) -> Dict[str, Dict[str, Any]]:
        """Get environment and agent parameters for serialization.

        This method extracts all necessary information to reconstruct the agent
        and its environment, including hyperparameters, network architectures,
        and environment specifications.

        Returns:
            Dictionary with two main keys:
                - 'env': Dictionary containing environment name and parameters.
                - 'policy': Dictionary containing agent name and hyperparameters.

        Note:
            For TensorAeroSpace environments, full environment parameters are
            serialized. Registered SyncVectorEnv children are stored by ID.
            Custom vector factories require an explicit env on load.
        """
        class_name = self.env.unwrapped.__class__.__name__
        module_name = self.env.unwrapped.__class__.__module__
        env_name = f"{module_name}.{class_name}"
        env_params = {}
        if "tensoraerospace" in env_name:
            env_params = serialize_env(self.env)
        elif type(self.env) is gym.vector.SyncVectorEnv:
            env_params = _vector_env_params(self.env)
        class_name = self.__class__.__name__
        module_name = self.__class__.__module__
        agent_name = f"{module_name}.{class_name}"

        # Get reference signal information if available
        try:
            ref_signal = self.env.ref_signal.__class__
            env_params["ref_signal"] = ref_signal
        except AttributeError:
            pass

        # Add information about action space and observation space
        try:
            action_space = str(self.env.action_space)
            env_params["action_space"] = action_space
        except AttributeError:
            pass

        try:
            observation_space = str(self.env.observation_space)
            env_params["observation_space"] = observation_space
        except AttributeError:
            pass

        policy_params = {
            "gamma": self.gamma,
            "max_episodes": self.max_episodes,
            "rollout_len": self.rollout_len,
            "clip_pram": self.clip_pram,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "entropy_coef": self.entropy_coef,
            "auxiliary_coef": self.auxiliary_coef,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "gae_lambda": self.gae_lambda,
            "max_grad_norm": self.max_grad_norm,
            "target_kl": self.target_kl,
            "normalize_obs": self.normalize_obs,
            "normalize_reward": self.normalize_reward,
            "actor_hidden_dim": self.actor.d1.out_features,
            "critic_hidden_dim": self.critic.d1.out_features,
            "actor_log_std_min": float(getattr(self.actor, "log_std_min", -20.0)),
            "actor_log_std_max": float(getattr(self.actor, "log_std_max", 0.0)),
            "eval_freq": self.eval_freq,
            "seed": self.seed,
            "log_dir": str(self.log_dir) if self.log_dir is not None else None,
            "save_best_model": self.save_best_model,
            "best_model_dir": str(self.best_model_dir),
            "save_best_async": self.save_best_async,
        }
        return {
            "env": {"name": env_name, "params": env_params},
            "policy": {"name": agent_name, "params": policy_params},
        }

    def save(self, path: Union[str, Path, None] = None) -> Path:
        """Save the PPO model to disk.

        This method saves all components needed to restore the agent:
            - Configuration file (config.json) with hyperparameters
            - Actor network weights (actor.pth)
            - Critic network weights (critic.pth)
            - Actor optimizer state (actor_opt.pth) for resuming training
            - Critic optimizer state (critic_opt.pth) for resuming training
            - Training state (train_state.json): best_reward, timestamps, etc.
            - Observation normalization statistics (obs_rms.npz, if enabled)
            - Return normalization statistics (ret_rms.npz, if enabled)

        The model is saved in a timestamped directory with format:
        {path}/{Month}{Day}_{Hour}-{Minute}-{Second}_PPO/

        Args:
            path: Directory where the model will be saved. If None, uses current
                working directory. Defaults to None.

        Returns:
            Path to the created timestamped directory.

        Example:
            >>> agent.save('/path/to/models')
            # Saves to: /path/to/models/Oct05_14-30-45_PPO/
        """
        if path is None:
            path = Path.cwd()
        else:
            path = Path(path)
        # Current date and time in format 'MonthDay_Hour-Minute-Second'
        date_str = datetime.datetime.now().strftime("%b%d_%H-%M-%S")
        date_str = date_str + "_" + self.__class__.__name__
        # Create path in current directory with date and time

        model_dir = path / date_str
        config_path = model_dir / "config.json"
        actor_path = model_dir / "actor.pth"
        critic_path = model_dir / "critic.pth"
        actor_opt_path = model_dir / "actor_opt.pth"
        critic_opt_path = model_dir / "critic_opt.pth"
        train_state_path = model_dir / "train_state.json"
        obs_rms_path = model_dir / "obs_rms.npz"
        ret_rms_path = model_dir / "ret_rms.npz"

        # Create directory if it doesn't exist
        model_dir.mkdir(parents=True, exist_ok=True)
        # Save model (atomic, CPU snapshots for portability)
        config = self.get_param_env()
        _atomic_write_json(config_path, config)
        _atomic_torch_save(actor_path, _state_dict_cpu(self.actor))
        _atomic_torch_save(critic_path, _state_dict_cpu(self.critic))
        _atomic_torch_save(actor_opt_path, _optimizer_state_dict_cpu(self.a_opt))
        _atomic_torch_save(critic_opt_path, _optimizer_state_dict_cpu(self.c_opt))
        _atomic_write_json(
            train_state_path,
            {
                "best_reward": float(self.best_reward),
                "saved_at": datetime.datetime.now().isoformat(),
            },
        )

        # Save normalization statistics
        if self.normalize_obs:
            _atomic_np_savez(
                obs_rms_path,
                mean=self.obs_rms.mean,
                var=self.obs_rms.var,
                count=self.obs_rms.count,
            )
        if self.normalize_reward:
            _atomic_np_savez(
                ret_rms_path,
                mean=self.ret_rms.mean,
                var=self.ret_rms.var,
                count=self.ret_rms.count,
            )

        return model_dir

    @classmethod
    def __load(cls, path: Union[str, Path], *, env=None) -> "PPO":
        """Load a PPO model from disk (internal method).

        This private method handles the complete restoration of a saved PPO agent,
        including network weights, configuration, and normalization statistics.

        Args:
            path: Directory containing the saved model files (config.json,
                actor.pth, critic.pth, and optional normalization files).

        Returns:
            Restored PPO agent instance with loaded weights and configuration.

        Raises:
            TheEnvironmentDoesNotMatch: If the agent type in the saved config
                does not match the current class.
            FileNotFoundError: If required model files are not found.

        Note:
            This is a private method. Use `from_pretrained()` for loading models.
        """
        path = Path(path)
        config_path = path / "config.json"
        critic_path = path / "critic.pth"
        actor_path = path / "actor.pth"
        actor_opt_path = path / "actor_opt.pth"
        critic_opt_path = path / "critic_opt.pth"
        train_state_path = path / "train_state.json"
        obs_rms_path = path / "obs_rms.npz"
        ret_rms_path = path / "ret_rms.npz"

        with open(config_path, "r") as f:
            config = json.load(f)
        class_name = cls.__name__
        module_name = cls.__module__
        agent_name = f"{module_name}.{class_name}"

        if config["policy"]["name"] != agent_name:
            raise TheEnvironmentDoesNotMatch

        def _filter_kwargs_for_init(
            target_cls, kwargs: Dict[str, Any]
        ) -> Dict[str, Any]:
            """Drop unexpected kwargs that older checkpoints may contain.

            Some older `config.json` files may include fields like `action_space`
            or `observation_space` inside `env.params` for informational purposes.
            These are not valid `__init__` parameters for most environments.
            """
            try:
                sig = inspect.signature(target_cls.__init__)
            except (TypeError, ValueError):
                return dict(kwargs)

            # If constructor accepts **kwargs, pass everything through.
            for p in sig.parameters.values():
                if p.kind == inspect.Parameter.VAR_KEYWORD:
                    return dict(kwargs)

            allowed = {name for name in sig.parameters.keys() if name != "self"}
            return {k: v for k, v in kwargs.items() if k in allowed}

        if env is None and config["env"]["name"].endswith(".SyncVectorEnv"):
            children = config["env"]["params"].get("vector_children")
            if not children:
                raise ValueError("Pass env= to load a custom SyncVectorEnv checkpoint")
            env = gym.vector.SyncVectorEnv(
                [partial(gym.make, **spec) for spec in children]
            )
        elif env is None and "tensoraerospace" in config["env"]["name"]:
            env_cls = get_class_from_string(config["env"]["name"])
            raw_params = dict(config.get("env", {}).get("params", {}) or {})
            env_params = deserialize_env_params(raw_params)
            env_params = _filter_kwargs_for_init(env_cls, env_params)
            # Fall back to CPU if the saved env requests a device that is not
            # available (e.g. cuda on a CPU-only machine). Without this, env
            # construction raises a cryptic CUDA-runtime error.
            if "device" in env_params:
                requested_device = str(env_params["device"])
                if (
                    requested_device.startswith("cuda")
                    and not torch.cuda.is_available()
                ):
                    env_params["device"] = "cpu"
                elif requested_device.startswith("mps") and not (
                    getattr(torch.backends, "mps", None)
                    and torch.backends.mps.is_available()
                ):
                    env_params["device"] = "cpu"
            env = env_cls(**env_params)
        elif env is None:
            env = get_class_from_string(config["env"]["name"])()
        policy_params = dict(config["policy"]["params"])
        if "device" in policy_params:
            requested_device = str(policy_params["device"])
            if requested_device.startswith("cuda") and not torch.cuda.is_available():
                policy_params["device"] = "cpu"
            elif requested_device.startswith("mps") and not (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                policy_params["device"] = "cpu"
        new_agent = cls(env=env, **policy_params)
        # Load weights
        critic_state = torch.load(critic_path, map_location="cpu")
        actor_state = torch.load(actor_path, map_location="cpu")
        new_agent.critic.load_state_dict(critic_state)
        new_agent.actor.load_state_dict(actor_state)
        # Move nets to correct device (load_state_dict may keep CPU tensors)
        new_agent.actor.to(new_agent.device)
        new_agent.critic.to(new_agent.device)

        # Load optimizer states if present (resume training)
        try:
            if actor_opt_path.exists():
                a_opt_state = torch.load(actor_opt_path, map_location="cpu")
                new_agent.a_opt.load_state_dict(a_opt_state)
                _optimizer_state_to_device(new_agent.a_opt, new_agent.device)
            if critic_opt_path.exists():
                c_opt_state = torch.load(critic_opt_path, map_location="cpu")
                new_agent.c_opt.load_state_dict(c_opt_state)
                _optimizer_state_to_device(new_agent.c_opt, new_agent.device)
        except Exception as exc:
            # Keep default fresh optimizers if checkpoint is incompatible.
            warnings.warn(
                f"PPO optimizer state could not be restored; using fresh optimizers: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

        # Load training state (best_reward, etc.) if present
        if train_state_path.exists():
            try:
                with open(train_state_path, "r", encoding="utf-8") as f:
                    train_state = json.load(f)
                if "best_reward" in train_state:
                    new_agent.best_reward = float(train_state["best_reward"])
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"PPO training state could not be restored from {train_state_path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Load normalization statistics if they exist
        if new_agent.normalize_obs and obs_rms_path.exists():
            obs_rms_data = np.load(obs_rms_path)
            new_agent.obs_rms.mean = obs_rms_data["mean"]
            new_agent.obs_rms.var = obs_rms_data["var"]
            new_agent.obs_rms.count = float(obs_rms_data["count"])

        if new_agent.normalize_reward and ret_rms_path.exists():
            ret_rms_data = np.load(ret_rms_path)
            new_agent.ret_rms.mean = ret_rms_data["mean"]
            new_agent.ret_rms.var = ret_rms_data["var"]
            new_agent.ret_rms.count = float(ret_rms_data["count"])

        return new_agent

    @classmethod
    def from_pretrained(
        cls,
        repo_name: str,
        access_token: Optional[str] = None,
        version: Optional[str] = None,
        *,
        env: Any = None,
    ) -> "PPO":
        """Load a pretrained PPO model from local path or Hugging Face Hub.

        This method provides a unified interface for loading models from either:
            1. Local filesystem paths
            2. Hugging Face Hub repositories

        The method automatically detects whether repo_name is a local path or
        a remote repository and handles downloading/loading appropriately.

        Args:
            repo_name: Either a local directory path containing saved model files,
                or a Hugging Face Hub repository name (e.g., 'username/model-name').
            access_token: Hugging Face API token for accessing private repositories.
                Only required for private models. Defaults to None.
            version: Specific version/tag of the model to load from Hub.
                Defaults to None (loads latest version).
            env: Optional compatible environment, required for custom vector
                factories that cannot be rebuilt from registered Gymnasium IDs.

        Returns:
            Loaded PPO agent instance ready for inference or further training.

        Examples:
            Load from local path:
            >>> agent = PPO.from_pretrained('./saved_models/my_agent')

            Load from Hugging Face Hub:
            >>> agent = PPO.from_pretrained('username/ppo-pendulum-v1')

            Load specific version with auth:
            >>> agent = PPO.from_pretrained(
            ...     'username/private-model',
            ...     access_token='hf_xxx',
            ...     version='v1.0.0'
            ... )
        """
        path = Path(repo_name)
        if path.exists():
            new_agent = cls.__load(path, env=env)
            return new_agent
        else:
            folder_path = super().from_pretrained(repo_name, access_token, version)
            new_agent = cls.__load(folder_path, env=env)
            return new_agent

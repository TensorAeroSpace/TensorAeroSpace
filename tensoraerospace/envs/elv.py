"""Module for modeling ELV (Expendable Launch Vehicle) rocket.

This module contains a Gymnasium environment implementation for training
agents to control longitudinal motion of ELV launch vehicle. The
environment provides an interface for interaction with the rocket model,
including control of pitch angle and angular velocity through
stabilizers.
"""

from typing import Callable, List, Optional, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tensoraerospace.aerospacemodel import ELVRocket
from tensoraerospace.envs.utils import tracking_reward


class LinearLongitudinalELVRocket(gym.Env):
    """Simulation of ELVRocket control object for training AI agents.

    State order: [alpha, q, theta] in SI units (rad, rad/s, rad).
    Action: elevator in radians.

    Args:
        initial_state: Initial state [alpha, q, theta] in SI units (radians).
        reference_signal: Reference signal (radians for angular states).
        number_time_steps: Number of simulation steps.
        tracking_states: Tracked states.
        state_space: State space.
        control_space: Control space.
        output_space: Full output space (including noise).
        reward_func: Reward function (WIP status).
    """

    def __init__(
        self,
        initial_state: Union[np.ndarray, list[float]],
        reference_signal: Union[np.ndarray, Callable],
        number_time_steps: int,
        tracking_states: Optional[List[str]] = None,
        state_space: Optional[List[str]] = None,
        control_space: Optional[List[str]] = None,
        output_space: Optional[List[str]] = None,
        reward_func: Optional[Callable] = None,
        dt: float = 0.01,
    ) -> None:
        """Initialize ELV longitudinal environment."""
        super().__init__()
        self.max_action_value = float(np.deg2rad(25.0))  # radians
        self.dt = dt
        self.initial_state = initial_state
        self.number_time_steps = number_time_steps
        self.tracking_states = (
            tracking_states if tracking_states is not None else ["theta"]
        )
        self.state_space = (
            state_space if state_space is not None else ["alpha", "q", "theta"]
        )
        self.control_space = control_space if control_space is not None else ["ele"]
        self.output_space = (
            output_space if output_space is not None else ["alpha", "q", "theta"]
        )
        if not self.output_space:
            raise ValueError("output_space must contain at least one state")
        self.reference_signal = reference_signal
        if reward_func:
            self.reward_func = reward_func
        else:
            self.reward_func = self.reward

        # Constructor already invokes initialise_system internally.
        self.model = ELVRocket(
            initial_state,
            number_time_steps=number_time_steps,
            selected_state_output=self.output_space,
            t0=0,
            dt=self.dt,
        )
        self.indices_tracking_states = [
            self.model.selected_states.index(name) for name in self.tracking_states
        ]

        self.ref_signal = reference_signal
        self.number_time_steps = number_time_steps
        self.action_space = spaces.Box(
            low=-self.max_action_value,
            high=self.max_action_value,
            shape=(len(self.control_space),),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.output_space),),
            dtype=np.float32,
        )

        self.current_step = 0
        self.done = False

    def _get_info(self):
        """Return auxiliary info for Gym API (currently empty)."""
        return {}

    @staticmethod
    def reward(state, ref_signal, ts):
        """Evaluate control performance.

        Args:
            state (_type_): Current state.
            ref_signal (_type_): Reference state.
            ts (_type_): Time step.

        Returns:
            reward (float): Control performance evaluation.
        """
        return tracking_reward(state, ref_signal, ts)

    def step(self, action: np.ndarray):
        """Execute a simulation step.

        Args:
            action (np.ndarray): Array of control signals in radians.

        Returns:
            next_state (np.ndarray): Next state of the control object.
            reward (np.ndarray): Evaluation of control algorithm actions.
            terminated (bool): False for a fixed simulation horizon.
            truncated (bool): Whether the time horizon was reached.
            logging (any): Additional information (not used).
        """
        # Clamp action to limits (radians)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.clip(action, -self.max_action_value, self.max_action_value)
        self.current_step += 1
        next_state = self.model.run_step(action)
        reward = self.reward_func(
            np.asarray(self.model.xt).reshape(-1, 1)[self.indices_tracking_states],
            self.reference_signal,
            self.current_step,
        )
        self.done = self.current_step >= self.number_time_steps - 1
        info = self._get_info()

        return (
            np.asarray(next_state, dtype=np.float32).reshape(-1),
            reward,
            False,
            self.done,
            info,
        )

    def reset(self, seed=None, options=None):
        """Reset simulation environment to initial conditions.

        Args:
            seed (int, optional): Seed for random number generator.
            options (dict, optional): Additional options for initialization.
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.done = False
        # Constructor already invokes initialise_system internally.
        self.model = ELVRocket(
            self.initial_state,
            number_time_steps=self.number_time_steps,
            selected_state_output=self.output_space,
            t0=0,
            dt=self.dt,
        )
        info = self._get_info()

        observation = np.array(self.initial_state, dtype=np.float32)[
            self.model.selected_state_index
        ].reshape(-1)
        return observation, info

    def render(self):
        """Visual display of actions in the environment. Status: WIP.

        Raises:
            NotImplementedError: Rendering is not implemented for this environment.
        """
        raise NotImplementedError("Rendering is not implemented for ELVEnv.")


class ImprovedELVEnv(gym.Env):
    """Improved ELV longitudinal control environment (RL-friendly).

    Features normalized action/observation spaces and shaped reward similar to
    `ImprovedB747Env`, adapted to the ELV rocket model.

    State order: [alpha, q, theta] in SI units (rad, rad/s, rad).

    Observation (shape: (4,)):
        [norm_pitch_error, norm_q, norm_theta, norm_prev_action]

    Action (shape: (1,)):
        Normalized elevator command in [-1, 1]. Internally scaled to radians
        and passed to the ELV model.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        initial_state: np.ndarray,
        reference_signal: np.ndarray,
        number_time_steps: int,
        dt: float = 0.01,
        initial_elevator_deg: float = 0.0,
        use_initial_action_on_first_step: bool = True,
    ) -> None:
        """Initialize improved ELV environment with normalized spaces."""
        super().__init__()

        # Physical/normalization limits
        self.max_pitch_rad = np.deg2rad(20.0)  # |theta| <= 20 deg
        self.max_pitch_rate_rad_s = np.deg2rad(5.0)  # |q| <= 5 deg/s
        self.max_elevator_angle_rad = np.deg2rad(25.0)  # |ele| <= 25 deg

        # Gymnasium spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Simulation parameters
        self.dt = float(dt)
        self.initial_state = np.array(initial_state, dtype=float).reshape(-1)
        self.reference_signal = np.array(reference_signal, dtype=float)
        self.number_time_steps = int(number_time_steps)
        self.current_step = 0
        # ELV state order (per model): [alpha, q, theta] in SI (rad, rad/s, rad)
        self.state = np.array(self.initial_state, dtype=float).reshape(-1)

        # Initial elevator and action history (normalized)
        self.initial_elevator_deg = float(initial_elevator_deg)
        initial_elevator_rad = float(np.deg2rad(initial_elevator_deg))
        self.initial_action_norm = float(
            np.clip(
                initial_elevator_rad / self.max_elevator_angle_rad,
                -1.0,
                1.0,
            )
        )
        self.use_initial_action_on_first_step = bool(use_initial_action_on_first_step)
        self.previous_action = float(self.initial_action_norm)
        self.pre_previous_action = float(self.initial_action_norm)
        self._last_reward = 0.0

        # Reward shaping
        self.reward_scale = 0.1
        self.w_pitch = 5.0
        self.w_q = 0.2
        self.w_action = 0.003
        self.w_smooth = 0.01
        self.w_jerk = 0.001

        # Store init args for helpers
        self.init_args = locals()

        # Underlying ELV model (keep full state output order)
        # Constructor already invokes initialise_system internally.
        self.model = ELVRocket(
            self.initial_state,
            number_time_steps=self.number_time_steps,
            selected_state_output=None,
            t0=0,
            dt=self.dt,
        )

    # Helper indices based on ELV state order [alpha, q, theta]
    @property
    def _idx_alpha(self) -> int:
        """Index of angle-of-attack state."""
        return 0

    @property
    def _idx_q(self) -> int:
        """Index of pitch rate state."""
        return 1

    @property
    def _idx_theta(self) -> int:
        """Index of pitch angle state."""
        return 2

    def _get_obs(self) -> np.ndarray:
        """Return normalized observation vector."""
        theta = float(self.state[self._idx_theta])
        q = float(self.state[self._idx_q])
        idx = int(np.clip(self.current_step, 0, self.reference_signal.shape[1] - 1))
        target_theta = float(self.reference_signal[0, idx])

        pitch_error = target_theta - theta
        norm_pitch_error = float(np.clip(pitch_error / self.max_pitch_rad, -1.0, 1.0))
        norm_q = float(np.clip(q / self.max_pitch_rate_rad_s, -1.0, 1.0))
        norm_theta = float(np.clip(theta / self.max_pitch_rad, -1.0, 1.0))
        norm_prev_action = float(self.previous_action)

        return np.array(
            [norm_pitch_error, norm_q, norm_theta, norm_prev_action],
            dtype=np.float32,
        )

    def get_init_args(self):
        """Return initialization arguments for reproducibility."""
        init_args = self.init_args.copy()
        init_args.pop("self", None)
        init_args.pop("__class__", None)
        return init_args

    def reset(self, seed=None, options=None):
        """Reset environment state and internal buffers."""
        super().reset(seed=seed)
        self.model.initialise_system(self.initial_state, self.number_time_steps)
        self.state = np.array(self.initial_state, dtype=float).reshape(-1)
        self.current_step = 0
        self.previous_action = float(self.initial_action_norm)
        self.pre_previous_action = float(self.initial_action_norm)
        self._last_reward = 0.0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        """Apply action and advance simulation by one step."""
        # action in [-1, 1]
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.clip(action, -1.0, 1.0)

        # Scale to radians, optionally use initial elevator at first step
        if self.current_step == 0 and self.use_initial_action_on_first_step:
            scaled_action_rad = np.array(
                [np.deg2rad(self.initial_elevator_deg)], dtype=np.float32
            )
        else:
            scaled_action_rad = action * self.max_elevator_angle_rad

        # ELV model expects radians
        self.state = self.model.run_step(scaled_action_rad).reshape(-1)
        self.current_step += 1

        # Reward
        theta = float(self.state[self._idx_theta])
        q = float(self.state[self._idx_q])
        idx_safe = int(
            np.clip(self.current_step, 0, self.reference_signal.shape[1] - 1)
        )
        target_theta = float(self.reference_signal[0, idx_safe])

        # Reference derivative for velocity damping
        if self.current_step > 0:
            idx_prev = int(
                np.clip(
                    self.current_step - 1,
                    0,
                    self.reference_signal.shape[1] - 1,
                )
            )
            ref_theta_prev = float(self.reference_signal[0, idx_prev])
        else:
            ref_theta_prev = target_theta
        ref_theta_dot = float((target_theta - ref_theta_prev) / self.dt)

        e_theta = float((theta - target_theta) / self.max_pitch_rad)
        e_q_rel = float((q - ref_theta_dot) / self.max_pitch_rate_rad_s)

        u_applied_norm = float(
            np.asarray(scaled_action_rad).reshape(-1)[0] / self.max_elevator_angle_rad
        )
        u = u_applied_norm
        du = u_applied_norm - float(self.previous_action)
        ddu = (
            u_applied_norm
            - 2.0 * float(self.previous_action)
            + float(self.pre_previous_action)
        )

        cost = (
            self.w_pitch * (e_theta**2)
            + self.w_q * (e_q_rel**2)
            + self.w_action * (u**2)
            + self.w_smooth * (du**2)
            + self.w_jerk * (ddu**2)
        )
        reward = float(-cost) * float(self.reward_scale)

        self.pre_previous_action = float(self.previous_action)
        self.previous_action = float(u_applied_norm)
        self._last_reward = float(reward)

        terminated = False
        if abs(theta) > self.max_pitch_rad:
            reward = -100.0
            terminated = True

        truncated = self.current_step >= self.number_time_steps - 1

        return (
            self._get_obs(),
            float(reward),
            bool(terminated),
            bool(truncated),
            {},
        )

    def render(self, mode: str = "human"):
        """Rendering not implemented for ELV environment."""
        # Visualization not implemented for ELV
        return

    def close(self):
        """Close environment resources."""
        return

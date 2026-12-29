"""Select the end of a physical transition when step also resets an episode."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def final_observations(info: Any) -> tuple[Any, Any]:
    """Get the final observation and its optional vector validity mask."""
    if isinstance(info, Mapping):
        for key in ("final_observation", "terminal_observation", "final_obs"):
            if info.get(key) is not None:
                return info[key], info.get("_" + key)
    return None, None


def transition_observation(next_obs: Any, done: bool, info: Any) -> Any:
    """Return a scalar environment's successor before any automatic reset."""
    if done:
        final, _ = final_observations(info)
        if final is not None:
            return final
    return next_obs


def vector_replay_targets(next_obs, terminated, truncated, info, auto_reset):
    """Recover final observations when a vector env resets in step()."""
    next_states = next_obs.detach().cpu().numpy().copy()
    terminals = terminated.detach().cpu().numpy().reshape(-1).astype(bool)
    done = terminals | truncated.detach().cpu().numpy().reshape(-1).astype(bool)
    if not auto_reset:
        return next_states, terminals.astype(np.float32)

    # Older custom envs do not expose final observations. Keep their
    # conservative terminal mask instead of bootstrapping across episodes.
    masks = done.astype(np.float32)
    final, valid = final_observations(info)
    if final is None:
        return next_states, masks
    if valid is None:
        valid = done
    if torch.is_tensor(final):
        final = final.detach().cpu().numpy()
    if torch.is_tensor(valid):
        valid = valid.detach().cpu().numpy()
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    for i in np.flatnonzero(done & valid):
        if final[i] is not None:
            next_states[i] = final[i]
            masks[i] = float(terminals[i])
    return next_states, masks

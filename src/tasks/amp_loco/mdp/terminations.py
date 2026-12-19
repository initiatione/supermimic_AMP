from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationManager
from mjlab.sensor import ContactSensor, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def get_local_terrain_height(
    env: ManagerBasedRlEnv,
    sensor_name: str | None = "terrain_scan",
    radius: float = 0.15,
) -> torch.Tensor:
    """Return local terrain elevation under each robot.

    Uses the center neighborhood of the ``terrain_scan`` RayCastSensor when present
    (rough terrain), falling back to ``env.scene.env_origins[:, 2]`` on flat planes
    or when all center rays miss.
    """
    fallback = env.scene.env_origins[:, 2]
    if sensor_name is None or sensor_name not in env.scene.sensors:
        return fallback
    sensor = env.scene[sensor_name]
    if not isinstance(sensor, RayCastSensor):
        return fallback
    center_idx = getattr(sensor, "_local_terrain_center_idx", None)
    if center_idx is None:
        offsets = getattr(sensor, "_local_offsets", None)
        if offsets is not None:
            mask = offsets[:, :2].norm(dim=-1) <= radius
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                idx = torch.tensor([sensor.num_rays // 2], device=offsets.device, dtype=torch.long)
        else:
            idx = torch.tensor([sensor.num_rays // 2], device=fallback.device, dtype=torch.long)
        center_idx = idx
        sensor._local_terrain_center_idx = center_idx
    distances = sensor.data.distances[:, center_idx]
    hit_z = sensor.data.hit_pos_w[:, center_idx, 2]
    valid = distances >= 0.0
    valid_count = valid.sum(dim=-1)
    mean_hit_z = (hit_z * valid.float()).sum(dim=-1) / valid_count.clamp_min(1.0)
    return torch.where(valid_count > 0, mean_hit_z, fallback)


def root_height_below_minimum_terrain(
    env: ManagerBasedRlEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_name: str | None = "terrain_scan",
) -> torch.Tensor:
    """Terminate when root height above local terrain falls below ``minimum_height``."""
    asset: Entity = env.scene[asset_cfg.name]
    terrain_z = get_local_terrain_height(env, sensor_name=sensor_name)
    return (asset.data.root_link_pos_w[:, 2] - terrain_z) < minimum_height


class DelayedTerminationManager(TerminationManager):
    """TerminationManager subclass that delays reset for a subset of envs.

    For delay envs, when a termination is triggered the reset signal is
    suppressed and a counter starts incrementing. Once the counter reaches
    ``max_delay_steps``, the reset signal is released and the counter resets.
    """

    def __init__(
        self,
        base: TerminationManager,
        delay_env_mask: torch.Tensor,
        max_delay_steps: int,
    ) -> None:
        # Steal all internal state from the base manager (avoid re-init).
        self.__dict__.update(base.__dict__)
        self._delay_env_mask = delay_env_mask          # (num_envs,) bool
        self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
        self._max_delay_steps = max_delay_steps

    def compute(self) -> torch.Tensor:
        dones = super().compute()  # fills _truncated_buf, _terminated_buf

        if self._max_delay_steps <= 0:
            return dones

        # For delay envs that just got a done signal, increment counter.
        delay_and_done = self._delay_env_mask & dones
        self._delay_counters[delay_and_done] += 1

        # Delay envs whose counter hasn't reached threshold: suppress reset.
        not_ready = delay_and_done & (self._delay_counters < self._max_delay_steps)
        # self._truncated_buf[not_ready] = False
        self._terminated_buf[not_ready] = False

        # Delay envs whose counter reached threshold: allow reset, clear counter.
        ready = delay_and_done & (self._delay_counters >= self._max_delay_steps)
        self._delay_counters[ready] = 0

        # Clear counters for delay envs that are NOT done (env recovered on its own).
        self._delay_counters[self._delay_env_mask & ~dones] = 0

        return self._truncated_buf | self._terminated_buf
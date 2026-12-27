from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from src.tasks.amp_loco.ampmotion_loader import MotionLoader
from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_TERRAIN_GEOM_GROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
_DOWN_VEC = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _query_terrain_footprint_max_z(
    env: ManagerBasedRlEnv,
    xy: torch.Tensor,
    fallback_z: torch.Tensor,
    footprint_radius: float = 0.45,
) -> torch.Tensor:
    """Query max static-terrain elevation under a 5-point footprint around each (x, y)."""
    mj_model = env.sim.mj_model
    static_data = getattr(env, "_terrain_ray_mjdata", None)
    if static_data is None:
        static_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, static_data)
        env._terrain_ray_mjdata = static_data

    xy_np = xy.detach().cpu().numpy().astype(np.float64, copy=False)
    fb_np = fallback_z.detach().cpu().numpy().astype(np.float64, copy=False)
    n = xy_np.shape[0]
    out_z = np.empty(n, dtype=np.float64)
    offsets = (
        (0.0, 0.0),
        (footprint_radius, 0.0),
        (-footprint_radius, 0.0),
        (0.0, footprint_radius),
        (0.0, -footprint_radius),
    ) if footprint_radius > 0.0 else ((0.0, 0.0),)
    geomid = np.zeros(1, dtype=np.int32)
    pnt = np.empty(3, dtype=np.float64)
    ray_start_z = 20.0
    for i in range(n):
        x0, y0 = xy_np[i, 0], xy_np[i, 1]
        best_z = -np.inf
        for dx, dy in offsets:
            pnt[0] = x0 + dx
            pnt[1] = y0 + dy
            pnt[2] = ray_start_z
            dist = mujoco.mj_ray(
                mj_model, static_data, pnt, _DOWN_VEC, _TERRAIN_GEOM_GROUP, 1, -1, geomid
            )
            if dist >= 0.0:
                hit_z = ray_start_z - dist
                if hit_z > best_z:
                    best_z = hit_z
        out_z[i] = best_z if np.isfinite(best_z) else fb_np[i]
    return torch.as_tensor(out_z, device=xy.device, dtype=fallback_z.dtype)


class MotionResetManager:
    """Manages motion frame data and delayed-reset logic for AMP environments."""

    _instance: MotionResetManager | None = None

    def __init__(self) -> None:
        self.walk_run_frames: dict[str, dict[str, torch.Tensor]] = {}
        self.recovery_frames: dict[str, dict[str, torch.Tensor]] = {}

    @classmethod
    def get(cls) -> MotionResetManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init(
        self,
        env: ManagerBasedRlEnv,
        motion_dir: str,
        recovery_dir: str | None = None,
        recovery_fallen_only: bool = False,
        recovery_min_height: float = 0.62,
        recovery_min_tilt_deg: float = 70.0,
    ) -> None:
        if motion_dir in self.walk_run_frames:
            return

        loader = MotionLoader(
            motion_dir=motion_dir,
            tgt_body_indexes=[],
            tgt_anchor_indexes=0,
            feet_indexes=0,
            device=str(env.device),
            recovery_dir=recovery_dir,
        )

        self.walk_run_frames[motion_dir] = self._concat_frames(loader.motion_data)
        motion_count = self.walk_run_frames[motion_dir]["root_pos"].shape[0]
        print(f"[MotionResetManager] Loaded {len(loader.motion_data)} clips, {motion_count} frames from {motion_dir}")

        if loader.motion_data_recovery:
            rec_frames = self._concat_frames(loader.motion_data_recovery)
            total_rec = rec_frames["root_pos"].shape[0]
            if recovery_fallen_only:
                q = rec_frames["root_quat"]
                up = 1.0 - 2.0 * (q[:, 1].square() + q[:, 2].square())
                fallen = (rec_frames["root_pos"][:, 2] < recovery_min_height) | (
                    up < math.cos(math.radians(recovery_min_tilt_deg))
                )
                if fallen.any():
                    rec_frames = {k: v[fallen] for k, v in rec_frames.items()}
            self.recovery_frames[motion_dir] = rec_frames
            recovery_count = rec_frames["root_pos"].shape[0]
            print(
                f"[MotionResetManager] Loaded {len(loader.motion_data_recovery)} recovery clips, "
                f"{recovery_count}/{total_rec} reset frames from {recovery_dir}"
            )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        motion_dir: str,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        terrain_xy_range: float = 0.0,
        recovery_clearance: float = 0.03,
        footprint_radius: float = 0.45,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

        if len(env_ids) == 0:
            return

        # Split into delay envs and normal envs.
        delay_mask = self._get_delay_env_mask(env)
        practice = getattr(env, 'scenario_resets', None)
        if practice is not None:
            practice.prepare(env_ids, delay_mask)
        if delay_mask is not None:
            is_delay = delay_mask[env_ids]
            delay_ids = env_ids[is_delay]
            normal_ids = env_ids[~is_delay]
        else:
            delay_ids = env_ids[:0]  # empty
            normal_ids = env_ids

        # Reset normal envs with walk/run data.
        if len(normal_ids) > 0:
            self._write_reset_state(
                env, normal_ids, self.walk_run_frames[motion_dir], asset_cfg,
                pool_name="walk_run", terrain_xy_range=terrain_xy_range,
                recovery_clearance=0.0, footprint_radius=0.2,
            )

        # Reset delay envs with recovery data (fallback to walk/run if unavailable).
        if len(delay_ids) > 0:
            recovery = self.recovery_frames.get(motion_dir)
            if recovery is not None:
                self._write_reset_state(
                    env, delay_ids, recovery, asset_cfg,
                    pool_name="recovery", terrain_xy_range=terrain_xy_range,
                    recovery_clearance=recovery_clearance, footprint_radius=footprint_radius,
                )
            else:
                self._write_reset_state(
                    env, delay_ids, self.walk_run_frames[motion_dir], asset_cfg,
                    pool_name="walk_run", terrain_xy_range=terrain_xy_range,
                    recovery_clearance=0.0, footprint_radius=0.2,
                )

    def _get_delay_env_mask(self, env: ManagerBasedRlEnv) -> torch.Tensor | None:
        """Get delay env mask from DelayedTerminationManager if installed."""
        tm = env.termination_manager
        if isinstance(tm, DelayedTerminationManager):
            return tm._delay_env_mask
        return None

    def _write_reset_state(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        frames: dict[str, torch.Tensor],
        asset_cfg: SceneEntityCfg,
        pool_name: str = "walk_run",
        terrain_xy_range: float = 0.0,
        recovery_clearance: float = 0.0,
        footprint_radius: float = 0.2,
    ) -> None:
        total_frames = frames["root_pos"].shape[0]
        num_reset = len(env_ids)
        probs_map = getattr(env, "_motion_sampling_probs", None)
        probs = probs_map.get(pool_name) if probs_map is not None else None
        pool_id = 1 if pool_name == "recovery" else 0
        if probs is not None:
            from supermimic.core.reset_sampling import sample_frames_from_bins
            idx, bins = sample_frames_from_bins(probs, total_frames, num_reset)
            practice = getattr(env, "recovery_skills", None)
            if practice is not None and pool_id == 1:
                use = practice.train[env_ids] & (torch.rand(num_reset, device=env.device) < .5)
                extra, extra_bins = sample_frames_from_bins(practice.probs, total_frames, num_reset)
                idx = torch.where(use, extra, idx)
                bins = torch.where(use, extra_bins, bins)
        else:
            idx = torch.randint(0, total_frames, (num_reset,), device=env.device)
            bins = None

        if not hasattr(env, "_current_reset_frame"):
            env._current_reset_frame = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            env._current_reset_pool = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        if hasattr(env, "_finished_reset_bin") and hasattr(env, "_current_reset_bin"):
            env._finished_reset_bin[env_ids] = env._current_reset_bin[env_ids]
            env._finished_reset_pool[env_ids] = env._current_reset_pool[env_ids]
        env._current_reset_frame[env_ids] = idx
        env._current_reset_pool[env_ids] = pool_id
        if bins is not None and hasattr(env, "_current_reset_bin"):
            env._current_reset_bin[env_ids] = bins

        asset: Entity = env.scene[asset_cfg.name]

        # --- Root pose ---
        root_pos = frames["root_pos"][idx]
        root_quat = frames["root_quat"][idx]
        positions = env.scene.env_origins[env_ids].clone()

        # --- Key Fix for terrain ---
        terrain = env.scene.terrain
        is_rough = terrain is not None and terrain.cfg.terrain_type == "generator"
        if is_rough:
            if terrain_xy_range > 0.0:
                xy_jitter = (torch.rand((num_reset, 2), device=env.device) * 2.0 - 1.0) * terrain_xy_range
                positions[:, :2] += xy_jitter
            terrain_z = _query_terrain_footprint_max_z(
                env, positions[:, :2], positions[:, 2], footprint_radius=footprint_radius
            )
            positions[:, 2] = terrain_z + root_pos[:, 2] + recovery_clearance
        else:
            terrain_z = positions[:, 2].clone()
            positions[:, 2] = terrain_z + root_pos[:, 2]

        root_pose = torch.cat([positions, root_quat], dim=-1)
        asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)

        # --- Root velocity ---
        root_vel = torch.cat([frames["root_lin_vel"][idx], frames["root_ang_vel"][idx]], dim=-1)
        asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

        # --- Joint state ---
        joint_pos = frames["joint_pos"][idx]
        joint_vel = frames["joint_vel"][idx]

        soft_joint_pos_limits = asset.data.soft_joint_pos_limits
        assert soft_joint_pos_limits is not None
        joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
        joint_pos_clamped = joint_pos[:, asset_cfg.joint_ids].clamp_(
            joint_pos_limits[..., 0], joint_pos_limits[..., 1]
        )

        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, device=env.device)

        asset.write_joint_state_to_sim(
            joint_pos_clamped,
            joint_vel[:, asset_cfg.joint_ids],
            env_ids=env_ids,
            joint_ids=joint_ids,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _concat_frames(motions: list[dict]) -> dict[str, torch.Tensor]:
        root_pos_list = []
        root_quat_list = []
        root_lin_vel_list = []
        root_ang_vel_list = []
        joint_pos_list = []
        joint_vel_list = []
        for motion in motions:
            root_pos_list.append(motion["body_pos_w"][:, 0, :])
            root_quat_list.append(motion["body_quat_w"][:, 0, :])
            root_lin_vel_list.append(motion["body_lin_vel_w"][:, 0, :])
            root_ang_vel_list.append(motion["body_ang_vel_w"][:, 0, :])
            joint_pos_list.append(motion["dof_pos"])
            joint_vel_list.append(motion["dof_vel"])
        return {
            "root_pos": torch.cat(root_pos_list, dim=0),
            "root_quat": torch.cat(root_quat_list, dim=0),
            "root_lin_vel": torch.cat(root_lin_vel_list, dim=0),
            "root_ang_vel": torch.cat(root_ang_vel_list, dim=0),
            "joint_pos": torch.cat(joint_pos_list, dim=0),
            "joint_vel": torch.cat(joint_vel_list, dim=0),
        }


# ------------------------------------------------------------------
# Event callback wrappers (thin delegates to singleton)
# ------------------------------------------------------------------

def init_motion_loader(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    recovery_dir: str | None = None,
    delay_reset_env_ratio: float = 0.0,
    max_delay_steps: int = 0,
    recovery_fallen_only: bool = False,
    recovery_min_height: float = 0.62,
    recovery_min_tilt_deg: float = 70.0,
) -> None:
    """Startup event: load motion data and optionally install delayed termination."""
    MotionResetManager.get().init(
        env=env,
        motion_dir=motion_dir,
        recovery_dir=recovery_dir,
        recovery_fallen_only=recovery_fallen_only,
        recovery_min_height=recovery_min_height,
        recovery_min_tilt_deg=recovery_min_tilt_deg,
    )

    # Install DelayedTerminationManager if requested.
    num_delay = int(env.num_envs * delay_reset_env_ratio)
    if num_delay > 0 and max_delay_steps > 0:
        delay_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        delay_indices = torch.randperm(env.num_envs, device=env.device)[:num_delay]
        delay_mask[delay_indices] = True
        env.termination_manager = DelayedTerminationManager(
            base=env.termination_manager,
            delay_env_mask=delay_mask,
            max_delay_steps=max_delay_steps,
        )
        print(
            "[init_motion_loader] DelayedTerminationManager installed: "
            f"{num_delay}/{env.num_envs} envs, max_delay_steps={max_delay_steps}"
        )


def reset_from_motion_data(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    terrain_xy_range: float = 0.0,
    recovery_clearance: float = 0.03,
    footprint_radius: float = 0.45,
) -> None:
    """Reset event: reset envs from random motion frames, with delay support."""
    MotionResetManager.get().reset(
        env=env,
        env_ids=env_ids,
        motion_dir=motion_dir,
        asset_cfg=asset_cfg,
        terrain_xy_range=terrain_xy_range,
        recovery_clearance=recovery_clearance,
        footprint_radius=footprint_radius,
    )

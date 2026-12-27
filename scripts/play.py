"""Preview WMRL policies or dummy agents in MuJoCo."""

import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


_TERRAIN_PRESETS: dict[str, tuple[str, ...]] = {
  "stairs_up": ("pyramid_stairs_inv",),
  "stairs_down": ("pyramid_stairs",),
  "stairs": ("pyramid_stairs_inv", "pyramid_stairs"),
  "slope_up": ("hf_pyramid_slope_inv",),
  "slope_down": ("hf_pyramid_slope",),
  "slope": ("hf_pyramid_slope_inv", "hf_pyramid_slope"),
  "rough": ("random_rough",),
  "wave": ("wave_terrain",),
  "flat": ("flat",),
}


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  """Disable all termination conditions when previewing motions."""
  terrain: Literal[
    "all", "stairs_up", "stairs_down", "stairs",
    "slope_up", "slope_down", "slope", "rough", "wave", "flat",
  ] = "all"
  """Filter rough terrain generator to a single terrain type (e.g. stairs_up)."""
  difficulty: float | None = None
  """Optional fixed terrain difficulty in [0.0, 1.0] (e.g. 0.5 or 1.0)."""
  command: str | None = None
  """Optional fixed velocity command 'vx,vy,wz' (e.g. '0.8,0,0'), disabling random resampling."""
  straight_hold: bool = False
  """Hold the starting line of a straight --command using simulated position and yaw."""
  heading_deg: float | None = None
  """Optional closed-loop target heading in degrees (e.g. 0.0 for +X); enables heading_command P-control for wz."""
  heading_kp: float = 1.0
  """Proportional gain for closed-loop heading control when --heading-deg is set."""
  start_mode: Literal["default", "standing", "recovery"] = "default"
  """Reset pose mode: default (task play cfg), standing (upright facing +X), or recovery (fallen)."""


def _apply_play_overrides(env_cfg, cfg: PlayConfig) -> None:
  if cfg.straight_hold:
    from supermimic.adapters.straight_command import StraightCommandCfg
    twist = env_cfg.commands.get("twist")
    if cfg.command is None or cfg.heading_deg is not None or not isinstance(twist, UniformVelocityCommandCfg):
      raise ValueError("--straight-hold requires a fixed twist --command without --heading-deg")
    env_cfg.commands["twist"] = StraightCommandCfg(**vars(twist))

  if cfg.terrain != "all":
    terrain = env_cfg.scene.terrain
    tg = terrain.terrain_generator if terrain is not None else None
    if tg is None or not tg.sub_terrains:
      raise ValueError(f"--terrain={cfg.terrain} requires a Rough task with a terrain_generator")
    wanted = _TERRAIN_PRESETS[cfg.terrain]
    selected = {}
    for name in wanted:
      if name in tg.sub_terrains:
        sub = replace(tg.sub_terrains[name], proportion=1.0 / len(wanted))
        if hasattr(sub, "platform_width") and sub.platform_width > 2.0:
          sub = replace(sub, platform_width=2.0)
        if hasattr(sub, "border_width") and sub.border_width > 0.25:
          sub = replace(sub, border_width=0.25)
        selected[name] = sub
    if not selected:
      raise ValueError(
        f"Terrain preset {cfg.terrain!r} ({wanted}) not found in sub_terrains={list(tg.sub_terrains)}"
      )
    tg.sub_terrains = selected
    print(f"[INFO]: Filtered terrain to {cfg.terrain}: {list(selected)}", flush=True)

  if cfg.difficulty is not None:
    if not (0.0 <= cfg.difficulty <= 1.0):
      raise ValueError(f"--difficulty must be in [0.0, 1.0], got {cfg.difficulty}")
    terrain = env_cfg.scene.terrain
    tg = terrain.terrain_generator if terrain is not None else None
    if tg is not None:
      tg.difficulty_range = (cfg.difficulty, cfg.difficulty)
      print(f"[INFO]: Fixed terrain difficulty = {cfg.difficulty:.2f}", flush=True)

  if (cfg.command is not None or cfg.heading_deg is not None) and "twist" in env_cfg.commands:
    twist = env_cfg.commands["twist"]
    if isinstance(twist, UniformVelocityCommandCfg):
      if cfg.command is not None:
        if isinstance(cfg.command, str):
          raw = cfg.command.strip("()[] ").replace(",", " ").split()
          if len(raw) != 3:
            raise ValueError(f"--command expects 3 numbers 'vx,vy,wz', got {cfg.command!r}")
          vx, vy, wz = (float(x) for x in raw)
        else:
          vx, vy, wz = (float(x) for x in cfg.command)
        if cfg.straight_hold and (abs(vx) <= .1 or abs(vy) >= 1e-5 or abs(wz) >= 1e-5):
          raise ValueError("--straight-hold expects a straight command such as 1,0,0")
        twist.resampling_time_range = (1e9, 1e9)
        twist.rel_standing_envs = 0.0
        twist.ranges.lin_vel_x = (vx, vx)
        twist.ranges.lin_vel_y = (vy, vy)
        if cfg.heading_deg is None:
          twist.rel_heading_envs = 0.0
          twist.heading_command = False
          twist.ranges.heading = None
          twist.ranges.ang_vel_z = (wz, wz)
          print(f"[INFO]: Fixed velocity command = ({vx:+.2f}, {vy:+.2f}, {wz:+.2f})", flush=True)
        else:
          print(f"[INFO]: Fixed linear velocity = ({vx:+.2f}, {vy:+.2f}) with closed-loop heading", flush=True)
      if cfg.heading_deg is not None:
        heading_rad = math.radians(cfg.heading_deg)
        twist.resampling_time_range = (1e9, 1e9)
        twist.rel_standing_envs = 0.0
        twist.heading_command = True
        twist.rel_heading_envs = 1.0
        twist.heading_control_stiffness = float(cfg.heading_kp)
        twist.ranges.heading = (heading_rad, heading_rad)
        if twist.ranges.ang_vel_z[0] >= 0.0 or twist.ranges.ang_vel_z[1] <= 0.0:
          twist.ranges.ang_vel_z = (-1.0, 1.0)
        print(
          f"[INFO]: Closed-loop heading locked to {cfg.heading_deg:+.1f} deg "
          f"(kp={cfg.heading_kp:.2f}, wz_clip={twist.ranges.ang_vel_z})",
          flush=True,
        )

  if cfg.start_mode == "standing":
    if "init_motion_loader" in env_cfg.events:
      env_cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.0
    if "reset_from_motion" in env_cfg.events:
      env_cfg.events.pop("reset_from_motion")
      env_cfg.events["reset_base"] = EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}},
      )
      env_cfg.events["reset_joints"] = EventTermCfg(
        func=envs_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
      )
    print("[INFO]: Start mode = standing (upright at tile center facing +X)", flush=True)
  elif cfg.start_mode == "recovery":
    if "init_motion_loader" in env_cfg.events:
      env_cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0
    print("[INFO]: Start mode = recovery (fallen pose reset)", flush=True)


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  _apply_play_overrides(env_cfg, cfg)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    if cfg.checkpoint_file is None:
      raise ValueError("Provide --checkpoint-file pointing to a WMRL checkpoint")
    resume_path = Path(cfg.checkpoint_file)
    if not resume_path.is_file():
      raise FileNotFoundError(resume_path)
    saved = torch.load(resume_path, map_location="cpu", weights_only=False)
    saved_task = saved.get("config", {}).get("task_id", "Unitree-G1-AMP-Flat")
    if saved_task != task_id:
      raise ValueError(f"Checkpoint belongs to {saved_task}, requested {task_id}")
    del saved
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if env_cfg.sim.nconmax is not None and env_cfg.scene.num_envs <= 16:
    env_cfg.sim.nconmax = max(env_cfg.sim.nconmax, 256)
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    from supermimic.core.policy import load_policy
    actor_critic, normalizer = load_policy(resume_path, device)
    torch.set_float32_matmul_precision("highest")

    def policy(obs):
      if hasattr(obs, "keys"):
        obs = obs["actor" if "actor" in obs.keys() else "policy"]
      return actor_critic.act_inference(normalizer(obs))

    print(f"[INFO]: WMRL preview: {resume_path}", flush=True)

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse playback options.

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  t800_amp_flat_env_cfg,
  t800_amp_rough_env_cfg,
)
from .rl_cfg import t800_wmrl_runner_cfg

register_mjlab_task(
  task_id="EngineAI-T800-AMP-Rough",
  env_cfg=t800_amp_rough_env_cfg(),
  play_env_cfg=t800_amp_rough_env_cfg(play=True),
  rl_cfg=t800_wmrl_runner_cfg(),
)

register_mjlab_task(
  task_id="EngineAI-T800-AMP-Flat",
  env_cfg=t800_amp_flat_env_cfg(),
  play_env_cfg=t800_amp_flat_env_cfg(play=True),
  rl_cfg=t800_wmrl_runner_cfg(),
)

"""SuperMimic configuration for EngineAI T800 AMP locomotion."""

import os
from typing import List

from src.tasks.amp_loco.config.g1.rl_cfg import SuperMimicAmpRunnerCfg


_MOTION_DATA_DIR = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
  "src", "assets", "motions", "t800", "amp",
)


def t800_wmrl_runner_cfg() -> SuperMimicAmpRunnerCfg:
  """Create RL runner configuration for EngineAI T800 (25-DoF) AMP locomotion task."""
  return SuperMimicAmpRunnerCfg(
    experiment_name="t800_amp_locomotion",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=100001,
    amp_reward_coef=0.1,
    amp_motion_files=os.path.normpath(_MOTION_DATA_DIR),
    amp_num_preload_transitions=200000,
    amp_task_reward_lerp=0.75,
    amp_discr_hidden_dims=[1024, 512, 256],
    min_normalized_std=[0.05] * 25,
    amp_body_names=(
      "LINK_BASE",
      "LINK_HIP_ROLL_L",
      "LINK_KNEE_PITCH_L",
      "LINK_ANKLE_ROLL_L",
      "LINK_HIP_ROLL_R",
      "LINK_KNEE_PITCH_R",
      "LINK_ANKLE_ROLL_R",
      "LINK_SHOULDER_ROLL_L",
      "LINK_ELBOW_PITCH_L",
      "LINK_WRIST_END_L",
      "LINK_SHOULDER_ROLL_R",
      "LINK_ELBOW_PITCH_R",
      "LINK_WRIST_END_R",
    ),
    amp_anchor_name="LINK_WAIST_YAW",
  )

"""EngineAI T800 (25-DoF) constants."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH

##
# MJCF and assets.
##

T800_XML: Path = (
  SRC_PATH / "assets" / "robots" / "t800" / "xmls" / "t800.xml"
)
assert T800_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, T800_XML.parent / "assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(T800_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config (aligned with EngineAI T800 motor specs).
##

ARMATURE_Q300H_L = 0.2427264
ARMATURE_Q300H = 0.14110848
ARMATURE_Q200H = 0.0448737
ARMATURE_Q50H = 0.0354625
ARMATURE_Q25H = 0.00671625

EFFORT_LIMIT_Q300H_L = 415.0
EFFORT_LIMIT_Q300H = 370.0
EFFORT_LIMIT_Q200H = 222.0
EFFORT_LIMIT_Q50H = 160.0
EFFORT_LIMIT_Q25H = 52.0

STIFFNESS_Q300H_L = 180.0
STIFFNESS_Q300H = 100.0
STIFFNESS_Q200H = 100.0
STIFFNESS_Q50H_ANKLE = 40.0
STIFFNESS_ARM_PITCH = 60.0
STIFFNESS_ARM_ROLL_YAW = 50.0
STIFFNESS_ELBOW_YAW = 50.0
STIFFNESS_HEAD = 100.0

DAMPING_Q300H_L = 5.0
DAMPING_Q300H = 3.0
DAMPING_HIP_YAW = 3.0
DAMPING_TORSO_YAW = 5.0
DAMPING_Q50H = 1.6
DAMPING_Q25H = 1.0
DAMPING_HEAD = 1.0

T800_ACTUATOR_Q300H_L = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_PITCH.*", ".*_KNEE_PITCH.*"),
  stiffness=STIFFNESS_Q300H_L,
  damping=DAMPING_Q300H_L,
  effort_limit=EFFORT_LIMIT_Q300H_L,
  armature=ARMATURE_Q300H_L,
  frictionloss=0.1,
)
T800_ACTUATOR_Q300H = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_ROLL.*",),
  stiffness=STIFFNESS_Q300H,
  damping=DAMPING_Q300H,
  effort_limit=EFFORT_LIMIT_Q300H,
  armature=ARMATURE_Q300H,
  frictionloss=0.1,
)
T800_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_YAW.*",),
  stiffness=STIFFNESS_Q200H,
  damping=DAMPING_HIP_YAW,
  effort_limit=EFFORT_LIMIT_Q200H,
  armature=ARMATURE_Q200H,
  frictionloss=0.05,
)
T800_ACTUATOR_TORSO = BuiltinPositionActuatorCfg(
  target_names_expr=("J12_TORSO_YAW",),
  stiffness=STIFFNESS_Q200H,
  damping=DAMPING_TORSO_YAW,
  effort_limit=EFFORT_LIMIT_Q200H,
  armature=ARMATURE_Q200H,
  frictionloss=0.05,
)
T800_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ANKLE_PITCH.*", ".*_ANKLE_ROLL.*"),
  stiffness=STIFFNESS_Q50H_ANKLE,
  damping=DAMPING_Q50H,
  effort_limit=EFFORT_LIMIT_Q50H,
  armature=ARMATURE_Q50H,
  frictionloss=0.12,
)
T800_ACTUATOR_ARM_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_SHOULDER_PITCH.*", ".*_ELBOW_PITCH.*"),
  stiffness=STIFFNESS_ARM_PITCH,
  damping=DAMPING_Q50H,
  effort_limit=EFFORT_LIMIT_Q50H,
  armature=ARMATURE_Q50H,
  frictionloss=0.08,
)
T800_ACTUATOR_ARM_ROLL_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_SHOULDER_ROLL.*", ".*_SHOULDER_YAW.*"),
  stiffness=STIFFNESS_ARM_ROLL_YAW,
  damping=DAMPING_Q50H,
  effort_limit=EFFORT_LIMIT_Q50H,
  armature=ARMATURE_Q50H,
  frictionloss=0.08,
)
T800_ACTUATOR_ELBOW_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ELBOW_YAW.*",),
  stiffness=STIFFNESS_ELBOW_YAW,
  damping=DAMPING_Q25H,
  effort_limit=EFFORT_LIMIT_Q25H,
  armature=ARMATURE_Q25H,
  frictionloss=0.05,
)
T800_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HEAD_PITCH", ".*_HEAD_YAW"),
  stiffness=STIFFNESS_HEAD,
  damping=DAMPING_HEAD,
  effort_limit=EFFORT_LIMIT_Q25H,
  armature=ARMATURE_Q25H,
  frictionloss=0.05,
)

##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.015),
  joint_pos={
    ".*_HIP_PITCH.*": -0.06,
    ".*_KNEE_PITCH.*": 0.12,
    ".*_ANKLE_PITCH.*": -0.06,
    "J14_SHOULDER_ROLL_L": 0.15,
    "J19_SHOULDER_ROLL_R": -0.15,
    ".*_ELBOW_PITCH.*": -0.25,
  },
  joint_vel={".*": 0.0},
)

KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.971),
  joint_pos={
    ".*_HIP_PITCH.*": -0.312,
    ".*_KNEE_PITCH.*": 0.669,
    ".*_ANKLE_PITCH.*": -0.363,
    ".*_SHOULDER_PITCH.*": 0.2,
    "J14_SHOULDER_ROLL_L": 0.2,
    "J19_SHOULDER_ROLL_R": -0.2,
    ".*_ELBOW_PITCH.*": -0.6,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

T800_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    T800_ACTUATOR_Q300H_L,
    T800_ACTUATOR_Q300H,
    T800_ACTUATOR_HIP_YAW,
    T800_ACTUATOR_TORSO,
    T800_ACTUATOR_ANKLE,
    T800_ACTUATOR_ARM_PITCH,
    T800_ACTUATOR_ARM_ROLL_YAW,
    T800_ACTUATOR_ELBOW_YAW,
    T800_ACTUATOR_HEAD,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_t800_robot_cfg() -> EntityCfg:
  """Get a fresh EngineAI T800 (25-DoF, no dexterous hands) configuration instance."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=T800_ARTICULATION,
  )


# Leg action scales follow EngineAI T800 locomotion defaults, upper-body scales
# are widened for 85 kg fall-recovery push-ups, and head joints remain locked.
T800_ACTION_SCALE: dict[str, float] = {
  ".*_HIP_PITCH.*": 0.5,
  ".*_HIP_ROLL.*": 0.2,
  ".*_HIP_YAW.*": 0.2,
  ".*_KNEE_PITCH.*": 0.5,
  ".*_ANKLE_PITCH.*": 0.5,
  ".*_ANKLE_ROLL.*": 0.2,
  "J12_TORSO_YAW": 0.25,
  ".*_SHOULDER_PITCH.*": 0.5,
  ".*_SHOULDER_ROLL.*": 0.5,
  ".*_SHOULDER_YAW.*": 0.25,
  ".*_ELBOW_PITCH.*": 0.5,
  ".*_ELBOW_YAW.*": 0.25,
  ".*_HEAD_PITCH": 0.0,
  ".*_HEAD_YAW": 0.0,
}

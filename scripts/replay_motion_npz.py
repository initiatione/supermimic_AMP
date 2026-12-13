#!/usr/bin/env python3
"""Replay and verify a supermimic_AMP motion NPZ (50 Hz) in MuJoCo viewer."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from src.assets.robots.t800.t800_constants import get_spec as get_t800_spec
from src.assets.robots.t800_pro.t800_pro_constants import get_spec as get_t800_pro_spec
from src.assets.robots.unitree_g1.g1_constants import get_spec as get_g1_spec


def build_model(robot: str) -> mujoco.MjModel:
    if robot == "t800":
        spec = get_t800_spec()
    elif robot == "t800_pro":
        spec = get_t800_pro_spec()
    else:
        spec = get_g1_spec()
    world = spec.worldbody
    world.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 5],
        dir=[0.3, 0.3, -1],
        castshadow=False,
    )
    world.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.75, 0.75, 0.7, 1.0],
        contype=0,
        conaffinity=0,
    )
    return spec.compile()


def verify_fk(model: mujoco.MjModel, data: mujoco.MjData, z: dict[str, np.ndarray]) -> float:
    max_err = 0.0
    step = max(1, len(z["joint_pos"]) // 20)
    for t in range(0, len(z["joint_pos"]), step):
        data.qpos[:3] = z["body_pos_w"][t, 0]
        data.qpos[3:7] = z["body_quat_w"][t, 0]
        data.qpos[7:] = z["joint_pos"][t]
        mujoco.mj_forward(model, data)
        err = float(np.max(np.abs(data.xpos[1:] - z["body_pos_w"][t])))
        max_err = max(max_err, err)
    return max_err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("npz", type=Path, help="Path to motion .npz file")
    ap.add_argument("--robot", choices=["t800", "t800_pro", "g1"], default="t800")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    ap.add_argument("--check-only", action="store_true", help="Verify FK match without opening GUI")
    args = ap.parse_args()

    z = dict(np.load(args.npz))
    model = build_model(args.robot)
    data = mujoco.MjData(model)

    expected_dof = model.nv - 6
    expected_bodies = model.nbody - 1
    if z["joint_pos"].shape[1] != expected_dof or z["body_pos_w"].shape[1] != expected_bodies:
        raise SystemExit(
            f"Shape mismatch: npz has dofs={z['joint_pos'].shape[1]}, bodies={z['body_pos_w'].shape[1]}, "
            f"expected dofs={expected_dof}, bodies={expected_bodies}"
        )

    max_err = verify_fk(model, data, z)
    fps = float(z["fps"].item()) if np.ndim(z["fps"]) else float(z["fps"])
    print(f"Loaded {args.npz.name}: frames={len(z['joint_pos'])}, fps={fps}, max_fk_pos_err={max_err:.6e} m")
    if args.check_only:
        return

    from mujoco import viewer as mj_viewer

    dt = 1.0 / (fps * max(args.speed, 1e-6))
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for t in range(len(z["joint_pos"])):
                t0 = time.perf_counter()
                with viewer.lock():
                    data.qpos[:3] = z["body_pos_w"][t, 0]
                    data.qpos[3:7] = z["body_quat_w"][t, 0]
                    data.qpos[7:] = z["joint_pos"][t]
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
                if not viewer.is_running():
                    break


if __name__ == "__main__":
    main()

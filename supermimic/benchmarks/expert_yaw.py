"""Audit T800 locomotion clips using the AMP sampler's equal per-clip weighting."""
from pathlib import Path

import mujoco
import numpy as np


def audit():
    assets = Path(__file__).resolve().parents[2] / "src/assets"
    model = mujoco.MjModel.from_xml_path(str(assets / "robots/t800/xmls/t800.xml"))
    # Motion arrays omit MuJoCo's world body.
    waist = model.body("LINK_WAIST_YAW").id - 1
    rows = []
    print("clip,seconds,base_delta_deg,waist_delta_deg,waist_mean_deg_s")
    for path in sorted((assets / "motions/t800/amp/WalkandRun").glob("*.npz")):
        with np.load(path) as data:
            q = data["body_quat_w"]
            assert q.shape[1] == model.nbody - 1
            w, x, y, z = q[:, [0, waist]].astype(float).transpose(2, 0, 1)
            yaw = np.unwrap(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)), axis=0)
            seconds = (len(q) - 1) / data["fps"].item()
        delta = np.degrees(yaw[-1] - yaw[0])
        rows.append((path.stem, delta / seconds))
        print(f"{path.stem},{seconds:.2f},{delta[0]:.2f},{delta[1]:.2f},{delta[1]/seconds:.2f}")
    groups = {"all": ("",), "forward": ("forward",), "backward": ("backward",),
              "sideway": ("sideway",), "arc": ("arc",), "turn": ("turn", "rotate")}
    for label, tokens in groups.items():
        speeds = np.array([r for name, r in rows if any(s in name for s in tokens)])
        base = speeds[:, 0]
        print(label, "base net left/right", int((base > 0).sum()), int((base < 0).sum()))
        print(label, "clips", len(speeds), "mean base/waist deg/s", speeds.mean(0).round(2),
              "mean absolute", np.abs(speeds).mean(0).round(2))


if __name__ == "__main__":
    audit()

"""Standalone MuJoCo sim2sim with velocity/heading arrows and optional SuperMimic world-model trajectory."""
import argparse
import gc
import itertools
import json
import subprocess
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from types import SimpleNamespace


CMD_ARROW_COLOR = np.array([0.15, 0.90, 0.25, 0.90], dtype=np.float32)
VEL_ARROW_COLOR = np.array([0.15, 0.75, 1.00, 0.90], dtype=np.float32)
IMAGINED_GHOST_COLOR = (1.0, 0.55, 0.1, 0.45)
IMAGINED_LINE_COLOR = np.array([1.0, 0.55, 0.1, 0.85], dtype=np.float32)


def _add_arrow(scene, start, end, color, width=0.015):
    if scene.ngeom >= scene.maxgeom:
        return
    if float(np.linalg.norm(end - start)) < 1e-3:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _add_line(scene, start, end, color, width=2.5):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _add_ghost(model, data, option, perturb, scene, color):
    start = scene.ngeom
    mujoco.mjv_addGeoms(
        model, data, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene
    )
    for index in range(start, scene.ngeom):
        geom = scene.geoms[index]
        geom.rgba[:] = color
        geom.matid = -1
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR


def _quat_to_mat_wxyz(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def render_velocity_overlays(scene, sim):
    if sim.head is not None:
        anchor = sim.data.xpos[sim.head].astype(np.float64) + np.array([0.0, 0.0, 0.22])
    else:
        anchor = sim.data.xpos[sim.torso].astype(np.float64) + np.array([0.0, 0.0, 0.65])
    rot = sim.data.xmat[sim.torso].reshape(3, 3)
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])

    # Command velocity arrow (green) above head
    cmd_w = float(sim.command[0]) * fwd + float(sim.command[1]) * left
    cmd_start = anchor + np.array([0.0, 0.0, 0.06])
    _add_arrow(scene, cmd_start, cmd_start + 0.6 * cmd_w, CMD_ARROW_COLOR, width=0.016)

    # Actual world XY velocity arrow (cyan) above head
    vel_w = np.array([float(sim.data.qvel[0]), float(sim.data.qvel[1]), 0.0])
    _add_arrow(scene, anchor, anchor + 0.6 * vel_w, VEL_ARROW_COLOR, width=0.014)


class ImaginedRollout:
    """Roll out SuperMimic's learned world model from the current MuJoCo state."""

    def __init__(self, checkpoint, sim, horizon=24, ghost_simple=False):
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        import torch
        from supermimic.core.policy import load_policy
        from supermimic.core.world_model import WorldModel
        from supermimic.core.rotations import quat_to_mat

        self.torch = torch
        self.quat_to_mat = quat_to_mat
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        arch = saved['architecture']
        self.wm = WorldModel(**arch).to(self.device).eval()
        self.wm.load_state_dict(saved['world_model'])
        actor, normalizer = load_policy(checkpoint, self.device)
        self.actor = actor.actor.eval()
        self.normalizer = normalizer.eval()
        cdim = int(arch['context_dim'])
        if cdim > 0:
            self.context = self.wm.input_mean[-cdim:].detach().clone().unsqueeze(0).to(self.device)
        else:
            self.context = torch.zeros(1, 0, dtype=torch.float32, device=self.device)
        self.default_q = torch.as_tensor(sim.default_q, dtype=torch.float32, device=self.device)
        self.down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        self.horizon = int(horizon)
        self.pred_data = mujoco.MjData(sim.model)
        self.option = mujoco.MjvOption()
        if ghost_simple and np.any(sim.model.geom_group == 3):
            self.option.geomgroup[2] = 0
            self.option.geomgroup[3] = 1
        self.perturb = mujoco.MjvPerturb()
        self.path = None
        self.ready = False
        self._j = len(sim.names)
        self._obs_dim = sim.obs_dim
        self._graph = None
        self._state_in = torch.zeros(1, 13 + 2 * self._j, dtype=torch.float32, device=self.device)
        self._hist_in = torch.zeros(1, 4, self._obs_dim // 4, dtype=torch.float32, device=self.device)
        self._cmd_in = torch.zeros(1, 3, dtype=torch.float32, device=self.device)
        self._path_out = None
        self._last_out = None
        if self.device.type == 'cuda':
            self._capture_graph()

    def _rollout_tensor(self, state, hist, cmd):
        torch = self.torch
        j = self._j
        path = [state[:, :3]]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            for _ in range(self.horizon):
                obs = self.normalizer(hist.reshape(1, self._obs_dim))
                action = self.actor(obs).float()
                ns, _ = self.wm(state, action, self.context)
                path.append(ns[:, :3])
                r_next = self.quat_to_mat(ns[:, 3:7])[0]
                ang_b = r_next.T @ ns[0, 10:13]
                grav_b = r_next.T @ self.down
                q_next = ns[0, 13:13 + j]
                qd_next = ns[0, 13 + j:]
                frame = torch.cat((
                    ang_b, grav_b, cmd[0], q_next - self.default_q, qd_next, action[0]
                ))[None, None, :]
                hist = torch.cat((hist[:, 1:], frame), dim=1)
                state = ns
        return torch.cat(path, dim=0), state[0]

    def _capture_graph(self):
        torch = self.torch
        self._state_in[0, 3] = 1.0
        with torch.inference_mode():
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._rollout_tensor(self._state_in, self._hist_in, self._cmd_in)
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._path_out, self._last_out = self._rollout_tensor(
                    self._state_in, self._hist_in, self._cmd_in
                )

    def snapshot(self, sim):
        if sim.history is None:
            return None
        rot = sim.data.xmat[sim.pelvis].reshape(3, 3)
        ang_vel_w = rot @ sim.data.qvel[3:6]
        state_np = np.concatenate((
            sim.data.qpos[0:3],
            sim.data.qpos[3:7],
            sim.data.qvel[0:3],
            ang_vel_w,
            sim.data.qpos[sim.qadr],
            sim.data.qvel[sim.vadr],
        )).astype(np.float32)
        # The preview starts with the command actually seen by the policy.
        return state_np, sim.history.copy(), sim.history[-1, 6:9].copy(), sim.data.qpos.copy()

    def update_from_snapshot(self, snap, sim):
        if snap is None:
            return
        torch = self.torch
        state_np, hist_np, cmd_np, base_qpos = snap
        with torch.inference_mode():
            self._state_in.copy_(torch.from_numpy(state_np[None]))
            self._hist_in.copy_(torch.from_numpy(hist_np[None]))
            self._cmd_in.copy_(torch.from_numpy(cmd_np[None]))
            if self._graph is not None:
                self._graph.replay()
                path_t, last_t = self._path_out, self._last_out
            else:
                path_t, last_t = self._rollout_tensor(self._state_in, self._hist_in, self._cmd_in)
            path_np = path_t.cpu().numpy()
            last = last_t.cpu().numpy()
        self.pred_data.qpos[:] = base_qpos
        self.pred_data.qpos[0:3] = last[0:3]
        self.pred_data.qpos[3:7] = last[3:7]
        self.pred_data.qpos[sim.qadr] = last[13:13 + self._j]
        mujoco.mj_kinematics(sim.model, self.pred_data)
        self.path = np.asarray(path_np, dtype=np.float64)
        self.ready = True

    def update(self, sim):
        self.update_from_snapshot(self.snapshot(sim), sim)

    def render(self, scene, model):
        if not self.ready or self.path is None:
            return
        _add_ghost(model, self.pred_data, self.option, self.perturb, scene, IMAGINED_GHOST_COLOR)
        for start, end in pairwise(self.path):
            _add_line(scene, start, end, IMAGINED_LINE_COLOR)

    def close(self):
        # Release CUDA Graph & device tensors before GLFW atexit teardown to avoid shutdown segfaults.
        self._graph = None
        self._path_out = None
        self._last_out = None
        self._state_in = None
        self._hist_in = None
        self._cmd_in = None
        self.wm = None
        self.actor = None
        self.normalizer = None
        self.context = None
        self.default_q = None
        self.down = None
        gc.collect()
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()



class Simulator:
    def __init__(self, policy, command, reflect=False, straight_hold=False):
        policy = Path(policy).resolve()
        metadata = json.loads(policy.with_suffix('.json').read_text())
        if metadata['schema_version'] != 1:
            raise ValueError('Unsupported deployment schema')
        with (policy.parent / metadata['scene']).open('rb') as scene_file:
            spec = mujoco.MjSpec.from_zip(scene_file)
        if not spec.worldbody.lights:
            spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                     pos=[0, 0, 4], dir=[0.2, 0.2, -1], castshadow=True)
        floor_geom = next((g for g in spec.worldbody.geoms if g.name == 'floor'), None)
        if floor_geom is not None and not floor_geom.material:
            spec.add_texture(name='ground_checker', type=mujoco.mjtTexture.mjTEXTURE_2D,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                             rgb1=[0.28, 0.33, 0.38], rgb2=[0.18, 0.22, 0.26], width=512, height=512)
            spec.add_material(name='ground_mat', textures=['', 'ground_checker'],
                              texrepeat=[1, 1], texuniform=True, reflectance=0.1 if reflect else 0.0)
            floor_geom.material = 'ground_mat'
            floor_geom.rgba = [1.0, 1.0, 1.0, 1.0]
        self.model = spec.compile()
        for name, value in metadata['physics_options'].items():
            setattr(self.model.opt, name, value)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.decimation = metadata['decimation']
        self.dt = self.model.opt.timestep * self.decimation
        self.names = metadata['joint_names']
        self.joints = np.array([self.model.joint(name).id for name in self.names])
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.vadr = self.model.jnt_dofadr[self.joints]
        self.default_q = np.array(metadata['default_q'])
        self.scale = np.array(metadata['action_scale'])
        self.actuator_ids = np.array([next(i for i in range(self.model.nu)
                                          if self.model.actuator_trnid[i, 0] == j) for j in self.joints])
        self.motor_cfg = [SimpleNamespace(**a) for a in metadata['motors']]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy), sess_options=options,
                                           providers=['CPUExecutionProvider'])
        in_shape = self.session.get_inputs()[0].shape
        out_shape = self.session.get_outputs()[0].shape
        self.obs_dim = int(in_shape[1])
        self.action_dim = int(out_shape[1])
        if self.obs_dim != 4 * (9 + 3 * len(self.names)) or self.action_dim != len(self.names):
            raise ValueError(f'Unexpected ONNX shape {in_shape} -> {out_shape} for {len(self.names)} joints')
        self.command = np.asarray(command, dtype=np.float32)
        self.hold = None
        self.last_control_time = None
        if straight_hold:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from supermimic.straight import StraightHold
            self.hold = StraightHold(np)
        self.previous_action = np.zeros(self.action_dim, dtype=np.float32)
        self.history = None
        self.pelvis = self.model.body(metadata.get('pelvis_body', 'pelvis')).id
        self.torso = self.model.body(metadata.get('torso_body', 'torso_link')).id
        head_ids = [i for i in range(self.model.nbody) if 'head' in (self.model.body(i).name or '').lower()]
        self.head = head_ids[-1] if head_ids else None
        mujoco.mj_forward(self.model, self.data)

    def observation(self):
        rotation = self.data.xmat[self.pelvis].reshape(3, 3)
        command = self.command
        if self.hold is not None:
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            reset = self.last_control_time is not None and self.data.time < self.last_control_time
            command = self.hold(command, self.data.xpos[self.pelvis, :2], yaw, reset=reset)
            self.last_control_time = self.data.time
        frame = np.concatenate((self.data.sensor('imu_ang_vel').data,
                                rotation.T @ np.array([0., 0., -1.]), command,
                                self.data.qpos[self.qadr] - self.default_q,
                                self.data.qvel[self.vadr], self.previous_action)).astype(np.float32)
        if self.history is None:
            self.history = np.repeat(frame[None], 4, axis=0)
        else:
            self.history = np.concatenate((self.history[1:], frame[None]), axis=0)
        return self.history.reshape(1, self.obs_dim)

    def control(self, action):
        """Match UnitreeActuator / BuiltinPositionActuator compute."""
        q, dq = self.data.qpos[self.qadr], self.data.qvel[self.vadr]
        target = self.default_q + self.scale * action
        for k, a in enumerate(self.motor_cfg):
            effort = a.stiffness * (target[k] - q[k]) - a.damping * dq[k]
            if a.Y1 is not None:
                limit = a.Y1 if dq[k] * effort > 0 else (a.Y1 if a.Y2 is None else a.Y2)
                if a.effort_limit is not None:
                    limit = min(limit, a.effort_limit)
                if abs(dq[k]) >= a.X1:
                    limit *= max(0., 1 - (abs(dq[k]) - a.X1) / max(a.X2 - a.X1, 1e-6))
                effort = np.clip(effort, -limit, limit)
                effort -= a.Fs * np.tanh(dq[k] / a.Va) + a.Fd * dq[k]
            elif a.effort_limit is not None:
                effort = np.clip(effort, -a.effort_limit, a.effort_limit)
            self.data.ctrl[self.actuator_ids[k]] = q[k] + (effort + a.damping * dq[k]) / max(a.stiffness, 1e-6)

    def step(self):
        obs = self.observation()
        action = self.session.run(['action'], {'observation': obs})[0][0]
        if not np.isfinite(action).all():
            raise FloatingPointError('Non-finite policy action')
        for _ in range(self.decimation):
            self.control(action)
            mujoco.mj_step(self.model, self.data)
        # Refresh derived positions and sensors at the integrated state.
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all():
            raise FloatingPointError('Non-finite simulation state')
        self.previous_action = action.copy()
        return action


class OffscreenVideoWriter:
    """Headless MuJoCo Renderer -> H.264 MP4 pipe."""

    def __init__(self, model, path: Path, fps: float, width: int = 1280, height: int = 720):
        path.parent.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
        self.renderer = mujoco.Renderer(model, height=int(height), width=int(width))
        self.cam = mujoco.MjvCamera()
        self.cam.distance = 3.0
        self.cam.azimuth = 135.0
        self.cam.elevation = -15.0
        self.path = path
        self.encoder = subprocess.Popen(
            [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', f'{width}x{height}', '-r', f'{fps:.6g}',
                '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, sim, *, show_arrows=True, imagined=None, show_imagined=False,
              imagined_qpos=None, imagined_path=None, ghost_simple=False):
        self.renderer.update_scene(sim.data, camera=self.cam)
        if show_arrows:
            render_velocity_overlays(self.renderer.scene, sim)
        if show_imagined:
            if imagined is not None:
                imagined.render(self.renderer.scene, sim.model)
            elif imagined_qpos is not None and imagined_path is not None:
                pred_data = getattr(self, '_pred_data', None)
                if pred_data is None:
                    self._pred_data = mujoco.MjData(sim.model)
                    self._opt = mujoco.MjvOption()
                    if ghost_simple and np.any(sim.model.geom_group == 3):
                        self._opt.geomgroup[2] = 0
                        self._opt.geomgroup[3] = 1
                    self._pert = mujoco.MjvPerturb()
                    pred_data = self._pred_data
                pred_data.qpos[:] = imagined_qpos
                mujoco.mj_kinematics(sim.model, pred_data)
                _add_ghost(sim.model, pred_data, self._opt, self._pert, self.renderer.scene, IMAGINED_GHOST_COLOR)
                for start, end in pairwise(imagined_path):
                    _add_line(self.renderer.scene, start, end, IMAGINED_LINE_COLOR)
        self.encoder.stdin.write(self.renderer.render().tobytes())

    def close(self):
        try:
            if self.encoder.stdin is not None:
                self.encoder.stdin.close()
        finally:
            status = self.encoder.wait()
            self.renderer.close()
        if status:
            raise RuntimeError(f'ffmpeg exited with status {status}')


def _render_trace_file(policy: Path, trace_path: Path, video_path: Path, width: int, height: int,
                       reflect: bool, ghost_simple: bool):
    sim = Simulator(policy, [0.0, 0.0, 0.0], reflect=reflect)
    data = np.load(trace_path)
    qpos = data['qpos']
    qvel02 = data['qvel02']
    cmd = data['cmd']
    cam = data['cam']
    show_arrows = data['show_arrows']
    show_imagined = data['show_imagined']
    has_imag = bool(data['has_imagined'][0])
    imag_qpos = data['imag_qpos'] if has_imag else None
    imag_path = data['imag_path'] if has_imag else None

    writer = OffscreenVideoWriter(sim.model, video_path, fps=1.0 / sim.dt, width=width, height=height)
    try:
        for i in range(len(qpos)):
            sim.data.qpos[:] = qpos[i]
            sim.data.qvel[:2] = qvel02[i]
            sim.command[:] = cmd[i]
            mujoco.mj_kinematics(sim.model, sim.data)
            writer.cam.lookat[:] = cam[i, :3]
            writer.cam.distance = float(cam[i, 3])
            writer.cam.azimuth = float(cam[i, 4])
            writer.cam.elevation = float(cam[i, 5])
            writer.write(
                sim,
                show_arrows=bool(show_arrows[i]),
                show_imagined=bool(show_imagined[i]) and has_imag and np.isfinite(imag_qpos[i, 0]),
                imagined_qpos=imag_qpos[i] if has_imag else None,
                imagined_path=imag_path[i] if has_imag else None,
                ghost_simple=ghost_simple,
            )
    finally:
        writer.close()
    print(f'[sim2sim] Saved demo video ({len(qpos)} frames) -> {video_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['Unitree-G1-AMP-Flat', 'EngineAI-T800-AMP-Flat'])
    parser.add_argument('--policy', type=Path, required=True, help='ONNX policy with adjacent JSON and scene ZIP')
    parser.add_argument('--viewer', choices=['native', 'none'], default='native')
    parser.add_argument('--duration', type=float, default=None, help='Seconds to run (0 = until window closed; default: 0 for native, 60 for none)')
    parser.add_argument('--straight-hold', action='store_true',
                        help='Use simulated position and heading feedback during straight commands')
    parser.add_argument('--command', type=float, nargs=3, default=[0.5, 0., 0.], metavar=('VX', 'VY', 'WZ'))
    parser.add_argument('--checkpoint', type=Path, help='Optional WMRL .pt checkpoint to render imagined trajectory')
    parser.add_argument('--horizon', type=int, default=24, help='Imagined rollout horizon in policy steps')
    parser.add_argument('--ghost-simple', action='store_true', help='Use simple collision primitives for imagined ghost')
    parser.add_argument('--reflect', action='store_true', help='Enable floor planar reflection (heavier GPU render)')
    parser.add_argument('--show-ui', action='store_true', help='Show MuJoCo left/right sidebars on startup')
    parser.add_argument('--record', type=Path, help='Save MP4 demo video (works with both native and none viewers)')
    parser.add_argument('--video-size', type=int, nargs=2, default=[1280, 720], metavar=('W', 'H'))
    parser.add_argument('--render-trace', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help='Write measured rollout summary JSON')
    args = parser.parse_args()
    if args.render_trace is not None:
        _render_trace_file(
            args.policy, args.render_trace, args.record,
            args.video_size[0], args.video_size[1], args.reflect, args.ghost_simple,
        )
        return
    if args.duration is None:
        args.duration = 0.0 if args.viewer == 'native' else 60.0
    if args.duration < 0 or (args.viewer == 'none' and args.duration == 0):
        parser.error('--duration must be positive (or 0 in native viewer mode)')
    sim = Simulator(args.policy, args.command, reflect=args.reflect, straight_hold=args.straight_hold)
    measure_line = (args.viewer == 'none' and abs(args.command[0]) > .1
                    and max(abs(args.command[1]), abs(args.command[2])) < 1e-5)
    if measure_line:
        start_xy = sim.data.xpos[sim.pelvis, :2].copy()
        axis = sim.data.xmat[sim.pelvis].reshape(3, 3)[:2, 0].copy()
        axis /= np.linalg.norm(axis)
        lateral_axis = np.array([-axis[1], axis[0]])
        max_offset = 0.
    imagined = (
        ImaginedRollout(args.checkpoint, sim, horizon=args.horizon, ghost_simple=args.ghost_simple)
        if args.checkpoint else None
    )
    viewer = None
    video_writer = None
    trace_frames = [] if (args.record is not None and args.viewer == 'native') else None
    push_requested = [False]
    show_arrows = [True]
    show_imagined = [imagined is not None]
    if args.record is not None and args.viewer == 'none':
        video_writer = OffscreenVideoWriter(
            sim.model, args.record, fps=1.0 / sim.dt,
            width=args.video_size[0], height=args.video_size[1],
        )
    if args.viewer == 'native':
        from mujoco import viewer as mj_viewer

        def on_key(keycode: int) -> None:
            # Avoid letters (W/A/S/D/Q/E/P/V/M), Space, and 0-5, which MuJoCo simulate binds to rendering/groups.
            if keycode == 265:  # Up
                sim.command[0] = float(np.clip(sim.command[0] + 0.2, -1.5, 2.0))
            elif keycode == 264:  # Down
                sim.command[0] = float(np.clip(sim.command[0] - 0.2, -1.5, 2.0))
            elif keycode == 263:  # Left
                sim.command[1] = float(np.clip(sim.command[1] + 0.2, -1.0, 1.0))
            elif keycode == 262:  # Right
                sim.command[1] = float(np.clip(sim.command[1] - 0.2, -1.0, 1.0))
            elif keycode == 44:  # ','
                sim.command[2] = float(np.clip(sim.command[2] + 0.2, -1.5, 1.5))
            elif keycode == 46:  # '.'
                sim.command[2] = float(np.clip(sim.command[2] - 0.2, -1.5, 1.5))
            elif keycode in (47, 257, 335):  # '/' or Enter
                sim.command[:] = [0.0, 0.0, 0.0]
            elif keycode in (55, 298):  # '7' or F9
                sim.command[:] = [0.0, 0.0, 0.0]
            elif keycode in (56, 299):  # '8' or F10
                sim.command[:] = [0.8, 0.0, 0.0]
            elif keycode in (57, 300):  # '9' or F11
                sim.command[:] = [1.5, 0.0, 0.0]
            elif keycode in (54, 301):  # '6' or F12
                push_requested[0] = True
            elif keycode == 39:  # "'"
                show_arrows[0] = not show_arrows[0]
            elif keycode == 59 and imagined is not None:  # ';'
                show_imagined[0] = not show_imagined[0]

        viewer = mj_viewer.launch_passive(
            sim.model,
            sim.data,
            key_callback=on_key,
            show_left_ui=args.show_ui,
            show_right_ui=args.show_ui,
        )
        viewer.cam.distance = 3.
        viewer.cam.elevation = -15
        print(
            '[sim2sim] Controls (conflict-free): Arrows = vx/vy | ,/. = yaw | / or Enter = stop | '
            '[7/8/9] or [F9/F10/F11] = 0/0.8/1.5 m/s | [6] or [F12] = push | '
            "['] = arrows | [;] = imagined | Double-click + Ctrl+Right-Drag = drag | Backspace = reset",
            flush=True,
        )
    start = time.perf_counter()
    next_tick = start
    heights, errors, peaks = [], [], []
    max_steps = round(args.duration / sim.dt) if args.duration > 0 else None
    try:
        steps = range(max_steps) if max_steps is not None else itertools.count()
        for _ in steps:
            if viewer is not None and not viewer.is_running():
                break
            if viewer is not None:
                snap = None
                with viewer.lock():
                    if push_requested[0]:
                        sim.data.qvel[0] += 2.5
                        sim.data.qvel[1] += 1.5
                        push_requested[0] = False
                    sim.data.xfrc_applied[:] = 0.0
                    mujoco.mjv_applyPerturbPose(sim.model, sim.data, viewer.perturb, 0)
                    mujoco.mjv_applyPerturbForce(sim.model, sim.data, viewer.perturb)
                    action = sim.step()
                    if imagined is not None and show_imagined[0]:
                        snap = imagined.snapshot(sim)
                if snap is not None:
                    imagined.update_from_snapshot(snap, sim)
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if show_arrows[0]:
                        render_velocity_overlays(viewer.user_scn, sim)
                    if imagined is not None and show_imagined[0]:
                        imagined.render(viewer.user_scn, sim.model)
                    viewer.cam.lookat[:] = sim.data.xpos[sim.pelvis]
                    if trace_frames is not None:
                        iq = imagined.pred_data.qpos.copy() if (imagined is not None and imagined.ready) else None
                        ip = imagined.path.copy() if (imagined is not None and imagined.ready and imagined.path is not None) else None
                        trace_frames.append((
                            sim.data.qpos.copy(),
                            sim.data.qvel[:2].copy(),
                            sim.command.copy(),
                            np.array([
                                viewer.cam.lookat[0], viewer.cam.lookat[1], viewer.cam.lookat[2],
                                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation,
                            ], dtype=np.float64),
                            bool(show_arrows[0]),
                            bool(show_imagined[0]),
                            iq,
                            ip,
                        ))
                viewer.sync()
                next_tick += sim.dt
                sleep_dt = next_tick - time.perf_counter()
                if sleep_dt > 0.0:
                    time.sleep(sleep_dt)
                elif sleep_dt < -0.1:
                    next_tick = time.perf_counter()
            else:
                action = sim.step()
                if imagined is not None and show_imagined[0]:
                    imagined.update(sim)
                if video_writer is not None:
                    video_writer.cam.lookat[:] = sim.data.xpos[sim.pelvis]
                    video_writer.write(
                        sim,
                        show_arrows=show_arrows[0],
                        imagined=imagined,
                        show_imagined=show_imagined[0],
                    )
            if measure_line:
                delta = sim.data.xpos[sim.pelvis, :2] - start_xy
                max_offset = max(max_offset, abs(float(delta @ lateral_axis)))
            heights.append(float(sim.data.xpos[sim.pelvis, 2]))
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY, sim.torso, velocity, 0)
            rotation = sim.data.xmat[sim.torso].reshape(3, 3)
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            local_xy = np.array([[c, s], [-s, c]]) @ velocity[3:5]
            errors.append(float(np.sum((local_xy - sim.command[:2]) ** 2)))
            peaks.append(float(np.max(np.abs(action))))
            if viewer is not None and hasattr(viewer, 'set_texts'):
                viewer.set_texts((
                    mujoco.mjtFontScale.mjFONTSCALE_150.value,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                    'Cmd (vx,vy,wz)\nActual (vx,vy)\nPelvis Z\nControls',
                    f'{sim.command[0]:+.2f}, {sim.command[1]:+.2f}, {sim.command[2]:+.2f}\n'
                    f'{local_xy[0]:+.2f}, {local_xy[1]:+.2f}\n'
                    f'{heights[-1]:.2f} m\n'
                    "Arrows: vx/vy | ,/.: wz | /: stop | 7/8/9: 0/0.8/1.5 | 6: push | ': arrows | ;: imagined",
                ))
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
        if video_writer is not None:
            video_writer.close()
            print(f'[sim2sim] Saved demo video ({len(heights)} frames) -> {args.record}', flush=True)
        if imagined is not None:
            imagined.close()
    if trace_frames:
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as tf:
            trace_path = Path(tf.name)
        try:
            has_imag = any(f[6] is not None and f[7] is not None for f in trace_frames)
            nq = sim.model.nq
            if has_imag:
                p_len = max(len(f[7]) for f in trace_frames if f[7] is not None)
                imag_qpos = np.full((len(trace_frames), nq), np.nan, dtype=np.float64)
                imag_path = np.zeros((len(trace_frames), p_len, 3), dtype=np.float64)
                for idx, f in enumerate(trace_frames):
                    if f[6] is not None and f[7] is not None:
                        imag_qpos[idx] = f[6]
                        imag_path[idx, :len(f[7])] = f[7]
                        imag_path[idx, len(f[7]):] = f[7][-1]
            else:
                imag_qpos = np.empty((0, nq), dtype=np.float64)
                imag_path = np.empty((0, 0, 3), dtype=np.float64)
            np.savez(
                trace_path,
                qpos=np.stack([f[0] for f in trace_frames]),
                qvel02=np.stack([f[1] for f in trace_frames]),
                cmd=np.stack([f[2] for f in trace_frames]),
                cam=np.stack([f[3] for f in trace_frames]),
                show_arrows=np.array([f[4] for f in trace_frames]),
                show_imagined=np.array([f[5] for f in trace_frames]),
                has_imagined=np.array([has_imag]),
                imag_qpos=imag_qpos,
                imag_path=imag_path,
            )
            cmd = [
                sys.executable, str(Path(__file__).resolve()), args.task,
                '--policy', str(args.policy),
                '--record', str(args.record),
                '--render-trace', str(trace_path),
                '--video-size', str(args.video_size[0]), str(args.video_size[1]),
            ]
            if args.reflect:
                cmd.append('--reflect')
            if args.ghost_simple:
                cmd.append('--ghost-simple')
            print(f'[sim2sim] Rendering {len(trace_frames)} frames to {args.record} ...', flush=True)
            subprocess.run(cmd, check=True)
        finally:
            trace_path.unlink(missing_ok=True)
    result = dict(policy=str(args.policy.resolve()), command=args.command, straight_hold=args.straight_hold,
                  simulated_seconds=len(heights) * sim.dt, wall_seconds=time.perf_counter() - start,
                  min_pelvis_height=min(heights, default=None), final_pelvis_height=heights[-1] if heights else None,
                  below_05m_fraction=float(np.mean(np.array(heights) < .5)) if heights else None,
                  velocity_xy_rmse=float(np.sqrt(np.mean(errors))) if errors else None,
                  action_abs_max=max(peaks, default=None), physics='native_mujoco_cpu',
                  initialization='nominal_pose', randomization=False)
    if measure_line and heights:
        result.update(max_abs_lateral_m=max_offset, forward_m=float(delta @ axis))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

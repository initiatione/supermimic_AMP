"""Evaluate unassisted T800 tracking and recovery against fixed physical trials."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks.amp_loco.config.t800.env_cfgs import t800_amp_flat_env_cfg
from supermimic.adapters.mjlab import CaptureEnv, PhysicsCollector
from supermimic.core.policy import ROOT, load_policy
from supermimic.core.rotations import quat_apply_inverse, yaw_quat
from supermimic.evaluation.scenarios import initialize_scenarios

SPEEDS = [-1.1, -.6, -.25, .5, 1., 1.5, 2., 2.5]
COMMANDS = ([[x, 0., 0.] for x in SPEEDS] +
            [[x, .12*s, -.18*s] for x in (.5, 1., 1.5) for s in (-1, 1)] +
            [[0., .6, 0.], [0., -.6, 0.], [1., .4, .8], [1., -.4, -.8],
             [0., 0., 1.], [0., 0., -1.]])
REPEATS = 12


def score(rows, dt):
    # columns: body-frame vx,vy,wz, world y,z, vertical alignment, done
    n = len(COMMANDS) * REPEATS
    hz = round(1 / dt)
    alive = ~np.maximum.accumulate(rows[..., 6].astype(bool), axis=0)
    ok = alive[-1, :n]
    v = rows[:, :n, :3].reshape(20, hz, n, 3).mean(1)
    e = v - np.repeat(COMMANDS, REPEATS, axis=0)
    xy = np.sqrt(np.mean((e[..., :2]**2).sum(-1), axis=0))
    yaw = np.sqrt(np.mean(e[..., 2]**2, axis=0))
    straight = np.arange(n) < len(SPEEDS)*REPEATS
    drift = np.abs(rows[:, :n, 3]).max(0)
    passed = ok & (xy <= .30) & (yaw <= .30) & (~straight | (drift <= 2.))
    up = (rows[:5*hz, n:, 4] >= .8) & (rows[:5*hz, n:, 5] >= np.cos(np.pi/6)) & alive[:5*hz, n:]
    stable = np.lib.stride_tricks.sliding_window_view(up, hz, axis=0).all(-1)
    recovered = stable.any(0)
    completion = np.where(recovered, (stable.argmax(0) + hz) * dt, 5.)
    sustained = recovered & alive[-1, n:] & (rows[-hz:, n:, 4] >= .8).all(0) & (
        rows[-hz:, n:, 5] >= np.cos(np.pi/6)).all(0)
    result = dict(survival=float(ok.mean()), tracking=float(passed.mean()),
                  straight=float(passed[straight].mean()), recovery=float(recovered.mean()))
    result.update(getup_seconds_capped=float(completion.mean()),
                  recovery_held_20s=float(sustained.mean()),
                  recovery_by_3s=float((completion <= 3.).mean()))
    for name, data, mask in [('xy_rmse', xy, ok), ('yaw_rmse', yaw, ok), ('drift_m', drift, ok & straight)]:
        result[name] = float(data[mask].mean()) if mask.any() else None
    result['qualified'] = result['tracking'] >= .6 and result['survival'] >= .95 and result['recovery'] >= .5
    return result


@torch.no_grad()
def evaluate(path, seed, device):
    policy, norm = load_policy(path, device)
    policy.eval()
    norm.eval()
    commands = np.repeat(COMMANDS, REPEATS, axis=0).tolist()
    with np.load(ROOT/'src/assets/motions/t800/amp/Recovery/fallAndGetUp1_subject1.npz') as source:
        data = dict(source)
    q = data['body_quat_w'][:, 0]
    fallen = np.flatnonzero((data['body_pos_w'][:, 0, 2] < .62) |
                            (1 - 2*(q[:, 1:3]**2).sum(1) < np.cos(np.deg2rad(70))))
    frames = fallen[np.linspace(0, len(fallen)-1, 48, dtype=int)].tolist()
    cfg = t800_amp_flat_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = len(commands) + len(frames)
    cfg.episode_length_s = 22.
    cfg.events.pop('push_robot', None)
    cfg.curriculum = {}
    cfg.observations['actor'].enable_corruption = False
    env = CaptureEnv(cfg=cfg, device=device)
    try:
        env.reset(seed=seed)
        initialize_scenarios(env, data, frames, commands)
        collector = PhysicsCollector(env)
        rows = []
        for _ in range(round(20/env.step_dt)):
            tr = collector.step(policy.act_inference(norm(env.obs_buf['actor'])))
            state = tr.next_state
            local = quat_apply_inverse(yaw_quat(state.root_quat_wxyz), state.root_lin_vel_w)
            up = 1 - 2*state.root_quat_wxyz[:, 1:3].square().sum(1)
            rows.append(torch.cat((local[:, :2], state.root_ang_vel_w[:, 2:3], state.root_pos[:, 1:3],
                                   up[:, None], (tr.terminated | tr.truncated)[:, None]), 1))
        rows = torch.stack(rows).cpu().numpy()
        if not np.isfinite(rows).all():
            raise ValueError('Nonfinite physical trajectory')
        return score(rows, env.step_dt), rows
    finally:
        env.close()


def summarize(directory, steps, seed):
    results = [json.loads((directory / f'physical_{step}_{seed}.json').read_text())
               for step in sorted(set(steps))]
    first = next((r for r in results if r['qualified']), None)
    last = results[-1]
    summary = dict(group=directory.name, seed=seed, final=last,
                   first_qualified_step=first['step'] if first else None,
                   first_qualified_seconds=first['seconds'] if first else None)
    if len(results) > 1:
        initial = results[0]
        summary['updates_per_second_after_first_checkpoint'] = (
            (last['step'] - initial['step']) / (last['seconds'] - initial['seconds']))
    (directory / f'summary_{seed}.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print('SUMMARY', summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', nargs='+', type=int, default=list(range(1000, 5001, 1000)))
    args = parser.parse_args()
    for directory in args.directories:
        for step in args.steps:
            path = directory / f'actor_{step}.pt'
            output = directory / f'physical_{step}_{args.seed}.json'
            if output.exists():
                continue
            ck = torch.load(path, map_location='cpu', weights_only=False)
            if ck['config']['task_id'] != 'EngineAI-T800-AMP-Flat' or ck['update'] != step:
                raise ValueError(path)
            seconds = ck['training_wall_seconds']
            del ck
            result, trajectories = evaluate(path, args.seed, args.device)
            result.update(step=step, seconds=seconds, seed=args.seed)
            np.save(output.with_suffix('.npy'), trajectories)
            output.write_text(json.dumps(result, indent=2, allow_nan=False))
            print('SCORE', directory, result, flush=True)
        summarize(directory, args.steps, args.seed)


if __name__ == '__main__':
    main()

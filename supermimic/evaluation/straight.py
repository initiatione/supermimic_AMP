"""Paired T800 flat-ground trials with the same checkpoint and reset seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks.amp_loco.config.t800.env_cfgs import t800_amp_flat_env_cfg
from supermimic.adapters.mjlab import CaptureEnv, PhysicsCollector
from supermimic.adapters.straight_command import StraightCommandCfg
from supermimic.core.policy import ROOT, load_policy
from supermimic.evaluation.scenarios import initialize_scenarios


@torch.no_grad()
def trial(policy, norm, device, seed, speeds, repeats, hold, seconds):
    commands = [[v, 0., 0.] for v in speeds for _ in range(repeats)]
    cfg = t800_amp_flat_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = len(commands)
    cfg.events.pop('push_robot', None)
    cfg.curriculum = {}
    cfg.observations['actor'].enable_corruption = False
    cfg.episode_length_s = seconds + 2.
    if hold:
        cfg.commands['twist'] = StraightCommandCfg(**vars(cfg.commands['twist']))
    env = CaptureEnv(cfg=cfg, device=device)
    try:
        env.reset(seed=seed)
        collector = PhysicsCollector(env)
        with np.load(ROOT / 'src/assets/motions/t800/amp/Recovery/fallAndGetUp1_subject1.npz') as data:
            initialize_scenarios(env, data, [], commands)
        term = env.command_manager.get_term('twist')
        if hold:
            term.request.copy_(term.command)
            term._update_command()
        origin = env.scene['robot'].data.root_link_pos_w[:, :2].clone() - env.scene.env_origins[:, :2]
        rows = []
        for _ in range(round(seconds / env.step_dt)):
            actions = policy.act_inference(norm(env.obs_buf['actor']))
            tr = collector.step(actions)
            xy = tr.next_state.root_pos[:, :2] - origin
            rows.append(torch.cat((xy, (tr.terminated | tr.truncated)[:, None]), dim=1))
        return torch.stack(rows).cpu().numpy().reshape(len(rows), len(speeds), repeats, 3)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seeds', nargs='+', type=int, default=[77, 131, 217])
    parser.add_argument('--speeds', nargs='+', type=float, default=[.5, 1., 1.5])
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--seconds', type=float, default=20.)
    args = parser.parse_args()
    policy, norm = load_policy(args.checkpoint, args.device)
    policy.eval()
    norm.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(vars(args))
    for mode in ('raw', 'hold'):
        results = []
        for seed in args.seeds:
            arr = trial(policy, norm, args.device, seed, args.speeds, args.repeats, mode == 'hold', args.seconds)
            np.save(args.output / f'{mode}_{seed}.npy', arr)
            results.append(arr)
        rows = np.concatenate(results, axis=2)
        report[mode] = []
        for speed, batch in zip(args.speeds, rows.transpose(1, 0, 2, 3)):
            ok = ~batch[:, :, 2].astype(bool).any(0)
            survivors = batch[:, ok, :2]
            summary = dict(speed=speed, trials=len(ok), survived=int(ok.sum()))
            if ok.any():
                summary.update(max_abs_y_mean=float(abs(survivors[:, :, 1]).max(0).mean()),
                               forward_mean=float(survivors[-1, :, 0].mean()))
            report[mode].append(summary)
            print(mode, summary, flush=True)
        (args.output / 'summary.json').write_text(json.dumps(report, default=str, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

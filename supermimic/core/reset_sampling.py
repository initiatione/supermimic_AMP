"""Return-based adaptive RSI reset sampling (official HybridRobotics/supermimic).

Tracks the discounted return V[b] earned from each motion reset bin and builds a
three-part reset distribution:
  P(b) = explore / B + (1 - explore - keep) * softmax(-steepness * V[b] / v_max) + keep * effort[b]
where ``effort`` accumulates ``focus^2`` in float64 so mastered hard postures
retain practice and avoid catastrophic forgetting.
"""
from __future__ import annotations

import torch


def sample_frames_from_bins(
    probs: torch.Tensor, frame_count: int, num_samples: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``num_samples`` bins from ``probs`` and uniform frame indices within each bin.

    Requires ``1 <= len(probs) <= frame_count`` so every bin ``[lo, hi)`` is non-empty
    and partitions ``[0, frame_count)`` cleanly.
    """
    bin_count = int(probs.numel())
    bins = torch.multinomial(probs, num_samples, replacement=True)
    lo = (bins * frame_count) // bin_count
    hi = ((bins + 1) * frame_count) // bin_count
    span = (hi - lo).clamp_min(1)
    offset = (torch.rand(num_samples, device=probs.device) * span.float()).long()
    frames = lo + torch.minimum(offset, span - 1)
    return frames, bins


def frame_to_bin(frames: torch.Tensor, bin_count: int, frame_count: int) -> torch.Tensor:
    """Exact inverse of ``lo = (b * F) // B .. hi = ((b + 1) * F) // B`` for ``1 <= B <= F``."""
    return (((frames + 1) * bin_count - 1) // frame_count).clamp(0, bin_count - 1)


class ReturnSampler:
    """Per-pool return tracker and reset probability distribution."""

    def __init__(
        self,
        bin_count: int,
        frame_count: int,
        max_step_reward: float,
        gamma: float = 0.99,
        memory: int = 256,
        steepness: float = 25.0,
        explore: float = 0.5,
        keep: float = 0.1,
        device: str | torch.device = 'cpu',
    ) -> None:
        if not (0.0 < gamma < 1.0):
            raise ValueError(f'gamma must be in (0, 1), got {gamma}')
        if explore < 0.0 or keep < 0.0 or explore + keep >= 1.0:
            raise ValueError(f'explore + keep must be in [0, 1), got {explore} + {keep}')
        if frame_count < 1 or bin_count < 1:
            raise ValueError(f'Invalid bin/frame counts: bins={bin_count}, frames={frame_count}')
        self.bin_count = min(int(bin_count), int(frame_count))
        self.frame_count = int(frame_count)
        self.gamma = float(gamma)
        self.memory = int(memory)
        self.steepness = float(steepness)
        self.explore = float(explore)
        self.keep = float(keep)
        self.device = torch.device(device)
        self.v_max = max(float(max_step_reward) / (1.0 - self.gamma), 1e-6)

        self.value = torch.full((self.bin_count,), self.v_max, dtype=torch.float32, device=self.device)
        self.count = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)
        self.effort = torch.zeros(self.bin_count, dtype=torch.float64, device=self.device)
        self._pending_new = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)
        self._pending_total = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)

    def accumulate_weighted(self, bins: torch.Tensor, weighted_returns: torch.Tensor, weights: torch.Tensor) -> None:
        """Zero-sync GPU scatter accumulation of finished episode returns."""
        safe_bins = bins.clamp(0, self.bin_count - 1)
        self._pending_new.scatter_add_(0, safe_bins, weights)
        self._pending_total.scatter_add_(0, safe_bins, weighted_returns)

    def flush(self) -> torch.Tensor:
        """Fold pending samples into V[b] with memory cap and return updated distribution."""
        new = self._pending_new
        total = self._pending_total
        updated_count = self.count.clamp(max=float(self.memory)) + new
        has_new = new > 0
        self.count = torch.where(has_new, updated_count, self.count)
        self.value = torch.where(
            has_new,
            self.value + (total - new * self.value) / updated_count.clamp_min(1.0),
            self.value,
        )
        self._pending_new.zero_()
        self._pending_total.zero_()
        return self.distribution()

    def distribution(self, update_effort: bool = True) -> torch.Tensor:
        v_norm = (self.value / self.v_max).clamp(-1.0, 1.0)
        focus = torch.softmax(-self.steepness * v_norm, dim=0)
        if update_effort:
            self.effort.add_(focus.double().square())
        effort_sum = self.effort.sum()
        uniform_bin = torch.full_like(focus, 1.0 / self.bin_count)
        keep_dist = torch.where(
            effort_sum > 0,
            (self.effort / effort_sum.clamp_min(1e-18)).float(),
            uniform_bin,
        )
        explore_term = self.explore / self.bin_count
        return explore_term + (1.0 - self.explore - self.keep) * focus + self.keep * keep_dist

    def state_dict(self) -> dict:
        return {
            'bin_count': self.bin_count,
            'frame_count': self.frame_count,
            'v_max': self.v_max,
            'value': self.value.detach().cpu(),
            'count': self.count.detach().cpu(),
            'effort': self.effort.detach().cpu(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get('bin_count') != self.bin_count:
            return
        self.value.copy_(state['value'].to(self.device))
        self.count.copy_(state['count'].to(self.device))
        self.effort.copy_(state['effort'].to(self.device))
        self._pending_new.zero_()
        self._pending_total.zero_()


class DualPoolReturnSampler:
    """Manages per-env episode return tracking and separate ReturnSamplers for walk_run & recovery pools.

    Attaches sampling distributions directly to the target ``env`` instance
    (``env._motion_sampling_probs``) so the global ``MotionResetManager`` singleton
    never leaks training weights into evaluation or playback environments.
    """

    def __init__(
        self,
        env,
        gamma: float = 0.99,
        refresh_steps: int = 20,
        walk_bins: int = 256,
        recovery_bins: int = 128,
        memory: int = 256,
        steepness: float = 25.0,
        explore: float = 0.5,
        keep: float = 0.1,
    ) -> None:
        self.env = env
        self.gamma = float(gamma)
        self.refresh_steps = max(1, int(refresh_steps))
        self.device = torch.device(env.device)
        self.samplers: dict[str, ReturnSampler] = {}
        self.active = False

        reset_evt = env.cfg.events.get('reset_from_motion') if hasattr(env.cfg, 'events') else None
        motion_dir = reset_evt.params.get('motion_dir', '') if reset_evt is not None else ''
        if not motion_dir:
            return

        from src.tasks.amp_loco.mdp.events import MotionResetManager
        mgr = MotionResetManager.get()
        if motion_dir not in mgr.walk_run_frames:
            return

        manager = env.reward_manager
        dt = env.step_dt if getattr(env.cfg, 'scale_rewards_by_dt', True) else 1.0
        max_step_reward = dt * sum(
            float(manager.get_term_cfg(name).weight)
            for name in manager.active_terms
            if manager.get_term_cfg(name).weight > 0.0
        )
        max_step_reward = max(max_step_reward, 1e-4)

        n_walk = int(mgr.walk_run_frames[motion_dir]['root_pos'].shape[0])
        self.samplers['walk_run'] = ReturnSampler(
            bin_count=min(walk_bins, n_walk),
            frame_count=n_walk,
            max_step_reward=max_step_reward,
            gamma=gamma,
            memory=memory,
            steepness=steepness,
            explore=explore,
            keep=keep,
            device=self.device,
        )
        if motion_dir in mgr.recovery_frames:
            n_rec = int(mgr.recovery_frames[motion_dir]['root_pos'].shape[0])
            if n_rec > 0:
                self.samplers['recovery'] = ReturnSampler(
                    bin_count=min(recovery_bins, n_rec),
                    frame_count=n_rec,
                    max_step_reward=max_step_reward,
                    gamma=gamma,
                    memory=memory,
                    steepness=steepness,
                    explore=explore,
                    keep=keep,
                    device=self.device,
                )

        num_envs = int(env.num_envs)
        self._ret = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self._disc = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self._step = 0

        # Ensure per-env tracking buffers exist on env (populated by initial env.reset or initialized here)
        if not hasattr(env, '_current_reset_bin'):
            env._current_reset_bin = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        if not hasattr(env, '_current_reset_pool'):
            delay_mask = getattr(env.termination_manager, '_delay_env_mask', None)
            if delay_mask is not None and 'recovery' in self.samplers:
                env._current_reset_pool = delay_mask.long().clone()
            else:
                env._current_reset_pool = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        if hasattr(env, '_current_reset_frame'):
            # Map initial uniform reset frames (from env.reset before sampler attached) to exact bins
            frames = env._current_reset_frame
            walk_b = frame_to_bin(frames, self.samplers['walk_run'].bin_count, self.samplers['walk_run'].frame_count)
            if 'recovery' in self.samplers:
                rec_b = frame_to_bin(frames, self.samplers['recovery'].bin_count, self.samplers['recovery'].frame_count)
                env._current_reset_bin = torch.where(env._current_reset_pool == 1, rec_b, walk_b)
            else:
                env._current_reset_bin = walk_b
        env._finished_reset_bin = env._current_reset_bin.clone()
        env._finished_reset_pool = env._current_reset_pool.clone()
        env._motion_sampling_probs = {
            name: s.distribution(update_effort=False) for name, s in self.samplers.items()
        }
        self.active = True

    @torch.no_grad()
    def observe_step(self, reward: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor) -> None:
        if not self.active:
            return
        self._ret.addcmul_(self._disc, reward)
        self._disc.mul_(self.gamma)
        done = terminated | truncated
        fin_bins = self.env._finished_reset_bin
        fin_pool = self.env._finished_reset_pool

        for pool_id, name in ((0, 'walk_run'), (1, 'recovery')):
            sampler = self.samplers.get(name)
            if sampler is None:
                continue
            mask = done & (fin_pool == pool_id)
            w = mask.float()
            safe_bins = fin_bins.clamp(0, sampler.bin_count - 1)
            boot = torch.where(terminated, torch.zeros_like(self._ret), self._disc * sampler.value[safe_bins])
            sampler.accumulate_weighted(safe_bins, (self._ret + boot) * w, w)

        not_done_f = (~done).float()
        self._ret.mul_(not_done_f)
        self._disc = torch.where(done, torch.ones_like(self._disc), self._disc)

        self._step += 1
        if self._step >= self.refresh_steps:
            self._step = 0
            for name, sampler in self.samplers.items():
                self.env._motion_sampling_probs[name] = sampler.flush()

    @torch.no_grad()
    def metrics(self) -> dict[str, torch.Tensor]:
        if not self.active:
            return {}
        out: dict[str, torch.Tensor] = {}
        for name, s in self.samplers.items():
            probs = self.env._motion_sampling_probs[name]
            out[f'reset_{name}_v_mean'] = s.value.mean()
            out[f'reset_{name}_v_min'] = s.value.amin()
            out[f'reset_{name}_max_focus_ratio'] = probs.amax() * s.bin_count
        return out

    def state_dict(self) -> dict:
        return {name: s.state_dict() for name, s in self.samplers.items()}

    def load_state_dict(self, state: dict | None) -> None:
        if not self.active or not state:
            return
        for name, s in self.samplers.items():
            if name in state:
                s.load_state_dict(state[name])
                self.env._motion_sampling_probs[name] = s.distribution(update_effort=False)

"""Collect current-policy transitions with exploration noise."""
import torch
from supermimic.adapters.mjlab import PhysicsCollector
from .state import pack


class OnlineCollection:
    def __init__(self, env, policy, normalizer, replay, action_noise=0.1, statistics_ids=None, context_mode="full", return_sampler=None):
        self.env, self.policy, self.normalizer, self.replay = env, policy, normalizer, replay
        self.collector = PhysicsCollector(env, context_mode=context_mode)
        self.action_noise = action_noise
        self.total_steps = 0
        self.statistics_ids = statistics_ids
        self.return_sampler = return_sampler
        if statistics_ids is None:
            self._all_stats = False
            self._stats_idx = None
        elif len(statistics_ids) == env.num_envs and set(statistics_ids) == set(range(env.num_envs)):
            self._all_stats = True
            self._stats_idx = None
        else:
            self._all_stats = False
            self._stats_idx = torch.as_tensor(statistics_ids, device=env.device, dtype=torch.long)
        self.world_model = None
        # Old checkpoints may contain replay from a different simulator episode.
        if replay.size:
            rows = replay.rows(torch.arange(replay.size, device=replay.device))
            self.collector.episode_ids.fill_(int(replay.storage['episode_id'][rows].max()) + 1)

    def _slice_stats(self, tensor):
        return tensor if self._all_stats else tensor[self._stats_idx]

    @torch.no_grad()
    def collect(self, count, policy_version, random_actions=False):
        self.policy.eval(); self.normalizer.eval()
        has_stats = self._all_stats or (self._stats_idx is not None)
        for _ in range(count):
            if has_stats:
                self.normalizer.update(self._slice_stats(self.env.obs_buf['actor']))
            action = (torch.zeros_like(self.env.action_manager.action) if random_actions else
                      self.policy.act_inference(self.normalizer(self.env.obs_buf['actor'])))
            if self.action_noise > 0.0:
                action = action + self.action_noise * torch.randn_like(action)
            transition = self.collector.step(action)
            if self.return_sampler is not None:
                self.return_sampler.observe_step(transition.reward, transition.terminated, transition.truncated)
            if self.world_model is not None and has_stats:
                self.world_model.update_stats(
                    self._slice_stats(pack(transition.state)),
                    self._slice_stats(pack(transition.next_state)),
                    self._slice_stats(transition.action),
                    self._slice_stats(transition.context),
                )
            if self.world_model is not None and hasattr(self.world_model, 'update_task_stats') and has_stats:
                self.world_model.update_task_stats(
                    self._slice_stats(transition.next_task['observation_history']),
                    self._slice_stats(transition.reward),
                    ~self._slice_stats(transition.terminated | transition.truncated),
                )
            version = torch.full_like(transition.episode_id, policy_version)
            transition.task['policy_version'] = version
            transition.next_task['policy_version'] = version.clone()
            self.replay.add(transition)
            self.total_steps += 1

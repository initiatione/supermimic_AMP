"""Collect current-policy transitions with exploration noise."""
import torch
from supermimic.adapters.mjlab import PhysicsCollector
from .state import pack
from .cuda_graph import CapturedUpdate, graph_state
from .normalization import RunningNorm


class OnlineCollection:
    def __init__(self, env, policy, normalizer, replay, action_noise=0.1, statistics_ids=None, context_mode="full", return_sampler=None):
        self.env, self.policy, self.normalizer, self.replay = env, policy, normalizer, replay
        self.collector = PhysicsCollector(env, context_mode=context_mode)
        self.action_noise = action_noise
        self.total_steps = 0
        self.statistics_ids = statistics_ids
        self.return_sampler = return_sampler
        self.review = None
        self.flat_skills = None
        self.recovery_skills = None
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
        self.policy_graph = self.stats_graph = None
        # Old checkpoints may contain replay from a different simulator episode.
        if replay.size:
            rows = replay.rows(torch.arange(replay.size, device=replay.device))
            self.collector.episode_ids.fill_(int(replay.storage['episode_id'][rows].max()) + 1)

    def _slice_stats(self, tensor):
        return tensor if self._all_stats else tensor[self._stats_idx]

    def enable_graphs(self):
        """Capture only fixed-shape regions. Keep stochastic noise and resets live."""
        if self.world_model is None or not (self._all_stats or self._stats_idx is not None):
            raise ValueError("Collection graphs need a world model and training partition")
        for module in self.world_model.modules():
            if isinstance(module, RunningNorm):
                module.device_updates = True
        self.policy_graph = CapturedUpdate(
            self._policy_step, lambda: graph_state([self.policy.actor, self.normalizer], []))
        self.stats_graph = CapturedUpdate(
            self._update_stats, lambda: graph_state([self.world_model], []))

    def _policy_step(self, observation):
        self.normalizer.update_device(self._slice_stats(observation))
        return self.policy.act_inference(self.normalizer(observation))

    def _update_stats(self, inputs):
        state, next_state, action, context, *task = inputs
        self.world_model.update_stats(*(self._slice_stats(x) for x in (state, next_state, action, context)))
        if task:
            self.world_model.update_task_stats(*(self._slice_stats(x) for x in task))

    @torch.no_grad()
    def collect(self, count, policy_version, random_actions=False):
        self.policy.eval(); self.normalizer.eval()
        has_stats = self._all_stats or (self._stats_idx is not None)
        for _ in range(count):
            obs = self.env.obs_buf['actor']
            if self.policy_graph is not None and not random_actions:
                action = self.policy_graph(obs)
            else:
                if has_stats:
                    self.normalizer.update(self._slice_stats(obs))
                action = (torch.zeros_like(self.env.action_manager.action) if random_actions else
                          self.policy.act_inference(self.normalizer(obs)))
            if self.action_noise > 0.0:
                action = action + self.action_noise * torch.randn_like(action)
            if self.review is not None:
                terrain = self.review.terrain_bin()
                # env.step can install the next episode's target before returning.
                target = self.review.resets.target.clone() if self.review.resets is not None else None
            transition = self.collector.step(action)
            if self.recovery_skills is not None:
                self.recovery_skills.observe(self.env, transition)
            if self.flat_skills is not None:
                self.flat_skills.observe(transition)
            if self.review is not None:
                self.review.observe(terrain, transition, target)
            if self.return_sampler is not None:
                self.return_sampler.observe_step(transition.reward, transition.terminated, transition.truncated)
            packed = pack(transition.state), pack(transition.next_state)
            if self.world_model is not None and has_stats:
                inputs = (*packed, transition.action, transition.context)
                if hasattr(self.world_model, 'update_task_stats'):
                    inputs += (transition.next_task['observation_history'][:, -1:],
                               transition.reward, ~(transition.terminated | transition.truncated))
                (self.stats_graph or self._update_stats)(inputs)
            version = torch.full_like(transition.episode_id, policy_version)
            transition.task['policy_version'] = version
            transition.next_task['policy_version'] = version.clone()
            self.replay.add(transition, packed=packed)
            self.total_steps += 1

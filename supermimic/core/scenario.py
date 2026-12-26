"""Training-only scenario review for AMP imagination starts."""
import torch


class ScenarioReview:
    """Combine physical failure evidence and detached world-model risk by scene.

    The base draw still controls the walk/recovery split and validity rules.
    Prioritization operates on candidate indices before gathering large histories.
    """
    def __init__(self, env, train_ids, share):
        self.share = share
        self.ids = torch.as_tensor(train_ids, device=env.device, dtype=torch.long)
        terrain = env.scene.terrain
        cfg = terrain.cfg.terrain_generator if terrain is not None else None
        self.terrain = terrain if cfg is not None else None
        self.rows = cfg.num_rows if cfg else 1
        # Column selects a terrain in the level curriculum. Three difficulty bands.
        size = (cfg.num_cols * 3 if cfg else 1) * 7 * 3
        self.stats = torch.zeros(4, size, device=env.device)
        self.flat = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def terrain_bin(self):
        if self.terrain is None:
            return self.flat
        band = self.terrain.terrain_levels.long() * 3 // self.rows
        return self.terrain.terrain_types.long() * 3 + band

    @torch.no_grad()
    def observe(self, terrain, transition):
        task = transition.task
        cmd = task['command'][:, :3]
        speed, axis = cmd.abs().max(1)
        direction = axis * 2 + (cmd.gather(1, axis[:, None]).squeeze(1) < 0).long()
        direction = torch.where(speed < .1, 6, direction)
        phase = task['recovery_enabled'].long() + (task['recovery_counter'] > 0).long()
        scene = (terrain * 7 + direction) * 3 + phase
        transition.task['scene'] = scene
        failed = transition.terminated
        ids = scene[self.ids]
        # Failure hazard per control step. A clean time limit is not a fall.
        self.stats[:2].mul_(.999)
        self.stats[0].scatter_add_(0, ids, failed[self.ids].float())
        self.stats[1].scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))

    @torch.no_grad()
    def priority(self, horizon):
        failures, exposure, risk, count = self.stats
        # Pooled prior with one horizon of evidence. Convert per-step hazard
        # into a horizon probability for mixing with imagined risk.
        prior = (failures.sum() + 1) / (exposure.sum() + 2)
        a = failures + prior * horizon
        b = (exposure - failures).clamp_min(0) + (1 - prior) * horizon
        hazard = torch.distributions.Beta(a, b, validate_args=False).sample()
        return .01 + .65 * (1 - (1 - hazard) ** horizon) + .35 * risk / count.clamp_min(1)

    def select(self, scene, priority, count):
        review = int(self.share * count)
        base = count - review
        weights = priority[scene[base:]]
        cdf = weights.cumsum(0)
        u = torch.rand(review, device=scene.device) * cdf[-1]
        idx = torch.searchsorted(cdf, u).clamp_max(len(cdf) - 1)
        return torch.cat((torch.arange(base, device=scene.device), base + idx))

    @torch.no_grad()
    def screen(self, scene, risk):
        self.stats[2:].mul_(.99)
        self.stats[2].scatter_add_(0, scene, risk)
        self.stats[3].scatter_add_(0, scene, torch.ones_like(risk))
        return dict(scene_predicted_risk=risk.mean(), scene_bins_seen=(self.stats[1] > .1).float().sum())


def imagined_risk(cont, delayed, timeout):
    """Flag falls or unresolved recovery, ignoring predictions past time limits."""
    valid = (~timeout).float().cumprod(0)
    failure = ((1 - cont.detach()) * valid).amax(0)
    recovery = (delayed.float() * valid).sum(0) / valid.sum(0).clamp_min(1)
    return torch.maximum(failure, recovery)

"""Time-major GPU ring replay. Windows never cross reset or invalid dynamics.

Terminal transitions may end a window; truncated transitions also break sequences.
All samples are owned snapshots, not live simulator views. Environment IDs permit
strict held-out splits including normalizer fitting.

Supports:
- Slim schema filtering (``allowed_keys``) so unused sensor/next_task buffers are not allocated.
- Causal 1-frame observation storage (``causal_obs_history=True``) reconstructing H-frame
  history on gather across episode boundaries.
- Zero-sync static-shape GPU CDF sampling (no ``.nonzero()`` or boolean indexing stalls).
- Merged multi-batch prefix gathering (``sample_prefix_batches``).
"""
import torch
from .state import pack


_REQUIRED_INTERNAL_KEYS = {
    'state', 'next_state', 'action', 'context',
    'terminated', 'truncated', 'episode_id', 'dynamics_valid',
}


def _sample_mask_2d(mask_2d: torch.Tensor, batch_size: int, generator=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape CDF sampling over a 2D bool mask ``(S, E)`` without host sync on CUDA."""
    csum = mask_2d.reshape(-1).cumsum(0, dtype=torch.long)
    total = csum[-1]
    if not mask_2d.is_cuda and int(total) == 0:
        raise ValueError('No valid contiguous windows; collect more data or shorten horizon')
    u_float = torch.rand((batch_size,), device=mask_2d.device, dtype=torch.float64, generator=generator)
    u = (u_float * total.double()).long().clamp(min=0)
    u = torch.minimum(u, (total - 1).clamp_min(0))
    flat_idx = torch.searchsorted(csum, u, right=True).clamp(max=csum.numel() - 1)
    width = mask_2d.shape[1]
    return flat_idx // width, flat_idx % width


class SequenceReplay:
    def __init__(self, capacity, num_envs, device='cpu', allowed_keys=None, causal_obs_history=False):
        if capacity <= 0 or num_envs <= 0:
            raise ValueError('Replay dimensions must be positive')
        self.capacity, self.num_envs = capacity, num_envs
        self.device = torch.device(device)
        self.allowed_keys = None if allowed_keys is None else set(allowed_keys)
        self.causal_obs_history = bool(causal_obs_history)
        self.obs_history_length = 0
        self.storage = {}
        self.ptr = self.size = self.total_steps = 0
        self._cache = {}
        self._mask_cache = {}
        self._env_tensors = {}

    def _storage_allowed_keys(self):
        if self.allowed_keys is None:
            return None
        allowed = set(_REQUIRED_INTERNAL_KEYS) | set(self.allowed_keys)
        if self.causal_obs_history:
            if 'task/observation_history' in allowed:
                allowed.discard('task/observation_history')
                allowed.add('task/obs_frame')
            if 'next_task/observation_history' in allowed:
                allowed.discard('next_task/observation_history')
                allowed.add('next_task/obs_frame')
        return allowed

    def add(self, transition, dynamics_valid=None, *, packed=None):
        state, next_state = packed if packed is not None else (pack(transition.state), pack(transition.next_state))
        values = dict(state=state, next_state=next_state,
                      action=transition.action, context=transition.context,
                      terminated=transition.terminated, truncated=transition.truncated,
                      episode_id=transition.episode_id, reward=transition.reward,
                      dynamics_valid=torch.ones_like(transition.terminated) if dynamics_valid is None else dynamics_valid)
        for key, value in transition.task.items():
            if self.causal_obs_history and key == 'observation_history':
                self.obs_history_length = int(value.shape[1])
                values['task/obs_frame'] = value[:, -1]
            else:
                values[f'task/{key}'] = value
        for key, value in transition.next_task.items():
            if self.causal_obs_history and key == 'observation_history':
                values['next_task/obs_frame'] = value[:, -1]
            else:
                values[f'next_task/{key}'] = value
        values.update({f'labels/{key}': value for key, value in transition.labels.items()})

        keep = self._storage_allowed_keys()
        if keep is not None:
            values = {k: v for k, v in values.items() if k in keep}
        self.add_values(values)

    @torch.no_grad()
    def add_values(self, values):
        if not _REQUIRED_INTERNAL_KEYS <= values.keys():
            raise ValueError(f'Missing fields: {_REQUIRED_INTERNAL_KEYS - values.keys()}')
        if self.storage and set(values) != set(self.storage):
            raise ValueError('Replay field schema changed')
        for key, value in values.items():
            if value.shape[0] != self.num_envs:
                raise ValueError(f'Wrong batch dimension: {key}')
            if key in self.storage:
                target = self.storage[key]
                if target.shape[1:] != value.shape or target.dtype != value.dtype:
                    raise ValueError(f'Replay field shape/dtype changed: {key}')
        if not self.storage:
            self.storage = {k: torch.empty((self.capacity, *v.shape), dtype=v.dtype, device=self.device)
                            for k, v in values.items()}
        for key, value in values.items():
            self.storage[key][self.ptr].copy_(value.detach())
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)
        self.total_steps += 1
        self._cache.clear()
        self._mask_cache.clear()

    def rows(self, ages):
        return (self.ptr - self.size + ages) % self.capacity

    def _env_tensor(self, env_ids):
        ids = tuple(int(i) for i in env_ids)
        if len(set(ids)) != len(ids) or not ids or min(ids) < 0 or max(ids) >= self.num_envs:
            raise ValueError('Invalid environment partition')
        tensor = self._env_tensors.get(ids)
        if tensor is None:
            tensor = torch.tensor(ids, device=self.device, dtype=torch.long)
            self._env_tensors[ids] = tensor
        return ids, tensor

    def _valid_mask(self, horizon, env_ids):
        ids, envs = self._env_tensor(env_ids)
        key = (horizon, ids)
        if key in self._mask_cache:
            return self._mask_cache[key]
        if horizon < 1 or horizon > self.size:
            raise ValueError('Not enough replay steps for horizon')
        ages = torch.arange(self.size, device=self.device)
        rows = self.rows(ages)
        all_envs = len(ids) == self.num_envs and ids == tuple(range(self.num_envs))
        if all_envs:
            done = (self.storage['terminated'] | self.storage['truncated'])[rows]
            episode = self.storage['episode_id'][rows].unfold(0, horizon, 1)
            valid = self.storage['dynamics_valid'][rows].unfold(0, horizon, 1).all(-1)
        else:
            done = (self.storage['terminated'] | self.storage['truncated'])[rows][:, envs]
            episode = self.storage['episode_id'][rows][:, envs].unfold(0, horizon, 1)
            valid = self.storage['dynamics_valid'][rows][:, envs].unfold(0, horizon, 1).all(-1)
        valid &= (episode == episode[..., :1]).all(-1)
        if horizon > 1:
            valid &= ~done.unfold(0, horizon, 1)[..., :-1].any(-1)
        result = (valid, envs)
        self._mask_cache[key] = result
        return result

    def valid_starts(self, horizon, env_ids):
        ids, _ = self._env_tensor(env_ids)
        key = (horizon, ids)
        if key in self._cache:
            return self._cache[key]
        valid, envs = self._valid_mask(horizon, env_ids)
        start_age, env_column = valid.nonzero(as_tuple=True)
        if not len(start_age):
            raise ValueError('No valid contiguous windows; collect more data or shorten horizon')
        result = (start_age, envs[env_column])
        self._cache[key] = result
        return result

    def sample(self, batch_size, horizon, env_ids, keys=None, generator=None):
        valid, envs = self._valid_mask(horizon, env_ids)
        age_idx, env_col = _sample_mask_2d(valid, batch_size, generator=generator)
        return self.gather(age_idx, envs[env_col], horizon, keys)

    def _gather_causal_obs_history(self, ages, envs, horizon):
        H = self.obs_history_length
        if H <= 0:
            raise RuntimeError('obs_history_length must be positive when reconstructing causal history')
        cur_age = ages[:, None] + torch.arange(horizon, device=self.device)
        cand_ages = cur_age[..., None] + (torch.arange(H, device=self.device) - (H - 1))
        clamped_ages = cand_ages.clamp(min=0)
        env_exp = envs[:, None, None].expand(len(ages), horizon, H)
        cand_rows = self.rows(clamped_ages)
        cand_ep = self.storage['episode_id'][cand_rows, env_exp]
        cand_done = (self.storage['terminated'] | self.storage['truncated'])[cand_rows, env_exp]
        valid = (cand_ages >= 0) & (cand_ep == cand_ep[..., -1:]) & ~cand_done.bool()
        valid[..., -1] = True
        reachable = torch.cummin(valid.flip(-1).int(), dim=-1).values.flip(-1).bool()
        first_age = torch.where(reachable, cand_ages, cur_age[..., None]).amin(dim=-1, keepdim=True)
        eff_rows = self.rows(torch.where(reachable, cand_ages, first_age))
        return self.storage['task/obs_frame'][eff_rows, env_exp]

    def gather(self, ages, envs, horizon, keys=None):
        rows = self.rows(ages[:, None] + torch.arange(horizon, device=self.device))
        req_keys = tuple(self.storage) if keys is None else tuple(keys)
        out = {}
        for k in req_keys:
            if k == 'task/observation_history' and 'task/observation_history' not in self.storage and 'task/obs_frame' in self.storage:
                out[k] = self._gather_causal_obs_history(ages, envs, horizon)
            elif k == 'next_task/observation_history' and 'next_task/observation_history' not in self.storage and 'next_task/obs_frame' in self.storage:
                out[k] = self.storage['next_task/obs_frame'][rows, envs[:, None]].unsqueeze(-2)
            else:
                out[k] = self.storage[k][rows, envs[:, None]]
        out['_env_ids'], out['_start_ages'] = envs.clone(), ages.clone()
        return out

    def sample_prefix(self, batch_size, horizon, env_ids, keys=None, generator=None, *, review=None, batches=1):
        """Keep terminal prefixes, masking everything after a reset or invalid step.

        Unlike strict contiguous samples this retains states just before failure,
        including short episodes that cannot supply a full surviving window.
        """
        if horizon < 1 or horizon > self.size:
            raise ValueError('Not enough replay steps for horizon')
        valid_1, envs = self._valid_mask(1, env_ids)
        valid_avail = valid_1[: self.size - horizon + 1]
        if not valid_avail.is_cuda and not bool(valid_avail.any()):
            raise ValueError('No valid prefix starts')
        if review is not None and review.wm_share:
            ages, env_col = review.wm_indices(self, valid_avail, envs, batches, batch_size // batches, generator)
        else:
            ages, env_col = _sample_mask_2d(valid_avail, batch_size, generator=generator)
        chosen_envs = envs[env_col]
        if review is not None and review.resets is not None:
            review.resets.wm_fraction = self.storage['task/reviewed'][self.rows(ages), chosen_envs].float().mean()
        out = self.gather(ages, chosen_envs, horizon, keys)
        rows = self.rows(ages[:, None] + torch.arange(horizon, device=self.device))
        valid = self.storage['dynamics_valid'][rows, chosen_envs[:, None]]
        episodes = self.storage['episode_id'][rows, chosen_envs[:, None]]
        done = (self.storage['terminated'][rows, chosen_envs[:, None]] |
                self.storage['truncated'][rows, chosen_envs[:, None]])
        preceding = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), 1)
        mask = (valid & preceding & (episodes == episodes[:, :1])).long().cumprod(1).bool()
        out['_mask'] = mask
        # Masked fields can contain invalid physics values. Sanitize before model
        # evaluation: multiplying a NaN loss by zero would still yield a NaN.
        for key in tuple(out):
            if key.startswith('_'):
                continue
            shape = (*mask.shape, *((1,) * (out[key].ndim - 2)))
            out[key] = torch.where(mask.reshape(shape), out[key], out[key][:, :1])
        return out

    def sample_prefix_batches(self, num_batches, batch_size, horizon, env_ids, keys=None, generator=None, *, review=None):
        """Sample ``num_batches`` prefix windows in one fused gather & mask pass."""
        big = self.sample_prefix(num_batches * batch_size, horizon, env_ids, keys, generator=generator,
                                 review=review, batches=num_batches)
        reshaped = {k: v.reshape(num_batches, batch_size, *v.shape[1:]) for k, v in big.items()}
        return [{k: v[i] for k, v in reshaped.items()} for i in range(num_batches)]

    def state_dict(self):
        return dict(
            capacity=self.capacity,
            num_envs=self.num_envs,
            ptr=self.ptr,
            size=self.size,
            total_steps=self.total_steps,
            storage=self.storage,
            allowed_keys=sorted(self.allowed_keys) if self.allowed_keys is not None else None,
            causal_obs_history=self.causal_obs_history,
            obs_history_length=self.obs_history_length,
        )

    @classmethod
    def from_state_dict(cls, state, device='cpu'):
        replay = cls(
            state['capacity'],
            state['num_envs'],
            device,
            allowed_keys=state.get('allowed_keys'),
            causal_obs_history=state.get('causal_obs_history', False),
        )
        for name in ('ptr', 'size', 'total_steps'):
            setattr(replay, name, state[name])
        replay.obs_history_length = state.get('obs_history_length', 0)
        replay.storage = {k: v.to(device).clone() for k, v in state['storage'].items()}
        return replay

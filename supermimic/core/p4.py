"""AMP/recovery rollout inputs and zero-sync real-state sampling."""
import torch
from .imagination import critic_input
from .replay import _sample_mask_2d

TASK_KEYS=['command','heading_target','command_time_left','is_heading_env','is_standing_env',
           'recovery_enabled','recovery_counter','episode_step']
START_KEYS=['state','context','task/observation_history','task/previous_action']+['task/'+k for k in TASK_KEYS]


def value_input(wm,state,previous,context,command,task,heads):
    extra=torch.stack((task['recovery_enabled'].float(),task['recovery_counter']/max(heads.maximum,1),
                       task['episode_step']/heads.max_episode_steps,task['command_time_left']/8,
                       task['heading_target'].sin(),task['heading_target'].cos(),
                       task['is_heading_env'].float(),task['is_standing_env'].float()),-1)
    return torch.cat((critic_input(wm,state,previous,context,command),extra),-1)


def sample_starts(replay,ids,heads,batch=128,horizon=8,review=None,focus_getup=False):
    # Imagination needs one real initial state, not H future surviving transitions.
    # Requiring a surviving real window silently excludes pre-fall states.
    valid_1, envs_t = replay._valid_mask(1, ids)
    rows = replay.rows(torch.arange(replay.size, device=replay.device))
    cmd_left = replay.storage['task/command_time_left'][rows[:, None], envs_t[None, :]]
    good = valid_1 & (cmd_left > horizon * heads.dt)
    if not good.is_cuda and not bool(good.any()):
        raise ValueError('No imagination starts before command resampling; collect more data')
    # Guarantee recovery data actually participates, without sampling held-out envs or host sync.
    rec = replay.storage['task/recovery_enabled'][rows[:, None], envs_t[None, :]].bool()
    eff_rec = torch.where((good & rec).any(), good & rec, good)
    eff_norm = torch.where((good & ~rec).any(), good & ~rec, good)
    n_rec = int(0.4 * batch)
    n_norm = batch - n_rec
    priority = None
    if review is not None and review.share:
        priority = review.weights if review.weights is not None else review.priority(horizon)
    age_parts, col_parts = [], []
    pools = [(eff_rec, n_rec), (eff_norm, n_norm)]
    if focus_getup:
        delay = replay.storage['task/recovery_counter'][rows[:, None], envs_t[None, :]]
        rising = good & rec & (delay > 0)
        rising = torch.where(rising.any(), rising, eff_rec)
        pools[:1] = [(rising, n_rec // 2), (eff_rec, n_rec - n_rec // 2)]
    for mask, count in pools:
        if count <= 0:
            continue
        ages_p, cols_p = _sample_mask_2d(mask, count if priority is None else 2 * count)
        if priority is not None:
            scene = replay.storage['task/scene'][rows[ages_p], envs_t[cols_p]]
            idx = review.select(scene, priority, count)
            ages_p, cols_p = ages_p[idx], cols_p[idx]
        age_parts.append(ages_p)
        col_parts.append(cols_p)
    chosen_ages = age_parts[0] if len(age_parts) == 1 else torch.cat(age_parts, dim=0)
    chosen_cols = col_parts[0] if len(col_parts) == 1 else torch.cat(col_parts, dim=0)
    keys = START_KEYS if review is None else START_KEYS + ['task/scene']
    chosen_envs = envs_t[chosen_cols]
    if review is not None and review.resets is not None:
        review.resets.actor_fraction = replay.storage['task/reviewed'][rows[chosen_ages], chosen_envs].float().mean()
    return replay.gather(chosen_ages, chosen_envs, 1, keys)

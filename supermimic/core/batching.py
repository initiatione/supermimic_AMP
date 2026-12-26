"""Gradient accumulation keeps reference effective batches within GPU memory."""
import math
from contextlib import nullcontext
import torch


def learning_rate(base, update, decay_updates=250000):
    t=min(max(update,0),decay_updates)/decay_updates
    return base*(.03+.97*.5*(1+math.cos(math.pi*t)))


def world_model_update(model, optimizer, window, loss_fn, microbatch, return_stats=False, timer=None):
    batch=window['action'].shape[0]
    optimizer.zero_grad(set_to_none=True)
    losses=[]
    stats_list=[]
    for start in range(0,batch,microbatch):
        end=min(start+microbatch,batch)
        w=(end-start)/batch
        part={k:v[start:end] for k,v in window.items()}
        with timer.measure("wm_forward") if timer else nullcontext():
            out=loss_fn(part)
        loss=out[0]
        with timer.measure("wm_backward") if timer else nullcontext():
            (loss*w).backward()
        losses.append(loss.detach()*w)
        if return_stats:
            stats_list.append(out[1]*w)
    with timer.measure("wm_clip") if timer else nullcontext():
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if timer:
        for opt in getattr(optimizer, "optimizers", [optimizer]):
            with timer.measure("wm_" + type(opt).__name__.lower()):
                if hasattr(optimizer, "step_child"):
                    optimizer.step_child(opt)
                else:
                    opt.step()
    else:
        optimizer.step()
    total_loss=torch.stack(losses).sum()
    if return_stats:
        return total_loss,torch.stack(stats_list).sum(0)
    return total_loss


def accumulate_imagination(engine, starts, actor, microbatch, backward=True, *, keep_actions=True, timer=None):
    """Copy detached slices directly into one buffer per field, including uneven tails."""
    batch = starts['state'].shape[0]
    fields = ('critic_inputs', 'rewards', 'continuations')
    if keep_actions:
        fields += ('imagined_actions',)
    out = {}
    for start in range(0, batch, microbatch):
        end = min(start + microbatch, batch)
        with timer.measure('actor_forward') if timer else nullcontext():
            with torch.set_grad_enabled(backward):
                result = engine({k: v[start:end] for k, v in starts.items()})
        if backward:
            with timer.measure('actor_backward') if timer else nullcontext():
                (-result['objective'] * ((end - start) / batch)).backward()
        for key in fields:
            part = result[key].detach()
            if batch <= microbatch:
                out[key] = part
            else:
                if start == 0:
                    out[key] = part.new_empty((part.shape[0], batch, *part.shape[2:]))
                out[key][:, start:end].copy_(part)
        if 'scene_risk' in result:
            if start == 0:
                out['scene_risk'] = result['scene_risk'].new_empty(batch)
            out['scene_risk'][start:end].copy_(result['scene_risk'])
        if 'clearance_cost' in result:
            cost = result['clearance_cost'] * ((end - start) / batch)
            out['clearance_cost'] = cost if start == 0 else out['clearance_cost'] + cost
        for key in ('objective', 'task_return', 'recovery_mode_fraction', 'style_score'):
            term = result[key].detach() * (end - start)
            out[key] = term if start == 0 else out[key] + term
        del result, part
    for key in ('objective', 'task_return', 'recovery_mode_fraction', 'style_score'):
        out[key].div_(batch)
    return out

"""Gradient accumulation keeps reference effective batches within GPU memory."""
import math
import torch


def learning_rate(base, update, decay_updates=250000):
    t=min(max(update,0),decay_updates)/decay_updates
    return base*(.03+.97*.5*(1+math.cos(math.pi*t)))


def world_model_update(model, optimizer, window, loss_fn, microbatch, return_stats=False):
    batch=window['action'].shape[0]
    optimizer.zero_grad(set_to_none=True)
    losses=[]
    stats_list=[]
    for start in range(0,batch,microbatch):
        end=min(start+microbatch,batch)
        w=(end-start)/batch
        part={k:v[start:end] for k,v in window.items()}
        out=loss_fn(part)
        loss=out[0]
        (loss*w).backward()
        losses.append(loss.detach()*w)
        if return_stats:
            stats_list.append(out[1]*w)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    total_loss=torch.stack(losses).sum()
    if return_stats:
        return total_loss,torch.stack(stats_list).sum(0)
    return total_loss


def accumulate_imagination(engine, starts, actor, microbatch):
    batch=starts['state'].shape[0]
    pieces=[]
    for start in range(0,batch,microbatch):
        end=min(start+microbatch,batch)
        r=engine({k:v[start:end] for k,v in starts.items()})
        (-r['objective']*((end-start)/batch)).backward()
        pieces.append((end-start,{k:v.detach() for k,v in r.items()}))
    out={}
    for key in ('critic_inputs','rewards','continuations','imagined_actions'):
        out[key]=torch.cat([r[key] for _,r in pieces],dim=1)
    for key in ('objective','task_return','recovery_mode_fraction','style_score'):
        out[key]=sum(count*r[key] for count,r in pieces)/batch
    return out

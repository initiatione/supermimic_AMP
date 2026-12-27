"""Compiled world-model rollout and differentiable AMP/recovery rewards."""
from contextlib import nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from .p4 import TASK_KEYS,value_input
from .state import unpack
from .imagination import survival_weights, actor_extras
from .world_model import rollout_loss
from .normalization import TensorAMPNormalizer
from supermimic.mdp.amp import body_features


class FastP4:
    def __init__(self,wm,actor,normalizer,critic,heads,amp,features,
                 compile=False,precision='fp32',horizon=32,gamma=.99,v_max=None,
                 compile_mode='default',activation_checkpointing=False,chunk_size=8,compile_chunk=1,graph_safe=False, clearance=None, screen=False):
        self.wm,self.actor,self.normalizer,self.critic=wm,actor,normalizer,critic
        self.heads,self.amp,self.features=heads,amp,features
        self.precision,self.horizon,self.gamma,self.v_max=precision,horizon,gamma,v_max
        self.clearance, self.screen = clearance, screen
        self.compile_mode=compile_mode
        self.activation_checkpointing=bool(activation_checkpointing)
        self.graph_safe=graph_safe
        self.chunk_size=compile_chunk if compile and compile_chunk>1 else max(1,int(chunk_size))
        self.wm.mlp_dtype=torch.bfloat16 if precision=='bf16' else None
        self.critic.mlp_dtype=self.wm.mlp_dtype
        self._pass_obs_context=bool(getattr(heads,'joint_pos_biased',False))
        if not isinstance(amp.normalizer,TensorAMPNormalizer):
            amp.normalizer=TensorAMPNormalizer(amp.normalizer,amp.device)
        # Collection/evaluation keep highest precision; training math is set by runner.
        self.step=self._step;self.reward=self._reward;self.wm_loss=self._wm_loss
        self.wm_loss_and_stats=self._wm_loss_and_stats
        self.chunk_fn=self._run_chunk
        if compile:
            if compile_chunk>1:
                self.chunk_fn=torch.compile(self._run_chunk,fullgraph=True,mode=compile_mode)
            else:
                self.step=torch.compile(self._step,fullgraph=True,mode=compile_mode)
            self.reward=torch.compile(self._reward,fullgraph=True,mode=compile_mode)
            self.wm_loss=torch.compile(self._wm_loss,fullgraph=True,mode=compile_mode)
            self.wm_loss_and_stats=torch.compile(self._wm_loss_and_stats,fullgraph=True,mode=compile_mode)

    def autocast(self):
        return torch.autocast('cuda',dtype=torch.bfloat16) if self.precision=='bf16' else nullcontext()

    def _step(self,state,history,previous,context,task,rand_u=None):
        command=self.heads.command(state,task)
        obs=self.normalizer(history.flatten(1))
        with self.autocast():
            action=self.actor(obs).float()
        ns,contact=self.wm(state,action,context)
        next_task,delayed,terminated,timeout,cont=self.heads.advance(ns,task)
        next_command=self.heads.command(ns,next_task)
        if self._pass_obs_context:
            next_obs=self.heads.noisy_observation(ns,action,next_command,rand_u=rand_u,context=context)
        else:
            next_obs=self.heads.noisy_observation(ns,action,next_command,rand_u=rand_u)
        history=torch.cat((history[:,1:],next_obs[:,None]),1)
        return ns,history,action,next_task,command,delayed,timeout,cont,contact

    def _run_chunk(self,state,history,previous,context,rand_u_chunk,*task_vals):
        task=dict(zip(TASK_KEYS,task_vals,strict=True))
        states_c,actions_c,prevs_c,commands_c=[],[],[],[]
        modes_c,timeouts_c,conts_c,contacts_c=[],[],[],[]
        tasks_c={k:[] for k in TASK_KEYS}
        for t in range(rand_u_chunk.shape[0]):
            ns,history,action,next_task,command,delayed,timeout,cont,contact=self.step(
                state,history,previous,context,task,rand_u=rand_u_chunk[t])
            states_c.append(ns);actions_c.append(action);prevs_c.append(previous);commands_c.append(command)
            modes_c.append(delayed);timeouts_c.append(timeout);conts_c.append(cont);contacts_c.append(contact)
            for k in TASK_KEYS:
                tasks_c[k].append(next_task[k])
            state,previous,task=ns,action,next_task
        stack=torch.stack
        return (state,history,previous,*(task[k] for k in TASK_KEYS),
                stack(states_c),stack(actions_c),stack(prevs_c),stack(commands_c),
                stack(modes_c),stack(timeouts_c),stack(conts_c),stack(contacts_c),
                *(stack(tasks_c[k]) for k in TASK_KEYS))

    def _reward(self,states,actions,previous,commands,delayed,timeout,cont,contacts,reference,is_heading_env):
        # A single FK on H+1 states supplies both AMP endpoints and all task terms.
        h,b=actions.shape[:2]
        fk=self.heads.kin(unpack(states.flatten(0,1)))
        feature=body_features(*fk,self.features.bodies,self.features.anchor).reshape(h+1,b,-1)
        next_fk=tuple(x.reshape(h+1,b,*x.shape[1:])[1:].flatten(0,1) for x in fk)
        death=torch.where(timeout,torch.zeros_like(cont),1-cont)
        flat=lambda x:x.flatten(0,1)
        terms=self.heads.reward_terms(flat(states[:-1]),flat(states[1:]),flat(actions),flat(previous),flat(commands),
                                     flat(delayed),flat(death),flat(contacts),kinematics=next_fk)
        if getattr(self.heads, 'straight_tracking', False):
            terms['straight'] = -flat(self.heads.straight_cost(states, commands, delayed, reference, is_heading_env))
        # Geometry remains FP32 even when MLP matmuls use BF16.
        with self.autocast():
            reward,score=self.amp.reward(flat(feature[:-1]),flat(feature[1:]),self.heads.dt*sum(terms.values()))
        cost = None if self.clearance is None else self.clearance(next_fk, flat(delayed)).reshape(h, b)
        return reward.float().reshape(h, b), score.float().reshape(h, b), cost

    def _wm_loss(self,window):
        return rollout_loss(self.wm,window)

    def _wm_loss_and_stats(self,window):
        return rollout_loss(self.wm,window,return_groups=True)

    def __call__(self, starts, *, screen_only=False):
        state=starts['state'][:,0];history=starts['task/observation_history'][:,0]
        previous=starts['task/previous_action'][:,0];context=starts['context'][:,0]
        task={k:starts['task/'+k][:,0] for k in TASK_KEYS}
        n_task=len(TASK_KEYS)
        rand_u=torch.rand((self.horizon,len(state),history.shape[-1]),device=state.device,dtype=state.dtype)
        states_chunks=[state[None]];actions_chunks=[];prevs_chunks=[];commands_chunks=[]
        modes_chunks=[];timeouts_chunks=[];conts_chunks=[];contacts_chunks=[]
        tasks_chunks={k:[task[k][None]] for k in TASK_KEYS}
        for s in range(0,self.horizon,self.chunk_size):
            e=min(s+self.chunk_size,self.horizon)
            args=(state,history,previous,context,rand_u[s:e],*(task[k] for k in TASK_KEYS))
            if self.activation_checkpointing and torch.is_grad_enabled():
                out=checkpoint(self.chunk_fn,*args,use_reentrant=False,preserve_rng_state=False)
            else:
                out=self.chunk_fn(*args)
            state,history,previous=out[0],out[1],out[2]
            task=dict(zip(TASK_KEYS,out[3:3+n_task],strict=True))
            off=3+n_task
            states_chunks.append(out[off]);actions_chunks.append(out[off+1])
            prevs_chunks.append(out[off+2]);commands_chunks.append(out[off+3])
            modes_chunks.append(out[off+4]);timeouts_chunks.append(out[off+5])
            conts_chunks.append(out[off+6]);contacts_chunks.append(out[off+7])
            for idx,k in enumerate(TASK_KEYS):
                tasks_chunks[k].append(out[off+8+idx])
        cat=lambda xs: xs[0] if len(xs)==1 else torch.cat(xs,dim=0)
        if screen_only:
            from .scenario import imagined_risk
            return imagined_risk(cat(conts_chunks), cat(modes_chunks), cat(timeouts_chunks))
        states=cat(states_chunks);actions=cat(actions_chunks);prevs=cat(prevs_chunks);commands=cat(commands_chunks)
        modes=cat(modes_chunks);timeouts=cat(timeouts_chunks);continuations=cat(conts_chunks);contacts=cat(contacts_chunks)
        rewards, scores, cost = self.reward(
            states,actions,prevs,commands,modes,timeouts,continuations,contacts,
            starts['task/heading_target'][:, 0], starts['task/is_heading_env'][:, 0])
        alive=survival_weights(continuations,self.graph_safe)
        weights=torch.cat((torch.ones_like(alive[:1]),alive[:-1]),0)
        discounts=self.gamma**torch.arange(self.horizon,device=state.device,dtype=state.dtype)[:,None]
        total=(discounts*weights*rewards).sum(0)
        terminal=value_input(self.wm,state,previous,context,self.heads.command(state,task),task,self.heads)
        value=self.critic(terminal)
        with torch.no_grad():
            all_tasks={k:cat(tasks_chunks[k])[:-1].flatten(0,1) for k in TASK_KEYS}
            all_context=context[None].expand(self.horizon,-1,-1).flatten(0,1)
            inputs=value_input(self.wm,states[:-1].flatten(0,1),prevs.flatten(0,1),all_context,
                               commands.flatten(0,1),all_tasks,self.heads).reshape(self.horizon,len(state),-1)
            x=torch.cat((inputs,terminal.detach()[None]),0)
        if self.v_max is not None:
            value=value.clamp(max=self.v_max)
        bootstrap=self.gamma**self.horizon*alive[-1]*value
        objective = total + bootstrap
        objective, extra = actor_extras(
            objective, discounts, weights, cost, self.screen, continuations, modes, timeouts)
        return {**extra, 'objective':objective.mean(),'task_return':total.mean(),
                'critic_inputs':x,'rewards':rewards,'continuations':continuations,
                'imagined_actions':actions.detach(),
                'recovery_mode_fraction':modes.float().mean(),'style_score':scores.mean()}

"""WMRL training: real collection, world-model fitting and imagined policy updates.

Resume restores learning state/RNG, then starts fresh episodes and refills replay.
It does not claim bitwise continuation of simulator internal/contact state.
"""
import argparse,copy,json,time,random,os
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from supermimic.adapters.mjlab import CaptureEnv
from supermimic.core.collection import OnlineCollection
from supermimic.core.replay import SequenceReplay
from supermimic.core.world_model import WorldModel, DYNAMICS_KEYS
from supermimic.core.imagination import ValueModel,freeze_parameters,update_critic,compute_v_max
from supermimic.core.optimizers import build_optimizer,set_lr,restore_optimizer
from supermimic.core.profiling import StageTimer
from supermimic.core.sim_context import extract_action_scale_offset
from supermimic.core.reset_sampling import DualPoolReturnSampler
from supermimic.core.cuda_graph import CapturedUpdate,graph_state
from supermimic.core.p4 import START_KEYS, sample_starts
from supermimic.core.fast import FastP4
from supermimic.core.checkpoint import AsyncCheckpointer,atomic_link_or_copy,rng_state,restore_rng,sha256
from supermimic.mdp.amp import AMPFeatures,DifferentiableAMP,DiscriminatorUpdates
from supermimic.mdp.recovery import RecoveryHeads
from supermimic.core.policy import ROOT, load_policy, create_policy, warm_start_actor_from_checkpoint
from supermimic.core.bootstrap import fit_initial_statistics, pretrain, exploration_std
from supermimic.core.logging import progress
from supermimic.core.batching import world_model_update, accumulate_imagination, learning_rate

DEFAULTS={'flat_skills':'off', 'straight_command_share':0., 'heading_hold_weight':0., 'straight_lateral_weight':0., 'yaw_rate_std':0., 'clearance_weight':0., 'clearance_margin':0.03, 'clearance_recovery_scale':0.25,
          'review_share':0., 'wm_review_share':0., 'reset_review_share':0.,
          'scenario_screen_every':0, 'scenario_screen_batch':128, 'wm_switch_update':0, 'wm_late_batches':4,
          'num_envs':4090,'batch_size':4096,'wm_batch_size':2048,'buffer_steps':256,'warmup_steps':64,
          'horizon':32,'utd':.4,'wm_batches':10,'critic_epochs':5,'critic_minibatches':4,
          'wm_pretrain_updates':500,'wm_width':2048,'exploration_initial':.1,'exploration_final':.01,'exploration_decay_updates':10000,
          'holdout_fraction':0.0,
          'wm_microbatch':2048,'actor_microbatch':4096,'lr_decay_updates':250000,
          'gamma':.99,'gae_lambda':.95,'actor_lr':2e-4,'discriminator_lr':1e-5,'precision':'bf16',
          'dynamics_mode':'gencoord','wm_loss_mode':'bryson','optimizer':'muon',
          'context_mode':'compact','reset_sampling':'return','scale_actions':True,'encoder_bias_obs':True,
          'actor_layer_norm':True,'actor_hidden_dims':'512,256,128',
          'critic_value_clamp':-1.0,'critic_layer_norm':True,
          'cuda_graphs':False,'compile_mode':'default','activation_checkpointing':False,
          'async_checkpoint':True,'slim_replay':True,'actor_warmup_updates':0,
          'seed':42,'compile':True,'compile_chunk':1,'profile_stages':False,'wm_batch_muon':False,'physics_graph':False,'collection_graphs':False}
LEGACY_RESUME_DEFAULTS={'batch_size':1024,'actor_microbatch':1024,'precision':'fp32','dynamics_mode':'local_increment',
                        'wm_loss_mode':'delta_std','optimizer':'adam','context_mode':'full',
                        'reset_sampling':'uniform','scale_actions':False,'encoder_bias_obs':False,
                        'actor_layer_norm':False,'actor_hidden_dims':'512,256,128',
                        'exploration_final':.1,'exploration_decay_updates':5000,'holdout_fraction':0.25,
                        'critic_value_clamp':0.0,'critic_layer_norm':False,
                        'cuda_graphs':False,'compile_mode':'default','activation_checkpointing':False,
                        'async_checkpoint':True,'slim_replay':True}
_ALLOWED_RESUME_OVERRIDES=(
    'batch_size','wm_microbatch','actor_microbatch','precision','compile','compile_mode',
    'horizon','exploration_initial','exploration_final','exploration_decay_updates',
    'reset_sampling','critic_value_clamp','cuda_graphs','activation_checkpointing','async_checkpoint','slim_replay',
    'actor_warmup_updates','compile_chunk','profile_stages','wm_batch_muon','physics_graph','collection_graphs'
)


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    from supermimic.cli import SUPPORTED_TASKS
    p.add_argument('--task', choices=SUPPORTED_TASKS, default=None)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--resume',type=Path);p.add_argument('--init-policy',type=Path,default=None);p.add_argument('--device',default='cuda:0')
    p.add_argument('--checkpoint-every',type=int,default=1000);p.add_argument('--log-every',type=int,default=50)
    p.add_argument('--resume-refill-steps',type=int,default=32)
    p.add_argument('--evaluate',action='store_true',help='Evaluate this policy in real simulation without a baseline checkpoint')
    p.add_argument('--bootstrap-only',action='store_true',help='Run model warmup, save last.pt, then stop before actor training')
    p.add_argument('--test-seeds',nargs='+',type=int,default=None)
    p.add_argument('--seconds',type=int,default=20)
    for key,value in DEFAULTS.items():
        if isinstance(value,bool):p.add_argument('--'+key.replace('_','-'),action=argparse.BooleanOptionalAction,default=None)
        else:p.add_argument('--'+key.replace('_','-'),type=type(value),default=None)
    p.add_argument('--logger',choices=['tensorboard'],default='tensorboard')
    p.add_argument('--checkpoint-prefix',choices=['actor','model'],default='actor')
    p.add_argument('--terminal-format',choices=['pretty','json'],default='pretty')
    a=p.parse_args(argv);checkpoint=None
    if a.resume:
        checkpoint=torch.load(a.resume,map_location='cpu',weights_only=False)
        if checkpoint.get('fast_schema')!=3 or checkpoint.get('initialization') not in ('scratch', 'warm_start'):
            p.error('Resume needs a WMRL training checkpoint (fast_schema=3); legacy policies remain usable for playback/export')
    wm_loss_supplied = a.wm_loss_mode is not None
    for key,default in DEFAULTS.items():
        legacy_default = LEGACY_RESUME_DEFAULTS.get(key, default)
        # Replay the measured microbatch sizes unless explicitly overridden.
        prior = checkpoint['config'].get(key, legacy_default) if checkpoint else default
        if key == 'profile_stages':
            prior = False
        supplied=getattr(a,key)
        if checkpoint and supplied is not None and supplied!=prior and key not in _ALLOWED_RESUME_OVERRIDES:
            p.error(f'Resume config mismatch for {key}: {supplied} != {prior}')
        setattr(a,key,prior if supplied is None else supplied)
    if not checkpoint and not wm_loss_supplied and a.dynamics_mode == 'local_increment':
        a.wm_loss_mode = 'delta_std'
    previous_task=checkpoint['config'].get('task_id','Unitree-G1-AMP-Flat') if checkpoint else 'Unitree-G1-AMP-Flat'
    if checkpoint and a.task is not None and a.task!=previous_task:p.error('Resume task mismatch')
    a.task=a.task or previous_task
    if a.flat_skills not in ('off', 'mix', 'balanced', 'tracking', 'joint'):
        p.error('flat-skills: off, mix, balanced, tracking, joint')
    if a.flat_skills == 'joint' and a.reset_sampling != 'return':
        p.error('Joint recovery requires return-based reset bins')
    if a.flat_skills != 'off':
        if not a.task.endswith('-AMP-Flat'):
            p.error('Flat skills require AMP Flat')
        if any((a.straight_command_share, a.review_share, a.wm_review_share,
                a.reset_review_share, a.scenario_screen_every)):
            p.error('Flat skills replace straight-only and failure-based sampling')
    straight_weights = (a.heading_hold_weight, a.straight_lateral_weight)
    if not all(0 <= weight < float('inf') for weight in straight_weights):
        p.error('Straight tracking weights must be finite and nonnegative')
    if not 0 <= a.straight_command_share <= 1:
        p.error('straight-command-share must be in [0,1]')
    if (any(straight_weights) or a.straight_command_share) and '-AMP-' not in a.task:
        p.error('Straight tracking requires an AMP task')
    if not np.isfinite(a.yaw_rate_std) or a.yaw_rate_std < 0:
        p.error('yaw-rate-std must be finite and nonnegative (0 uses task defaults)')
    if a.yaw_rate_std and '-AMP-' not in a.task:
        p.error('yaw-rate-std requires an AMP task')
    shares = (a.review_share, a.wm_review_share, a.reset_review_share)
    if a.scenario_screen_every < 0 or a.scenario_screen_batch < 1:
        p.error('Scenario screening needs a nonnegative interval and a positive batch size')
    if a.scenario_screen_every and not any(shares):
        p.error('Enable at least one review consumer for scenario screening')
    if not (all(0 <= x < 1 for x in shares) and 0 <= a.clearance_recovery_scale <= 1
            and 0 <= a.clearance_weight < float('inf') and 0 < a.clearance_margin < float('inf')):
        p.error('Check review share [0,1), recovery scale [0,1], weight >= 0 and margin > 0')
    if (any(shares) or a.clearance_weight) and '-AMP-' not in a.task:
        p.error('Leg clearance and scenario review require an AMP task')
    if a.wm_switch_update < 0 or a.wm_late_batches < 1:
        p.error('WM switch update must be nonnegative and late batches positive')
    if a.evaluate and a.task not in ('Unitree-G1-AMP-Flat', 'EngineAI-T800-AMP-Flat'):p.error('Fixed recovery evaluation supports AMP Flat only')
    if a.test_seeds is None:a.test_seeds=[a.seed]
    if a.precision not in ('fp32','tf32','bf16'):p.error('precision: fp32, tf32 or bf16')
    if a.dynamics_mode not in ('gencoord','local_increment'):p.error('dynamics_mode: gencoord or local_increment')
    if a.wm_loss_mode not in ('bryson','delta_std'):p.error('wm_loss_mode: bryson or delta_std')
    if a.optimizer not in ('muon','adam'):p.error('optimizer: muon or adam')
    if a.context_mode not in ('compact','full'):p.error('context_mode: compact or full')
    if a.reset_sampling not in ('return','uniform'):p.error('reset_sampling: return or uniform')
    if a.compile_mode not in ('default','max-autotune-no-cudagraphs','reduce-overhead'):
        p.error('compile_mode: default, max-autotune-no-cudagraphs or reduce-overhead')
    if a.wm_batch_muon and a.optimizer != 'muon':
        p.error('--wm-batch-muon requires --optimizer muon')
    if a.compile_chunk < 1 or (a.compile_chunk > 1 and not a.compile):
        p.error('Use a positive --compile-chunk and enable compilation for multi-step chunks')
    if a.profile_stages and (a.cuda_graphs or not a.device.startswith('cuda')):
        p.error('--profile-stages requires CUDA with --no-cuda-graphs for per-operation events')
    if a.cuda_graphs and a.compile and a.compile_mode == 'reduce-overhead':
        p.error('--cuda-graphs cannot be combined with --compile-mode reduce-overhead')
    try:
        actor_hidden = tuple(int(x) for x in str(a.actor_hidden_dims).split(',') if x.strip())
    except ValueError:
        actor_hidden = ()
    if not actor_hidden or min(actor_hidden) < 1:
        p.error('actor_hidden_dims must be comma-separated positive integers (e.g. 512,256,128)')
    if not (0.0 <= a.holdout_fraction < 0.9):
        p.error('holdout_fraction must be in [0.0, 0.9)')
    if a.num_envs<16 or a.batch_size<8 or a.wm_batch_size<1:p.error('Need >=16 envs, >=8 actor batch, positive WM batch')
    if a.horizon<1 or a.buffer_steps<max(a.horizon,8) or a.warmup_steps<max(a.horizon,8):p.error('Buffer/warmup must fit rollout windows')
    if min(a.updates,a.wm_batches,a.critic_epochs,a.critic_minibatches,a.checkpoint_every,a.log_every)<1 or a.utd<=0:p.error('Counts and UTD must be positive')
    if a.wm_pretrain_updates<1 or a.wm_width<1:p.error('Need positive model warmup and model width')
    if not (0<=a.exploration_final<=a.exploration_initial<10) or a.exploration_decay_updates<1:p.error('Require 0 <= final exploration <= initial exploration < 10 and positive decay duration')
    if min(a.wm_microbatch,a.actor_microbatch,a.lr_decay_updates)<1:p.error('Microbatches and learning-rate schedule must be positive')
    if checkpoint and a.updates<=checkpoint['update']:p.error('--updates is total target, must exceed saved update')
    return a,checkpoint


def main(argv=None,env_cfg=None,compatibility_config=None):
    a,resume=arguments(argv);a.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','4')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config['resume_semantics']='restore learning state and RNG; start fresh simulator episodes and refill replay'
    config['task_id']=a.task
    learned_task=a.task not in ('Unitree-G1-AMP-Flat', 'EngineAI-T800-AMP-Flat')
    use_amp='-AMP-' in a.task
    config['task_model']='learned observation/reward/termination' if learned_task else 'analytic AMP/recovery'
    config['task']='WMRL scratch; startup DR on, random interval pushes off'
    config['initialization']='scratch; no pretrained policy, world model or teacher'
    config['init_policy'] = resume['config'].get('init_policy') if resume else config['init_policy']
    initialization = 'warm_start' if config['init_policy'] else 'scratch'
    if config['init_policy']:
        config['initialization'] = 'actor and proprioceptive normalizer warm start'
        config['task'] = config['task'].replace('scratch', 'warm start')
    config['normalization']='online train-partition actor/WM statistics; independent imagined-input critic statistics; frozen only during BPTT'
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    env_signature=None
    if compatibility_config is not None:
        from mjlab.utils.os import dump_yaml
        for name in ('env','agent'):dump_yaml(a.output/'params'/f'{name}.yaml',compatibility_config[name])
        env_signature=sha256(a.output/'params'/'env.yaml')
    if resume and resume.get('compatibility_env_signature') is not None:
        if env_signature!=resume['compatibility_env_signature']:
            raise ValueError('Resume environment config differs; use the same scripts/train.py env options')
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    torch.set_float32_matmul_precision('high' if a.precision in ('tf32','bf16') else 'highest')
    ck=resume
    from supermimic.core.task_model import TaskWorldModel, TaskHeads, TaskImagination
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from supermimic.cli import apply_encoder_bias_obs_cfg, configure_defaults
    rl_cfg=load_rl_cfg(a.task)
    if env_cfg is None:
        cfg,rl_cfg=configure_defaults(a.task,load_env_cfg(a.task),rl_cfg)
    else:cfg=copy.deepcopy(env_cfg)
    if a.straight_command_share or a.flat_skills != 'off':
        from supermimic.adapters.straight_command import StraightPracticeCfg
        twist = cfg.commands['twist']
        if not all(lo <= 0 <= hi for lo, hi in (twist.ranges.lin_vel_y, twist.ranges.ang_vel_z)):
            raise ValueError('Straight practice requires zero lateral velocity and yaw rate in range')
        cfg.commands['twist'] = StraightPracticeCfg(**vars(twist))
    track_straight = bool(a.flat_skills != 'off' or a.straight_command_share or a.heading_hold_weight or a.straight_lateral_weight)
    if track_straight:
        from src.tasks.amp_loco.mdp.rewards import straight_command_mask
    if a.heading_hold_weight or a.straight_lateral_weight:
        cfg.rewards['track_anchor_linear_velocity'].params.update(
            heading_hold_weight=a.heading_hold_weight, straight_lateral_weight=a.straight_lateral_weight)
    if a.yaw_rate_std:
        cfg.rewards['track_anchor_angular_velocity'].params['yaw_rate_std'] = a.yaw_rate_std
    apply_encoder_bias_obs_cfg(cfg, bool(a.encoder_bias_obs))
    cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    env=CaptureEnv(cfg=cfg,device=a.device)
    env.learned_task=learned_task
    env.minimal_labels=bool(a.slim_replay)
    env.skip_terminal_next_task=bool(a.slim_replay and not learned_task)
    start_time=time.perf_counter()
    start_update=ck['update'] if resume else 0
    actor_updates=ck.get('actor_updates',ck['update']) if resume else 0
    bootstrap=ck.get('bootstrap',{}) if resume else {}
    writer=None;collector=None
    checkpointer=AsyncCheckpointer(enabled=a.async_checkpoint)
    is_cuda=str(a.device).startswith('cuda')
    try:
        if a.logger=='tensorboard':
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(log_dir=str(a.output))
        env.reset(seed=a.seed)
        actor_hidden=tuple(int(x) for x in str(a.actor_hidden_dims).split(',') if x.strip())
        policy,norm=load_policy(a.resume,a.device) if resume else create_policy(
            a.device,env.obs_buf['actor'].shape[-1],env.obs_buf['critic'].shape[-1],env.action_manager.action.shape[-1],
            actor_layer_norm=a.actor_layer_norm,actor_hidden_dims=actor_hidden)
        warm_start_frames = None
        if not resume and a.init_policy is not None:
            hist_len = cfg.observations['actor'].history_length
            src_f, dst_f = warm_start_actor_from_checkpoint(policy, norm, a.init_policy, history_length=hist_len)
            warm_start_frames = (src_f, dst_f, hist_len)
            print(f'[SuperMimic] Warm-started actor & proprio normalizer from {a.init_policy} (frame {src_f} -> {dst_f}, zero-init extra channels)', flush=True)
        heads=TaskHeads(env) if learned_task else RecoveryHeads(env)
        features=AMPFeatures(env,rl_cfg) if use_amp else None
        amp=DifferentiableAMP(ck,a.device,feature_dim=len(features.bodies)*15) if use_amp else None
        motion_dir=(Path(rl_cfg.amp_motion_files) if rl_cfg is not None and getattr(rl_cfg,'amp_motion_files','')
                    else ROOT/'src/assets/motions/g1/amp')
        experts=features.experts(motion_dir,a.device,heads.dt) if use_amp else None
        model_class=TaskWorldModel if learned_task else WorldModel
        allowed_keys=(set(getattr(model_class,'replay_keys',DYNAMICS_KEYS))|set(START_KEYS)) if a.slim_replay else None
        use_review = bool(a.review_share or a.wm_review_share or a.reset_review_share)
        if use_review and allowed_keys is not None:
            allowed_keys.add('task/scene')
            if a.reset_review_share:
                allowed_keys.add('task/reviewed')
        if resume:
            wm=model_class(**ck['architecture']).to(a.device);wm.load_state_dict(ck['world_model'])
            replay=(SequenceReplay.from_state_dict(ck['replay'],a.device) if 'replay' in ck
                    else SequenceReplay(a.buffer_steps,a.num_envs,a.device,
                                        allowed_keys=allowed_keys,causal_obs_history=a.slim_replay))
            train_ids,holdout=ck['train_ids'],ck['holdout_ids']
        else:
            replay=SequenceReplay(a.buffer_steps,a.num_envs,a.device,
                                  allowed_keys=allowed_keys,causal_obs_history=a.slim_replay)
            if a.holdout_fraction<=0.0:
                train_ids,holdout=list(range(a.num_envs)),[]
            else:
                partition=torch.randperm(a.num_envs,generator=torch.Generator().manual_seed(a.seed)).tolist()
                n_hold=max(1,min(a.num_envs-1,round(a.num_envs*a.holdout_fraction)))
                n_train=a.num_envs-n_hold
                train_ids,holdout=partition[:n_train],partition[n_train:]
        return_sampler=DualPoolReturnSampler(env,gamma=a.gamma) if a.reset_sampling=='return' else None
        if resume and return_sampler is not None and ck.get('return_sampler'):
            return_sampler.load_state_dict(ck['return_sampler'])
        active_sampler=return_sampler if (return_sampler is not None and return_sampler.active) else None
        collector=OnlineCollection(env,policy,norm,replay,action_noise=exploration_std(
            start_update,a.exploration_initial,a.exploration_final,a.exploration_decay_updates),
            statistics_ids=train_ids,context_mode=a.context_mode,return_sampler=active_sampler)
        review = None
        if use_review:
            from supermimic.core.scenario import ScenarioReview
            review = collector.review = ScenarioReview(env, train_ids, a.review_share, a.wm_review_share)
            if a.reset_review_share:
                from supermimic.core.active_curriculum import ScenarioResets
                review.resets = ScenarioResets(env, review, a.reset_review_share)
            if resume:
                review.stats.copy_(ck['scenario_stats'])
        if hasattr(heads,'bind_context'):
            heads.bind_context(collector.collector.sim_context,context_mode=a.context_mode)
        print(f'[SuperMimic] Collecting initial replay: {a.num_envs} envs (train={len(train_ids)}, holdout={len(holdout)}); '
              f'context={a.context_mode} ({collector.collector.context_schema}); encoder_bias_obs={getattr(heads,"joint_pos_biased",a.encoder_bias_obs)}; '
              f'reset_sampling={a.reset_sampling} ({"active" if active_sampler else "uniform"}); slim_replay={a.slim_replay}; log directory: {a.output}',flush=True)
        if a.physics_graph:
            from supermimic.adapters.physics_graph import PhysicsGraph
            env.physics_graph = PhysicsGraph(env)
        if resume:
            # Network construction consumes RNG; restore only once construction is complete below.
            collector.total_steps=ck['collection_steps']
        else:
            collector.collect(a.warmup_steps,0)
            extra=dict(frame_dim=env.obs_buf['actor'].shape[-1]//cfg.observations['actor'].history_length,
                       history_length=cfg.observations['actor'].history_length) if learned_task else {}
            decimation=getattr(env.cfg,'decimation',4)
            substep_coeff=(decimation+1)/(2*decimation)
            action_scale,action_offset=extract_action_scale_offset(env) if a.scale_actions else (None,None)
            wm=model_class(replay.storage['action'].shape[-1],replay.storage['context'].shape[-1],
                          hidden=(a.wm_width,)*3,statistics_mode='running',
                          dynamics_mode=a.dynamics_mode,wm_loss_mode=a.wm_loss_mode,
                          dt=env.step_dt,substep_coeff=substep_coeff,
                          scale_actions=a.scale_actions,action_scale=action_scale,action_offset=action_offset,
                          **extra).to(a.device)
            fit_initial_statistics(wm,norm,replay,train_ids)
            if warm_start_frames is not None:
                src_f, dst_f, hist_len = warm_start_frames
                if dst_f > src_f:
                    # Populate appended height_scan normalizer stats from warmup replay without touching proprio stats.
                    sample_obs = replay.sample(min(8192, replay.size * len(train_ids)), 1, train_ids, ['task/observation_history'])['task/observation_history'][:, 0]
                    scan_flat = sample_obs[:, :, src_f:dst_f]  # (B, H, scan_dim)
                    scan_mean = scan_flat.mean(dim=0)  # (H, scan_dim)
                    scan_var = scan_flat.var(dim=0, unbiased=False).clamp_min(1e-4)
                    scan_std = scan_var.sqrt()
                    with torch.no_grad():
                        for f_idx in range(hist_len):
                            slc = slice(f_idx * dst_f + src_f, (f_idx + 1) * dst_f)
                            norm._mean[:, slc] = scan_mean[f_idx]
                            norm._var[:, slc] = scan_var[f_idx]
                            norm._std[:, slc] = scan_std[f_idx]
        collector.world_model=wm
        if a.collection_graphs:
            collector.enable_graphs()
        v_max=compute_v_max(env,a.gamma,amp,a.critic_value_clamp)
        config['critic_v_max']=v_max
        print(f'[SuperMimic] Dynamics={wm.dynamics_mode} ({wm.activation}, substep_coeff={wm.substep_coeff:.4f}, '
              f'scale_actions={wm.scale_actions}), WM_loss={wm.wm_loss_mode}, Optimizer={a.optimizer}, '
              f'Precision={a.precision}, Batch={a.batch_size} (micro={a.actor_microbatch}), '
              f'Actor_LN={a.actor_layer_norm} ({a.actor_hidden_dims}), Critic_LN={a.critic_layer_norm}, Critic_v_max={v_max}, '
              f'Explore={a.exploration_initial}->{a.exploration_final}@{a.exploration_decay_updates}, '
              f'Compile={a.compile} ({a.compile_mode}), ActCkpt={a.activation_checkpointing}, CUDA_graphs={a.cuda_graphs}, AsyncCkpt={a.async_checkpoint}',flush=True)
        critic=ValueModel(wm.input_mean.numel()+(0 if learned_task else 11),normalize=True,layer_norm=a.critic_layer_norm).to(a.device)
        engine_class=TaskImagination if learned_task else FastP4
        engine_extra={}
        if learned_task and use_amp and 'terrain_scan' in env.scene.sensors:
            analytic_heads=RecoveryHeads(env)
            analytic_heads.bind_context(collector.collector.sim_context,context_mode=a.context_mode)
            scan_sensor=env.scene['terrain_scan']
            offsets=getattr(scan_sensor,'_local_offsets',None)
            if offsets is not None:
                center_mask=offsets[:,:2].norm(dim=-1)<=0.15
                center_idx=torch.nonzero(center_mask,as_tuple=False).squeeze(-1)
                if center_idx.numel()==0:
                    center_idx=torch.tensor([scan_sensor.num_rays//2],device=a.device,dtype=torch.long)
            else:
                center_idx=torch.tensor([scan_sensor.num_rays//2],device=a.device,dtype=torch.long)
            engine_extra=dict(
                analytic_heads=analytic_heads,
                scan_max_distance=float(scan_sensor.cfg.max_distance),
                scan_center_idx=center_idx.to(a.device),
            )
            config['task_model'] = 'analytic proprioception/reward/termination and learned terrain scan'
            (a.output/'config.json').write_text(json.dumps(config,indent=2))
            print(f'[SuperMimic] Hybrid AMP-Rough imagination enabled: analytic proprio/rewards + learned height_scan ({len(center_idx)} center rays)',flush=True)
        if a.clearance_weight or review is not None:
            if learned_task and 'analytic_heads' not in engine_extra:
                raise ValueError('AMP Rough review and clearance need analytic terrain heads')
            engine_extra['screen'] = review is not None
        if a.clearance_weight:
            from supermimic.mdp.clearance import LegClearance
            recovery = engine_extra.get('analytic_heads', heads)
            bodies = recovery.kin.body_ids
            feet = [bodies[i] for i, _ in recovery.feet]
            engine_extra['clearance'] = LegClearance(
                env.sim.mj_model, bodies, feet, env.device, a.clearance_margin,
                a.clearance_weight * recovery.dt, a.clearance_recovery_scale)
        engine=engine_class(wm,policy.actor,norm,critic,heads,amp,features,
                            compile=a.compile,precision=a.precision,horizon=a.horizon,gamma=a.gamma,
                            v_max=v_max,compile_mode=a.compile_mode,
                            activation_checkpointing=a.activation_checkpointing,compile_chunk=a.compile_chunk,
                            graph_safe=a.cuda_graphs,**engine_extra)
        if learned_task:
            names=env.observation_manager._group_obs_term_names['actor']
            sizes=env.observation_manager._group_obs_term_dim['actor']
            phase_cfg=cfg.observations['actor'].terms.get('phase')
            engine.phase_period=phase_cfg.params['period'] if phase_cfg is not None else None
            engine.action_start=sum(int(np.prod(d)) for d in sizes[:names.index('actions')])//cfg.observations['actor'].history_length
        discriminator=(DiscriminatorUpdates(amp,features,experts,lr=a.discriminator_lr,
                                            compile=a.compile,compile_mode=a.compile_mode,precision=a.precision)
                       if use_amp else None)
        opt_wm=build_optimizer(wm,lr=2e-4,optimizer_type=a.optimizer,hidden_style='trunk_hidden',capturable=a.cuda_graphs,
                               batch_muon=a.wm_batch_muon)
        opt_actor=build_optimizer(policy.actor,lr=a.actor_lr,optimizer_type=a.optimizer,betas=(.9,.95),hidden_style='sequential_inner',capturable=a.cuda_graphs)
        opt_v=build_optimizer(critic,lr=2e-4,optimizer_type=a.optimizer,hidden_style='sequential_inner',capturable=a.cuda_graphs)
        if resume:
            critic.load_state_dict(ck['p4_critic'])
            restore_optimizer(opt_wm,ck['wm_optimizer']);restore_optimizer(opt_actor,ck['actor_optimizer'])
            restore_optimizer(opt_v,ck['critic_optimizer'])
            if use_amp:
                discriminator.optimizer.load_state_dict(ck['discriminator_optimizer'])
                experts.cursor=ck['expert_cursor'];discriminator.updates=ck['discriminator_updates']
            restore_rng(ck['rng'])
            collector.collect(max(a.resume_refill_steps,a.horizon,a.warmup_steps if 'replay' not in ck else 0),start_update)
        else:
            print('[SuperMimic] '+config['initialization']+'; pretraining world model'+(' and AMP' if use_amp else ''),flush=True)
            bootstrap=pretrain(wm,opt_wm,discriminator,collector,train_ids,holdout,
                               a.wm_pretrain_updates,a.wm_batch_size,a.log_every,writer,a.wm_batches,a.wm_microbatch,a.utd,
                               loss_fn=engine.wm_loss,precision=a.precision)
        if not resume:
            start_update=a.wm_pretrain_updates
            if not a.bootstrap_only and a.updates<=start_update:
                raise ValueError('Total iterations must exceed WM-only startup iterations')
        skills = recovery_skills = None
        if a.flat_skills != 'off':
            from supermimic.core.flat_skills import FlatSkills
            term = env.command_manager.get_term('twist')
            skills = term.skills = FlatSkills(term, train_ids, a.flat_skills)
            if resume:
                skills.error.copy_(ck['flat_error'])
                skills.counts.copy_(ck['flat_counts'])
            if a.flat_skills in ('tracking', 'joint'):
                collector.flat_skills = skills
            if a.flat_skills == 'joint':
                from supermimic.core.flat_skills import RecoverySkills
                if active_sampler is None or 'recovery' not in active_sampler.samplers:
                    raise ValueError('Joint recovery requires a fallen motion library')
                bins = active_sampler.samplers['recovery'].bin_count
                height = .8 if heads.is_t800 else .55
                recovery_skills = RecoverySkills(env, train_ids, bins, height)
                if resume:
                    recovery_skills.stats.copy_(ck['getup_stats'])
                    recovery_skills.refresh()
                env.recovery_skills = collector.recovery_skills = recovery_skills
        if a.straight_command_share:
            env.command_manager.get_term('twist').enable(train_ids, a.straight_command_share)
        if a.scenario_screen_every:
            from supermimic.core.active_curriculum import ScenarioBank
            review.bank = ScenarioBank(env, review, a.scenario_screen_batch)
            if resume:
                review.bank.load_state_dict(ck['scenario_bank'])
        if a.reset_review_share:
            env.scenario_resets = review.resets
            if resume and 'scenario_reset_totals' in ck:
                review.resets.totals.copy_(ck['scenario_reset_totals'])
        accumulator=ck.get('collection_accumulator',0.) if resume else 0.
        prior_wall=ck.get('training_wall_seconds',0.) if resume else 0.
        latest_metrics={};pending=[];timing_events=[];last_log=time.perf_counter();last_log_update=start_update
        last_collection_steps=collector.total_steps
        print(f'[SuperMimic] Training {start_update + 1}..{a.updates}; first update may compile kernels',flush=True)
        print(f'[Stats] Metrics are interval means (up to {a.log_every} updates); peak fields are interval maxima.',flush=True)
        def save_checkpoint(step):
            save_started=time.perf_counter()
            payload={'fast_schema':3,'schema_version':2,'initialization':initialization,'bootstrap':bootstrap,'config':config,'update':step,'actor_updates':actor_updates,
                     'model_state_dict':policy.state_dict(),'obs_norm_state_dict':norm.state_dict(),
                     'world_model':wm.state_dict(),'architecture':wm.architecture(),'p4_critic':critic.state_dict(),
                     'amp_normalization':amp.normalization_mode if use_amp else None,'discriminator_updates':discriminator.updates if use_amp else 0,
                     'discriminator_state_dict':amp.discriminator.state_dict() if use_amp else None,
                     'amp_normalizer':amp.normalizer.native() if use_amp else None,
                     'wm_optimizer':opt_wm.state_dict(),'actor_optimizer':opt_actor.state_dict(),
                     'critic_optimizer':opt_v.state_dict(),'discriminator_optimizer':discriminator.optimizer.state_dict() if use_amp else None,
                     'expert_cursor':experts.cursor if use_amp else 0,'rng':rng_state(),'train_ids':train_ids,'holdout_ids':holdout,
                     'return_sampler':collector.return_sampler.state_dict() if collector.return_sampler is not None else None,
                     'collection_steps':collector.total_steps,'collection_accumulator':accumulator,
                     'training_wall_seconds':prior_wall+time.perf_counter()-start_time,
                     'compatibility_env_signature':env_signature,
                     'sources':{}}
            if review is not None:
                payload['scenario_stats'] = review.stats.clone()
                if review.resets is not None:
                    payload['scenario_reset_totals'] = review.resets.totals.clone()
                if review.bank is not None:
                    payload['scenario_bank'] = review.bank.state_dict()
            if skills is not None:
                payload.update(flat_error=skills.error.clone(), flat_counts=skills.counts.clone())
            if recovery_skills is not None:
                payload['getup_stats'] = recovery_skills.stats.clone()
            primary=a.output/f'{a.checkpoint_prefix}_{step}.pt'
            checkpointer.save(payload,primary,a.output/'last.pt')
            mode='queued async' if a.async_checkpoint else 'saved'
            print(f'[Checkpoint] {mode} {primary.name} -> last.pt in {time.perf_counter()-save_started:.2f}s',flush=True)
            return primary
        if a.bootstrap_only:
            save_checkpoint(start_update)
            checkpointer.wait()
            summary={'status':'bootstrap_completed','bootstrap':bootstrap,'actor_updates':actor_updates,
                     'collection_steps':collector.total_steps,'elapsed_seconds':time.perf_counter()-start_time,
                     'resume_checkpoint':str(a.output/'last.pt')}
            (a.output/'training.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
            print(f'[SuperMimic] Bootstrap completed; resume checkpoint: {a.output / "last.pt"}',flush=True)
            return
        timer = StageTimer() if a.profile_stages else None

        def _wm_step(window):
            return world_model_update(wm, opt_wm, window, engine.wm_loss_and_stats,
                                      a.wm_microbatch, return_stats=True, timer=timer)

        def run_wm(windows):
            # PartyMimic replays a single optimizer step for each WM minibatch.
            # Copy metrics before replay overwrites them, preserving the full mean.
            losses, stats = [], []
            for window in windows:
                loss, groups = wm_step(window)
                losses.append(loss.clone() if a.cuda_graphs else loss)
                stats.append(groups.clone() if a.cuda_graphs else groups)
            return torch.stack(losses).mean(), torch.stack(stats).mean(0)

        def _run_actor(starts, freeze_actor=False):
            opt_wm.zero_grad(set_to_none=True);opt_v.zero_grad(set_to_none=True)
            if freeze_actor:
                with torch.no_grad():
                    rollout=accumulate_imagination(engine,starts,policy.actor,a.actor_microbatch,backward=False,keep_actions=False,timer=timer)
                return rollout,torch.zeros((),device=a.device)
            with freeze_parameters(wm,critic,*([amp.discriminator] if use_amp else [])):
                opt_actor.zero_grad(set_to_none=True)
                rollout=accumulate_imagination(engine,starts,policy.actor,a.actor_microbatch,backward=True,keep_actions=False,timer=timer)
                grad=torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1.)
                torch.nn.utils.clip_grad_value_(policy.actor.parameters(),.1)
                with timer.measure('actor_optimizer') if timer else nullcontext():
                    opt_actor.step()
            return rollout,grad.detach()

        def _run_critic(rollout):
            vloss,critic_metrics=update_critic(
                critic,opt_v,rollout,a.critic_epochs,a.critic_minibatches,
                return_tensor=True,gamma=a.gamma,lam=a.gae_lambda,return_metrics=True,
                v_max=v_max,compile_step=a.compile,compile_mode=a.compile_mode,update_norm=False)
            return dict(critic_loss=vloss,**critic_metrics)

        wm_step, run_actor, run_critic = _wm_step, _run_actor, _run_critic
        if a.cuda_graphs:
            policy_modules = [policy.actor, norm, wm, critic]
            if use_amp:
                policy_modules.extend([amp.discriminator, amp.normalizer])
            wm_step = CapturedUpdate(_wm_step, lambda: graph_state([wm], [opt_wm]))
            run_actor = CapturedUpdate(_run_actor, lambda: graph_state(policy_modules, [opt_actor]))
            run_critic = CapturedUpdate(_run_critic, lambda: graph_state([critic], [opt_v]))

        def train_critic(rollout):
            # RunningNorm uses a host count and must advance once on every replay.
            critic.norm.update(rollout['critic_inputs'])
            return run_critic({k: rollout[k] for k in ('critic_inputs', 'rewards', 'continuations')})

        wm_keys=getattr(wm,'replay_keys',DYNAMICS_KEYS)
        released_warmup = False
        last_primary=None
        freeze_until=(start_update+a.actor_warmup_updates) if (not resume and a.actor_warmup_updates>0) else 0
        if freeze_until>0:
            print(f'[SuperMimic] Freezing actor for {a.actor_warmup_updates} updates (steps {start_update+1}..{freeze_until}) to warm up critic & world model.',flush=True)
        for step in range(start_update+1,a.updates+1):
            freeze_actor=(step<=freeze_until)
            if review is not None and (review.bank is not None or review.resets is not None or review.wm_share):
                review.begin_update(step - a.wm_pretrain_updates, replay, train_ids, engine, a.scenario_screen_every)
            wm_batches = a.wm_late_batches if a.wm_switch_update and step >= a.wm_switch_update else a.wm_batches
            rate=learning_rate(a.actor_lr,step-1,a.lr_decay_updates)
            wm_rate=learning_rate(2e-4,step-1,a.lr_decay_updates)
            set_lr(opt_actor,rate)
            set_lr(opt_wm,wm_rate)
            set_lr(opt_v,wm_rate)
            accumulator+=1/a.utd;collect_steps=int(accumulator);accumulator-=collect_steps
            collector.action_noise=exploration_std(step-1,a.exploration_initial,a.exploration_final,a.exploration_decay_updates)
            if is_cuda:
                e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
                e2=torch.cuda.Event(enable_timing=True);e3=torch.cuda.Event(enable_timing=True)
                e4=torch.cuda.Event(enable_timing=True);e5=torch.cuda.Event(enable_timing=True)
                e6=torch.cuda.Event(enable_timing=True);e7=torch.cuda.Event(enable_timing=True)
                e0.record()
                collector.collect(collect_steps,step-1);e1.record()
                windows=replay.sample_prefix_batches(wm_batches,a.wm_batch_size,8,train_ids,wm_keys,review=review);e2.record()
                wm_loss,wm_stats=run_wm(windows)
                del windows  # release the full gather before actor allocation
                e3.record()
                metrics=discriminator.update(replay,train_ids,min(a.batch_size,a.wm_batch_size),return_tensors=True) if use_amp else {};e4.record()
                starts=sample_starts(replay,train_ids,heads,a.batch_size,a.horizon,review,focus_getup=recovery_skills is not None);e5.record()
                rollout,grad = _run_actor(starts, True) if freeze_actor else run_actor(starts)
                e6.record()
                critic_out = train_critic(rollout)
                e7.record()
                policy_out = dict(actor_gradient_norm=grad, imagined_return=rollout['task_return'],
                                  recovery_mode_fraction=rollout['recovery_mode_fraction'], **critic_out)
                if a.cuda_graphs:
                    # The captured outputs are overwritten on the next replay.
                    policy_out={k:v.clone() for k,v in policy_out.items()}

                if (a.cuda_graphs and not released_warmup and run_actor.captured
                        and run_critic.captured and wm_step.captured):
                    # Return transient gather and warmup blocks to Warp once.
                    torch.cuda.empty_cache()
                    released_warmup = True
                timing_events.append((e0,e1,e2,e3,e4,e5,e6,e7))
            else:
                t0=time.perf_counter();collector.collect(collect_steps,step-1)
                t1=time.perf_counter();windows=replay.sample_prefix_batches(wm_batches,a.wm_batch_size,8,train_ids,wm_keys,review=review)
                t2=time.perf_counter();wm_loss,wm_stats=run_wm(windows)
                t3=time.perf_counter();metrics=discriminator.update(replay,train_ids,min(a.batch_size,a.wm_batch_size),return_tensors=True) if use_amp else {}
                t4=time.perf_counter();starts=sample_starts(replay,train_ids,heads,a.batch_size,a.horizon,review,focus_getup=recovery_skills is not None)
                t5=time.perf_counter()
                rollout,grad=_run_actor(starts,freeze_actor=freeze_actor);t6=time.perf_counter()
                critic_out=train_critic(rollout);t7=time.perf_counter()
                policy_out=dict(actor_gradient_norm=grad,
                                imagined_return=rollout['task_return'].detach(),
                                recovery_mode_fraction=rollout['recovery_mode_fraction'].detach(),
                                **critic_out)
                timing_events.append((t0,t1,t2,t3,t4,t5,t6,t7))
            if review is not None:
                metrics.update(review.screen(starts['task/scene'][:, 0], rollout['scene_risk']))
            if a.clearance_weight:
                metrics['clearance_cost'] = rollout['clearance_cost'].clone()
            if track_straight:
                straight = straight_command_mask(starts['task/command'][:, 0], starts['task/is_heading_env'][:, 0])
                metrics['straight_start_fraction'] = straight.float().mean()
            del rollout, starts
            if not freeze_actor:
                actor_updates+=1
            if freeze_until>0 and step==freeze_until:
                print(f'[SuperMimic] Actor warmup complete at step {step}; unfreezing actor.',flush=True)
            metrics.update(policy_out)
            metrics.update(
                critic_norm_count=critic.norm.count.detach().float(),
                actor_lr=torch.tensor(rate,device=a.device),
                observation_norm_count=norm.count.detach().float(),
                wm_norm_count=wm.input_norm.count.detach().float(),
                exploration_std=torch.tensor(collector.action_noise,device=a.device),
                wm_loss=wm_loss,
                wm_physics_loss=wm_stats[0],
                wm_aux_loss=wm_stats[1],
                wm_mse_root_pos=wm_stats[2],
                wm_mse_root_ori=wm_stats[3],
                wm_mse_joint_pos=wm_stats[4],
                wm_mse_joint_vel=wm_stats[5],
            )
            if collector.return_sampler is not None:
                metrics.update(collector.return_sampler.metrics())
            pending.append(metrics)
            if step%a.log_every==0 or step==a.updates:
                keys=list(metrics);matrix=torch.stack([torch.stack([r[k] for k in keys]) for r in pending])
                values=matrix.mean(0)
                for i,key in enumerate(keys):
                    if key.endswith('_abs_max'):values[i]=matrix[:,i].amax()
                    if key.startswith('scene_reset_') or key in ('scene_bank_slots', 'scene_probes'):
                        values[i] = matrix[-1, i]
                values=values.cpu().tolist()
                if is_cuda:
                    torch.cuda.synchronize(a.device)
                    n_ev=len(timing_events)
                    t_collect=sum(e0.elapsed_time(e1) for e0,e1,_,_,_,_,_,_ in timing_events)/n_ev
                    t_sample=sum(e1.elapsed_time(e2)+e4.elapsed_time(e5) for _,e1,e2,_,e4,e5,_,_ in timing_events)/n_ev
                    t_wm=sum(e2.elapsed_time(e3) for _,_,e2,e3,_,_,_,_ in timing_events)/n_ev
                    t_amp=sum(e3.elapsed_time(e4) for _,_,_,e3,e4,_,_,_ in timing_events)/n_ev
                    t_policy=sum(e5.elapsed_time(e6) for _,_,_,_,_,e5,e6,_ in timing_events)/n_ev
                    t_critic=sum(e6.elapsed_time(e7) for _,_,_,_,_,_,e6,e7 in timing_events)/n_ev
                else:
                    n_ev=len(timing_events)
                    t_collect=sum((t1-t0)*1e3 for t0,t1,_,_,_,_,_,_ in timing_events)/n_ev
                    t_sample=sum(((t2-t1)+(t5-t4))*1e3 for _,t1,t2,_,t4,t5,_,_ in timing_events)/n_ev
                    t_wm=sum((t3-t2)*1e3 for _,_,t2,t3,_,_,_,_ in timing_events)/n_ev
                    t_amp=sum((t4-t3)*1e3 for _,_,_,t3,t4,_,_,_ in timing_events)/n_ev
                    t_policy=sum((t6-t5)*1e3 for _,_,_,_,_,t5,t6,_ in timing_events)/n_ev
                    t_critic=sum((t7-t6)*1e3 for _,_,_,_,_,_,t6,t7 in timing_events)/n_ev
                timing_events.clear()
                elapsed=time.perf_counter()-last_log
                latest_metrics={'update':step,**dict(zip(keys,values)),'interval_seconds':elapsed,
                                'updates_per_second':(step-last_log_update)/elapsed,'collection_steps':collector.total_steps,
                                'transitions':collector.total_steps*a.num_envs,'first_interval_includes_compile':bool(a.compile and last_log_update==start_update),
                                'wm_batches':wm_batches,'interval_updates':step-last_log_update,'elapsed_seconds':prior_wall+time.perf_counter()-start_time,
                                'eta_seconds':(a.updates-step)*elapsed/(step-last_log_update),
                                'transitions_per_second':(collector.total_steps-last_collection_steps)*a.num_envs/elapsed,
                                'critic_loss_peak':float(matrix[:,keys.index('critic_loss')].amax()),
                                'actor_gradient_norm_peak':float(matrix[:,keys.index('actor_gradient_norm')].amax()),
                                'time_collect_ms':t_collect,'time_sample_ms':t_sample,'time_wm_ms':t_wm,
                                'time_amp_ms':t_amp,'time_policy_ms':t_policy,'time_critic_ms':t_critic}
                if is_cuda:
                    latest_metrics.update(peak_allocated_mib=torch.cuda.max_memory_allocated(a.device)/2**20,
                                          peak_reserved_mib=torch.cuda.max_memory_reserved(a.device)/2**20)
                if a.collection_graphs:
                    latest_metrics.update(graph_collect_policy=int(collector.policy_graph.captured),
                                          graph_collect_stats=int(collector.stats_graph.captured))
                if a.physics_graph:
                    latest_metrics['graph_physics'] = int(env.physics_graph.graph is not None)
                if timer:
                    latest_metrics.update(timer.flush(n_ev))
                if a.cuda_graphs:
                    latest_metrics.update(graph_wm=int(wm_step.captured), graph_actor=int(run_actor.captured),
                                          graph_critic=int(run_critic.captured))
                if a.reset_review_share:
                    pending_first = review.resets.active & (env.episode_length_buf == 0)
                    latest_metrics['scene_reset_pending'] = int(pending_first.sum())
                if skills is not None:
                    latest_metrics.update(skills.metrics())
                if recovery_skills is not None:
                    latest_metrics.update(recovery_skills.metrics())
                progress(latest_metrics,a.updates,a.terminal_format)
                last_collection_steps=collector.total_steps
                if writer is not None:
                    for key,value in latest_metrics.items():
                        if isinstance(value,(int,float)) and not isinstance(value,bool):writer.add_scalar('Train/'+key,value,step)
                    writer.flush()
                pending=[];last_log=time.perf_counter();last_log_update=step
            if step%a.checkpoint_every==0 or step==a.updates:
                last_primary=save_checkpoint(step)
        checkpointer.wait()
        if last_primary is not None:
            atomic_link_or_copy(last_primary,a.output/'actor_final.pt')
        summary={'status':'completed','initialization':initialization,'bootstrap':bootstrap,'config':config,
                 'elapsed_seconds':time.perf_counter()-start_time,'collection_steps':collector.total_steps,
                 'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(a.device) if is_cuda else 0,
                 'resumed_from_update':ck['update'] if resume else 0,'actor_updates':actor_updates,'resume_episode_boundary_checked':bool(resume),
                 'final_checkpoint':str(a.output/'actor_final.pt')}
        (a.output/'training.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        print(f'[SuperMimic] Completed {a.updates} updates. Final policy: {a.output / "actor_final.pt"}',flush=True)
    except Exception as error:
        failure={'status':'failed','error':str(error),'config':config,
                 'elapsed_seconds':time.perf_counter()-start_time}
        (a.output/'training.json').write_text(json.dumps(failure,indent=2,allow_nan=False))
        raise
    finally:
        checkpointer.close()
        env.close()
        if writer is not None:writer.close()
    if a.evaluate:
        from supermimic.evaluation.scratch import evaluate_checkpoint
        evaluate_checkpoint(a.output/'actor_final.pt',a.output/'evaluation.json',a.test_seeds,a.seconds,a.device)


if __name__=='__main__':main()

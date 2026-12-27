"""Configure the WMRL training entry point."""
from dataclasses import dataclass,asdict
from pathlib import Path
from typing import Literal
import torch
from mjlab.utils.os import get_checkpoint_path


SUPPORTED_TASKS = ('Unitree-G1-AMP-Flat', 'Unitree-G1-AMP-Rough',
                   'Unitree-G1-Flat', 'Unitree-G1-Rough',
                   'EngineAI-T800-AMP-Flat', 'EngineAI-T800-AMP-Rough')


@dataclass
class SuperMimicConfig:
    batch_size: int | None = None
    wm_batch_size: int = 2048
    buffer_steps: int = 256
    warmup_steps: int = 64
    horizon: int = 32
    wm_batches: int = 10
    wm_pretrain_updates: int = 500
    wm_width: int = 2048
    exploration_initial: float = 0.1
    exploration_final: float | None = None
    exploration_decay_updates: int | None = None
    holdout_fraction: float | None = None
    wm_microbatch: int = 2048
    actor_microbatch: int | None = None
    lr_decay_updates: int = 250000
    utd: float = 0.4
    discriminator_lr: float = 1e-5
    precision: Literal['auto','fp32','tf32','bf16'] = 'auto'
    dynamics_mode: Literal['auto','gencoord','local_increment'] = 'auto'
    wm_loss_mode: Literal['auto','bryson','delta_std'] = 'auto'
    optimizer: Literal['auto','muon','adam'] = 'auto'
    context_mode: Literal['auto','compact','full'] = 'auto'
    reset_sampling: Literal['auto','return','uniform'] = 'auto'
    scale_actions: bool | None = None
    encoder_bias_obs: bool | None = None
    actor_layer_norm: bool | None = None
    actor_hidden_dims: str | None = None
    critic_value_clamp: float | None = None
    critic_layer_norm: bool | None = None
    cuda_graphs: bool = False
    compile_chunk: int = 1
    profile_stages: bool = False
    wm_batch_muon: bool | None = None
    physics_graph: bool | None = None
    collection_graphs: bool | None = None
    compile_mode: Literal['default','max-autotune-no-cudagraphs','reduce-overhead'] = 'default'
    activation_checkpointing: bool = False
    async_checkpoint: bool = True
    slim_replay: bool = True
    compile: bool = True
    log_every: int = 50
    terminal_format: Literal['pretty','json'] = 'pretty'
    resume_refill_steps: int = 32
    init_policy: str | None = None
    actor_warmup_updates: int = 0
    flat_skills: Literal['off', 'mix', 'balanced', 'tracking', 'joint'] | None = None
    straight_command_share: float | None = None
    """Chance to request straight travel on eligible training velocity resamples."""
    heading_hold_weight: float | None = None
    """Penalty for departing from the initial heading of a straight command."""
    straight_lateral_weight: float | None = None
    """Penalty for cross-track velocity during straight commands."""
    yaw_rate_std: float | None = None
    """Yaw-rate tracking width in rad/s. Zero keeps the task's angular velocity reward."""
    clearance_weight: float | None = None
    clearance_margin: float | None = None
    clearance_recovery_scale: float | None = None
    review_share: float | None = None
    """Fraction of Actor starts drawn by scenario risk."""
    reset_review_share: float | None = None
    """Probability of a targeted training reset after pretraining."""
    wm_review_share: float | None = None
    """Fraction of each WM minibatch drawn by scenario risk."""
    scenario_screen_every: int | None = None
    """Probe stored terrain states with alternative commands every N updates (0 disables)."""
    scenario_screen_batch: int | None = None
    wm_switch_update: int | None = None
    wm_late_batches: int | None = None
    evaluate: bool = False
    bootstrap_only: bool = False
    seconds: int = 20


def apply_encoder_bias_obs_cfg(env_cfg, enabled: bool) -> None:
    if 'joint_pos' not in env_cfg.observations['actor'].terms:
        return
    jp_term = env_cfg.observations['actor'].terms['joint_pos']
    if enabled and 'encoder_bias' in env_cfg.events:
        jp_term.params = dict(jp_term.params or {}, biased=True)
    elif jp_term.params and 'biased' in jp_term.params:
        params = dict(jp_term.params)
        params.pop('biased', None)
        jp_term.params = params


def configure_defaults(task_id,env,agent):
    if task_id not in SUPPORTED_TASKS:
        raise ValueError(f'SuperMimic supports {SUPPORTED_TASKS}, got {task_id}')
    env.scene.num_envs=512 if task_id.endswith('Rough') else 4090
    env.events.pop('push_robot',None)
    env.curriculum={k:v for k,v in env.curriculum.items() if k=='terrain_levels'}
    env.episode_length_s=5.
    agent.experiment_name={'Unitree-G1-AMP-Flat':'g1_supermimic_locomotion',
                           'Unitree-G1-AMP-Rough':'g1_supermimic_amp_rough',
                           'Unitree-G1-Flat':'g1_supermimic_velocity_flat',
                           'Unitree-G1-Rough':'g1_supermimic_velocity_rough',
                           'EngineAI-T800-AMP-Flat':'t800_supermimic_locomotion',
                           'EngineAI-T800-AMP-Rough':'t800_supermimic_amp_rough'}[task_id]
    agent.save_interval=1000
    agent.load_checkpoint='last.pt'
    agent.num_steps_per_env=2
    agent.algorithm.learning_rate=2e-4
    agent.algorithm.num_learning_epochs=5
    agent.upload_model=False
    return env,agent


def build_arguments(task_id,cfg,log_dir,device):
    if task_id not in SUPPORTED_TASKS:raise ValueError(f'Unsupported SuperMimic task: {task_id}')
    if not device.startswith('cuda:'):raise ValueError('SuperMimic currently requires a CUDA GPU')
    if cfg.video:raise ValueError('SuperMimic training video is not supported; use scripts/play.py with model_<iteration>.pt')
    if cfg.motion_file:raise ValueError('--motion-file is not used by the SuperMimic backend; configure the task motion loader instead')
    if cfg.agent.logger!='tensorboard':raise ValueError('SuperMimic compatibility entry currently supports --agent.logger=tensorboard')
    if not cfg.agent.actor.hidden_dims or min(cfg.agent.actor.hidden_dims) < 1:
        raise ValueError('Actor hidden_dims must be non-empty positive integers')
    if tuple(cfg.agent.critic.hidden_dims)!=(512,256,128):
        raise ValueError('Unused rsl_rl critic placeholder hidden_dims should remain 512/256/128')
    if cfg.agent.clip_actions is not None:
        raise ValueError('SuperMimic preserves the existing unclipped executed-action contract; clip_actions must be None')
    if cfg.agent.num_steps_per_env<1:raise ValueError('--agent.num-steps-per-env must be positive')
    # Reject agent fields that this backend does not consume.
    from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
    _,reference=configure_defaults(task_id,load_env_cfg(task_id),load_rl_cfg(task_id))
    actual,expected=asdict(cfg.agent),asdict(reference)
    allowed={'seed','max_iterations','save_interval','resume','load_run','load_checkpoint',
             'experiment_name','run_name','logger','num_steps_per_env'}
    algorithm_allowed={'learning_rate','num_learning_epochs','num_mini_batches','gamma','lam'}
    changed=[]
    for key,value in actual.items():
        if key=='algorithm':
            changed.extend('algorithm.'+k for k,v in value.items() if k not in algorithm_allowed and v!=expected[key][k])
        elif key=='actor':
            changed.extend('actor.'+k for k,v in value.items() if k != 'hidden_dims' and v!=expected[key][k])
        elif key not in allowed and value!=expected[key]:changed.append(key)
    if changed:raise ValueError('Unsupported SuperMimic agent overrides: '+', '.join(changed))
    agent,sm=cfg.agent,cfg.supermimic
    if sm.evaluate and task_id not in ('Unitree-G1-AMP-Flat', 'EngineAI-T800-AMP-Flat'):
        raise ValueError('Fixed recovery evaluation supports AMP Flat only; use scripts/play.py for other tasks')
    resume_path = None
    if agent.resume:
        resume_path = get_checkpoint_path(Path(log_dir).parent, agent.load_run, agent.load_checkpoint)
    if sm.encoder_bias_obs is not None:
        eff_bias_obs = bool(sm.encoder_bias_obs)
    elif resume_path is not None and resume_path.is_file():
        saved_cfg = torch.load(resume_path, map_location='cpu', weights_only=False).get('config', {})
        eff_bias_obs = bool(saved_cfg.get('encoder_bias_obs', False))
    else:
        eff_bias_obs = True
    apply_encoder_bias_obs_cfg(cfg.env, eff_bias_obs)

    args=['--task',task_id,'--output',str(log_dir),'--updates',str(agent.max_iterations),'--device',device,
          '--checkpoint-every',str(agent.save_interval),'--logger','tensorboard','--checkpoint-prefix','model',
          '--log-every',str(sm.log_every),
          '--terminal-format',sm.terminal_format,
          '--resume-refill-steps',str(sm.resume_refill_steps),'--seconds',str(sm.seconds),
          '--test-seeds',str(agent.seed)]
    values={'num_envs':cfg.env.scene.num_envs,'seed':agent.seed,'actor_lr':agent.algorithm.learning_rate,
            'utd':sm.utd if agent.num_steps_per_env==reference.num_steps_per_env else 1./agent.num_steps_per_env,'critic_epochs':agent.algorithm.num_learning_epochs,
            'critic_minibatches':agent.algorithm.num_mini_batches,'gamma':agent.algorithm.gamma,
            'gae_lambda':agent.algorithm.lam}
    values.update({k:v for k,v in asdict(sm).items() if k in ('wm_batch_size','buffer_steps','warmup_steps','horizon','wm_batches','wm_pretrain_updates','wm_width','exploration_initial','wm_microbatch','lr_decay_updates','discriminator_lr','compile_mode','compile_chunk','actor_warmup_updates')})
    for opt_key in ('flat_skills', 'straight_command_share', 'heading_hold_weight', 'straight_lateral_weight', 'yaw_rate_std', 'clearance_weight', 'clearance_margin', 'clearance_recovery_scale',
                    'review_share', 'reset_review_share', 'wm_review_share',
                    'scenario_screen_every', 'scenario_screen_batch', 'wm_switch_update', 'wm_late_batches', 'batch_size', 'actor_microbatch', 'exploration_final', 'exploration_decay_updates',
                    'holdout_fraction', 'critic_value_clamp', 'actor_hidden_dims'):
        opt_val = getattr(sm, opt_key)
        if opt_val is not None:
            values[opt_key] = opt_val
    if sm.actor_hidden_dims is None and tuple(cfg.agent.actor.hidden_dims) != (512, 256, 128):
        values['actor_hidden_dims'] = ','.join(str(int(h)) for h in cfg.agent.actor.hidden_dims)
    for key in ('precision', 'dynamics_mode', 'wm_loss_mode', 'optimizer', 'context_mode', 'reset_sampling'):
        val = getattr(sm, key)
        if val != 'auto':
            values[key] = val
    for key,value in values.items():args.extend(['--'+key.replace('_','-'),str(value)])
    if sm.scale_actions is not None:
        args.append('--scale-actions' if sm.scale_actions else '--no-scale-actions')
    if sm.encoder_bias_obs is not None:
        args.append('--encoder-bias-obs' if sm.encoder_bias_obs else '--no-encoder-bias-obs')
    if sm.actor_layer_norm is not None:
        args.append('--actor-layer-norm' if sm.actor_layer_norm else '--no-actor-layer-norm')
    if sm.critic_layer_norm is not None:
        args.append('--critic-layer-norm' if sm.critic_layer_norm else '--no-critic-layer-norm')
    if sm.collection_graphs is not None:
        args.append('--collection-graphs' if sm.collection_graphs else '--no-collection-graphs')
    if sm.physics_graph is not None:
        args.append('--physics-graph' if sm.physics_graph else '--no-physics-graph')
    if sm.wm_batch_muon is not None:
        args.append('--wm-batch-muon' if sm.wm_batch_muon else '--no-wm-batch-muon')
    if sm.profile_stages:args.append('--profile-stages')
    args.append('--cuda-graphs' if sm.cuda_graphs else '--no-cuda-graphs')
    args.append('--activation-checkpointing' if sm.activation_checkpointing else '--no-activation-checkpointing')
    args.append('--async-checkpoint' if sm.async_checkpoint else '--no-async-checkpoint')
    args.append('--slim-replay' if sm.slim_replay else '--no-slim-replay')
    args.append('--compile' if sm.compile else '--no-compile')
    if sm.evaluate:args.append('--evaluate')
    if sm.bootstrap_only:args.append('--bootstrap-only')
    if resume_path is not None:
        args.extend(['--resume',str(resume_path)])
    if sm.init_policy is not None:
        args.extend(['--init-policy',str(sm.init_policy)])
    return args


def run(task_id,cfg,log_dir,device):
    from supermimic.train_fast import main
    args=build_arguments(task_id,cfg,log_dir,device)
    print('[INFO] Backend: WMRL / SuperMimic (online world model + imagined BPTT)',flush=True)
    print(f'[INFO] Checkpoints: {log_dir}/model_<iteration>.pt; full resume: last.pt',flush=True)
    main(args,env_cfg=cfg.env,compatibility_config={'task':task_id,'env':asdict(cfg.env),'agent':asdict(cfg.agent)})

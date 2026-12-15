"""Differentiable AMP reward and independently trained motion discriminator."""
import copy
import math
from pathlib import Path
import numpy as np
import torch
from supermimic.core.rotations import quat_apply_inverse, quat_conjugate, quat_mul, matrix_from_quat
from rsl_rl.modules.discriminator import Discriminator
from rsl_rl.utils.utils import Normalizer
from supermimic.core.state import unpack
from supermimic.mdp.kinematics import RobotKinematics


def body_features(positions, rotations, velocities, angular, bodies, anchor):
    q = rotations[:, bodies]
    anchor_q = rotations[:, anchor:anchor+1].expand_as(q)
    relative = quat_apply_inverse(anchor_q, positions[:, bodies]-positions[:, anchor:anchor+1])
    orientation = matrix_from_quat(quat_mul(quat_conjugate(anchor_q), q))[..., :2]
    return torch.cat([relative.flatten(1), orientation.flatten(1),
                      quat_apply_inverse(q, velocities[:, bodies]).flatten(1),
                      quat_apply_inverse(q, angular[:, bodies]).flatten(1)], -1)


def _extract_getup_segments(features, root_pos, root_quat, min_height=0.62, tilt_deg=70.0):
    """Extract contiguous bottom-of-fall -> upright getup segments (excluding falling-down & idle pauses)."""
    z = root_pos[:, 2]
    up = 1.0 - 2.0 * (root_quat[:, 1].square() + root_quat[:, 2].square())
    bad = ((z < min_height) | (up < math.cos(math.radians(tilt_deg)))).cpu().tolist()
    segments = []
    in_seg = False
    start = 0
    for i, flag in enumerate(bad):
        if flag and not in_seg:
            start = i
            in_seg = True
        elif not flag and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(bad)))
    clips = []
    n = len(features)
    for s, e in segments:
        imin = s + int(torch.argmin(z[s:e]).item())
        lo = max(s, imin - 10)
        hi = min(n, e + 25)
        if hi - lo >= 2:
            clips.append(features[lo:hi])
    return clips


class AMPFeatures:
    def __init__(self, env, rl_cfg=None):
        self.kin = RobotKinematics(env)
        self.names = list(env.scene['robot'].body_names)
        self.is_t800 = 'LINK_BASE' in self.names
        if rl_cfg is None:
            if self.is_t800:
                from src.tasks.amp_loco.config.t800.rl_cfg import t800_wmrl_runner_cfg
                rl_cfg = t800_wmrl_runner_cfg()
            else:
                from src.tasks.amp_loco.config.g1.rl_cfg import g1_wmrl_runner_cfg
                rl_cfg = g1_wmrl_runner_cfg()
        self.bodies = torch.tensor([self.names.index(n) for n in rl_cfg.amp_body_names], dtype=torch.long, device=env.device)
        self.anchor = self.names.index(rl_cfg.amp_anchor_name)

    def __call__(self, state):
        return body_features(*self.kin(unpack(state)), self.bodies, self.anchor)

    def experts(self, directory, device, dt=.02):
        clips=[]; paths=[]; recovery_clips=[]
        for path in sorted(Path(directory).rglob('*.npz')):
            with np.load(path) as data:
                if abs(float(data['fps'].item())*dt-1)>1e-6:
                    raise ValueError(f'Expert interval differs from control interval: {path}')
                tensors=[torch.as_tensor(data[k],device=device,dtype=torch.float32) for k in
                         ('body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w')]
                if tensors[0].shape[1] != len(self.names): raise ValueError('Expert body ordering/shape mismatch')
                features=body_features(*tensors,self.bodies,self.anchor)
                if len(features)<2: raise ValueError(f'Short expert clip: {path}')
                if self.is_t800 and 'Recovery' in path.parts:
                    segs = _extract_getup_segments(features, tensors[0][:, 0], tensors[1][:, 0])
                    if segs:
                        recovery_clips.extend(segs)
                        paths.append(str(path))
                        continue
                clips.append(features); paths.append(str(path))
        if not clips and not recovery_clips: raise ValueError('No expert clips')
        if self.is_t800 and recovery_clips and clips:
            print(f'[AMPFeatures] T800 weighted expert pool: {len(clips)} WalkandRun clips (75%) + '
                  f'{len(recovery_clips)} pure getup segments ({sum(len(c) for c in recovery_clips)} frames, 25%)',
                  flush=True)
            return ExpertPairs(clips, paths, recovery_clips=recovery_clips, recovery_ratio=0.25)
        return ExpertPairs(clips or recovery_clips, paths)


class ExpertPairs:
    def __init__(self, clips, paths, recovery_clips=None, recovery_ratio=0.0):
        self.clips,self.paths,self.cursor=clips,paths,0
        self.recovery_clips = recovery_clips or []
        self.recovery_ratio = float(recovery_ratio)

    def sample(self, batch):
        # Match native round-robin motion weighting; never make a cross-clip pair.
        if not self.recovery_clips or self.recovery_ratio <= 0.0:
            clip=self.clips[self.cursor%len(self.clips)]; self.cursor+=1
            ids=torch.randint(len(clip)-1,(batch,),device=clip.device)
            return clip[ids],clip[ids+1]
        n_rec = int(batch * self.recovery_ratio)
        n_walk = batch - n_rec
        clip = self.clips[self.cursor % len(self.clips)]; self.cursor += 1
        s_parts = []; ns_parts = []
        if n_walk > 0:
            ids = torch.randint(len(clip) - 1, (n_walk,), device=clip.device)
            s_parts.append(clip[ids]); ns_parts.append(clip[ids + 1])
        if n_rec > 0:
            k = len(self.recovery_clips)
            base, rem = divmod(n_rec, k)
            for idx, rclip in enumerate(self.recovery_clips):
                cnt = base + (1 if idx < rem else 0)
                if cnt > 0:
                    rids = torch.randint(len(rclip) - 1, (cnt,), device=rclip.device)
                    s_parts.append(rclip[rids]); ns_parts.append(rclip[rids + 1])
        return torch.cat(s_parts, 0), torch.cat(ns_parts, 0)


class DifferentiableAMP:
    def __init__(self, checkpoint, device, feature_dim=195):
        self.discriminator=Discriminator(feature_dim * 2,.1,[1024,512,256],device,task_reward_lerp=.75)
        self.normalizer = Normalizer(feature_dim)
        self.normalization_mode = 'raw' if checkpoint is None else checkpoint.get('amp_normalization', 'legacy_normalized')
        if checkpoint is not None:
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            self.normalizer=copy.deepcopy(checkpoint['amp_normalizer'])
        self.device=device

    def reward(self, state, next_state, task_reward):
        s=self.normalizer.normalize_torch(state,self.device)
        ns=self.normalizer.normalize_torch(next_state,self.device)
        d=self.discriminator(torch.cat((s,ns),-1)).squeeze(-1).float()
        style=self.discriminator.amp_reward_coef*(1-.25*(d-1).square()).clamp_min(0)
        lerp=self.discriminator.task_reward_lerp
        reward=(1-lerp)*style+lerp*task_reward if lerp>0 else style
        return reward,d


class DiscriminatorUpdates:
    def __init__(self, amp, features, experts, lr=1e-5, compile=False, compile_mode='default', precision='bf16'):
        self.amp,self.features,self.experts=amp,features,experts
        d=amp.discriminator
        is_cuda = str(amp.device).startswith('cuda')
        self.use_bf16 = (precision == 'bf16' and is_cuda)
        adam_kwargs = {'fused': True} if is_cuda else {}
        self.optimizer=torch.optim.Adam([{'params':d.trunk.parameters(),'weight_decay':1e-3},
                                         {'params':d.amp_linear.parameters(),'weight_decay':.1}],lr=lr,**adam_kwargs)
        self.updates=0
        self._extract_pair_features = self._extract_pair_features_impl
        self._loss_fn = self._loss_fn_impl
        if compile and is_cuda:
            self._extract_pair_features = torch.compile(self._extract_pair_features_impl, mode=compile_mode)
            self._loss_fn = torch.compile(self._loss_fn_impl, mode=compile_mode)

    def _extract_pair_features_impl(self, state, next_state):
        return self.features(torch.cat((state, next_state), dim=0)).chunk(2, dim=0)

    def _loss_fn_impl(self, s, ns, e, ne, raw_e, raw_ne):
        d = self.amp.discriminator
        if self.use_bf16:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                policy_score = d(torch.cat((s, ns), -1))
                expert_score = d(torch.cat((e, ne), -1))
                classification = .5 * ((expert_score.float() - 1).square().mean() + (policy_score.float() + 1).square().mean())
        else:
            policy_score = d(torch.cat((s, ns), -1))
            expert_score = d(torch.cat((e, ne), -1))
            classification = .5 * ((expert_score - 1).square().mean() + (policy_score + 1).square().mean())
        # Native AMP PPO applies its gradient penalty to RAW expert features in FP32.
        penalty = d.compute_grad_pen(raw_e, raw_ne, lambda_=10)
        return (classification + penalty, classification.detach(), penalty.detach(),
                policy_score.detach().float().mean(), expert_score.detach().float().mean())

    def update(self, replay, train_ids, batch=128, return_tensors=False):
        w=replay.sample(batch,1,train_ids,['state','next_state'])
        with torch.no_grad():
            real, next_real = self._extract_pair_features(w['state'][:,0], w['next_state'][:,0])
            expert,next_expert=self.experts.sample(batch)
            norm=self.amp.normalizer
            s,ns,e,ne=[norm.normalize_torch(x,self.amp.device) for x in (real,next_real,expert,next_expert)]
        d=self.amp.discriminator; d.train()
        for p in d.parameters(): p.requires_grad_(True)
        total_loss, classification, penalty, policy_mean, expert_mean = self._loss_fn(
            s, ns, e, ne, expert.detach(), next_expert.detach()
        )
        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(d.parameters(),1.)
        self.optimizer.step(); self.optimizer.zero_grad(set_to_none=True)
        # Scratch runs estimate raw feature statistics; old checkpoints retain their convention.
        samples = (real, next_real, expert, next_expert) if self.amp.normalization_mode == 'raw' else (s, e)
        if hasattr(norm,'update_tensor'):
            norm.update_tensor(torch.cat(samples, dim=0))
        else:
            for x in samples: norm.update(x.cpu().numpy())
        self.updates+=1
        metrics={'discriminator_loss':classification,'gradient_penalty':penalty,
                 'policy_score':policy_mean,'expert_score':expert_mean}
        return metrics if return_tensors else {k:float(v) for k,v in metrics.items()}

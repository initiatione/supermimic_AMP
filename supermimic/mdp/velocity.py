"""Velocity task observations, reward terms and differentiable survival."""
import math
import torch
from supermimic.core.rotations import quat_apply_inverse, yaw_quat
from supermimic.core.state import unpack
from supermimic.mdp.kinematics import RobotKinematics


class VelocityHeads:
    def __init__(self, env):
        self.kin = RobotKinematics(env)
        robot = env.scene['robot']
        body_names = list(robot.body_names)
        self.is_t800 = 'LINK_BASE' in body_names
        torso_name = 'LINK_WAIST_YAW' if self.is_t800 else 'torso_link'
        self.torso = body_names.index(torso_name)
        self.min_height = 0.62 if self.is_t800 else 0.5
        self.q0 = robot.data.default_joint_pos[0].clone()
        self.qd0 = robot.data.default_joint_vel[0].clone()
        self.limits = robot.data.soft_joint_pos_limits[0].clone()
        self.dt = env.step_dt
        terms = env.observation_manager._group_obs_term_cfgs['actor']
        term_names = list(env.observation_manager._group_obs_term_names['actor'])
        jp_idx = term_names.index('joint_pos') if 'joint_pos' in term_names else 3
        self.joint_pos_biased = bool((terms[jp_idx].params or {}).get('biased', False))
        self._bias_slice = None
        self._bias_scale = None
        self._bias_mean = None
        # Channel-wise observation noise from the configured task (first 6 proprioceptive terms).
        ndof = len(robot.joint_names)
        self.proprio_dim = 9 + 3 * ndof
        sizes=(3,3,3,ndof,ndof,ndof)
        lower=[];upper=[]
        enabled=env.cfg.observations['actor'].enable_corruption
        for term,size in zip(terms[:6],sizes,strict=True):
            noise=term.noise if enabled else None
            lower.extend([0. if noise is None else noise.n_min]*size)
            upper.extend([0. if noise is None else noise.n_max]*size)
        self.noise_lower=torch.tensor(lower,device=env.device)
        self.noise_upper=torch.tensor(upper,device=env.device)

    def bind_context(self, sim_context=None, context_mode='compact'):
        """Bind DR sim-context layout so imagined joint_pos_rel includes encoder_bias."""
        self._bias_slice = None
        self._bias_scale = None
        self._bias_mean = None
        if not self.joint_pos_biased:
            return
        if sim_context is not None:
            slc = sim_context.find('encoder_bias')
            self._bias_slice = slc
            if slc is not None:
                self._bias_scale = sim_context.scale[slc].clone()
                self._bias_mean = sim_context.mean[slc].clone()
        elif context_mode == 'full':
            self._bias_slice = slice(-len(self.q0), None)

    def noisy_observation(self, packed, action, command, rand_u=None, context=None):
        obs=self.observation(packed,action,command,context=context)
        u=torch.rand_like(obs) if rand_u is None else rand_u
        return obs+self.noise_lower+(self.noise_upper-self.noise_lower)*u

    def observation(self, packed, action, command, context=None):
        state = unpack(packed)
        gravity = torch.zeros_like(state.root_pos); gravity[:, 2] = -1
        joint_pos_rel = state.joint_pos - self.q0
        if self.joint_pos_biased and context is not None and self._bias_slice is not None:
            bias = context[..., self._bias_slice]
            if self._bias_scale is not None:
                bias = bias * self._bias_scale + self._bias_mean
            joint_pos_rel = joint_pos_rel + bias
        return torch.cat((quat_apply_inverse(state.root_quat_wxyz, state.root_ang_vel_w),
                          quat_apply_inverse(state.root_quat_wxyz, gravity), command,
                          joint_pos_rel, state.joint_vel - self.qd0, action), -1)

    def reward(self, packed, action, previous, command):
        state = unpack(packed)
        _, rotation, velocity, angular = self.kin(state)
        local_velocity = quat_apply_inverse(yaw_quat(rotation[:, self.torso]), velocity[:, self.torso])
        target = torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), -1)
        linear = torch.exp(-(local_velocity - target).square().sum(-1))
        body_angular = quat_apply_inverse(rotation[:, self.torso], angular[:, self.torso])
        angular_error = (angular[:, self.torso, 2] - command[:, 2]).square() + body_angular[:, :2].square().sum(-1)
        yaw = torch.exp(-angular_error / 3.14**2)
        smooth = (action - previous).square().sum(-1)
        limits = ((self.limits[:, 0] - state.joint_pos).clamp_min(0) +
                  (state.joint_pos - self.limits[:, 1]).clamp_min(0)).sum(-1)
        return self.dt * (linear + yaw - 0.01 * smooth - 10 * limits)

    def continuation(self, packed, rel_height=None):
        state = unpack(packed)
        gravity = torch.zeros_like(state.root_pos); gravity[:, 2] = -1
        up = -quat_apply_inverse(state.root_quat_wxyz, gravity)[:, 2]
        h = state.root_pos[:, 2] if rel_height is None else rel_height
        return torch.sigmoid((h - self.min_height) / 0.02) * torch.sigmoid((up - math.cos(math.radians(70))) / 0.03)

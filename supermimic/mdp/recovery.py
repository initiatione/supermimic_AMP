"""Native delayed termination state machine and differentiable full-task proxy."""
import math
import torch
from supermimic.core.rotations import quat_apply_inverse, quat_apply, yaw_quat
from supermimic.core.state import unpack
from supermimic.mdp.velocity import VelocityHeads


def advance_recovery(bad, timeout, enabled, counter, maximum=250):
    """Exactly mirrors native compute, including timeout counting and ready clear."""
    done=bad|timeout
    if maximum<=0: return counter, bad, timeout
    incremented=counter+(enabled & done).long()
    ready=enabled & done & (incremented>=maximum)
    terminated=bad & ~(enabled & done & (incremented<maximum))
    updated=torch.where(ready | (enabled & ~done),torch.zeros_like(counter),incremented)
    return updated,terminated,timeout


class RecoveryHeads(VelocityHeads):
    def __init__(self,env):
        from src.tasks.amp_loco.mdp.rewards import angular_tracking_reward, straight_tracking_cost
        self.angular_tracking_reward = angular_tracking_reward
        self.straight_tracking_cost = straight_tracking_cost
        super().__init__(env)
        robot=env.scene['robot']; model=env.sim.mj_model
        self.height=robot.data.default_root_state[0,2].clone()
        self.maximum=env.termination_manager._max_delay_steps
        self.max_episode_steps=env.max_episode_length
        command=env.command_manager.get_term('twist').cfg
        self.heading_stiffness=command.heading_control_stiffness
        self.yaw_range=command.ranges.ang_vel_z
        local={int(b):i for i,b in enumerate(robot.indexing.body_ids)}
        self.feet=[]
        for name in ('left_foot','right_foot'):
            sid=int(robot.indexing.site_ids[list(robot.site_names).index(name)])
            self.feet.append((local[int(model.site_bodyid[sid])],torch.tensor(model.site_pos[sid].copy(),device=env.device,dtype=torch.float32)))
        self.collision_history=4
        rm = getattr(env, 'reward_manager', None)
        lin_cfg = rm.get_term_cfg('track_anchor_linear_velocity') if rm is not None and 'track_anchor_linear_velocity' in rm.active_terms else None
        ang_cfg = rm.get_term_cfg('track_anchor_angular_velocity') if rm is not None and 'track_anchor_angular_velocity' in rm.active_terms else None
        self.lin_vel_std = float(lin_cfg.params.get('std', 1.0)) if lin_cfg is not None else 1.0
        self.ang_vel_std = float(ang_cfg.params.get('std', 3.14)) if ang_cfg is not None else 3.14

        self.yaw_rate_std = ang_cfg.params.get('yaw_rate_std') if ang_cfg is not None else None

        params = lin_cfg.params if lin_cfg is not None else {}
        self.heading_hold_weight = params.get('heading_hold_weight', 0.)
        self.straight_lateral_weight = params.get('straight_lateral_weight', 0.)
        self.straight_tracking = bool(self.heading_hold_weight or self.straight_lateral_weight)

    def straight_cost(self, states, commands, delayed, reference, is_heading_env):
        """Carry the sampled command origin across all BPTT chunks, including recovery."""
        # Imagination starts never cross a command refresh. During recovery,
        # re-anchor to the most recent delayed pose as in CaptureEnv.
        w, x, y, z = states[1:, :, 3:7].detach().unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        step = torch.arange(1, len(commands)+1, device=states.device)[:, None]
        last = (step * delayed.long()).cummax(0).values
        origin = torch.cat((reference[None], yaw)).gather(0, last)
        cost = self.straight_tracking_cost(
            commands, states[1:, :, 3:7], states[1:, :, 7:10],
            origin, is_heading_env, self.heading_hold_weight, self.straight_lateral_weight)
        return torch.where(delayed, 0., cost)

    def command(self,state,task):
        q=unpack(state).root_quat_wxyz
        heading=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
        error=task['heading_target']-heading
        error=torch.atan2(error.sin(),error.cos())
        yaw=(self.heading_stiffness*error).clamp(*self.yaw_range)
        cmd=torch.cat((task['command'][:,:2],torch.where(task['is_heading_env'],yaw,task['command'][:,2])[:,None]),-1)
        return torch.where(task['is_standing_env'][:,None],torch.zeros_like(cmd),cmd)

    def advance(self,state,task,rel_height=None):
        s=unpack(state); gravity=torch.zeros_like(s.root_pos); gravity[:,2]=-1
        up=-quat_apply_inverse(s.root_quat_wxyz,gravity)[:,2]
        h=s.root_pos[:,2] if rel_height is None else rel_height
        bad=(h<self.min_height)|(up<math.cos(math.radians(70)))
        step=task['episode_step']+1
        timeout=step>=self.max_episode_steps
        counter,terminated,truncated=advance_recovery(bad,timeout,task['recovery_enabled'],task['recovery_counter'],self.maximum)
        next_task={**task,'episode_step':step,'recovery_counter':counter,
                   'command_time_left':task['command_time_left']-self.dt}
        delayed=task['recovery_enabled'] & (counter>0)
        soft_alive=self.continuation(state,rel_height=rel_height)
        # Delay permits fallen recovery; at the deadline use smooth physical survival.
        permitted=task['recovery_enabled'] & (task['recovery_counter']+1<self.maximum)
        continuation=torch.where(permitted,torch.ones_like(soft_alive),soft_alive)
        continuation=torch.where(timeout,torch.zeros_like(continuation),continuation)
        return next_task, delayed, terminated, truncated, continuation

    def reward_terms(self,state,next_state,action,previous,command,delayed,termination,contact_logits,
                     kinematics,rel_height=None):
        s=unpack(next_state); old=unpack(state)
        _,rotations,velocities,angular=kinematics
        smooth=(action-previous).square().sum(-1)
        limits=((self.limits[:,0]-s.joint_pos).clamp_min(0)+(s.joint_pos-self.limits[:,1]).clamp_min(0)).sum(-1)
        local=quat_apply_inverse(yaw_quat(rotations[:,self.torso]),velocities[:,self.torso])
        target=torch.cat((command[:,:2],torch.zeros_like(command[:,:1])),-1)
        linear=torch.exp(-(local-target).square().sum(-1)/(self.lin_vel_std**2))
        body_w=quat_apply_inverse(rotations[:,self.torso],angular[:,self.torso])
        tracking = linear + self.angular_tracking_reward(
            (angular[:, self.torso, 2] - command[:, 2]).square(),
            body_w[:, :2].square().sum(-1), self.ang_vel_std, self.yaw_rate_std,
        )
        root_w=quat_apply_inverse(s.root_quat_wxyz,s.root_ang_vel_w)
        root_rotation=torch.exp(-root_w[:,:2].square().sum(-1)/3.14**2)
        h=s.root_pos[:,2] if rel_height is None else rel_height
        height_std=0.5 if self.is_t800 else 0.3
        height=torch.exp(-(h-self.height).square()/height_std**2)
        acc=(s.joint_vel-old.joint_vel)/self.dt
        foot_vel=[]
        for body,offset in self.feet:
            radius=quat_apply(rotations[:,body],offset.expand(len(action),-1))
            foot_vel.append((velocities[:,body]+torch.cross(angular[:,body],radius,dim=-1))[:,:2])
        foot_vel=torch.stack(foot_vel,1)
        contact=contact_logits[:,:2].sigmoid()
        collision=self.collision_history*contact_logits[:,2].sigmoid()
        active=command[:,:2].norm(dim=-1)+command[:,2].abs()>.1
        if self.is_t800:
            # Couple smooth height progress with uprightness and keep tilted recovery
            # strictly below normal tracking+stability (~1.5-2.5) to prevent inverted high-z farming.
            gravity=torch.zeros_like(s.root_pos); gravity[:,2]=-1
            up=-quat_apply_inverse(s.root_quat_wxyz,gravity)[:,2]
            upright_gate=0.2+0.8*0.5*(up+1.0)
            deficit=((self.height-h).clamp_min(0)/self.height).square()
            height_progress=0.7*(1.0-deficit)+1.1*height
            root_height=height_progress*upright_gate*delayed
        else:
            root_height=3.5*height*delayed
        return {'tracking':torch.where(delayed,torch.zeros_like(tracking),tracking),
                'root_height':root_height,
                'body_ang_vel_xy':.5*torch.where(delayed,torch.zeros_like(root_rotation),root_rotation),
                'termination':-200*termination,
                'joint_acceleration':-2.5e-7*acc.square().sum(-1),
                'joint_limits':-10*limits,'action_rate':-.01*smooth,
                'foot_slip':-.25*(foot_vel.square().sum(-1)*contact).sum(-1)*active,
                'self_collision':-.1*collision}

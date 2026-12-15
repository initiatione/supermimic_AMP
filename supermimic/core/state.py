"""Packed state schema: position, wxyz, world link velocities, named joints."""
import torch
import torch.nn.functional as F
from supermimic.contracts import PhysicsState
from .rotations import (
    quat_to_mat,
    mat_to_6d,
    yaw_mat,
    so3_log,
    so3_exp,
    mat_to_quat,
    quat_rotate,
    quat_rotate_inverse,
    quat_integrate,
    small_matmul,
)


def pack(state: PhysicsState):
    return torch.cat((state.root_pos, state.root_quat_wxyz, state.root_lin_vel_w,
                      state.root_ang_vel_w, state.joint_pos, state.joint_vel), -1)


def unpack(x):
    joints = (x.shape[-1] - 13) // 2
    if x.shape[-1] != 13 + 2 * joints:
        raise ValueError('Invalid packed state dimension')
    return PhysicsState(x[..., :3], x[..., 3:7], x[..., 7:10], x[..., 10:13],
                        x[..., 13:13+joints], x[..., 13+joints:])


def mv(matrix, vector):
    return (matrix * vector.unsqueeze(-2)).sum(-1)


def features(x):
    s = unpack(x)
    rotation = quat_to_mat(s.root_quat_wxyz)
    rt = rotation.transpose(-1, -2)
    heading = yaw_mat(rotation)
    return torch.cat((s.root_pos[..., 2:3], mat_to_6d(small_matmul(heading.transpose(-1, -2), rotation)),
                      mv(rt, s.root_lin_vel_w), mv(rt, s.root_ang_vel_w), s.joint_pos, s.joint_vel), -1)


def delta(source, target):
    """Local increment (also useful as prediction error); 12 + 2*J dimensions."""
    s, t = unpack(source), unpack(target)
    r = quat_to_mat(s.root_quat_wxyz)
    rt = r.transpose(-1, -2)
    return torch.cat((mv(yaw_mat(r).transpose(-1, -2), t.root_pos - s.root_pos),
                      so3_log(small_matmul(rt, quat_to_mat(t.root_quat_wxyz))),
                      mv(rt, t.root_lin_vel_w - s.root_lin_vel_w),
                      mv(rt, t.root_ang_vel_w - s.root_ang_vel_w),
                      t.joint_pos - s.joint_pos, t.joint_vel - s.joint_vel), -1)


def integrate(x, increments):
    s = unpack(x)
    joints = s.joint_pos.shape[-1]
    dp, dr, dv, dw, dq, dqd = increments.split((3, 3, 3, 3, joints, joints), -1)
    rotation = quat_to_mat(s.root_quat_wxyz)
    return pack(PhysicsState(s.root_pos + mv(yaw_mat(rotation), dp),
                             mat_to_quat(small_matmul(rotation, so3_exp(dr))),
                             s.root_lin_vel_w + mv(rotation, dv),
                             s.root_ang_vel_w + mv(rotation, dw), s.joint_pos + dq, s.joint_vel + dqd))


def gencoord_features(x):
    """Singularity-free generalized-coordinate features matching official SuperMimic:
    [z(1), g_b(3), v_b(3), w_b(3), qj(J), vj(J)] -> 10 + 2*J dimensions.
    """
    s = unpack(x)
    q = F.normalize(s.root_quat_wxyz, dim=-1)
    world_down = torch.zeros_like(s.root_pos)
    world_down[..., 2] = -1.0
    g_b = quat_rotate_inverse(q, world_down)
    v_b = quat_rotate_inverse(q, s.root_lin_vel_w)
    w_b = quat_rotate_inverse(q, s.root_ang_vel_w)
    return torch.cat((s.root_pos[..., 2:3], g_b, v_b, w_b, s.joint_pos, s.joint_vel), -1)


def gencoord_delta(source, target):
    """Acceleration-level velocity deltas [dv_b(3), dw_b(3), dvj(J)] in source root frame."""
    s, t = unpack(source), unpack(target)
    q = F.normalize(s.root_quat_wxyz, dim=-1)
    dv_b = quat_rotate_inverse(q, t.root_lin_vel_w - s.root_lin_vel_w)
    dw_b = quat_rotate_inverse(q, t.root_ang_vel_w - s.root_ang_vel_w)
    dvj = t.joint_vel - s.joint_vel
    return torch.cat((dv_b, dw_b, dvj), -1)


def gencoord_integrate(x, prediction, dt, substep_coeff=0.625):
    """Semi-implicit joint-space integration of accel-level deltas [dv_b, dw_b, dvj].

    Matches official HybridRobotics/supermimic GenCoordRepresentation.apply_prediction:
    pose updates weight the delta by ``substep_coeff = (decimation + 1) / (2 * decimation)``,
    while velocity states advance by the full delta.
    """
    s = unpack(x)
    joints = s.joint_pos.shape[-1]
    dv_b, dw_b, dvj = prediction.split((3, 3, joints), -1)
    root_quat = F.normalize(s.root_quat_wxyz, dim=-1)
    v_b = quat_rotate_inverse(root_quat, s.root_lin_vel_w)
    w_b = quat_rotate_inverse(root_quat, s.root_ang_vel_w)

    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = s.joint_vel + dvj
    next_qj = s.joint_pos + (s.joint_vel + substep_coeff * dvj) * dt

    v_global = quat_rotate(root_quat, next_v_cur)
    w_global = quat_rotate(root_quat, next_w_cur)
    v_pose = quat_rotate(root_quat, v_b + substep_coeff * dv_b)
    w_pose = quat_rotate(root_quat, w_b + substep_coeff * dw_b)
    next_root_pos = s.root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    return pack(PhysicsState(next_root_pos, next_root_quat, v_global, w_global, next_qj, next_vj))


def _physical_sq_blocks(target, pred):
    """Squared-error blocks matching official GenCoordRepresentation.loss_blocks."""
    gt, pr = unpack(target), unpack(pred)
    pos_sq = (pr.root_pos - gt.root_pos).square()
    r_pr = quat_to_mat(pr.root_quat_wxyz)
    r_gt = quat_to_mat(gt.root_quat_wxyz)
    ori_sq = 0.5 * (r_pr - r_gt).square().flatten(-2, -1)
    q_sq = (pr.joint_pos - gt.joint_pos).square()
    v_sq = (pr.joint_vel - gt.joint_vel).square()
    return pos_sq, ori_sq, q_sq, v_sq


def physical_group_mse(target, pred, mask=None) -> torch.Tensor:
    """Unweighted per-group physical MSE ``[root_pos, root_ori, joint_pos, joint_vel]``."""
    blocks = _physical_sq_blocks(target, pred)
    if mask is None:
        return torch.stack([b.mean() for b in blocks])
    w = mask.to(blocks[0].dtype).unsqueeze(-1)
    return torch.stack([(b * w).mean() for b in blocks])


def bryson_state_loss_and_groups(
    target,
    pred,
    nominal_root_pos=0.01,
    nominal_root_ori=0.02,
    nominal_joint_pos=0.1,
    nominal_joint_vel=3.14,
    mask=None,
):
    """Compute per-sample Bryson state loss AND unweighted 4-group physical MSE in one pass."""
    pos_sq, ori_sq, q_sq, v_sq = _physical_sq_blocks(target, pred)
    joints = q_sq.shape[-1]
    w_pos = 1.0 / (nominal_root_pos ** 2)
    w_ori = 1.0 / (nominal_root_ori ** 2)
    w_q = 1.0 / (nominal_joint_pos ** 2)
    w_v = 1.0 / (nominal_joint_vel ** 2)

    total_channels = 12 + 2 * joints
    per_sample = (
        pos_sq.sum(-1) * w_pos
        + ori_sq.sum(-1) * w_ori
        + q_sq.sum(-1) * w_q
        + v_sq.sum(-1) * w_v
    ) / total_channels

    if mask is None:
        group_mse = torch.stack((pos_sq.mean(), ori_sq.mean(), q_sq.mean(), v_sq.mean()))
    else:
        w = mask.to(pos_sq.dtype).unsqueeze(-1)
        group_mse = torch.stack(((pos_sq * w).mean(), (ori_sq * w).mean(), (q_sq * w).mean(), (v_sq * w).mean()))
    return per_sample, group_mse


def bryson_state_loss(
    target,
    pred,
    nominal_root_pos=0.01,
    nominal_root_ori=0.02,
    nominal_joint_pos=0.1,
    nominal_joint_vel=3.14,
):
    """Per-sample Bryson's Rule state loss matching official GenCoord WorldModelLearner."""
    return bryson_state_loss_and_groups(
        target,
        pred,
        nominal_root_pos=nominal_root_pos,
        nominal_root_ori=nominal_root_ori,
        nominal_joint_pos=nominal_joint_pos,
        nominal_joint_vel=nominal_joint_vel,
    )[0]

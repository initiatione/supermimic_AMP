"""Actor-only leg clearance from the robot's collision geometry and existing FK."""
import mujoco
import numpy as np
import torch

from supermimic.core.rotations import quat_apply, quat_apply_inverse, quat_mul, quat_to_mat


def _capsule(model, geom):
    """Use native spheres/capsules and inscribed capsules for boxes."""
    size = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return [model.geom_pos[geom]] * 2, size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half = size[:2]
        axis = 2
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        axis = size.argmax()
        radius = np.delete(size, axis).min()
        half = size[axis] - radius
    else:
        raise ValueError(f"Unsupported leg collision primitive {model.geom(geom).name}: {kind}")
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, model.geom_quat[geom])
    direction = mat.reshape(3, 3)[:, axis]
    return [model.geom_pos[geom] + x * direction for x in (-half, half)], radius


class LegClearance:
    def __init__(self, model, body_ids, feet, device, margin, weight, recovery_scale):
        # Trace the two foot sites up to their lowest common ancestor.
        paths = []
        for foot in feet:
            path = []
            while foot:
                path.append(foot)
                foot = int(model.body_parentid[foot])
            paths.append(path)
        local = {int(b): i for i, b in enumerate(body_ids)}
        sides = []
        for path, other in (paths, paths[::-1]):
            leg = set(path) - set(other)
            geoms = [i for i, b in enumerate(model.geom_bodyid)
                     if b in leg and (model.geom_contype[i] or model.geom_conaffinity[i])]
            if not geoms:
                raise ValueError("Both leg chains need collision geometry")
            sides.append(geoms)
        excluded = set(model.exclude_signature.tolist())
        pairs = []
        for i in sides[0]:
            for j in sides[1]:
                a, b = sorted((int(model.geom_bodyid[i]), int(model.geom_bodyid[j])))
                if (a << 16 | b) in excluded:
                    continue
                if (model.geom_contype[i] & model.geom_conaffinity[j] or
                        model.geom_contype[j] & model.geom_conaffinity[i]):
                    pairs.append((i, j))
        if not pairs:
            raise ValueError("No enabled left/right leg collision pairs")
        ids = sorted(set(i for pair in pairs for i in pair))
        samples = [_capsule(model, i) for i in ids]
        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)
        self.body = tensor([local[model.geom_bodyid[i]] for i in ids], torch.long)
        self.radii = tensor([radius for _, radius in samples])
        self.ends = tensor([ends for ends, _ in samples])
        self.pairs = tensor([[ids.index(i), ids.index(j)] for i, j in pairs], torch.long)
        self.margin, self.weight, self.recovery_scale = margin, weight, recovery_scale

        box = mujoco.mjtGeom.mjGEOM_BOX
        boxes = [i for i in ids if model.geom_type[i] == box]
        checks = [(boxes.index(i), ids.index(j)) for pair in pairs for i, j in (pair, pair[::-1])
                  if i in boxes and j not in boxes]
        both = [(boxes.index(i), boxes.index(j)) for i, j in pairs if i in boxes and j in boxes]
        self.mixed = tensor(checks, torch.long) if checks else None
        self.both = tensor(both, torch.long) if both else None
        if boxes:
            self.box_idx = tensor([ids.index(i) for i in boxes], torch.long)
            self.box_size = tensor(model.geom_size[boxes])
            self.box_pos = tensor(model.geom_pos[boxes])
            self.box_rot = tensor(model.geom_quat[boxes])
            self.grid = torch.linspace(0, 1, 8, device=device)[:, None]

    def _box_gap(self, p, q, ends, gap):
        n = len(p)
        center = p[:, self.box_idx] + quat_apply(q[:, self.box_idx], self.box_pos.expand(n, -1, -1))
        rot = quat_mul(q[:, self.box_idx], self.box_rot.expand(n, -1, -1))
        if self.both is not None:
            i, j = self.both.unbind(1)
            axes = quat_to_mat(rot).transpose(-1, -2)
            a, b = axes[:, i], axes[:, j]
            # Separating-axis lower bound. Freeze the winning direction, then
            # propagate through the projected centers and support radii.
            delta = center[:, i] - center[:, j]
            def separation(axis):
                ra = ((axis[..., None, :] * a[:, :, None]).sum(-1).abs() * self.box_size[i, None]).sum(-1)
                rb = ((axis[..., None, :] * b[:, :, None]).sum(-1).abs() * self.box_size[j, None]).sum(-1)
                return (axis * delta[:, :, None]).sum(-1).abs() - ra - rb
            with torch.no_grad():
                cross = torch.linalg.cross(a[:, :, :, None], b[:, :, None, :]).flatten(2, 3)
                axes = torch.cat((a, b, cross), 2)
                norm = axes.norm(dim=-1, keepdim=True)
                axes = axes / norm.clamp_min(1e-6)
                score = separation(axes).masked_fill(norm.squeeze(-1) < 1e-6, -torch.inf)
                axis = axes.gather(2, score.argmax(2)[:, :, None, None].expand(-1, -1, 1, 3))
            gap = torch.minimum(gap, separation(axis).flatten(1).amin(1))
        if self.mixed is not None:
            # Sample each segment in the opposing box's frame, then retain
            # only the nearest sample in the gradient graph.
            i, j = self.mixed.unbind(1)
            def signed(d):
                return d.clamp_min(0).norm(dim=-1) + d.amax(-1).clamp_max(0)
            with torch.no_grad():
                a, b = ends[:, j].unbind(2)
                points = torch.lerp(a[:, :, None], b[:, :, None], self.grid)
                local = quat_apply_inverse(rot[:, i, None].expand(-1, -1, len(self.grid), -1), points - center[:, i, None])
                dist = signed(local.abs() - self.box_size[i, None]) - self.radii[j, None]
                which = dist.flatten(1).argmin(1)
                x, y = self.mixed[which // len(self.grid)].unbind(1)
            batch = torch.arange(n, device=p.device)
            a, b = ends[batch, y].unbind(1)
            point = torch.lerp(a, b, self.grid[which % len(self.grid)])
            local = quat_apply_inverse(rot[batch, x], point - center[batch, x])
            gap = torch.minimum(gap, signed(local.abs() - self.box_size[x]) - self.radii[y])
        return gap

    def gap(self, pos, rot):
        p, q = pos[:, self.body], rot[:, self.body]
        n = len(p)
        ends = p[:, :, None] + quat_apply(q[:, :, None].expand(-1, -1, 2, -1),
                                         self.ends.expand(n, -1, -1, -1))
        # Keep only the winning pair in the backward graph.
        with torch.no_grad():
            i, j = self.pairs.unbind(1)
            gaps = segment_distance(ends[:, i], ends[:, j]) - (self.radii[i] + self.radii[j])
            choice = self.pairs[gaps.argmin(1)]
        a, b = ends[torch.arange(n, device=p.device)[:, None], choice].unbind(1)
        gap = segment_distance(a, b) - self.radii[choice].sum(1)
        if self.mixed is not None or self.both is not None:
            gap = self._box_gap(p, q, ends, gap)
        return gap

    def __call__(self, fk, delayed):
        gap = self.gap(fk[0], fk[1])
        cost = (1.0 - gap / self.margin).clamp(0, 3)
        return self.weight * cost * torch.where(delayed, self.recovery_scale, 1.0)


def segment_distance(a, b):
    """Closest points of two finite segments, including parallel and point cases."""
    u, v, w = a[..., 1, :] - a[..., 0, :], b[..., 1, :] - b[..., 0, :], a[..., 0, :] - b[..., 0, :]
    dot = lambda x, y: (x * y).sum(-1)
    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    s = ((uv * vw - vv * uw) / (uu * vv - uv.square()).clamp_min(1e-12)).clamp(0, 1)
    t = ((uv * s + vw) / vv.clamp_min(1e-12)).clamp(0, 1)
    s = ((uv * t - uw) / uu.clamp_min(1e-12)).clamp(0, 1)
    return (w + s.detach()[..., None] * u - t.detach()[..., None] * v).norm(dim=-1)

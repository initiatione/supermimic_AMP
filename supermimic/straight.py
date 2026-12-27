"""Straight-line feedback for batched Torch commands and standalone NumPy playback."""


class StraightHold:
    """Latch a line on entry, steering back toward it in the original world frame."""

    def __init__(self, xp):
        self.xp = xp
        self.origin = None
        self.direction = None

    def __call__(self, command, xy, yaw, *, reset=False, enabled=True):
        """Return a new command. Call once per control step with the unmodified request."""
        xp = self.xp
        vx = command[..., 0]
        active = (enabled & (abs(vx) > .1) & (abs(command[..., 1]) < 1e-5)
                  & (abs(command[..., 2]) < 1e-5))
        pose = xp.stack((xy[..., 0], xy[..., 1], yaw), axis=-1)
        direction = xp.where(active, xp.sign(vx), 0)
        if self.origin is None:
            self.origin = pose
        else:
            refresh = reset | (direction != self.direction)
            self.origin = xp.where(refresh[..., None], pose, self.origin)
        self.direction = direction
        angle = self.origin[..., 2]
        offset = xy - self.origin[..., :2]
        lateral = offset[..., 1] * xp.cos(angle) - offset[..., 0] * xp.sin(angle)
        error = xp.arctan2(xp.sin(yaw - angle), xp.cos(yaw - angle))
        # Unit gains in SI. Reverse steering when backing up, keep lateral feedback.
        vy = (-lateral).clip(-.65, .65)
        wz = (-error - direction * lateral).clip(-1., 1.)
        correction = xp.stack((vx, vy, wz), axis=-1)
        return xp.where(active[..., None], correction, command)

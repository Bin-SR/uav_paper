"""Lab yaw in map coordinates: positive toward the left, zero down +X."""
import torch


def lab_yaw(q):
    # The renderer maps the body X axis through diag(1, -1, -1).
    x, y, z, w = q.unbind(-1)
    return torch.atan2(-2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def desired_yaw(delta):
    # Fade to forward before the bearing becomes undefined over the chair.
    distance = delta.norm(dim=-1)
    blend = ((distance - .35) / .95).clamp(0, 1)
    blend = blend.square() * (3 - 2 * blend)
    return blend * torch.atan2(delta[:, 1], delta[:, 0].clamp_min(.05))


def yaw_error(target, actual):
    diff = target - actual
    return torch.atan2(diff.sin(), diff.cos())


def damp_drift(rates, pos, velocity, acceleration, goal, lane, passed):
    """Blend horizontal feedback into the old policy where yaw changes affect precision."""
    delta = goal - pos
    near = passed.float() * ((1.45 - delta.norm(dim=1)) / .85).clamp(0, 1)
    # In the narrow middle opening, damp lateral drift before reaching the box faces.
    middle = (lane.abs() < .5) & ~passed
    center = middle.float() * ((pos[:, 0] - .65) / .75).clamp(0, 1)
    dy = torch.where(middle, lane * .5 - pos[:, 1], delta[:, 1])
    error = torch.stack((delta[:, 0], dy), 1)
    desired_vel = (.95 * error).clamp(-.55, .55)
    desired_acc = 2.1 * (desired_vel - velocity)
    # In this simulator +roll and +pitch reduce lateral and forward thrust respectively.
    feedback = (.42 * (acceleration - desired_acc)).flip(1).clamp(-.4, .4)
    blend = torch.stack((torch.maximum(center, near), near), 1)
    return torch.lerp(rates, feedback, .85 * blend)

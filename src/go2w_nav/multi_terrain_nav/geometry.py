import torch

def yaw_from_quat(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_rotate(points, quaternion, inverse=False):
    angle = yaw_from_quat(quaternion)
    if inverse:
        angle = -angle
    while angle.ndim < points.ndim - 1:
        angle = angle.unsqueeze(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack(
        (c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1], points[..., 2]), -1
    )

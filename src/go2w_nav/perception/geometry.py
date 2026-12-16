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


def euler_xyz_to_matrix(rpy: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3) roll-pitch-yaw angles (intrinsic ZYX / extrinsic XYZ) to (..., 3, 3)."""
    r, p, y = rpy.unbind(-1)
    cr, sr = r.cos(), r.sin()
    cp, sp = p.cos(), p.sin()
    cy, sy = y.cos(), y.sin()
    row0 = torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), dim=-1)
    row1 = torch.stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), dim=-1)
    row2 = torch.stack((-sp, cp * sr, cp * cr), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    w, x, y, z = quat.unbind(-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    row0 = torch.stack((ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)), dim=-1)
    row1 = torch.stack((2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)), dim=-1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)

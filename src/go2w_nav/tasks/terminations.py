import torch


def physical_failures(course, root, feet, contacts, gz, vz, base_load):
    a, b = course.pits[course.tile].unbind(-1)
    x, y, z = root.unbind(-1)
    over_pit = (x > a) & (x < b)
    if course.exit_pits is not None:
        near, far = course.exit_pits[course.tile].unbind(-1)
        over_pit |= (x > near) & (x < far)
    course.inverted = (course.inverted + 1) * (gz > 0)
    course.body_load = (course.body_load + 1) * (base_load > 0.35)
    recovering = (vz > 0.02) & ((contacts & (feet[:, :, 2] > z[:, None] - 0.22)).any(-1))
    course.unstable = (course.unstable + 1) * ((gz > -0.30) & ~recovering)
    flags = {
        "outside": (y.abs() > course.half_width) | (x < 0.3) | (x > 15.7),
        "pit": (over_pit & (z < 0.05)) | (z < torch.minimum(course.gate[:, 1], torch.zeros_like(z)) - 0.35),
        "fall": (course.inverted >= 10) | (course.unstable >= 25) | (course.body_load >= 25),
    }
    return flags

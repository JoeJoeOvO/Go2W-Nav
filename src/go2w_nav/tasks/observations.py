from go2w_nav.perception.geometry import yaw_rotate
from go2w_nav.perception.latency import pose_delta


def observation(env):
    d = env.robot.data
    pos, quat = d.root_pos_w, d.root_quat_w
    goal = yaw_rotate(env.course.goal() + env.origin - pos, quat, inverse=True)
    scan_delta = pose_delta(pos, quat, env.vision_queue)
    return {"occ": env.occ, "proprio": env.skills.proprio(), "goal": goal, "scan_delta": scan_delta}

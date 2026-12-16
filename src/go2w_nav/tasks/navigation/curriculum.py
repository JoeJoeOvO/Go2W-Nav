from go2w_nav.planner.config import LEVELS, CourseConfig


def curriculum(level, episodes, wins, success, limits=None):
    limits = limits or CourseConfig()
    episodes = episodes + 1
    wins = wins + success.long()
    update = episodes >= limits.window_size
    direction = (wins >= limits.promote_wins).long() - (wins <= limits.demote_wins).long()
    return (level + update * direction).clamp(0, LEVELS - 1), episodes * ~update, wins * ~update

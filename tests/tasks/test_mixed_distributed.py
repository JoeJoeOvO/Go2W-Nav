"""CPU regression for the four-rank Mixed PPO update and terrain logs."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from go2w_nav.algorithms.common.metrics import aggregate, record_mixed
from go2w_nav.algorithms.hybrid_ppo.optimizer import update
from go2w_nav.planner.config import TERRAINS, PlannerConfig
from go2w_nav.tasks.mixed16 import profiles


class _Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))

    def evaluate(self, obs, *args, **kwargs):
        prediction = self.weight * obs["occ"]
        return prediction, prediction * 2, dict.fromkeys(("skill", "command", "mode"), prediction * 0)


def _step(x, batch, micro, limit=1.0):
    model = _Actor()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    args = SimpleNamespace(epochs=1, batch_size=batch, microbatch_size=micro, target_kl=limit,
                           skill_entropy=0., command_entropy=0., mode_entropy=0.)
    data = dict.fromkeys(("skill", "raw_command", "allowed", "command_mask", "log_prob", "value"), x * 0)
    data.update(adv=x.square(), returns=x / 2, occ_id=x, sample_uses=torch.zeros_like(x))
    stats = update(model, SimpleNamespace(read=lambda ids: ids), args, data, opt)
    return model.weight.detach(), stats, data["sample_uses"]


def _rank_check(rank, folder, expected):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=(folder / "init").as_uri())
    try:
        cfg = PlannerConfig(terrain="flat", num_envs=8192, rank=rank)
        families = profiles(cfg)
        assert all(p.rank == rank and p.num_envs == 512 for p in families.values())
        saved = {"mixed16": True, "terrain_configs": {k: asdict(c) for k, c in families.items()}}
        assert profiles(cfg, saved) == families

        # Unequal valid counts and a short last microbatch must still give one global update.
        x = torch.linspace(-1, 1, 19).tensor_split(4)[rank]
        weight, stats, uses = _step(x, 5, 2)
        torch.testing.assert_close(weight, expected)
        assert stats["updates"] == 1 and (uses == 1).all()
        weight, stats, uses = _step(x, 5, 2, limit=1e-6)
        assert stats["early_stop"] and not stats["updates"] and not uses.any()
        torch.testing.assert_close(weight, torch.tensor(0.1))

        ids = torch.arange(len(TERRAINS) * 2)
        env = SimpleNamespace(config=cfg, family_count=len(TERRAINS), ids=ids, level=ids * 0 + rank)
        samples = torch.full_like(ids, rank + 1)
        stats = {k: samples.view(-1, 2).sum(1) for k in (
            "episodes", "wins", "ticks", "decisions", "duration_sum", "gates", "gait_ticks",
            "climb_ticks", "rolling_ticks", "trot_ticks", "bound_ticks", "return_sum",
        )}
        rollout = SimpleNamespace(group_stats=stats, transitions={"env": ids})
        total = aggregate({k: v.sum() for k, v in stats.items()}, env.level)
        total["iteration"] = 1
        record_mixed(env, rollout, {"sample_uses": samples}, total, folder / str(rank), None)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_mixed_four_ranks_match_joint_update_and_write_global_counts(tmp_path):
    expected, _, _ = _step(torch.linspace(-1, 1, 19), 19, None)
    torch.multiprocessing.spawn(_rank_check, args=(tmp_path, expected), nprocs=4)
    assert not any((tmp_path / str(rank)).exists() for rank in (1, 2, 3))
    for name in TERRAINS:
        row = json.loads((tmp_path / "0/terrains" / name / "metrics.jsonl").read_text())
        assert row["envs"] == 8 and row["episodes"] == row["ppo_samples_used"] == 20
        assert row["ppo_distinct_samples"] == 8
        assert [row[f"nav_level_{i}"] for i in range(6)] == [2, 2, 2, 2, 0, 0]

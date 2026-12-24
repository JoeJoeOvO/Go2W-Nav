"""Workstation batch accounting with synthetic results only."""
import argparse
import csv
from dataclasses import make_dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HW = Path(__file__).resolve().parents[2] / "hardware"
sys.path.insert(0, str(HW))
from inference import runtime, swap
from sim2sim import batch, supervisor


def jobs(options=""):
    parser = argparse.ArgumentParser()
    batch.add_args(parser)
    return batch.plan(parser.parse_args(options.split()))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def result(settings, training="success", flow=True, park="observed_quiet"):
    fields = dict(terrain=settings["terrain"], level=settings["level"], lifecycle=settings["lifecycle"],
                  route=dict(settings, indoor_enclosure=False), envelope_mode="parkour", abi=runtime.ABI,
                  planner_name="planner", native_cpp_loop=settings["lifecycle"] == "full",
                  training_outcome=training, success=flow, park_status=park,
                  stop_reason="parked_quiet" if flow else "motion")
    return make_dataclass("Synthetic", list(fields))(**fields)


def test_plan_and_no_io_preview(tmp_path):
    matrix = jobs()
    assert len(matrix) == len({tuple(j.values()) for j in matrix}) == 384
    assert {j["terrain"] for j in matrix} == set(batch.TERRAINS)
    assert all(j["lifecycle"] == "full" and j["split"] == "validation" for j in matrix)
    sub = jobs("--terrains stairs_up boulder --levels 2 4 --variants 0 1 --navigation-seeds 9 11")
    assert len(sub) == 16 and sub[0]["terrain"] == "pyramid_stairs_inv"
    for options in ("--variants 4", "--terrains stairs_up pyramid_stairs_inv", "--levels 2 2",
                    "--navigation-seeds -1", "--map-seed -2"):
        with pytest.raises(ValueError):
            jobs(options)
    proc = subprocess.run(["bash", str(HW / "deploy.sh"), "batch", "--dry-run"], check=True,
                          env=dict(os.environ, GO2W_PYTHON=sys.executable, GO2W_SWAP_DIR=str(tmp_path / "no_model")),
                          capture_output=True, text=True)
    assert "384" in proc.stdout and not (tmp_path / "no_model").exists()


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "version", lambda name: "fixture")
    matrix = jobs("--terrains flat --levels 3 --lifecycle walk")

    def execute(simulate, code="fixed", pin="selected", check=lambda: None):
        monkeypatch.setattr(supervisor, "run_onboard_sim2sim", simulate)
        return batch.run(tmp_path, None, {"index": pin}, matrix, code, check, swap.write_json)

    return execute


def test_errors_have_no_vote_and_resume_retries_only_errors(run, tmp_path):
    calls = []

    def simulate(_, **kwargs):
        v = kwargs["variant"]
        calls.append(v)
        if v == 3:
            raise ValueError("missing input")
        return result(kwargs, "pit" if v == 1 else "success", v != 2, "none" if v == 2 else "observed_quiet")

    (tmp_path / "simulation.json").write_text("preserve")
    assert run(simulate) == 2 and calls == [0, 1, 2, 3]
    root = next((tmp_path / "batch").iterdir())
    total = read_csv(root / "summary.csv")[0]
    assert total["evaluated"] == "3" and total["errors"] == "1"
    assert total["training_pct"] == total["flow_pct"] == total["parking_pct"] == "66.67"
    assert total["both_pct"] == "33.33"
    assert json.loads(total["training_outcome_counts"]) == {"pit": 1}
    assert json.loads(total["flow_failure_counts"]) == {"motion": 1}
    assert "missing input" in read_csv(root / "trials.csv")[-1]["error"]
    calls.clear()

    def fixed(_, **kwargs):
        calls.append(kwargs["variant"])
        return result(kwargs)

    assert run(fixed) == 1 and calls == [3]
    assert read_csv(root / "summary.csv")[0]["both_pct"] == "50.0"
    assert run(fixed, code="new") == 0
    assert run(fixed, pin="other") == 0
    assert len(list((tmp_path / "batch").iterdir())) == 3
    assert (tmp_path / "simulation.json").read_text() == "preserve"


def test_interruption_resume_and_integrity(run, tmp_path):
    def interrupted(_, **kwargs):
        if kwargs["variant"] == 1:
            raise KeyboardInterrupt
        return result(kwargs)

    with pytest.raises(KeyboardInterrupt):
        run(interrupted)
    root = next((tmp_path / "batch").iterdir())
    assert read_csv(root / "summary.csv")[0]["pending"] == "3"
    calls = []

    def finish(_, **kwargs):
        calls.append(kwargs["variant"])
        return result(kwargs)

    assert run(finish) == 0 and calls == [1, 2, 3]
    calls.clear()
    assert run(finish) == 0 and not calls
    path = root / "00001.json"
    item = json.loads(path.read_text())
    item["record"]["result"]["success"] = False
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="损坏"):
        run(finish)


def test_change_during_run_does_not_publish_trial(run, tmp_path):
    changed = False

    def check():
        if changed:
            raise ValueError("changed")

    def simulate(_, **kwargs):
        nonlocal changed
        changed = True
        return result(kwargs)

    with pytest.raises(ValueError, match="changed"):
        run(simulate, check=check)
    root = next((tmp_path / "batch").iterdir())
    assert not (root / "00000.json").exists()
    total = read_csv(root / "summary.csv")[0]
    assert total["pending"] == "4" and total["training_pct"] == ""


def test_full_matrix_groups_and_human_report(tmp_path):
    matrix = jobs()
    records = {}
    for i, job in enumerate(matrix):
        records[i] = {"result": vars(result(job, "success" if job["level"] < 3 else "pit",
                                            job["variant"] != 0))}
    total = batch.report(tmp_path, matrix, records)
    assert total["training_pct"] == 50 and total["flow_pct"] == 75 and total["both_pct"] == 37.5
    assert len(read_csv(tmp_path / "summary.csv")) == 17 * 7
    assert len(read_csv(tmp_path / "trials.csv")) == 384
    report = (tmp_path / "report.md").read_text()
    assert "| 总计 | 384/384 | 50% | 75% | 100% | 37.5% |" in report
    assert "pit（192 场）" in report and "motion（96 场）" in report

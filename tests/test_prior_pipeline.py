"""Regression checks for the offline training and independent holdout protocol."""

import json
import sys

import numpy as np
import pytest
import torch

from go2w_nav.terrain_free_loco.prior.cli import train_main, evaluate_main
from go2w_nav.terrain_free_loco.prior.data import load_data, sha, save_json
from go2w_nav.terrain_free_loco.prior.geometry import equal_weights, fps
from go2w_nav.terrain_free_loco.prior.sampling import make_pairs
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder


def packed(path):
    lengths = np.array([18, 20, 16, 22, 2, 17])
    episodes = np.zeros((len(lengths), 7), np.int64)
    episodes[:, 0] = lengths
    episodes[:, 5] = [0, 1, 2, 0, 0, 1]
    n = lengths.sum()
    actions = np.random.default_rng(142).normal(size=(n, 16)).astype("f")
    event = np.zeros(n, np.int8)
    event[42] = 1
    np.savez(path / "data.npz", actions=actions, episodes=episodes, event=event)
    save_json(
        path / "audit.json",
        dict(
            frames=int(n),
            windows=int(np.maximum(lengths - 3, 0).sum()),
            groups=["gait"],
            data_sha256=sha(path / "data.npz"),
            checkpoint_hashes={"gait": "test"},
            action_interface=[],
        ),
    )
    return lengths


def test_packed_boundaries_and_audit(tmp_path):
    lengths = packed(tmp_path)
    data = load_data(tmp_path)
    episode = np.repeat(np.arange(len(lengths)), lengths)
    assert (episode[data.targets] == episode[data.targets - 3]).all()
    with (tmp_path / "data.npz").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError, match="SHA256"):
        load_data(tmp_path)


def test_trajectory_shards_exclude_gaps(tmp_path):
    for name in ("gait", "climb", "jump"):
        folder = tmp_path / name
        folder.mkdir()
        shards = []
        for k in range(3):
            path = folder / f"{k}.npz"
            np.savez(
                path,
                actions=np.zeros((7, 16)),
                episode_id=np.full(7, k),
                env_id=np.zeros(7),
                episode_step=np.array([0, 1, 2, 5, 6, 7, 8]),
                split=np.full(7, k),
            )
            shards.append(dict(file=path.name, sha256=sha(path)))
        save_json(
            folder / "manifest.json",
            dict(complete=True, action_interface=[], checkpoint_sha256=name, step_dt=0.02, shards=shards),
        )
    data = load_data(tmp_path)
    np.testing.assert_array_equal(data.targets, np.arange(6, 63, 7))


def test_fixed_free_design_and_training_only_centres():
    x = torch.arange(10).float().reshape(5, 2)
    c, labels, _ = fps(x, x[:1], 3)
    new, assigned, _ = fps(x, x[:1] + 1000, 3)
    np.testing.assert_array_equal(c, new)
    np.testing.assert_array_equal(labels, assigned)
    parent = np.array([0, 0, 0, 0, 2, 2])
    child = np.array([1, 1, 1, 3, 4, 4])
    np.testing.assert_allclose(equal_weights(parent, child), [1 / 12] * 3 + [0.25] * 3)
    pairs, design = make_pairs(parent, child)
    np.testing.assert_array_equal(pairs, make_pairs(parent, child)[0])
    assert pairs.shape == (4, 64, 2)
    assert design["parents"] == 2
    h, t = pairs.reshape(-1, 2).T
    assert (parent[h] == parent[t]).all() and (child[h] != child[t]).any()
    assert np.bincount(parent[h]).tolist() == [128, 0, 128]


def test_train_and_evaluate_both_stages(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    packed(tmp_path)

    def invoke(fn, conditional, *args):
        monkeypatch.setattr(sys, "argv", ["test", "--device", "cpu", "--data", str(tmp_path), *map(str, args)])
        fn(conditional)

    ae, cf = tmp_path / "ae", tmp_path / "cf"
    common = ["--epochs", "2", "--batch-size", "4", "--seeds", 42, 43]
    invoke(train_main, False, "--output", ae, *common)
    path = ae / "best.pt"
    model, _ = load_autoencoder(path)
    invoke(evaluate_main, False, "--ae", path, "--output", tmp_path / "rec", "--mode", "offline")
    invoke(train_main, True, "--ae", path, "--output", cf, *common)
    for run, metric in [(ae, "balanced"), (cf, "free_nll")]:
        result = json.loads((run / "training_report.json").read_text())
        assert result["selection_metric"] == metric
        assert result["score"] == min(r["score"] for r in result["runs"])
    state = torch.load(cf / "best.pt", weights_only=False, map_location="cpu")
    assert state["config"]["ae_sha256"] == sha(path)
    torch.testing.assert_close(state["planner_initial_history"], model.encode(torch.zeros(1, 16)).repeat(3, 1))
    invoke(evaluate_main, True, "--run", cf, "--ae", path, "--draws", 8, "--curves")
    report = json.loads((cf / "evaluation" / "test_report.json").read_text())
    assert (cf / "evaluation" / "training.png").is_file()
    assert report["action_probe"]["groups"]["gait_switch"]["n"] == 1
    assert report["groups"]["gait"]["switch_windows"] == 1
    assert report["holdout"]["windows"] == 13
    assert len(report["holdout"]["panel"]) == 4
    assert report["holdout"]["empirical"] == pytest.approx(report["empirical_nll"])
    with pytest.raises(ValueError, match="AE SHA256 mismatch"):
        invoke(evaluate_main, True, "--run", cf, "--ae", cf / "best.pt")

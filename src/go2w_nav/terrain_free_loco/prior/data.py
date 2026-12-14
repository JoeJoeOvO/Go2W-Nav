"""Action datasets with whole-trajectory splits and explicit valid target indices."""

from dataclasses import dataclass
import hashlib
import json
import numpy as np
import torch
from ..autoencoder import load_autoencoder


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def contiguous_indices(ep, env, steps, split):
    if len(ep) < 4:
        return np.empty((0, 4), dtype=np.int64)
    consecutive = np.diff(steps) == 1
    for field in (ep, env, split):
        consecutive &= field[1:] == field[:-1]
    return np.flatnonzero(consecutive[:-2] & consecutive[1:-1] & consecutive[2:])[:, None] + np.arange(4)


@dataclass
class Actions:
    actions: np.ndarray
    split: np.ndarray
    group: np.ndarray
    event: np.ndarray
    targets: np.ndarray
    episode: np.ndarray
    audit: dict

    def __post_init__(self):
        n = len(self.split)
        if self.actions.shape != (n, 16) or not np.isfinite(self.actions).all():
            raise ValueError("Expected finite [N,16] actions")
        if (
            self.event.shape != (n,)
            or self.episode.shape != (n,)
            or self.group.shape != (n,)
            or not np.isin(self.group, np.arange(len(self.audit["groups"]))).all()
        ):
            raise ValueError("Invalid action grouping")
        if set(np.unique(self.split)) != {0, 1, 2}:
            raise ValueError("Need train, validation and test trajectories")
        self.audit.setdefault("step_dt", 0.02)  # audited 50 Hz packed collection

    def check(self, config):
        for key in ("data_sha256", "checkpoint_hashes", "action_interface", "step_dt"):
            if config.get(key) != self.audit[key]:
                raise ValueError(f"Dataset mismatch: {key}")


def load_data(root):
    path = root / "data.npz"
    if not path.exists():
        return _from_shards(root)
    audit = json.loads((root / "audit.json").read_text())
    if sha(path) != audit["data_sha256"]:
        raise ValueError("Packed data SHA256 mismatch")
    with np.load(path) as f:
        a, e, event = f["actions"], f["episodes"], f["event"]
    if e.ndim != 2 or e.shape[1] != 7 or e.dtype.kind not in "iu":
        raise ValueError("Expected integer episode table: length,cell,wave,env,first,split,group")
    length = e[:, 0].astype(np.int64)
    if (length < 1).any() or length.sum() != len(a) or audit["frames"] != len(a):
        raise ValueError("Invalid packed episode lengths")
    start = length.cumsum() - length
    targets = np.flatnonzero(np.arange(len(a)) - np.repeat(start, length) >= 3)
    if len(targets) != audit["windows"]:
        raise ValueError("Window count differs from audit")
    return Actions(
        a.astype(np.float32, copy=False),
        np.repeat(e[:, 5], length),
        np.repeat(e[:, 6], length),
        event,
        targets,
        np.repeat(np.arange(len(length)), length),
        audit,
    )


def _from_shards(root):
    groups = ["gait", "climb", "jump"]
    audit = dict(groups=groups, checkpoint_hashes={})
    digest = hashlib.sha256()
    arrays, labels, splits, targets = [], [], [], []
    offset = 0
    for k, skill in enumerate(groups):
        folder = root / skill
        manifest = folder / "manifest.json"
        m = json.loads(manifest.read_text())
        if not m["complete"] or not m["shards"]:
            raise ValueError(f"Incomplete collection: {folder}")
        digest.update(sha(manifest).encode())
        audit["checkpoint_hashes"][skill] = m["checkpoint_sha256"]
        for key in ("step_dt", "action_interface"):
            if audit.setdefault(key, m[key]) != m[key]:
                raise ValueError(f"Incompatible {key} for {skill}")
        seen = set()
        for entry in m["shards"]:
            path = folder / entry["file"]
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Shard SHA256 mismatch: {path}")
            with np.load(path) as row:
                a = row["actions"].astype(np.float32, copy=False)
                ep, env, steps, split = (row[key] for key in ("episode_id", "env_id", "episode_step", "split"))
            if any(x.shape != (len(a),) for x in (ep, env, steps, split)) or not len(a):
                raise ValueError(f"Invalid trajectory columns: {path}")
            key = (env[0], ep[0])
            if key in seen or any(np.any(x != x[0]) for x in (ep, env, split)):
                raise ValueError(f"Expected one complete trajectory per shard: {path}")
            seen.add(key)
            arrays.append(a)
            splits.append(split)
            labels.append(np.full(len(a), k))
            targets.append(offset + contiguous_indices(ep, env, steps, split)[:, -1])
            offset += len(a)
    audit["data_sha256"] = digest.hexdigest()
    return Actions(
        np.concatenate(arrays),
        np.concatenate(splits),
        np.concatenate(labels),
        np.zeros(offset, np.int8),
        np.concatenate(targets),
        np.repeat(np.arange(len(arrays)), [len(a) for a in arrays]),
        audit,
    )


@torch.no_grad()
def encode(data, path, device):
    ae, state = load_autoencoder(path, device)
    data.check(state["config"])
    ae.requires_grad_(False)
    x = torch.as_tensor(data.actions, device=device)
    z = torch.cat([ae.encode(b) for b in x.split(65536)])
    if not torch.isfinite(z).all() or (z.abs() >= 1).any():
        raise ValueError("Nonfinite or saturated latent, cannot apply atanh")
    return ae, state, z

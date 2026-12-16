"""Storage and visual feature cache for one behavior policy."""

import torch


class PackedOccupancy:
    """Rollout-only storage for binary occupied/known planes. Pack x, low bit first."""

    def __init__(self, capacity, example, cpu=False):
        if example.dtype != torch.uint8 or example.shape[-1] % 8:
            raise ValueError("Expected binary uint8 OCC with width divisible by eight")
        self.shifts = torch.arange(8, dtype=torch.uint8, device=example.device)
        shape = (capacity, *example.shape[1:-1], example.shape[-1] // 8)
        device = example.device
        nbytes = capacity * (example[0].numel() // 8)
        if cpu or (device.type == "cuda" and nbytes > torch.cuda.mem_get_info(device)[0] * 0.45):
            device = torch.device("cpu")
        self.buffer = torch.empty(shape, dtype=torch.uint8, device=device)

    def write(self, start, occ):
        bits = occ.unflatten(-1, (-1, 8))
        packed = (bits << self.shifts).sum(dim=-1, dtype=torch.uint8)
        self.buffer[start : start + len(occ)].copy_(packed)

    def read(self, indices):
        packed = self.buffer.index_select(0, indices.to(self.buffer.device)).to(self.shifts.device)
        return (packed.unsqueeze(-1) >> self.shifts).bitwise_and_(1).flatten(-2)


class ObservationStore:
    """Visual state is cached only during a single frozen behaviour-policy rollout."""

    def __init__(self, env, model, args, policy_version=0):
        self.policy_version = policy_version
        self.env, self.model, self.args = env, model, args
        self.version = torch.full_like(env.ids, -1)
        self.visual = torch.empty(len(env.ids), 128, device=env.device)
        self.indices = torch.zeros_like(env.ids)
        self.size = 0
        self.frames = None
        self.stats = {}

    @torch.no_grad()
    def predict(self, store):
        env = self.env
        obs = env.observe()
        ids = env.ids[self.version != env.scan_version]
        self.version.copy_(env.scan_version)
        if len(ids):
            for chunk in ids.split(env.config.sensor_batch_size):
                self.visual[chunk] = self.model.encode_occ(obs["occ"][chunk])
            if store:
                if self.frames is None:
                    count = self.args.horizon * len(env.ids)
                    self.frames = PackedOccupancy(count, obs["occ"], cpu=self.args.cpu_occ)
                # Boolean indexing of env.ids preserves ascending order for partial scan delivery.
                occ = obs["occ"] if len(ids) == len(env.ids) else obs["occ"][ids]
                self.frames.write(self.size, occ)
                self.indices[ids] = torch.arange(len(ids), device=env.device) + self.size
                self.size += len(ids)
        return obs, self.model.forward_from_vis(self.visual, obs)

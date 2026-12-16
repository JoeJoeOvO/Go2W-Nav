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

    def pack(self, occ):
        bits = occ.unflatten(-1, (-1, 8))
        return (bits << self.shifts).sum(dim=-1, dtype=torch.uint8)

    def write_packed(self, start, packed):
        self.buffer[start : start + len(packed)].copy_(packed)

    def write(self, start, occ):
        self.write_packed(start, self.pack(occ))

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
        self.packed_cache = None
        self.amp_bf16 = (
            bool(getattr(args, "amp_bf16", False))
            and torch.device(env.device).type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.stats = {}

    @torch.no_grad()
    def predict(self, store, *, cache_packed=False):
        env = self.env
        obs = env.observe()
        ids = env.ids[self.version != env.scan_version]
        self.version.copy_(env.scan_version)
        if len(ids):
            full = len(ids) == len(env.ids)
            if self.amp_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for chunk in ids.split(env.config.sensor_batch_size):
                        self.visual[chunk] = self.model.encode_occ(obs["occ"][chunk])
            else:
                for chunk in ids.split(env.config.sensor_batch_size):
                    self.visual[chunk] = self.model.encode_occ(obs["occ"][chunk])
            if store or cache_packed:
                if self.frames is None:
                    count = self.args.horizon * len(env.ids)
                    self.frames = PackedOccupancy(count, obs["occ"], cpu=self.args.cpu_occ)
                # Boolean indexing of env.ids preserves ascending order for partial scan delivery.
                occ = obs["occ"] if full else obs["occ"][ids]
                packed = self.frames.pack(occ)
                if cache_packed:
                    if self.packed_cache is None:
                        self.packed_cache = torch.empty(
                            (len(env.ids), *packed.shape[1:]), dtype=torch.uint8, device=packed.device
                        )
                    if full:
                        self.packed_cache.copy_(packed)
                    else:
                        self.packed_cache[ids] = packed
                if store:
                    self.frames.write_packed(self.size, packed)
                    self.indices[ids] = torch.arange(len(ids), device=env.device) + self.size
                    self.size += len(ids)
        return obs, self.model.forward_from_vis(self.visual, obs)

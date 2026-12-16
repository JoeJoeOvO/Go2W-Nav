"""Storage and visual feature cache for one behavior policy."""

import torch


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
                    device = env.device
                    if self.args.cpu_occ or (
                        str(device).startswith("cuda")
                        and count * env.occ[0].numel() > torch.cuda.mem_get_info(device)[0] * 0.45
                    ):
                        device = "cpu"
                    self.frames = torch.empty((count, *env.occ.shape[1:]), dtype=torch.uint8, device=device)
                self.frames[self.size : self.size + len(ids)].copy_(env.occ[ids])
                self.indices[ids] = torch.arange(len(ids), device=env.device) + self.size
                self.size += len(ids)
        return obs, self.model.forward_from_vis(self.visual, obs)

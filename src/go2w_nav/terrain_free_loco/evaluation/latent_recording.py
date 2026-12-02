"""Optional action AE adapter and bounded-rate latent recording for existing players."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder


class LatentRecorder:
    def __init__(self, checkpoint, skill_checkpoint, skill, device, output=None, stride=5):
        self.model, state = load_autoencoder(checkpoint, device)
        self.model.requires_grad_(False)
        digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        if state['config']['checkpoint_hashes'][skill] != digest(skill_checkpoint):
            raise ValueError('AE and skill checkpoint provenance mismatch')
        self.output=Path(output) if output else None
        if self.output and (self.output.exists() or self.output.with_suffix('.json').exists()):
            raise ValueError('Latent output already exists')
        self.stride=stride;self.step=0;self.rows=[];self.last_error=0.;self.last_norm=0.
        self.meta={'skill':skill,'ae_sha256':digest(checkpoint),'skill_sha256':digest(skill_checkpoint),'stride':stride,
                   'pipeline':'live observation -> frozen skill -> action -> encoder -> latent -> decoder -> executed action'}

    def __call__(self, action, command, case=0, phase=0):
        reconstructed,z=self.model(action)
        if not torch.isfinite(reconstructed).all():raise ValueError('Nonfinite reconstructed action')
        self.last_error=float((reconstructed-action).square().mean().sqrt())
        self.last_norm=float(z.norm(dim=-1).mean())
        if self.output and self.step%self.stride==0:
            n=len(action)
            cpu=lambda t:t.detach().cpu().numpy().copy()
            phase_array=cpu(phase) if torch.is_tensor(phase) else np.full(n,phase)
            self.rows.append(dict(action=cpu(action),latent=cpu(z),reconstructed=cpu(reconstructed),
                command=cpu(command),case=np.full(n,case),phase=phase_array,step=np.full(n,self.step),env_id=np.arange(n)))
        self.step+=1
        return reconstructed

    def save(self, complete=True, **metadata):
        if not self.output or not self.rows:return
        self.output.parent.mkdir(parents=True,exist_ok=True)
        data={k:np.concatenate([r[k] for r in self.rows]) for k in self.rows[0]}
        np.savez_compressed(self.output,**data)
        self.meta.update(complete=complete,steps=self.step,samples=len(data['latent']),**metadata)
        self.output.with_suffix('.json').write_text(json.dumps(self.meta,indent=2))


def configure_small_scene(cfg):
    """Allocation limits for <=4-robot visualization; dynamics settings unchanged."""
    if cfg.scene.num_envs>4:raise ValueError('Small-scene buffers require <=4 environments')
    capacities={'gpu_max_rigid_contact_count':2**18,'gpu_max_rigid_patch_count':2**14,
        'gpu_found_lost_pairs_capacity':2**17,'gpu_found_lost_aggregate_pairs_capacity':2**18,
        'gpu_total_aggregate_pairs_capacity':2**17,'gpu_collision_stack_size':2**24,
        'gpu_heap_capacity':2**24,'gpu_temp_buffer_capacity':2**22,
        'gpu_max_soft_body_contacts':2**14,'gpu_max_particle_contacts':2**14}
    for key,value in capacities.items():setattr(cfg.sim.physx,key,value)

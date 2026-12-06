from __future__ import annotations

import numpy as np
import torch
import trimesh
from isaaclab.terrains import TerrainImporter
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import BANK_PATH
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import ParkourReferenceBank
from go2w_nav.terrain_free_loco.skills.jump.mdp.parkour_reference import terrain_mesh


class ParkourBankTerrainImporter(TerrainImporter):

    def import_ground_plane(self, name, size=None):
        import omni.usd
        from pxr import UsdPhysics

        if self.cfg.env_spacing < 30:
            raise ValueError("Recorded banks need at least 30 m between environment origins")
        bank = ParkourReferenceBank(self.cfg.reference_bank_path)
        origins = self._compute_env_origins_grid(self.cfg.num_envs, self.cfg.env_spacing).cpu().numpy()
        templates = [terrain_mesh(e) for e in bank.entries]
        motions, locomotion = bank.layout(
            torch.arange(self.cfg.num_envs), self.cfg.locomotion_slots, self.cfg.obstacle_repeat
        )
        loco_mesh = None
        if self.cfg.locomotion_tile_size is not None:
            sx, sy = self.cfg.locomotion_tile_size
            if sx <= 0 or sy <= 0 or sx >= self.cfg.env_spacing or sy >= self.cfg.env_spacing:
                raise ValueError("Locomotion tile dimensions must be positive and smaller than env_spacing")
            loco_mesh = trimesh.creation.box(extents=(sx, sy, 1.0))
            loco_mesh.apply_translation((0, 0, -0.5))
        vertices, faces, offset = ([], [], 0)
        for i, origin in enumerate(origins):
            mesh = loco_mesh if (loco_mesh is not None and bool(locomotion[i])) else templates[int(motions[i])]
            vertices.append(mesh.vertices + origin)
            faces.append(mesh.faces + offset)
            offset += len(mesh.vertices)
        mesh = trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces), process=False)
        self.import_mesh(name, mesh)
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(self.cfg.prim_path + f"/{name}/mesh")
        UsdPhysics.MeshCollisionAPI.Apply(prim).GetApproximationAttr().Set("none")


@configclass
class ParkourBankTerrainCfg(TerrainImporterCfg):
    class_type: type = ParkourBankTerrainImporter
    reference_bank_path: str = str(BANK_PATH)
    locomotion_slots: int = 0
    locomotion_tile_size: tuple[float, float] | None = None
    obstacle_repeat: int = 1

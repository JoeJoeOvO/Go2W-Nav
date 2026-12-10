"""Separate physical platform solids while preserving the full raycast mesh."""
import numpy as np
import trimesh
from pxr import UsdGeom, UsdPhysics
from isaaclab.terrains import TerrainImporter
from isaaclab.terrains.utils import create_prim_from_mesh
import isaaclab.sim as sim_utils


def platform_face_mask(vertices, faces, platform_origins):
    """Select only the six known box solids, never the surrounding ground."""
    triangles=vertices[faces]
    low=triangles.min(1);high=triangles.max(1)
    selected=np.zeros(len(faces),dtype=bool)
    for level,origin in enumerate(platform_origins):
        center=origin+np.array([4.5,0.,0.])
        height=.2+.08*level
        lo=center+np.array([-1.,-1.,0.]);hi=center+np.array([1.,1.,height])
        box=((low>=lo-1e-4)&(high<=hi+1e-4)).all(1)&(high[:,2]>origin[2]+1e-4)
        # Top and four sides: bottom is coplanar with ground and stays in ordinary contacts.
        if box.sum()!=10:raise RuntimeError(f'Expected 10 exposed platform triangles, got {box.sum()} at level {level}')
        selected |= box
    return selected


class PlatformContactTerrainImporter(TerrainImporter):
    def __init__(self,cfg):
        super().__init__(cfg)
        stage=sim_utils.get_current_stage()
        path=cfg.prim_path+'/terrain/mesh'
        prim=stage.GetPrimAtPath(path);mesh=UsdGeom.Mesh(prim)
        vertices=np.asarray(mesh.GetPointsAttr().Get());faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        selected=platform_face_mask(vertices,faces,self.terrain_origins[:,8].cpu().numpy())
        # Retain original mesh for raycasts/visuals; disable its collider to prevent double contacts.
        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        for name,mask in [('platform_contacts',selected),('other_contacts',~selected)]:
            sub=trimesh.Trimesh(vertices=vertices,faces=faces[mask],process=False);sub.remove_unreferenced_vertices()
            create_prim_from_mesh(cfg.prim_path+'/'+name,sub,physics_material=cfg.physics_material)
            UsdGeom.Imageable(stage.GetPrimAtPath(cfg.prim_path+'/'+name)).MakeInvisible()
        print('PLATFORM_COLLIDERS_SPLIT',int(selected.sum()),'triangles',flush=True)

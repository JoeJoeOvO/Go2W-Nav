"""Repo2 nine-family geometry, with family-specific safe reset origins.

Adapted from OmniBot-skill-planner-multigpu planner_nine_terrain.py and
planner_course.py. No dependency on the reference checkout. Rough presets are
explicitly pinned here. Origins denote support surfaces, not root positions.
"""
import numpy as np
import torch
import trimesh
import isaaclab.terrains as tg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform_cfg import MeshHighPlatformTerrainCfg

from ..config import NINE_FAMILIES, SIDE_FAMILIES
from .layout import course_layout, LEVELS, INSTANCES, SIZE


def box(x0,x1,y0,y1,z0,z1):
    mesh=trimesh.creation.box(extents=(x1-x0,y1-y0,z1-z0))
    mesh.apply_translation(((x0+x1)/2,(y0+y1)/2,(z0+z1)/2))
    return mesh


def gap_terrain(difficulty,cfg):
    x,y=cfg.size;start=6.;end=start+.2+.4*float(np.clip(difficulty,0,1))
    return [box(0,start,0,y,-.2,0),box(start,end,0,y,-1.2,-1.),box(end,x,0,y,-.2,0)],np.array([1.5,y/2,0.])


def low_pass_terrain(difficulty,cfg):
    x,y=cfg.size;c=y/2;h=.65-.05*min(5,int(float(difficulty)*6))
    meshes=[box(0,x,0,y,-.2,0),box(6,8.4,c-1.8,c+1.8,h,h+.15)]
    for sign in (-1,1):
        center=c+sign*1.7
        meshes.append(box(6,8.4,center-.08,center+.08,0,h))
    return meshes,np.array([1.5,c,0.])


@configclass
class GapCfg(tg.SubTerrainBaseCfg):
    function=gap_terrain


@configclass
class LowPassCfg(tg.SubTerrainBaseCfg):
    function=low_pass_terrain


def obstacle_mesh(name, tile):
    """Tile-local mesh, centered at (0, 0) with floor at z=0."""
    left, right = tile.x - tile.width_x/2, tile.x + tile.width_x/2
    bottom, top = tile.y - tile.width_y/2, tile.y + tile.width_y/2
    h = tile.height
    if name == 'gap':
        meshes = [box(a, b, c, d, -1., 0.) for a, b in ((-8., left), (right, 8.))
                  for c, d in ((-8., bottom), (top, 8.))]
        meshes.append(box(-8., 8., -8., 8., -1.15, -1.))
    else:
        meshes = [box(-8., 8., -8., 8., -.2, 0.)]
        if name == 'high_platform':
            meshes.append(box(left, right, bottom, top, 0., h))
        else:
            meshes.extend([box(left, right, bottom, top, h, h+.15),
                           box(left, right, bottom, bottom+.16, 0., h),
                           box(left, right, top-.16, top, 0., h)])
    return trimesh.util.concatenate(meshes)


class IsolatedTerrainGenerator(tg.TerrainGenerator):
    """Physical placement is shuffled. Logical origins are [level, instance]."""

    def _generate_curriculum_terrains(self):
        (name, sub), = self.cfg.sub_terrains.items()
        logical = np.zeros_like(self.terrain_origins)
        for tile in course_layout(name, self.cfg.seed):
            if name in SIDE_FAMILIES:
                mesh = obstacle_mesh(name, tile)
            else:
                mesh = self._surface_mesh(name, sub, tile)
            row, col = divmod(tile.slot, INSTANCES)
            self._add_sub_terrain(mesh, np.zeros(3), row, col, sub)
            logical[tile.level, tile.instance] = self.terrain_origins[row, col]
        self.terrain_origins = logical

    def _surface_mesh(self, name, sub, tile):
        if name.startswith('pyramid_stairs'):
            sub = sub.replace(step_width=tile.width_x, platform_width=tile.width_y)
        elif name.startswith('hf_pyramid_slope'):
            sub = sub.replace(platform_width=tile.width_y)
        elif name == 'random_rough':
            sub = sub.replace(noise_range=(.02, .10), noise_step=.01)
        # Isaac Lab's boxes and rough tiles use global RNGs. Keep PPO and other ranks independent.
        numpy_state = np.random.get_state()
        try:
            devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                np.random.seed(tile.seed)
                torch.random.default_generator.manual_seed(tile.seed)
                if devices:
                    torch.cuda.manual_seed(tile.seed)
                mesh, _ = self._get_terrain_mesh(tile.difficulty, sub)
        finally:
            np.random.set_state(numpy_state)
        if name == 'random_rough':
            v = mesh.vertices
            v[:, 2] = np.where(v[:, 2] > .001, .02 + (v[:, 2]-.02)*(tile.height-.02)/.08, 0.)
            v[np.abs(v[:, :2]).max(1) <= 1.52, 2] = .045
        return mesh


class NineTerrainGenerator(tg.TerrainGenerator):
    """Exactly one column per family; optional shuffled physical layout.

    Logical origins always retain [difficulty level, family] indexing.
    """
    def _generate_curriculum_terrains(self):
        rows,cols=self.cfg.num_rows,self.cfg.num_cols
        if cols!=len(self.cfg.sub_terrains):raise ValueError('One column per family required')
        layout=np.arange(rows*cols)
        if self.cfg.shuffle_tiles:layout=np.random.default_rng(self.cfg.seed+1_000_003).permutation(layout)
        origins=np.zeros_like(self.terrain_origins)
        for family,(name,sub) in enumerate(self.cfg.sub_terrains.items()):
            for level in range(rows):
                lo,hi=self.cfg.difficulty_range
                difficulty=lo+(hi-lo)*(level+self.np_rng.uniform())/rows
                mesh,origin=self._get_terrain_mesh(difficulty,sub)
                row,col=np.unravel_index(layout[level*cols+family],(rows,cols))
                self._add_sub_terrain(mesh,origin,row,col,sub)
                origins[level,family]=self.terrain_origins[row,col]
        self.terrain_origins=origins


@configclass
class NineTerrainGeneratorCfg(tg.TerrainGeneratorCfg):
    class_type=NineTerrainGenerator
    shuffle_tiles: bool=True


def nine_terrain_cfg(seed=42, shuffle=True, terrain=None):
    terrains={
        'pyramid_stairs':tg.MeshPyramidStairsTerrainCfg(step_height_range=(.05,.23),step_width=.3,platform_width=3.,border_width=1.,holes=False),
        'pyramid_stairs_inv':tg.MeshInvertedPyramidStairsTerrainCfg(step_height_range=(.05,.23),step_width=.3,platform_width=3.,border_width=1.,holes=False),
        'boxes':tg.MeshRandomGridTerrainCfg(grid_width=.45,grid_height_range=(.05,.2),platform_width=2.),
        'random_rough':tg.HfRandomUniformTerrainCfg(noise_range=(.02,.10),noise_step=.02,border_width=.25),
        'hf_pyramid_slope':tg.HfPyramidSlopedTerrainCfg(slope_range=(0.,.4),platform_width=2.,border_width=.25),
        'hf_pyramid_slope_inv':tg.HfInvertedPyramidSlopedTerrainCfg(slope_range=(0.,.4),platform_width=2.,border_width=.25),
        'gap':GapCfg(), 'low_pass':LowPassCfg(),
        'high_platform':MeshHighPlatformTerrainCfg(platform_height_range=(.2,.6),num_height_levels=6,platform_start_x=5.,platform_length=2.,platform_width=2.,spawn_x=1.5),
    }
    if terrain is not None:
        terrains = {terrain: terrains[terrain]}
        shuffle = True
    for cfg in terrains.values():
        cfg.proportion = 1 / len(terrains)
    generator = IsolatedTerrainGenerator if terrain else NineTerrainGenerator
    return NineTerrainGeneratorCfg(class_type=generator, seed=seed,curriculum=True,size=(SIZE,SIZE),border_width=2.,num_rows=LEVELS,num_cols=INSTANCES,
        difficulty_range=(0.,1.),use_cache=False,color_scheme='none',horizontal_scale=.1,vertical_scale=.005,
        slope_threshold=.75,sub_terrains=terrains,shuffle_tiles=shuffle)

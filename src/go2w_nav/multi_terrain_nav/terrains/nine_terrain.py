"""Repo2 nine-family geometry, with family-specific safe reset origins.

Adapted from OmniBot-skill-planner-multigpu planner_nine_terrain.py and
planner_course.py. No dependency on the reference checkout. Rough presets are
explicitly pinned here. Origins denote support surfaces, not root positions.
"""
import numpy as np
import trimesh
import isaaclab.terrains as tg
from isaaclab.utils import configclass
from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform_cfg import MeshHighPlatformTerrainCfg

ROUGH_FAMILIES = ('pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv')
NINE_FAMILIES = ROUGH_FAMILIES + ('gap','low_pass','high_platform')
SIDE_FAMILIES = NINE_FAMILIES[-3:]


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
        for family,sub in enumerate(self.cfg.sub_terrains.values()):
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


def nine_terrain_cfg(seed=42,shuffle=True):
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
    for cfg in terrains.values():cfg.proportion=1/9
    return NineTerrainGeneratorCfg(seed=seed,curriculum=True,size=(16.,16.),border_width=2.,num_rows=6,num_cols=9,
        difficulty_range=(0.,1.),use_cache=False,color_scheme='none',horizontal_scale=.1,vertical_scale=.005,
        slope_threshold=.75,sub_terrains=terrains,shuffle_tiles=shuffle)

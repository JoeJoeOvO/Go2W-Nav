"""Actual Jump collection settings, shared with its inspection preview."""

def jump_collection_config(num_envs, device, seed, max_episode_steps=600):
    from go2w_nav.terrain_free_loco.tasks import configs
    from isaaclab.terrains import TerrainImporter
    import isaaclab.sim as sim_utils
    class GrayFlatTerrainImporter(TerrainImporter):
        """Same untextured matte-gray ground geometry as play_jump."""
        def import_ground_plane(self, name, size=None):
            import trimesh
            import math
            # Training uses 32m env spacing; the play-only 60m box cannot
            # support a parallel batch. Preserve material, cover every arena.
            extent = max(60.0, (math.ceil(math.sqrt(num_envs))+1)*32.0)
            mesh = trimesh.creation.box(extents=(extent, extent, 1.0))
            mesh.apply_translation((0.0, 0.0, -0.5))
            self.import_mesh(name, mesh)
    cfg, agent = configs('Go2W-Nav-Jump-v0', play=False)
    cfg.seed = seed
    cfg.sim.device = device
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = max_episode_steps * cfg.decimation * cfg.sim.dt
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    cfg.commands.parkour.adaptive_flat_sampling = False
    cfg.commands.parkour.debug_vis = False
    # Replace obstacle-bank collision geometry with the standard flat plane.
    cfg.scene.terrain.class_type = GrayFlatTerrainImporter
    cfg.scene.terrain.terrain_type = 'plane'
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.45,0.45,0.45), roughness=0.8, metallic=0.0)
    # Obstacle reference-state resets may start on elevated surfaces which no
    # longer exist. Inspect complete ground-start jumps on the flat plane.
    cfg.events.reset_base.params['reference_probability'] = 0.0
    cfg.events.reset_base.params['approach_start_x_range'] = (-1.2, -1.2)
    cfg.events.reset_base.params['approach_start_y_range'] = (0.0, 0.0)
    cfg.events.reset_base.params['approach_yaw_range'] = (0.0, 0.0)
    cfg.events.reset_base.params['locomotion_slots'] = 0
    cfg.scene.terrain.locomotion_slots = 0
    command = cfg.commands.parkour
    command.locomotion_slots = 0
    command.fixed_jump_trigger = True
    command.initial_position_x = -1.2
    command.approach_timeout = 15.0
    command.command_schedule = None
    command.continuous_target_height_range = (0.1, 0.3)
    command.continuous_target_x_range = (command.front_leg_takeoff_line_x + 0.3,
                                         command.front_leg_takeoff_line_x + 1.0)
    command.continuous_target_y_range = (-0.25, 0.25)
    command.collect_evaluation_records = True
    return cfg, agent

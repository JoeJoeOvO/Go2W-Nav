"""Playback-only PhysX buffer sizing for small scenes."""


def configure_small_scene(cfg):
    """Allocation limits for <=4-robot visualization; dynamics settings unchanged."""
    if cfg.scene.num_envs>4:raise ValueError('Small-scene buffers require <=4 environments')
    capacities={'gpu_max_rigid_contact_count':2**18,'gpu_max_rigid_patch_count':2**14,
        'gpu_found_lost_pairs_capacity':2**17,'gpu_found_lost_aggregate_pairs_capacity':2**18,
        'gpu_total_aggregate_pairs_capacity':2**17,'gpu_collision_stack_size':2**24,
        'gpu_heap_capacity':2**24,'gpu_temp_buffer_capacity':2**22,
        'gpu_max_soft_body_contacts':2**14,'gpu_max_particle_contacts':2**14}
    for key,value in capacities.items():setattr(cfg.sim.physx,key,value)

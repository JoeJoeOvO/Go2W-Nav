"""Playback-independent task sequencing; no simulator dependency.

Stages 0..2: local tasks, increasing distance. Stage 3: adjacent tiles.
Stage 4: occasional roof goals. Geometry levels remain a separate curriculum.
"""
import torch


class GoalCurriculum:
    fields = ('stage', 'trials', 'wins')

    def __init__(self, bank, count, cfg):
        self.bank, self.cfg = bank, cfg
        self.stage = torch.full((count,), cfg.navigation_initial_stage, device=bank.device, dtype=torch.long)
        self.trials = torch.zeros_like(self.stage)
        self.wins = torch.zeros_like(self.stage)
        self.phase = torch.zeros_like(self.stage)
        self.anchor = torch.zeros_like(self.stage)

    def reset(self, ids, tiles):
        self.anchor[ids] = tiles
        self.phase[ids] = 0

    def sample(self, positions, levels, ids):
        b = self.bank
        current = b.locate(positions)
        target = current.clone()
        labels = torch.zeros_like(current)
        result = torch.empty_like(positions)
        support = positions[:, 2].clone()
        locked = (self.anchor[ids]%9 >= 6) & (self.phase[ids]<2)
        for stage in range(5):
            stage_ids = (self.stage[ids] == stage).nonzero().flatten()
            for tile in current[stage_ids].unique().tolist():
                ix = stage_ids[current[stage_ids] == tile]
                env_ids = ids[ix]
                # Locked local task always belongs to its reset tile.
                if stage < 3 or self.cfg.local_navigation_only:
                    target[ix] = self.anchor[env_ids]
                else:
                    eligible = b.connections[tile] & (b.family != b.family[tile])
                    can = eligible[None] & (torch.arange(len(b.centers), device=b.device)[None]//9 <= levels[ix,None])
                    chance = self.cfg.cross_terrain_probability * (.5 if stage == 3 else 1.)
                    cross = (torch.rand(len(ix),device=b.device)<chance) & can.any(-1)
                    # Finish top->ground / inside->outside before cross-terrain tasks.
                    cross &= ~((self.anchor[env_ids]%9 >= 6) & (self.phase[env_ids]<2))
                    if cross.any():
                        target[ix[cross]] = torch.multinomial(can[cross].float(),1).flatten()
        target[locked] = self.anchor[ids[locked]]
        for tile in target.unique().tolist():
            ix = (target == tile).nonzero().flatten(); eid = ids[ix]
            candidates = b.positions[tile]; xy = candidates[:,:2]-b.centers[tile,:2]
            distance = (candidates[None,:,:2]-positions[ix,None,:2]).norm(dim=-1)
            stages = self.stage[eid]; phase = self.phase[eid]; family=tile%9
            allowed = b.valid[tile][None].expand(len(ix),-1).clone()

            local_rows=(stages<3)|locked[ix]|self.cfg.local_navigation_only
            width={6:1.5,7:1.35,8:.8}.get(family,7.5)
            allowed[local_rows] &= ((xy.abs().amax(-1)<=7.5)&(xy[:,1].abs()<=width))[None]
            special = ((self.anchor[eid] == tile) & (phase<2)) if family>=6 else torch.zeros(len(ix),device=b.device,dtype=torch.bool)
            if family == 8:
                top = b.kind[tile]==1
                # Opposite-side landing, beyond the platform end x=-1.
                ground = (b.kind[tile]==2)&(xy[:,0]>-.3)&(xy[:,0]<2.5)&(xy[:,1].abs()<.65)
                allowed[special] &= torch.where((phase[special]==0)[:,None],top[None],ground[None])
            elif family == 7:
                inside=b.kind[tile]==3
                outside=(b.kind[tile]==5)&(xy[:,0]>1.)&(xy[:,0]<3.)&(xy[:,1].abs()<1.1)
                allowed[special] &= torch.where((phase[special]==0)[:,None],inside[None],outside[None])
                free=~special
                roof=(stages>=4)&(torch.rand(len(ix),device=b.device)<.1)&free
                allowed[free & ~roof] &= (b.kind[tile]!=4)[None]
                allowed[roof] &= (b.kind[tile]==4)[None]
            elif family == 6:
                # Gap starts at x=-2 and ends no later than -1.4.
                far=(xy[:,0]>-.8)&(xy[:,0]<2.)&(xy[:,1].abs()<1.2)
                near=(xy[:,0]<-2.8)&(xy[:,0]>-5.)&(xy[:,1].abs()<1.2)
                allowed[special] &= torch.where((phase[special]==0)[:,None],far[None],near[None])
            caps = distance.new_tensor([3.,6.,12.,20.,28.])[stages]
            within=(distance>=self.cfg.goal_min_distance)&(distance<=caps[:,None])
            # Semantic obstacle goals take precedence over a short-distance cap.
            bounded=allowed&within
            fallback=special & ~bounded.any(-1)
            bounded[fallback]=allowed[fallback] & (distance[fallback]>.55)
            if not bounded.any(-1).all():
                # Finite bank: use closest valid nontrivial target, not a different goal type.
                missing=~bounded.any(-1)
                valid=allowed[missing]&(distance[missing]>.55)
                if not valid.any(-1).all():raise RuntimeError(f'No valid curriculum goal: tile={tile}')
                closest=distance[missing].masked_fill(~valid,float('inf')).argmin(-1)
                bounded[missing]=False
                bounded[missing,closest]=True
            pick=torch.multinomial(bounded.float(),1).flatten()
            result[ix]=candidates[pick];labels[ix]=b.kind[tile,pick];support[ix]=b.support[tile,pick]
        return result,target,labels,support,current

    def violation(self, positions, ids):
        local=(self.stage[ids]<3)|((self.anchor[ids]%9>=6)&(self.phase[ids]<2))|self.cfg.local_navigation_only
        xy=positions[:,:2]-self.bank.centers[self.anchor[ids],:2]
        outside=xy.abs().amax(-1)>7.5
        family=self.anchor[ids]%9
        # Keep side-spawn tasks in a corridor; changing Y cannot bypass the obstacle.
        width=torch.where(family==8, .8, torch.where(family==7,1.35,1.5))
        outside |= (family>=6)&(xy[:,1].abs()>width)
        return local & outside

    def advance(self, success):
        self.phase[success] += 1

    def update(self, ids, successful, enabled):
        self.trials[ids]+=1;self.wins[ids]+=successful.long()
        ready=ids[self.trials[ids]>=self.cfg.navigation_stage_trials]
        if enabled and len(ready):
            ratio=self.wins[ready]/self.trials[ready]
            delta=(ratio>=.75).long()-(ratio<=.25).long()
            self.stage[ready]=(self.stage[ready]+delta).clamp(0,2 if self.cfg.local_navigation_only else 4)
        self.trials[ready]=0;self.wins[ready]=0


def curriculum_outcomes(success, failure, episode_timeout, segment_timeout, completed, family, stage):
    """Return independent masks; intermediate success is not complete-task success."""
    success = success & ~failure
    required = torch.where(family>=6,2,1)
    required = torch.where(stage>=3,required+2,required)
    complete = success & (completed+1>=required)
    terminated = failure | complete
    timeout = (episode_timeout | segment_timeout) & ~terminated
    return success, terminated, terminated | timeout, timeout, complete


def collision_outcomes(history, counters, soft_force, hard_force, duration, physics_dt):
    """history [N,H,B,3], newest first; persistent contact is tracked per body."""
    forces=history.norm(dim=-1)
    hard=(forces>hard_force).any(dim=(1,2))
    sustained=torch.zeros_like(hard)
    for t in range(forces.shape[1]-1,-1,-1):
        counters=torch.where(forces[:,t]>soft_force,counters+1,0)
        sustained |= (counters>=max(1,round(duration/physics_dt))).any(-1)
    return hard|sustained,counters,hard,sustained,forces.amax(dim=(1,2))


def task_collision_outcomes(history, counters, base_mask, platform, cfg):
    """Apply task exemptions to both termination and its diagnostics."""
    failure,counters,hard,sustained,peak = collision_outcomes(
        history,counters,cfg.collision_force,cfg.collision_hard_force,cfg.collision_duration,.005)
    body_hit = (history.norm(dim=-1)>cfg.collision_force).any(1)
    if cfg.platform_base_contact_only:
        base_peak = history[:,:,base_mask].norm(dim=-1).amax(dim=(1,2))
        base_hit = base_peak>1.
        failure = torch.where(platform,base_hit,failure)
        hard = torch.where(platform,base_hit,hard)
        sustained = sustained & ~platform
        peak = torch.where(platform,base_peak,peak)
        body_hit = torch.where(platform[:,None],base_hit[:,None]&base_mask[None],body_hit)
        counters[platform] = 0
    return failure,counters,hard,sustained,peak,body_hit


def without_platform_contacts(total, matrix):
    """Remove platform vectors, retaining other contacts and unmatched contacts.

    Direct other-contact force is retained even if residual vectors cancel it.
    Both inputs come from the same per-body PhysX view and physics timestep.
    """
    platform=matrix[...,0,:];other=matrix[...,1,:]
    residual=total-platform
    return torch.where((other.norm(dim=-1)>residual.norm(dim=-1))[...,None],other,residual)

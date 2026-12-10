"""Display only: all assignments, actions and acceptance come from the collector."""
import json
import numpy as np
import omni.ui as ui
import omni.kit.app
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


class TrajectoryPreview:
    def __init__(self, base, skill, handoff):
        self.base, self.skill, self.handoff = base, skill, handoff
        self.plan = None
        self.episode = 0
        self.result = 'No completed trajectory yet'
        self.last_stage = -1
        self.window = ui.Window('Actual trajectory collection', width=520, height=320)
        with self.window.frame:
            self.label = ui.Label('', word_wrap=True)
        if base._window is not None:
            base._window.ui_window.visible = False
        self.marker = None
        if handoff is not None:
            self.marker = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path='/Visuals/CollectionHandoffLine', markers={'line': sim_utils.CuboidCfg(
                    size=(.025,2.,.015), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.,.8,1.)))}))
        if skill == 'jump': base.command_manager.get_term('parkour').set_debug_vis(True)

    def running(self):
        return omni.kit.app.get_app().is_running()

    def assigned(self, episode, plan):
        self.episode, self.plan = episode, plan
        self.last_stage = -1
        info = dict(episode=episode, plan=plan)
        if self.handoff is not None:
            t = self.base.command_manager.get_term('gait_velocity')
            info.update(gait=int(t.category[0]), body_height=float(t.command[0,3]), departure_gait=int(self.handoff.departure_category[0]), departure_height=float(self.handoff.departure_command[0,3]))
        print('PREVIEW_ASSIGN', json.dumps(info), flush=True)

    def finished(self, record):
        self.result = (f"Episode {record['episode_id']}: "
                       f"{'SAVED' if record['accepted'] else 'DISCARDED'} | "
                       f"steps {record['length']} | selected {record['selected']}\n"
                       f"End: {', '.join(k for k,v in record['termination_terms'].items() if v)}")
        print('PREVIEW_RESULT', json.dumps(record), flush=True)

    def draw(self, age, selected, frames, accepted, attempts):
        base = self.base
        xyz = base.scene['robot'].data.root_pos_w[0].detach().cpu().numpy()
        base.sim.set_camera_view(eye=xyz+np.array([-2.5,-3.,1.6]), target=xyz)
        text = f'ACTUAL COLLECTOR | episode {self.episode} | step {age}/600\n'
        if self.skill == 'climb':
            text += f"Platform {self.plan['height']:.2f} m | level {self.plan['level']} | vx {self.plan['speed']:.2f} m/s\n"
        elif self.skill == 'jump':
            text += f"Target (h,x,y): {np.round(self.plan['target'],3).tolist()}\n"
        if self.handoff is not None:
            t = base.command_manager.get_term('gait_velocity')
            gait = ('rolling','trot','bound')[int(t.category[0])]
            stage = int(self.handoff.stage[0])
            controller = ('APPROACH GAIT', self.skill.upper(), 'DEPARTURE GAIT')[stage]
            if stage != self.last_stage:
                print('PREVIEW_STAGE', self.episode, age, controller, gait, flush=True)
                self.last_stage = stage
            text += f'Controller: {controller} | gait {gait} | body height {float(t.command[0,3]):.3f} m\n'
            pos = base.scene.env_origins.clone(); pos[:,0] += self.handoff.line; pos[:,2] += .02
            self.marker.visualize(translations=pos)
        text += f'Recording: {selected} | buffered frames {frames}\nSaved {accepted} / completed {attempts}\n{self.result}'
        self.label.text = text

"""Playback-only global map of actual motion; resets never form connecting lines."""
import json
import numpy as np
from PIL import Image, ImageDraw
import omni.ui as ui


class TrajectoryView:
    def __init__(self, env, output, route, show_window=True):
        self.centers = env.goal_sampler.centers.cpu().numpy()
        self.lo = self.centers[:, :2].min(0)-10
        self.hi = self.centers[:, :2].max(0)+10
        center = (self.lo + self.hi) / 2
        span = float((self.hi-self.lo).max())
        self.lo, self.hi = center-span/2, center+span/2
        self.size = (640, 640)
        self.scale = 600/span
        self.start = env.robot.data.root_pos_w[0].cpu().numpy().copy()
        self.tracks = [[self.start.copy()]]
        self.history = []
        self.visited = set()
        self.path = output/'trajectory.jsonl'
        self.provider = ui.ByteImageProvider() if show_window else None
        self.window = ui.Window('Global trajectory', width=480, height=480) if show_window else None
        self.reset_requested = False
        if self.window is not None:
            with self.window.frame:
                with ui.VStack(spacing=4):
                    ui.Button('Reset', height=28, clicked_fn=self.request_reset)
                    ui.ImageWithProvider(self.provider, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        self.background = Image.new('RGBA', self.size, (22,27,35,255))
        draw = ImageDraw.Draw(self.background)
        self.family_count = len({t % 9 for t in route})
        for x in np.linspace(self.lo[0],self.hi[0],7):
            a=self.pixel((x,self.lo[1]));b=self.pixel((x,self.hi[1]))
            draw.line((a,b),fill=(55,62,72),width=1)
        for y in np.linspace(self.lo[1],self.hi[1],7):
            a=self.pixel((self.lo[0],y));b=self.pixel((self.hi[0],y))
            draw.line((a,b),fill=(55,62,72),width=1)
        self.draw(self.start,env.goal[0].cpu().numpy())

    def request_reset(self):
        # Process on the next control step, outside the UI/render callback.
        self.reset_requested = True

    def pixel(self,p):
        return (int(20+(p[0]-self.lo[0])*self.scale),int(20+(self.hi[1]-p[1])*self.scale))

    def dock(self,parent):
        self.window.dock_in(parent,ui.DockPosition.BOTTOM,.65)
        print('GLOBAL_TRAJECTORY_DOCKED_RIGHT',flush=True)

    def record(self,pos,goal,events,reset,step):
        # Record at 10 Hz and at every navigation event, before any reset.
        if step%5==0 or events or reset:
            self.tracks[-1].append(pos.copy())
            record={'step':step,'position':pos.tolist(),'goal':goal.tolist(),'reset':reset,'events':events}
            with self.path.open('a') as f:f.write(json.dumps(record)+'\n')
        for row in events:
            reason='success' if row['success'] else ('failure' if row['failure'] else 'timeout')
            self.history.append((goal.copy(),reason))
            if row['success']:self.visited.add(row['terrain'])

    def reset(self, pos):
        self.start = pos.copy()
        self.tracks = [[self.start.copy()]]
        self.history.clear()
        self.visited.clear()


    def draw(self,pos,goal):
        canvas=self.background.copy();d=ImageDraw.Draw(canvas)
        for track in self.tracks:
            if len(track)>1:d.line([self.pixel(p) for p in track],fill=(0,220,245),width=2)
        colors={'success':(90,240,90),'timeout':(255,150,30),'failure':(255,70,80)}
        for p,reason in self.history:
            x,y=self.pixel(p);d.ellipse((x-3,y-3,x+3,y+3),fill=colors[reason])
        x,y=self.pixel(self.start);d.rectangle((x-5,y-5,x+5,y+5),fill=(70,255,80))
        x,y=self.pixel(goal);d.ellipse((x-7,y-7,x+7,y+7),outline=(255,240,30),width=3)
        x,y=self.pixel(pos);d.ellipse((x-4,y-4,x+4,y+4),fill='white')
        self.image = canvas
        if self.provider is not None:
            self.provider.set_bytes_data(list(canvas.tobytes()),list(self.size))

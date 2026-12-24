"""Training-side evaluation of MuJoCo motion. Never sends a command or changes a guard."""
from __future__ import annotations

import numpy as np
import torch


class CourseMonitor:
    """Use the current training rules, independently of the deployment parking state."""

    def __init__(self, route, plant):
        self.course = route.training_course()
        self.plant = plant
        model = plant.model
        self.measurement = plant._mj.MjData(model)
        self.fields = plant._mj.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(plant._mj.mj_stateSize(model, self.fields))
        self.wheels = plant.wheel_geoms
        self.legs = [i for i in range(model.nbody) if model.body(i).name.endswith(("_hip", "_thigh", "_calf"))]
        self.base = model.body("base_link").id
        self.weight = model.body_mass.sum() * 9.81
        self.history = []
        self.previous = None
        self.steps = 0
        self.outcome = None

    @property
    def passed(self):
        return int(self.course.stage[0])

    def sample(self):
        """Collect contact force histories at 5 ms and score one course step every 20 ms."""
        if self.outcome is not None:
            return
        plant = self.plant
        model, data = plant.model, self.measurement
        # Contact forces from mj_step correspond to the pre-integration pose.
        # Recompute on a copy so the monitor cannot change the solver warm start.
        plant._mj.mj_getState(model, plant.data, self.state, self.fields)
        plant._mj.mj_setState(model, data, self.state, self.fields)
        plant._mj.mj_forward(model, data)
        forces = np.zeros((model.nbody, 3))
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            plant._mj.mj_contactForce(model, data, i, wrench)
            force = wrench[:3] @ contact.frame.reshape(3, 3)
            a, b = model.geom_bodyid[contact.geom]
            if a == 0 or b == 0:  # ground and obstacle contacts only
                forces[a] -= force
                forces[b] += force
        self.history.append(forces)
        if len(self.history) < 4:
            return
        self.steps += 1
        history = np.stack(self.history)
        self.history.clear()
        wheel_forces = history[:, model.geom_bodyid[self.wheels]]
        pose = plant.root_pose_w()
        w, x, y, z = pose[3:]
        velocity = data.qvel[:3]

        def batch(v):
            return torch.as_tensor(np.asarray(v), dtype=torch.float32).unsqueeze(0)

        feet = batch(data.geom_xpos[self.wheels])
        _, win, failed, flags = self.course.advance(
            batch(pose[:3]), feet, batch(np.linalg.norm(wheel_forces[-1], axis=-1)) > 1.,
            batch(-(w*w - x*x - y*y + z*z)), batch(velocity[2]),
            batch(np.linalg.norm(forces[self.base]) / self.weight),
            torch.tensor([self.steps]), torch.tensor([True]),
            prev_feet=self.previous, foot_forces_hist=batch(wheel_forces / self.weight),
            leg_forces_hist=batch(np.linalg.norm(history[:, self.legs], axis=-1) / self.weight),
            speed_xy=batch(np.linalg.norm(velocity[:2])),
        )
        self.previous = feet
        if win.item():
            self.outcome = "success"
        elif failed.item():
            self.outcome = ",".join(key for key, value in flags.items() if value.item())

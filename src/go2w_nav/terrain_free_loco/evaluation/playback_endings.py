"""Episode-end counters for the single-environment Gait and Climb players."""

from dataclasses import dataclass


@dataclass
class PlaybackEndings:
    timeouts: int = 0
    falls: int = 0
    other_terminations: int = 0
    base_contact: int = 0
    bad_orientation: int = 0

    def record(self, done, manager) -> bool:
        """Count one end per step. Physical termination takes priority over timeout."""
        if not done.item():
            return False
        contact = "base_contact" in manager.active_terms and manager.get_term("base_contact").item()
        tilted = "bad_orientation" in manager.active_terms and manager.get_term("bad_orientation").item()
        # Both flags may fire on the same step. Contact alone can also mean a platform strike.
        self.base_contact += int(contact)
        self.bad_orientation += int(tilted)
        if contact or tilted:
            self.falls += 1
        elif manager.time_outs.item() and not manager.terminated.item():
            self.timeouts += 1
        else:
            self.other_terminations += 1
        return True

    def label(self) -> str:
        return (
            f"Timeouts {self.timeouts}   Fall flags {self.falls}   Other {self.other_terminations}\n"
            f"Base contact {self.base_contact}   Tilt {self.bad_orientation}"
        )

    def metadata(self) -> dict[str, int]:
        total = self.timeouts + self.falls + self.other_terminations
        return {"terminations": total, **vars(self)}

    def summary(self) -> str:
        return " ".join(f"{name}={value}" for name, value in self.metadata().items())

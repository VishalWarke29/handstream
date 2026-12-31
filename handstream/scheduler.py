from dataclasses import dataclass, field

EVERY = {"hands": 1, "objects": 2, "pose": 3, "custom": 3, "segments": 8}
HEAVY = ("objects", "pose", "custom", "segments")


@dataclass
class Scheduler:
    budget_ms: float = 70.0
    average_ms: float = 0.0
    frame: int = 0
    last_run: dict = field(default_factory=dict)
    cached: dict = field(default_factory=dict)

    @property
    def overloaded(self):
        return self.average_ms > self.budget_ms

    def due(self, mode):
        if mode not in self.last_run:
            return True
        slow = 3 if self.overloaded and mode in HEAVY else 1
        return self.frame - self.last_run[mode] >= EVERY[mode] * slow

    def store(self, mode, result):
        self.last_run[mode] = self.frame
        self.cached[mode] = result

    def finish(self, spent_ms):
        self.frame += 1
        self.average_ms = spent_ms if self.frame == 1 else 0.2 * spent_ms + 0.8 * self.average_ms

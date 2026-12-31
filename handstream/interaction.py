from dataclasses import dataclass, field

from .geometry import INDEX_TIP, pinch_ratio

SCALE = ("C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5")


@dataclass
class Settings:
    cursor_alpha: float = 0.35
    pinch_alpha: float = 0.5
    pinch_on: float = 0.30
    pinch_off: float = 0.42
    note_cooldown: float = 0.10
    min_step: float = 0.008
    keep_lost_hand: float = 0.25
    preferred: str = "Right"


@dataclass
class Track:
    cursor: tuple
    pinch: float
    active: bool = False
    seen: float = 0.0


@dataclass
class Interaction:
    settings: Settings = field(default_factory=Settings)
    tracks: dict = field(default_factory=dict)
    owner: str | None = None
    stroke: int = 0
    last_point: tuple | None = None
    note: str | None = None
    note_at: float = -1e9

    def update(self, hands, now):
        s = self.settings
        fresh = {}
        for hand in hands:
            key = hand["side"]
            if key in fresh:
                continue
            pts, width, height = hand["points"], hand["width"], hand["height"]
            cursor = (pts[INDEX_TIP][0] / width, pts[INDEX_TIP][1] / height)
            ratio = pinch_ratio(pts)
            old = self.tracks.get(key)
            if old is None:
                track = Track(cursor, ratio)
            else:
                a = s.cursor_alpha
                track = Track(
                    (a * cursor[0] + (1 - a) * old.cursor[0], a * cursor[1] + (1 - a) * old.cursor[1]),
                    s.pinch_alpha * ratio + (1 - s.pinch_alpha) * old.pinch,
                    old.active,
                )
            track.active = track.pinch <= (s.pinch_off if track.active else s.pinch_on)
            track.seen = now
            fresh[key] = track
        for key, track in list(self.tracks.items()):
            if key not in fresh and now - track.seen > s.keep_lost_hand:
                del self.tracks[key]
        self.tracks.update(fresh)
        return self._controls(now)

    def _choose(self):
        if self.owner in self.tracks:
            return self.owner
        active = [k for k, t in self.tracks.items() if t.active]
        for group in (active, list(self.tracks)):
            if self.settings.preferred in group:
                return self.settings.preferred
            if group:
                return group[0]
        return None

    def _controls(self, now):
        key = self._choose()
        track = self.tracks.get(key)
        drawing = bool(track and track.active)
        started = drawing and self.owner is None
        ended = not drawing and self.owner is not None
        self.owner = key if drawing else None
        point = None
        if started:
            self.stroke += 1
            self.last_point = None
        if drawing:
            c = track.cursor
            p = self.last_point
            if p is None or (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 >= self.settings.min_step**2:
                point = c
                self.last_point = c
        on, off = self._music(track if drawing else None, now)
        return {
            "hand": key,
            "cursor": [round(v, 4) for v in track.cursor] if track else None,
            "pinch": drawing,
            "draw": {
                "stroke": self.stroke,
                "started": started,
                "ended": ended,
                "point": [round(v, 4) for v in point] if point else None,
            },
            "music": {"on": on, "off": off, "playing": self.note},
        }

    def _music(self, track, now):
        if track is None:
            off, self.note = self.note, None
            return None, off
        height = min(max(1.0 - track.cursor[1], 0.0), 1.0)
        wanted = SCALE[min(int(height * len(SCALE)), len(SCALE) - 1)]
        if wanted == self.note or (self.note and now - self.note_at < self.settings.note_cooldown):
            return None, None
        off, self.note, self.note_at = self.note, wanted, now
        return wanted, off

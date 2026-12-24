"""Short, visual-only histories. Clips never rewind the world or the learner."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import world as w


@njit(cache=True)
def landscape(terrain, food, meat, fertility, weather):
    """One pixel per tile, in pygame's x,y order."""
    img = np.empty((w.SIZE, w.SIZE, 3), np.uint8)
    details = np.zeros((w.SIZE, w.SIZE), np.uint8)
    for y in range(w.SIZE):
        for x in range(w.SIZE):
            # Stable speckles give the eye landmarks while the camera moves.
            grain = ((x * 131 + y * 313 + x * y * 47) % 17) - 8
            if terrain[y, x] == w.WATER:
                if grain == 4:
                    details[y, x] = 1
                coast = ((y > 0 and terrain[y - 1, x] == w.LAND)
                         or (x > 0 and terrain[y, x - 1] == w.LAND)
                         or (y < w.SIZE - 1 and terrain[y + 1, x] == w.LAND)
                         or (x < w.SIZE - 1 and terrain[y, x + 1] == w.LAND))
                if coast:
                    img[x, y] = (46, 111 + grain, 126 + grain)
                else:
                    img[x, y] = (22, 56 + grain // 2, 86 + grain // 2)
            elif terrain[y, x] == w.WALL:
                img[x, y] = (132 + grain, 139 + grain, 153 + grain)
            else:
                f, m = min(1.0, food[y, x]), min(1.0, meat[y, x] * 3)
                soil = fertility[y, x]
                if m > 0.12:
                    details[y, x] = 4
                elif f > 0.4:
                    details[y, x] = 3
                elif f > 0.12 and grain > 0:
                    details[y, x] = 2
                img[x, y] = (int(85 - 30 * soil - 23 * f + 156 * m + grain),
                             int(65 + 12 * soil + 91 * f - 24 * m + grain),
                             int(51 + 6 * soil + 29 * f + 6 * m + grain))
            rain, storm = weather[0, y, x], weather[1, y, x]
            if rain > 0 or storm > 0:
                r, g, b = img[x, y]
                # Rain leaves a turquoise band. Storms cross it in amber.
                img[x, y] = (int(min(255, r + 124 * storm)),
                             int(min(255, g + 26 * rain + 36 * storm)),
                             int(min(255, b + 61 * rain)))
    return img, details


@dataclass
class Frame:
    tick: int
    ground: np.ndarray
    details: np.ndarray
    bodies: tuple
    events: list
    positions: np.ndarray

    @classmethod
    def capture(cls, s, events=True):
        bodies = []
        for mask, ys, xs in ((s.u_alive, s.u_y, s.u_x),
                             (s.c_kind == w.GRAZER, s.c_y, s.c_x),
                             (s.c_kind == w.STALKER, s.c_y, s.c_x)):
            bodies.append((ys[mask], xs[mask]))
        # Indexed by signed occupancy ID. The negative indices run backwards.
        positions = np.full((1 + w.MAX_UNITS + w.MAX_CRITTERS, 2), -1, np.int16)
        positions[1:w.MAX_UNITS + 1][s.u_alive] = np.column_stack(bodies[0])
        critters = np.flatnonzero(s.c_kind)
        positions[-1 - critters, 0] = s.c_y[critters]
        positions[-1 - critters, 1] = s.c_x[critters]
        return cls(int(s.clock[w.TICK]), *landscape(s.terrain, s.food, s.meat, s.fertility, s.weather),
                   tuple(bodies), s.events[1:1 + s.events[0, 0]].tolist() if events else [], positions)


@dataclass
class Clip:
    title: str
    event: list
    frames: tuple

    @property
    def tick(self):
        return self.frames[-1].tick

    def track(self):
        """Follow this life back from the event, stopping at a reused slot."""
        kind, actor, target, _, _, y, x, _ = self.event
        subject = actor if kind == w.SPLIT else target
        path = [None] * len(self.frames)
        path[-1] = (y, x)
        if kind != w.HATCH:
            for i in range(len(self.frames) - 2, -1, -1):
                frame = self.frames[i]
                if frame.positions[subject, 0] < 0 or any(e[2] == subject and e[-1] for e in frame.events):
                    break
                path[i] = tuple(frame.positions[subject])
        return path


def describe(event):
    kind, actor, target, _, _, _, _, killed = event
    if kind == w.HIT:
        if killed:
            prey = "stalker" if killed == w.STALKER else "grazer"
            return f"Drone {actor} killed a {prey}"
        return f"Drone {actor} hit a critter"
    if kind == w.BITE_DRONE:
        return f"Stalker took drone {target}" if killed else f"Drone {target} was bitten"
    if kind == w.BITE_GRAZER:
        return "Stalker caught a grazer" if killed else "Stalker bit a grazer"
    if kind == w.GIFT:
        return f"Drone {actor} fed drone {target}"
    if kind == w.SPLIT:
        return f"Drone {actor} split in two"
    if kind == w.HATCH:
        return "A spore hatched"
    if kind == w.FAMINE:
        return f"Drone {target} starved"
    if kind == w.WILD_DEATH:
        return ("Stalker" if killed == w.STALKER else "Grazer") + " starved"
    return "Lightning struck"


class Chronicle:
    """Keep a little pre-roll and four highlights, including their final blows."""

    def __init__(self):
        self.frames = deque(maxlen=19)
        self.clips = deque(maxlen=4)
        self.last = {}

    def record(self, frame):
        self.frames.append(frame)
        # Frequent births shouldn't bury the fights. At most one clip per tick.
        best = None
        for event in frame.events:
            kind, *_, killed = event
            if kind == w.LIGHTNING or (kind in (w.BITE_DRONE, w.BITE_GRAZER) and not killed):
                continue
            key = kind, killed
            gap = 36 if kind in (w.GIFT, w.HIT) else 120
            if frame.tick - self.last.get(key, -gap) < gap:
                continue
            priority = {w.HIT: 6, w.GIFT: 5, w.BITE_DRONE: 4, w.BITE_GRAZER: 3,
                        w.HATCH: 2, w.SPLIT: 1}.get(kind, 0)
            if best is None or priority > best[0]:
                best = priority, key, event
        if best is not None:
            _, key, event = best
            self.last[key] = frame.tick
            self.clips.appendleft(Clip(describe(event), event, tuple(self.frames)))

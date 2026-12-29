"""Optional infantry pressure for frozen evaluations and offline rollouts."""

import numpy as np

from . import world as w


class FrontierRaids:
    """One funded expedition per world per year until normal escalation takes over."""

    def __init__(self, worlds):
        self.next_raid = [w.YEAR] * len(worlds)
        self.launched = [0] * len(worlds)

    def before_tick(self, worlds):
        for k, s in enumerate(worlds):
            tick = int(s.clock[w.TICK])
            if tick < self.next_raid[k] or tick % 40 or s.clock[w.DEFEATED]:
                continue
            if s.counters[w.CAMPS_SACKED] >= w.COLONY_ESCALATE_CAMPS:
                continue
            for c, camp in enumerate(s.colonies):
                # Respect alarms, ongoing expeditions and the normal post-raid cooldown.
                if not camp[w.C_ALIVE] or camp[w.C_RAID] or camp[w.C_ALARM]:
                    continue
                if camp[w.C_STORE] < w.COLONY_CRUSADE_COST:
                    continue
                if not np.any((s.c_kind == w.SOLDIER) & (s.c_home == c)):
                    continue
                camp[w.C_STORE] -= w.COLONY_CRUSADE_COST
                camp[w.C_RAID] = w.COLONY_CRUSADE_TICKS
                self.next_raid[k] = tick + w.YEAR
                self.launched[k] += 1
                break

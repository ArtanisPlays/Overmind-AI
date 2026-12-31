"""How the Overmind finds out which instincts its drones need: by giving copies of a game different kits.

A kit is 34 numbers that decide how a drone reacts to food, home, danger and hunger. Recordings grade each kit with the
fate of the whole hive, where luck and all other kits drown what it did, so kits stayed almost empty and drones wandered
about. Here a game is copied, and the whole hive lives on with other kits: once changed in some random direction, once in
the opposite one. Both copies share their luck, so what differs between them is what the kits did.

Nobody tells the Overmind what a good drone is. It sees only how much biomass came in.
"""

from pathlib import Path

import numpy as np
import torch

from . import brain as b
from . import world as w
from .choir import Moment
from .offline import _RecordingHive

SHIFT = 0.35  # how far kits are changed, before tanh. About 1 on the scale from -3 to 3
LIFE = 512  # thoughts that copies live on, about a year. Sooner, eating and fighting look like a waste of time
STEP = 1.0  # how far one lesson moves the usual kits, before tanh, over all their numbers together
FURTHEST = 1.8  # no number of a usual kit goes beyond this. Its tanh is 0.95
FADE = 0.5  # what older rounds of trials count, as they started from other kits


class Explorer(_RecordingHive):
    """A hive whose games can be lived through again with other kits."""

    expected = None  # biomass that the Overmind expects from now on, in each world

    def _review_node_kits(self, n, whole, thought_tok, worth, reg_worth):
        super()._review_node_kits(n, whole, thought_tok, worth, reg_worth)
        self.expected = worth.detach().float().cpu().numpy() * 100.0

    def live_with(self, shift, luck, checks):
        """Live on with kits changed by shift (worlds, 2, KIT_DIM). Returns (checks, worlds, 3): biomass gained, owned, expected."""
        torch.manual_seed(luck)
        self.luck, self.kit_shift = luck, shift
        for k in range(len(self.worlds)):
            for node in np.flatnonzero(self.node_kit_active[k]):
                self.node_kit_raw[k, node] += shift[k, int(node > 0)]
        self.node_kit_exec[:] = b.KIT_BOUND * np.tanh(self.node_kit_raw)
        start, out = np.array([w.total_acquired(s) for s in self.worlds]), []
        for thought in range(max(checks)):
            for _ in range(b.THOUGHT_EVERY):
                self.tick()
            if thought + 1 in checks:
                lost = np.array([int(s.clock[w.DEFEATED]) != 0 for s in self.worlds])
                out.append(np.stack((100.0 * (np.array([w.total_acquired(s) for s in self.worlds]) - start),
                                     [100.0 * b.swarm_biomass(s) for s in self.worlds], np.where(lost, 0.0, self.expected)), 1))
        return np.stack(out)


def try_kits(checkpoint, islands, moments, pairs=1, seed=0, shift=SHIFT, checks=(LIFE,), map_size=64):
    """Copy these games at some moments (in thoughts) and try opposite kits. One row per living hive, moment and pair."""
    hive = Explorer(checkpoint, mode="fresh", seeds=list(islands), scatter=0.0, sample_lay=True, sample_kit=False,
                    map_size=map_size, use_starter_kits=True)
    dice, rows, now = np.random.default_rng(seed), [], 0
    try:
        for when in sorted(moments):
            for _ in range((when - now) * b.THOUGHT_EVERY):
                hive.tick()
            now = when
            alive = [k for k, s in enumerate(hive.worlds) if int(s.clock[w.DEFEATED]) == 0]
            if not alive:
                break
            states = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            moment = Moment(hive)
            for _ in range(pairs):
                change = (shift * dice.standard_normal((len(hive.worlds), 2, b.KIT_DIM))).astype(np.float32)
                luck = int(dice.integers(2**31))
                results = []
                for sign in (1.0, -1.0):
                    try:
                        results.append(hive.live_with(sign * change, luck, checks))
                    finally:
                        vars(hive).pop("luck", None)
                        moment.restore()
                rows += [dict(island=islands[k], thought=when, change=change[k], results=np.stack([r[:, k] for r in results])) for k in alive]
            torch.set_rng_state(states[0])
            if states[1] is not None:
                torch.cuda.set_rng_state_all(states[1])
    finally:
        hive.pool.shutdown()
    return rows


def _worth(rounds):
    """What changing each number of the usual kits by one brings in, and how sure that is: (2, KIT_DIM) each."""
    change, gain, weight = [], [], []
    for age, rows in enumerate(reversed(rounds)):
        when = np.array([row["thought"] for row in rows])
        moved = np.stack([row["change"] for row in rows]).astype(float)
        half = np.array([(row["results"][0, -1, 0] - row["results"][1, -1, 0]) / 2 for row in rows], dtype=float)
        for moment in np.unique(when):  # early games differ less from each other than late ones
            here = when == moment
            change.append(moved[here])
            gain.append(half[here])
            weight.append(np.full(here.sum(), FADE ** age / max(1e-9, half[here].var())))
    change, gain, weight = np.concatenate(change), np.concatenate(gain), np.concatenate(weight)
    used = np.stack((b.CORE_KIT_MASK, np.ones(b.KIT_DIM, dtype=bool)))  # Cores have no calls to follow
    x = change[:, used]
    shy = 0.1 * np.average((x ** 2).sum(1), weights=weight) / x.shape[1] * weight.sum()  # keeps few trials from saying too much
    inverse = np.linalg.inv((x * weight[:, None]).T @ x + shy * np.eye(x.shape[1]))
    found = inverse @ (x.T @ (weight * gain))
    rest = (x * ((gain - x @ found) * weight)[:, None]) @ inverse
    worth, unsure = np.zeros((2, b.KIT_DIM)), np.full((2, b.KIT_DIM), np.inf)
    worth[used], unsure[used] = found, np.sqrt((rest ** 2).sum(0))
    return worth, worth / unsure


def learn(rounds, checkpoint, out, step=STEP):
    """Move the usual kits towards what brought in more biomass in these trials. rounds: results of try_kits, oldest first."""
    worth, sure = _worth(rounds)
    # What could well be luck counts less, and nothing at all below one standard error.
    way = worth * np.clip(1.0 - 1.0 / np.maximum(sure ** 2, 1e-9), 0.0, 1.0)
    size = np.sqrt((way ** 2).sum())
    data = b.read_checkpoint(checkpoint, "cpu")
    usual = data["brain"]["overmind.kit_usual"]
    if size > 0:
        moved = (usual.double() + torch.from_numpy(step * way / size)).clamp(-FURTHEST, FURTHEST)
        data["brain"]["overmind.kit_usual"] = moved.to(usual)
    data.update(version=b.SAVE_VERSION)
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    return dict(trials=len(rounds[-1]), gained=float(np.mean([row["results"][:, -1, 0].mean() for row in rounds[-1]])),
                worth=worth.tolist(), sure=sure.tolist(), usual=(b.KIT_BOUND * data["brain"]["overmind.kit_usual"].tanh()).tolist())

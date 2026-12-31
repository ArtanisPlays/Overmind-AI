"""How the Overmind finds out which instincts its drones need: by giving copies of a game different kits.

A kit is 34 numbers that decide how a drone reacts to food, home, danger and hunger. Recordings grade each kit with the
fate of the whole hive, where luck and all other kits drown what it did, so kits stayed almost empty and drones wandered
about. Here a game is copied, and the whole hive lives on with other kits: once changed in some random direction, once in
the opposite one. Both copies share their luck, so what differs between them is what the kits did.

Nobody tells the Overmind what a good drone is. It sees only how much biomass came in.

The same copies try what the Overmind itself leans towards: more or fewer workers, fighters and Cerebrates, ultralisks,
far nests, Cerebrates that go elsewhere. Graded by whole games it had learned good habits, but nothing about when to do
otherwise: it played as well with eggs chosen for another island. From copies it learns what pays off in which situation.
"""

import time

from pathlib import Path

import numpy as np
import torch

from . import brain as b
from . import world as w
from . import wishes
from .choir import Moment
from .offline import ReplayArchive, _RecordingHive, load_shard

LEAN_SHIFT = np.array([0.7, 0.7, 0.7, 0.7, 1.0, 1.0, 1.0, 2.0, 3.0], dtype=np.float32)  # how far each of brain.LEANS is tried
LEAN_STEP = 1.0  # how far a lesson leans on average, compared with what was tried
CLONES_UNTIL = 0.7  # copies start within this share of a game, so that they can live a year before it ends
SITUATION = {4: "population", 5: "store", 6: "eggs", 7: "share of fighters", 8: "nests", 9: "stalkers", 10: "guardians",
             11: "humans arrived", 12: "camps", 13: "time", b.GLOBALS - 1: "anger"}  # hive-wide senses that lessons may depend on
PATTERNS = 12  # and as many main directions in which its thoughts differ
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

    def live_with(self, shift, luck, checks, lean=None):
        """Live on with kits changed by shift (worlds, 2, KIT_DIM) and other leanings (worlds, LEANS).

        Returns (checks, worlds, 3): biomass gained, owned (nothing once the hive is lost) and expected.
        """
        torch.manual_seed(luck)
        self.luck, self.kit_shift, self.lean_shift = luck, shift, lean
        self.sample_kits, self.place_explore = False, 0.0  # copies are lived as in play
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
                                     np.where(lost, 0.0, [100.0 * b.swarm_biomass(s) for s in self.worlds]), np.where(lost, 0.0, self.expected)), 1))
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


class Clones:
    """Copies of recorded games in which the hive lives on for a year in two opposite ways."""

    def __init__(self, hive, thoughts, clones=4, seed=0, life=None):
        self.hive, self.dice, self.rows, self.life = hive, np.random.default_rng(seed + 7), [], life or LIFE
        parts = np.linspace(0, CLONES_UNTIL * thoughts, clones // 2 + 1)
        self.moments = [int(self.dice.integers(int(a), max(int(a) + 1, int(z)))) for a, z in zip(parts, parts[1:])]

    def maybe(self, thought):
        """Call after a thought has been lived. Everything goes on afterwards as if nothing had happened."""
        hive = self.hive
        alive = [k for k, s in enumerate(hive.worlds) if int(s.clock[w.DEFEATED]) == 0]
        if thought not in self.moments or not alive:
            return
        states = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        moment, results = Moment(hive), []
        kits = (SHIFT * self.dice.standard_normal((len(hive.worlds), 2, b.KIT_DIM))).astype(np.float32)
        lean = (LEAN_SHIFT * self.dice.standard_normal((len(hive.worlds), len(b.LEANS)))).astype(np.float32)
        luck = int(self.dice.integers(2**31))
        for sign in (1.0, -1.0):
            try:
                results.append(hive.live_with(sign * kits, luck, (self.life,), sign * lean)[0])
            finally:
                vars(hive).pop("luck", None)
                moment.restore()
        for k in alive:
            self.rows.append((k, thought + 1, kits[k], lean[k], np.stack([r[k] for r in results]).astype(np.float32)))
        torch.set_rng_state(states[0])
        if states[1] is not None:
            torch.cuda.set_rng_state_all(states[1])
        w.seed_rng(int(self.dice.integers(2**31)))

    def finish(self) -> dict:
        if not self.rows:
            return {"count": 0}
        world, thought, kits, lean, results = zip(*self.rows)
        return {"count": len(world), "world": torch.tensor(world), "thought": torch.tensor(thought), "kits": torch.from_numpy(np.stack(kits)),
                "lean": torch.from_numpy(np.stack(lean)), "results": torch.from_numpy(np.stack(results))}


@torch.no_grad()
def _situations(shards, overmind, echo, device):
    """All copies of these recordings, with what the Overmind thought and sensed when they began. And thoughts in general."""
    copies, usual, n = [], [], 0
    for path in shards:
        clones = load_shard(Path(path).with_suffix(".clones"))
        archive = ReplayArchive([Path(path)], chunk_len=min(64, len(load_shard(path, mmap=True, names=("biomass",))["biomass"])))
        if not echo:
            archive.silence_echo()
        d = archive.shards[0]
        thoughts = archive._read_through(overmind, d, device, archive.chunk_len)[1]
        alive = d["valid_ep"].bool() if "valid_ep" in d else torch.ones(thoughts.shape[:2], dtype=torch.bool)
        usual.append((thoughts[::16][alive[::16]].float(), d["globals"][::16][alive[::16]].float()))
        if clones["count"]:
            at = clones["thought"].clamp(max=len(thoughts) - 1), clones["world"]
            size = torch.full((clones["count"],), d["n_reg"])
            copies.append((thoughts[at].float(), d["globals"][at].float(), size, clones["thought"], n + clones["world"], clones["kits"], clones["lean"], clones["results"]))
        n += thoughts.shape[1]
    return [torch.cat(part) for part in zip(*copies)] if copies else None, [torch.cat(part) for part in zip(*usual)]


def _evenly(gain, size, thought):
    """Gains in units of how much luck there usually is: late games and other map sizes differ more from each other."""
    out = gain.clone()
    late = (thought > thought.float().median()).long()
    for group in (size * 2 + late).unique():
        here = size * 2 + late == group
        out[here] = gain[here] / gain[here].std().clamp_min(1e-6)
    return out.clamp(-4, 4)


@torch.no_grad()
def study(shards, checkpoint, out, device=None):
    """Teach the Overmind from the copies in these recordings: better usual kits, and what to lean towards in which situation.

    Comes after all other training, which would copy what was recorded. Lessons count only as far as they came true on
    islands that they weren't made from.
    """
    start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = b.read_checkpoint(checkpoint, "cpu")
    brain = b.Brain(b.save_size(checkpoint)).to(device)
    brain.load_state_dict(data["brain"])
    om = brain.overmind.eval()
    copies, usual = _situations(shards, om, data["echo"], device)
    if copies is None:
        raise ValueError("These recordings hold no copied games")
    thoughts, senses, size, when, island, kits, lean, results = (x.to(device) for x in copies)
    income, wealth = ((results[:, 0, i] - results[:, 1, i]).double() / 2 for i in (0, 1))
    gain = _evenly(income + wealth, size, when)  # what came in during the year, and what the hive then has to live on
    n = len(gain)

    # What a situation is: senses as far as they can be read from thoughts, the only thing leanings see, and main patterns.
    seen, sensed = (x.to(device).double() for x in usual)
    middle, spread = seen.mean(0), seen.std(0).clamp_min(1e-3)
    clean = (seen - middle) / spread
    square = clean.T @ clean / len(clean)
    names = list(SITUATION.values())
    facts = sensed[:, list(SITUATION)]
    fact_mean, fact_size = facts.mean(0), facts.std(0)
    told = (facts - fact_mean) / fact_size.clamp_min(1e-6)
    read = torch.linalg.solve(square + 1e-3 * torch.eye(len(square), device=device, dtype=square.dtype), clean.T @ told / len(clean))
    clear = 1 - (told - clean @ read).square().mean(0) / told.square().mean(0).clamp_min(1e-9)
    known = (fact_size > 1e-4) & (clear > 0.5)
    ways = torch.linalg.eigh(square)[1][:, -PATTERNS:]
    look = torch.cat((read[:, known], ways / (clean @ ways).std(0).clamp_min(1e-6)), 1)
    names = [name for name, k in zip(names, known.tolist()) if k] + [f"pattern {i}" for i in range(PATTERNS)]
    view = torch.cat((torch.ones((n, 1), device=device, dtype=torch.double), ((thoughts.double() - middle) / spread @ look).clamp(-4, 4)), 1)

    tried = lean.double() / torch.from_numpy(LEAN_SHIFT).to(device)
    count = tried.shape[1]
    terms = (view[:, :, None] * tried[:, None]).flatten(1)
    fold = island % wishes.FOLDS

    def unseen(caution):
        guess = torch.zeros((n, count), dtype=torch.double, device=device)
        for f in range(wishes.FOLDS):
            found = wishes._solve(terms[fold != f], gain[fold != f], caution, count).view(-1, count)
            guess[fold == f] = view[fold == f] @ found * tried[fold == f]
        return guess
    guesses = [unseen(c) for c in wishes.CAUTION]
    best = int(torch.stack([(gain - g.sum(1)).square().mean() for g in guesses]).argmin())
    product = guesses[best] * gain[:, None]
    trust = (product.mean(0) / guesses[best].square().mean(0).clamp_min(1e-12)).clamp(0, 1)
    skill = product.mean(0) / (product.std(0) / n ** 0.5).clamp_min(1e-12)
    trust = torch.where(skill > 2, trust, 0.0)
    worth = wishes._solve(terms, gain, wishes.CAUTION[best], count).view(-1, count) * trust  # (1 + situation, LEANS), in tried units
    general = torch.cat((torch.ones((len(clean), 1), device=device, dtype=torch.double), (clean @ look).clamp(-4, 4)), 1)
    size_now = (general @ worth).square().sum(1).mean().sqrt()
    if size_now > 0:
        way = worth * (LEAN_STEP * float(trust.gt(0).sum()) ** 0.5 / size_now) * torch.from_numpy(LEAN_SHIFT).to(device)
        weight = (look / spread[:, None]) @ way[1:]
        om.lean_weight += weight.T.float()
        om.lean_bias += (way[0] - middle @ weight).float()
    leans = om.leans(seen.float())

    # Usual kits, as in `learn`, but no further than these copies can be trusted.
    rows = [dict(island=int(i), thought=int(s) * 10 + int(t > when.float().median()), change=c, results=np.stack((r, r))[:, None] * np.array([1.0, -1.0])[:, None, None])
            for i, s, t, c, r in zip(island.tolist(), size.tolist(), when.tolist(), kits.cpu().numpy(), np.stack((income.cpu(), wealth.cpu(), income.cpu()), 1))]
    used = np.stack((b.CORE_KIT_MASK, np.ones(b.KIT_DIM, dtype=bool)))
    change, real, group = kits.cpu().numpy()[:, used].astype(float), income.cpu().numpy(), fold.cpu().numpy()
    guess = np.zeros(n)
    for f in range(wishes.FOLDS):
        guess[group == f] = change[group == f] @ _worth([[row for row, g in zip(rows, group) if g != f]])[0][used]
    kit_skill = float((guess * real).mean() / max(1e-12, (guess * real).std() / n ** 0.5))
    worth_kits, sure = _worth([rows])
    way = worth_kits * np.clip(1.0 - 1.0 / np.maximum(sure ** 2, 1e-9), 0.0, 1.0)
    step = STEP * float(np.clip((kit_skill - 2.0) / 4.0, 0.0, 1.0))
    if step > 0 and np.abs(way).max() > 0:
        moved = om.kit_usual.double().cpu() + torch.from_numpy(step * way / np.sqrt((way ** 2).sum()))
        om.kit_usual.copy_(moved.clamp(-FURTHEST, FURTHEST).to(om.kit_usual))

    data.update(version=b.SAVE_VERSION, brain={k: v.cpu() for k, v in brain.state_dict().items()})
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    strongest = worth[1:].abs().flatten().argsort(descending=True)[:8].tolist()
    result = {"copies": n, "caution": wishes.CAUTION[best], "skill": dict(zip(b.LEANS, skill.tolist())), "trust": dict(zip(b.LEANS, trust.tolist())),
              "leans": dict(zip(b.LEANS, leans.mean(0).tolist())), "differs": dict(zip(b.LEANS, leans.std(0).tolist())),
              "depends on": [(b.LEANS[i % count], names[i // count], round(float(worth[1:].flatten()[i]), 4)) for i in strongest if worth[1:].flatten()[i] != 0],
              "readable": dict(zip(SITUATION.values(), clear.tolist())), "kit_skill": kit_skill, "kit_step": step, "seconds": time.time() - start}
    print(f"  the Overmind learned from {n:,} pairs of copied games in {result['seconds']:.0f}s. Leans towards "
          + ", ".join(f"{name} {result['leans'][name]:+.2f} +- {result['differs'][name]:.2f} (skill {result['skill'][name]:+.1f}, trust {result['trust'][name]:.2f})" for name in b.LEANS)
          + f". Kits: skill {kit_skill:+.1f}, moved {step:.2f}. Depends most on: {result['depends on']}", flush=True)
    return result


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

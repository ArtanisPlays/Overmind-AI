"""How Cerebrates find their voice: they learn from the calls they made in recorded games.

Every 8 ticks a Cerebrate may call its workers to one spot and its fighters to another. Nobody shows it how. It learns
what its calls do for each of brain.REWARDS. How much it wants those is up to the Overmind, which changes its mind
with every kit and is judged by biomass alone.

One call changes little and life is noisy. So a voice doesn't chase single successes, it estimates from many
remembered calls how much more each possible call brings than its usual choice would have. The better a call seems
for what it wants, the likelier it gets, and enough chance remains to keep trying others.
"""

import time
from pathlib import Path

from numba import njit
import numpy as np
import torch
import torch.nn.functional as F

from . import brain as b
from . import nursery, world as w

GAMMA, LAMBDA = 0.98, 0.95  # per thought: what happens within about 400 ticks counts
TEMPER = 0.05  # gain, in units of typical luck, which makes a fully wished-for call e times likelier
KEEP = 0.25  # share of calls that are written down with everything the Cerebrate saw
CALM = 1e-3  # keeps guesses small until there is evidence
BATCH = 2048


@njit(cache=True)
def _measure(cargo0, hp0, alive0, nest0, critter0, s_alive, cargo, hp, max_hp, kind, traits, age, max_age, owner, ys, xs, at_nest,
             n_alive, n_y, n_x, nest, critter, events, radius, out):
    """Add what happened this tick to every Cerebrate's six rewards (nodes, rewards)."""
    nodes = len(n_alive)
    hurt = np.zeros(nodes)  # biomass at stake in what each nest lost, felt by its neighbours
    for n in range(nodes):
        if nest0[n] > 0:
            left = nest[n] if n_alive[n] else 0.0
            hurt[n] = max(0.0, nest0[n] - left) / w.OUTPOST_HP * w.OUTPOST_TOTAL_COST
            if n > 0:
                out[n, 3] -= hurt[n]
    for n in range(1, nodes):
        if nest0[n] > 0:
            for m in range(nodes):
                if m != n and hurt[m] > 0:
                    far = np.hypot(float(n_y[m] - n_y[n]), float(n_x[m] - n_x[n]))
                    out[n, 5] -= hurt[m] * min(1.0, max(0.0, (radius - far) / 8.0))
    for i in range(len(alive0)):
        if not alive0[i]:
            continue
        o = owner[i]
        if s_alive[i]:
            if o > 0:
                if cargo[i] > cargo0[i]:
                    out[o, 0] += cargo[i] - cargo0[i]
                elif cargo[i] == 0 and cargo0[i] > 0 and at_nest[ys[i], xs[i]]:
                    out[o, 1] += cargo0[i]
            lost = max(0.0, hp0[i] - hp[i])
        elif age[i] >= max_age[i] - 1:
            continue  # nobody is to blame for old age
        else:
            lost = hp0[i]
        if lost > 0:
            t = traits[i]
            loss = lost / max(1e-6, max_hp[i]) * w.trait_egg_cost(int(kind[i]), t[0], t[1], t[2], t[3])
            if o > 0:
                out[o, 2] -= loss
            for n in range(1, nodes):
                if n != o and nest0[n] > 0:
                    far = np.hypot(float(ys[i] - n_y[n]), float(xs[i] - n_x[n]))
                    if far < radius:
                        out[n, 5] -= loss * min(1.0, (radius - far) / 8.0)
    for j in range(1, events[0, 0] + 1):
        if events[j, 0] == w.HIT and events[j, 1] > 0 and events[j, 2] < 0:
            o, target = owner[events[j, 1] - 1], -events[j, 2] - 1
            if o > 0:
                hits = 0
                for m in range(1, events[0, 0] + 1):
                    hits += events[m, 0] == w.HIT and events[m, 2] == events[j, 2]
                left = 0.0 if events[j, 7] > 0 else max(0.0, critter[target])
                out[o, 4] += max(0.0, critter0[target] - left) / hits


class CallLog:
    """Writes down the calls of one recording, what they were worth to the Cerebrate, and some of what it saw."""

    def __init__(self, hive, seed=0):
        self.hive, self.rows = hive, []
        self.rewards = np.zeros((len(hive.worlds), w.MAX_NODES, len(b.REWARDS)))
        self.dice = np.random.default_rng(seed)
        self.radius = float(w._cerebrate_radius(hive.map_size))

    def before(self):
        return [(s.u_cargo.copy(), s.u_hp.copy(), s.u_alive.copy(), np.where(s.n_alive, s.n_hp, 0.0), s.c_hp.copy())
                if s.n_alive[1:].any() and not s.clock[w.DEFEATED] else None for s in self.hive.worlds]

    def after(self, before):
        for old, s, cache, out in zip(before, self.hive.worlds, self.hive.caches, self.rewards):
            if old is not None:
                _measure(*old, s.u_alive, s.u_cargo, s.u_hp, cache.u_max_hp, s.u_kind, s.u_traits, s.u_age, s.u_max_age, s.u_owner,
                         s.u_y, s.u_x, cache.at_nest, s.n_alive, s.n_y, s.n_x, s.n_hp, s.c_hp, s.events, self.radius, out)

    def close(self):
        """The last calls have played out: a new thought begins."""
        if self.rows and "reward" not in self.rows[-1]:
            row = self.rows[-1]
            row["reward"] = np.array([self.rewards[k, i] for k, i, _ in row["who"]], np.float32)
        self.rewards[:] = 0
        self.rows.append({"who": [], "reward": np.zeros((0, len(b.REWARDS)), np.float32)})  # until somebody calls

    def add(self, logp, worth, inputs, call):
        nodes, land, body, brood = inputs
        kept = np.flatnonzero(self.dice.random(len(nodes)) < KEEP)
        at = torch.from_numpy(kept).to(land.device)
        self.rows[-1] = {
            "who": [(k, i, int(self.hive.worlds[k].n_brood[i])) for k, i in nodes], "kept": kept,
            "worth": (worth * self.hive.brain.voice_scale).cpu().numpy(),
            "saw": dict(land=land[at].half().cpu(), body=body[at].cpu(), brood=brood[at].cpu(), step=call[at].cpu(), habit=logp[at].exp().half().cpu(),
                        wishes=torch.from_numpy(np.array([self.hive.node_wishes[k, i] for k, i in np.array(nodes)[kept]], np.float32).reshape(-1, len(b.REWARDS))))}

    def finish(self) -> dict:
        """Everything kept, with how much better than expected each call turned out for each reward."""
        after, last, out = {}, True, []
        for row in reversed(self.rows):
            if "reward" not in row:  # the game ended before these calls played out
                after = {who: (row["worth"][j], np.zeros(len(b.REWARDS), np.float32)) for j, who in enumerate(row["who"])}
                last = False
                continue
            later = {}
            if row["who"]:
                advantage = np.zeros_like(row["reward"])
                for j, who in enumerate(row["who"]):
                    worth, following = after.get(who, (0.0, 0.0))  # nothing lies ahead of the dead
                    advantage[j] = row["reward"][j] + GAMMA * worth - row["worth"][j] + GAMMA * LAMBDA * following
                    later[who] = row["worth"][j], advantage[j]
                kept = row["kept"]
                if len(kept) and not last:
                    out.append({**row["saw"], "advantage": torch.from_numpy(advantage[kept]), "worth": torch.from_numpy(row["worth"][kept]),
                                "reward": torch.from_numpy(row["reward"][kept])})
            after, last = later, False
        if not out:
            return {"count": 0}
        return {"count": sum(len(o["step"]) for o in out), **{name: torch.cat([o[name] for o in out]) for name in out[0]}}


def came_from(quarter, flip, device):
    """Which old spot lies at each spot after a flip and quarter turns. Silence stays silence."""
    spots = torch.arange(b.VOICE_QUIET, device=device).view(1, 1, b.VOICE_VIEW, b.VOICE_VIEW)
    spots = torch.rot90(spots.flip(3) if flip else spots, quarter, (2, 3)).flatten()
    return torch.cat((spots, torch.tensor([b.VOICE_QUIET], device=device)))


def turn(land, body, call, quarter, flip):
    """The same situation seen after a flip and quarter turns, with the called spots turned along."""
    old = came_from(quarter, flip, land.device)
    land, body, _ = nursery.turn(land, body, torch.zeros(len(land), dtype=torch.long, device=land.device), quarter, flip)
    new = torch.empty_like(old)
    new[old] = torch.arange(len(old), device=land.device)
    return land, body, new[call]


def gains(effect, call, habit):
    """What calls (N, castes) seem to bring for each reward, compared with what the Cerebrate usually does, in units of luck."""
    chosen = effect.gather(3, call[:, None, :, None].expand(-1, effect.shape[1], -1, 1))[..., 0]
    return TEMPER * (chosen - (habit[:, None] * effect).sum(3)).sum(2)


def _guess(brain, x):
    effect, worth = brain.think_of_calls(x["land"].float(), x["body"], x["brood"])
    return gains(effect, x["step"], x["habit"].float()), worth


@torch.no_grad()
def skill(brain, calls, device):
    """For each reward, how well the voice foresees which calls pay off, in standard errors. Above 2 it isn't luck."""
    guess = torch.cat([_guess(brain, {k: v[rows].to(device) for k, v in calls.items()})[0].cpu()
                       for rows in torch.arange(len(calls["step"])).split(BATCH)])
    product = (guess * (calls["advantage"] - calls["advantage"].mean(0))).numpy()
    return product.mean(0) / np.maximum(1e-9, product.std(0) / len(product) ** 0.5)


def learn(paths, checkpoint, out, updates=3000, lr=5e-4, device=None):
    """Teach the voices of a checkpoint with everything the recorded Cerebrates tried so far. The last fifth only tests them."""
    from .offline import load_shard
    start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    parts = [part for part in (load_shard(Path(path)) for path in paths) if part.pop("count")]
    calls = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
    data = b.read_checkpoint(checkpoint, "cpu")
    brain = b.Brain(b.save_size(checkpoint)).to(device)
    brain.load_state_dict(data["brain"])
    n = len(calls["step"])
    test = {k: v[n - n // 5:] for k, v in calls.items()}
    if not brain.voice_scale.any():
        brain.voice_scale.copy_(calls["advantage"].std(0).clamp_min(1e-3))
    scale = brain.voice_scale
    before = skill(brain, test, device)

    def practise(rows_in, steps):
        opt = torch.optim.Adam(brain.voices.parameters(), lr, eps=1e-5)
        for step in range(steps):
            rows = torch.randint(rows_in, (min(BATCH, rows_in),))
            x = {k: v[rows].to(device, non_blocking=True) for k, v in calls.items()}
            quarter, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            x["land"], x["body"], x["step"] = turn(x["land"], x["body"], x["step"], quarter, flip)
            x["habit"] = x["habit"][:, :, came_from(quarter, flip, device)]
            guess, worth = _guess(brain, x)
            surprise = (x["advantage"] / scale - guess).clamp(-20, 20)
            loss = (F.smooth_l1_loss(surprise, torch.zeros_like(surprise)) + CALM * (guess / TEMPER).square().mean()
                    + 0.5 * F.smooth_l1_loss(worth, ((x["worth"] + x["advantage"]) / scale).clamp(-50, 50)))
            opt.param_groups[0]["lr"] = lr * (1 - 0.9 * step / steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.voices.parameters(), 0.5)
            opt.step()

    practise(n - n // 5, updates)
    after = skill(brain, test, device)
    practise(n, updates // 4)  # now with the test calls as well
    data.update(version=b.SAVE_VERSION, voice=True, brain={k: v.cpu() for k, v in brain.state_dict().items()})
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    result = {"calls": n, "scale": scale.tolist(), "skill_before": before.tolist(), "skill": after.tolist(), "seconds": time.time() - start}
    print(f"  voices learned from {n:,} calls in {result['seconds']:.0f}s. Skill on calls they never saw: "
          + ", ".join(f"{name} {x:+.1f}" for name, x in zip(b.REWARDS, after)), flush=True)
    return result


def give_voice(checkpoint, out):
    """Copy a brain and let its Cerebrates speak. Without lessons they only try things out."""
    data = b.read_checkpoint(checkpoint, "cpu")
    data.update(version=b.SAVE_VERSION, voice=True)
    data.pop("worlds", None)
    torch.save(data, out)

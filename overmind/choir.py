"""How Cerebrates find their voice: by trying calls in copies of the games they are in.

With every thought a Cerebrate may call its workers to one spot and its fighters to another. Nobody shows it how. Now
and then a recorded game is copied. In one copy every Cerebrate stays silent, in the others each tries a call and
sticks to it for a while. All copies share their luck, so what differs between them is what the calls did.

That is all a voice learns: what a call changes for each of brain.REWARDS. How much it wants those is up to the
Overmind, which changes its mind with every kit and is judged by biomass alone.
"""

import time
from pathlib import Path

from numba import njit
import numpy as np
import torch
import torch.nn.functional as F

from . import brain as b
from . import nursery, world as w

HOLD = 8  # thoughts that a tried call lasts
TRIES = 4  # copies in which something is tried, next to the silent one
EVERY = 100  # thoughts between two moments that are copied
SHARE = 0.7  # of its examples that a brood learns from any brood, not only its own
PATIENCE = 6  # checks without progress on unseen games until learning stops
BATCH = 1024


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


class Ledger:
    """Adds up the six rewards of every Cerebrate."""

    def __init__(self, hive):
        self.hive = hive
        self.rewards = np.zeros((len(hive.worlds), w.MAX_NODES, len(b.REWARDS)))
        self.radius = float(w._cerebrate_radius(hive.map_size))

    def before(self):
        return [(s.u_cargo.copy(), s.u_hp.copy(), s.u_alive.copy(), np.where(s.n_alive, s.n_hp, 0.0), s.c_hp.copy())
                if s.n_alive[1:].any() and not s.clock[w.DEFEATED] else None for s in self.hive.worlds]

    def after(self, before):
        for old, s, cache, out in zip(before, self.hive.worlds, self.hive.caches, self.rewards):
            if old is not None:
                _measure(*old, s.u_alive, s.u_cargo, s.u_hp, cache.u_max_hp, s.u_kind, s.u_traits, s.u_age, s.u_max_age, s.u_owner,
                         s.u_y, s.u_x, cache.at_nest, s.n_alive, s.n_y, s.n_x, s.n_hp, s.c_hp, s.events, self.radius, out)


class Moment:
    """Everything about a hive that a game can change, to return to later."""

    def __init__(self, hive):
        self.hive = hive
        arrays = [a for s in hive.worlds for a in s] + [a for c in hive.caches for a in c if isinstance(a, np.ndarray)]
        self.own = {k: v for k, v in vars(hive).items() if k != "_maps_buf" and
                    (torch.is_tensor(v) or isinstance(v, (np.ndarray, int, float, bool, list, dict, type(None))))}
        arrays += [v for v in self.own.values() if torch.is_tensor(v) or isinstance(v, np.ndarray)]
        self.saved = [(a, a.clone() if torch.is_tensor(a) else a.copy()) for a in arrays]
        self.lists = {k: v.copy() for k, v in self.own.items() if isinstance(v, (list, dict))}

    def restore(self):
        vars(self.hive).update(self.own)
        vars(self.hive).update({k: v.copy() for k, v in self.lists.items()})
        for a, saved in self.saved:
            a.copy_(saved) if torch.is_tensor(a) else np.copyto(a, saved)


class Lessons:
    """Copies the game now and then, and writes down what each tried call changed compared with silence."""

    def __init__(self, hive, seed=0, every=EVERY):
        self.hive, self.every, self.dice, self.out = hive, every, np.random.default_rng(seed), []
        self.start = int(self.dice.integers(every))

    def maybe(self, thought):
        if thought % self.every == self.start and any(s.n_alive[1:].any() for s in self.hive.worlds):
            self.learn_now()

    def play(self, moment, goals, luck, thoughts=HOLD, wishes=None):
        """Play a copy of the game and return the rewards (worlds, nodes, 6). goals: calls to stick to. wishes: speak freely."""
        hive = self.hive
        torch.manual_seed(luck)
        hive.luck, hive.log = luck, Ledger(hive)
        speak = hive._speak
        try:
            if goals is not None:
                def stick(n):
                    hive.node_goal[:n] = np.where(np.stack([s.n_alive for s in hive.worlds[:n]])[:, :, None, None], goals[:n], -1)
                hive._speak = stick
                stick(len(hive.worlds))
            else:
                def freely(n):
                    hive.node_wishes[:] = wishes
                    speak(n)
                hive._speak = freely
                freely(len(hive.worlds))
            for _ in range(thoughts * b.THOUGHT_EVERY):
                hive.tick()
            return hive.log.rewards
        finally:
            vars(hive).pop("_speak", None)
            vars(hive).pop("log", None)
            vars(hive).pop("luck", None)
            moment.restore()

    def _try_something(self, inputs):
        """Random calls for each Cerebrate. Half of them to anywhere, the others to where its voice would send drones for some wish."""
        nodes, land, body, brood = inputs
        allowed = b.can_call(land, body)
        call = b.Hive._sample(torch.where(allowed[:, :, :-1], 0.0, -1e9))
        if self.hive.brain.voice_scale.any():
            wishes = torch.from_numpy(self.dice.uniform(-1, 1, (len(nodes), len(b.REWARDS))).astype(np.float32)).to(land.device)
            with torch.no_grad():
                change = self.hive.brain.think_of_calls(land, body, brood) * self.hive.brain.voice_scale[:, None, None]
            wise = b.best_calls(land, body, change, wishes)
            call = torch.where(torch.from_numpy(self.dice.random((len(nodes), 1)) < 0.5).to(land.device), wise, call)
        call = torch.where(allowed[:, :, :-1].any(2), call, b.VOICE_QUIET).cpu().numpy()
        # Usually only one caste is called, so that it is clear who did what.
        for row, alone in zip(call, self.dice.integers(0, 3, len(call))):
            if alone < 2 and (row != b.VOICE_QUIET).all():
                row[1 - alone] = b.VOICE_QUIET
        return call

    def learn_now(self):
        hive = self.hive
        inputs = hive._voice_inputs(len(hive.worlds))
        if inputs is None:
            return
        nodes, land, body, brood = inputs
        kept = b.can_call(land, body)[:, :, :-1].any(2).any(1).cpu().numpy()
        if not kept.any():
            return
        states = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        luck, moment = int(self.dice.integers(2**31)), Moment(hive)
        silent = self.play(moment, np.full_like(hive.node_goal, -1), luck)
        rows = torch.from_numpy(np.flatnonzero(kept)).to(land.device)
        saw = dict(land=land[rows].half().cpu(), body=body[rows].cpu(), brood=brood[rows].cpu())
        for _ in range(TRIES):
            call = self._try_something(inputs)
            hive.node_goal.fill(-1)
            for (k, i), calls in zip(nodes, call):
                hive._call(k, i, calls)
            tried = self.play(moment, hive.node_goal.copy(), luck)
            change = np.array([tried[k, i] - silent[k, i] for k, i in nodes], np.float32)[kept]
            self.out.append({**saw, "step": torch.from_numpy(call[kept]), "change": torch.from_numpy(change)})
        torch.set_rng_state(states[0])
        if states[1] is not None:
            torch.cuda.set_rng_state_all(states[1])
        w.seed_rng(int(self.dice.integers(2**31)))

    def finish(self) -> dict:
        if not self.out:
            return {"count": 0}
        return {"count": sum(len(o["step"]) for o in self.out), **{name: torch.cat([o[name] for o in self.out]) for name in self.out[0]}}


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


def foresee(brain, x):
    """What these calls should change for each reward (N, 6), in units of voice_scale."""
    change = brain.think_of_calls(x["land"].float(), x["body"], x["brood"])
    return change.gather(3, x["step"][:, None, :, None].expand(-1, change.shape[1], -1, 1))[..., 0].sum(2)


@torch.no_grad()
def skill(brain, calls, device):
    """For each reward, how well foreseen and real changes agree: (correlation, standard errors). Above 2 errors it isn't luck."""
    guess = torch.cat([foresee(brain, {k: v[rows].to(device) for k, v in calls.items()}).cpu() for rows in torch.arange(len(calls["step"])).split(BATCH)])
    real = calls["change"]
    product = ((guess - guess.mean(0)) * (real - real.mean(0))).numpy()
    match = product.mean(0) / np.maximum(1e-9, guess.std(0).numpy() * real.std(0).numpy())
    return match, product.mean(0) / np.maximum(1e-9, product.std(0) / len(product) ** 0.5)


def learn(paths, checkpoint, out, updates=6000, lr=1e-3, device=None):
    """Teach the voices of a checkpoint with everything Cerebrates tried so far.

    The last fifth, from islands of its own, is only for testing. It decides when to stop and how far to trust what
    a voice foresees. Otherwise voices learn their examples by heart and promise ten times what comes true.
    """
    from .offline import load_shard
    start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    parts = [part for part in (load_shard(Path(path)) for path in paths) if part.pop("count")]
    calls = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
    data = b.read_checkpoint(checkpoint, "cpu")
    brain = b.Brain(b.save_size(checkpoint)).to(device)
    brain.load_state_dict(data["brain"])
    for i, voice in enumerate(b.Brain(b.save_size(checkpoint)).voices):  # always from scratch: old promises were scaled down
        brain.voices[i].load_state_dict(voice.state_dict())
    n = len(calls["step"])
    known = n - n // 5
    test = {k: v[known:] for k, v in calls.items()}
    scale = brain.voice_scale
    scale.copy_(calls["change"][:known].std(0).clamp_min(1e-3))
    goal = (test["change"] / scale.cpu()).clamp(-10, 10)

    @torch.no_grad()
    def on_unseen_games():
        return torch.cat([foresee(brain, {k: v[rows].to(device) for k, v in test.items()}).cpu() for rows in torch.arange(len(goal)).split(BATCH)])

    opt = torch.optim.AdamW(brain.voices.parameters(), lr, eps=1e-6, weight_decay=0.1)
    best, best_state, waited, every, used = float((goal ** 2).mean()), None, 0, max(10, updates // 40), 0
    for step in range(updates):
        rows = torch.randint(known, (min(BATCH, known),))
        x = {k: v[rows].to(device, non_blocking=True) for k, v in calls.items()}
        x["land"], x["body"], x["step"] = turn(x["land"], x["body"], x["step"], int(torch.randint(4, ())), bool(torch.randint(2, ())))
        x["brood"] = torch.where(torch.rand(len(rows), device=device) < SHARE, torch.randint(w.CEREBRATE_BROODS, (len(rows),), device=device), x["brood"])
        loss = (foresee(brain, x) - (x["change"] / scale).clamp(-10, 10)).square().mean()
        opt.param_groups[0]["lr"] = lr * min(1, (step + 1) / 100) * (1 - 0.95 * step / updates)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.voices.parameters(), 1.0)
        opt.step()
        if (step + 1) % every == 0:
            error = float((on_unseen_games() - goal).square().mean())
            waited += 1
            if error < best:
                best, waited, used = error, 0, step + 1
                best_state = {k: v.clone() for k, v in brain.voices.state_dict().items()}
            if waited >= PATIENCE:
                break
    if best_state is None:  # nothing learned that holds elsewhere: better to say nothing
        for voice in brain.voices:
            torch.nn.init.zeros_(voice.spot.weight)
            torch.nn.init.zeros_(voice.spot.bias)
    else:
        brain.voices.load_state_dict(best_state)
    guess = on_unseen_games()
    trust = ((guess * goal).mean(0) / guess.square().mean(0).clamp_min(1e-9)).clamp(0, 1)
    match, sigma = skill(brain, test, device)
    trust = torch.where(torch.from_numpy(sigma) > 2, trust, 0.0).float()
    with torch.no_grad():
        each = trust.to(device).repeat_interleave(b.CASTES)
        for voice in brain.voices:
            voice.spot.weight.mul_(each[:, None, None, None])
            voice.spot.bias.mul_(each)
    data.update(version=b.SAVE_VERSION, voice=True, brain={k: v.cpu() for k, v in brain.state_dict().items()})
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    result = {"calls": n, "updates": used, "scale": scale.tolist(), "match": match.tolist(), "skill": sigma.tolist(), "trust": trust.tolist(),
              "seconds": time.time() - start}
    print(f"  voices learned from {n:,} tried calls in {result['seconds']:.0f}s ({used} updates). On calls they never saw: "
          + ", ".join(f"{name} r={r:.2f} ({x:+.1f}, trust {t:.2f})" for name, r, x, t in zip(b.REWARDS, match, sigma, trust.tolist())), flush=True)
    return result


def give_voice(checkpoint, out):
    """Copy a brain and let its Cerebrates speak. Without lessons they stay silent, but try things out in copied games."""
    data = b.read_checkpoint(checkpoint, "cpu")
    data.update(version=b.SAVE_VERSION, voice=True)
    data.pop("worlds", None)
    torch.save(data, out)

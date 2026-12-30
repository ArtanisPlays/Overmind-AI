"""How Cerebrates find their voice: by trying calls in copies of the games they are in.

With every thought a Cerebrate may tell each of its drones where to go and whether to fight. Nobody shows it how. Now
and then a recorded game is copied. In one copy every Cerebrate stays silent, in the others they try orders and stick
to them for a while. All copies share their luck, so what differs between them is what the orders did.

That is all a voice learns: what an order changes for each of brain.REWARDS. The first ones are known for every single
drone, so it finds out who is good for what. How much it wants those is up to the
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

PERSONAL = [0, 1, 2, 4]  # rewards that single drones earn. The others concern the nest and its neighbours
SHARED = [3, 5]
ASKED = 0.6  # share of drones that get an order in a copy
HOLD = 8  # thoughts that a tried order lasts
TRIES = 4  # copies in which something is tried, next to the silent one
EVERY = 100  # thoughts between two moments that are copied
SHARE = 0.7  # of its examples that a brood learns from any brood, not only its own
PATIENCE = 6  # checks without progress on unseen games until learning stops
BATCH = 512  # groups of drones that share a Cerebrate and a copy


@njit(cache=True)
def _measure(cargo0, hp0, alive0, nest0, critter0, s_alive, cargo, hp, max_hp, kind, traits, age, max_age, owner, ys, xs, at_nest,
             n_alive, n_y, n_x, nest, critter, events, radius, out,
             uid0, uid, own):
    """Add what happened this tick to every Cerebrate's six rewards (nodes, rewards), and to those of drones whose uid is known."""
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
        o, known = owner[i], uid0[i] > 0 and uid0[i] == uid[i]
        if s_alive[i]:
            if o > 0:
                if cargo[i] > cargo0[i]:
                    out[o, 0] += cargo[i] - cargo0[i]
                    own[i, 0] += (cargo[i] - cargo0[i]) * known
                elif cargo[i] == 0 and cargo0[i] > 0 and at_nest[ys[i], xs[i]]:
                    out[o, 1] += cargo0[i]
                    own[i, 1] += cargo0[i] * known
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
                own[i, 2] -= loss * known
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
                harm, i = max(0.0, critter0[target] - left) / hits, events[j, 1] - 1
                out[o, 4] += harm
                own[i, 4] += harm * (uid0[i] > 0 and uid0[i] == uid[i])


class Ledger:
    """Adds up the six rewards of every Cerebrate, and of every drone that is alive when it starts."""

    def __init__(self, hive):
        self.hive = hive
        self.uids = [np.where(s.u_alive, s.u_uid, 0) for s in hive.worlds]
        self.drones = np.zeros((len(hive.worlds), w.MAX_UNITS, len(b.REWARDS)))
        self.rewards = np.zeros((len(hive.worlds), w.MAX_NODES, len(b.REWARDS)))
        self.radius = float(w._cerebrate_radius(hive.map_size))

    def before(self):
        return [(s.u_cargo.copy(), s.u_hp.copy(), s.u_alive.copy(), np.where(s.n_alive, s.n_hp, 0.0), s.c_hp.copy(), s.u_uid.copy())
                if s.n_alive[1:].any() and not s.clock[w.DEFEATED] else None for s in self.hive.worlds]

    def after(self, before):
        for old, s, cache, out, uid0, own in zip(before, self.hive.worlds, self.hive.caches, self.rewards, self.uids, self.drones):
            if old is not None:
                _measure(*old[:-1], s.u_alive, s.u_cargo, s.u_hp, cache.u_max_hp, s.u_kind, s.u_traits, s.u_age, s.u_max_age, s.u_owner,
                         s.u_y, s.u_x, cache.at_nest, s.n_alive, s.n_y, s.n_x, s.n_hp, s.c_hp, s.events, self.radius, out, uid0, old[-1], own)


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
    """Copies the game now and then, and writes down what each tried order changed compared with silence."""

    def __init__(self, hive, seed=0, every=EVERY):
        self.hive, self.every, self.dice, self.out = hive, every, np.random.default_rng(seed), []
        self.start = int(self.dice.integers(every))

    def maybe(self, thought):
        if thought % self.every == self.start and any(s.n_alive[1:].any() for s in self.hive.worlds):
            self.learn_now()

    def play(self, moment, orders, luck, thoughts=HOLD, wishes=None) -> Ledger:
        """Play a copy of the game and return what happened. orders: what to stick to, or None to speak freely with some wishes."""
        hive = self.hive
        torch.manual_seed(luck)
        hive.luck, hive.log = luck, Ledger(hive)
        speak, uids = hive._speak, np.stack(hive.log.uids)
        try:
            if orders is not None:
                def talk(n):
                    same = np.stack([s.u_alive & (s.u_uid == uid) for s, uid in zip(hive.worlds[:n], uids)])
                    hive.unit_order[:n] = np.where(same[:, :, None], orders[:n], b.NO_ORDER)
            else:
                def talk(n):
                    hive.node_wishes[:] = wishes
                    speak(n)
            hive._speak = talk
            talk(len(hive.worlds))
            for _ in range(thoughts * b.THOUGHT_EVERY):
                hive.tick()
            return hive.log
        finally:
            vars(hive).pop("_speak", None)
            vars(hive).pop("log", None)
            vars(hive).pop("luck", None)
            moment.restore()

    def silence(self):
        return np.broadcast_to(b.NO_ORDER, self.hive.unit_order.shape)

    def _try_something(self, inputs, drones):
        """Random orders. Half of the Cerebrates send drones anywhere, the others where their voice would for some wish."""
        nodes, land, body, brood = inputs
        node, cell, facts = drones[2:]
        dev, brain, some = land.device, self.hive.brain, lambda *shape: torch.from_numpy(self.dice.random(shape)).to(land.device)
        order = b.Hive._sample(torch.where(b.sensible_orders(land, node), 0.0, -1e9))
        nowhere = some(len(node)) < 0.25
        order = torch.where(nowhere, torch.div(order, b.SPOTS, rounding_mode="floor").clamp(min=1) * b.SPOTS + b.VOICE_QUIET, order)
        if brain.voice_scale.any():
            wishes = torch.from_numpy(self.dice.uniform(-1, 1, (len(nodes), len(b.REWARDS))).astype(np.float32)).to(dev)
            with torch.no_grad():
                change = brain.think_of_orders(land, body, brood, node, cell, facts) * brain.voice_scale[:, None]
            order = torch.where((some(len(nodes)) < 0.5)[node], b.best_orders(land, node, change, wishes), order)
        return torch.where(some(len(node)) < ASKED, order, b.VOICE_QUIET)

    def learn_now(self):
        hive = self.hive
        inputs = hive._voice_inputs(len(hive.worlds))
        drones = hive._voice_drones(inputs[0]) if inputs is not None else None
        if drones is None:
            return
        nodes, land, body, brood = inputs
        world, unit, node, cell, facts = drones
        states = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        luck, moment = int(self.dice.integers(2**31)), Moment(hive)
        silent = self.play(moment, self.silence(), luck)
        at = np.array(nodes)
        scene = dict(land=land.half().cpu(), body=body.cpu(), brood=brood.cpu())
        tries = []
        for _ in range(TRIES):
            order = self._try_something(inputs, drones)
            hive.unit_order[:] = b.NO_ORDER
            hive._give_orders(nodes, drones, order.cpu().numpy())
            tried = self.play(moment, hive.unit_order.copy(), luck)
            told = (order != b.VOICE_QUIET).cpu()
            change = (tried.drones[world, unit] - silent.drones[world, unit])[:, PERSONAL]
            shared = (tried.rewards[at[:, 0], at[:, 1]] - silent.rewards[at[:, 0], at[:, 1]])[:, SHARED]
            tries.append(dict(node=node.cpu()[told], cell=cell.cpu()[told], facts=facts.cpu()[told], order=order.cpu()[told],
                              change=torch.from_numpy(change.astype(np.float32))[told], shared=torch.from_numpy(shared.astype(np.float32))))
        self.out.append((scene, tries))
        torch.set_rng_state(states[0])
        if states[1] is not None:
            torch.cuda.set_rng_state_all(states[1])
        w.seed_rng(int(self.dice.integers(2**31)))

    def finish(self) -> dict:
        """Scenes (what Cerebrates saw), groups (a scene in one copy) and drones (each with its order and what it changed)."""
        if not self.out:
            return {"count": 0}
        scenes, groups, drones, n_scene, n_group = [], [], [], 0, 0
        for scene, tries in self.out:
            size = len(scene["body"])
            for t in tries:
                drones.append({k: v for k, v in t.items() if k not in ("node", "shared")} | {"group": t["node"] + n_group})
                groups.append({"scene": torch.arange(size) + n_scene, "shared": t["shared"]})
                n_group += size
            scenes.append(scene)
            n_scene += size
        return {"count": n_group, **{k: torch.cat([p[k] for p in part]) for part in (scenes, groups, drones) for k in part[0]}}


def join(parts):
    """Lessons of several recordings as one."""
    n_scene = n_group = 0
    for part in parts:
        part["scene"] = part["scene"] + n_scene
        part["group"] = part["group"] + n_group
        n_scene, n_group = n_scene + len(part["body"]), n_group + len(part["scene"])
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0] if k != "count"}


def came_from(quarter, flip, device):
    """Which old spot lies at each spot after a flip and quarter turns. Silence stays silence."""
    spots = torch.arange(b.VOICE_QUIET, device=device).view(1, 1, b.VOICE_VIEW, b.VOICE_VIEW)
    spots = torch.rot90(spots.flip(3) if flip else spots, quarter, (2, 3)).flatten()
    return torch.cat((spots, torch.tensor([b.VOICE_QUIET], device=device)))


def turn(x, quarter, flip):
    """The same situation seen after a flip and quarter turns, with drones and orders turned along."""
    old = came_from(quarter, flip, x["land"].device)
    land, body, _ = nursery.turn(x["land"], x["body"], torch.zeros(len(x["land"]), dtype=torch.long, device=old.device), quarter, flip)
    new = torch.empty_like(old)
    new[old] = torch.arange(len(old), device=old.device)
    dy, dx = x["facts"][:, 4], -x["facts"][:, 5] if flip else x["facts"][:, 5]
    for _ in range(quarter):
        dy, dx = -dx, dy
    stance, spot = torch.div(x["order"], b.SPOTS, rounding_mode="floor"), x["order"] % b.SPOTS
    return {**x, "land": land, "body": body, "cell": new[x["cell"]], "order": stance * b.SPOTS + new[spot],
            "facts": torch.cat((x["facts"][:, :4], dy[:, None], dx[:, None]), 1)}


def pick(calls, groups):
    """These groups with their scenes and drones, ready for a voice."""
    first, size = calls["first"][groups], calls["size"][groups]
    node = torch.repeat_interleave(torch.arange(len(groups), device=groups.device), size)
    rows = torch.arange(len(node), device=groups.device) - torch.repeat_interleave(size.cumsum(0) - size, size) + torch.repeat_interleave(first, size)
    scene = calls["scene"][groups]
    return {"node": node, "shared": calls["shared"][groups], "land": calls["land"][scene].float(), "body": calls["body"][scene],
            "brood": calls["brood"][scene], **{k: calls[k][rows] for k in ("cell", "facts", "order", "change")}}


def foresee(brain, x):
    """What these orders should change, in units of voice_scale: for each drone (D, PERSONAL) and each group (G, SHARED)."""
    change = brain.think_of_orders(x["land"], x["body"], x["brood"], x["node"], x["cell"], x["facts"], x["order"])
    shared = torch.zeros((len(x["land"]), len(SHARED)), device=change.device).index_add(0, x["node"], change[:, SHARED])
    return change[:, PERSONAL], shared


def _skill(guess, real):
    """(correlation, standard errors) between foreseen and real changes, column by column. Above 2 errors it isn't luck."""
    product = ((guess - guess.mean(0)) * (real - real.mean(0))).cpu().numpy()
    match = product.mean(0) / np.maximum(1e-9, (guess.std(0) * real.std(0)).cpu().numpy())
    return match, product.mean(0) / np.maximum(1e-9, product.std(0) / len(product) ** 0.5)


def learn(paths, checkpoint, out, updates=6000, lr=1e-3, device=None):
    """Teach the voices of a checkpoint with everything Cerebrates tried so far.

    The last fifth, from islands of its own, is only for testing. It decides when to stop and how far to trust what
    a voice foresees. Otherwise voices learn their examples by heart and promise ten times what comes true.
    """
    from .offline import load_shard
    start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    calls = {k: v.to(device) for k, v in join([part for part in (load_shard(Path(path)) for path in paths) if part.pop("count")]).items()}
    size = torch.bincount(calls["group"], minlength=len(calls["scene"]))
    calls.update(size=size, first=size.cumsum(0) - size)
    data = b.read_checkpoint(checkpoint, "cpu")
    brain = b.Brain(b.save_size(checkpoint)).to(device)
    brain.load_state_dict(data["brain"])
    for i, voice in enumerate(b.Brain(b.save_size(checkpoint)).voices):  # always from scratch: old promises were scaled down
        brain.voices[i].load_state_dict(voice.state_dict())
    n = len(size)
    known = n - n // 5
    old, new = (part[size[part] > 0] for part in (torch.arange(known, device=device), torch.arange(known, n, device=device)))
    scale = brain.voice_scale
    lessons = pick({**calls, "land": calls["land"][:, :1, :1, :1]}, old)
    scale[PERSONAL], scale[SHARED] = lessons["change"].std(0).clamp_min(1e-3), lessons["shared"].std(0).clamp_min(1e-3)

    def error(guess, x):
        goal = (x["change"] / scale[PERSONAL]).clamp(-10, 10), (x["shared"] / scale[SHARED]).clamp(-10, 10)
        return [(g - t).square().mean(0) for g, t in zip(guess, goal)]

    @torch.no_grad()
    def on_unseen_games():
        """Guesses and reality for every order given on islands that lessons don't use."""
        out = []
        for groups in new.split(BATCH):
            x = pick(calls, groups)
            out.append((*foresee(brain, x), (x["change"] / scale[PERSONAL]).clamp(-10, 10), (x["shared"] / scale[SHARED]).clamp(-10, 10)))
        return [torch.cat(part) for part in zip(*out)]

    def unseen_error():
        personal, shared, real, real_shared = on_unseen_games()
        return float((personal - real).square().mean() + 0.5 * (shared - real_shared).square().mean())

    opt = torch.optim.AdamW(brain.voices.parameters(), lr, eps=1e-6, weight_decay=0.1)
    best, best_state, waited, every, used = unseen_error(), None, 0, max(10, updates // 40), 0
    for step in range(updates):
        x = pick(calls, old[torch.randint(len(old), (min(BATCH, len(old)),), device=device)])
        x = turn(x, int(torch.randint(4, ())), bool(torch.randint(2, ())))
        x["brood"] = torch.where(torch.rand(len(x["brood"]), device=device) < SHARE, torch.randint(w.CEREBRATE_BROODS, (len(x["brood"]),), device=device), x["brood"])
        personal, shared = error(foresee(brain, x), x)
        loss = personal.mean() + 0.5 * shared.mean()
        opt.param_groups[0]["lr"] = lr * min(1, (step + 1) / 100) * (1 - 0.95 * step / updates)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.voices.parameters(), 1.0)
        opt.step()
        if (step + 1) % every == 0:
            now = unseen_error()
            waited += 1
            if now < best:
                best, waited, used = now, 0, step + 1
                best_state = {k: v.clone() for k, v in brain.voices.state_dict().items()}
            if waited >= PATIENCE:
                break
    if best_state is None:  # nothing learned that holds elsewhere: better to say nothing
        for voice in brain.voices:
            torch.nn.init.zeros_(voice.query[-1].weight)
            torch.nn.init.zeros_(voice.query[-1].bias)
    else:
        brain.voices.load_state_dict(best_state)
    match, sigma, trust = np.zeros(len(b.REWARDS)), np.zeros(len(b.REWARDS)), torch.zeros(len(b.REWARDS), device=device)
    personal, shared, real, real_shared = on_unseen_games()
    for columns, guess, truth in ((PERSONAL, personal, real), (SHARED, shared, real_shared)):
        match[columns], sigma[columns] = _skill(guess, truth)
        trust[columns] = ((guess * truth).mean(0) / guess.square().mean(0).clamp_min(1e-9)).clamp(0, 1)
    trust = torch.where(torch.from_numpy(sigma).to(device) > 2, trust, 0.0)
    with torch.no_grad():
        each = trust.repeat_interleave(len(b.STANCES) * b.VOICE_KEY)
        for voice in brain.voices:
            voice.query[-1].weight.mul_(each[:, None])
            voice.query[-1].bias.mul_(each)
    n = len(calls["order"])
    data.update(version=b.SAVE_VERSION, voice=True, brain={k: v.cpu() for k, v in brain.state_dict().items()})
    data.pop("worlds", None)
    partial = Path(out).with_suffix(".partial")
    torch.save(data, partial)
    partial.replace(out)
    result = {"calls": n, "updates": used, "scale": scale.tolist(), "match": match.tolist(), "skill": sigma.tolist(), "trust": trust.tolist(),
              "seconds": time.time() - start}
    print(f"  voices learned from {n:,} tried orders in {result['seconds']:.0f}s ({used} updates). On orders they never saw: "
          + ", ".join(f"{name} r={r:.2f} ({x:+.1f}, trust {t:.2f})" for name, r, x, t in zip(b.REWARDS, match, sigma, trust.tolist())), flush=True)
    return result


def give_voice(checkpoint, out):
    """Copy a brain and let its Cerebrates speak. Without lessons they stay silent, but try things out in copied games."""
    data = b.read_checkpoint(checkpoint, "cpu")
    data.update(version=b.SAVE_VERSION, voice=True)
    data.pop("worlds", None)
    torch.save(data, out)

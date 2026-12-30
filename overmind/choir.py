"""Where Cerebrates find their voice, while a frozen Overmind keeps running the hive.

    python -m overmind.choir saves/v25_l_gen1/large.pt saves/v26_voices/large.pt

Every 32 ticks a Cerebrate may call its workers to one spot and its fighters to another. Nobody shows it how. It is
graded only by the biomass its own brood brings home from then on. A dead Cerebrate brings home nothing anymore, so
whatever it learns about danger, it learns from that.

One call changes little and life is noisy. So a voice doesn't chase single successes, it estimates from many
remembered calls how much more food each possible call brings than its usual choice would have. The better a call
seems, the likelier it gets, and enough chance remains to keep trying others.
"""

import argparse
import math
import time
from pathlib import Path

from numba import njit
import numpy as np
import torch

from . import brain as b
from . import nursery, offline, world as w

GAMMA, LAMBDA = 0.99, 0.9  # per call: food within about 3,000 ticks counts
TEMPER = 0.5  # food that makes a call e times likelier
NOISE = 10.0  # food by which outcomes typically differ, to keep the losses near 1
MEMORY = 20  # rounds that are remembered
UPDATES, BATCH = 100, 2048  # per round
CALM = 1e-3  # keeps guesses small until there is evidence
ROUND = 128  # thoughts per round, 32 calls


@njit(cache=True)
def _bring_home(cargo_before, inflow_before, alive, cargo, owner, ys, xs, at_nest, node_id, inflow, income):
    """Add to each nest's income what its own drones delivered to any nest this tick, and what it digested itself."""
    for n in range(len(inflow)):
        income[n] += max(0.0, inflow[n] - inflow_before[n] * 0.995)
    for i in range(len(alive)):
        if alive[i] and cargo_before[i] > 0 and cargo[i] == 0 and at_nest[ys[i], xs[i]]:
            income[node_id[ys[i], xs[i]]] -= cargo_before[i]
            if owner[i] >= 0:
                income[owner[i]] += cargo_before[i]


class Choir(offline._RecordingHive):
    """Islands where every call is written down."""

    def __init__(self, checkpoint, seeds, map_size, device=None):
        # Half of the choirs hear the noisy kits of recordings, the others the plain ones of evaluations.
        noisy = seeds[0] // 1000 % 2 == 1
        super().__init__(checkpoint, mode="fresh", seeds=seeds, scatter=0.0, sample_lay=True, sample_kit=noisy, kit_noise_scale=0.7,
                         map_size=map_size, device=device, use_starter_kits=True)
        self.voice = True
        self.limits = [int(nursery.LIFETIME * (k + 1) / len(self.worlds)) for k in range(len(self.worlds))]
        self.heard_now = None
        self.income = np.zeros((len(self.worlds), w.MAX_NODES))

    def _step(self):
        before = [(s.u_cargo.copy(), s.n_inflow.copy()) if s.n_alive[1:].any() else None for s in self.worlds]
        super()._step()
        for old, s, cache, income in zip(before, self.worlds, self.caches, self.income):
            if old is not None:
                _bring_home(*old, s.u_alive, s.u_cargo, s.u_owner, s.u_y, s.u_x, cache.at_nest, cache.node_id, s.n_inflow, income)

    def _choose_calls(self, logp, worth, inputs):
        call = self._sample(logp)
        nodes, land, body, brood = inputs
        self.heard_now = dict(nodes=nodes, land=land.half().cpu().numpy(), body=body.cpu().numpy(), brood=brood.cpu().numpy(),
                              step=call.cpu().numpy(), worth=worth.cpu().numpy() * NOISE, habit=logp.exp().half().cpu().numpy())
        return call

    def live(self, thoughts):
        """Play on for some thoughts and return every call with its advantage."""
        steps = []
        while self.since_thought < b.THOUGHT_EVERY:
            self.tick()
        self.since_voice = b.VOICE_EVERY  # a call comes with the very next thought
        for _ in range(thoughts // b.VOICE_EVERY + 1):
            for k, s in enumerate(self.worlds):
                if s.clock[w.DEFEATED] or s.clock[w.TICK] >= self.limits[k]:
                    self._reset_world(k)
                    self.limits[k] = nursery.LIFETIME
            self.heard_now = None
            self.income[:] = 0
            self.tick()
            if self.heard_now is not None:
                who = [(k, i, int(self.worlds[k].n_brood[i]), id(self.worlds[k])) for k, i in self.heard_now["nodes"]]
            for _ in range(b.VOICE_EVERY * b.THOUGHT_EVERY - 1):
                self.tick()
            if self.heard_now is not None:
                food = np.array([self.income[k, i] for k, i, *_ in who])
                died = np.array([bool(self.worlds[k].clock[w.DEFEATED]) or not self.worlds[k].n_alive[i] or self.worlds[k].n_brood[i] != brood
                                 for k, i, brood, _ in who])
                self.heard_now.update(reward=food, died=died, keys=who)
            steps.append(self.heard_now)
        return self._grade(steps)

    @staticmethod
    def _grade(steps):
        after, out = {}, []  # key -> (worth, advantage) of the following call
        for now in reversed(steps):
            later = {}
            if now is not None:
                advantage, use = np.zeros(len(now["keys"]), np.float32), np.zeros(len(now["keys"]), bool)
                for j, key in enumerate(now["keys"]):
                    worth, following = after.get(key, (0.0, 0.0))
                    use[j] = now["died"][j] or key in after
                    if use[j]:
                        advantage[j] = now["reward"][j] + GAMMA * worth - now["worth"][j] + GAMMA * LAMBDA * following
                    later[key] = float(now["worth"][j]), float(advantage[j])
                if use.any():
                    out.append({**{name: now[name][use] for name in ("land", "body", "brood", "step", "habit", "worth", "reward", "died")},
                                "advantage": advantage[use]})
            after = later
        return {name: np.concatenate([o[name] for o in out]) for name in out[0]} if out else None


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


def gains(logp, call, habit):
    """Food (N, 2) that calls seem to bring compared with what the Cerebrate usually did in that situation."""
    logits = logp.clamp_min(-30)  # calls into water are never made
    return TEMPER * (logits.gather(2, call[:, :, None])[:, :, 0] - (habit * logits).sum(2))


def prior(land):
    """Log-probabilities of a newborn's calls. A voice's opinion is how far it moves away from them."""
    spots = torch.zeros_like(land[:, 0]).flatten(1).masked_fill(land[:, 0].flatten(1) > 0.9, -1e9)
    quiet = torch.full((len(land), 1), math.log(b.VOICE_QUIET), device=land.device)
    return torch.cat((spots, quiet), 1).log_softmax(1)[:, None]


class ChoirSchool(nursery.School):
    hive_class, part = Choir, "voices"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory = []

    def _guess(self, x):
        logp, worth = self.brain.think_of_calls(x["land"].float(), x["body"], x["brood"])
        opinion = torch.where(logp > -1e8, logp - prior(x["land"].float()), 0.0)
        return gains(opinion, x["step"], x["habit"].float()).sum(1), worth

    @torch.no_grad()
    def skill(self, lived):
        """How well the voice foresees which of these new calls pay off, in standard errors. Above 2 it isn't luck."""
        guess, luck = [], []
        for rows in torch.arange(len(lived["step"])).split(BATCH):
            guess.append(self._guess({k: torch.from_numpy(v[rows.numpy()]).to(self.device) for k, v in lived.items()})[0].cpu().numpy())
        guess, luck = np.concatenate(guess), lived["advantage"] - lived["advantage"].mean()
        product = guess * luck
        return float(product.mean() / max(1e-9, product.std() / len(product) ** 0.5)), float(guess.std())

    def practise(self, lived):
        self.memory = [*self.memory[1 - MEMORY:], {k: torch.from_numpy(v).to(self.device) for k, v in lived.items()}]
        sizes = np.array([len(part["step"]) for part in self.memory], float)
        for _ in range(UPDATES):
            picks = np.bincount(np.random.choice(len(sizes), BATCH, p=sizes / sizes.sum()), minlength=len(sizes))
            parts = []
            for part, count in zip(self.memory, picks):
                rows = torch.randint(len(part["step"]), (int(count),), device=self.device)
                parts.append({k: v[rows] for k, v in part.items()})
            x = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
            quarter, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            old = x["land"], x["body"]
            x["land"], x["body"], x["step"] = turn(*old, x["step"], quarter, flip)
            x["habit"] = x["habit"][:, :, came_from(quarter, flip, self.device)]
            guess, worth = self._guess(x)
            surprise = (x["advantage"] - guess) / NOISE
            total = (x["worth"] + x["advantage"]) / NOISE
            self._learn(torch.nn.functional.smooth_l1_loss(surprise, torch.zeros_like(surprise)) + CALM * (guess / TEMPER).square().mean()
                        + 0.5 * torch.nn.functional.smooth_l1_loss(worth, total))


def report(lived):
    call, goal = lived["step"], lived["worth"] + lived["advantage"]
    middle = b.VOICE_VIEW // 2
    text = (f"{len(call):6d} calls | food {lived['reward'].mean():5.2f} | deaths per 1000 {1000 * lived['died'].mean():4.1f} | "
            f"foresight {1 - (goal - lived['worth']).var() / max(1e-9, goal.var()):+.2f}")
    for caste, name in enumerate(("workers", "fighters")):
        spot = call[:, caste][call[:, caste] != b.VOICE_QUIET]
        far = np.hypot(spot // b.VOICE_VIEW - middle, spot % b.VOICE_VIEW - middle).mean() * b.CEREBRATE_CELL if len(spot) else math.nan
        text += f" | {name} called {100 * len(spot) / len(call):3.0f}%, {far:4.1f} tiles away"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--map-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=60000)
    p.add_argument("--save-every", type=int, default=20)
    args = p.parse_args()
    school = ChoirSchool(args.checkpoint, args.workers, map_size=args.map_size, seed=args.seed)
    start = time.time()
    try:
        for n in range(1, args.rounds + 1):
            lived = school.play(ROUND)
            sigma, size = school.skill(lived)
            school.practise(lived)
            print(f"[{time.time() - start:5.0f}s] {n:3d} | {report(lived)} | skill {sigma:+.1f} (guesses differ by {size:.2f} food)", flush=True)
            if n % args.save_every == 0:
                school.save(args.out)
    finally:
        school.close()
    school.save(args.out)


if __name__ == "__main__":
    main()

"""Where Cerebrates learn to look after themselves, while a frozen Overmind keeps running the hive.

    python -m overmind.nursery saves/v24_xl_gen1/awr.pt saves/v25_minds/brain.pt

The Overmind says where a Cerebrate should live. The Cerebrate's own mind decides, every 8 ticks, whether to stay or
crawl and which way. First it copies simple instincts: follow the order around obstacles, back away from soldiers.
Then it practises on many islands at once (PPO). Its grade is the food its own nest takes in minus its upkeep, how
well it follows orders, and, when it dies, how far the Overmind's forecast for the whole hive falls.

Orders are random here, so that a mind learns to follow any Overmind.
"""

import argparse
import math
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from . import brain as b
from . import offline, world as w
from .parallel import _worker_environment

FOOD = 10.0  # reward per unit of food
OBEY = 30.0  # ...per tile closer to where the Overmind wants it. At 8 it paid to ignore orders and keep grazing
IDLE = 5.0  # ...lost every thought while an order is still open
DEATH = 100.0  # ...per 100 biomass that the Overmind's forecast falls
SCALE = 0.02
GAMMA, LAMBDA = 0.99, 0.95
CLIP, ENTROPY, EPOCHS, BATCH = 0.2, 0.003, 3, 1024
LIFETIME = 8000  # ticks an island is played before it is replaced
DECAY = 0.995 ** b.THOUGHT_EVERY  # of the inflow ledger per thought


class Nursery(offline._RecordingHive):
    """Islands where Cerebrates get random orders and every decision is written down."""

    def __init__(self, checkpoint, seeds, map_size, device=None):
        super().__init__(checkpoint, mode="fresh", seeds=seeds, scatter=0.0, sample_lay=True, sample_kit=False,
                         map_size=map_size, device=device, use_starter_kits=True)
        self.crawl = True
        self.dice = np.random.default_rng(seeds[0])
        self.limits = [int(LIFETIME * (k + 1) / len(self.worlds)) for k in range(len(self.worlds))]
        self.seen = None

    def _order_places(self, pending, whole, regions):
        for wi, ni, here, *_ in pending:
            self.node_dest[wi, ni] = -1
            if ni > 0 and self.dice.random() < 0.6:
                size = b.REGION
                land = (self.worlds[wi].terrain == w.LAND).reshape(self.n_regions, size, self.n_regions, size).mean((1, 3)).ravel()
                places = np.flatnonzero((land > 0.5) & self._roomy_regions(wi, ni))
                self.node_dest[wi, ni] = self.dice.choice(places) if len(places) else -1

    def _choose_steps(self, logp, worth, inputs):
        step = self._sample(logp)
        nodes, land, body, brood = inputs
        self.seen = dict(nodes=nodes, land=land.half().cpu().numpy(), body=body.cpu().numpy(), brood=brood.cpu().numpy(),
                         step=step.cpu().numpy(), logp=logp.gather(1, step[:, None])[:, 0].cpu().numpy(), worth=worth.cpu().numpy(),
                         instinct=np.array([self._instinct(k, i) for k, i in nodes]))
        return step

    def _far(self, k, i):
        """Tiles left to the ordered region, 0 inside it or without an order."""
        s, dest, r = self.worlds[k], int(self.node_dest[k, i]), self.n_regions
        y, x = int(s.n_y[i]), int(s.n_x[i])
        if dest < 0 or dest == (y // b.REGION) * r + x // b.REGION:
            return 0.0
        return math.hypot((dest // r + 0.5) * b.REGION - y, (dest % r + 0.5) * b.REGION - x)

    def _instinct(self, k, i):
        """What a sensible Cerebrate would do: the example that newborn minds copy."""
        s, r = self.worlds[k], self.n_regions
        y, x = int(s.n_y[i]), int(s.n_x[i])
        goal = None
        soldiers = np.flatnonzero(s.c_kind == w.SOLDIER)
        if len(soldiers):
            dy, dx = y - s.c_y[soldiers].astype(float), x - s.c_x[soldiers].astype(float)
            near = np.hypot(dy, dx)
            j = near.argmin()
            close = np.maximum(abs(s.u_y.astype(int) - y), abs(s.u_x.astype(int) - x)) <= 6
            if near[j] <= 6 and (s.u_alive & close & (s.u_kind == w.FIGHTER)).sum() < 2:
                goal = dy[j], dx[j]
        if goal is None and self._far(k, i) > 0:
            dest = int(self.node_dest[k, i])
            goal = (dest // r + 0.5) * b.REGION - y, (dest % r + 0.5) * b.REGION - x
        if goal is None or not any(goal):
            return 0
        best, choice, size = 0.1, 0, s.terrain.shape[0]
        for step, (dy, dx) in enumerate(b.MIND_STEPS[1:], 1):
            open_way = all(0 <= y + dy * d < size and 0 <= x + dx * d < size and s.terrain[y + dy * d, x + dx * d] == w.LAND
                           for d in (1, 2, 3))
            score = (dy * goal[0] + dx * goal[1]) / math.hypot(dy, dx) / math.hypot(*goal)
            if open_way and score > best:
                best, choice = score, step
        return choice

    def live(self, thoughts):
        """Play on for some thoughts and return every decision with its advantage and return."""
        steps, values = [], []
        while self.since_thought < b.THOUGHT_EVERY:
            self.tick()
        for _ in range(thoughts + 1):
            for k, s in enumerate(self.worlds):
                if s.clock[w.DEFEATED] or s.clock[w.TICK] >= self.limits[k]:
                    self._reset_world(k)
                    self.limits[k] = LIFETIME
            self.seen = None
            self.tick()  # starts with a thought
            values.append(self.last_hive_value.cpu().numpy().copy())
            now = self.seen
            if now is not None:
                before = [(float(self.worlds[k].n_inflow[i]), self._far(k, i), int(self.worlds[k].n_brood[i]), self.worlds[k])
                          for k, i in now["nodes"]]
            for _ in range(b.THOUGHT_EVERY - 1):
                self.tick()
            if now is None:
                steps.append(None)
                continue
            reward, gain = np.zeros(len(before)), np.zeros(len(before))
            died, moved = np.zeros(len(before), bool), np.zeros(len(before), bool)
            for j, ((k, i), (inflow, far, brood, s)) in enumerate(zip(now["nodes"], before)):
                if not s.n_alive[i] or s.n_brood[i] != brood or s.clock[w.DEFEATED]:
                    died[j] = True
                    continue
                moved[j] = s.n_moving[i]
                upkeep = b.THOUGHT_EVERY * (w.CEREBRATE_MOVE_UPKEEP if moved[j] else w.OUTPOST_UPKEEP)
                reward[j] = FOOD * (max(0.0, float(s.n_inflow[i]) - inflow * DECAY) - upkeep) + OBEY * (far - self._far(k, i)) - IDLE * (far > 0)
                gain[j] = far - self._far(k, i)
            now.update(reward=reward, gain=gain, died=died, moved=moved, keys=[(k, i, x[2], id(x[3])) for (k, i), x in zip(now["nodes"], before)],
                       far=np.array([x[1] for x in before]))
            steps.append(now)
        return self._grade(steps, values)

    def _grade(self, steps, values):
        after = {}  # key -> (worth, advantage) of the following decision
        out = []
        for t in range(len(steps) - 1, -1, -1):
            now = steps[t]
            if now is None:
                after = {}
                continue
            later = {}
            advantage, use = np.zeros(len(now["keys"]), np.float32), np.zeros(len(now["keys"]), bool)
            for j, key in enumerate(now["keys"]):
                reward = float(now["reward"][j])
                if now["died"][j]:
                    if t + 2 < len(values):
                        fall = values[max(0, t - 4)][key[0]] - values[t + 2][key[0]]
                        reward -= DEATH * float(np.clip(fall, 0.5, 3.0))
                        advantage[j] = SCALE * reward - now["worth"][j]
                        use[j] = True
                elif key in after:
                    worth, following = after[key]
                    advantage[j] = SCALE * reward + GAMMA * worth - now["worth"][j] + GAMMA * LAMBDA * following
                    use[j] = True
                later[key] = float(now["worth"][j]), float(advantage[j]) if use[j] else 0.0
            after = later
            now["advantage"] = advantage
            if use.any():
                out.append({name: now[name][use] for name in ("land", "body", "brood", "step", "logp", "worth", "advantage",
                                                               "instinct", "reward", "gain", "died", "moved", "far")})
        return {name: np.concatenate([o[name] for o in out]) for name in out[0]} if out else None


def _nurse(pipe, hive_class, part, checkpoint, seeds, map_size, device):
    hive = hive_class(checkpoint, seeds, map_size, device)
    try:
        while (order := pipe.recv()) is not None:
            weights, thoughts = order
            getattr(hive.brain, part).load_state_dict(weights)
            pipe.send(hive.live(thoughts))
    finally:
        hive.pool.shutdown()


def turn(land, body, step, quarter, flip):
    """The same situation seen after a flip and quarter turns. No direction is special to a Cerebrate."""
    dy, dx = body[:, 0], body[:, 1]
    way = step - 1
    if flip:
        land, dx, way = land.flip(3), -dx, (8 - way) % 8
    for _ in range(quarter):
        dy, dx = -dx, dy
    land = torch.rot90(land, quarter, (2, 3))
    way = (way - 2 * quarter) % 8
    return land, torch.cat((dy[:, None], dx[:, None], body[:, 2:]), 1), torch.where(step == 0, 0, way + 1)


class School:
    """Worker processes with islands, and the learner."""

    hive_class, part = Nursery, "minds"  # who lives on the islands, and which nets of the brain learn

    def __init__(self, checkpoint, workers=4, islands=32, map_size=64, seed=50000, lr=5e-4, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.data = b.read_checkpoint(checkpoint, "cpu")
        self.brain = b.Brain(b.save_size(checkpoint)).to(self.device)
        self.brain.load_state_dict(self.data["brain"])
        self.students = getattr(self.brain, self.part)
        if self.part == "minds":
            self.brain.cold_start_minds()
        self.opt = torch.optim.Adam(self.students.parameters(), lr, eps=1e-5)
        context = get_context("spawn")
        self.pipes, self.nurses = [], []
        with _worker_environment(2):
            for i in range(workers):
                mine, theirs = context.Pipe()
                seeds = list(range(seed + 1000 * i, seed + 1000 * i + islands))
                nurse = context.Process(target=_nurse, args=(theirs, self.hive_class, self.part, checkpoint, seeds, map_size, str(self.device)), daemon=True)
                nurse.start()
                theirs.close()
                self.pipes.append(mine)
                self.nurses.append(nurse)

    def play(self, thoughts=32):
        """A round of life on all islands. Young hives have no Cerebrates yet, so they simply get more time."""
        while (lived := self._play(thoughts)) is None:
            pass
        return lived

    def _play(self, thoughts):
        weights = {k: v.detach().cpu() for k, v in self.students.state_dict().items()}
        for pipe in self.pipes:
            pipe.send((weights, thoughts))
        parts = [part for part in (pipe.recv() for pipe in self.pipes) if part is not None]
        if sum(len(p["step"]) for p in parts) < 32 * len(self.pipes):
            return None
        return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}

    def _batches(self, lived, epochs):
        t = {k: torch.from_numpy(v).to(self.device) for k, v in lived.items()}
        for _ in range(epochs):
            for rows in torch.randperm(len(t["step"]), device=self.device).split(BATCH):
                if len(rows) >= 32:
                    yield {k: v[rows] for k, v in t.items()}, int(torch.randint(4, ())), bool(torch.randint(2, ()))

    def copy_instincts(self, lived, epochs=4):
        """Imitate the example. Decisions to stay are common, so each kind of decision counts the same."""
        right, total = 0, 0
        for x, quarter, flip in self._batches(lived, epochs):
            land, body, target = turn(x["land"].float(), x["body"], x["instinct"], quarter, flip)
            logp, _ = self.brain.think_of_steps(land, body, x["brood"])
            going = target > 0
            weight = torch.where(going, 0.5 / going.float().mean().clamp_min(0.05), 0.5 / (~going).float().mean().clamp_min(0.05))
            self._learn(-(logp.gather(1, target[:, None])[:, 0] * weight).mean())
            right += int((logp.argmax(1) == target).sum())
            total += len(target)
        return right / max(1, total)

    def practise(self, lived):
        for x, quarter, flip in self._batches(lived, EPOCHS):
            land, body, step = turn(x["land"].float(), x["body"], x["step"], quarter, flip)
            logp, worth = self.brain.think_of_steps(land, body, x["brood"])
            new = logp.gather(1, step[:, None])[:, 0]
            advantage = x["advantage"]
            goal = x["worth"] + advantage
            advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-3)
            ratio = (new - x["logp"]).clamp(-5, 5).exp()
            policy = -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
            entropy = -(logp.exp() * logp).sum(1).mean()
            self._learn(policy + 0.5 * torch.nn.functional.smooth_l1_loss(worth, goal) - ENTROPY * entropy)

    def _learn(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.students.parameters(), 0.5)
        self.opt.step()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": b.SAVE_VERSION, "drone_policy": "kit", "crawl": self.part == "minds" or self.data["crawl"],
                "voice": self.part == "voices" or self.data["voice"], "map_size": self.data.get("map_size", 64),
                "brain": self.brain.state_dict(), "rounds": int(self.data.get("rounds", 0))}
        torch.save(data, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (OSError, ValueError):
                pass
        for nurse in self.nurses:
            nurse.join(20)
            if nurse.is_alive():
                nurse.terminate()


def report(lived):
    ordered = lived["far"] > 0
    return (f"{len(lived['step']):6d} decisions | grade {lived['reward'].mean():+6.2f} | deaths per 1000 {1000 * lived['died'].mean():4.1f} | "
            f"crawls {100 * lived['moved'][ordered].mean() if ordered.any() else 0:3.0f}% when sent "
            f"({lived['gain'][ordered].mean() if ordered.any() else 0:+.2f} tiles closer), "
            f"{100 * lived['moved'][~ordered].mean() if (~ordered).any() else 0:3.0f}% when told to stay")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--copy-rounds", type=int, default=15)
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--map-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--minds", type=Path, help="start from the Cerebrate minds of this checkpoint")
    args = p.parse_args()
    school = School(args.checkpoint, args.workers, map_size=args.map_size, seed=args.seed)
    if args.minds:
        minds = {k[6:]: v for k, v in b.read_checkpoint(args.minds, "cpu")["brain"].items() if k.startswith("minds.")}
        school.brain.minds.load_state_dict(minds)
    start = time.time()
    try:
        for n in range(1, args.copy_rounds + 1):
            lived = school.play()
            right = school.copy_instincts(lived)
            if n % 5 == 0:
                print(f"[{time.time() - start:5.0f}s] copy {n:3d} | {right * 100:.0f}% like the example | {report(lived)}", flush=True)
        if args.copy_rounds:
            school.save(args.out.with_name(args.out.stem + "_instincts.pt"))
        for n in range(1, args.rounds + 1):
            lived = school.play()
            school.practise(lived)
            if n % 10 == 0:
                print(f"[{time.time() - start:5.0f}s] practice {n:3d} | {report(lived)}", flush=True)
                school.save(args.out)
    finally:
        school.close()
    school.save(args.out)


if __name__ == "__main__":
    main()

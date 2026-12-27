"""Compare frozen checkpoints on the same fresh islands for one year."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from overmind import world as w
from overmind.brain import Hive, read_checkpoint, save_size


ISLANDS = (*range(1500, 1505), *range(2500, 2505))


@njit(cache=True)
def _count_exposure(alive, kind, strain, brood, owner, squad_ticks, designed_ticks):
    """Tally each living drone once, before deaths and hatches change the population."""
    feral = 0
    for i in range(len(alive)):
        if alive[i]:
            squad = kind[i] * w.STRAINS + strain[i]
            squad_ticks[squad] += 1
            if brood[i] != 0:
                designed_ticks[squad] += 1
            if owner[i] < 0:
                feral += 1
    return feral


def _step_island(seed, world, cache, actions, signals, reward, done):
    # Numba's RNG is thread-local. Give each island its own stream independent
    # of which thread happens to run it and how much randomness its peers use.
    w.seed_rng((seed * 1000003 + int(world.clock[w.TICK])) % 2**32)
    w.step_cached(world, cache, actions, signals, reward, done)


class Trial(Hive):
    def __init__(self, path, islands, seed, device=None):
        self.islands = tuple(islands)
        super().__init__(seed, device=device, size=save_size(path), islands=self.islands)
        data = read_checkpoint(path, "cpu")
        self.brain.load_state_dict(data["brain"])
        # Transfer learned forecasts even when the number of worlds changes.
        # The old maps, recurrent states and Seer history belong to training.
        if "seer" in data:
            self.seer.net.load_state_dict({
                key.removeprefix("net."): value for key, value in data["seer"].items()
                if key.startswith("net.")
            })
        self.set_learning(False)
        self.genomes = [[], []]
        self.squad_ticks = np.zeros((len(self.worlds), 2 * w.STRAINS), np.int64)
        self.designed_ticks = np.zeros_like(self.squad_ticks)
        self.feral_ticks = np.zeros(len(self.worlds), np.int64)
        self.egg_spend = np.zeros(len(self.islands))
        self.below_cost = np.zeros(len(self.islands))
        self.thought_count = 0
        torch.manual_seed(seed)  # model initialization consumes different amounts per size
        w.seed_rng(seed)

    def reveal_at_start(self):
        """Diagnostic control: initialize map memory once, then use normal visibility."""
        v = w.VIEW
        maps = self._survey()[:, :, v:-v, v:-v]
        self.all_known[:, :-1] = maps.float() * self.brain.scale + self.brain.shift
        self.all_known[:, -1] = 1

    def regional_saturation(self):
        # Skip the whole-hive token. Include unexplored regions in this measure.
        return (self.recall[:, 1:].abs() > 0.95).float().mean().item()

    def _step(self):
        for k, s in enumerate(self.worlds):
            self.feral_ticks[k] += _count_exposure(
                s.u_alive, s.u_kind, s.u_strain, s.u_brood, s.u_owner, self.squad_ticks[k], self.designed_ticks[k])
        list(self.pool.map(_step_island, self.islands, self.worlds, self.caches, self.all_actions,
                           self.all_signals, self.reward, self.done))

    def _lay(self, laying, seen):
        # lay_options_for checks the Overmind's actual designed genome costs per region.
        if self.overmind_on:
            costs = self._designed_costs(laying[4])
            self.below_cost += [s.store[0] < float(costs[k, w.WORKER].min()) for k, s in enumerate(self.worlds)]
        else:
            minimum = w.trait_egg_cost(w.WORKER, *([w.DEFAULT_TRAIT] * w.N_TRAITS))
            self.below_cost += [s.store[0] < minimum for s in self.worlds]
        self.thought_count += 1
        super()._lay(laying, seen)

    def _place(self, k, kind, ry, rx, seen, strain=0, traits=None):
        # Count the designs of eggs actually purchased, including partial clutches.
        counters = self.worlds[k].counters
        before = counters[w.LAID_WORKERS + kind]
        store = float(self.worlds[k].store[0])
        super()._place(k, kind, ry, rx, seen, strain, traits)
        self.egg_spend[k] += store - self.worlds[k].store[0]
        if kind != w.OUTPOST:
            self.genomes[kind].extend([traits] * (counters[w.LAID_WORKERS + kind] - before))


def evaluate(path, ticks=w.YEAR, islands=ISLANDS, seed=7, device=None, *, reveal=False):
    trial = Trial(path, islands, seed, device)
    population = np.zeros(len(trial.worlds))
    saturation_96 = None
    try:
        if reveal:
            trial.reveal_at_start()
        for tick in range(1, ticks + 1):
            trial.tick()
            population += [s.u_alive.sum() for s in trial.worlds]
            if tick == 96:
                saturation_96 = trial.regional_saturation()
    finally:
        trial.pool.shutdown()
    results = []
    for k, (island, s) in enumerate(zip(trial.islands, trial.worlds)):
        squads = {}
        for i, losses in enumerate(s.losses):
            label = f"{w.BROOD_NAMES[i // w.STRAINS]} {w.BROOD_LABELS[i % w.STRAINS]}"
            squads[label] = dict(drone_ticks=int(trial.squad_ticks[k, i]),
                                 designed_ticks=int(trial.designed_ticks[k, i]),
                                 starved=int(losses[0]), hunted=int(losses[1]), aged_out=int(losses[2]))
        results.append(dict(island=island, population=float(population[k] / ticks),
                            below_worker_cost=float(trial.below_cost[k] / trial.thought_count),
                            egg_spend=float(trial.egg_spend[k]), gathered=float(s.gathered.sum()),
                            meat=float(s.gathered[1]), delivered=float(s.delivered[0]),
                            feral_ticks=int(trial.feral_ticks[k]), squads=squads,
                            **dict(zip(w.COUNTER_NAMES, s.counters.tolist()))))
    # The last third of PyTorch's GRU recurrent weights drives the candidate state.
    candidate = trial.brain.overmind.recall.weight_hh_l0.detach().chunk(3)[2]
    return {
        "checkpoint": str(path), "size": trial.size, "ticks": ticks, "seed": seed,
        "reveal_at_start": reveal,
        "candidate_spectral_radius": torch.linalg.eigvals(candidate.cpu().double()).abs().max().item(),
        "regional_saturation_96": saturation_96,
        "regional_saturation_final": trial.regional_saturation(),
        "mean_population": float(population.mean() / ticks),
        "egg_traits": {name: np.mean(eggs, axis=0).tolist() if eggs else None
                       for name, eggs in zip(w.BROOD_NAMES, trial.genomes)},
        "egg_trait_std": {name: np.std(eggs, axis=0).tolist() if eggs else None
                          for name, eggs in zip(w.BROOD_NAMES, trial.genomes)},
        "islands": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--ticks", type=int, default=w.YEAR)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--islands", type=int, nargs="+", default=ISLANDS)
    parser.add_argument("--reveal-at-start", action="store_true",
                        help="Diagnostic only: give the hive a one-time map preview before tick 1")
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    for checkpoint in args.checkpoints:
        result = evaluate(checkpoint, args.ticks, args.islands, args.seed, reveal=args.reveal_at_start)
        print(json.dumps(result), flush=True)

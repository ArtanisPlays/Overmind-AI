"""Compare frozen checkpoints on the same fresh islands for one year."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from overmind import world as w
from overmind.brain import EPISODE_TICKS, KIT_BOUND, Hive, read_checkpoint, save_size, swarm_biomass
from overmind.parallel import WORKERS, run_jobs
from overmind.raids import FrontierRaids


ISLANDS = (*range(1500, 1505), *range(2500, 2505))
FORECAST_EVERY = 512  # ticks between two notes of what the Overmind expects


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


@njit(cache=True)
def _count_hits(events, kind, strain, hits):
    # Actors' slots stay reserved until the next tick, even if they died this step.
    # Column zero is a nonlethal hit. Other columns identify the killed species.
    for j in range(1, events[0, 0] + 1):
        if events[j, 0] == w.HIT and events[j, 1] > 0:
            i = events[j, 1] - 1
            hits[kind[i] * w.STRAINS + strain[i], events[j, 7]] += 1


def _island_rng_seed(run_seed: int, island_id: int, tick: int, stage: int) -> int:
    """Deterministic per-(run_seed, island, tick, stage) 32-bit seed independent of batch order."""
    x = (int(run_seed) * 0x9E3779B1 + int(island_id) * 1000003 + int(tick) * 2654435761 + int(stage) * 1597334677) & 0xFFFFFFFF
    x ^= (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= (x >> 15)
    return int(x)


def _step_island(run_seed, island_id, world, cache, actions, signals, reward, done):
    # Numba's RNG is thread-local. Give each island its own stream independent
    # of which thread happens to run it and how much randomness its peers use.
    if world.clock[w.STRICT_EPISODE] != 0 and world.clock[w.DEFEATED] != 0:
        reward[:] = 0
        done[:] = False
        return
    w.seed_rng(_island_rng_seed(run_seed, island_id, int(world.clock[w.TICK]), 1))
    w.step_cached(world, cache, actions, signals, reward, done)


class Trial(Hive):
    def __init__(self, path, islands, seed, device=None, map_size=None, episode_ticks=EPISODE_TICKS,
                 *, overmind_on=True, use_starter_kits=None, kit_scale=1.0, crawl=None, voice=None, wishes=None):
        self.fixed_wishes = wishes
        self.islands = tuple(islands)
        self.kit_scale = float(kit_scale)
        self._eval_seed = int(seed)
        self._lay_sample_stage = 0
        data = read_checkpoint(path, "cpu")
        if map_size is None:
            map_size = int(data.get("map_size", w.SIZE))
        super().__init__(seed, device=device, size=save_size(path), islands=self.islands,
                         map_size=map_size, episode_ticks=episode_ticks, use_starter_kits=use_starter_kits)
        self.brain.load_state_dict(data["brain"])
        self._adopt_drone_policy(data)
        if crawl is not None:
            self.crawl = bool(crawl)
        if voice is not None:
            self.voice = bool(voice)
        self.set_learning(False)
        self.overmind_on = bool(overmind_on)
        self.genomes = [[], []]
        self.squad_ticks = np.zeros((len(self.worlds), 2 * w.STRAINS), np.int64)
        self.designed_ticks = np.zeros_like(self.squad_ticks)
        self.feral_ticks = np.zeros(len(self.worlds), np.int64)
        self.egg_spend = np.zeros(len(self.islands))
        self.below_cost = np.zeros(len(self.islands))
        self.thought_counts = np.zeros(len(self.islands), np.int64)
        self.defeat_tick = [None] * len(self.islands)
        self.noted_at = [-FORECAST_EVERY] * len(self.islands)
        self.notes = [[] for _ in self.islands]  # (tick, biomass still expected, biomass so far)
        torch.manual_seed(seed)  # model initialization consumes different amounts per size
        w.seed_rng(seed)

    def _is_defeated(self, k: int) -> bool:
        s = self.worlds[k]
        return bool(s.clock[w.STRICT_EPISODE] != 0 and s.clock[w.DEFEATED] != 0)

    def _before_drone_act_world(self, wi: int):
        w.seed_rng(_island_rng_seed(self._eval_seed, self.islands[wi], int(self.worlds[wi].clock[w.TICK]), 2))

    def _sample(self, logp):
        """Per-island deterministic Gumbel-max sampling independent of island order or batch size."""
        stage = 10 + self._lay_sample_stage
        self._lay_sample_stage += 1
        n = logp.shape[0]
        if n == len(self.islands):
            gumbels = []
            for k in range(n):
                g = torch.Generator(device="cpu")
                g.manual_seed(_island_rng_seed(self._eval_seed, self.islands[k], int(self.worlds[k].clock[w.TICK]), stage))
                u = torch.empty(logp.shape[1:], dtype=torch.float32, device="cpu").uniform_(1e-6, 1.0 - 1e-6, generator=g)
                gumbels.append(-(-u.log()).log())
            noise = torch.stack(gumbels, dim=0).to(device=logp.device, dtype=logp.dtype)
            return (logp + noise).argmax(-1)
        return super()._sample(logp)

    def _set_wishes(self, pending, *args):
        super()._set_wishes(pending, *args)
        if self.fixed_wishes is not None:
            for wi, ni, *_ in pending:
                self.node_wishes[wi, ni] = self.fixed_wishes

    def _review_node_kits(self, n, whole, thought_tok, worth, reg_worth):
        super()._review_node_kits(n, whole, thought_tok, worth, reg_worth)
        self._note_forecasts(worth[:n])
        if self.kit_scale != 1.0:
            self.node_kit_exec[:n] = KIT_BOUND * np.tanh(self.node_kit_raw[:n] * self.kit_scale)

    def _note_forecasts(self, worth):
        """Write down now and then how much biomass the Overmind still expects, to compare it with what really comes."""
        worth = worth.detach().float().cpu().numpy()
        for k, s in enumerate(self.worlds[:len(worth)]):
            tick = int(s.clock[w.TICK])
            if tick - self.noted_at[k] >= FORECAST_EVERY and not self._is_defeated(k):
                self.noted_at[k] = tick
                self.notes[k].append((tick, 100.0 * float(worth[k]), float(s.total_acquired[0])))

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
            if self._is_defeated(k):
                continue
            self.feral_ticks[k] += _count_exposure(
                s.u_alive, s.u_kind, s.u_strain, s.u_brood, s.u_owner, self.squad_ticks[k], self.designed_ticks[k])
        run_seeds = [self._eval_seed] * len(self.islands)
        list(self.pool.map(_step_island, run_seeds, self.islands, self.worlds, self.caches, self.all_actions,
                           self.all_signals, self.reward, self.done))
        for k, s in enumerate(self.worlds):
            if self.defeat_tick[k] is None and self._is_defeated(k):
                self.defeat_tick[k] = int(s.clock[w.TICK])

    def _lay(self, laying, seen):
        self._lay_sample_stage = 0
        # lay_options_for checks the Overmind's actual designed genome costs per region.
        live = np.array([not self._is_defeated(k) for k in range(len(self.worlds))], dtype=bool)
        if self.overmind_on:
            costs = self._designed_costs(laying[4])
            below = np.array([s.store[0] < float(costs[k, w.WORKER].min()) for k, s in enumerate(self.worlds)])
        else:
            minimum = w.trait_egg_cost(w.WORKER, *([w.DEFAULT_TRAIT] * w.N_TRAITS))
            below = np.array([s.store[0] < minimum for s in self.worlds])
        self.below_cost += below & live
        self.thought_counts += live.astype(np.int64)
        super()._lay(laying, seen)

    def _place(self, k, kind, ry, rx, seen, strain=0, traits=None, morph=-1):
        if self._is_defeated(k):
            return 0
        w.seed_rng(_island_rng_seed(self._eval_seed, self.islands[k], int(self.worlds[k].clock[w.TICK]), 3))
        # Count the designs of eggs actually purchased, including partial clutches.
        counters = self.worlds[k].counters
        before = counters[w.LAID_WORKERS + kind]
        store = float(self.worlds[k].store[0])
        laid = super()._place(k, kind, ry, rx, seen, strain, traits, morph=morph)
        self.egg_spend[k] += store - self.worlds[k].store[0]
        if kind != w.OUTPOST and traits is not None:
            self.genomes[kind].extend([traits] * (counters[w.LAID_WORKERS + kind] - before))
        return laid


def _run_trial(path, ticks=EPISODE_TICKS, islands=ISLANDS, seed=7, device=None, *,
               reveal=False, map_size=None, episode_ticks=EPISODE_TICKS, muted=False,
               use_starter_kits=None, frontier_raids=False, kit_scale=1.0, crawl=None, voice=None, wishes=None):
    """Live through some islands together and return what _summarise needs."""
    trial = Trial(path, islands, seed, device, map_size=map_size, episode_ticks=episode_ticks,
                  overmind_on=not muted, use_starter_kits=use_starter_kits, kit_scale=kit_scale, crawl=crawl, voice=voice, wishes=wishes)
    population = np.zeros(len(trial.worlds))
    lived_ticks = np.zeros(len(trial.worlds), dtype=np.int64)
    raids = FrontierRaids(trial.worlds) if frontier_raids else None
    hits = np.zeros((*trial.squad_ticks.shape, len(w.CRITTER_NAMES)), np.int64)
    saturation_96 = None
    try:
        if reveal:
            trial.reveal_at_start()
        for tick in range(1, ticks + 1):
            if all(trial._is_defeated(k) for k in range(len(trial.worlds))):
                break
            if raids is not None:
                raids.before_tick(trial.worlds)
            trial.tick()
            for k, s in enumerate(trial.worlds):
                if trial.defeat_tick[k] is None or tick <= trial.defeat_tick[k]:
                    population[k] += float(s.u_alive.sum())
                    lived_ticks[k] += 1
                    _count_hits(s.events, s.u_kind, s.u_strain, hits[k])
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
                                 hits=int(hits[k, i].sum()), kills=int(hits[k, i, 1:].sum()),
                                 soldier_kills=int(hits[k, i, w.SOLDIER]),
                                 designed_ticks=int(trial.designed_ticks[k, i]),
                                 starved=int(losses[0]), hunted=int(losses[1]), aged_out=int(losses[2]))
        results.append(dict(island=island, population=float(population[k] / ticks),
                            population_while_alive=float(population[k] / max(1, int(lived_ticks[k]))),
                            lived_ticks=int(lived_ticks[k]),
                            defeat_tick=trial.defeat_tick[k],
                             core_destroyed=bool(not s.n_alive[0] or s.n_hp[0] <= 0),
                             frontier_raids_launched=raids.launched[k] if raids is not None else 0,
                            acquired_biomass=float(s.total_acquired[0]),
                            net_biomass=float(swarm_biomass(s) * 100.0),
                            defeated=bool(s.clock[w.DEFEATED] != 0),
                            below_worker_cost=float(trial.below_cost[k] / max(1, int(trial.thought_counts[k]))),
                            egg_spend=float(trial.egg_spend[k]), gathered=float(s.gathered.sum()),
                            meat=float(s.gathered[1]), delivered=float(s.delivered[0]),
                            feral_ticks=int(trial.feral_ticks[k]), squads=squads, forecasts=trial.notes[k],
                            **dict(zip(w.COUNTER_NAMES, s.counters.tolist()))))
    # The last third of PyTorch's GRU recurrent weights drives the candidate state.
    candidate = trial.brain.overmind.recall.weight_hh_l0.detach().chunk(3)[2]
    about = {
        "checkpoint": str(path), "size": trial.size, "map_size": trial.map_size,
        "episode_ticks": trial.episode_ticks, "ticks": ticks, "seed": seed,
        "frontier_raids": frontier_raids, "kit_scale": trial.kit_scale, "crawl": trial.crawl, "voice": trial.voice, "wishes": wishes,
        "muted": bool(muted), "reveal_at_start": reveal, "drone_policy": trial.drone_policy,
        "candidate_spectral_radius": torch.linalg.eigvals(candidate.cpu().double()).abs().max().item(),
    }
    return dict(about=about, islands=results, genomes=trial.genomes,
                saturation_96=saturation_96, saturation_final=trial.regional_saturation())


def judge_forecasts(islands, episode_ticks=EPISODE_TICKS):
    """How much of what still came the Overmind foresaw, on games it never saw. 0 is no better than one fixed guess.

    `year_only` is the same for someone who knows only the year and what usually comes from then on.
    """
    notes = [(tick, expected, row["acquired_biomass"] - so_far) for row in islands for tick, expected, so_far in row.get("forecasts", ())]
    if len(notes) < 2:
        return None
    tick, expected, real = np.array(notes).T
    if real.var() < 1e-9:
        return None
    year = np.minimum(tick * 5 // max(1, episode_ticks), 4).astype(int)
    usual = np.array([real[year == y].mean() if (year == y).any() else 0.0 for y in range(5)])
    return dict(explained=float(1 - ((real - expected) ** 2).mean() / real.var()),
                year_only=float(1 - ((real - usual[year]) ** 2).mean() / real.var()),
                expected=[float(expected[year == y].mean()) if (year == y).any() else None for y in range(5)],
                real=[float(real[year == y].mean()) if (year == y).any() else None for y in range(5)])


def _summarise(parts):
    """Combine the islands of one evaluation, however many processes shared them."""
    results = [row for part in parts for row in part["islands"]]
    genomes = [[egg for part in parts for egg in part["genomes"][kind]] for kind in range(2)]
    acqs = [r["acquired_biomass"] for r in results]

    def saturation(key):
        known = [part for part in parts if part[key] is not None]
        weights = [len(part["islands"]) for part in known]
        return float(np.average([part[key] for part in known], weights=weights)) if known else None

    return {
        **parts[0]["about"],
        "regional_saturation_96": saturation("saturation_96"),
        "regional_saturation_final": saturation("saturation_final"),
        "mean_population": float(np.mean([r["population"] for r in results])),
        "mean_acquired_biomass": float(np.mean(acqs)),
        "median_acquired_biomass": float(np.median(acqs)),
        "std_acquired_biomass": float(np.std(acqs)),
        "mean_net_biomass": float(np.mean([r["net_biomass"] for r in results])),
        "forecast": judge_forecasts(results, parts[0]["about"]["episode_ticks"]),
        "defeat_rate": float(np.mean([r["defeated"] for r in results])),
        "egg_traits": {name: np.mean(eggs, axis=0).tolist() if eggs else None
                       for name, eggs in zip(w.BROOD_NAMES, genomes)},
        "egg_trait_std": {name: np.std(eggs, axis=0).tolist() if eggs else None
                          for name, eggs in zip(w.BROOD_NAMES, genomes)},
        "islands": results,
    }


def evaluate_many(jobs, workers=WORKERS, islands_per_job=32):
    """Run several evaluations at once. Each job holds the arguments of `evaluate`; results keep their order.

    Big evaluations are cut into pieces of `islands_per_job` islands. Every island has its own random streams, but
    GPU rounding depends on the batch size, so only compare results that were cut the same way.
    """
    pieces, owners = [], []
    for j, job in enumerate(jobs):
        islands = list(job.get("islands", ISLANDS))
        for i in range(0, len(islands), islands_per_job):
            pieces.append({**job, "islands": islands[i:i + islands_per_job]})
            owners.append(j)
    parts = run_jobs(_run_trial, pieces, workers)
    return [_summarise([part for part, owner in zip(parts, owners) if owner == j]) for j in range(len(jobs))]


def evaluate(path, ticks=EPISODE_TICKS, islands=ISLANDS, seed=7, device=None, **options):
    """Run one evaluation in this process. The options are those of `_run_trial`.

    Drones follow the checkpoint's saved drone policy unless use_starter_kits forces kits (True) or templates (False).
    kit_scale multiplies the raw Starter-Kits, so 0 shows how the drones do without them.
    crawl=False keeps Cerebrates where they hatched, and voice=False keeps them silent, whatever the checkpoint learned.
    wishes gives every Cerebrate the same six reward weights instead of those the Overmind chooses.
    """
    return _summarise([_run_trial(path, ticks, islands, seed, device, **options)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--ticks", type=int, default=EPISODE_TICKS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--islands", type=int, nargs="+", default=ISLANDS)
    parser.add_argument("--map-size", type=int, default=None, choices=(64, 96, 128, 160, 192, 256))
    parser.add_argument("--episode-ticks", type=int, default=EPISODE_TICKS)
    parser.add_argument("--frontier-raids", action="store_true",
                        help="Let one funded human camp attack the Core per year after year one, even in peacetime")
    parser.add_argument("--muted", action="store_true",
                        help="Control baseline: mute the Overmind (instinctive worker laying only)")
    parser.add_argument("--reveal-at-start", action="store_true",
                        help="Diagnostic only: give the hive a one-time map preview before tick 1")
    parser.add_argument("--drone-policy", choices=("auto", "kit", "legacy"), default="auto",
                        help="Drones to run: the checkpoint's own (auto), Starter-Kits, or per-morph template nets")
    parser.add_argument("--workers", type=int, default=1,
                        help=f"Share the work between this many processes (try {WORKERS})")
    args = parser.parse_args()
    use_starter_kits = {"auto": None, "kit": True, "legacy": False}[args.drone_policy]
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    options = dict(ticks=args.ticks, islands=args.islands, seed=args.seed,
                   reveal=args.reveal_at_start, map_size=args.map_size,
                   episode_ticks=args.episode_ticks, muted=args.muted,
                   use_starter_kits=use_starter_kits, frontier_raids=args.frontier_raids)
    if args.workers == 1:
        for checkpoint in args.checkpoints:
            print(json.dumps(evaluate(checkpoint, **options)), flush=True)
    else:
        for result in evaluate_many([dict(path=checkpoint, **options) for checkpoint in args.checkpoints], args.workers):
            print(json.dumps(result), flush=True)

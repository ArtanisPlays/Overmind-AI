import numpy as np
import torch

from evaluate import Trial, _count_hits, evaluate
from overmind import world as w
from overmind.brain import Hive
from overmind.raids import FrontierRaids


def test_frontier_raids_use_existing_camps_and_respect_world_cooldown():
    s = w.new_world(10, map_size=64)
    worlds = [s]
    raids = FrontierRaids(worlds)
    camps = s.colonies[:2]
    camps[:, w.C_ALIVE] = 1
    camps[:, w.C_STORE] = w.COLONY_CRUSADE_COST
    s.c_kind[:2] = w.SOLDIER
    s.c_home[:2] = [0, 1]
    s.clock[w.TICK] = w.YEAR - 40
    raids.before_tick(worlds)
    assert raids.launched == [0]
    s.clock[w.TICK] = w.YEAR
    camps[0, w.C_ALARM] = 1
    raids.before_tick(worlds)
    assert raids.launched == [1]
    assert camps[:, w.C_RAID].tolist() == [0, w.COLONY_CRUSADE_TICKS]
    assert camps[:, w.C_STORE].tolist() == [w.COLONY_CRUSADE_COST, 0]
    assert not (s.c_kind == w.TANK).any() and s.counters[w.CAMPS_SACKED] == 0
    camps[0, w.C_ALARM] = 0
    s.clock[w.TICK] = 2 * w.YEAR - 40
    raids.before_tick(worlds)
    assert raids.launched == [1]
    s.clock[w.TICK] = 2 * w.YEAR
    raids.before_tick(worlds)
    assert raids.launched == [2]


def test_frontier_raids_skip_ineligible_worlds():
    worlds = [w.new_world(i, map_size=64) for i in range(6)]
    for s in worlds:
        s.clock[w.TICK] = w.YEAR
        s.colonies[0, w.C_ALIVE] = 1
        s.colonies[0, w.C_STORE] = w.COLONY_CRUSADE_COST
        s.c_kind[0], s.c_home[0] = w.SOLDIER, 0
    worlds[0].clock[w.DEFEATED] = 1
    worlds[1].counters[w.CAMPS_SACKED] = 1
    worlds[2].colonies[0, w.C_RAID] = -1
    worlds[3].colonies[0, w.C_STORE] -= 0.1
    worlds[4].c_home[0] = 1
    raids = FrontierRaids(worlds)
    raids.before_tick(worlds)
    assert raids.launched == [0, 0, 0, 0, 0, 1]


def test_hits_are_attributed_to_attacking_caste_and_brood():
    events = np.zeros((5, 8), np.int64)
    events[0, 0] = 4
    events[1:, 0] = [w.HIT, w.HIT, w.HIT, w.BITE_DRONE]
    events[1:, 1] = [1, 2, 2, -1]
    events[1:, 7] = [w.GRAZER, 0, w.SOLDIER, 1]
    hits = np.zeros((2 * w.STRAINS, len(w.CRITTER_NAMES)), np.int64)
    _count_hits(events, np.array([w.WORKER, w.FIGHTER]), np.array([0, 2]), hits)
    assert hits[0, w.GRAZER] == 1
    assert hits[w.STRAINS + 2, 0] == hits[w.STRAINS + 2, w.SOLDIER] == 1
    assert hits.sum() == 3


def test_trial_retains_forecaster_without_copying_worlds(tmp_path):
    source = Hive(15, dreams=1)
    source.tick()
    with torch.no_grad():
        source.brain.overmind.forecast_head.bias.fill_(2.5)
    path = tmp_path / "source.pt"
    source.save(path)
    trial = Trial(path, [100, 101, 102], seed=5)
    assert not trial.learning
    assert trial.world is trial.worlds[0]
    assert all(not s.drill[0] and not s.clock[w.TICK] for s in trial.worlds)
    assert not trial.recall.any()
    assert torch.equal(trial.brain.overmind.forecast_head.bias, source.brain.overmind.forecast_head.bias)
    assert not trial.all_known.any()
    trial.reveal_at_start()
    assert (trial.all_known[:, -1] == 1).all()
    assert not trial.recall.any()
    trial.tick()
    assert (trial.all_known[:, -1] < 1).any()  # unseen tiles age immediately
    trial.pool.shutdown()
    result = evaluate(path, ticks=9, islands=[100, 101], seed=5)
    assert [row["island"] for row in result["islands"]] == [100, 101]
    assert result["size"] == "standard"
    assert not result["frontier_raids"]
    assert all(row["frontier_raids_launched"] == 0 for row in result["islands"])
    assert not result["reveal_at_start"]
    assert result["regional_saturation_96"] is None
    assert 0 <= result["regional_saturation_final"] <= 1
    assert result["candidate_spectral_radius"] > 0
    assert result["mean_population"] > 0
    for row in result["islands"]:
        assert 0 <= row["below_worker_cost"] <= 1
        assert row["egg_spend"] >= 0
        assert 0 <= row["delivered"] <= row["gathered"] + 1e-5
        assert sum(q["drone_ticks"] for q in row["squads"].values()) == w.START_DRONES * 9
        assert sum(q["designed_ticks"] for q in row["squads"].values()) == 0
        assert sum(q["aged_out"] for q in row["squads"].values()) == row["old age"]
    control = evaluate(path, ticks=96, islands=[100], seed=5, reveal=True)
    assert control["reveal_at_start"]
    assert control["regional_saturation_96"] == control["regional_saturation_final"]


def test_forecasts_are_compared_with_what_really_came():
    from evaluate import judge_forecasts
    rows = [dict(acquired_biomass=total, forecasts=[(tick, total * (1 - tick / 20000), total * tick / 20000) for tick in range(0, 20000, 512)])
            for total in (500.0, 2000.0, 4000.0)]
    perfect = judge_forecasts(rows)
    assert abs(perfect["explained"] - 1.0) < 1e-9 and 0.0 < perfect["year_only"] < 0.9
    assert perfect["real"][0] > perfect["real"][4] > 0.0
    fixed = [dict(row, forecasts=[(tick, 1000.0, so_far) for tick, _, so_far in row["forecasts"]]) for row in rows]
    assert judge_forecasts(fixed)["explained"] < 0.05
    assert judge_forecasts([dict(acquired_biomass=1.0)]) is None

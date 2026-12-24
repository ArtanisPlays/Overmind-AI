import numpy as np
import pytest
import torch

from overmind import brain as b
from overmind import world as w
from overmind.brain import Hive


def check_bodies(s):
    """Every living thing stands on its own land tile, and nothing else is marked."""
    for i in np.flatnonzero(s.u_alive):
        assert s.occ[s.u_y[i], s.u_x[i]] == i + 1
        assert s.terrain[s.u_y[i], s.u_x[i]] == w.LAND
    for i in np.flatnonzero(s.c_kind):
        assert s.occ[s.c_y[i], s.c_x[i]] == -(i + 1)
    assert (s.occ > 0).sum() == s.u_alive.sum()
    assert (s.occ < 0).sum() == (s.c_kind > 0).sum()


@pytest.fixture
def hive():
    return Hive(3)


def test_world_stays_consistent_under_chaos():
    s, rng = w.new_world(4), np.random.default_rng(4)
    reward, done = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w.immigrate(s, w.STALKER, 20)
    for t in range(3000):
        if t % 50 == 0:
            y, x = rng.integers(0, w.SIZE, 2)
            w.paint(s, int(y), int(x), 2, int(rng.integers(4)))
        before = s.u_alive.copy()
        actions, signals = rng.integers(0, w.N_ACTIONS, w.MAX_UNITS), rng.integers(0, w.N_SIGNALS, w.MAX_UNITS)
        w.step(s, actions, signals, reward, done)
        assert not (done & ~before).any()
        assert not (done & s.u_alive).any()
        assert np.isfinite(reward).all()
    check_bodies(s)
    assert s.food.min() >= 0


def test_hive_never_goes_extinct(hive):
    """Total annihilation: the next ticks run with zero drones, then spores regrow the hive."""
    hive.tick()
    hive.smite(w.SIZE // 2, w.SIZE // 2, w.SIZE)
    assert hive.world.u_alive.sum() == 0
    for _ in range(80):
        hive.tick()
    assert hive.world.u_alive.sum() > w.SPORE_FLOOR // 2


def test_overmind_is_neutral_at_birth(hive):
    windows = torch.randint(0, 255, (8, w.N_CHANNELS, 11, 11), dtype=torch.uint8, device=hive.device)
    stats = torch.rand(8, w.N_STATS, device=hive.device)
    quiet = hive.brain(windows, stats, torch.zeros(8, b.MESSAGES, device=hive.device))
    loud = hive.brain(windows, stats, torch.cat((torch.ones(8, b.MOODS, device=hive.device),
                                               torch.zeros(8, w.N_ACTIONS, device=hive.device)), 1))
    for q, l in zip(quiet, loud):
        assert torch.equal(q, l)
    assert torch.count_nonzero(hive.brain.overmind(hive.view)[:, b.MOODS:]) == 0


@pytest.mark.parametrize("overmind_on", [True, False])
def test_learner_remembers_exactly_what_drones_saw(hive, monkeypatch, overmind_on):
    """Replaying a rollout with an unchanged brain must give back the same probabilities."""
    torch.nn.init.normal_(hive.brain.film.weight, std=0.1)  # make moods matter
    torch.nn.init.normal_(hive.brain.overmind.direct.weight, std=0.1)
    torch.nn.init.normal_(hive.brain.overmind.appeal.weight, std=0.1)
    hive.set_overmind(overmind_on)
    monkeypatch.setattr(hive, "_learn_one", lambda: hive.lessons.clear())
    while hive.rounds == 0:
        hive.tick()
    with torch.no_grad():
        t = hive.sample_t
        stats, pos, choice, old_logp, _, _ = hive.sample
        moods = b.mood_at(hive._voice(hive.brain.overmind(hive.studying.views)), t // b.THOUGHT_EVERY, pos)
        act, sig, _ = hive.brain(hive._windows(hive.studying.maps, pos, t), stats, moods)
        logp = act.gather(1, choice[:, :1])[:, 0] + sig.gather(1, choice[:, 1:])[:, 0]
    assert len(t) > 1000
    assert (logp - old_logp).abs().max() < 1e-3


def test_smite_ends_the_story(hive):
    hive.tick()
    s = hive.world
    i = np.flatnonzero(s.u_alive)[0]
    hive.smite(int(s.u_y[i]), int(s.u_x[i]), 1)
    assert not s.u_alive[i] and hive.recording.done[hive.t - 1, i]
    check_bodies(s)


def test_save_and_load(hive, tmp_path):
    w.set_challenge(hive.world, w.TEMPEST)
    for _ in range(150):
        hive.tick()
    hive.save(tmp_path / "x.pt")
    other = Hive(99)
    other.load(tmp_path / "x.pt")
    assert np.array_equal(other.world.food, hive.world.food)
    assert other.world.clock[w.TICK] == 150
    assert other.world.challenge[0] == w.TEMPEST
    for p, q in zip(other.brain.parameters(), hive.brain.parameters()):
        assert torch.equal(p, q)
    for _ in range(70):
        other.tick()
    check_bodies(other.world)


def test_weather_changes_food_and_energy_and_can_be_disabled():
    s = w.new_world(4)
    s.clock[w.TICK] = 2000
    w.set_challenge(s, w.TEMPEST)
    y = 64
    wet = int(np.argmax(s.weather[0, y]))
    assert s.weather[1, y, wet] == 1
    s.terrain[y, :] = w.LAND
    s.food[y, :] = 0.3
    s.fertility[y, :] = 1
    w._land_lives(s)
    assert s.food[y, wet] > s.food[y, 0]
    s.u_y[0], s.u_x[0] = y, wet
    reward = np.zeros(w.MAX_UNITS, np.float32)
    initial = s.u_energy[0]
    w._unit_act(s, 0, w.ATTACK, 0, reward)
    assert initial - s.u_energy[0] == pytest.approx(w.UNIT_UPKEEP + w.ATTACK_COST + w.STORM_COST, abs=1e-6)
    s.clock[w.TICK] += 1000
    w.update_weather(s)
    assert s.weather[0, y, wet] == 0
    w.set_challenge(s, w.CLASSIC)
    assert not s.weather.any()


def test_weather_reports_and_impact_use_only_live_inputs(hive):
    s = hive.world
    s.clock[w.TICK] = 2000
    w.set_challenge(s, w.TEMPEST)
    s.u_alive[:] = False
    s.occ[:] = 0
    s.terrain[64, 64] = w.LAND
    assert w.seed_drone(s, 64, 64)
    hive.tick()
    assert hive.view[0, -1, 8, 8] > 0
    assert hive.view[0, -1, 8, 1] == 0  # storm present, nobody there
    hive.moods[:, b.MOODS + w.LEFT] = 1
    ids, live, quiet = hive.compare_actions()
    assert len(ids) and (live[:, w.LEFT] > quiet[:, w.LEFT]).all()
    hive.set_overmind(False)
    _, live, quiet = hive.compare_actions()
    assert np.allclose(live, quiet) and s.clock[w.TICK] == 2001


def test_original_save_keeps_film_and_adam_moments(hive, tmp_path):
    hive.tick()
    hive.brain.film.weight.grad = torch.ones_like(hive.brain.film.weight)
    hive.optimizer.step()
    path = tmp_path / "original.pt"
    hive.save(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("weather", "challenge"):
        del data["world"][key]
    for key in list(data["brain"]):
        if key.startswith(("overmind.project.", "overmind.strategy.", "overmind.direct.", "overmind.appeal.")):
            del data["brain"][key]
    opt = data["optimizer"]
    opt["param_groups"][0]["params"] = list(range(len(data["brain"])))
    opt["state"] = {len(data["brain"]) - 1: next(iter(opt["state"].values()))}
    torch.save(data, path)
    new = Hive(5)
    assert new.load(path)
    for k, v in data["brain"].items():
        assert torch.equal(new.brain.state_dict()[k].cpu(), v)
    assert torch.equal(new.optimizer.state[new.brain.film.weight]["exp_avg"],
                       hive.optimizer.state[hive.brain.film.weight]["exp_avg"])
    new.tick()
    assert not new.moods[:, b.MOODS:].any()

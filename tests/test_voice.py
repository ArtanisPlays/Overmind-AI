import numpy as np
import pytest
import torch

import evaluate as ev
from overmind import brain as b
from overmind import choir
from overmind import offline as off
from overmind import world as w

from test_crawling import hive, settle  # noqa: F401

FULL = b.VOICE_VIEW


def always(hive, workers, fighters):
    """Make every Cerebrate choose the same calls."""
    hive._choose_calls = lambda logp, worth, inputs: torch.tensor([[workers, fighters]] * len(logp))


def test_calls_reach_only_the_drones_of_that_cerebrate(hive):
    s = hive.world
    y, x = settle(s)
    hive.voice = True
    middle = FULL // 2
    always(hive, middle * FULL + middle + 2, b.VOICE_QUIET)  # workers two cells east, fighters nothing
    hive._speak(1)
    goal = hive.node_goal[0, 1]
    assert goal[0].tolist() == [y // 4 * 4 + 1.5, x // 4 * 4 + 8 + 1.5] and (goal[1] == -1).all()
    assert (np.delete(hive.node_goal[0], 1, 0) == -1).all()
    n = 4  # a worker and a fighter of the Cerebrate, a full worker, a worker of the Core
    st = np.zeros((1, n, w.N_STATS), np.float32)
    st[0, :, w.OWNER], st[0, :, w.CEREB_AURA] = (1, 1, 1, 0), 1
    st[0, 1, w.KIND], st[0, 2, w.LOAD] = 1, 1
    ys, xs = np.full(n, y), np.full(n, x)
    went = np.zeros(n)
    act, sig = np.zeros((1, n), np.int64), np.zeros((1, n), np.int64)
    kits = np.zeros((1, w.MAX_NODES, b.KIT_DIM), np.float32)
    w.seed_rng(1)
    for _ in range(400):
        b._drone_act_kit_cpu(0, np.ones(n, bool), ys, xs, st, kits, hive.node_rally, hive.node_has_rally, hive.node_goal, act, sig)
        went += act[0] == w.RIGHT
    assert went[0] > 280 and (went[1:] < 200).all()


def test_calls_last_a_while_and_end_with_the_cerebrate(hive):
    s = hive.world
    settle(s)
    always(hive, 0, 0)
    hive._speak(1)
    assert (hive.node_goal == -1).all()  # brains without a voice stay silent
    hive.voice = True
    hive._speak(1)
    first = hive.node_goal.copy()
    assert (first[0, 1] != -1).all()
    always(hive, 5, 5)
    for _ in range(b.VOICE_EVERY - 1):
        hive._speak(1)
        assert np.array_equal(hive.node_goal, first)
    hive._speak(1)
    assert not np.array_equal(hive.node_goal, first)
    s.n_alive[1] = False
    hive._speak(1)
    assert (hive.node_goal == -1).all()


def test_newborn_voices_are_half_silent_and_never_call_into_water():
    voice = b.CerebrateVoice()
    land = torch.rand(3, len(b.MIND_CHANNELS), FULL, FULL) * 0.5
    land[:, 0] = 0
    logp, worth = voice(land, torch.randn(3, b.MIND_SCALARS + b.KIT_DIM))
    assert torch.allclose(logp[..., b.VOICE_QUIET].exp(), torch.full((3, 2), 0.5), atol=1e-4) and not worth.any()
    land[:, 0, 3] = 1
    logp, _ = voice(land, torch.randn(3, b.MIND_SCALARS + b.KIT_DIM))
    assert (logp[:, :, 3 * FULL:4 * FULL] < -1e8).all() and torch.allclose(logp.exp().sum(2), torch.ones(3, 2))


def test_turning_a_situation_turns_its_calls_alike():
    call = torch.tensor([[0, 5], [80, b.VOICE_QUIET], [100, 168]])
    land = torch.zeros(3, 2, FULL, FULL)
    for i, spots in enumerate(call):
        for c, spot in enumerate(spots.tolist()):
            if spot != b.VOICE_QUIET:
                land[i, c, spot // FULL, spot % FULL] = 1
    for quarter in range(4):
        for flip in (False, True):
            land2, _, call2 = choir.turn(land, torch.zeros(3, b.MIND_SCALARS), call, quarter, flip)
            assert call2[1, 1] == b.VOICE_QUIET
            for i, c in ((0, 0), (0, 1), (1, 0), (2, 0), (2, 1)):
                assert land2[i, c].flatten()[call2[i, c]] == 1


def test_choir_grades_only_with_food_and_a_death_ends_the_income(tmp_path, hive):
    path = tmp_path / "brain.pt"
    hive.save_brain(path)
    nest = choir.Choir(path, [1, 2], 64, "cpu")
    try:
        nest.tick()
        for s in nest.worlds:
            settle(s)
        lived = nest.live(3 * b.VOICE_EVERY)
        assert lived["step"].shape[1] == 2 and len({len(v) for v in lived.values()}) == 1
        assert np.isfinite(lived["advantage"]).all() and (lived["reward"] >= 0).all()
    finally:
        nest.pool.shutdown()
    blank = {k: np.zeros(1) for k in ("land", "body", "brood", "step", "habit")}
    step = dict(**blank, keys=[(0, 1, 7, 0)], worth=np.array([2.0]), reward=np.array([1.0]), died=np.array([False]))
    lives = choir.Choir._grade([step, step])
    dies = choir.Choir._grade([{**step, "died": np.array([True])}])
    assert len(lives["advantage"]) == 1  # the last call has no outcome yet
    assert lives["advantage"][0] == pytest.approx(1 + 0.99 * 2 - 2) and dies["advantage"][0] == pytest.approx(1 - 2)


def test_voice_is_saved_and_older_brains_stay_silent(tmp_path, hive):
    path = tmp_path / "brain.pt"
    hive.voice = True
    hive.save_brain(path)
    assert b.read_checkpoint(path, "cpu")["voice"] is True
    data = torch.load(path, weights_only=True)
    data["version"] = 25
    del data["voice"]
    data["brain"] = {k: v for k, v in data["brain"].items() if not k.startswith("voices.")}
    torch.save(data, path)
    hive.load(path, weights_only=True)
    assert hive.voice is False
    assert ev.evaluate(path, ticks=16, islands=[5], device="cpu", map_size=64, voice=True)["voice"] is True


def test_recordings_are_packed_without_loss(tmp_path):
    data = {"version": 26, "meta": {"seeds": [1]}, "number": torch.tensor(3.5), "none": torch.zeros((0, 4)),
            "half": torch.randn(50, 3, 4).half(), "flags": torch.rand(50, 7) > 0.5, "small": torch.arange(9, dtype=torch.int8),
            "large": torch.randn(50, 2), "ids": torch.arange(50, dtype=torch.int16)}
    path = tmp_path / "s.pt"
    off.save_shard(path, data)
    for mmap in (False, True):
        back = off.load_shard(path, mmap=mmap)
        assert set(back) == set(data) and back["meta"] == data["meta"]
        for name, value in data.items():
            if torch.is_tensor(value):
                assert back[name].dtype == value.dtype and torch.equal(back[name], value), name
    assert set(off.load_shard(path, names=("meta", "ids"))) == {"meta", "ids"}
    back["half"][0] = 1  # training writes into the archive
    older = tmp_path / "older.pt"  # a recording from before v26
    torch.save(data, older)
    assert torch.equal(off.load_shard(older)["half"], data["half"])


def test_a_voice_finds_out_which_calls_pay_off(tmp_path, hive):
    """Food comes in only when workers are called to the grass. Nothing else tells the voice so."""
    torch.manual_seed(0)
    np.random.seed(0)
    school = choir.ChoirSchool.__new__(choir.ChoirSchool)
    school.brain, school.memory, school.device = b.Brain("standard"), [], torch.device("cpu")
    school.students = school.brain.voices
    school.opt = torch.optim.Adam(school.students.parameters(), 1e-3)

    def life(n=1500):
        land = torch.zeros(n, len(b.MIND_CHANNELS), FULL, FULL)
        grass = torch.randint(b.VOICE_QUIET - 1, (n,))
        rows, y, x = torch.arange(n), grass // FULL, grass % FULL
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                land[rows, 1, (y + dy).clamp(0, FULL - 1), (x + dx).clamp(0, FULL - 1)] = 0.7
        body, brood = torch.zeros(n, b.MIND_SCALARS + b.KIT_DIM), torch.zeros(n, dtype=torch.long)
        with torch.no_grad():
            logp, worth = school.brain.think_of_calls(land, body, brood)
        call = b.Hive._sample(logp)
        there = torch.cat((land[:, 1].flatten(1), torch.zeros(n, 1)), 1).gather(1, call[:, :1])[:, 0] > 0
        food = 8.0 * there + 5 * torch.randn(n)
        lived = dict(land=land.half(), body=body, brood=brood, step=call, habit=logp.exp().half(), worth=worth * choir.NOISE)
        return {**{k: v.numpy() for k, v in lived.items()}, "advantage": (food - food.mean()).numpy()}, float(there.float().mean())

    old, choir.UPDATES, batch, choir.BATCH = choir.UPDATES, 40, choir.BATCH, 512
    try:
        _, before = life()
        for _ in range(6):
            school.practise(life()[0])
        lived, after = life()
        assert school.skill(lived)[0] > 4 and after > 3 * before
    finally:
        choir.UPDATES, choir.BATCH = old, batch

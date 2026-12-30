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


def test_calls_follow_every_thought_and_end_with_the_cerebrate(hive):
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
    hive._speak(1)
    assert not np.array_equal(hive.node_goal, first)
    s.n_alive[1] = False
    hive._speak(1)
    assert (hive.node_goal == -1).all()


def test_newborn_voices_are_mostly_silent_and_call_nobody_who_is_not_there():
    voice, n_r = b.CerebrateVoice(), len(b.REWARDS)
    land = torch.rand(3, len(b.MIND_CHANNELS), FULL, FULL) * 0.5
    land[:, 0] = 0
    body = torch.zeros(3, b.MIND_SCALARS + b.KIT_DIM)
    body[:, 7], body[1, 8] = 0.3, 0.6  # 6 drones each, all of them fighters for the second
    effect, worth = voice(land, body)
    logp = b.call_logp(land, body, effect, torch.ones(3, n_r))
    quiet = logp[..., b.VOICE_QUIET].exp()
    assert torch.allclose(quiet, torch.tensor([[0.731, 1], [1, 0.731], [0.731, 1]]), atol=1e-3) and not worth.any()
    land[:, 0, 3] = 1
    logp = b.call_logp(land, body, effect, torch.ones(3, n_r))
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


def test_six_rewards_measure_what_happened(hive):
    s = hive.world
    y, x = settle(s)
    s.u_alive[:] = False
    for u, (owner, kind) in enumerate(((1, w.WORKER), (1, w.WORKER), (0, w.WORKER), (1, w.FIGHTER))):
        s.u_alive[u], s.u_owner[u], s.u_kind[u], s.u_y[u], s.u_x[u] = True, owner, kind, y + 3, x + u
        s.u_traits[u], s.u_age[u], s.u_max_age[u], s.u_hp[u], s.u_cargo[u] = 0.5, 10, 1000, 2.0, 0.0
    hive.caches[0].u_max_hp[:] = 4.0
    s.u_cargo[1] = 0.6
    s.c_kind[2], s.c_hp[2] = w.SOLDIER, 5.0
    hive.caches[0].at_nest[y + 3, x + 1] = True
    log = choir.CallLog(hive)
    before = log.before()
    s.u_cargo[0], s.u_cargo[1] = 0.3, 0.0  # one picks up food, one delivers
    s.u_hp[2] = 1.0  # a drone of the Core is hurt nearby
    s.u_alive[3] = False  # the fighter dies
    s.n_hp[1] -= 9.0  # half of the Cerebrate's health
    s.c_hp[2] = 3.5
    s.events[0, 0], s.events[1] = 1, 0
    s.events[1, :3] = w.HIT, 1, -3
    log.after(before)
    cost = [w.trait_egg_cost(kind, 0.5, 0.5, 0.5, 0.5) for kind in (w.WORKER, w.FIGHTER)]
    assert np.allclose(log.rewards[0, 1], [0.3, 0.6, -0.5 * cost[1], -0.5 * w.OUTPOST_TOTAL_COST, 1.5, -0.25 * cost[0]], atol=1e-6)
    assert not log.rewards[0, 2:].any()


def test_the_dead_have_nothing_ahead(hive):
    log = choir.CallLog(hive)
    hive.brain.voice_scale[:] = 1
    saw = {k: torch.zeros(1) for k in ("land", "body", "brood", "step", "habit", "wishes")}
    row = dict(who=[(0, 1, 7)], kept=np.array([0]), worth=np.full((1, 6), 2.0, np.float32), saw=saw)
    done = {**row, "reward": np.ones((1, 6), np.float32)}
    nobody = {"who": [], "reward": np.zeros((0, 6), np.float32)}
    log.rows = [done, nobody]
    assert np.allclose(log.finish()["advantage"], 1 - 2)
    log.rows = [done, row]  # still alive when the game ends
    assert np.allclose(log.finish()["advantage"], 1 + choir.GAMMA * 2 - 2)


def test_recorded_calls_teach_and_the_overmind_learns_its_wishes(tmp_path, hive):
    first, taught, out = tmp_path / "voice_0.pt", tmp_path / "voice_1.pt", tmp_path / "out.pt"
    hive.save_brain(tmp_path / "plain.pt")
    choir.give_voice(tmp_path / "plain.pt", first)
    real = off._RecordingHive.__init__

    def with_cerebrates(self, *args, **kwargs):
        real(self, *args, **kwargs)
        for s in self.worlds:
            settle(s)
    try:
        off._RecordingHive.__init__ = with_cerebrates
        options = dict(seeds=[1, 2], thoughts=24, map_size=64, device="cpu", log_every=0, use_starter_kits=True)
        off.record_shard(first, tmp_path / "a.pt", **options)
        choir.learn([tmp_path / "a.calls"], first, taught, updates=3, device="cpu")
        off.record_shard(taught, tmp_path / "b.pt", **options)
    finally:
        off._RecordingHive.__init__ = real
    a, c = (off.load_shard(tmp_path / f"{x}.pt") for x in "ab")
    assert a["kit_wish"].isnan().all()  # nobody could act on them yet
    cerebrate = c["kit_node"] > 0
    assert cerebrate.any() and c["kit_wish"][cerebrate].isfinite().all() and c["kit_wish"][~cerebrate].isnan().all()
    batch = off.ReplayArchive([tmp_path / "b.pt"], chunk_len=8).sample_batch(2, np.random.default_rng(0), torch.device("cpu"), cold_start_prob=1.0)
    om = b.Overmind("standard")
    loss, metrics = off.awr_loss(om, batch, use_awr=False)
    loss.backward()
    assert metrics["wish"] > 0 and om.wish_head[-1].weight.grad.abs().sum() > 0
    off.train_xxl_awr([tmp_path / "a.pt", tmp_path / "b.pt"], None, out, size="standard", resume_from=taught, phase1_steps=1, phase2_steps=1,
                      grad_accum=1, batch_size=2, chunk_len=8, device="cpu", final_calibration=False)
    trained, teacher = b.read_checkpoint(out, "cpu"), b.read_checkpoint(taught, "cpu")
    assert trained["voice"] is True and torch.equal(trained["brain"]["voice_scale"], teacher["brain"]["voice_scale"])


def test_voice_is_saved_and_older_brains_stay_silent(tmp_path, hive):
    path = tmp_path / "brain.pt"
    hive.voice = True
    hive.save_brain(path)
    assert b.read_checkpoint(path, "cpu")["voice"] is True
    data = torch.load(path, weights_only=True)
    data["version"] = 25
    del data["voice"]
    data["brain"] = {k: v for k, v in data["brain"].items() if not k.startswith(("voices.", "voice_scale", "overmind.wish_"))}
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


def test_a_voice_finds_out_which_calls_serve_which_wish(tmp_path):
    """Workers sent to the grass bring food but get hurt there. Nothing else tells the voice so."""
    torch.manual_seed(0)
    brain = b.Brain("standard")
    path = tmp_path / "brain.pt"
    torch.save({"version": b.SAVE_VERSION, "drone_policy": "kit", "crawl": False, "voice": True, "brain": brain.state_dict(), "rounds": 0}, path)

    def life(brain, n=6000, wish=None):
        land = torch.zeros(n, len(b.MIND_CHANNELS), FULL, FULL)
        grass = torch.randint(b.VOICE_QUIET - 1, (n,))
        rows, y, x = torch.arange(n), grass // FULL, grass % FULL
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                land[rows, 1, (y + dy).clamp(0, FULL - 1), (x + dx).clamp(0, FULL - 1)] = 0.7
        body, brood = torch.zeros(n, b.MIND_SCALARS + b.KIT_DIM), torch.zeros(n, dtype=torch.long)
        body[:, 7] = 0.3
        with torch.no_grad():
            effect, worth = brain.think_of_calls(land, body, brood)
            wishes = torch.rand(n, 6) * 2 - 1 if wish is None else torch.tensor([wish] * n)
            logp = b.call_logp(land, body, effect, wishes)
        call = b.Hive._sample(logp)
        there = torch.cat((land[:, 1].flatten(1), torch.zeros(n, 1)), 1).gather(1, call[:, :1])[:, 0] > 0
        told = torch.randn(n, 6) + torch.stack((1.6 * there, *[torch.zeros(n)] * 1, -1.6 * there, *[torch.zeros(n)] * 3), 1)
        return dict(count=n, land=land.half(), body=body, brood=brood, step=call, habit=logp.exp().half(), wishes=wishes,
                    worth=worth * brain.voice_scale, advantage=told - told.mean(0), reward=told), float(there.float().mean())

    calls, before = life(brain)
    for i in range(3):
        off.save_shard(tmp_path / f"{i}.calls", calls)
        lesson = choir.learn([tmp_path / f"{j}.calls" for j in range(i + 1)], path, path, updates=150, lr=2e-3, device="cpu")
        brain.load_state_dict(b.read_checkpoint(path, "cpu")["brain"])
        calls, _ = life(brain)
    assert lesson["skill"][0] > 4 and lesson["skill"][2] > 4 and max(abs(x) for x in (*lesson["skill"][1:2], *lesson["skill"][3:])) < 4
    greedy, careful = (life(brain, wish=wish)[1] for wish in ([1.0, 0, 0, 0, 0, 0], [0, 0, 1.0, 0, 0, 0]))
    assert greedy > 2 * before and careful < 0.7 * before

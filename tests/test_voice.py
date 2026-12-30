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


def brood(s, y, x, count=7):
    """Workers around a grown Cerebrate, all its own."""
    s.food[y - 7:y + 7, x - 7:x + 7] = 0.6
    assert sum(w.seed_drone(s, y + 3, x + dx) for dx in range(-(count // 2), count - count // 2)) == count
    return np.flatnonzero(s.u_alive & (s.u_owner == 1))


def order(stance, spot):
    return b.STANCES.index(stance) * b.SPOTS + spot


def test_every_drone_feels_its_own_order(hive):
    s = hive.world
    y, x = settle(s)
    units = brood(s, y, x, 3)
    hive.voice = True
    hive._feel()
    middle = (FULL // 2) * FULL + FULL // 2
    hive._choose_orders = lambda inputs, drones: torch.tensor([order("as it likes", middle + 2), order("fight", b.VOICE_QUIET), b.VOICE_QUIET])
    hive._speak(1)
    given = hive.unit_order[0, units]
    assert given[0].tolist() == [y // 4 * 4 + 1.5, x // 4 * 4 + 8 + 1.5, 0] and given[1].tolist() == [-1, -1, 1]
    assert np.array_equal(given[2], b.NO_ORDER) and (np.delete(hive.unit_order[0], units, 0) == b.NO_ORDER).all()
    n = 5  # sent east, told to fight, left alone, told to hold back, sent east but full
    st = np.zeros((1, n, w.N_STATS), np.float32)
    st[0, :, w.OWNER], st[0, :, w.CEREB_AURA], st[0, :, w.CAN_ATTACK], st[0, 4, w.LOAD] = 1, 1, 1, 1
    orders = np.tile(b.NO_ORDER, (1, n, 1))
    orders[0, [0, 4], :2], orders[0, 1, 2], orders[0, 3, 2] = (y, x + 20), 1, 2
    went, bit = np.zeros(n), np.zeros(n)
    act, sig = np.zeros((1, n), np.int64), np.zeros((1, n), np.int64)
    w.seed_rng(1)
    for _ in range(600):
        b._drone_act_kit_cpu(0, np.ones(n, bool), np.full(n, y), np.full(n, x), st, np.zeros((1, w.MAX_NODES, b.KIT_DIM), np.float32),
                             hive.node_rally, hive.node_has_rally, orders, act, sig)
        went, bit = went + (act[0] == w.RIGHT), bit + (act[0] == w.ATTACK)
    assert went[0] > 420 and (went[1:] < 220).all() and bit[1] > 420 and bit[3] < 40 and 60 < bit[2] < 200


def test_orders_end_with_the_cerebrate_and_need_a_voice(hive):
    s = hive.world
    y, x = settle(s)
    brood(s, y, x)
    hive._feel()
    hive._choose_orders = lambda inputs, drones: torch.full((len(drones[0]),), 5)
    hive._speak(1)
    assert (hive.unit_order == b.NO_ORDER).all()  # brains without a voice stay silent
    hive.voice = True
    hive._speak(1)
    assert (hive.unit_order != b.NO_ORDER).any(2).sum() == 7
    s.n_alive[1] = False
    hive._speak(1)
    assert (hive.unit_order == b.NO_ORDER).all()


def scene(n, d=3):
    """n Cerebrates on empty land with d drones each."""
    land = torch.rand(n, len(b.MIND_CHANNELS), FULL, FULL) * 0.5
    land[:, 0] = 0
    node = torch.arange(n).repeat_interleave(d)
    return land, torch.randn(n, b.MIND_SCALARS + b.KIT_DIM), node, torch.randint(b.VOICE_QUIET, (n * d,)), torch.rand(n * d, b.DRONE_FACTS)


def test_orders_follow_wishes_and_never_lead_into_water():
    voice = b.CerebrateVoice()
    land, body, node, cell, facts = scene(2)
    change = voice(land, body, node, cell, facts)
    assert change.shape == (6, 6, b.ORDERS) and not change.any()
    ones = torch.ones(2, 6)
    assert (b.best_orders(land, node, change, ones) == b.VOICE_QUIET).all()  # a newborn has nothing to say
    change[:, 0, 50], change[:, 2, 50], change[:, 0, 60], change[3:, 4, order("fight", 70)] = 1.0, -2.0, 0.5, 3.0
    want = lambda **w_: torch.tensor([[float(w_.get(name, 0)) for name in b.REWARDS]] * 2)
    assert (b.best_orders(land, node, change, want(harvest=1)) == 50).all()
    assert (b.best_orders(land, node, change, want(vitality=1)) == b.VOICE_QUIET).all()
    assert (b.best_orders(land, node, change, want(vitality=-1)) == 50).all()
    assert b.best_orders(land, node, change, want(harvest=1, vitality=0.4, pressure=1)).tolist() == [60] * 3 + [order("fight", 70)] * 3
    land[0, 0, 50 // FULL, 50 % FULL] = 1
    assert b.best_orders(land, node, change, want(harvest=1)).tolist() == [60] * 3 + [50] * 3


def test_all_orders_and_single_ones_are_foreseen_alike():
    torch.manual_seed(0)
    voice = b.CerebrateVoice()
    torch.nn.init.normal_(voice.query[-1].weight)
    args = scene(4)
    all_of_them = voice(*args)
    for pick in (torch.randint(b.ORDERS, (12,)), torch.full((12,), b.VOICE_QUIET), torch.full((12,), order("fight", b.VOICE_QUIET))):
        assert torch.allclose(voice.foresee(*args, pick), all_of_them[torch.arange(12), :, pick], atol=1e-4)


def test_turning_a_situation_turns_drones_and_orders_alike():
    spots, cells = [0, 80, 100, b.VOICE_QUIET], [5, 84, 168, 40]
    land = torch.zeros(4, 2, FULL, FULL)
    for i, (spot, cell) in enumerate(zip(spots, cells)):
        land[i, 1].flatten()[cell] = 1
        if spot != b.VOICE_QUIET:
            land[i, 0].flatten()[spot] = 1
    where = torch.tensor([[c // FULL - FULL // 2, c % FULL - FULL // 2] for c in cells]).float()
    x = dict(land=land, body=torch.zeros(4, b.MIND_SCALARS), cell=torch.tensor(cells), order=torch.tensor(spots) + b.SPOTS,
             facts=torch.cat((torch.zeros(4, 4), where), 1))
    for quarter in range(4):
        for flip in (False, True):
            t = choir.turn(x, quarter, flip)
            assert (t["order"] // b.SPOTS == 1).all() and t["order"][3] == order("fight", b.VOICE_QUIET)
            for i in range(4):
                assert t["land"][i, 1].flatten()[t["cell"][i]] == 1
                assert [int(t["cell"][i]) // FULL - FULL // 2, int(t["cell"][i]) % FULL - FULL // 2] == t["facts"][i, 4:].tolist()
                assert i == 3 or t["land"][i, 0].flatten()[t["order"][i] % b.SPOTS] == 1


def test_six_rewards_measure_what_happened(hive):
    s = hive.world
    y, x = settle(s)
    s.u_alive[:] = False
    for u, (owner, kind) in enumerate(((1, w.WORKER), (1, w.WORKER), (0, w.WORKER), (1, w.FIGHTER))):
        s.u_alive[u], s.u_owner[u], s.u_kind[u], s.u_y[u], s.u_x[u] = True, owner, kind, y + 3, x + u
        s.u_uid[u] = 100 + u
        s.u_traits[u], s.u_age[u], s.u_max_age[u], s.u_hp[u], s.u_cargo[u] = 0.5, 10, 1000, 2.0, 0.0
    hive.caches[0].u_max_hp[:] = 4.0
    s.u_cargo[1] = 0.6
    s.c_kind[2], s.c_hp[2] = w.SOLDIER, 5.0
    hive.caches[0].at_nest[y + 3, x + 1] = True
    log = choir.Ledger(hive)
    before = log.before()
    s.u_cargo[0], s.u_cargo[1] = 0.3, 0.0  # one picks up food, one delivers
    s.u_hp[2] = 1.0  # a drone of the Core is hurt nearby
    s.u_alive[3], s.u_uid[3] = False, 0  # the fighter dies
    s.n_hp[1] -= 9.0  # half of the Cerebrate's health
    s.c_hp[2] = 3.5
    s.events[0, 0], s.events[1] = 1, 0
    s.events[1, :3] = w.HIT, 1, -3
    log.after(before)
    cost = [w.trait_egg_cost(kind, 0.5, 0.5, 0.5, 0.5) for kind in (w.WORKER, w.FIGHTER)]
    assert np.allclose(log.rewards[0, 1], [0.3, 0.6, -0.5 * cost[1], -0.5 * w.OUTPOST_TOTAL_COST, 1.5, -0.25 * cost[0]], atol=1e-6)
    assert not log.rewards[0, 2:].any()
    own = np.zeros((4, 6))
    own[0, 0], own[0, 4], own[1, 1], own[3, 2] = 0.3, 1.5, 0.6, -0.5 * cost[1]
    assert np.allclose(log.drones[0, :4], own, atol=1e-6) and not log.drones[0, 4:].any()


def test_copied_games_share_their_luck_and_leave_no_trace(tmp_path, hive, request):
    request.addfinalizer(lambda threads=torch.get_num_threads(): torch.set_num_threads(threads))
    torch.set_num_threads(1)  # multithreaded sums on the CPU aren't repeatable to the last bit
    path = tmp_path / "brain.pt"
    hive.save_brain(path)
    nest = off._RecordingHive(path, mode="fresh", seeds=[1, 2], scatter=0.0, sample_lay=True, map_size=64, device="cpu", use_starter_kits=True)
    try:
        nest.voice = True
        for s in nest.worlds:
            brood(s, *settle(s))
        for _ in range(3 * b.THOUGHT_EVERY):
            nest.tick()
        lessons, moment = choir.Lessons(nest), choir.Moment(nest)
        then = [a.copy() for s in nest.worlds for a in s]
        one, same, other = (lessons.play(moment, lessons.silence(), luck).drones for luck in (5, 5, 6))
        assert np.array_equal(one, same) and not np.array_equal(one, other)
        lessons.learn_now()
        assert all(np.array_equal(a, c) for a, c in zip(then, (a for s in nest.worlds for a in s)))
        assert nest.log is None and nest.luck is None and "_speak" not in vars(nest)
        lived = lessons.finish()
        assert lived["count"] == len(lived["shared"]) == 2 * choir.TRIES and len(lived["land"]) == 2
        assert len(lived["order"]) == len(lived["change"]) == len(lived["group"]) > 20 and (lived["order"] != b.VOICE_QUIET).all()
        both = choir.join([lessons.finish(), lessons.finish()])
        assert both["scene"].tolist() == [0, 1] * 4 + [2, 3] * 4 and both["group"].max() == 4 * choir.TRIES - 1
    finally:
        nest.pool.shutdown()


def test_recorded_calls_teach_and_the_overmind_learns_its_wishes(tmp_path, hive):
    first, taught, out = tmp_path / "voice_0.pt", tmp_path / "voice_1.pt", tmp_path / "out.pt"
    hive.save_brain(tmp_path / "plain.pt")
    choir.give_voice(tmp_path / "plain.pt", first)
    real = off._RecordingHive.__init__

    def with_cerebrates(self, *args, **kwargs):
        real(self, *args, **kwargs)
        for s in self.worlds:
            brood(s, *settle(s))
    try:
        off._RecordingHive.__init__ = with_cerebrates
        choir.EVERY, every = 8, choir.EVERY
        real_lessons = choir.Lessons.__init__.__defaults__
        choir.Lessons.__init__.__defaults__ = (0, 8)
        options = dict(seeds=[1, 2], thoughts=24, map_size=64, device="cpu", log_every=0, use_starter_kits=True)
        off.record_shard(first, tmp_path / "a.pt", **options)
        choir.learn([tmp_path / "a.calls"], first, taught, updates=3, device="cpu")
        off.record_shard(taught, tmp_path / "b.pt", **options)
    finally:
        off._RecordingHive.__init__ = real
        choir.EVERY, choir.Lessons.__init__.__defaults__ = every, real_lessons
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


def test_a_voice_finds_out_which_drone_is_good_for_what(tmp_path):
    """On the grass workers find food but get hurt, and only fighters do harm by fighting. Nothing else tells the voice so."""
    torch.manual_seed(0)
    path = tmp_path / "brain.pt"
    torch.save({"version": b.SAVE_VERSION, "drone_policy": "kit", "crawl": False, "voice": True, "brain": b.Brain("standard").state_dict(),
                "rounds": 0}, path)

    def meadow(n):
        land, body, node, cell, facts = scene(n, 6)
        land[:], facts[:, 0] = 0, (torch.rand(len(node)) < 0.4).float()
        grass = torch.randint(b.VOICE_QUIET, (n,))
        rows, y, x = torch.arange(n), grass // FULL, grass % FULL
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                land[rows, 1, (y + dy).clamp(0, FULL - 1), (x + dx).clamp(0, FULL - 1)] = 0.7
        return land, body, node, cell, facts

    def on_grass(land, node, given):
        return torch.cat((land[:, 1].flatten(1), torch.zeros(len(land), 1)), 1)[node, given % b.SPOTS] > 0

    land, body, node, cell, facts = meadow(1500)
    given = torch.randint(b.ORDERS, (len(node),))
    there, fighter, fights = on_grass(land, node, given).float(), facts[:, 0], (given // b.SPOTS == 1).float()
    change = 0.4 * torch.randn(len(node), 4)
    change += torch.stack((0.8 * there * (1 - fighter), 0 * there, -0.4 * there * (1 - fighter), 0.8 * fights * fighter), 1)
    off.save_shard(tmp_path / "a.calls", dict(count=1500, land=land.half(), body=body, brood=torch.zeros(1500, dtype=torch.long), scene=torch.arange(1500),
                                              shared=0.3 * torch.randn(1500, 2), group=node, cell=cell, facts=facts, order=given, change=change))
    lesson = choir.learn([tmp_path / "a.calls"], path, path, updates=500, lr=3e-3, device="cpu")
    known = dict(zip(b.REWARDS, lesson["skill"]))
    assert min(known["harvest"], known["vitality"], known["pressure"]) > 5 and max(abs(known[k]) for k in ("delivery", "integrity", "solidarity")) < 4
    brain = b.Brain("standard")
    brain.load_state_dict(b.read_checkpoint(path, "cpu")["brain"])
    land, body, node, cell, facts = meadow(100)
    with torch.no_grad():
        change = brain.think_of_orders(land, body, torch.zeros(100, dtype=torch.long), node, cell, facts) * brain.voice_scale[:, None]
    fighter = facts[:, 0] > 0
    want = lambda i: b.best_orders(land, node, change, torch.eye(6)[[i]].expand(100, -1))
    food, safety, harm = want(0), want(2), want(4)
    assert on_grass(land, node, food)[~fighter].float().mean() > 0.8 and on_grass(land, node, safety)[~fighter].float().mean() < 0.1
    assert (harm[fighter] // b.SPOTS == 1).float().mean() > 0.9

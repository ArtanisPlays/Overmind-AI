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
    assert w.count_critters(s, w.CAMP) <= w.MAX_COLONIES
    for i in np.flatnonzero(s.e_alive):
        assert s.egg[s.e_y[i], s.e_x[i]] == i + 1
        assert s.terrain[s.e_y[i], s.e_x[i]] == w.LAND
    assert (s.egg > 0).sum() == s.e_alive.sum()


def empty_field(seed=5):
    """A bare island: all land, no food, nobody home but the Overmind."""
    s = w.new_world(seed)
    s.u_alive[:] = False
    s.c_kind[:] = s.occ[:] = 0
    s.terrain[:] = w.LAND
    s.elevation[:] = 0.5
    s.food[:] = s.meat[:] = 0
    s.store[0] = 0
    s.counters[:] = 0
    return s


def act(s, i, action):
    reward = np.zeros(w.MAX_UNITS, np.float32)
    w._unit_act(s, i, action, 0, reward)
    return reward[i]


@pytest.fixture
def hive():
    return Hive(3, dreams=1)


def test_world_stays_consistent_under_chaos():
    s, rng = w.new_world(4), np.random.default_rng(4)
    reward, done = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w.immigrate(s, w.STALKER, 15)
    s.clock[w.STALKERS_ON] = s.clock[w.GUARDIANS_ON] = s.clock[w.OUTPOSTS_ON] = s.clock[w.COLONIES_ON] = 1
    s.clock[w.TICK] = 2000
    w._found_colony(s)
    everywhere = np.ones((w.SIZE, w.SIZE), np.bool_)
    for i in range(w.GUARDED_BLOOMS):
        w._settle_guardian(s, i)
    for t in range(3000):
        if t % 50 == 0:
            y, x = rng.integers(0, w.SIZE, 2)
            w.paint(s, int(y), int(x), 2, int(rng.integers(4)))
        if t % 8 == 0:
            s.store[0] = max(s.store[0], 12)
            choices = np.argwhere(w.lay_options(s, everywhere, 8))
            if len(choices):
                kind, y, x = map(int, choices[rng.integers(len(choices))])
                w.lay(s, kind, y, x, 8, everywhere, t // 8 + 1)
        before = s.u_alive.copy()
        actions, signals = rng.integers(0, w.N_ACTIONS, w.MAX_UNITS), rng.integers(0, w.N_SIGNALS, w.MAX_UNITS)
        w.step(s, actions, signals, reward, done)
        assert not (done & ~before).any()
        assert not (done & s.u_alive).any()
        assert np.isfinite(reward).all()
    check_bodies(s)
    assert s.food.min() >= 0 and s.store[0] >= 0
    assert s.counters[w.FOUNDED_OUTPOSTS] and s.counters[w.LAID_FIGHTERS] and s.counters[w.HATCHED]


def test_hive_never_goes_extinct(hive):
    """Total annihilation: the next ticks run with zero drones, then spores regrow the hive."""
    hive.tick()
    hive.smite(w.SIZE // 2, w.SIZE // 2, w.SIZE)
    assert hive.world.u_alive.sum() == 0
    for _ in range(300):
        hive.tick()
    assert hive.world.u_alive.sum() > w.SPORE_FLOOR // 2


def test_a_newborn_overmind_gives_no_orders_but_can_be_heard(hive):
    stats = torch.rand(8, w.N_STATS, device=hive.device)
    silence = torch.zeros(8, b.MESSAGES, device=hive.device)
    loud = silence.clone()
    loud[:, :b.MOODS] = 1
    quiet, moved = hive.brain(stats, silence)[0], hive.brain(stats, loud)[0]
    assert not torch.equal(quiet, moved)  # drones that couldn't hear would never teach it to speak
    assert (quiet - moved).abs().max() < 0.05
    raw, _, _ = hive.brain.overmind(torch.randn_like(hive.view)[None], hive.recall)
    assert torch.count_nonzero(raw[:, b.MOODS:]) == 0


def test_a_drone_is_tiny_and_never_learns_what_its_teacher_knows(hive):
    drone = [p for part in (hive.brain.reflex, hive.brain.act, hive.brain.signal, hive.brain.film) for p in part.parameters()]
    assert sum(p.numel() for p in drone) < 1200
    stats, message = torch.rand(8, w.N_STATS, device=hive.device), torch.rand(8, b.MESSAGES, device=hive.device)
    other = stats.clone()
    other[:, w.N_SENSES:w.STRAIN] = 5
    for a, c in zip(hive.brain(stats, message), hive.brain(other, message)):
        assert torch.equal(a, c)
    assert not torch.equal(hive.brain.judge(stats), hive.brain.judge(other))


def test_drones_only_feel_what_is_near():
    s = empty_field()
    stats = np.zeros((w.MAX_UNITS, w.N_STATS), np.float32)
    y, x = map(int, s.core)
    far = (y, (x + w.SIZE // 3) % w.SIZE)
    assert w.seed_drone(s, y, x + 6) and w.seed_drone(s, *far)
    s.food[far[0] - 1, far[1]] = 0.7
    s.food[far[0] - 2, far[1]] = 1.0  # out of reach
    s.terrain[far[0], far[1] + 1] = w.WALL
    assert w.place_critter(s, w.STALKER, far[0], far[1] - 1, 1.0, 8.0, 0.0, 1.0)
    s.pher[1, far[0] + 1, far[1]] = 0.5
    w.feel(s, stats)
    near, lost = stats[0], stats[1]
    assert near[w.HOME] == pytest.approx(0.5) and near[w.HOME + 2] < -0.5
    assert (lost[w.HOME:w.HOME + 3] == 0).all() and lost[w.N_SENSES + 6] > 0.3  # lost, though its teacher isn't
    around = lost[w.AROUND:w.TRAIL].reshape(4, 4)  # up, down, left, right: blocked, food, meat, critter
    assert around[:, 0].tolist() == [0, 0, 1, 1]
    assert around[:, 1].tolist() == pytest.approx([0.7, 0, 0, 0])
    assert around[:, 3].tolist() == pytest.approx([0, 0, w.CRITTER_SIZE[w.STALKER], 0])
    assert lost[w.TRAIL + 3:w.TRAIL + 6].tolist() == [0, 1, 0]  # a trail to the south


def test_every_strain_follows_its_own_calls(hive):
    stats = torch.zeros(4, w.N_STATS, device=hive.device)
    stats[1, w.STRAIN], stats[2, w.LOAD], stats[3, w.KIND] = 1, 1, 1
    stats[2:, w.STRAIN] = 1
    assert b.call_for(stats).tolist() == [1, 2, 0, 1 + w.STRAINS + 1]
    message = torch.zeros(4, b.MESSAGES, device=hive.device)
    calls = message[:, b.MOODS:].view(4, b.CALLS, 2)
    calls[:, 1, 0], calls[:, 2, 0] = -1, 1  # Harvesters up, Scouts down
    calls[:, 0, 1], calls[:, 1 + w.STRAINS + 1, 1] = -1, 1  # anyone loaded left, Brutes right
    assert hive.brain(stats, message)[0].argmax(1).tolist() == [w.UP, w.DOWN, w.LEFT, w.RIGHT]


def test_eggs_pass_on_their_strain():
    """Eggs inherit their brood banner and owner from the nearest living node (Core or Cerebrate)."""
    s = empty_field()
    s.store[0] = 60
    y, x = map(int, s.core)
    assert w.lay(s, w.FIGHTER, y // 8, x // 8, 8, np.ones((w.SIZE, w.SIZE), np.bool_), 4, 0) == w.CLUTCH
    for _ in range(400):
        w._brood_lives(s, np.zeros(w.MAX_UNITS, np.bool_))
    assert s.u_alive.sum() == w.CLUTCH and (s.u_strain[s.u_alive] == 0).all() and (s.u_owner[s.u_alive] == 0).all()
    assert (s.u_kind[s.u_alive] == w.FIGHTER).all()
    assert np.all((s.u_max_age[s.u_alive] >= w.MIN_DRONE_AGE) & (s.u_max_age[s.u_alive] <= w.MAX_DRONE_AGE))

    # Eggs laid near a Brood II Cerebrate automatically join that Cerebrate's brood.
    cy, cx = (40, 40) if not w._near_core(s, 40, 40, 40) else (200, 200)
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1], s.n_role[1] = True, cy, cx, w.OUTPOST_HP, 2
    assert w.lay(s, w.WORKER, cy // 8, cx // 8, 8, np.ones((w.SIZE, w.SIZE), np.bool_), 5, 0) == w.CLUTCH
    for _ in range(400):
        w._brood_lives(s, np.zeros(w.MAX_UNITS, np.bool_))
    workers = s.u_alive & (s.u_kind == w.WORKER)
    assert workers.sum() == w.CLUTCH and (s.u_owner[workers] == 1).all() and (s.u_strain[workers] == 2).all()


def test_old_age_ends_trajectory_without_blame_and_slot_reuse_resets_age():
    s = empty_field()
    idle = np.zeros(w.MAX_UNITS, np.int64)
    reward, done = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, bool)
    assert w.seed_drone(s, 10, 10, w.FIGHTER)
    squad = w.STRAINS + s.u_strain[0]
    s.u_age[0] = s.u_max_age[0] - 2
    w.step(s, idle, idle, reward, done)
    assert s.u_alive[0] and not done[0]
    w.step(s, idle, idle, reward, done)
    assert not s.u_alive[0] and done[0] and not s.occ[10, 10]
    assert reward[0] == 0 and not s.casualties.any()
    assert s.counters[w.AGED_OUT] == 1 and s.counters[w.STARVED] == 0
    assert s.losses[squad].tolist() == [0, 0, 1]
    assert s.events[1, 0] == w.OLD_AGE
    assert w.seed_drone(s, 10, 10) and s.u_age[0] == 0
    assert w.MIN_DRONE_AGE <= s.u_max_age[0] <= w.MAX_DRONE_AGE
    s.u_age[0], s.u_energy[0] = s.u_max_age[0] - 1, -1
    w.step(s, idle, idle, reward, done)
    assert s.counters[w.AGED_OUT] == s.counters[w.STARVED] == 1
    assert reward[0] == w.REWARD_DEATH


@torch.no_grad()
def test_replacement_planning_reaches_both_scales_and_seer(hive):
    s = hive.world
    s.u_alive[:] = False
    s.occ[:] = s.c_kind[:] = 0
    s.terrain[:] = w.LAND
    s.store[0] = 0
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1], s.n_role[1] = True, 40, 40, w.OUTPOST_HP / 2, 1
    s.n_inflow[1] = 10
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), 43, 43, w.FIGHTER, 4, 1, owner=1)
    s.u_max_age[0], s.u_age[0] = 4000, 4000 - w.REPLACEMENT_WINDOW
    assert w._add_egg(s, w.WORKER, 42, 42, 50., 0, 1, owner=1)
    assert w._add_egg(s, w.OUTPOST, 44, 44, 150., 5, 2, owner=0)
    hive._think(hive._survey())
    due = w.DUE_CHANNEL + w.STRAINS + 1
    for view, cell in ((hive.view, b.REGION), (hive.fine_view, b.CEREBRATE_CELL)):
        i = 43 // cell
        assert view[0, due, i, i].item() == pytest.approx(np.log(2))
        assert view[0, w.MAX_AGE_CHANNEL, i, i].item() > 0.5
        assert view[0, w.AGE_CHANNEL, i, i] > view[0, w.LIFE_CHANNEL, i, i] > 0
        assert view[0, w.INFLOW_CHANNEL, i, i] > 0 and view[0, w.NODE_HP_CHANNEL, i, i] > 0
        assert view[0, w.NODE_ROLE_CHANNEL, i, i] > 0
    assert hive.aura[0, 0, 10, 10] == 1
    demo = hive.view[0, -b.DEMOGRAPHICS:, 0, 0].cpu()
    expected = [0.0] * (4 * w.STRAINS)
    expected[w.STRAINS + 1] = 0.1  # retiring: fighter Brood I
    expected[2 * w.STRAINS + 1] = 0.1  # incoming: worker Brood I
    assert demo[:4 * w.STRAINS].tolist() == pytest.approx(expected)
    assert torch.equal(demo, hive.seer.senses[0, 0, -b.DEMOGRAPHICS:])
    s.n_alive[1] = False
    w._kill_unit(s, 0, hive.reward[0], hive.done[0], w.HUNTED)
    hive._think(hive._survey())
    assert not hive.view[0, due].any() and not hive.view[0, w.INFLOW_CHANNEL].any()
    lost = -b.DEMOGRAPHICS + 4 * w.STRAINS + (w.STRAINS + 1) * 3 + 1  # fighter Brood I, hunted
    assert hive.view[0, lost, 0, 0].item() == pytest.approx(np.log(2))
    hive._think(hive._survey())
    assert hive.view[0, lost, 0, 0] == 0


def test_wait_banks_food_but_critical_hunger_can_draw_on_it(hive):
    s = hive.world
    s.store[0] = 3
    with torch.no_grad():
        hive.brain.overmind.what.bias[b.WAIT] = 50
        hive._think(hive._survey())
    assert s.reserve[0] == w.SAVING_RESERVE
    y, x = map(int, s.core)
    s.occ[y, x] = 0
    s.food[y, x] = s.meat[y, x] = 0
    assert w.seed_drone(s, y, x)
    u = s.occ[y, x] - 1
    s.u_energy[u] = .6
    assert not w._within_reach(s, u)[0] and act(s, u, w.EAT) == 0
    s.u_energy[u] = .05
    assert w._within_reach(s, u)[0] and act(s, u, w.EAT) > 0
    assert w.RESERVE <= s.store[0] < 3


def test_outpost_earns_local_discount_and_is_judged_after_active_service(hive):
    s = hive.world
    hive.tick()
    s.clock[w.TICK] = b.JUDGE_AFTER
    s.n_alive[1], s.n_brood[1], s.n_age[1] = True, 7, 500
    s.n_y[1], s.n_x[1], s.n_hp[1] = 10, 10, w.OUTPOST_HP
    s.terrain[10, 10] = w.LAND
    seen = np.zeros_like(s.food, bool)
    seen[10, 10] = True
    s.store[0] = 10
    s.ledger[7] = 0, 9
    assert w.lay(s, w.WORKER, 0, 0, 16, seen, 8) == 1
    assert 0 < s.ledger[7, 0] <= s.ledger[8, 1]
    decision = verdict(hive, w.OUTPOST, 0, brood=7)
    decision["savers"] = []
    hive.pending[0].append(decision)
    hive._judge()
    assert "outcome" not in decision
    s.n_age[1] = w.OUTPOST_JUDGE_TICKS - 1
    w._outposts_live(s)
    assert s.ledger[7, 1] == pytest.approx(9 + w.OUTPOST_UPKEEP)
    hive._judge()
    assert "outcome" in decision


def hunt(workers, fighters, luck=0, ticks=120):
    """Drones around one behemoth, all biting. Returns survivors and whether it fell."""
    s = empty_field()
    w.seed_rng(luck)  # making a world resets the dice
    assert w._join_herd(s, 0, 60, 60)
    s.herds[0, :4] = 60, 60, 60, 60
    ring = [(59, 60), (61, 60), (60, 59), (60, 61), (59, 59), (61, 61), (59, 61), (61, 59)]
    for k in range(workers + fighters):
        assert w.seed_drone(s, *ring[k], w.FIGHTER if k < fighters else w.WORKER)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(ticks):
        for i in np.flatnonzero(s.u_alive):
            w._unit_act(s, i, w.ATTACK, 0, r)
        w._critters_live(s, r, d)
        if not s.c_kind.any():
            break
    return s.u_alive.sum(), not s.c_kind.any(), s


def test_behemoths_need_a_pack_and_feed_a_hive():
    for workers, fighters, low, high in ((1, 0, 0, 0.05), (0, 1, 0, 0.6), (6, 0, 0.9, 1), (0, 3, 0.9, 1), (3, 1, 0.8, 1)):
        fell = np.mean([hunt(workers, fighters, luck)[1] for luck in range(30)])
        assert low <= fell <= high, (workers, fighters, fell)
    left, fell, s = hunt(0, 4)
    assert fell and left == 4 and s.counters[w.KILLED_BEHEMOTHS] == 1
    assert s.meat.sum() * w.MEAT_VALUE > 15  # many loads, not one


def test_one_worker_can_take_a_calf():
    s = empty_field()
    w.seed_rng(2)
    assert w._join_herd(s, 0, 60, 60, w.CALF) and w.seed_drone(s, 60, 61)
    s.herds[0, :4] = 60, 60, 60, 60
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(20):
        w._unit_act(s, 0, w.ATTACK, 0, r)
        w._critters_live(s, r, d)
    assert not s.c_kind.any() and s.u_hp[0] > 0.4
    assert 2 < s.meat.sum() * w.MEAT_VALUE < 8
    assert w._join_herd(s, 0, 80, 80, w.CALF)
    for _ in range(w.GROWING_UP + 50):
        w._critters_live(s, r, d)
    assert s.c_energy[0] == 1 and s.c_hp[0] == pytest.approx(w.CRITTER_HP[w.BEHEMOTH])


def test_first_herds_are_within_reach_and_closer_in_training():
    for seed in range(5):
        s = w.new_world(seed)
        away = np.abs(s.herds[:, :2] - s.core).max(1)
        assert (away >= w.HERD_DISTANCE - 1).all() and (away <= w.FIRST_REACH).all()
        assert s.mainland[tuple(s.core)] and s.mainland[s.c_y[s.c_kind == w.BEHEMOTH], s.c_x[s.c_kind == w.BEHEMOTH]].all()
        w.make_sparring(s, 30)
        away = np.abs(s.herds[:, :2] - s.core).max(1)
        assert (away <= w.DRILL_REACH).all() and w.count_critters(s, w.BEHEMOTH) > 9
        check_bodies(s)


def test_behemoths_leave_peaceful_drones_alone():
    s = empty_field()
    assert w._join_herd(s, 0, 60, 60) and w.seed_drone(s, 60, 61)
    s.herds[0, :4] = 60, 60, 60, 60
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(200):
        w._critters_live(s, r, d)
    assert s.u_hp[0] == pytest.approx(w.trait_hp(s.u_kind[0], s.u_traits[0, w.T_SHELL]))


def test_herds_grow_back_only_if_some_are_spared():
    s = empty_field()
    s.herds[:, 4] = 0
    s.herds[0, :4] = 60, 60, 60, 60
    assert w._join_herd(s, 0, 60, 60) and w._join_herd(s, 0, 62, 60) and w._join_herd(s, 1, 90, 90)
    s.clock[w.TICK] = 1
    w.seed_rng(1)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(2400):
        w._herds_live(s)
        w._critters_live(s, r, d)
    size = np.bincount(s.c_home[s.c_kind == w.BEHEMOTH], minlength=w.HERDS)
    assert size[0] > 4 and size[1] == 1 and size[2] == 0
    for _ in range(200):
        w._herds_live(s)
    size = np.bincount(s.c_home[s.c_kind == w.BEHEMOTH], minlength=w.HERDS)
    assert size[1] >= 3 and size[2] >= 3  # in time, new ones wander in


def test_meat_builds_the_hive_and_plants_barely_do():
    loads = []
    for ground in ("food", "meat"):
        s = empty_field()
        assert w.seed_drone(s, 20, 20)
        getattr(s, ground)[20, 20] = 1
        for _ in range(2):
            act(s, 0, w.GATHER)
        loads.append(float(s.u_cargo[0]))
    assert loads[1] > 3 * loads[0] > 0


def test_the_overmind_learns_which_strain_pays(hive):
    """Cerebrates founded under one Brood Banner do well, others badly: it should favour that banner."""
    for _ in range(b.LEADUP + 2):
        for _ in range(b.THOUGHT_EVERY):
            hive.tick()
    views, recall = [view for view, _ in hive.album], hive.album[0][1]
    legal = torch.ones(w.N_BROODS, b.REGIONS**2, dtype=torch.bool, device=hive.device)

    def opinion():
        with torch.no_grad():
            _, laying, _ = hive.brain.overmind(torch.stack(views)[:, :1].float(), recall[:1].float(), last=True)
        return laying[3][0].softmax(0)

    before = opinion()
    for _ in range(12):
        now = opinion()
        tz = torch.full((w.N_TRAITS,), -0.62, device=hive.device)
        hive.judged = [{"kind": w.OUTPOST, "region": 5, "strain": k % w.CEREBRATE_BROODS,
                        "strain_logp": now[k % w.CEREBRATE_BROODS].log(),
                        "what_logp": torch.tensor(-1.4, device=hive.device), "where_logp": torch.tensor(-5.5, device=hive.device),
                        "trait_z": tz, "trait_logp": torch.tensor(-3.0, device=hive.device),
                        "worth": torch.tensor(0.0, device=hive.device),
                        "outcome": 2.0 if k % w.CEREBRATE_BROODS == 1 else 0.0,
                        "foresight": 0.0, "world": 0, "views": views, "recall": recall, "legal": legal,
                        "may_wait": torch.tensor(True, device=hive.device)} for k in range(48)]
        hive._learn_laying()
        while hive.laying_lessons:
            hive._learn_one_clutch()
    assert opinion()[1] > before[1] + 0.1


def test_home_can_be_anywhere_so_the_overmind_has_to_look():
    worlds = [w.new_world(seed) for seed in range(24)]
    cores = np.array([s.core for s in worlds])
    assert (cores.std(0) > 15).all() and (np.ptp(cores, 0) > 60).all()
    for s in worlds:
        assert s.terrain[tuple(s.core)] == w.LAND and s.u_alive.sum() > 10


def test_one_nest_and_one_stalker_stand_out_on_the_map(hive):
    s = hive.world
    s.c_kind[:] = 0
    s.occ[s.occ < 0] = 0
    y, x = map(int, s.core)
    spot = next((y + a, x + c) for a in range(-5, 6) for c in range(-5, 6) if w._free(s, y + a, x + c))
    assert w.place_critter(s, w.STALKER, *spot, 1.0, 8.0, 0.0, 1.0)
    hive.tick()
    region = lambda p: (int(p[0]) // b.REGION, int(p[1]) // b.REGION)
    nests = hive.view[0, w.NEST_CHANNEL]
    assert nests[region(s.core)] > 0.6 and (nests > 0).sum() == 1
    assert hive.view[0, 5][region(spot)] > 0.4


def test_looking_around_works_the_same_everywhere():
    if not b.GEOMETRY:
        return
    look = b.Geometry()
    torch.nn.init.normal_(look.mix.weight)
    bias = look(torch.randn(1, b.TOKENS, b.WIDTH)).view(b.HEADS, b.TOKENS, b.TOKENS)
    assert (bias[:, 0] == 0).all() and (bias[:, :, 0] == 0).all()
    at = lambda y, x: 1 + y * b.REGIONS + x
    assert torch.equal(bias[:, at(2, 3), at(5, 9)], bias[:, at(9, 6), at(12, 12)])  # both 3 down, 6 right
    assert not torch.equal(bias[:, at(2, 3), at(5, 9)], bias[:, at(5, 9), at(2, 3)])
    assert sum(p.numel() for p in look.parameters()) < 100_000


def test_a_region_worth_visiting_pulls_from_all_sides():
    mind = b.Overmind()
    score = torch.zeros(1, 1, b.REGIONS**2)
    score[0, 0, 8 * b.REGIONS + 8] = 1
    pull = torch.nn.functional.linear(score, mind.bearing).view(b.REGIONS, b.REGIONS, 2)
    assert pull[4, 8, 0] > 0 > pull[12, 8, 0] and pull[8, 4, 1] > 0 > pull[8, 12, 1]


@pytest.mark.parametrize("overmind_on", [True, False])
def test_learner_remembers_exactly_what_drones_saw(hive, monkeypatch, overmind_on):
    """Replaying a rollout with an unchanged brain must give back the same probabilities."""
    precision = torch.get_float32_matmul_precision()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.set_float32_matmul_precision("highest")  # leave no rounding to hide a real mistake
    torch.nn.init.normal_(hive.brain.film.weight, std=0.1)  # make moods matter
    torch.nn.init.normal_(hive.brain.overmind.appeal.weight, std=0.1)
    hive.set_overmind(overmind_on)
    monkeypatch.setattr(hive, "_learn_one", lambda: hive.lessons.clear())
    assert hive.learning
    hive.recall.normal_()  # the rollout must start from the right memories, too
    while hive.rounds == 0:
        hive.tick()
    with torch.no_grad():
        t, world, m = hive.sample_t, hive.sample_u // w.MAX_UNITS, hive.studying
        assert set(world.tolist()) == {0, 1}
        stats, pos, choice, old_logp, _, _ = hive.sample
        raw, _, _ = hive.brain.overmind(m.views, m.recall)
        assert bool(m.scatter.any()) == overmind_on
        if overmind_on:
            assert torch.allclose(raw + m.scatter.flatten(0, 1), m.said.flatten(0, 1), atol=1e-4)
        moods = b.mood_at(hive._voice(raw + m.scatter.flatten(0, 1)), t // b.THOUGHT_EVERY * 2 + world, pos)
        act, sig = hive.brain(stats, moods)
        logp = act.gather(1, choice[:, :1])[:, 0] + sig.gather(1, choice[:, 1:])[:, 0]
    torch.set_float32_matmul_precision(precision)
    assert len(t) > 1000
    assert (logp - old_logp).abs().max() < 1e-4


def test_smite_ends_the_story(hive):
    hive.tick()
    s = hive.world
    i = np.flatnonzero(s.u_alive)[0]
    hive.smite(int(s.u_y[i]), int(s.u_x[i]), 1)
    assert not s.u_alive[i] and hive.recording.done[hive.t - 1, i]
    check_bodies(s)


@pytest.mark.parametrize("size", list(b.SIZES))
def test_size_roundtrip_and_perturbation(size, tmp_path):
    width, memory = b.SIZES[size]
    h = Hive(103, dreams=0, size=size)
    rates = [optimizer.param_groups[0]["lr"] for optimizer in h.optimizers]
    assert rates == [1e-3, 1.5e-4 if size in ("xl", "xxl") else 3e-4]
    assert h.brain.overmind.embed.out_features == width
    assert h.recall.shape == h.recording.recall.shape == h.studying.recall.shape == (1, b.TOKENS, memory)
    h.tick()
    h._stay_young()
    if size in ("xl", "xxl"):
        # Full checkpoints from the original XL/XXL experiments retain their Adam rate.
        h.optimizers[1].param_groups[0]["lr"] = 3e-4
    full, snapshot = tmp_path / "full.pt", tmp_path / "snapshot.pt"
    h.save(full)
    h.save_brain(snapshot)
    assert b.save_size(full) == b.save_size(snapshot) == size
    other = Hive(123, dreams=0, size=size)
    other.load(snapshot)
    assert [o.param_groups[0]["lr"] for o in other.optimizers] == rates
    assert other.world.clock[w.TICK] == 0
    assert torch.equal(other.brain.overmind.embed.weight, h.brain.overmind.embed.weight)
    other.load(full)
    assert other.optimizers[1].param_groups[0]["lr"] == 3e-4
    assert torch.equal(other.recall, h.recall)
    other.tick()
    assert other.world.clock[w.TICK] == 2
    if size != "standard":
        with pytest.raises(ValueError, match="requires a"):
            Hive(1, dreams=0).load(snapshot)


def test_save_and_load(hive, tmp_path):
    hive.set_challenge(w.TEMPEST)
    for _ in range(150):
        hive.tick()
    hive.save(tmp_path / "x.pt")
    other = Hive(99, dreams=1)
    other.load(tmp_path / "x.pt")
    assert np.array_equal(other.world.food, hive.world.food)
    assert other.world.clock[w.TICK] == 150
    assert other.world.challenge[0] == w.TEMPEST
    for p, q in zip(other.brain.parameters(), hive.brain.parameters()):
        assert torch.equal(p, q)
    assert torch.equal(other.recall, hive.recall) and other.broods == hive.broods
    assert np.array_equal(other.worlds[1].food, hive.worlds[1].food)
    for _ in range(70):
        other.tick()
    check_bodies(other.world)


def test_v13_transfer_preserves_old_columns_and_staggers_overage_survivors(tmp_path):
    hive = Hive(11, dreams=0, device="cpu")
    path = tmp_path / "legacy.pt"
    hive.world.u_age[:8] = 9000
    hive.world.counters[w.STARVED] = 12
    hive.all_known[:, -1] = .75
    hive.save(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    data["version"] = 13
    del data["last_losses"]
    old = data["worlds"][0]
    for key in ("u_max_age", "reserve", "n_inflow", "losses", "delivered", "u_owner", "e_owner", "n_role",
                "n_pull", "n_acc", "n_moving"):
        del old[key]
    for key in ("overmind.node_appeal.weight", "overmind.node_split.weight", "overmind.node_micro.weight"):
        del data["brain"][key]
    old["counters"] = old["counters"][:-1]
    keep_maps = [*range(w.STRAIN_CHANNEL + 2), *range(w.SIGHT_CHANNEL, w.AGE_CHANNEL)]
    for weights, key in ((data, "known"), (data["brain"], "overmind.embed.weight"),
                         (data["brain"], "cerebrate.conv1.weight")):
        a = weights[key]
        weights[key] = torch.cat((a[:, keep_maps], a[:, w.N_CHANNELS:]), 1)
    g = data["brain"]["overmind.embed_hive.weight"]
    keep_g = [*range(17), 17, 18, 17 + w.STRAINS, 17 + w.STRAINS + 1, *range(17 + 2 * w.STRAINS, 17 + 2 * w.STRAINS + 2 * w.N_TRAITS)]
    data["brain"]["overmind.embed_hive.weight"] = g[:, keep_g]
    data["brain"]["overmind.split.weight"] = data["brain"]["overmind.split.weight"][:4]
    data["brain"]["overmind.micro_split.weight"] = data["brain"]["overmind.micro_split.weight"][:8]
    data["brain"]["overmind.strain.weight"] = data["brain"]["overmind.strain.weight"].new_zeros(4, b.WIDTH)
    data["brain"]["overmind.strain.bias"] = data["brain"]["overmind.strain.bias"].new_zeros(4)
    keep_m = [*range(b.MOODS + 6), *range(b.MOODS + 2 + 2 * w.STRAINS, b.MOODS + 6 + 2 * w.STRAINS)]
    data["moods"] = data["moods"][:, keep_m]
    for key in ("cerebrate.film1.weight", "cerebrate.film2.weight"):
        data["brain"][key] = data["brain"][key][:, keep_m]
    data["brain"]["cerebrate.head.weight"] = data["brain"]["cerebrate.head.weight"][keep_m]
    data["brain"]["cerebrate.head.bias"] = data["brain"]["cerebrate.head.bias"][keep_m]
    data["seer"]["net.0.weight"] = data["seer"]["net.0.weight"][:, :15]
    data["seer"]["senses"] = data["seer"]["senses"][:, :, :15]
    torch.save(data, path)
    assert b.save_size(path) == "standard"
    hive.load(path)
    s = hive.world
    assert s.counters[w.STARVED] == 12 and not s.counters[w.AGED_OUT]
    grace = s.u_max_age[:8] - s.u_age[:8]
    assert min(grace) >= w.REPLACEMENT_WINDOW and max(grace) <= w.YEAR // 4 and np.ptp(grace) > 0
    assert (hive.all_known[:, -1] == .75).all()
    for key in ("overmind.embed.weight", "cerebrate.conv1.weight"):
        weight = hive.brain.state_dict()[key]
        assert not weight[:, w.STRAIN_CHANNEL + 2:w.SIGHT_CHANNEL].any()
        assert not weight[:, w.AGE_CHANNEL:w.N_CHANNELS].any()
        assert torch.equal(weight[:, w.N_CHANNELS:], data["brain"][key][:, 25:])
    hive.pool.shutdown()


def test_weather_changes_food_and_energy_and_can_be_disabled():
    s = empty_field()
    mid = w.SIZE // 2
    s.clock[w.TICK] = 2000
    s.blooms[:, 0], s.blooms[:, 1], s.blooms[:, 4], s.blooms[:, 5] = mid, 30, 500, 2000
    w.set_challenge(s, w.TEMPEST)
    assert s.weather[0, mid, 30] == 1 and s.weather[0, mid, 100] == 0
    assert s.weather[1, mid, 0] == 1
    s.food[:] = 0.3
    s.fertility[:] = 1
    w._land_lives(s)
    assert s.food[mid, 30] > s.food[mid, 100]
    assert w.seed_drone(s, mid, 100)
    initial = s.u_energy[0]
    act(s, 0, w.ATTACK)
    upkeep = w.trait_upkeep(*s.u_traits[0])
    assert initial - s.u_energy[0] == pytest.approx(upkeep + w.ATTACK_COST + w.STORM_COST, abs=1e-6)
    w.set_challenge(s, w.CLASSIC)
    assert not s.weather.any()


def test_blooms_are_not_on_a_schedule():
    """Two worlds with the same map and clock must still get different weather."""
    a, b_ = w.new_world(4), w.new_world(4)
    reward, done, idle = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_), np.zeros(w.MAX_UNITS, np.int64)
    for s, seed in ((a, 1), (b_, 2)):
        w.seed_rng(seed)
        s.clock[w.TICK] = 2000
        for _ in range(3000):
            w.step(s, idle, idle, reward, done)
    assert np.abs(a.weather - b_.weather).max() > 0.5


def test_haul_store_lay_and_hatch():
    s = empty_field()
    y, x = map(int, s.core)
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, np.bool_), y, x + 4, w.WORKER, 7, 0)
    cap = w.trait_cargo(w.WORKER, s.u_traits[0, w.T_HAUL])
    s.food[y, x + 4] = 1.0
    for _ in range(4):
        assert act(s, 0, w.GATHER) > 0
    assert s.u_cargo[0] == pytest.approx(w.PLANT_VALUE) and s.food[y, x + 4] == 0
    s.meat[y, x + 4] = 1.5
    while s.u_cargo[0] < cap - 1e-5:
        assert act(s, 0, w.GATHER) > 0
    assert s.u_cargo[0] == pytest.approx(cap) and s.store[0] == 0
    there = act(s, 0, w.LEFT)
    back = act(s, 0, w.RIGHT)
    assert there > 0 and there + back == pytest.approx(0, abs=1e-6)  # pacing earns nothing
    act(s, 0, w.LEFT)
    assert act(s, 0, w.LEFT) >= w.REWARD_DELIVER * cap
    assert s.u_cargo[0] == 0 and s.store[0] == pytest.approx(cap)
    assert s.ledger[7, 0] == pytest.approx(cap)  # and its clutch gets the credit

    s.store[0] = 10
    seen = np.ones((w.SIZE, w.SIZE), np.bool_)
    assert w.lay(s, w.WORKER, y // 8, x // 8, 8, seen, 9) == w.CLUTCH
    assert 10 - s.store[0] == pytest.approx(s.ledger[9, 1]) and s.ledger[9, 1] >= w.CLUTCH
    acted = np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(100):
        w._brood_lives(s, acted)
    assert s.counters[w.HATCHED] == 0  # incubation takes time
    for _ in range(200):
        w._brood_lives(s, acted)
    assert s.counters[w.HATCHED] == w.CLUTCH and (s.u_brood[s.u_alive] == 9).sum() == w.CLUTCH
    check_bodies(s)


def test_crowding_and_distance_make_placement_matter():
    s = empty_field()
    y, x = map(int, s.core)
    assert w.egg_cost(s, w.WORKER, y, (x + 40) % w.SIZE) > 1.5 * w.egg_cost(s, w.WORKER, y, x)
    w._add_egg(s, w.WORKER, 5, 5, 150.0, 0)
    for k in range(9):
        w._add_egg(s, w.WORKER, 50 + k // 3, 50 + k % 3, 150.0, 0)
    w._brood_lives(s, np.zeros(w.MAX_UNITS, np.bool_))
    assert s.e_left[0] < s.e_left[1]


def test_fighters_live_on_meat_and_win_in_groups():
    s = empty_field()
    assert w.seed_drone(s, 10, 10, w.FIGHTER)
    s.food[10, 10] = 1
    s.u_energy[0] = 0.5
    s.store[0] = 20
    assert act(s, 0, w.EAT) == 0 and act(s, 0, w.GATHER) == 0  # can't graze, and home is far
    s.meat[10, 10] = 1
    assert act(s, 0, w.EAT) > 0

    def survivors(count, luck):
        s = empty_field()
        w.seed_rng(luck)  # making a world resets the dice
        s.blooms[0, 0], s.blooms[0, 1] = 60, 60
        assert w.place_critter(s, w.GUARDIAN, 60, 60, 0.6, 6.0, 1.0, 1.0)
        for k in range(count):
            assert w.seed_drone(s, 59 + k // 3 * 2, 59 + k % 3, w.FIGHTER)
        r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
        for _ in range(60):
            for i in np.flatnonzero(s.u_alive):
                w._unit_act(s, i, w.ATTACK, 0, r)
            if s.c_kind[0]:
                w._guardian_act(s, 0, r, d)
        return s.u_alive.sum(), s.c_kind[0] == w.NONE

    alone = [survivors(1, luck) for luck in range(20)]
    pack = [survivors(4, luck) for luck in range(20)]
    assert sum(won for _, won in alone) < 5
    assert sum(won for _, won in pack) == 20 and np.mean([left for left, _ in pack]) > 3


def test_outposts_extend_the_hive_and_wither_unpaid():
    s = empty_field()
    s.store[0] = 20
    s.clock[w.OUTPOSTS_ON] = 1
    seen = np.ones((w.SIZE, w.SIZE), np.bool_)
    options = w.lay_options(s, seen, 8)
    home = tuple(int(c) // 8 for c in s.core)
    assert options[w.WORKER][home] and not options[w.OUTPOST][home]
    assert options[w.FIGHTER][home]  # hunters are welcome from the start
    ry, rx = map(int, np.argwhere(options[w.OUTPOST])[0])
    assert w.lay(s, w.OUTPOST, ry, rx, 8, seen, 3) == 1
    for _ in range(310):
        w._brood_lives(s, np.zeros(w.MAX_UNITS, np.bool_))
    assert s.n_alive.sum() == 2
    ny, nx = int(s.n_y[1]), int(s.n_x[1])
    assert w.seed_drone(s, ny, nx)
    s.u_cargo[0], before = 1.0, s.store[0]
    act(s, 0, w.EAT)
    assert s.store[0] > before and s.ledger[3, 0] > 0
    s.store[0] = 0
    for _ in range(int(w.OUTPOST_HP / 0.02) + 20):
        w._outposts_live(s)
    assert s.n_alive.sum() == 1 and s.counters[w.LOST_OUTPOSTS] == 1


def test_laying_decisions_are_judged_and_learned(hive):
    """Only legal choices are made, and a clutch's payback reaches the laying heads."""
    mind = hive.brain.overmind
    before = [p.clone() for p in (*mind.where.parameters(), mind.recall.weight_hh_l0)]
    for _ in range(b.LEADUP + 90):
        for s in hive.worlds:
            s.store[0] = 20
        for _ in range(b.THOUGHT_EVERY):
            hive.tick()
    decisions = [d for pending in hive.pending for d in pending]
    assert decisions and all(d["may_wait"] if d["kind"] == b.WAIT else d["legal"][d["kind"], d["region"]]
                             for d in decisions)
    for s in hive.worlds:
        s.clock[w.TICK] += b.JUDGE_AFTER
    rounds = hive.brood_rounds
    hive._judge()
    assert hive.brood_rounds == rounds + 1 and not hive.judged
    while hive.laying_lessons:
        hive._learn_one_clutch()
    assert not torch.equal(mind.where.weight, before[0])
    assert not torch.equal(mind.recall.weight_hh_l0, before[2])  # memory learns from eggs as well


def test_overmind_only_sees_where_the_hive_is(hive):
    s = hive.world
    mid = w.SIZE // 2
    s.u_alive[:] = False
    s.occ[:] = 0
    s.clock[w.TICK] = 2000
    s.blooms[:, 0], s.blooms[:, 1], s.blooms[:, 4], s.blooms[:, 5] = mid, mid, 500, 2000
    hive.set_challenge(w.TEMPEST)
    s.terrain[mid, mid] = w.LAND
    assert w.seed_drone(s, mid, mid)
    hive.tick()
    storm = b.KNOWN + 1
    assert hive.view[0, storm, mid // b.REGION, mid // b.REGION] > 0
    assert hive.view[0, storm, mid // b.REGION, 1] == 0  # storm present, nobody there
    hive.moods[:, b.MOODS + 1::2] = -1  # everyone, go left
    ids, live, quiet = hive.compare_actions()
    assert len(ids) and (live[:, w.LEFT] > quiet[:, w.LEFT]).all()
    hive.set_overmind(False)
    _, live, quiet = hive.compare_actions()
    assert np.allclose(live, quiet) and s.clock[w.TICK] == 2001


def test_old_saves_are_refused_not_mangled(hive, tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"brain": {}, "rounds": 1}, path)
    assert b.save_version(path) == 1
    with pytest.raises(ValueError):
        hive.load(path)


def test_only_useful_actions_are_offered(hive):
    s = hive.world
    s.u_alive[:] = False
    s.c_kind[:] = s.occ[:] = 0
    s.terrain[:] = w.LAND
    s.elevation[:] = 0.5
    s.food[:] = s.meat[:] = 0
    y, x = 20, 20
    assert w.seed_drone(s, y, x)
    p = hive.explain(0)[0]
    assert p[w.EAT] == p[w.ATTACK] == p[w.GATHER] == 0 and min(p[w.UP:w.RIGHT + 1]) > 0
    s.food[y, x] = 1
    assert w.place_wild_critter(s, w.STALKER, y + 1, x)
    assert min(hive.explain(0)[0]) > 0
    s.u_kind[0] = w.FIGHTER  # fighters neither graze nor haul
    p = hive.explain(0)[0]
    assert p[w.EAT] == p[w.GATHER] == 0 and p[w.ATTACK] > 0


def test_guards_are_thanked_only_when_they_made_the_difference():
    def scene(fighter, helpers, hungry=True):
        s = empty_field()
        w._add_egg(s, w.WORKER, 20, 20, 150.0, 5)
        assert w.place_critter(s, w.STALKER, 20, 24, 1.0, 8.0, 0.0, 0.5 if hungry else 1.3)
        for y, x in ((19, 18), (21, 18), (20, 17))[:helpers]:
            assert w.seed_drone(s, y, x)
        if fighter:
            assert w.seed_drone(s, 20, 18, w.FIGHTER)
            s.u_brood[np.flatnonzero(s.u_kind)[0]] = 9
        r = np.zeros(w.MAX_UNITS, np.float32)
        w._stalker_act(s, 0, r, np.zeros(w.MAX_UNITS, np.bool_))
        return s.ledger[9, 0], r.sum()

    value, felt = scene(True, 1)
    assert value == pytest.approx(w.GUARD_VALUE) and felt == pytest.approx(w.REWARD_GUARD)
    assert scene(True, 1, hungry=False) == (0, 0)  # no threat, no thanks
    assert scene(True, 3) == (0, 0)  # the workers alone were enough
    assert scene(False, 3) == (0, 0)


def test_a_dead_clutch_is_judged_at_once(hive):
    s = hive.world
    for _ in range(b.LEADUP + 40):
        s.store[0] = 20
        for _ in range(b.THOUGHT_EVERY):
            hive.tick()
    laid = [d for d in hive.pending[0] if d["kind"] != b.WAIT]
    waits = len(hive.saving[0])  # these still hope for a clutch
    assert laid and w.living_broods(s)[laid[0]["brood"]]
    for i in np.flatnonzero(s.e_alive):
        w._remove_egg(s, i)
    s.u_brood[:] = s.n_brood[:] = 0
    judged = len(hive.judged)
    hive.brood_rounds = 0
    hive._judge()
    assert len(hive.pending[0]) == waits
    assert hive.brood_rounds == 1 or len(hive.judged) - judged >= len(laid) - 1


def test_starving_young_costs_the_clutch():
    s = empty_field()
    for k, energy in enumerate((0.001, 0.5)):
        assert w.seed_drone(s, 20, 20 + 5 * k)
        s.u_brood[k], s.u_energy[k] = k + 1, energy
    idle = np.zeros(w.MAX_UNITS, np.int64)
    w.step(s, idle, idle, np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_))
    assert not s.u_alive[0] and s.u_alive[1]
    assert s.ledger[1, 0] < -0.9 * w.STARVE_LOSS and s.ledger[2, 0] > 0


def test_looped_thinking_stays_steady_and_uses_every_part():
    thinker = b.LoopedThinker()
    x = torch.randn(2, b.TOKENS, b.WIDTH)
    start = thinker.gather(1, [x, 3 * x], [thinker.key(x)] * 2)
    assert torch.allclose(start, 2 * x, atol=1e-5)  # a newborn weighs every pass equally
    thinker(100 * x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in thinker.parameters())
    assert thinker.queries.grad[1:].abs().sum() > 0


def test_forecasts_feed_the_next_thought(hive):
    for _ in range(3 * b.THOUGHT_EVERY):
        hive.tick()
    told, wrong = hive.forecast.copy(), hive.surprise.copy()
    for _ in range(b.THOUGHT_EVERY):
        hive.tick()
    channels = hive.view[:, b.KNOWN + 2 + 13:b.KNOWN + 2 + 17, 0, 0].cpu().numpy()
    assert np.allclose(channels, np.concatenate([told, wrong], 1), atol=1e-4)
    assert int(hive.seer.written) == 4


def test_seer_learns_to_see_winter_coming():
    """In a world that empties every winter, summer must come to look ominous."""
    torch.manual_seed(0)
    seer = b.Seer(2)
    year = w.YEAR // b.THOUGHT_EVERY

    def moment(k):
        phase = 2 * np.pi * (k % year) / year
        senses = np.zeros((2, seer.SENSES))
        senses[:, 0], senses[:, 1] = np.sin(phase), np.cos(phase)
        return senses, np.full(2, 2.0 if k % year < year // 2 else 0.4)

    lived = moment(0)[1]
    for k in range(4 * year):
        senses, now = moment(k)
        seer.forecast(senses, lived)
        lived = now
        if k % 8 == 0:
            seer.study()
    seen = {k: seer.net(torch.from_numpy(moment(k)[0]).float())[0, 0].item() for k in (0, year // 2 - 5, year - 5)}
    assert seen[year // 2 - 5] < 1.0 < 1.4 < seen[0]  # crowded now, but it knows
    assert seen[year - 5] > 1.2  # and hope in the depth of winter


def test_hindsight_blames_choices_made_before_a_collapse(hive):
    calm = np.full((2, 2), 1.0)
    for lived, now in ((1.0, calm), (1.0, calm), (0.2, calm * [0.3, 0.6]), (0.2, calm * [0.2, 0.5])):
        hive._foresee(now, np.array([lived, 1.0]))
    assert hive._hindsight(0, 0) < -0.3  # the choice made while all looked well gets the bill
    assert hive._hindsight(1, 0) < -0.3 and hive._hindsight(0, 2) < 0
    assert hive._hindsight(0, 3) == pytest.approx(0)
    assert (hive.surprise[0] < 0).all()


def test_a_loud_shared_thought_cannot_drown_the_regions():
    """The failure that once made a hive place its eggs at random."""
    mind = b.Overmind()
    views = torch.randn(1, 2, b.OVERMIND_CHANNELS, b.REGIONS, b.REGIONS)
    torch.nn.init.normal_(mind.where.weight)
    shout = torch.randn(1, 1, b.RECALL) * 100  # every region remembers the same loud thing
    spread = []
    for recall in (torch.zeros(2, b.TOKENS, b.RECALL), shout.expand(2, b.TOKENS, -1)):
        _, (_, where, *_), _ = mind(views, recall)
        spread.append(where.std(-1).mean().item())
    assert spread[1] > 0.5 * spread[0]


def verdict(hive, kind, tick, brood=0):
    return {"tick": tick, "thought": 0, "world": 0, "brood": brood, "kind": kind}


def test_waiting_is_worth_what_the_savings_later_earned(hive, monkeypatch):
    monkeypatch.setattr(b, "BROOD_BATCH", 10**9)
    hive.tick()
    s = hive.world
    s.clock[w.TICK] = 5000
    early, late = verdict(hive, b.WAIT, 3000), verdict(hive, b.WAIT, 4000)
    clutch = verdict(hive, w.WORKER, 4000, brood=9)
    clutch["savers"] = [early, late]
    s.ledger[9] = 6.0, 2.0
    hive.pending[0].extend((early, late, clutch))
    hive._judge()
    assert clutch["outcome"] == pytest.approx(2) and late["outcome"] == pytest.approx(2)
    assert early["outcome"] == pytest.approx(3 * b.HASTE - 1)  # a delay costs a little, nothing more
    assert not hive.pending[0]


def test_it_cannot_starve_the_hive_of_eggs_forever(hive, monkeypatch):
    s, layings = hive.world, []
    monkeypatch.setattr(hive, "_place", lambda k, *_: layings.append((k, int(s.clock[w.TICK]))))
    with torch.no_grad():
        hive.brain.overmind.what.bias[b.WAIT] = 50  # it would starve itself, given the choice
    for _ in range(20):
        s.store[0] = w.STORE_CAP
        hive.tick()
    assert not any(k == 0 for k, _ in layings)
    hive.last_laid[0] = s.clock[w.TICK] - b.LONGEST_FAST
    for _ in range(20):
        s.store[0] = w.STORE_CAP
        hive.tick()
    assert any(k == 0 for k, _ in layings)


def test_regions_get_credit_from_the_drones_that_listened():
    pos = torch.tensor([[20, 20], [100, 60]])
    thought = torch.tensor([0, 1])
    credit, listeners = b.credit_regions(torch.tensor([2.0, -1.0]), thought, pos, 2)
    assert credit.sum((1, 2)).tolist() == pytest.approx([2, -1]) and listeners.sum().item() == pytest.approx(2)
    # Exactly the weights the drones listened with.
    moods = torch.randn(2, 1, b.REGIONS, b.REGIONS)
    heard = b.mood_at(moods, thought, pos)[:, 0]
    assert (moods[:, 0] * credit).sum((1, 2)).tolist() == pytest.approx((heard * torch.tensor([2.0, -1.0])).tolist(), abs=1e-5)


def test_the_voice_learns_from_trials(hive, monkeypatch):
    """If loaded workers do better wherever they are pushed right, the Overmind should call them right."""
    monkeypatch.setattr(hive, "_learn_one", lambda: hive.lessons.clear())
    while hive.rounds == 0:
        hive.tick()
    m, group = hive.studying, torch.arange(2, device=hive.device)
    hive.listened[:] = True
    hive.voice_credit[:] = 0
    hive.voice_credit[:, 1] = m.scatter.flatten(0, 1)[:, b.MOODS + 1] / b.SCATTER
    raw = (m.said - m.scatter).flatten(0, 1).clone().requires_grad_()
    hive._voice_loss(raw, group).backward()
    push = -raw.grad.mean((0, 2, 3))
    assert push.argmax() == b.MOODS + 1 and push.max() > 5 * push.abs().median()
    assert push[b.MOODS + 2:].abs().max() == 0  # nobody else has anything to learn from this


def test_training_wheels_come_off():
    praise = []
    for tick in (0, 20_000, 40_000):
        s = empty_field()
        s.clock[w.TICK] = tick
        y, x = map(int, s.core)
        assert w.seed_drone(s, y, x + 6)
        s.meat[y, x + 6] = 1
        picked = act(s, 0, w.GATHER) / s.u_cargo[0]
        step = act(s, 0, w.LEFT) / s.u_cargo[0]
        assert step + act(s, 0, w.RIGHT) / s.u_cargo[0] == pytest.approx(0, abs=1e-6)  # pacing never pays
        praise.append((picked, step))
    young, growing, grown = praise
    assert grown == pytest.approx((w.REWARD_GATHER, w.REWARD_HOMEWARD), rel=1e-3)
    assert young[0] > growing[0] > grown[0] and young[1] > growing[1] > grown[1]


def test_workers_eat_meat_and_snack_above_reserve():
    s = empty_field()
    assert w.seed_drone(s, 20, 20, w.WORKER)
    s.u_energy[0] = 0.2
    s.meat[20, 20] = 0.5
    assert w._within_reach(s, 0)[0]
    before = s.u_energy[0]
    assert act(s, 0, w.EAT) > 0 and s.u_energy[0] > before + 0.05 and s.meat[20, 20] < 0.5
    # Pantry snacking opens above RESERVE (3.0)
    y, x = map(int, s.core)
    assert w.seed_drone(s, y, x + 1, w.FIGHTER)
    s.u_energy[1] = 0.5
    s.store[0] = w.RESERVE + 2.0
    assert w._within_reach(s, 1)[0] and act(s, 1, w.EAT) > 0 and s.store[0] < w.RESERVE + 2.0


def test_meat_stands_out_and_transient_memories_fade(hive):
    s = hive.world
    s.u_alive[:] = False
    s.occ[:] = 0
    s.meat[:] = 0
    s.c_kind[:] = 0
    s.n_alive[1:] = False
    # Place a Harvester on guaranteed mainland outside Core's vision looking at a fresh behemoth carcass
    cy, cx = map(int, s.core)
    my, mx = min(w.SIZE - 8, cy + 12), min(w.SIZE - 8, cx + 12)
    s.terrain[my - 1:my + 2, mx - 1:mx + 4] = w.LAND
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, np.bool_), my, mx, w.WORKER, 0, 0)
    w._drop_meat(s, my, mx + 2, w.CRITTER_MEAT[w.BEHEMOTH])
    hive.all_known.zero_()
    hive._think(hive._survey())
    meat_val = float(hive.view[0, 2, my // b.REGION, (mx + 2) // b.REGION])
    assert meat_val > 1.0  # carcass lights up in SINGLES instead of vanishing
    # Move the drone far away: unseen carcass fades while nest stays remembered
    s.occ[my, mx] = 0
    far_y, far_x = (my + 80) % w.SIZE, (mx + 80) % w.SIZE
    s.u_y[0], s.u_x[0] = far_y, far_x
    s.occ[far_y, far_x] = 1
    for _ in range(30):
        hive._think(hive._survey())
    assert float(hive.view[0, 2, my // b.REGION, (mx + 2) // b.REGION]) < meat_val * 0.80
    assert float(hive.view[0, w.NEST_CHANNEL, cy // b.REGION, cx // b.REGION]) > 0.5


def test_scouts_see_further_and_drones_feel_packmates(hive):
    s = hive.world
    s.u_alive[:] = False
    s.occ[:] = 0
    s.n_alive[:] = False
    # Low sight -> VIEW (5); medium sight -> MED_VIEW (7); high sight -> FAR_VIEW (10)
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, np.bool_), 40, 40, w.WORKER, 0, 0, 0.2, 0.2, 0.2, 0.1)
    seen_lo = hive._remember(hive._survey())[0, 0].cpu().numpy()
    assert seen_lo[40, 40 + w.VIEW] > 0 and seen_lo[40, 40 + w.MED_VIEW] == 0
    s.u_traits[0, w.T_SIGHT] = 0.5
    seen_md = hive._remember(hive._survey())[0, 0].cpu().numpy()
    assert seen_md[40, 40 + w.MED_VIEW] > 0 and seen_md[40, 40 + w.FAR_VIEW] == 0
    s.u_traits[0, w.T_SIGHT] = 0.9
    seen_hi = hive._remember(hive._survey())[0, 0].cpu().numpy()
    assert seen_hi[40, 40 + w.FAR_VIEW] > 0

    # Packmate and trait senses
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, np.bool_), 40, 41, w.FIGHTER, 0, 0, 0.8, 0.7, 0.3, 0.2)
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, np.bool_), 41, 40, w.FIGHTER, 0, 1, 0.4, 0.9, 0.2, 0.1)
    stats = np.zeros((w.MAX_UNITS, w.N_STATS), np.float32)
    w.feel(s, stats)
    assert stats[0, w.ALLIES_NEAR] == pytest.approx(2 / 4.0)
    assert stats[0, w.FIGHTERS_NEAR] == pytest.approx(2 / 3.0)
    assert stats[0, w.TRAIT_SENSE + w.T_SIGHT] == pytest.approx(0.9)
    assert stats[1, w.TRAIT_SENSE + w.T_BITE] == pytest.approx(0.8)


def test_morph_split_is_zero_mean(hive):
    om = hive.brain.overmind
    with torch.no_grad():
        om.split.weight.normal_(0, 0.2)
        om.micro_split.weight.normal_(0, 0.2)
        om.appeal.weight.zero_()
        om.micro_base.weight.zero_()
    views = torch.randn(1, 2, b.OVERMIND_CHANNELS, b.REGIONS, b.REGIONS, device=hive.device)
    views[:, :, 0] = 0.0  # open land so the ocean edge clamp does not clip interior splits
    recall = torch.zeros(2, b.TOKENS, b.RECALL, device=hive.device)
    with torch.no_grad():
        raw, _, _ = om(views, recall)
    calls = raw[:, b.MOODS:].view(2, b.CALLS, 2, b.REGIONS, b.REGIONS)[..., 1:-1, 1:-1]
    # With base appeal and micro_base = 0, brood splits sum to zero on open land (TF32 tol)
    assert calls[:, 1:1 + w.STRAINS].mean(1).abs().max().item() < 2e-4
    assert calls[:, 1 + w.STRAINS:b.DRONE_CALLS].mean(1).abs().max().item() < 2e-4


def test_superlinear_trait_costs_and_micro_residuals(hive):
    # Maxing all traits costs >3x a lean egg and burns >2x upkeep (anti-generalist pressure)
    lean = w.trait_egg_cost(w.WORKER, 0.0, 0.0, 0.1, 0.1)
    maxed = w.trait_egg_cost(w.WORKER, 1.0, 1.0, 1.0, 1.0)
    assert maxed > 3 * lean
    assert w.trait_upkeep(1.0, 1.0, 1.0, 1.0) > 2 * w.trait_upkeep(0.0, 0.0, 0.1, 0.1)
    # Sharp local micro residual acts per-region even when appeal = 0
    om = hive.brain.overmind
    with torch.no_grad():
        om.appeal.weight.zero_()
        om.split.weight.zero_()
        om.micro_base.weight.normal_(0, 0.3)
    views = torch.randn(1, 1, b.OVERMIND_CHANNELS, b.REGIONS, b.REGIONS, device=hive.device)
    recall = torch.zeros(1, b.TOKENS, b.RECALL, device=hive.device)
    with torch.no_grad():
        raw, _, _ = om(views, recall)
    calls = raw[0, b.MOODS:].view(b.CALLS, 2, b.REGIONS, b.REGIONS)
    assert calls.abs().mean().item() > 0.05


def test_overmind_learns_custom_egg_traits(hive):
    """High-Haul clutches pay well, low-Haul pay poorly: Overmind shifts Haul trait mean upward."""
    for _ in range(b.LEADUP + 2):
        for _ in range(b.THOUGHT_EVERY):
            hive.tick()
    views, recall = [view for view, _ in hive.album], hive.album[0][1]
    legal = torch.ones(w.N_BROODS, b.REGIONS**2, dtype=torch.bool, device=hive.device)

    def mean_haul():
        with torch.no_grad():
            _, laying, _ = hive.brain.overmind(torch.stack(views)[:, :1].float(), recall[:1].float(), last=True)
        return laying[4][0, 5, 0].sigmoid()[w.T_HAUL].item(), laying[4][0, 5, 0], laying[5][0]

    before, _, _ = mean_haul()
    for _ in range(12):
        _, mu, std = mean_haul()
        batch = []
        for k in range(48):
            hi = k % 2 == 0
            tz = mu.detach().clone()
            tz[w.T_HAUL] = mu[w.T_HAUL].detach() + (1.0 if hi else -1.0)
            tlp = (-0.5 * ((tz - mu.detach()) / std.detach()).square() - std.detach().log() - 0.5 * np.log(2 * np.pi)).sum()
            batch.append({
                "kind": w.WORKER, "region": 5, "strain": 0, "strain_logp": torch.tensor(-0.7, device=hive.device),
                "what_logp": torch.tensor(-1.4, device=hive.device), "where_logp": torch.tensor(-5.5, device=hive.device),
                "trait_z": tz, "trait_logp": tlp, "worth": torch.tensor(0.0, device=hive.device),
                "outcome": 2.5 if hi else -0.5, "foresight": 0.0, "world": 0, "views": views, "recall": recall,
                "legal": legal, "may_wait": torch.tensor(True, device=hive.device),
            })
        hive.judged = batch
        hive._learn_laying()
        while hive.laying_lessons:
            hive._learn_one_clutch()
    after, _, _ = mean_haul()
    assert after > before + 0.08


def test_overmind_sees_cargo_injuries_casualties_and_combat(hive):
    """Swarm awareness: cargo, wounds, recent casualties, and combat hits all reach the Overmind."""
    s = hive.world
    alive = np.flatnonzero(s.u_alive & (s.u_kind == w.WORKER))
    hive._think(hive._survey())
    base_cargo = hive.view[0, w.CARGO_CHANNEL].sum().item()
    base_hurt = hive.view[0, w.HURT_CHANNEL].sum().item()
    base_cas = hive.view[0, w.CASUALTY_CHANNEL].sum().item()
    base_com = hive.view[0, w.COMBAT_CHANNEL].sum().item()

    # Fill cargo and wound living workers — Overmind must see both immediately.
    s.u_cargo[alive] = 0.8
    s.u_hp[alive] *= 0.2
    hive._think(hive._survey())
    assert hive.view[0, w.CARGO_CHANNEL].sum().item() > base_cargo + 0.5
    assert hive.view[0, w.HURT_CHANNEL].sum().item() > base_hurt + 0.5

    # Combat hit + drone casualty must light up COMBAT_CHANNEL and CASUALTY_CHANNEL.
    u = int(alive[0])
    uy, ux = int(s.u_y[u]), int(s.u_x[u])
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if w._free(s, uy + dy, ux + dx):
            assert w.place_wild_critter(s, w.GRAZER, uy + dy, ux + dx)
            act(s, u, w.ATTACK)
            break
    reward = np.zeros(w.MAX_UNITS, np.float32)
    done = np.zeros(w.MAX_UNITS, np.bool_)
    w._kill_unit(s, int(alive[1]), reward, done, w.HUNTED)
    hive._think(hive._survey())
    assert hive.view[0, w.COMBAT_CHANNEL].sum().item() > base_com + 0.1
    assert hive.view[0, w.CASUALTY_CHANNEL].sum().item() > base_cas + 0.1


def test_human_colony_lifecycle_alarm_and_sack():
    """Human colonies build gated palisades, haul food, sound alarms on attack, and spill plunder when sacked."""
    s = empty_field(9)
    s.food[:] = 0.8
    cy, cx = (25, 25) if not w._near_core(s, 25, 25, 20) else (100, 100)
    assert w.found_colony_at(s, cy, cx)
    assert s.colonies[0, 0] == 1.0
    # Compact 5x5 corner palisade walls exist, while all four cardinal gates remain open land.
    assert s.terrain[cy - 2, cx - 2] == w.WALL and s.terrain[cy + 2, cx + 2] == w.WALL
    assert s.terrain[cy - 2, cx] == w.LAND and s.terrain[cy + 2, cx] == w.LAND
    assert s.terrain[cy, cx - 2] == w.LAND and s.terrain[cy, cx + 2] == w.LAND
    assert w.count_critters(s, w.CAMP) == 1
    assert w.count_critters(s, w.SETTLER) == 2 and w.count_critters(s, w.SOLDIER) == 2

    # Settlers harvest food and grow the camp economy (stockpile + newly trained humans).
    start_store = float(s.colonies[0, 3])
    actions = np.zeros(w.MAX_UNITS, np.int64)
    signals = np.zeros(w.MAX_UNITS, np.int64)
    reward, done = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    for _ in range(180):
        w.step(s, actions, signals, reward, done)
    trained_value = ((w.count_critters(s, w.SETTLER) - 2) * w.COLONY_SETTLER_COST
                     + (w.count_critters(s, w.SOLDIER) - 1) * w.COLONY_SOLDIER_COST)
    assert s.colonies[0, 3] + trained_value > start_store + 0.5

    # Attacking the camp triggers the alarm, spills chip meat, and sacking collapses the palisade & bursts plunder.
    for yy in range(cy - 2, cy + 3):
        for xx in range(cx - 2, cx + 3):
            if (yy, xx) != (cy, cx) and s.occ[yy, xx] < 0:
                s.c_kind[-s.occ[yy, xx] - 1] = w.NONE
                s.occ[yy, xx] = 0
    assert w.seed_drone(s, cy - 1, cx, w.FIGHTER)
    f = int(s.occ[cy - 1, cx] - 1)
    s.u_traits[f, w.T_BITE] = 1.0
    camp_id = int(-s.occ[cy, cx] - 1)
    s.colonies[0, 3] = 8.0
    s.meat[:] = 0
    r_hit = act(s, f, w.ATTACK)
    assert r_hit > 0
    assert s.colonies[0, 4] == w.COLONY_ALARM_TICKS
    assert s.meat[cy - 1:cy + 2, cx - 1:cx + 2].sum() > 0

    s.c_hp[camp_id] = 0.2
    r_sack = act(s, f, w.ATTACK)
    assert r_sack >= w.REWARD_KILL[w.CAMP]
    assert s.counters[w.CAMPS_SACKED] == 1
    assert s.colonies[0, 0] == 0
    assert s.terrain[cy - 2, cx - 2] == w.LAND and s.terrain[cy + 2, cx + 2] == w.LAND
    assert s.meat[cy - 1:cy + 2, cx - 1:cx + 2].sum() > 10.0
    check_bodies(s)


def test_gru_guardrail_bounds_recurrent_spectral_norm():
    """XL uses decoupled weight decay on GRU recall weights and caps W_hh spectral norm below runaway."""
    h = Hive(11, dreams=0, size="xl")
    groups = h.optimizers[1].param_groups
    assert len(groups) == 2 and groups[1]["weight_decay"] == b.RECALL_WEIGHT_DECAY
    whh = h.brain.overmind.recall.weight_hh_l0
    H = whh.shape[1]
    with torch.no_grad():
        whh.mul_(4.0)
    assert float(torch.linalg.matrix_norm(whh[2 * H:].detach().float(), 2)) > 3.5
    h._stabilize_recall()
    assert float(torch.linalg.matrix_norm(whh[2 * H:].detach().float(), 2)) <= b.RECALL_N_CAP + 1e-4
    assert float(torch.linalg.matrix_norm(whh[:H].detach().float(), 2)) <= b.RECALL_GATE_CAP + 1e-4
    assert float(torch.linalg.matrix_norm(whh[H:2 * H].detach().float(), 2)) <= b.RECALL_GATE_CAP + 1e-4


def test_elevation_gives_high_ground_combat_vision_and_fertility_gradient(hive):
    """Lowlands are more fertile than highlands; high ground boosts combat damage, sight, and climb cost."""
    s = w.new_world(21)
    land = s.terrain == w.LAND
    low = land & (s.elevation < 0.30)
    high = land & (s.elevation > 0.70)
    assert low.any() and high.any()
    assert s.fertility[low].mean() > s.fertility[high].mean() * 1.4

    # High-ground combat deals more damage downhill than uphill.
    f = empty_field(22)
    f.elevation[30, 30] = 0.90
    f.elevation[30, 31] = 0.10
    assert w.elev_combat_mult(f, 30, 30, 30, 31) > 1.25
    assert w.elev_combat_mult(f, 30, 31, 30, 30) < 0.80
    assert w.seed_drone(f, 30, 30, w.FIGHTER)
    assert w.place_wild_critter(f, w.BEHEMOTH, 30, 31)
    u = int(f.occ[30, 30] - 1)
    j = int(-f.occ[30, 31] - 1)
    hp_before = float(f.c_hp[j])
    act(f, u, w.ATTACK)
    dmg_downhill = hp_before - float(f.c_hp[j])
    f.elevation[30, 30], f.elevation[30, 31] = 0.10, 0.90
    hp_before = float(f.c_hp[j])
    act(f, u, w.ATTACK)
    dmg_uphill = hp_before - float(f.c_hp[j])
    assert dmg_downhill > dmg_uphill * 1.4

    # High ground boosts a drone's Overmind sight ring and paints ELEVATION_CHANNEL.
    ws = hive.world
    ws.u_alive[:] = False
    ws.occ[:] = 0
    ws.terrain[:] = w.LAND
    ws.elevation[:] = 0.1
    assert w.seed_drone(ws, 60, 60, w.WORKER)
    u0 = int(ws.occ[60, 60] - 1)
    ws.u_traits[u0, w.T_SIGHT] = 0.1  # base 5-tile vision on lowland
    seen_low = hive._remember(hive._survey())[0, 0].sum().item()
    ws.elevation[60, 60] = 0.85  # high ground unlocks +3-tile vision ring
    seen_high = hive._remember(hive._survey())[0, 0].sum().item()
    assert seen_high > seen_low * 1.4
    assert hive.all_known[0, w.ELEVATION_CHANNEL, 60, 60].item() > 0.7


def test_day_night_rhythm_governs_settlers_stalkers_and_growth():
    """Daylight accelerates plants and lets settlers harvest; night shelters settlers and wakes stalkers."""
    s = empty_field(31)
    s.clock[w.TICK] = w.DAY_LENGTH // 4  # noon
    assert w.daylight(s) > 0.95 and not w.is_night(s)
    s.clock[w.TICK] = 3 * w.DAY_LENGTH // 4  # midnight
    assert w.daylight(s) < 0.05 and w.is_night(s)

    # Plant growth is noticeably faster at noon than at midnight.
    s_day, s_night = empty_field(32), empty_field(32)
    s_day.fertility[:] = s_night.fertility[:] = 0.8
    s_day.food[:] = s_night.food[:] = 0.2
    s_day.clock[w.TICK] = w.DAY_LENGTH // 4
    s_night.clock[w.TICK] = 3 * w.DAY_LENGTH // 4
    w._land_lives(s_day)
    w._land_lives(s_night)
    assert s_day.food.mean() > s_night.food.mean() + 1e-4

    # At night, diurnal settlers retreat toward camp, while nocturnal settlers keep harvesting.
    s = empty_field(33)
    s.food[:] = 0.8
    cy, cx = (25, 25) if not w._near_core(s, 25, 25, 20) else (100, 100)
    diurnal = np.array([0.5, 0.5, 0.1, 0.5, 0.5], np.float64)
    assert w.found_colony_with_genome(s, cy, cx, diurnal, 0.0)
    assert w.place_wild_critter(s, w.SETTLER, cy, cx + 8)
    si = int(-s.occ[cy, cx + 8] - 1)
    s.c_home[si] = 0
    s.c_energy[si] = 0.0
    s.clock[w.TICK] = 3 * w.DAY_LENGTH // 4
    for _ in range(6):
        w._settler_act(s, si)
    assert abs(int(s.c_x[si]) - cx) < 8

    # Nocturnal strain stays out and harvests at midnight instead of sheltering.
    s2 = empty_field(34)
    s2.food[:] = 0.8
    nocturnal = np.array([0.5, 0.5, 0.9, 0.5, 0.5], np.float64)
    assert w.found_colony_with_genome(s2, cy, cx, nocturnal, 0.0)
    assert w.place_wild_critter(s2, w.SETTLER, cy, cx + 8)
    si2 = int(-s2.occ[cy, cx + 8] - 1)
    s2.c_home[si2] = 0
    s2.c_energy[si2] = 0.0
    s2.clock[w.TICK] = 3 * w.DAY_LENGTH // 4
    for _ in range(3):
        w._settler_act(s2, si2)
    assert s2.c_energy[si2] > 0.1


def test_darwinian_human_genetics_and_archipelago_pool():
    """Human camps express 5 heritable genes, record fitness into a mainland pool, mutate on fission, and migrate across worlds."""
    s = w.new_world(41)
    # Founding pool covers diverse traits.
    assert s.human_pool.shape == (w.HUMAN_POOL_SIZE, w.POOL_COLS)
    assert (s.human_pool[:, w.POOL_USED] > 0).all()
    assert s.human_pool[:, :w.H_TRAITS].std(axis=0).min() > 0.15

    # Fortify scales camp HP & expand cost; militancy trades settlers for soldiers.
    fort_genes = np.array([0.9, 0.95, 0.2, 0.8, 0.2], np.float64)
    light_genes = np.array([0.1, 0.05, 0.8, 0.2, 0.8], np.float64)
    assert w._camp_max_hp(fort_genes[w.H_FORTIFY]) > w._camp_max_hp(light_genes[w.H_FORTIFY]) + 5.0
    assert w._camp_expand_cost(fort_genes[w.H_FORTIFY]) > w._camp_expand_cost(light_genes[w.H_FORTIFY]) + 4.0
    assert w._camp_max_soldiers(fort_genes[w.H_MILITANCY]) > w._camp_max_soldiers(light_genes[w.H_MILITANCY])
    assert w._camp_max_settlers(light_genes[w.H_MILITANCY]) > w._camp_max_settlers(fort_genes[w.H_MILITANCY])
    assert w.human_archetype(fort_genes) == "Highland Raiders"
    assert w.human_archetype(light_genes) == "Valley Night-Watch"

    # Founding a camp with explicit genes sets camp HP, generation, and inherits on fission.
    sf = empty_field(42)
    cy, cx = (25, 25) if not w._near_core(sf, 25, 25, 20) else (100, 100)
    assert w.found_colony_with_genome(sf, cy, cx, fort_genes, 3.0)
    camp_id = int(-sf.occ[cy, cx] - 1)
    assert abs(float(sf.c_hp[camp_id]) - w._camp_max_hp(fort_genes[w.H_FORTIFY])) < 1e-4
    # Trigger local fission from parent slot 0.
    assert w._found_colony(sf, 0)
    assert sf.colonies[1, w.C_ALIVE] == 1.0
    assert sf.colonies[1, w.C_GEN] == 4.0
    child_genes = sf.colonies[1, w.C_GENE:w.C_GENE + w.H_TRAITS]
    assert np.all((child_genes >= 0.0) & (child_genes <= 1.0))
    assert np.abs(child_genes - fort_genes).mean() < 0.35

    # Recording a high-fitness camp enters the pool, and Hive migrates champions across regular islands only.
    sf.colonies[0, w.C_AGE] = 4000.0
    sf.colonies[0, w.C_OFFSPRING] = 2.0
    sf.colonies[0, w.C_HARVESTED] = 25.0
    w.kill_critter(sf, camp_id)
    assert sf.human_pool[:, w.POOL_FIT].max() > 8.0

    hive = b.Hive(seed=43, device="cpu", dreams=4)
    regular = [s for s in hive.worlds if s.drill[0] == 0]
    drills = [s for s in hive.worlds if s.drill[0] > 0]
    assert len(regular) >= 2 and len(drills) >= 1
    w0, w1, w_drill = regular[0], regular[1], drills[0]
    w0.human_pool[0, :w.H_TRAITS] = fort_genes
    w0.human_pool[0, w.POOL_FIT] = 12.0
    w0.human_pool[0, w.POOL_GEN] = 7.0
    w0.human_pool[0, w.POOL_USED] = 1.0
    hive._migrate_human_pools()
    assert w1.human_pool[:, w.POOL_FIT].max() > 10.0
    assert w_drill.human_pool[:, w.POOL_FIT].max() < 1.0

    # Niche-crowding: repeated recordings of nearly identical winners update one niche slot
    # instead of wiping out distinct archetypes in the 16-slot pool.
    sn = w.new_world(44)
    for k in range(6):
        sn.colonies[0, w.C_ALIVE] = 1.0
        sn.colonies[0, w.C_GENE:w.C_GENE + w.H_TRAITS] = fort_genes + (k % 2) * 0.02 - 0.01
        sn.colonies[0, w.C_AGE] = 5000.0 + 100.0 * k
        sn.colonies[0, w.C_OFFSPRING] = 2.0
        w._record_colony_fitness(sn, 0)
    near_fort = np.abs(sn.human_pool[:, :w.H_TRAITS] - fort_genes).max(axis=1) < w.HUMAN_NICHE_RADIUS
    assert int(near_fort.sum()) <= 2  # didn't clone over unrelated niches
    assert sn.human_pool[:, :w.H_TRAITS].std(axis=0).min() > 0.15


def test_cerebrate_hierarchy_bottleneck_and_ablation():
    """Cerebrates are tiny, blind outside their aura, FiLM-gated by Overmind, and train end-to-end."""
    hive = b.Hive(seed=51, device="cpu", dreams=0)
    c_params = sum(p.numel() for p in hive.brain.cerebrate.parameters())
    assert 15_000 < c_params < 60_000

    # Core (node 0) gets no free Cerebrate aura; tactical_moods matches upsampled macro moods.
    hive.tick()
    assert not hive.aura.any()
    macro_up = torch.nn.functional.interpolate(hive.moods, size=(b.FINE_REGIONS, b.FINE_REGIONS),
                                               mode="bilinear", align_corners=False)
    assert torch.allclose(hive.tactical_moods, macro_up, atol=1e-5)

    # Hard information bottleneck + FiLM conditioning on Brain.cerebrate directly.
    s = hive.world
    ny, nx = min(w.SIZE - 24, int(s.core[0]) + 32), min(w.SIZE - 24, int(s.core[1]) + 32)
    if ny == s.core[0] and nx == s.core[1]:
        ny, nx = 40, 40
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1] = True, ny, nx, w.OUTPOST_HP
    aura = hive._cerebrate_aura()
    assert aura.any() and (aura == 0).any()

    # Give head non-trivial weights so FiLM & bottleneck effects are crisp.
    with torch.no_grad():
        hive.brain.cerebrate.head.weight.normal_(0, 0.2)
    fine_a = torch.randn(1, b.KNOWN + 2, b.FINE_REGIONS, b.FINE_REGIONS)
    fine_b = fine_a.clone()
    outside = aura == 0
    fine_b[outside.expand_as(fine_b)] += 5.0  # huge perturbation strictly outside the aura
    macro_a = torch.randn(1, b.MESSAGES, b.REGIONS, b.REGIONS)
    macro_b = -macro_a * 2.0
    out_a = hive.brain.cerebrate(fine_a, aura, macro_a)
    out_b = hive.brain.cerebrate(fine_b, aura, macro_a)
    out_c = hive.brain.cerebrate(fine_a, aura, macro_b)
    assert torch.allclose(out_a, out_b, atol=1e-6)  # completely blind outside aura
    assert (out_a[outside.expand_as(out_a)] == 0).all()  # zero residual outside aura
    assert (out_a - out_c).abs().max() > 0.05  # Overmind FiLM materially steers Cerebrate

    # 3-way ablation: set_cerebrates(False) keeps Overmind active while silencing Cerebrate delta.
    hive.since_thought = b.THOUGHT_EVERY
    hive.tick()
    macro_up2 = torch.nn.functional.interpolate(hive.moods, size=(b.FINE_REGIONS, b.FINE_REGIONS),
                                                mode="bilinear", align_corners=False)
    assert (hive.tactical_moods - macro_up2).abs().max() > 1e-4
    hive.set_cerebrates(False)
    hive.tick()
    macro_up3 = torch.nn.functional.interpolate(hive.moods, size=(b.FINE_REGIONS, b.FINE_REGIONS),
                                                mode="bilinear", align_corners=False)
    assert torch.allclose(hive.tactical_moods, macro_up3, atol=1e-5)
    hive.set_overmind(False)
    assert hive.tactical_moods.abs().max() == 0

    # End-to-end rollout + learning updates cerebrate weights cleanly when a Cerebrate has living brood in its aura.
    s.n_role[1] = 1
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0)):
        if w._free(s, ny + dy, nx + dx):
            w._place_unit(s, np.zeros(w.MAX_UNITS, bool), ny + dy, nx + dx, w.WORKER, 0, 1, owner=1)
    hive.set_overmind(True)
    hive.set_cerebrates(True)
    before = hive.brain.cerebrate.head.weight.detach().clone()
    for _ in range(b.ROLLOUT + 20):
        hive.tick()
    while hive.lessons:
        hive._learn_one()
    assert not torch.allclose(hive.brain.cerebrate.head.weight, before)
    assert torch.isfinite(hive.brain.cerebrate.head.weight).all()


def test_inference_pauses_hidden_dreams_and_syncs_cerebrate_death():
    """Learning-off pauses hidden dreams (~4x faster) without affecting eval islands, and clears dead Cerebrate ghosts."""
    hive = b.Hive(seed=52, device="cpu", dreams=2)
    s = hive.world
    ny, nx = min(w.SIZE - 24, int(s.core[0]) + 40), min(w.SIZE - 24, int(s.core[1]) + 40)
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1] = True, ny, nx, w.OUTPOST_HP
    hive.set_learning(False)
    dream_tick = int(hive.worlds[1].clock[w.TICK])
    for _ in range(10):
        hive.tick()
    assert int(hive.worlds[0].clock[w.TICK]) == 10
    assert int(hive.worlds[1].clock[w.TICK]) == dream_tick  # hidden dream paused!
    assert float(hive.all_known[0, w.NEST_CHANNEL, ny, nx]) > 0.5
    # Kill the Cerebrate with no drone nearby: its NEST_CHANNEL clears immediately (zero ghost).
    s.u_alive[:] = False
    s.occ[:] = 0
    s.n_alive[1] = False
    hive.since_thought = b.THOUGHT_EVERY
    hive.tick()
    assert float(hive.all_known[0, w.NEST_CHANNEL, ny, nx]) == 0.0
    # Toggling learning back ON resumes hidden dreams cleanly.
    hive.set_learning(True)
    hive.tick()
    assert int(hive.worlds[1].clock[w.TICK]) == dream_tick + 1
    hive.pool.shutdown()


def test_grazers_deplete_grass_on_move_and_dry_land_withers():
    """Moving grazers strip pasture beneath them, and dry Migration land actually withers outside rain blooms."""
    s = empty_field(55)
    s.fertility[:] = 0.8
    s.food[:] = 0.6
    # Place a full-energy grazer on lush grass; it should move and still strip food beneath it.
    assert w.place_critter(s, w.GRAZER, 40, 40, 1.0, 4.0, 0.5, 1.25)
    before_total = float(s.food.sum())
    w.seed_rng(7)
    for _ in range(30):
        w._grazer_act(s, 0)
    after_total = float(s.food.sum())
    assert after_total < before_total - 0.5

    # In Migration mode at full pressure, dry land withers strongly while rain blooms flourish.
    s2 = empty_field(56)
    s2.challenge[0] = w.MIGRATION
    s2.clock[w.TICK] = 2500
    s2.fertility[:] = 0.8
    s2.food[:] = 0.4
    s2.weather[:] = 0.0
    s2.weather[0, 100, 100] = 0.8  # rain bloom tile
    for _ in range(400):
        w._land_lives(s2, 1.0)
    assert float(s2.food[50, 50]) < 0.28  # dry land genuinely withers
    assert float(s2.food[100, 100]) > 0.75  # rain bloom becomes an oasis


def test_winter_torpor_and_human_camp_upkeep():
    """Grazers conserve energy in winter torpor, and human camps burn upkeep and collapse if starved."""
    s_sum, s_win = empty_field(57), empty_field(57)
    s_sum.clock[w.TICK] = w.YEAR // 4      # summer peak (chill == 0)
    s_win.clock[w.TICK] = 3 * w.YEAR // 4  # deep winter (chill == 1)
    assert w.winter_chill(s_sum) == 0.0 and w.winter_chill(s_win) == 1.0
    assert w.place_critter(s_sum, w.GRAZER, 60, 60, 1.0, 4.0, 0.5, 1.0)
    assert w.place_critter(s_win, w.GRAZER, 60, 60, 1.0, 4.0, 0.5, 1.0)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w.seed_rng(11)
    for _ in range(80):
        w._critters_live(s_sum, r, d)
        w._critters_live(s_win, r, d)
    # Winter torpor cuts metabolic burn in half on barren ground.
    assert float(s_win.c_energy[0]) > float(s_sum.c_energy[0]) + 0.15

    # A human camp with zero food around it burns its pantry and eventually collapses.
    sc = empty_field(58)
    sc.food[:] = 0.0
    cy, cx = (40, 40) if not w._near_core(sc, 40, 40, 25) else (120, 120)
    assert w.found_colony_at(sc, cy, cx)
    sc.colonies[0, w.C_STORE] = 0.2
    for _ in range(6000):
        w._colonies_live(sc)
    assert sc.colonies[0, w.C_ALIVE] == 0.0 and w.count_critters(sc, w.CAMP) == 0


def test_true_brood_cerebrates_feral_fallback_and_combat_credit(hive):
    """Core drones hear macro only; Cerebrates command their own brood; losing a Cerebrate turns its brood feral."""
    s = hive.world
    s.u_alive[:] = False
    s.occ[:] = s.c_kind[:] = 0
    s.terrain[:] = w.LAND
    s.store[0] = 40.0
    cy, cx = (50, 50) if not w._near_core(s, 50, 50, 50) else (190, 190)
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1], s.n_role[1] = True, cy, cx, w.OUTPOST_HP, 2
    s.n_brood[1], s.n_age[1] = 11, 10
    s.ledger[11] = 0, 10

    # Place one Core drone right next to Cerebrate #1, one Brood-II fighter next to it, and one far away.
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), cy + 1, cx, w.WORKER, 0, 0, owner=0)  # unit 0: Core
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), cy - 1, cx, w.FIGHTER, 12, 2, owner=1)  # unit 1: Brood II in aura
    far_y = min(w.SIZE - 5, cy + w.CEREBRATE_RADIUS + 12)
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), far_y, cx, w.WORKER, 12, 2, owner=1)  # unit 2: Brood II outside aura
    assert w._add_egg(s, w.WORKER, cy, cx + 1, 100.0, 12, 2, owner=1)  # incubating egg owned by Cerebrate #1

    stats = np.zeros((w.MAX_UNITS, w.N_STATS), np.float32)
    w.feel(s, stats)
    assert stats[0, w.LINK] == 1.0 and stats[0, w.CEREB_AURA] == 0.0  # Core drone never receives Cerebrate micro
    assert stats[1, w.LINK] == 1.0 and stats[1, w.CEREB_AURA] == 1.0  # Cerebrate's own brood inside aura
    assert stats[2, w.LINK] == 1.0 and stats[2, w.CEREB_AURA] == 0.0  # outside own aura -> macro only

    # War-brood combat credit: Brood II fighter biting a grazer credits Cerebrate #1's ledger.
    assert w.place_critter(s, w.GRAZER, cy - 2, cx, 1.0, 4.0, 0.5, 1.0)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, bool)
    w._unit_act(s, 1, w.ATTACK, 0, r)
    assert s.ledger[11, 0] > 0.0

    # Kill Cerebrate #1: its drones and incubating egg immediately turn FERAL; Core drone stays linked.
    w._lose_outpost(s, 1)
    assert s.u_owner[0] == 0
    assert s.u_owner[1] == w.FERAL and s.u_owner[2] == w.FERAL and s.e_owner[0] == w.FERAL
    w.feel(s, stats)
    assert stats[0, w.LINK] == 1.0 and stats[1, w.LINK] == 0.0 and stats[1, w.CEREB_AURA] == 0.0
    # Feral voice is completely severed (zero vector), and feral drones grant no Overmind sight.
    macro = torch.ones(1, b.MESSAGES, b.REGIONS, b.REGIONS, device=hive.device)
    cereb = torch.ones(1, b.MESSAGES, b.FINE_REGIONS, b.FINE_REGIONS, device=hive.device)
    pos = torch.tensor([[cy + 1, cx], [cy - 1, cx]], device=hive.device)
    link = torch.tensor([stats[0, w.LINK], stats[1, w.LINK]], device=hive.device)
    ca = torch.tensor([stats[0, w.CEREB_AURA], stats[1, w.CEREB_AURA]], device=hive.device)
    heard = b.voice_at(macro, cereb, torch.zeros(2, dtype=torch.long, device=hive.device), pos, link, ca)
    assert heard[0].abs().min() > 0.5 and heard[1].abs().max() == 0.0
    maps = np.zeros((w.N_CHANNELS, w.PADDED, w.PADDED), np.uint8)
    w.survey(s, maps)
    assert maps[3, cy - 1 + w.VIEW, cx + w.VIEW] == 0 and maps[w.FERAL_CHANNEL, cy - 1 + w.VIEW, cx + w.VIEW] == 255
    # Reusing Cerebrate slot 1 later never re-attaches old feral drones.
    s.n_alive[1], s.n_role[1] = True, 3
    assert s.u_owner[1] == w.FERAL


def test_nomadic_cerebrate_crawling_spacing_and_ppo_credit(hive):
    """Cerebrates stay rooted below deadzone, crawl slowly on strong pull, respect spacing/water, and update node heads."""
    s = hive.world
    s.terrain[:] = w.LAND
    s.u_alive[:] = False
    s.occ[:] = s.c_kind[:] = 0
    s.store[0] = 40.0
    cy, cx = (60, 60) if not w._near_core(s, 60, 60, 50) else (180, 180)
    s.n_alive[1], s.n_y[1], s.n_x[1], s.n_hp[1], s.n_role[1] = True, cy, cx, w.OUTPOST_HP - 1.0, 2

    # Below deadzone -> rooted, regens HP, does not move.
    s.n_pull[1] = (0.1, 0.0)
    for _ in range(25):
        w._outposts_live(s)
    assert (s.n_y[1], s.n_x[1]) == (cy, cx) and not s.n_moving[1] and s.n_hp[1] > w.OUTPOST_HP - 1.0

    # Strong eastward pull -> uproots, burns 3x upkeep, pauses HP regen, and creeps east.
    hp_before = float(s.n_hp[1])
    store_before = float(s.store[0])
    s.n_pull[1] = (0.0, 1.0)
    for _ in range(30):
        w._outposts_live(s)
    assert s.n_moving[1] and s.n_x[1] > cx and s.n_y[1] == cy
    assert float(s.n_hp[1]) == pytest.approx(hp_before)
    assert store_before - float(s.store[0]) == pytest.approx(30 * w.CEREBRATE_MOVE_UPKEEP, abs=1e-4)

    # Blocked by water ahead and by another Cerebrate within CEREBRATE_MIN_SEP.
    s.terrain[s.n_y[1] - 1:s.n_y[1] + 2, s.n_x[1] + 1] = w.WATER
    x_wall = int(s.n_x[1])
    for _ in range(30):
        w._outposts_live(s)
    assert int(s.n_x[1]) == x_wall
    s.terrain[:] = w.LAND
    s.n_alive[2], s.n_y[2], s.n_x[2], s.n_hp[2], s.n_role[2] = True, s.n_y[1], s.n_x[1] + w.CEREBRATE_MIN_SEP, w.OUTPOST_HP, 1
    for _ in range(30):
        w._outposts_live(s)
    assert int(s.n_x[1]) == x_wall  # refuses to crowd closer than CEREBRATE_MIN_SEP

    # End-to-end PPO rollout updates Overmind node_appeal / node_micro weights cleanly.
    s.n_alive[2] = False
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        w._place_unit(s, np.zeros(w.MAX_UNITS, bool), int(s.n_y[1]) + dy, int(s.n_x[1]) + dx, w.WORKER, 0, 2, owner=1)
    before = hive.brain.overmind.node_micro.weight.detach().clone()
    hive.set_learning(True)
    for _ in range(b.ROLLOUT + 20):
        hive.tick()
    while hive.lessons:
        hive._learn_one()
    assert not torch.allclose(hive.brain.overmind.node_micro.weight, before)
    assert torch.isfinite(hive.brain.overmind.node_micro.weight).all()


def test_human_cloning_fix_soldier_raids_and_custom_egg_costs():
    """Dead camps sever c_home (no slot-reuse cloning), agile soldiers outrun drones & hunt Cerebrates, and lay_options_for respects custom costs."""
    # 1. Killing or starving a camp severs its humans so a new camp in slot 0 never inherits them.
    s = empty_field(61)
    s.food[:] = 0.0
    cy, cx = (45, 45) if not w._near_core(s, 45, 45, 25) else (150, 150)
    assert w.found_colony_at(s, cy, cx)
    old_humans = [i for i in range(w.MAX_CRITTERS) if s.c_kind[i] in (w.SETTLER, w.SOLDIER)]
    assert len(old_humans) >= 2 and all(s.c_home[i] == 0 for i in old_humans)
    camp_id = int(-s.occ[cy, cx] - 1)
    w.kill_critter(s, camp_id)
    assert all(s.c_home[i] == -1 for i in old_humans)
    # Re-founding in slot 0 leaves old orphans severed (never re-attached) and counts stay within cap.
    assert w.found_colony_at(s, cy + 30, cx + 30)
    assert all(s.c_home[i] == -1 for i in old_humans)
    # sanitize_colonies removes pre-fix excess clones bound to a live camp.
    mil = float(s.colonies[0, w.C_GENE + w.H_MILITANCY])
    for k in range(8):
        assert w._spawn_human(s, 0, w.SOLDIER, cy + 30, cx + 30)
    removed = w.sanitize_colonies(s)
    assert removed > 0
    soldiers_slot0 = sum(1 for i in range(w.MAX_CRITTERS) if s.c_kind[i] == w.SOLDIER and s.c_home[i] == 0)
    assert soldiers_slot0 <= w._camp_max_soldiers(mil)

    # 2. Agile soldier (>1.0 speed) moves >10 tiles in 10 ticks, hunts a nearby Cerebrate, and credits intercepting Fighters.
    s2 = empty_field(62)
    s2.terrain[:] = w.LAND
    s2.clock[w.TICK] = w.DAY_LENGTH // 4  # daytime
    cy2, cx2 = (60, 60) if not w._near_core(s2, 60, 60, 40) else (180, 180)
    genes = np.array([0.8, 0.0, 0.9, 0.0, 0.0], np.float64)  # high militancy, 0 fortify -> speed 1.18
    assert w.found_colony_with_genome(s2, cy2, cx2, genes, 1.0)
    s2.colonies[0, w.C_STORE] = 10.0
    sol = next(i for i in range(w.MAX_CRITTERS) if s2.c_kind[i] == w.SOLDIER)
    assert s2.c_speed[sol] > 1.15
    s2.c_bold[sol] = 0.9
    # Place a Cerebrate 15 tiles east of the soldier; soldier should close faster than 1.0 tile/tick and damage it!
    sy, sx = int(s2.c_y[sol]), int(s2.c_x[sol])
    s2.n_alive[1], s2.n_y[1], s2.n_x[1], s2.n_hp[1], s2.n_role[1] = True, sy, sx + 15, w.OUTPOST_HP, 1
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w.seed_rng(7)
    for _ in range(13):
        w._soldier_act(s2, sol, r, d)
    # 13 ticks at 1.18 speed = 15.3 steps -> closes 14 tiles and strikes Cerebrate #1!
    assert s2.n_hp[1] < w.OUTPOST_HP or abs(int(s2.c_x[sol]) - (sx + 15)) <= 1
    # Place an intercepting Fighter adjacent to the soldier -> Fighter earns GUARD_VALUE on soldier strike.
    fx, fy = int(s2.c_x[sol]), int(s2.c_y[sol]) + 1
    assert w._place_unit(s2, np.zeros(w.MAX_UNITS, bool), fy, fx, w.FIGHTER, 7, 1, owner=1)
    s2.ledger[7] = 0, 2.0
    s2.n_brood[1], s2.n_age[1] = 8, 10
    s2.ledger[8] = 0, 5.0
    r.fill(0.0)
    w._soldier_act(s2, sol, r, d)
    assert s2.ledger[7, 0] >= w.GUARD_VALUE - 1e-6
    assert s2.ledger[8, 0] >= w.OUTPOST_COMBAT_SHARE * w.GUARD_VALUE - 1e-6

    # 3. lay_options_for unlocks cheap custom Fighters/Workers below the DEFAULT_TRAIT gate.
    s3 = empty_field(63)
    s3.terrain[:] = w.LAND
    seen = np.ones((w.SIZE, w.SIZE), np.bool_)
    # Default worker costs ~1.26, default fighter costs ~1.51; at store=1.05, lay_options blocks both.
    s3.store[0] = 1.05
    default_opts = w.lay_options(s3, seen, b.REGION)
    assert not default_opts[w.WORKER].any() and not default_opts[w.FIGHTER].any()
    # Custom cheap costs (0.75 worker, 0.98 fighter) unlock both at store=1.05 near the Hive Core!
    custom_costs = np.full((w.N_BROODS, b.REGIONS, b.REGIONS), 2.0, np.float32)
    custom_costs[w.WORKER] = 0.75
    custom_costs[w.FIGHTER] = 0.98
    custom_opts = w.lay_options_for(s3, seen, b.REGION, custom_costs)
    assert custom_opts[w.WORKER].any() and custom_opts[w.FIGHTER].any()


def test_warband_crusade_core_siege_and_collapse():
    """Camps with >=2 soldiers launch coordinated Crusades that breach the Core, smash eggs, loot food, and collapse Core HP."""
    s = empty_field(64)
    s.terrain[:] = w.LAND
    s.clock[w.TICK] = w.DAY_LENGTH // 4  # daytime
    hy, hx = int(s.core[0]), int(s.core[1])
    cy, cx = (hy + 20, hx) if hy + 25 < w.SIZE else (hy - 20, hx)
    genes = np.array([0.9, 0.0, 0.8, 0.0, 0.0], np.float64)
    assert w.found_colony_with_genome(s, cy, cx, genes, 1.0)
    # Tier 0 (0 camps sacked): frontier camp stays defensive and does NOT launch Crusades yet.
    s.colonies[0, w.C_STORE] = 12.0
    s.clock[w.TICK] = 20
    w._colonies_live(s)
    assert s.colonies[0, w.C_RAID] == 0.0
    # Tier 1 (after losing 1 camp): humanity mobilizes and launches Crusades!
    s.counters[w.CAMPS_SACKED] = w.COLONY_ESCALATE_CAMPS
    s.colonies[0, w.C_STORE] = 10.0  # below CRUSADE+TANK cost so this tests standard soldier crusade
    w._colonies_live(s)
    assert s.colonies[0, w.C_RAID] == w.COLONY_CRUSADE_TICKS
    assert s.colonies[0, w.C_STORE] < 10.0 - w.COLONY_CRUSADE_COST + 0.05

    # A soldier breaches right up to the Core, loots food, smashes eggs, and collapses the Core when HP hits 0.
    sol = next(i for i in range(w.MAX_CRITTERS) if s.c_kind[i] == w.SOLDIER)
    s.occ[s.c_y[sol], s.c_x[sol]] = 0
    s.c_y[sol], s.c_x[sol] = hy + 1, hx
    s.occ[hy + 1, hx] = -(sol + 1)
    s.store[0] = 5.0
    assert w._add_egg(s, w.WORKER, hy + 1, hx + 1, 50.0, 5, 0, owner=0)
    assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), hy - 2, hx, w.WORKER, 0, 0, owner=0)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w.seed_rng(3)
    # Strike Core while healthy -> damages Core HP and loots pantry food.
    s.n_hp[0] = w.CORE_HP
    for _ in range(5):
        w._soldier_act(s, sol, r, d)
    assert s.n_hp[0] < w.CORE_HP and s.store[0] < 5.0

    # Bring Core to brink of collapse -> final blow wipes pantry, crushes eggs, shocks nearby drones, puts camp on cooldown.
    s.n_hp[0] = 0.1
    s.store[0] = 4.0
    r.fill(0.0)
    for _ in range(10):
        w._soldier_act(s, sol, r, d)
        if s.colonies[0, w.C_RAID] < 0.0:
            break
    assert s.colonies[0, w.C_RAID] == -float(w.COLONY_CRUSADE_COOLDOWN)
    assert s.store[0] == 0.0
    assert s.e_alive.sum() == 0
    assert s.n_hp[0] == pytest.approx(0.20 * w.CORE_HP)
    assert r[0] <= w.REWARD_DEATH


def test_water_masking_loaded_pull_and_tough_cerebrate_eggs():
    """Drones never walk into blocked water/walls, ocean regions are zeroed in appeal, loaded pull is softer, and Outpost eggs resist 1-tick smash."""
    # 1. Brain.forward masks blocked cardinal moves even under a maxed-out Overmind pull into water.
    br = b.Brain()
    stats = torch.zeros((2, w.N_STATS))
    stats[:, w.AROUND + 4 * 3] = 1.0  # RIGHT is blocked (water/wall)
    stats[0, w.LOAD] = 0.0  # empty worker -> PULL
    stats[1, w.LOAD] = 1.0  # loaded worker -> LOADED_PULL
    msg = torch.zeros((2, b.MESSAGES))
    # Strong pull RIGHT (+dx = +1) on both Loaded W (call 0) and Core Empty W (call 1)
    msg[:, b.MOODS + 1] = 1.0
    msg[:, b.MOODS + 3] = 1.0
    with torch.no_grad():
        act_lp, _ = br(stats, msg)
        probs = act_lp.exp()
    assert float(probs[0, w.RIGHT]) < 1e-6 and float(probs[1, w.RIGHT]) < 1e-6
    # On open ground, loaded pull is strictly gentler than empty pull.
    stats[:, w.AROUND + 4 * 3] = 0.0
    with torch.no_grad():
        lp_open, _ = br(stats, msg)
    assert float(lp_open[0, w.RIGHT] - lp_open[0, w.LEFT]) > float(lp_open[1, w.RIGHT] - lp_open[1, w.LEFT]) + 1.0

    # 2. Ocean (ch0 >= 0.45) and deep unseen fog contribute zero appeal; Loaded W homes to living Nests;
    #    confirmed-ocean neighbors clamp outward call components.
    om = br.overmind
    with torch.no_grad():
        om.appeal.weight.fill_(0.05)
        om.micro_base.weight.zero_()
        om.micro_split.weight.zero_()
        om.split.weight.zero_()
        v = torch.zeros((1, 1, b.KNOWN + 2 + b.GLOBALS, b.REGIONS, b.REGIONS))
        v[:, :, 0] = 0.60  # mapped ocean (<0.90, >=0.45)
        rec = torch.zeros((1, b.TOKENS, om.recall.hidden_size))
        raw, _, _ = om(v, rec)
        calls = raw[0, b.MOODS:b.MOODS + 2 * b.DRONE_CALLS]
    assert float(calls.abs().max()) < 1e-5

    # Place one living Nest at (4, 4), explored land at (4, 6), and mapped ocean at (4, 7):
    # Loaded W at (4, 6) must pull West toward the Nest (dx < 0) and never East into mapped ocean.
    with torch.no_grad():
        v2 = torch.zeros((1, 1, b.KNOWN + 2 + b.GLOBALS, b.REGIONS, b.REGIONS))
        v2[:, :, w.N_CHANNELS, 4, 4:7] = 1.0
        v2[:, :, w.NEST_CHANNEL, 4, 4] = 1.0
        v2[:, :, 0, 4, 7] = 0.38  # mapped ocean directly east of (4, 6) (>= 0.35)
        # Capture LayerNormed region features so weights produce definite positive appeal & eastward micro/split.
        feats = {}
        hk = om.norm_region.register_forward_hook(lambda m, inp, out: feats.__setitem__("t", out.detach().clone()))
        om(v2, rec)
        hk.remove()
        t_nest = feats["t"][0, 4 * b.REGIONS + 4]
        t_coast = feats["t"][0, 4 * b.REGIONS + 6]
        om.appeal.weight[0].copy_(t_nest)
        om.micro_base.weight[1].copy_(t_coast)  # loaded W +dx eastward push at (4, 6)
        om.micro_base.weight[3].copy_(t_coast)  # empty W +dx eastward push at (4, 6)
        om.micro_split.weight[1].copy_(t_coast)  # strain 0 empty W +dx eastward split leak at (4, 6)
        raw2, _, _ = om(v2, rec)
        loaded_dx_at_coast = float(raw2[0, b.MOODS + 1, 4, 6])
        empty_dx_at_coast = float(raw2[0, b.MOODS + 3, 4, 6])
    assert loaded_dx_at_coast < -0.5
    assert empty_dx_at_coast <= 1e-6

    # 3. Incubating Outpost eggs survive a single soldier hit (carapace takes multiple blows).
    s = empty_field(65)
    s.terrain[:] = w.LAND
    cy, cx = (60, 60) if not w._near_core(s, 60, 60, 30) else (160, 160)
    assert w._add_egg(s, w.OUTPOST, cy, cx + 1, float(w.EGG_TICKS[w.OUTPOST]), 3, 1, owner=0)
    assert w.place_wild_critter(s, w.SOLDIER, cy, cx)
    sol = int(-s.occ[cy, cx] - 1)
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w._soldier_strike(s, sol, cy, cx, -1, 0.5, False, r, d)
    assert s.e_alive.sum() == 1 and s.e_left[0] > w.EGG_TICKS[w.OUTPOST]


def test_siege_tank_flat_armor_cleave_and_heavy_crusade():
    """Siege Tanks shrug off cheap Worker bites, cleave Worker blobs, take heavy damage from high-Bite Fighters, and deploy in Heavy Crusades."""
    s = empty_field(77)
    s.terrain[:] = w.LAND
    s.elevation[:] = 0.5
    ty, tx = (60, 60) if not w._near_core(s, 60, 60, 30) else (160, 160)
    assert w.place_wild_critter(s, w.TANK, ty, tx)
    tank_id = int(-s.occ[ty, tx] - 1)
    start_hp = float(s.c_hp[tank_id])

    # 1. Cheap 0.15-Bite Worker bounces off TANK_ARMOR (only 0.02 scratch); 0.80-Bite Ultralisk Fighter pierces hard (>20x dmg).
    s.u_alive[0] = True
    s.u_kind[0] = w.WORKER
    s.u_y[0], s.u_x[0] = ty, tx - 1
    s.u_hp[0] = w.trait_hp(w.WORKER, 0.08)
    s.u_energy[0] = 1.0
    s.u_traits[0] = [0.15, 0.08, 0.17, 0.20]
    s.occ[ty, tx - 1] = 1

    s.u_alive[1] = True
    s.u_kind[1] = w.FIGHTER
    s.u_y[1], s.u_x[1] = ty, tx + 1
    s.u_hp[1] = w.trait_hp(w.FIGHTER, 0.75)
    s.u_energy[1] = 1.0
    s.u_traits[1] = [0.80, 0.75, 0.02, 0.30]
    s.occ[ty, tx + 1] = 2

    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w._unit_act(s, 0, w.ATTACK, 0, r)
    worker_dmg = start_hp - float(s.c_hp[tank_id])
    assert worker_dmg == pytest.approx(w.TANK_MIN_DAMAGE, abs=1e-4)

    hp_before_f = float(s.c_hp[tank_id])
    w._unit_act(s, 1, w.ATTACK, 0, r)
    fighter_dmg = hp_before_f - float(s.c_hp[tank_id])
    assert fighter_dmg > 20.0 * worker_dmg

    # 2. Tank direct + splash cleave 1-shots cheap 0.08-Shell Worker & splashes adjacent clump, while 0.75-Shell Fighter survives.
    s.u_alive[2] = True
    s.u_kind[2] = w.WORKER
    s.u_y[2], s.u_x[2] = ty - 1, tx - 1  # adjacent to Worker 0 for splash
    s.u_hp[2] = w.trait_hp(w.WORKER, 0.08)
    s.u_energy[2] = 1.0
    s.u_traits[2] = [0.15, 0.08, 0.17, 0.20]
    s.occ[ty - 1, tx - 1] = 3
    # Remove Fighter 1 briefly to test Worker 0 direct + Worker 2 splash guaranteed hit + 4-tick cannon reload
    s.occ[ty, tx + 1] = 0
    s.u_alive[1] = False
    np.random.seed(1)
    s.c_energy[tank_id] = 0.5  # mid-reload: holds position without firing
    hp_w0_before = float(s.u_hp[0])
    assert w._soldier_strike(s, tank_id, ty, tx, -1, w.TANK_DAMAGE, True, r, d)
    assert float(s.u_hp[0]) == pytest.approx(hp_w0_before)
    for _ in range(10):
        if not s.u_alive[0]:
            break
        s.c_energy[tank_id] = 1.0  # loaded shell
        w._soldier_strike(s, tank_id, ty, tx, -1, w.TANK_DAMAGE, True, r, d)
        assert float(s.c_energy[tank_id]) == pytest.approx(0.0)  # spent shell -> 4-tick reload
    assert not s.u_alive[0]  # 1-shot by 0.85 direct shell (0.812 HP)
    assert s.u_hp[2] < w.trait_hp(w.WORKER, 0.08) - 0.40  # splashed by 0.45 cleave

    # 3. Escalated camp (after losing a camp) launches a Heavy Crusade with a Siege Tank,
    #    and newly founded camps after escalation start out with a Siege Tank!
    s2 = empty_field(78)
    s2.terrain[:] = w.LAND
    cy, cx = (60, 60) if not w._near_core(s2, 60, 60, 40) else (180, 180)
    assert w.found_colony_at(s2, cy, cx)
    assert w.count_critters(s2, w.TANK) == 0  # Tier 0: starts without tanks
    s2.counters[w.CAMPS_SACKED] = w.COLONY_ESCALATE_CAMPS
    s2.colonies[0, w.C_STORE] = 18.0
    s2.clock[w.TICK] = w.DAY_LENGTH // 4  # daylight, divisible by 20
    s2.clock[w.TICK] -= s2.clock[w.TICK] % 20
    w._colonies_live(s2)
    assert w.count_critters(s2, w.TANK) == 1
    assert s2.colonies[0, w.C_RAID] == pytest.approx(w.COLONY_HEAVY_CRUSADE_TICKS)
    assert s2.colonies[0, w.C_STORE] < 18.0 - (w.COLONY_CRUSADE_COST + w.COLONY_TANK_COST) + 0.1

    # 4. A new camp founded at Tier 1 starts out immediately with a Siege Tank, and sacking drops rich 5x5 spoils!
    cy2, cx2 = (180, 60) if not w._near_core(s2, 180, 60, 40) else (60, 180)
    assert w.found_colony_at(s2, cy2, cx2)
    assert w.count_critters(s2, w.TANK) == 2
    camp2_id = int(-s2.occ[cy2, cx2] - 1)
    s2.colonies[1, w.C_STORE] = 12.0
    s2.meat[:, :] = 0.0
    w.kill_critter(s2, camp2_id)
    assert float(s2.meat[cy2 - 2:cy2 + 3, cx2 - 2:cx2 + 3].sum()) > 55.0


def test_unified_biomass_overmind_ppo_trains_all_heads():
    """Single-objective Swarm Biomass B(t) PPO warms up worth(whole), then trains what, where, and traits."""
    h = b.Hive(11, dreams=3, size="standard")
    try:
        # Give regular worlds food so laying choices are active during the rollout.
        for s in h.worlds:
            if s.drill[0] == 0:
                s.store[0] = 10.0
        om = h.brain.overmind
        # Start past critic warmup so both critic and all laying heads train.
        h.rounds = b.HIVE_CRITIC_WARMUP
        w_worth0 = om.worth.weight.detach().clone()
        w_what0 = om.what.weight.detach().clone()
        w_traits0 = om.traits_mu.weight.detach().clone()
        # Run 2 full rollouts + drain lessons so Overmind PPO executes cleanly.
        for _ in range(2 * b.ROLLOUT + 2):
            h.tick()
        while h.lessons:
            h._learn_one()
        assert h.rounds >= b.HIVE_CRITIC_WARMUP + 2
        assert h.info["biomass"] > 0.0
        assert not torch.equal(om.worth.weight.detach(), w_worth0)
        assert not torch.equal(om.what.weight.detach(), w_what0)
        assert not torch.equal(om.traits_mu.weight.detach(), w_traits0)
    finally:
        h.pool.shutdown()


def test_overmind_whole_preserves_world_state_variance():
    """The Overmind's `whole` representation must distinguish rich vs poor worlds even under large FFN outputs."""
    om = b.Overmind("standard")
    om.eval()
    views = torch.zeros(1, 2, b.OVERMIND_CHANNELS, b.REGIONS, b.REGIONS)
    # Give world 0 and world 1 very different global states (e.g., high vs low population/store).
    views[0, 0, b.KNOWN + 2:] = 1.5
    views[0, 1, b.KNOWN + 2:] = -0.5
    recall = torch.zeros(2, b.TOKENS, b.RECALL)
    with torch.no_grad():
        _, laying, _ = om(views, recall)
        # Inspect norm of difference in `whole` by feeding identical spatial maps, differing globals.
        seen = views.flatten(3).transpose(2, 3)
        near, hive = seen.split((b.KNOWN + 2, b.GLOBALS), -1)
        x = torch.cat((om.embed_hive(hive[:, :, :1]), om.embed(near)), 2)
        mem, _ = om.recall(x.flatten(1, 2), recall.reshape(1, -1, om.recall.hidden_size).contiguous())
        inp = (x + om.recollect(mem.view(1, 2, b.TOKENS, -1))).flatten(0, 1)
        th = om.think(inp)
        whole = (om.norm_hive(th[:, 0]) + torch.nn.functional.layer_norm(inp[:, 0], (inp.shape[-1],))) * 0.70710678
    diff = (whole[0] - whole[1]).norm().item() / (whole[0].norm().item() + 1e-6)
    assert diff > 0.25, f"whole representation collapsed across distinct worlds: rel_diff={diff:.4f}"
    assert laying[2].shape == (2,)


def test_rooted_cerebrate_creep_harvests_grass_and_pauses_while_moving():
    """Rooted Cerebrates siphon grass uniformly across full CREEP_RADIUS, dissolve meat first, and pause when crawling."""
    s = w.new_world(13)
    s.terrain[:, :] = w.LAND
    s.food[:, :] = 0.80
    s.meat[:, :] = 0.0
    s.store[0] = 2.0
    s.n_alive[1] = True
    s.n_y[1], s.n_x[1] = 120, 120
    s.n_hp[1] = w.OUTPOST_HP
    s.n_age[1] = 0
    s.n_inflow[1] = 0.0
    s.n_pull[1] = (0.0, 0.0)

    assert w.CREEP_RADIUS == w.CEREBRATE_RADIUS == 32
    assert b.OUTPOST_TOTAL_COST == pytest.approx(7.0)

    # Rooted: should harvest grass uniformly across center AND outer south rim, respecting CREEP_CAP.
    center_before = float(s.food[114:127, 114:127].sum())
    south_before = float(s.food[142:150, 114:127].sum())
    w._outposts_live(s)
    assert s.n_moving[1] == False
    assert s.store[0] > 2.0 + 0.10 - w.OUTPOST_UPKEEP
    assert s.n_inflow[1] <= w.CREEP_CAP + 1e-6
    assert s.n_inflow[1] > 0.10
    assert float(s.food[114:127, 114:127].sum()) < center_before
    assert float(s.food[142:150, 114:127].sum()) < south_before  # full r=32 reach, no north-edge bias

    # Carcasses anywhere inside CREEP_RADIUS dissolve first into hive store up to CREEP_MEAT_CAP.
    s.meat[146, 120] = 2.0  # 26 tiles south of Cerebrate
    s.meat[94, 120] = 2.0   # 26 tiles north of Cerebrate
    meat_before = float(s.meat.sum())
    g1_before = float(s.gathered[1])
    for _ in range(4):
        s.clock[w.TICK] += 1
        w._outposts_live(s)
    assert float(s.meat.sum()) < meat_before
    assert float(s.gathered[1]) > g1_before

    # Moving: should pause Creep harvesting and spend move upkeep instead.
    s.meat[:, :] = 0.0
    store_mid = float(s.store[0])
    food_mid = float(s.food[88:153, 88:153].sum())
    s.n_pull[1] = (1.0, 0.0)
    w._outposts_live(s)
    assert s.n_moving[1] == True
    assert float(s.food[88:153, 88:153].sum()) == food_mid
    assert s.store[0] < store_mid

    # Stubble floor: grass below CREEP_STUBBLE is never stripped.
    s.n_pull[1] = (0.0, 0.0)
    s.food[:, :] = w.CREEP_STUBBLE * 0.5
    s.n_inflow[1] = 0.0
    w._outposts_live(s)
    assert s.n_inflow[1] == 0.0
    assert abs(float(s.food[120, 120]) - w.CREEP_STUBBLE * 0.5) < 1e-6


def test_multi_template_morphs_train_and_migrate_from_v17():
    """Overmind chooses among 2 Worker + 3 Fighter learned templates, trains morph heads, and migrates v17 saves."""
    h = b.Hive(17, dreams=3, size="standard")
    try:
        for s in h.worlds:
            if s.drill[0] == 0:
                s.store[0] = 20.0
        om = h.brain.overmind
        assert om.morph_w.out_features == b.WORKER_TEMPLATES == 2
        assert om.morph_f.out_features == b.FIGHTER_TEMPLATES == 3
        assert om.traits_mu.out_features == b.N_TEMPLATES * w.N_TRAITS
        h.rounds = b.HIVE_CRITIC_WARMUP
        mw0 = om.morph_w.weight.detach().clone()
        mf0 = om.morph_f.weight.detach().clone()
        for _ in range(2 * b.ROLLOUT + 2):
            h.tick()
        while h.lessons:
            h._learn_one()
        assert not torch.equal(om.morph_w.weight.detach(), mw0) or not torch.equal(om.morph_f.weight.detach(), mf0)
    finally:
        h.pool.shutdown()


def test_conserved_living_biomass_has_zero_arbitrage():
    """Every unit of living Swarm biomass costs >= 1.0 real food spent (no cheap-egg or Outpost arbitrage)."""
    s = w.new_world(23)
    s.u_alive[:] = False
    s.n_alive[1:] = False
    assert b.swarm_biomass(s) == 0.0

    # 10 food of cheap Zerglings vs 10 food of heavy Ultralisks -> identical living biomass per food spent!
    tr_ling = (0.05, 0.15, 0.05, 0.90)
    tr_ultra = (0.90, 0.90, 0.05, 0.40)
    c_ling = w.trait_egg_cost(w.FIGHTER, *tr_ling)
    c_ultra = w.trait_egg_cost(w.FIGHTER, *tr_ultra)
    assert c_ultra > 1.8 * c_ling

    # Laying 1 Ultralisk egg must deduct >= exact intrinsic cost (no 0.55 stretch discount!)
    s.terrain[:, :] = w.LAND
    seen = np.ones((w.SIZE, w.SIZE), dtype=np.bool_)
    cy, cx = int(s.core[0]), int(s.core[1])
    ry, rx = cy // b.REGION, cx // b.REGION
    s.store[0] = c_ultra * 0.70  # below true cost: must refuse to lay
    assert w.lay(s, w.FIGHTER, ry, rx, b.REGION, seen, 1, 0, *tr_ultra) == 0
    s.store[0] = c_ultra * 1.50
    before = float(s.store[0])
    laid = w.lay(s, w.FIGHTER, ry, rx, b.REGION, seen, 1, 0, *tr_ultra)
    assert laid == 1
    paid = before - float(s.store[0])
    assert paid >= c_ultra - 1e-6

    # Paid incubating Ultralisk egg already counts for its exact invested biomass (zero hatch discontinuity).
    assert abs(b.swarm_biomass(s) * 100.0 - c_ultra) < 1e-5

    # Paid incubating Outpost egg ramps smoothly from BASE_EGG_COST[OUTPOST] -> OUTPOST_TOTAL_COST.
    s.e_alive[:] = False
    s.e_alive[0] = True
    s.e_brood[0] = 2
    s.e_kind[0] = w.OUTPOST
    s.e_left[0] = w.EGG_TICKS[w.OUTPOST]
    assert abs(b.swarm_biomass(s) * 100.0 - w.BASE_EGG_COST[w.OUTPOST]) < 1e-5
    s.e_left[0] = 0.0
    assert abs(b.swarm_biomass(s) * 100.0 - b.OUTPOST_TOTAL_COST) < 1e-5
    # Emergency spore eggs (brood == 0) do not inflate biomass before hatching.
    s.e_brood[0] = 0
    assert b.swarm_biomass(s) == 0.0

    # Check exact conservation for 1 living Ultralisk and 1 living Cerebrate
    s.e_alive[:] = False
    s.u_alive[0] = True
    s.u_kind[0] = w.FIGHTER
    s.u_traits[0] = tr_ultra
    assert abs(b.swarm_biomass(s) * 100.0 - c_ultra) < 1e-5
    s.n_alive[1] = True
    assert abs(b.swarm_biomass(s) * 100.0 - (c_ultra + b.OUTPOST_TOTAL_COST)) < 1e-5


def test_xxl_kv_cache_matches_parallel_sequence_and_slides():
    """XXL step-by-step KV-cached forward matches parallel sequence forward bit-for-bit and slides past window."""
    torch.manual_seed(42)
    om = b.Overmind("xxl").eval()
    params = sum(p.numel() for p in om.parameters())
    assert 15_000_000 <= params <= 24_000_000, f"unexpected XXL param count: {params}"
    assert om.temporal is not None

    # 1. Exact equivalence between T-step parallel causal forward and T single-step KV-cached calls (T <= TEMPORAL_WINDOW).
    t_steps, batch = 12, 2
    views = torch.randn(t_steps, batch, b.OVERMIND_CHANNELS, b.REGIONS, b.REGIONS)
    recall0 = torch.zeros(batch, b.TOKENS, b.SIZES["xxl"][1])
    with torch.no_grad():
        raw_par, lay_par, rec_par, kv_par = om(views, recall0, return_kv=True)
        rec = recall0.clone()
        kv = None
        raws, worths, whats = [], [], []
        for t in range(t_steps):
            r_t, l_t, rec, kv = om(views[t:t + 1], rec, kv_cache=kv, return_kv=True)
            raws.append(r_t)
            worths.append(l_t[2])
            whats.append(l_t[0])
        raw_seq = torch.cat(raws, dim=0)
        worth_seq = torch.cat(worths, dim=0)
        what_seq = torch.cat(whats, dim=0)
    assert (raw_par - raw_seq).abs().max().item() < 1e-4
    assert (lay_par[2] - worth_seq).abs().max().item() < 1e-4
    assert (lay_par[0] - what_seq).abs().max().item() < 1e-4
    assert (rec_par - rec).abs().max().item() < 1e-4
    assert (kv_par - kv).abs().max().item() < 1e-4

    # 2. Sliding KV cache stays bounded at TEMPORAL_WINDOW - 1 even past TEMPORAL_WINDOW thoughts.
    tm = om.temporal
    kv_s = None
    with torch.no_grad():
        for _ in range(b.TEMPORAL_WINDOW + 10):
            _, _, kv_s = tm(torch.randn(1, 1, b.SIZES["xxl"][0]), kv_cache=kv_s)
    assert kv_s.shape[4] == b.TEMPORAL_WINDOW - 1
    assert torch.isfinite(kv_s).all()


def test_outpost_spacing_respects_incubating_eggs():
    """Incubating OUTPOST eggs reserve OUTPOST_SPACING so Cerebrates never stack on the same region."""
    s = w.new_world(31)
    s.terrain[:, :] = w.LAND
    s.clock[w.OUTPOSTS_ON] = 1
    s.store[0] = 50.0
    seen = np.ones((w.SIZE, w.SIZE), dtype=np.bool_)
    opts = w.lay_options(s, seen, b.REGION)
    spots = np.argwhere(opts[w.OUTPOST])
    assert len(spots) > 0
    ry, rx = int(spots[0, 0]), int(spots[0, 1])
    assert w.lay(s, w.OUTPOST, ry, rx, b.REGION, seen, 1, 1) == 1
    opts_after = w.lay_options(s, seen, b.REGION)
    # Same region and any neighboring region within OUTPOST_SPACING of the incubating egg must be blocked.
    assert not opts_after[w.OUTPOST, ry, rx]
    egg_i = int(np.flatnonzero(s.e_alive & (s.e_kind == w.OUTPOST))[0])
    ey, ex = int(s.e_y[egg_i]), int(s.e_x[egg_i])
    for ny, nx in np.argwhere(opts_after[w.OUTPOST]):
        cy, cx = int(ny) * b.REGION + b.REGION // 2, int(nx) * b.REGION + b.REGION // 2
        assert np.hypot(ey - cy, ex - cx) >= w.OUTPOST_SPACING - 1e-6













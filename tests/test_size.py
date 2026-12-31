import os

import numpy as np
import pytest
import torch

import overmind
from overmind import brain as b
from overmind import world as w

F = w.FIGHTER


def test_big_fighters_are_dear_strong_and_efficient():
    build = 0.3, 0.33
    small, big = (*build, 0.0, 0.7), (*build, 1.0, 0.7)
    assert w.trait_hp(F, build[1], 1.0) == pytest.approx(4 * w.trait_hp(F, build[1], 0.0))
    assert w.trait_damage(F, build[0], 1.0) == pytest.approx(2.5 * w.trait_damage(F, build[0], 0.0))
    assert w.trait_egg_cost(F, *big) == pytest.approx(4 * w.trait_egg_cost(F, *small))
    assert w.trait_upkeep(F, *big) == pytest.approx(1.6 * w.trait_upkeep(F, *small))
    assert w.trait_egg_ticks(F, 1.0) == 2 * w.EGG_TICKS[F] and w.trait_egg_ticks(w.WORKER, 1.0) == w.EGG_TICKS[w.WORKER]
    grow = [w.trait_hp(F, 0.3, x) for x in np.linspace(0, 1, 9)]
    assert (np.diff(grow) > 0).all()  # every step counts
    for kind in (w.trait_hp, w.trait_damage):
        assert kind(w.WORKER, 0.5, 1.0) == kind(w.WORKER, 0.5, 0.0)  # workers still haul with it


def test_workers_cost_what_they_always_did():
    for t in ((0.07, 0.02, 0.2, 0.38), (1.0, 1.0, 1.0, 1.0)):
        load = 0.55 * t[0] ** 1.6 + 0.5 * t[1] ** 1.6 + 0.45 * t[2] ** 1.6 + 0.1 * t[3] ** 1.6
        assert w.trait_egg_cost(w.WORKER, *t) == pytest.approx(0.7 + load + 0.12 * sum(t[:3]) ** 2)
        assert w.trait_upkeep(w.WORKER, *t) == pytest.approx(0.0026 + 0.0018 * (t[0] ** 1.5 + t[1] ** 1.5) + 0.001 * t[2] ** 1.5 + 0.0003 * t[3] ** 1.5)


def test_the_overmind_knows_what_its_designs_cost():
    hive = b.Hive(seed=3, dreams=0, size="standard", map_size=64, device="cpu")
    try:
        mu = torch.randn(1, 16, b.N_TEMPLATES, w.N_TRAITS)
        costs, traits = hive._designed_costs(mu), mu.sigmoid()[0].numpy()
        for region in range(16):
            for kind, kinds in ((w.WORKER, range(b.WORKER_TEMPLATES)), (F, range(b.WORKER_TEMPLATES, b.N_TEMPLATES))):
                assert costs[0, kind].flat[region] == pytest.approx(min(w.trait_egg_cost(kind, *map(float, traits[region, k])) for k in kinds), rel=1e-5)
        s = hive.world
        for traits in ((0.3, 0.3, 0.1, 0.7), (0.8, 0.8, 1.0, 0.5)):
            before = w.earned_biomass(s)
            assert w._place_unit(s, np.zeros(w.MAX_UNITS, bool), *_free_spot(s), F, 3, 0, *traits, owner=0)
            assert w.earned_biomass(s) - before == pytest.approx(w.trait_egg_cost(F, *traits), rel=1e-5)
    finally:
        hive.pool.shutdown()


def _free_spot(s):
    return next((y, x) for y in range(64) for x in range(64) if w._free(s, y, x))


def test_older_brains_get_an_ultralisk_to_choose(tmp_path):
    hive = b.Hive(seed=3, dreams=0, size="standard", map_size=64, device="cpu")
    path = tmp_path / "old.pt"
    try:
        hive.save_brain(path)
    finally:
        hive.pool.shutdown()
    data = torch.load(path, weights_only=True)
    data["version"] = 29
    data["brain"]["overmind.traits_mu.bias"][:] = -1.8
    before = data["brain"]["overmind.traits_mu.weight"].clone()
    torch.save(data, path)
    found = b.read_checkpoint(path, "cpu")["brain"]
    size = found["overmind.traits_mu.bias"].view(b.N_TEMPLATES, w.N_TRAITS).sigmoid()
    assert size[-1, w.T_HAUL] > w.ULTRALISK and size[:-1, w.T_HAUL].max() < 0.2
    row = (b.N_TEMPLATES - 1) * w.N_TRAITS + w.T_HAUL
    assert not found["overmind.traits_mu.weight"][row].any()
    others = torch.arange(b.N_TEMPLATES * w.N_TRAITS) != row
    assert torch.equal(found["overmind.traits_mu.weight"][others], before[others])


def test_new_rules_replace_old_compiled_code(tmp_path):
    cache = tmp_path / "overmind" / "__pycache__"
    cache.mkdir(parents=True)
    rules = tmp_path / "overmind" / "world.py"
    for path, age in ((rules, 50), (cache / "choir._measure.nbi", 100), (cache / "world.step.nbi", 100), (cache / "brain.new.nbi", 10)):
        path.write_text("")
        os.utime(path, (1e9 - age, 1e9 - age))
    overmind.forget_old_rules(tmp_path / "overmind")
    assert sorted(p.name for p in cache.iterdir()) == ["brain.new.nbi", "world.step.nbi"]


def test_play_lays_every_fighter_kind_the_overmind_likes():
    """A slight favourite must not become the whole army: play used to take only the likeliest kind."""
    hive = b.Hive(3, dreams=0, size="standard", map_size=64, device="cpu", use_starter_kits=True)
    try:
        hive.set_learning(False)
        om = hive.brain.overmind
        with torch.no_grad():
            om.what.bias[w.FIGHTER] = 20.0
            om.morph_f.weight.zero_()
            om.morph_f.bias.copy_(torch.tensor([0.1, 0.0, 0.0]))
        kinds, place = set(), hive._place

        def noting(k, kind, *args, morph=-1, **kwargs):
            if kind == w.FIGHTER:
                kinds.add(int(morph))
            return place(k, kind, *args, morph=morph, **kwargs)

        hive._place = noting
        for _ in range(400):
            hive.world.store[0] = w.STORE_CAP
            hive.tick()
        assert len(kinds) == 3, kinds
    finally:
        hive.pool.shutdown()

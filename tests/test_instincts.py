import numpy as np
import torch

from overmind import brain as b
from overmind import instincts


def _save(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "a.pt"
    torch.save({"version": b.SAVE_VERSION, "drone_policy": "kit", "crawl": True, "voice": False, "map_size": 64,
                "brain": b.Brain("standard").state_dict()}, path)
    return path


def test_copies_differ_only_by_their_kits(tmp_path):
    path = _save(tmp_path)
    same = instincts.try_kits(path, [5, 6], (0, 10), seed=1, shift=0.0, checks=(4, 40))
    assert len(same) == 4
    for row in same:
        assert np.array_equal(row["results"][0], row["results"][1])
    other = instincts.try_kits(path, [5, 6], (0, 10), seed=1, shift=0.7, checks=(4, 40))
    assert any(not np.array_equal(row["results"][0], row["results"][1]) for row in other)


def test_usual_kits_reach_the_right_nests(tmp_path):
    om = b.Overmind("standard")
    om.kit_usual[0, 2], om.kit_usual[1, 12] = 1.0, -1.0
    width = om.worth.in_features
    facts = torch.zeros(2, b.NODE_KIT_FEAT_DIM)
    facts[0, 0] = 1.0  # the Core
    mu, _ = om.generate_kit(torch.zeros(2, width), torch.zeros(2, width), facts, torch.zeros(2, b.GRADE_MEM_DIM), torch.zeros(2, b.KIT_DIM))
    assert mu[0, 2] == 1.0 and mu[1, 12] == -1.0 and mu.abs().sum() == 2.0


def test_lessons_follow_biomass_and_ignore_luck(tmp_path):
    path, dice = _save(tmp_path), np.random.default_rng(0)

    def trials(useful):
        rows = []
        for i in range(600):
            change = (instincts.SHIFT * dice.standard_normal((2, b.KIT_DIM))).astype(np.float32)
            gain = useful * (200 * change[0, 2] - 150 * change[1, 12])
            luck, noise = 1000 * dice.random(), 80 * dice.standard_normal(2)
            rows.append(dict(island=i, thought=i % 3, change=change, results=np.array([[[luck + gain + noise[0], 0, 0]], [[luck - gain + noise[1], 0, 0]]])))
        return rows

    out = tmp_path / "b.pt"
    report = instincts.learn([trials(1.0)], path, out)
    usual = b.read_checkpoint(out, "cpu")["brain"]["overmind.kit_usual"]
    assert abs(float(usual.norm()) - instincts.STEP) < 1e-4
    assert usual[0, 2] > 0.6 and usual[1, 12] < -0.4 and report["sure"][0][2] > 5
    others = usual.clone()
    others[0, 2] = others[1, 12] = 0.0
    assert others.abs().max() < 0.15
    assert not usual[0, ~torch.from_numpy(b.CORE_KIT_MASK)].any()


def test_older_saves_have_no_usual_kit(tmp_path):
    path = _save(tmp_path)
    data = torch.load(path, weights_only=True)
    del data["brain"]["overmind.kit_usual"]
    data["version"] = 30
    torch.save(data, path)
    assert not b.read_checkpoint(path, "cpu")["brain"]["overmind.kit_usual"].any()


def test_boxed_in_drones_share_their_luck_too(tmp_path):
    """A drone that cannot do anything rolls dice of its own. Copies differed because of it."""
    from overmind import offline as off, world as w
    hive = off._RecordingHive(_save(tmp_path), mode="fresh", seeds=[5], scatter=0.0, sample_lay=True, map_size=64, use_starter_kits=True, device="cpu")
    try:
        hive.tick()
        hive.luck, acts = 7, []
        hive._feel = lambda: None
        s = hive.worlds[0]
        hive.stats[0][:, w.AROUND:w.AROUND + 16:4] = 1.0  # walls all around
        hive.stats[0][:, [w.CAN_EAT, w.CAN_ATTACK, w.CAN_GATHER]] = 0.0
        hive._step = lambda: acts.append(hive.all_actions[0][s.u_alive].copy())
        for noise in (1, 2):
            w.seed_rng(noise)
            hive.since_thought = 1
            hive.tick()
        assert len(set(acts[0].tolist())) > 1 and np.array_equal(acts[0], acts[1])
    finally:
        hive.pool.shutdown()

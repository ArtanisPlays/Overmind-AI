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


def test_recordings_hold_copies_and_go_on_undisturbed(tmp_path, monkeypatch):
    from overmind import offline as off
    monkeypatch.setattr(instincts, "LIFE", 12)
    path, copied = _save(tmp_path), tmp_path / "c.pt"
    job = dict(seeds=[5, 6, 7], thoughts=30, map_size=96, device="cpu", log_every=0, use_starter_kits=True)
    maybe, checked = instincts.Clones.maybe, []

    def watched(self, thought):
        def state():
            hive = self.hive
            return [np.array(x) for s in hive.worlds for x in s] + [hive.recall.clone(), hive.all_known.clone(), hive.node_kit_raw.copy(), hive.unit_order.copy(),
                                                                    np.array([hive.since_thought, hive.sample_kits, hive.kit_noise_scale]), torch.get_rng_state()]
        before, had = state(), len(self.rows)
        maybe(self, thought)
        if len(self.rows) > had:
            checked.append(all(torch.equal(a, z) if torch.is_tensor(a) else np.array_equal(a, z, equal_nan=a.dtype.kind == "f") for a, z in zip(before, state(), strict=True)))
            assert self.hive.lean_shift is None and self.hive.kit_shift is None and self.hive.luck is None

    monkeypatch.setattr(instincts.Clones, "maybe", watched)
    off.record_shard(path, copied, clones=4, **job)
    assert checked == [True, True]
    copies = off.load_shard(copied.with_suffix(".clones"))
    assert copies["count"] == 6 and copies["lean"].shape == (6, len(b.LEANS)) and copies["results"].shape == (6, 2, 3)
    assert (copies["results"][:, 0] != copies["results"][:, 1]).any()
    result = instincts.study([copied], path, tmp_path / "taught.pt", device="cpu")
    assert result["copies"] == 6 and b.read_checkpoint(tmp_path / "taught.pt", "cpu")["version"] == b.SAVE_VERSION


def test_overmind_learns_when_to_lean_where(tmp_path, monkeypatch):
    """Fighters pay off only while humans are around, workers always, and the rest is luck."""
    path, out = _save(tmp_path), tmp_path / "b.pt"
    torch.manual_seed(0)
    n, width = 3000, b.Overmind("standard").worth.in_features
    thoughts, senses = torch.randn(2 * n, width), torch.zeros(2 * n, b.GLOBALS)
    senses[:, 12] = (thoughts[:, 3] > 0).float() * 0.2 + 0.02 * thoughts[:, 3]
    camps = thoughts[:n, 3] > 0
    lean = torch.from_numpy(instincts.LEAN_SHIFT) * torch.randn(n, len(b.LEANS))
    kits = instincts.SHIFT * torch.randn(n, 2, b.KIT_DIM)
    half = 80 * lean[:, 0] + 200 * lean[:, 1] * camps - 60 * lean[:, 1] * ~camps + 250 * kits[:, 0, 2] + 200 * torch.randn(n)
    results = torch.stack((torch.stack((half, 0 * half, 0 * half), 1), torch.stack((-half, 0 * half, 0 * half), 1)), 1)
    monkeypatch.setattr(instincts, "_situations", lambda *a: ([thoughts[:n], senses[:n], torch.full((n,), 4), torch.randint(1000, (n,)), torch.arange(n) // 3,
                                                               kits, lean, results], [thoughts, senses]))
    report = instincts.study(["none.pt"], path, out, device="cpu")
    om = b.Overmind("standard")
    om.load_state_dict({k[9:]: v for k, v in b.read_checkpoint(out, "cpu")["brain"].items() if k.startswith("overmind.")})
    leans = om.leans(thoughts[:n])
    assert leans[camps, 1].mean() > 0.5 and leans[~camps, 1].mean() < 0.0 and leans[:, 0].mean() > 0.2
    assert leans[:, 3:].abs().mean() < 0.1 and report["skill"]["fighters"] > 5
    assert om.kit_usual[0, 2] > 0.5 and report["kit_step"] > 0.5


def test_leanings_tilt_eggs_and_places():
    om = b.Overmind("standard").eval()
    views, memory = torch.zeros(1, 2, b.OVERMIND_CHANNELS, 6, 6), torch.zeros((2, 37, om.recall.hidden_size))
    views[:, :, b.w.NEST_CHANNEL, 0, 0] = 1.0
    with torch.no_grad():
        before = om(views, memory)[1]
        om.lean_bias[1], om.lean_bias[6], om.lean_bias[7] = 1.0, 0.5, 2.0
        after = om(views, memory)[1]
    assert torch.allclose(after[0] - before[0], torch.tensor([0.0, 1.0, 0.0, 0.0]).expand(2, 4), atol=1e-5)
    assert torch.allclose(after[7] - before[7], torch.tensor([0.0, 0.0, 0.5]).expand(2, 3), atol=1e-5)
    pull = after[1] - before[1]
    assert not pull[:, :2].abs().max() > 1e-5 and abs(float(pull[0, 2, 0])) < 1e-5 and abs(float(pull[0, 2, 35]) - 2.0) < 1e-5

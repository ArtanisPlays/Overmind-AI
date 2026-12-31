import numpy as np
import torch

from overmind import brain as b
from overmind import offline as off
from overmind import wishes


def test_usual_wishes_leave_no_surprise():
    torch.manual_seed(0)
    usual = torch.tensor([[-1.5, -0.4, 0.0, 0.3, 1.0, 2.0]]).expand(40000, -1)
    more = wishes._surprise(usual + b.WISH_NOISE * torch.randn(usual.shape), usual)
    assert more.mean(0).abs().max() < 0.01 and more.std(0).min() > 0.1


def test_the_overmind_wants_what_pays_off_where_it_does(tmp_path, monkeypatch):
    """Harvest pays with many drones, pressure with few, vitality hurts everywhere. The other wishes do nothing."""
    torch.manual_seed(0)
    path, out = tmp_path / "brain.pt", tmp_path / "out.pt"
    brain = b.Brain("standard")
    torch.save({"version": b.SAVE_VERSION, "drone_policy": "kit", "crawl": True, "voice": True, "brain": brain.state_dict(), "rounds": 0}, path)
    n, width = 12000, brain.overmind.wish_head[0].in_features
    sees, wish = torch.randn(n, width), b.WISH_NOISE * torch.randn(n, 6)
    many = (sees[:, -20] > 0).float()
    worth = torch.stack((0.3 * many, torch.zeros(n), torch.full((n,), -0.2), torch.zeros(n), 0.3 * (1 - many), torch.zeros(n)), 1)
    grade = (worth * wish.tanh()).sum(1) + torch.randn(n)

    class NoArchive:
        chunk_len = 8

        def __init__(self, *args, **kwargs):
            pass

        def calibrate_advantages(self, *args, **kwargs):
            pass

        def silence_echo(self):
            pass
    monkeypatch.setattr(off, "ReplayArchive", NoArchive)
    monkeypatch.setattr(off, "load_shard", lambda *args, **kwargs: {"biomass": torch.zeros(8, 1)})
    monkeypatch.setattr(wishes, "situations", lambda *args: [sees, wish, torch.zeros(n, 6), grade, torch.arange(n) // 60])
    found = wishes.learn(["none.pt"], path, out, device="cpu")
    known = dict(zip(b.REWARDS, found["skill"]))
    assert min(known["harvest"], known["pressure"], known["vitality"]) > 4 and max(known[k] for k in ("delivery", "integrity", "solidarity")) < 4
    saved = b.read_checkpoint(out, "cpu")["brain"]
    brain.load_state_dict(saved)
    with torch.no_grad():
        want = brain.overmind.wish_head(sees)  # before tanh, as wishes this clear end up at its limits
    assert want[many > 0, 0].mean() > 2 * want[many == 0, 0].mean() > 0 and want[many == 0, 4].mean() > 2 * want[many > 0, 4].mean() > 0
    assert want[:, 2].mean() < -1 and want[:, [1, 3, 5]].abs().mean() < 0.3 * want[:, [0, 2, 4]].abs().mean()


def test_caution_keeps_noise_out():
    torch.manual_seed(1)
    n, worth, wish = 8000, torch.randn(8000), b.WISH_NOISE * torch.randn(8000, 6)
    terms = torch.cat((wish.tanh(), torch.randn(n, 30)), 1).double()
    picked, shrunk = (wishes._solve(terms, worth.double(), caution) for caution in (("pick", 5.0), ("shrink", 1e6)))
    assert picked[:6].abs().max() < 0.08 and not picked[6:].any() and shrunk[6:].abs().max() < 1e-2


def test_situations_are_read_from_recordings(tmp_path):
    shard = tmp_path / "s.pt"
    off.record_shard(None, shard, seeds=[1, 2], thoughts=24, map_size=64, size="standard", device="cpu", log_every=0, use_starter_kits=True)
    archive = off.ReplayArchive([shard], chunk_len=8)
    d = archive.shards[0]
    d["kit_node"] = torch.ones_like(d["kit_node"])  # young hives have no Cerebrates yet, so pretend
    d["kit_wish"] = torch.randn(len(d["kit_th"]), 6)
    d["kit_adv"] = torch.arange(len(d["kit_th"])).float()
    overmind = b.Overmind("standard")
    sees, wish, usual, grade, island = wishes.situations(archive, overmind, torch.device("cpu"))
    assert len(sees) == len(d["kit_th"]) and sees.shape[1] == overmind.wish_head[0].in_features and set(island.tolist()) == {0, 1}
    order = grade.long()
    assert torch.equal(wish, d["kit_wish"][order]) and not usual.any()
    assert np.allclose(sees[:, -b.GRADE_MEM_DIM:], d["kit_grade_mem"][order].float())


def test_the_overmind_senses_how_angry_humans_are(tmp_path):
    """The new sense is the last hive-wide number, and older brains and recordings go on as before."""
    hive = b.Hive(seed=3, dreams=0, size="standard", map_size=64, device="cpu", use_starter_kits=True)
    try:
        hive.set_learning(False)
        felt = []
        for camps in (0, 1, 3, 7):
            hive.world.counters[b.w.CAMPS_SACKED] = camps
            hive.since_thought = b.THOUGHT_EVERY
            hive.tick()
            felt.append(round(float(hive.view[0, -1, 0, 0]), 3))
        assert felt == [0.0, 0.333, 1.0, 1.0]
        path = tmp_path / "old.pt"
        hive.save_brain(path)
    finally:
        hive.pool.shutdown()
    new = torch.load(path, weights_only=True)
    old = {**new, "version": 28, "brain": {**new["brain"], "overmind.embed_hive.weight": new["brain"]["overmind.embed_hive.weight"][:, :-1]}}
    torch.save(old, path)
    weight = b.read_checkpoint(path, "cpu")["brain"]["overmind.embed_hive.weight"]
    assert weight.shape[1] == b.GLOBALS and torch.equal(weight[:, :-1], new["brain"]["overmind.embed_hive.weight"][:, :-1]) and not weight[:, -1].any()
    shard = tmp_path / "s.pt"
    off.record_shard(None, shard, seeds=[1], thoughts=16, map_size=64, size="standard", device="cpu", log_every=0, use_starter_kits=True)
    data = off.load_shard(shard)
    data["globals"] = data["globals"][..., :-1]
    off.save_shard(shard, data)
    assert off.ReplayArchive([shard], chunk_len=8).shards[0]["globals"].shape[-1] == b.GLOBALS

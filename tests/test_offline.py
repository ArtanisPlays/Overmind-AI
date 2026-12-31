"""Smoke and math tests for v20 variable-size episodic offline archive recording and AWR training."""

import json

import numpy as np
import pytest
import torch

from overmind import brain as b
from overmind import offline as off


def test_realized_returns_exact_finite_horizon():
    # Constant biomass B=2.0 -> zero net biomass gained over the finite episode!
    bio = torch.full((64, 3), 2.0)
    ret = off.compute_realized_returns(bio, gamma=1.0)
    assert torch.allclose(ret, torch.zeros_like(ret), atol=1e-5)

    # Ramp from 0.5 -> 2.5 -> exact remaining gain at t=0 is +2.0, at end is 0.0!
    ramp = torch.linspace(0.5, 2.5, 100)[:, None]
    r_ramp = off.compute_realized_returns(ramp, gamma=1.0)
    assert abs(float(r_ramp[0, 0]) - 2.0) < 1e-4
    assert abs(float(r_ramp[-1, 0]) - 0.0) < 1e-6


def test_global_awr_preserves_cross_chunk_advantage_contrast():
    """High-advantage B=1 chunks must produce strictly larger policy loss scale than low-advantage chunks."""
    torch.manual_seed(0)
    om = b.Overmind("standard").eval()
    T, B, R = 4, 1, 4  # test on 64x64 curriculum grid (4x4 regions)
    legal = torch.ones((T, B, b.w.N_BROODS, R * R), dtype=torch.bool)
    base_batch = {
        "near": torch.randn(T, B, b.KNOWN + 2, R, R),
        "globals": torch.randn(T, B, b.GLOBALS),
        "raw_voice": torch.randn(T, B, b.MESSAGES, R, R),
        "lay_active": torch.ones((T, B), dtype=torch.bool),
        "lay_kind": torch.zeros((T, B), dtype=torch.long),
        "lay_region": torch.zeros((T, B), dtype=torch.long),
        "lay_strain": torch.zeros((T, B), dtype=torch.long),
        "lay_morph": torch.zeros((T, B), dtype=torch.long),
        "lay_trait_z": torch.zeros((T, B, b.w.N_TRAITS)),
        "lay_legal": legal,
        "lay_may_wait": torch.ones((T, B), dtype=torch.bool),
        "returns": torch.ones((T, B)),
        "reg_returns": torch.zeros((T, B, R, R)),
        "horizon_targets": torch.ones((T, B, len(b.HORIZONS))),
        "valid": torch.ones((T, B), dtype=torch.bool),
    }
    hi = {**base_batch, "adv": torch.full((T, B), 1.5)}
    lo = {**base_batch, "adv": torch.full((T, B), -1.0)}
    with torch.no_grad():
        _, m_hi = off.awr_loss(om, hi, beta=2.0, max_weight=20.0, global_w_mean=2.0, use_awr=True)
        _, m_lo = off.awr_loss(om, lo, beta=2.0, max_weight=20.0, global_w_mean=2.0, use_awr=True)
    assert m_hi["w_mean"] > 50.0 * m_lo["w_mean"]
    assert m_hi["lay"] > 20.0 * m_lo["lay"]
    assert m_hi["voice"] > 10.0 * m_lo["voice"]


def test_record_shard_and_awr_end_to_end_curriculum(tmp_path):
    # Record 64x64 small-island and 96x96 medium-island shards from scratch and train jointly!
    shard_64 = tmp_path / "small64.pt"
    shard_96 = tmp_path / "med96.pt"
    m1 = off.record_shard(None, shard_64, mode="fresh", seeds=[201, 202], thoughts=20,
                          scatter=0.15, sample_lay=True, map_size=64, size="standard",
                          device="cpu", log_every=0)
    m2 = off.record_shard(None, shard_96, mode="fresh", seeds=[301], thoughts=20,
                          scatter=0.10, sample_lay=True, map_size=96, size="standard",
                           device="cpu", log_every=0, frontier_raids=True)
    assert not m1["frontier_raids"] and m2["frontier_raids"]
    assert m2["frontier_raids_launched"] == 0  # still inside the first year
    assert m1["map_size"] == 64 and m1["n_worlds"] == 2 and m1["thoughts"] == 20
    assert m2["map_size"] == 96 and m2["n_worlds"] == 1 and m2["thoughts"] == 20

    out_ckpt = tmp_path / "awr_v20.pt"
    off.train_xxl_awr(
        [shard_64, shard_96],
        donor_ckpt=None,
        out_path=out_ckpt,
        size="standard",
        phase1_steps=2,
        phase2_steps=2,
        grad_accum=1,
        chunk_len=8,
        device="cpu",
        log_every=2,
    )
    assert out_ckpt.exists()
    assert b.save_size(out_ckpt) == "standard"
    ckpt = b.read_checkpoint(out_ckpt, "cpu")
    assert ckpt["map_size"] == 96
    # Verify zero-shot loading onto a full 256x256 continent!
    loaded = b.Hive(99, dreams=0, size="standard", map_size=256, device="cpu")
    try:
        loaded.load(out_ckpt)
        loaded.tick()
    finally:
        loaded.pool.shutdown()


def test_calibrate_advantages_ignores_post_defeat_frames(tmp_path):
    """Post-defeat valid_ep=False padding frames must not skew mean_G, adv_mean, or adv_std."""
    shard = tmp_path / "defeat_mask.pt"
    t_len, n_w, n_reg = 16, 2, 4
    near = torch.zeros((t_len, n_w, b.KNOWN + 2, n_reg, n_reg), dtype=torch.float16)
    glob = torch.zeros((t_len, n_w, b.GLOBALS), dtype=torch.float16)
    bio_acq = torch.zeros((t_len, n_w, n_reg, n_reg), dtype=torch.float16)
    bio_acq[:4, :, 0, 0] = 1.0  # active frames have positive returns
    valid_ep = torch.zeros((t_len, n_w), dtype=torch.bool)
    valid_ep[:4, :] = True  # ticks 4..15 are post-defeat padding
    returns = off.compute_regional_returns(bio_acq, gamma=1.0).sum(dim=(2, 3))
    torch.save({
        "version": b.SAVE_VERSION,
        "map_size": 64,
        "near": near,
        "globals": glob,
        "raw_voice": torch.zeros((t_len, n_w, b.MESSAGES, n_reg, n_reg), dtype=torch.float16),
        "lay_active": torch.zeros((t_len, n_w), dtype=torch.bool),
        "lay_kind": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_region": torch.zeros((t_len, n_w), dtype=torch.int16),
        "lay_strain": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_morph": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_trait_z": torch.zeros((t_len, n_w, b.w.N_TRAITS), dtype=torch.float16),
        "lay_legal": torch.zeros((t_len, n_w, b.w.N_BROODS, n_reg * n_reg), dtype=torch.bool),
        "lay_may_wait": torch.ones((t_len, n_w), dtype=torch.bool),
        "acquired": torch.zeros((t_len, n_w), dtype=torch.float32),
        "bio_acquired": bio_acq,
        "biomass": torch.zeros((t_len, n_w), dtype=torch.float32),
        "valid_ep": valid_ep,
        "returns": returns,
        "reg_returns": off.compute_regional_returns(bio_acq, gamma=1.0),
        "horizon_targets": torch.zeros((t_len, n_w, len(b.HORIZONS)), dtype=torch.float32),
    }, shard)

    arch = off.ReplayArchive([shard], chunk_len=8)
    om = b.Overmind("standard").eval()
    cal = arch.calibrate_advantages(om, torch.device("cpu"), chunk_len=8)
    sinfo = cal["shards"]["defeat_mask"]
    assert sinfo["valid_frac"] == 0.25
    # Valid frames have returns [4, 3, 2, 1] -> mean = 2.5 -> 250.0 (unmasked would be 62.5)
    assert abs(sinfo["mean_G"] - 250.0) < 1e-2


def test_teacher_kl_distillation_with_illegal_masks_is_finite():
    """Distilling a larger teacher into a smaller student must produce finite loss & grads even with illegal actions."""
    torch.manual_seed(0)
    teacher = b.Overmind("large").eval()
    student = b.Overmind("standard").train()
    T, B, R = 4, 2, 4
    legal = torch.zeros((T, B, b.w.N_BROODS, R * R), dtype=torch.bool)
    legal[:, :, 0, :4] = True  # only workers legal in first 4 regions; fighters & outposts illegal
    batch = {
        "near": torch.randn(T, B, b.KNOWN + 2, R, R),
        "globals": torch.randn(T, B, b.GLOBALS),
        "raw_voice": torch.randn(T, B, b.MESSAGES, R, R),
        "lay_active": torch.ones((T, B), dtype=torch.bool),
        "lay_kind": torch.zeros((T, B), dtype=torch.long),
        "lay_region": torch.zeros((T, B), dtype=torch.long),
        "lay_strain": torch.zeros((T, B), dtype=torch.long),
        "lay_morph": torch.zeros((T, B), dtype=torch.long),
        "lay_trait_z": torch.zeros((T, B, b.w.N_TRAITS)),
        "lay_legal": legal,
        "lay_may_wait": torch.zeros((T, B), dtype=torch.bool),  # may_wait=False tests -inf masking
        "returns": torch.ones((T, B)) * 5.0,
        "reg_returns": torch.zeros((T, B, R, R)),
        "horizon_targets": torch.ones((T, B, len(b.HORIZONS))) * 5.0,
        "adv": torch.ones((T, B)) * 0.5,
        "valid": torch.ones((T, B), dtype=torch.bool),
    }
    loss, m = off.awr_loss(student, batch, teacher_overmind=teacher, kl_weight=0.5)
    assert torch.isfinite(loss) and m["kl"] >= 0.0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)


def test_calibrate_refresh_forecasts_updates_student_preserves_teacher(tmp_path):
    """refresh_forecasts=True must update student globals[14:20] to match Overmind's own forecasts while preserving globals_orig."""
    shard = tmp_path / "rf.pt"
    t_len, n_w, n_reg = 12, 2, 4
    glob = torch.zeros((t_len, n_w, b.GLOBALS), dtype=torch.float16)
    glob[:, :, 14:17] = 0.25
    bio_acq = torch.ones((t_len, n_w, n_reg, n_reg), dtype=torch.float16) * 0.05
    torch.save({
        "version": b.SAVE_VERSION,
        "map_size": 64,
        "near": torch.zeros((t_len, n_w, b.KNOWN + 2, n_reg, n_reg), dtype=torch.float16),
        "globals": glob,
        "raw_voice": torch.zeros((t_len, n_w, b.MESSAGES, n_reg, n_reg), dtype=torch.float16),
        "lay_active": torch.zeros((t_len, n_w), dtype=torch.bool),
        "lay_kind": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_region": torch.zeros((t_len, n_w), dtype=torch.int16),
        "lay_strain": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_morph": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_trait_z": torch.zeros((t_len, n_w, b.w.N_TRAITS), dtype=torch.float16),
        "lay_legal": torch.zeros((t_len, n_w, b.w.N_BROODS, n_reg * n_reg), dtype=torch.bool),
        "lay_may_wait": torch.ones((t_len, n_w), dtype=torch.bool),
        "acquired": torch.linspace(0.0, 2.0, t_len)[:, None].expand(t_len, n_w).clone(),
        "bio_acquired": bio_acq,
        "biomass": torch.zeros((t_len, n_w), dtype=torch.float32),
        "valid_ep": torch.ones((t_len, n_w), dtype=torch.bool),
        "returns": off.compute_regional_returns(bio_acq, gamma=1.0).sum(dim=(2, 3)),
        "reg_returns": off.compute_regional_returns(bio_acq, gamma=1.0),
        "horizon_targets": torch.zeros((t_len, n_w, len(b.HORIZONS)), dtype=torch.float32),
    }, shard)

    arch = off.ReplayArchive([shard], chunk_len=8)
    om = b.Overmind("standard").eval()
    with torch.no_grad():
        om.forecast_head.weight.zero_()
        om.forecast_head.bias.fill_(5.0)
    arch.calibrate_advantages(om, torch.device("cpu"), chunk_len=8, refresh_forecasts=True)
    d = arch.shards[0]
    assert torch.allclose(d["globals_orig"][:, :, 14:17].float(), torch.full((t_len, n_w, 3), 0.25))
    assert float(d["globals"][0, 0, 14]) == 0.0
    assert abs(float(d["globals"][1, 0, 14]) - 5.0) < 0.05


def test_elite_voice_filter_ignores_non_elite_episodes():
    """Voice AWR loss must only imitate voice fields from elite top-K% 5-year episodes."""
    torch.manual_seed(0)
    om = b.Overmind("standard").eval()
    T, B, R = 4, 2, 4
    legal = torch.ones((T, B, b.w.N_BROODS, R * R), dtype=torch.bool)
    base = {
        "near": torch.randn(T, B, b.KNOWN + 2, R, R),
        "globals": torch.randn(T, B, b.GLOBALS),
        "raw_voice": torch.full((T, B, b.MESSAGES, R, R), 1.5),
        "lay_active": torch.zeros((T, B), dtype=torch.bool),
        "lay_kind": torch.zeros((T, B), dtype=torch.long),
        "lay_region": torch.zeros((T, B), dtype=torch.long),
        "lay_strain": torch.zeros((T, B), dtype=torch.long),
        "lay_morph": torch.zeros((T, B), dtype=torch.long),
        "lay_trait_z": torch.zeros((T, B, b.w.N_TRAITS)),
        "lay_legal": legal,
        "lay_may_wait": torch.ones((T, B), dtype=torch.bool),
        "returns": torch.ones((T, B)),
        "reg_returns": torch.zeros((T, B, R, R)),
        "horizon_targets": torch.ones((T, B, len(b.HORIZONS))),
        "adv": torch.ones((T, B)),
        "valid": torch.ones((T, B), dtype=torch.bool),
    }
    with torch.no_grad():
        _, m_none = off.awr_loss(om, {**base, "voice_elite": torch.zeros((T, B), dtype=torch.bool)}, use_awr=True)
        _, m_elite = off.awr_loss(om, {**base, "voice_elite": torch.ones((T, B), dtype=torch.bool)}, use_awr=True)
    assert m_none["voice"] < 0.05
    assert m_elite["voice"] > 10.0 * m_none["voice"]


@pytest.mark.parametrize("crash_after", [1, 3, 4, 6])
def test_interrupted_training_continues_exactly(tmp_path, monkeypatch, request, crash_after):
    """Losing the machine in either phase must give the same brain as an undisturbed run."""
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)  # multithreaded sums on the CPU aren't repeatable to the last bit
    shard = tmp_path / "s.pt"
    off.record_shard(None, shard, seeds=[1, 2], thoughts=16, map_size=64, size="standard", device="cpu", log_every=0)

    def train(name, **options):
        return off.train_xxl_awr([shard], None, tmp_path / f"{name}.pt", size="standard", phase1_steps=3, phase2_steps=5,
                                 grad_accum=1, batch_size=2, chunk_len=8, device="cpu", log_every=2,
                                 final_calibration=False, **options)

    train("whole")
    state = tmp_path / "state.pt"
    real, calls = off.awr_loss, 0

    def crashing(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > crash_after:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(off, "awr_loss", crashing)
    with pytest.raises(KeyboardInterrupt):
        train("resumed", state_path=state, save_every=1)
    monkeypatch.setattr(off, "awr_loss", real)
    assert state.exists()
    with pytest.raises(ValueError, match="lr"):
        train("resumed", state_path=state, save_every=1, lr=1e-5)
    train("resumed", state_path=state, save_every=1)
    assert not state.exists()

    whole, resumed = (b.read_checkpoint(tmp_path / f"{name}.pt", "cpu") for name in ("whole", "resumed"))
    for key, value in whole["brain"].items():
        assert torch.equal(value, resumed["brain"][key]), key
    rows = [json.loads((tmp_path / f"{name}.history.json").read_text())["history"] for name in ("whole", "resumed")]
    for one, other in zip(*rows, strict=True):
        assert {**one, "elapsed_s": 0} == {**other, "elapsed_s": 0}


def test_training_sees_moments_as_often_as_they_happen(tmp_path):
    """Short lives must not crowd the early years, and kits of long and short lives count alike in the end."""
    shard = tmp_path / "s.pt"
    off.record_shard(None, shard, seeds=[1, 2, 3, 4], thoughts=240, map_size=64, size="standard", device="cpu", log_every=0, use_starter_kits=True)
    data = off.load_shard(shard)
    lived = [240, 240, 60, 40]
    for k, end in enumerate(lived):
        data["valid_ep"][:, k] = torch.arange(240) < end
        data["returns"][:, k] = 100.0 + k
    off.save_shard(shard, data)
    archive = off.ReplayArchive([shard], chunk_len=16)
    archive.shards[0]["returns"][:] = 100.0 + torch.arange(4)
    rng, seen, kits = np.random.default_rng(0), np.zeros(4), {}
    for _ in range(3000):
        x = archive.sample_batch(4, rng, torch.device("cpu"), cold_start_prob=0.0)
        who = (x["returns"][0] - 100).long().tolist()
        for i, k in enumerate(who):
            seen[k] += int(x["valid"][:, i].sum())
        for i, w in zip(x["kit_b"].tolist(), x["kit_iw"].tolist()) if "kit_b" in x else ():
            kits[who[i]] = kits.get(who[i], 0.0) + w
    per_moment = seen / np.array(lived)
    assert per_moment.max() < 1.8 * per_moment.min()  # it was 6 to 1 with games drawn evenly. Chunks fit less well at the end of a life
    events = np.bincount(archive.shards[0]["kit_world"].numpy()[archive.shards[0]["kit_p_inc"].numpy() > 0], minlength=4)
    per_kit = np.array([kits.get(k, 0.0) for k in range(4)]) / np.maximum(1, events)
    assert per_kit[events > 0].max() < 1.4 * per_kit[events > 0].min()



def test_last_step_of_the_forecast_is_computed_in_turns():
    """It must find what the Overmind's thoughts hold, and no game may be graded by a forecast that knows its ending."""
    torch.manual_seed(0)
    om = b.Overmind("standard").eval()
    t_len, n_w = 400, 40
    width = om.worth.in_features
    thoughts = torch.randn(t_len, n_w, width).half()
    regions = 0.3 * torch.randn(t_len, n_w)
    secret = torch.randn(width) / width ** 0.5
    returns = regions + 15.0 + 5.0 * thoughts.float() @ secret + torch.randn(t_len, n_w)
    archive = object.__new__(off.ReplayArchive)
    archive.tail_guard, archive.chunk_len = 0, 8
    archive.shards = [{"returns": returns, "n_reg": 4}]
    cpu, reading = torch.device("cpu"), [(regions, thoughts, None)]
    report = archive.solve_worth(om, cpu, reading)
    assert report["games"] == n_w and report["before"] < 0.1 < 0.6 < report["after"]
    guess = regions + om.worth(thoughts.float())[..., 0]
    assert float((guess.detach() - returns).square().mean() / returns.var()) < 0.4

    # Another ending for one group changes the weights that judge the others, never its own.
    before = [weight.clone() for weight, _ in archive.worth_turns]
    archive.shards[0]["returns"] = returns + 3.0 * thoughts[..., 0].float() * (torch.arange(n_w) % off.WORTH_TURNS == 2)
    archive.solve_worth(om, cpu, reading)
    same = [torch.allclose(old, new, atol=1e-9) for old, (new, _) in zip(before, archive.worth_turns)]
    assert same == [k == 2 for k in range(off.WORTH_TURNS)]

    # Pure luck teaches nothing but the usual result.
    archive.shards[0]["returns"] = regions + 15.0 + torch.randn(t_len, n_w)
    assert archive.solve_worth(om, cpu, reading)["after"] >= -0.05
    assert float(om.worth.weight.abs().mean()) < 0.02 and abs(float(om.worth.bias) - 15.0) < 0.2
    archive.shards = [{"returns": returns[:, :8], "n_reg": 4}]
    assert archive.solve_worth(om, cpu, [(regions[:, :8], thoughts[:, :8], None)]) is None


def test_overmind_does_not_hear_its_own_forecasts(tmp_path):
    """Only brains from before v32 do. Training hides them from the student and keeps them for a teacher."""
    shard, out = tmp_path / "s.pt", tmp_path / "o.pt"
    off.record_shard(None, shard, seeds=[1, 2], thoughts=16, map_size=64, size="standard", device="cpu", log_every=0)
    heard = slice(14, 14 + 2 * len(b.HORIZONS))
    data = off.load_shard(shard)
    assert not data["globals"][..., heard].any() and data["globals"][..., :14].any()
    data["globals"][..., heard] = 1.0
    off.save_shard(shard, data)
    archive = off.ReplayArchive([shard], chunk_len=8)
    archive.silence_echo()
    assert not archive.shards[0]["globals"][..., heard].any() and archive.shards[0]["globals_orig"][..., heard].all()

    off.train_xxl_awr([shard], None, out, size="standard", phase1_steps=1, phase2_steps=1, grad_accum=1, batch_size=1, chunk_len=8, device="cpu")
    assert b.read_checkpoint(out, "cpu")["echo"] is False
    old = torch.load(out, weights_only=True)
    del old["echo"]
    old["version"] = 31
    torch.save(old, out)
    assert b.read_checkpoint(out, "cpu")["echo"] is True
    hive = b.Hive(1, dreams=0, size="standard", map_size=64, device="cpu")
    try:
        assert not hive.echo
        hive.load(out, weights_only=True)
        assert hive.echo
        for _ in range(24):
            hive.tick()
        assert hive.view[:, b.KNOWN + 2:][:, heard].any()
    finally:
        hive.pool.shutdown()


def test_forecast_does_not_shout_down_decisions():
    """However large its last step is, the 5-year forecast stays the same but pulls on the thoughts only so hard."""
    torch.manual_seed(0)
    om = b.Overmind("standard")
    views = torch.randn(3, 2, b.OVERMIND_CHANNELS, 4, 4)
    pulls = []
    for size in (0.5, 1.0, 100.0):
        with torch.no_grad():
            om.worth.weight.mul_(size / om.worth.weight.norm())
        _, laying, _ = om(views, torch.zeros((2, 17, om.recall.hidden_size)))
        calm = off._calm_worth(om, laying)
        assert torch.allclose(calm, laying[2], atol=1e-3)
        thought, weight = torch.autograd.grad(om.worth(off._Softer.apply(laying[12], min(1.0, off.WORTH_PULL / size))).sum(), (laying[12], om.worth.weight), retain_graph=True)
        pulls.append(float(thought.norm(dim=1).mean()))
        assert torch.allclose(weight[0], laying[12].sum(0), rtol=1e-3)  # the last step itself learns as before
    assert abs(pulls[0] - 0.5) < 1e-3 and abs(pulls[1] - 1.0) < 1e-3 and abs(pulls[2] - 1.0) < 1e-3

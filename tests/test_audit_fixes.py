"""Regression tests for all 10 findings from the 5f5f749 project audit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate as ev_mod
import overmind.brain as b
import overmind.offline as off
import overmind.world as w
from overmind.chronicle import Chronicle, Frame


def test_audit_1_and_7_strict_resume_read_info_and_no_v21_core_heal(tmp_path):
    h = b.Hive(seed=17, dreams=1, size="standard", map_size=64, episode_ticks=80, device="cpu")
    ckpt = tmp_path / "full.pt"
    try:
        for _ in range(19):
            h.tick()
        # Set core HP below legacy 1.05 threshold on an undefeated v21 world (Finding #7).
        h.worlds[0].n_hp[0] = 0.8
        h.worlds[0].clock[w.DEFEATED] = 0
        h.save(ckpt)
        saved_life = h.lifetime_ticks
    finally:
        h.pool.shutdown()

    info = b.read_save_info(ckpt)
    assert info["version"] == b.SAVE_VERSION
    assert info["size"] == "standard"
    assert info["map_size"] == 64
    assert info["has_worlds"] is True
    assert info["n_worlds"] == 2
    assert info["episode_ticks"] == 80

    # Strict resume fails fast on world-count mismatch (Finding #1).
    h_bad_w = b.Hive(seed=1, dreams=0, size="standard", map_size=64, episode_ticks=80, device="cpu")
    try:
        with pytest.raises(ValueError, match="world count mismatch"):
            h_bad_w.load(ckpt, strict_resume=True)
    finally:
        h_bad_w.pool.shutdown()

    # Strict resume fails fast on map-size mismatch (Finding #1).
    h_bad_m = b.Hive(seed=1, dreams=1, size="standard", map_size=96, episode_ticks=80, device="cpu")
    try:
        with pytest.raises(ValueError, match="map_size mismatch"):
            h_bad_m.load(ckpt, strict_resume=True)
        # Explicit weights-only transfer succeeds cleanly.
        assert h_bad_m.load(ckpt, weights_only=True) == "weights_only"
    finally:
        h_bad_m.pool.shutdown()

    # Exact strict resume preserves tick, lifetime_ticks, and low v21 core HP (0.8, NOT 25.0).
    h_ok = b.Hive(seed=99, dreams=1, size="standard", map_size=64, episode_ticks=80, device="cpu")
    try:
        assert h_ok.load(ckpt, strict_resume=True) == "full"
        assert int(h_ok.worlds[0].clock[w.TICK]) == 19
        assert h_ok.lifetime_ticks == saved_life == 19
        assert float(h_ok.worlds[0].n_hp[0]) == pytest.approx(0.8, abs=1e-5)
    finally:
        h_ok.pool.shutdown()


def test_audit_3_defeated_island_freezes_immediately_while_sibling_continues(tmp_path):
    # Direct simulator test: strict core collapse freezes acquired biomass on subsequent ticks.
    s = w.new_world(42, map_size=64)
    s.clock[w.STRICT_EPISODE] = 1
    cache = w.new_cache(64)
    # Place a rooted Cerebrate surrounded by abundant food and living workers.
    cy, cx = int(s.core[0]), int(s.core[1])
    s.n_alive[1] = True
    s.n_y[1], s.n_x[1] = cy, min(60, cx + 6)
    s.n_hp[1] = 20.0
    s.n_role[1] = 1
    s.food[max(0, cy - 4):min(64, cy + 5), max(0, cx - 4):min(64, cx + 10)] = 2.0
    actions = np.zeros(w.MAX_UNITS, dtype=np.int64)
    signals = np.zeros(w.MAX_UNITS, dtype=np.int64)
    reward = np.zeros(w.MAX_UNITS, dtype=np.float32)
    done = np.zeros(w.MAX_UNITS, dtype=np.bool_)

    # Collapse core cleanly via strict defeat.
    s.n_hp[0] = 0.0
    s.n_alive[0] = False
    s.clock[w.DEFEATED] = 1
    acq_at_defeat = float(s.total_acquired[0])
    tick_at_defeat = int(s.clock[w.TICK])

    for _ in range(32):
        w.step_cached(s, cache, actions, signals, reward, done)
    assert float(s.total_acquired[0]) == pytest.approx(acq_at_defeat, abs=1e-9)
    assert int(s.clock[w.TICK]) == tick_at_defeat

    # Also verify uncached reference step() obeys the identical freeze rule.
    for _ in range(16):
        w.step(s, actions, signals, reward, done)
    assert float(s.total_acquired[0]) == pytest.approx(acq_at_defeat, abs=1e-9)
    assert int(s.clock[w.TICK]) == tick_at_defeat

    # Evaluate two islands where island 0 is defeated early and island 1 survives.
    h = b.Hive(seed=3, dreams=0, size="standard", map_size=64, episode_ticks=200, device="cpu")
    ckpt = tmp_path / "std.pt"
    try:
        h.save_brain(ckpt)
    finally:
        h.pool.shutdown()

    trial = ev_mod.Trial(ckpt, islands=(100, 101), seed=7, device="cpu", map_size=64, episode_ticks=200)
    try:
        for _ in range(8):
            trial.tick()
        # Defeat island 0 cleanly.
        trial.worlds[0].n_hp[0] = 0.0
        trial.worlds[0].n_alive[0] = False
        trial.worlds[0].clock[w.DEFEATED] = 1
        trial.defeat_tick[0] = int(trial.worlds[0].clock[w.TICK])
        acq0 = float(trial.worlds[0].total_acquired[0])
        sq0 = trial.squad_ticks[0].copy()
        tick1_before = int(trial.worlds[1].clock[w.TICK])

        for _ in range(24):
            trial.tick()

        assert float(trial.worlds[0].total_acquired[0]) == pytest.approx(acq0, abs=1e-9)
        assert np.array_equal(trial.squad_ticks[0], sq0)
        assert int(trial.worlds[1].clock[w.TICK]) == tick1_before + 24
    finally:
        trial.pool.shutdown()


def test_audit_5_and_6_small_archive_phase_nan_and_inactive_voice_kl(tmp_path, monkeypatch):
    # Empty archive rejected.
    with pytest.raises(ValueError, match="at least one shard"):
        off.ReplayArchive([], chunk_len=4)

    # Tiny 4-frame shard with only ONE valid cer>0 frame (previously caused NaN std).
    t_len, n_w, n_reg = 8, 2, 4
    shard_path = tmp_path / "tiny.pt"
    cer = torch.zeros((t_len, n_w), dtype=torch.int8)
    cer[3, 0] = 1  # single cer>0 frame!
    near = torch.zeros((t_len, n_w, b.KNOWN + 2, n_reg, n_reg), dtype=torch.float16)
    near[:, :, w.N_CHANNELS] = 1.0  # explored passable land so appeal/voice heads are unmasked
    torch.save({
        "version": b.SAVE_VERSION,
        "map_size": 64,
        "near": near,
        "globals": torch.zeros((t_len, n_w, b.GLOBALS), dtype=torch.float16),
        "raw_voice": torch.randn((t_len, n_w, b.MESSAGES, n_reg, n_reg), dtype=torch.float16),
        "lay_active": torch.zeros((t_len, n_w), dtype=torch.bool),
        "lay_kind": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_region": torch.zeros((t_len, n_w), dtype=torch.int16),
        "lay_strain": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_morph": torch.zeros((t_len, n_w), dtype=torch.int8),
        "lay_trait_z": torch.zeros((t_len, n_w, w.N_TRAITS), dtype=torch.float16),
        "lay_legal": torch.ones((t_len, n_w, w.N_BROODS, n_reg * n_reg), dtype=torch.bool),
        "lay_may_wait": torch.ones((t_len, n_w), dtype=torch.bool),
        "acquired": torch.linspace(0.0, 1.0, t_len).unsqueeze(1).expand(t_len, n_w).clone(),
        "bio_acquired": torch.full((t_len, n_w, n_reg, n_reg), 0.01, dtype=torch.float16),
        "biomass": torch.linspace(0.1, 1.0, t_len).unsqueeze(1).expand(t_len, n_w).clone(),
        "bio_delta": torch.full((t_len, n_w, n_reg, n_reg), 0.01, dtype=torch.float16),
        "valid_ep": torch.ones((t_len, n_w), dtype=torch.bool),
        "returns": torch.linspace(1.0, 0.1, t_len).unsqueeze(1).expand(t_len, n_w).clone(),
        "reg_returns": torch.full((t_len, n_w, n_reg, n_reg), 0.05, dtype=torch.float32),
        "horizon_targets": torch.ones((t_len, n_w, len(b.HORIZONS)), dtype=torch.float32),
        "pop": torch.full((t_len, n_w), 5, dtype=torch.int16),
        "cer": cer,
    }, shard_path)

    # Shard shorter than chunk_len rejected cleanly.
    with pytest.raises(ValueError, match="shorter than chunk_len"):
        off.ReplayArchive([shard_path], chunk_len=16)

    # Loads with weights_only=True (Finding #9) and calibrates cleanly with 1-sample phase (Finding #5).
    arch = off.ReplayArchive([shard_path], chunk_len=4)
    om = b.Overmind("standard")
    cal = arch.calibrate_advantages(om, torch.device("cpu"), chunk_len=4)
    assert np.isfinite(cal["adv_mean"]) and np.isfinite(cal["adv_std"]) and np.isfinite(cal["global_w_mean"])
    assert torch.isfinite(arch.shards[0]["adv"]).all()

    monkeypatch.setattr(b, "OVERMIND_DRONE_VOICE", True)
    # Finding #6b: pure teacher KL distillation with ALL lay_active=False still trains voice heads!
    teacher = b.Overmind("standard").eval()
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(0.05)
    rng = np.random.default_rng(0)
    batch = arch.sample_batch(2, rng, torch.device("cpu"))
    assert not bool(batch["lay_active"].any())
    om.zero_grad(set_to_none=True)
    loss, m = off.awr_loss(om, batch, use_awr=False, policy_scale=0.0, teacher_overmind=teacher, kl_weight=1.0)
    assert m["kl"] > 0.0
    loss.backward()
    assert om.appeal.weight.grad is not None and float(om.appeal.weight.grad.abs().sum().item()) > 0.0


def test_audit_8_evaluation_independent_of_island_order_and_batch(tmp_path):
    h = b.Hive(seed=11, dreams=0, size="standard", map_size=64, episode_ticks=200, device="cpu")
    ckpt = tmp_path / "std_eval.pt"
    try:
        h.save_brain(ckpt)
    finally:
        h.pool.shutdown()

    r_solo = ev_mod.evaluate(ckpt, ticks=64, islands=[100], seed=7, device="cpu", map_size=64)
    r_ab = ev_mod.evaluate(ckpt, ticks=64, islands=[100, 101], seed=7, device="cpu", map_size=64)
    r_ba = ev_mod.evaluate(ckpt, ticks=64, islands=[101, 100], seed=7, device="cpu", map_size=64)

    solo_100 = r_solo["islands"][0]
    ab_100 = r_ab["islands"][0]
    ba_100 = r_ba["islands"][1]
    assert ab_100["acquired_biomass"] == pytest.approx(solo_100["acquired_biomass"], abs=1e-6)
    assert ba_100["acquired_biomass"] == pytest.approx(solo_100["acquired_biomass"], abs=1e-6)
    assert ab_100["egg_spend"] == pytest.approx(solo_100["egg_spend"], abs=1e-6)
    assert ba_100["egg_spend"] == pytest.approx(solo_100["egg_spend"], abs=1e-6)
    assert ab_100["population"] == pytest.approx(solo_100["population"], abs=1e-6)
    assert ba_100["population"] == pytest.approx(solo_100["population"], abs=1e-6)


def test_audit_10_chronicle_episode_reset():
    ch = Chronicle()
    s = w.new_world(5, map_size=64)
    s.clock[w.TICK] = 500
    f1 = Frame.capture(s, False)
    ch.frames.append(f1)
    ch.last[(w.HATCH, 0)] = 500
    ch.reset_episode(episode_id=1)
    assert len(ch.frames) == 0
    assert len(ch.last) == 0
    assert ch.episode_id == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for XXL graph test")
def test_audit_2_xxl_cuda_graph_kv_valid_survives_smaller_eager_pass_and_reset():
    h = b.Hive(seed=44, islands=(1, 2, 3, 4), size="xxl", map_size=64, episode_ticks=20000, device="cuda")
    try:
        # Advance until XXL's sliding temporal window is full (TEMPORAL_WINDOW = 64 thoughts = 512 ticks)
        # plus several CUDA-graph-replayed thoughts.
        for _ in range(544):
            h.tick()
        assert h.temporal_kv is not None
        assert tuple(h.temporal_kv_valid.shape) == (4, b.TEMPORAL_WINDOW - 1)

        # Simulate a smaller eager training minibatch (B=2) overwriting overmind._last_kv_valid!
        small_views = torch.zeros((2, 2, b.KNOWN + 2 + b.GLOBALS, 4, 4), device="cuda")
        small_rec = torch.zeros((2, h.n_tokens, h.brain.overmind.recall.hidden_size), device="cuda")
        with torch.no_grad():
            h.brain.overmind(small_views, small_rec, return_kv=True)
        assert h.brain.overmind._last_kv_valid.shape[0] == 2

        # Next live thought runs through the CUDA graph and MUST still maintain shape (4, 63)!
        for _ in range(8):
            h.tick()
        assert tuple(h.temporal_kv_valid.shape) == (4, b.TEMPORAL_WINDOW - 1)

        # Resetting a high-index world (index 3) must succeed cleanly with zero shape error.
        h._reset_world(3)
        assert not bool(h.temporal_kv_valid[3].any())
        assert bool(h.temporal_kv_valid[0].all())
        for _ in range(16):
            h.tick()
        assert tuple(h.temporal_kv_valid.shape) == (4, b.TEMPORAL_WINDOW - 1)
    finally:
        h.pool.shutdown()

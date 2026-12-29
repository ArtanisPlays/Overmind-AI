"""Verification suite for v23: Overmind Brood Starter-Kits + 512-tick Grade Memory."""

from pathlib import Path

import numpy as np
import pytest
import torch

from overmind import brain as b
from overmind import offline as off
from overmind import world as w


def _rotate_stats_cw90(st: torch.Tensor, call: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate directional drone senses 90 degrees clockwise: UP->RIGHT, RIGHT->DOWN, DOWN->LEFT, LEFT->UP."""
    out = st.clone()
    around = st[:, w.AROUND:w.AROUND + 16].view(-1, 4, 4)
    # New [UP, DOWN, LEFT, RIGHT] reads old [LEFT, RIGHT, DOWN, UP].
    rot_around = torch.stack((around[:, 2], around[:, 3], around[:, 1], around[:, 0]), dim=1)
    out[:, w.AROUND:w.AROUND + 16] = rot_around.reshape(-1, 16)
    # Vector (dy, dx) rotated 90 deg CW (screen coords: +y down, +x right) -> (dx, -dy).
    out[:, w.HOME + 1] = st[:, w.HOME + 2]
    out[:, w.HOME + 2] = -st[:, w.HOME + 1]
    for p in range(w.PHEROMONES):
        out[:, w.TRAIL + 3 * p + 1] = st[:, w.TRAIL + 3 * p + 2]
        out[:, w.TRAIL + 3 * p + 2] = -st[:, w.TRAIL + 3 * p + 1]
    rot_call = torch.stack((call[:, 1], -call[:, 0]), dim=-1)
    return out, rot_call


def test_starter_kit_rotation_equivariance_and_caste_isolation():
    """v23 Starter-Kits are strictly 4-way rotation-equivariant, uniform at 0, and isolate Workers vs Fighters."""
    torch.manual_seed(42)
    n = 6
    stats = torch.zeros((n, w.N_STATS), dtype=torch.float32)
    stats[3:, w.KIND] = 1.0
    stats[:, w.ENERGY] = torch.linspace(0.2, 0.9, n)
    stats[:, w.HEALTH] = torch.linspace(0.4, 1.0, n)
    stats[:, w.LOAD] = torch.linspace(0.0, 0.95, n)
    stats[:, w.FOOD_HERE] = 0.6
    stats[:, w.MEAT_HERE] = 0.3
    stats[:, w.ALLIES_NEAR] = 0.4
    stats[:, w.FIGHTERS_NEAR] = 0.2
    stats[:, w.CAN_EAT] = 1.0
    stats[:, w.CAN_ATTACK] = 1.0
    stats[:, w.CAN_GATHER] = 1.0
    # Populate directional senses (food, meat, critter, home, trails) with zero blocked tiles.
    around = torch.rand((n, 4, 4))
    around[:, :, 0] = 0.0
    stats[:, w.AROUND:w.AROUND + 16] = around.reshape(n, 16)
    stats[:, w.HOME] = 0.8
    stats[:, w.HOME + 1] = -0.6
    stats[:, w.HOME + 2] = 0.8
    for p in range(w.PHEROMONES):
        stats[:, w.TRAIL + 3 * p] = 0.5
        stats[:, w.TRAIL + 3 * p + 1] = 0.4 * (p - 1)
        stats[:, w.TRAIL + 3 * p + 2] = 0.3 * (2 - p)
    call = torch.tensor([[0.5, -0.3]] * n, dtype=torch.float32)

    # 1. Zero kit -> exact uniform over all 7 legal actions and 4 signals.
    z_kit = torch.zeros((n, b.KIT_DIM), dtype=torch.float32)
    a_z, s_z = b.kit_action_logp(stats, z_kit, call)
    torch.testing.assert_close(a_z.exp(), torch.full((n, w.N_ACTIONS), 1.0 / w.N_ACTIONS), atol=1e-5, rtol=0)
    torch.testing.assert_close(s_z.exp(), torch.full((n, w.N_SIGNALS), 1.0 / w.N_SIGNALS), atol=1e-5, rtol=0)

    # 2. Random kit -> exact 90-degree CW rotation equivariance.
    kit = b.KIT_BOUND * torch.tanh(torch.randn((n, b.KIT_DIM)))
    a0, s0 = b.kit_action_logp(stats, kit, call)
    st_r, call_r = _rotate_stats_cw90(stats, call)
    a1, s1 = b.kit_action_logp(st_r, kit, call_r)
    p0, p1 = a0.exp(), a1.exp()
    torch.testing.assert_close(p1[:, w.EAT], p0[:, w.EAT], atol=1e-5, rtol=0)
    torch.testing.assert_close(p1[:, w.ATTACK], p0[:, w.ATTACK], atol=1e-5, rtol=0)
    torch.testing.assert_close(p1[:, w.GATHER], p0[:, w.GATHER], atol=1e-5, rtol=0)
    # UP->RIGHT, RIGHT->DOWN, DOWN->LEFT, LEFT->UP
    torch.testing.assert_close(p1[:, w.RIGHT], p0[:, w.UP], atol=1e-5, rtol=0)
    torch.testing.assert_close(p1[:, w.DOWN], p0[:, w.RIGHT], atol=1e-5, rtol=0)
    torch.testing.assert_close(p1[:, w.LEFT], p0[:, w.DOWN], atol=1e-5, rtol=0)
    torch.testing.assert_close(p1[:, w.UP], p0[:, w.LEFT], atol=1e-5, rtol=0)
    torch.testing.assert_close(s1.exp(), s0.exp(), atol=1e-5, rtol=0)

    # 3. Worker vs Fighter caste parameters are 100% isolated.
    kit2 = kit.clone()
    kit2[:, :b.CASTE_KIT_DIM] += 0.5
    a2, _ = b.kit_action_logp(stats, kit2, call)
    assert not torch.allclose(a2[:3], a0[:3])
    torch.testing.assert_close(a2[3:], a0[3:], atol=1e-6, rtol=0)


def test_cpu_numba_kit_matches_pytorch_deterministic():
    """Fused CPU Numba _drone_act_kit_cpu agrees with PyTorch kit_action_logp including Cerebrate rally."""
    n_fine = 16
    stats_all = np.zeros((1, 4, w.N_STATS), dtype=np.float32)
    alive = np.array([True, True, True, True], dtype=np.bool_)
    ys = np.array([10, 10, 20, 20], dtype=np.int64)
    xs = np.array([10, 10, 20, 20], dtype=np.int64)

    # Drone 0: Worker owned by Core (owner=0) on food -> kit favors GATHER.
    stats_all[0, 0, w.CAN_GATHER] = 1.0
    stats_all[0, 0, w.OWNER] = 0.0
    # Drone 1: Fighter owned by Cerebrate 1 (owner=1) with rally pointing RIGHT (+x) -> favors RIGHT.
    stats_all[0, 1, w.KIND] = 1.0
    stats_all[0, 1, w.OWNER] = 1.0
    stats_all[0, 1, w.CEREB_AURA] = 1.0
    # Drone 2: Worker owned by Core with food UP -> kit favors food_dir -> favors UP.
    stats_all[0, 2, w.OWNER] = 0.0
    stats_all[0, 2, w.AROUND + 1] = 1.0  # UP food = 1.0
    # Drone 3: Feral Worker (owner=-1) -> safely falls back to Core kit (favors GATHER).
    stats_all[0, 3, w.CAN_GATHER] = 1.0
    stats_all[0, 3, w.OWNER] = -1.0

    node_kits = np.zeros((1, w.MAX_NODES, b.KIT_DIM), dtype=np.float32)
    o_act = b.KIT_DIR_FEAT + b.KIT_RANK * b.KIT_BODY_FEAT + b.KIT_RANK * b.KIT_DIR_FEAT
    # Core Worker kit: strong w_dir[food=1]=+12, strong GATHER bias=+14.
    node_kits[0, 0, 1] = 12.0
    node_kits[0, 0, o_act + 2 * (1 + b.KIT_BODY_FEAT)] = 14.0
    # Cerebrate 1 Fighter kit: strong w_dir[rally=8]=+15.
    node_kits[0, 1, b.CASTE_KIT_DIM + 8] = 15.0

    node_rally = np.zeros((1, w.MAX_NODES, n_fine, n_fine, 4), dtype=np.float32)
    node_rally[0, 1, :, :, 3] = 1.0  # Fighter rally dx = +1.0 (RIGHT)
    has_rally = np.zeros((1, w.MAX_NODES), dtype=np.bool_)
    has_rally[0, 1] = True

    out_a = np.full((1, 4), -1, dtype=np.int64)
    out_g = np.full((1, 4), -1, dtype=np.int64)
    pop = b._drone_act_kit_cpu(0, alive, ys, xs, stats_all, node_kits, node_rally, has_rally, out_a, out_g)
    assert pop == 4
    assert out_a[0, 0] == w.GATHER
    assert out_a[0, 1] == w.RIGHT
    assert out_a[0, 2] == w.UP
    assert out_a[0, 3] == w.GATHER

    # Verify PyTorch kit_action_logp agrees on argmax for all 4 drones.
    owners = [0, 1, 0, 0]
    kits_t = torch.from_numpy(node_kits[0, owners])
    calls_t = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    pt_a, _ = b.kit_action_logp(torch.from_numpy(stats_all[0]), kits_t, calls_t)
    assert pt_a.argmax(dim=1).tolist() == [w.GATHER, w.RIGHT, w.UP, w.GATHER]


def test_grade_memory_review_cadence_and_cerebrate_field(tmp_path):
    """Core and Cerebrates get birth kits, update Grade Memory at 512 ticks, emit rally fields, and save/load."""
    h = b.Hive(seed=17, dreams=0, size="standard", map_size=64, episode_ticks=4000, device="cpu")
    try:
        h.set_learning(False)
        h.sample_kits = True
        # Tick 0: Core receives its birth Starter-Kit immediately.
        h.tick()
        assert bool(h.node_kit_active[0, 0])
        assert int(h.node_last_review[0, 0]) == 0
        assert int(h.node_reviews[0, 0]) == 0
        assert len(h._last_kit_events) == 1
        assert float(np.abs(h.node_kit_raw[0, 0]).max()) > 0.0

        # Place a grown Cerebrate in slot 1 with non-zero tactical field and tick to next thought.
        s = h.world
        s.n_alive[1] = True
        s.n_y[1], s.n_x[1] = min(56, int(s.n_y[0]) + 10), min(56, int(s.n_x[0]) + 10)
        s.n_hp[1] = w.OUTPOST_HP
        s.n_role[1] = 1
        s.n_brood[1] = 77
        s.food[int(s.n_y[1]) - 4:int(s.n_y[1]) + 4, int(s.n_x[1]) - 4:int(s.n_x[1]) + 4] = 1.0
        for _ in range(b.THOUGHT_EVERY):
            h.tick()
        assert bool(h.node_kit_active[0, 1])
        assert int(h.node_kit_birth_brood[0, 1]) == 77
        assert bool(h.node_has_rally[0, 1])
        assert float(np.abs(h.node_rally[0, 1]).max()) > 0.0

        # Advance past 512 ticks so Core closes its first window and populates Grade Memory.
        for _ in range(b.KIT_REVIEW_TICKS):
            h.tick()
        assert int(h.node_reviews[0, 0]) >= 1
        assert np.all(np.isfinite(h.node_grade_mem[0, 0]))
        # Diagnostic hooks (compare_actions, explain) work cleanly in Starter-Kit mode.
        alive, live_p, quiet_p = h.compare_actions()
        assert len(alive) == int(s.u_alive.sum())
        assert live_p.shape == quiet_p.shape
        if len(alive):
            ap, gp = h.explain(int(alive[0]))
            assert abs(sum(ap) - 1.0) < 1e-4
            assert abs(sum(gp) - 1.0) < 1e-4

        # Full save/load round-trip preserves node Starter-Kits and Grade Memory bit-identically.
        ckpt = tmp_path / "v23_state.pt"
        h.save(ckpt)
        h2 = b.Hive(seed=99, dreams=0, size="standard", map_size=64, episode_ticks=4000, device="cpu")
        try:
            mode = h2.load(ckpt, strict_resume=True)
            assert mode == "full"
            np.testing.assert_allclose(h2.node_kit_raw, h.node_kit_raw, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(h2.node_grade_mem, h.node_grade_mem, atol=0.0, rtol=0.0)
            np.testing.assert_array_equal(h2.node_reviews, h.node_reviews)
        finally:
            h2.pool.shutdown()
    finally:
        h.pool.shutdown()


def test_offline_record_and_awr_trains_overmind_kit_head(tmp_path):
    """Offline archive records sparse kit events and 512-tick AlphaZero AWR trains kit_head + kit_logstd."""
    shard_path = tmp_path / "v23_shard.pt"
    meta = off.record_shard(
        None, shard_path,
        mode="fresh", seeds=[101, 102], thoughts=140,
        sample_lay=True, sample_kit=True, map_size=64, size="standard",
        device="cpu", log_every=0,
    )
    assert meta["kit_events"] >= 4  # at least birth + 1 review per island
    d = torch.load(shard_path, map_location="cpu", weights_only=True)
    assert "kit_th" in d and "kit_z" in d and "kit_grade_mem" in d
    assert int(d["kit_end_th"].min()) >= 0
    assert d["kit_z"].shape[1] == b.KIT_DIM
    assert d["kit_grade_mem"].shape[1] == b.GRADE_MEM_DIM

    out_ckpt = tmp_path / "v23_awr.pt"
    res = off.train_xxl_awr(
        [shard_path], None, out_ckpt,
        size="standard", phase1_steps=4, phase2_steps=6, grad_accum=1,
        batch_size=2, chunk_len=64, lr=1e-3, device="cpu", log_every=10,
    )
    assert out_ckpt.exists()
    saved = b.read_checkpoint(out_ckpt, "cpu")
    # kit_head output layer started at strict zeros; AWR must have updated both kit_head and kit_logstd!
    assert float(saved["brain"]["overmind.kit_head.6.weight"].abs().max()) > 0.0
    assert not torch.allclose(saved["brain"]["overmind.kit_logstd"], torch.full((b.KIT_DIM,), -0.7))
    assert "shards" in res["final_cal"]


def test_v21_xl_gen3_migrates_cleanly_to_v23_if_present():
    """Existing v21 XL Gen-3 checkpoint loads cleanly into v23 with zero-init kit_head and runs Starter-Kits."""
    ckpt = Path("saves/v21_xl_gen3/awr.pt")
    if not ckpt.exists():
        pytest.skip("v21_xl_gen3 checkpoint not present")
    h = b.Hive(seed=7, dreams=0, size="xl", map_size=64, episode_ticks=20000, device="cpu")
    try:
        mode = h.load(ckpt, weights_only=True)
        assert mode == "weights_only"
        assert float(h.brain.overmind.kit_head[-1].weight.detach().abs().max()) == 0.0
        assert float(h.brain.overmind.kit_head[-1].bias.detach().abs().max()) == 0.0
        h.set_learning(False)
        for _ in range(16):
            h.tick()
        assert bool(h.node_kit_active[0, 0])
        assert float(np.abs(h.node_kit_raw[0, 0]).max()) == 0.0  # deterministic zero-init baseline
    finally:
        h.pool.shutdown()

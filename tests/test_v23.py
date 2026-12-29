"""Verification suite for v23: Overmind Brood Starter-Kits + 512-tick Grade Memory."""

from pathlib import Path

import numpy as np
import pytest
import torch
from numba import njit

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
    # Populate directional senses (food, meat, critter, home, trails) around mostly open ground.
    around = torch.rand((n, 4, 4))
    around[:, :, 0] = 0.0
    around[1, 2, 0] = around[4, 0, 0] = 1.0  # a wall LEFT of one worker and UP of one fighter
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
    open_ground = stats.clone()
    open_ground[:, w.AROUND:w.AROUND + 16:4] = 0.0
    a_z, s_z = b.kit_action_logp(open_ground, z_kit, call)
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


@njit
def _uniforms(count):
    out = np.empty(count)
    for i in range(count):
        out[i] = np.random.random()
    return out


def _random_senses(rng, n):
    """Random but physically consistent drone senses: a critter always blocks the tile it stands on."""
    st = np.zeros((n, w.N_STATS), np.float32)
    st[:, :w.N_SENSES] = rng.random((n, w.N_SENSES))
    st[:, w.KIND] = rng.integers(0, 2, n)
    around = rng.random((n, 4, 4)).astype(np.float32)
    critter = rng.random((n, 4)) < 0.3
    around[:, :, 0] = critter | (rng.random((n, 4)) < 0.2)
    around[:, :, 3] *= critter
    st[:, w.AROUND:w.AROUND + 16] = around.reshape(n, 16)
    for v in (w.HOME, *(w.TRAIL + 3 * p for p in range(w.PHEROMONES))):
        st[:, v + 1:v + 3] = rng.uniform(-1, 1, (n, 2))
    st[:, [w.CAN_EAT, w.CAN_ATTACK, w.CAN_GATHER]] = rng.integers(0, 2, (n, 3))
    st[:, w.CAN_EAT] = np.maximum(st[:, w.CAN_EAT], around[:, :, 0].all(1))  # at least one legal action each
    st[:, w.OWNER] = rng.integers(-1, w.MAX_NODES, n)
    st[:, w.CEREB_AURA] = np.where(st[:, w.OWNER] > 0, rng.random(n), 0.0)
    return st


def test_shared_seed_gumbel_parity_of_actions_and_signals():
    """With the same uniforms, Numba picks exactly the actions AND signals implied by PyTorch's logits."""
    rng = np.random.default_rng(11)
    n, n_fine = 400, 16
    st = _random_senses(rng, n)
    ys, xs = rng.integers(0, 64, n), rng.integers(0, 64, n)
    kits = (b.KIT_BOUND * np.tanh(rng.normal(size=(1, w.MAX_NODES, b.KIT_DIM)))).astype(np.float32)
    rally = rng.uniform(-1, 1, (1, w.MAX_NODES, n_fine, n_fine, 4)).astype(np.float32)
    has = np.ones((1, w.MAX_NODES), np.bool_)
    has[0, [0, 3]] = False
    act, sig = np.full((1, n), -1, np.int64), np.full((1, n), -1, np.int64)
    w.seed_rng(1234)
    assert b._drone_act_kit_cpu(0, np.ones(n, np.bool_), ys, xs, st[None], kits, rally, has, act, sig) == n

    owner = np.maximum(st[:, w.OWNER].astype(int), 0)
    call = np.zeros((n, 2), np.float32)
    for i in range(n):
        if owner[i] and has[0, owner[i]]:
            c = 2 if st[i, w.KIND] else 0
            y, x = (np.clip((np.array([ys[i], xs[i]]) + 0.5) / b.CEREBRATE_CELL - 0.5, 0, n_fine - 1))
            ly, lx = min(int(y), n_fine - 2), min(int(x), n_fine - 2)
            fy, fx = y - ly, x - lx
            r = rally[0, owner[i], ly:ly + 2, lx:lx + 2, c:c + 2]
            call[i] = np.einsum("y,x,yxc->c", [1 - fy, fy], [1 - fx, fx], r) * st[i, w.CEREB_AURA]
    a_lp, s_lp = b.kit_action_logp(torch.from_numpy(st), torch.from_numpy(kits[0, owner]), torch.from_numpy(call))
    a_lp, s_lp = a_lp.double().numpy(), s_lp.double().numpy()

    legal = a_lp > -1e8
    w.seed_rng(1234)
    u = iter(_uniforms(int(legal.sum()) + n * w.N_SIGNALS))
    for i in range(n):  # Numba draws one uniform per legal action, then one per signal, drone by drone
        a_score = [a_lp[i, a] - np.log(-np.log(next(u))) if legal[i, a] else -np.inf for a in range(w.N_ACTIONS)]
        s_score = [s_lp[i, g] - np.log(-np.log(next(u))) for g in range(w.N_SIGNALS)]
        assert act[0, i] == int(np.argmax(a_score))
        assert sig[0, i] == int(np.argmax(s_score))
    assert len(np.unique(act)) == w.N_ACTIONS and len(np.unique(sig)) == w.N_SIGNALS


def test_adjacent_critter_drives_equivariant_fleeing():
    """One positive critter_opp weight flees a predator on any side; critter_near reaches the body senses."""
    opp = {w.UP: w.DOWN, w.DOWN: w.UP, w.LEFT: w.RIGHT, w.RIGHT: w.LEFT}
    st = torch.zeros((4, w.N_STATS))
    for d in range(4):  # drone d has a Stalker standing on side d
        st[d, w.AROUND + 4 * d] = 1.0
        st[d, w.AROUND + 4 * d + 3] = w.CRITTER_SIZE[w.STALKER]
    kit = torch.zeros((4, b.KIT_DIM))
    kit[:, 3] = 3.0
    flee, _ = b.kit_action_logp(st, kit)
    for d in range(4):
        assert int(flee[d].argmax()) == opp[w.UP + d]
    away = torch.stack([flee[d, opp[w.UP + d]] for d in range(4)])
    torch.testing.assert_close(away, away[:1].expand(4))

    # The same trick with blocked_opp walks away from plain walls.
    wall = st.clone()
    wall[:, w.AROUND + 3:w.AROUND + 16:4] = 0.0
    kit = torch.zeros((4, b.KIT_DIM))
    kit[:, 0] = 3.0
    assert b.kit_action_logp(wall, kit)[0].argmax(1).tolist() == [opp[w.UP + d] for d in range(4)]

    # critter_near is the 8th body sense: it alone switches ATTACK on, whichever side the critter is on.
    st[:, w.CAN_ATTACK] = 1.0
    kit = torch.zeros((4, b.KIT_DIM))
    o_act = b.KIT_DIR_FEAT + b.KIT_RANK * b.KIT_BODY_FEAT + b.KIT_RANK * b.KIT_DIR_FEAT
    kit[:, o_act + (1 + b.KIT_BODY_FEAT) + 1 + 7] = 3.0
    near = b.kit_action_logp(st, kit)[0][:, w.ATTACK].exp()
    far_st = st.clone()
    far_st[:, w.AROUND + 3:w.AROUND + 16:4] = 0.0
    far = b.kit_action_logp(far_st, kit)[0][:, w.ATTACK].exp()
    assert bool((near > far + 0.2).all())
    torch.testing.assert_close(near, near[:1].expand(4))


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
    assert d["end_acquired"].shape == (2,)
    # Exclusive ends in [1..T]: windows tile each node's life and the last one covers the final thought.
    assert bool((d["kit_end_th"] > d["kit_th"]).all())
    core = (d["kit_node"] == 0) & (d["kit_world"] == 0)
    assert d["kit_th"][core].tolist() == [0, 64, 128]
    assert d["kit_end_th"][core].tolist() == [64, 128, 140]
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
    assert not torch.allclose(saved["brain"]["overmind.kit_logstd"], torch.full((b.KIT_DIM,), b.KIT_LOGSTD_INIT))
    assert saved["drone_policy"] == "kit"
    assert "shards" in res["final_cal"]


def test_v21_xl_gen3_migrates_cleanly_to_v23_if_present():
    """Existing v21 XL Gen-3 checkpoint keeps its own drones by default and can opt into Starter-Kits."""
    ckpt = Path("saves/v21_xl_gen3/awr.pt")
    if not ckpt.exists():
        pytest.skip("v21_xl_gen3 checkpoint not present")
    h = b.Hive(seed=7, dreams=0, size="xl", map_size=64, episode_ticks=20000, device="cpu")
    try:
        mode = h.load(ckpt, weights_only=True)
        assert mode == "weights_only"
        assert not h.use_starter_kits
        h.load(ckpt, weights_only=True, use_starter_kits=True)
        assert h.use_starter_kits
        assert float(h.brain.overmind.kit_head[-1].weight.detach().abs().max()) == 0.0
        assert float(h.brain.overmind.kit_head[-1].bias.detach().abs().max()) == 0.0
        h.set_learning(False)
        for _ in range(16):
            h.tick()
        assert bool(h.node_kit_active[0, 0])
        assert float(np.abs(h.node_kit_raw[0, 0]).max()) == 0.0  # deterministic zero-init baseline
    finally:
        h.pool.shutdown()


def _small_hive(**kw):
    kw = {"seed": 5, "dreams": 0, "size": "standard", "map_size": 64, "episode_ticks": 4000, "device": "cpu", **kw}
    return b.Hive(**kw)


def test_pre_v23_checkpoints_keep_their_trained_drones(tmp_path):
    """Legacy saves run template drones everywhere unless the caller explicitly asks for Starter-Kits."""
    import evaluate as ev

    old = tmp_path / "v22.pt"
    h = _small_hive()
    try:
        h.save_brain(old)
        data = torch.load(old, weights_only=True)
        assert data["drone_policy"] == "legacy"  # live PPO acts with the template nets
        del data["drone_policy"]
        data["version"] = 22
        data["brain"] = {k: v for k, v in data["brain"].items() if ".kit_" not in k}
        torch.save(data, old)

        assert b.read_checkpoint(old, "cpu")["drone_policy"] == "legacy"
        assert b.read_save_info(old)["drone_policy"] == "legacy"
        h.set_learning(False)
        assert h.kits_live
        h.load(old)
        assert not h.use_starter_kits and h.drone_policy == "legacy"
        h.tick()
        assert not h.node_kit_active.any() and not h._last_kit_events
        h.load(old, use_starter_kits=True)
        h.tick()
        assert h.kits_live and h.node_kit_active[0, 0]
        h.save_brain(tmp_path / "kit.pt")
    finally:
        h.pool.shutdown()

    # An explicit constructor choice survives loading; otherwise each save decides.
    for path, ctor, expected in ((old, None, False), (old, True, True), (tmp_path / "kit.pt", None, True),
                                 (tmp_path / "kit.pt", False, False)):
        h = _small_hive(use_starter_kits=ctor)
        try:
            h.load(path)
            assert h.use_starter_kits is expected
        finally:
            h.pool.shutdown()
        rec = off._RecordingHive(path, mode="fresh", seeds=[3], scatter=0.0, sample_lay=False, map_size=64,
                                 device="cpu", use_starter_kits=ctor)
        rec.pool.shutdown()
        assert rec.kits_live is expected
        res = ev.evaluate(path, ticks=2, islands=[3], device="cpu", map_size=64, use_starter_kits=ctor)
        assert res["drone_policy"] == ("kit" if expected else "legacy")

    # Unmarked v23 saves mean kits, but kits of an older layout can't be reused and fall back to the template drones.
    data = torch.load(tmp_path / "kit.pt", weights_only=True)
    del data["drone_policy"]
    torch.save(data, tmp_path / "unmarked.pt")
    assert b.read_checkpoint(tmp_path / "unmarked.pt", "cpu")["drone_policy"] == "kit"
    data["brain"]["overmind.kit_logstd"] = torch.zeros(164)
    torch.save(data, tmp_path / "early.pt")
    with pytest.warns(RuntimeWarning, match="incompatible size"):
        early = b.read_checkpoint(tmp_path / "early.pt", "cpu")
    assert early["drone_policy"] == "legacy"
    assert early["brain"]["overmind.kit_logstd"].shape == (b.KIT_DIM,)


def test_live_ppo_acts_saves_and_explains_with_template_drones(tmp_path):
    """Diagnostics follow the executed policy, and PPO-trained template drones aren't dropped when learning pauses."""
    h = _small_hive()
    try:
        assert h.learning and h.drone_policy == "legacy"
        h.tick()
        assert not h.node_kit_active.any()
        ids, live, quiet = h.compare_actions()
        np.testing.assert_allclose(live[0], h.explain(int(ids[0]))[0], atol=1e-5)
        assert not np.allclose(quiet[0][quiet[0] > 0], 1.0 / (quiet[0] > 0).sum(), atol=1e-6)  # nets, not a blank kit
        h.set_learning(False)
        assert h.drone_policy == "kit"  # nothing trained yet
        h.tick()
        assert h.node_kit_active[0, 0]
        ids, live, quiet = h.compare_actions()
        np.testing.assert_allclose(quiet[0][quiet[0] > 0], 1.0 / (quiet[0] > 0).sum(), atol=1e-6)

        h.node_kit_exec[0, 0] = b.KIT_BOUND
        assert h._kit_influence() == pytest.approx(1.0)
        h.set_learning(True)
        for _ in range(b.ROLLOUT + 16):
            h.tick()
        while h.lessons:
            h._learn_one()
        h.set_learning(False)
        assert h.drone_policy == "legacy"
        h.save(tmp_path / "ppo.pt")
        assert b.read_save_info(tmp_path / "ppo.pt")["drone_policy"] == "legacy"
    finally:
        h.pool.shutdown()


def test_unmuting_reissues_kits_on_the_next_thought():
    h = _small_hive()
    try:
        h.set_learning(False)
        h.sample_kits = True
        h.tick()
        first = h.node_kit_exec[0, 0].copy()
        assert np.abs(first).max() > 0 and h.info["influence"] > 0
        h.set_overmind(False)
        h.tick()
        assert not h.node_kit_exec[0].any() and not h.node_kit_active[0].any()
        assert (h.node_last_review[0] == -1).all() and h.info["influence"] == 0
        h.set_overmind(True)
        h.tick()  # far less than 512 ticks since the first kit
        assert h.node_kit_active[0, 0] and np.abs(h.node_kit_exec[0, 0]).max() > 0
        assert int(h.node_last_review[0, 0]) == 2
        assert [e[1] for e in h._last_kit_events] == [0]
    finally:
        h.pool.shutdown()


def test_resume_credits_acquisition_pending_since_the_last_thought(tmp_path):
    h = _small_hive()
    h2 = _small_hive(seed=6)
    try:
        h.set_learning(False)
        for _ in range(b.THOUGHT_EVERY + 5):  # stop in the middle of a thought
            h.tick()
        s = h.world
        ry, rx = int(s.n_y[0]) // b.REGION, int(s.n_x[0]) // b.REGION
        s.bio_acquired[ry, rx] = 300.0
        h.node_reg_acq_acc[0, 0] = 2.0
        h.save(tmp_path / "mid.pt")
        assert h2.load(tmp_path / "mid.pt", strict_resume=True) == "full"
        h2.set_learning(False)
        assert h2.node_reg_acq_acc[0, 0] == pytest.approx(2.0)
        assert h2.world.bio_acquired[ry, rx] == pytest.approx(300.0)
        h2.tick()  # the first thought banks the pending 300 / 100 exactly once
        assert h2.node_reg_acq_acc[0, 0] == pytest.approx(5.0)
        assert h2.world.bio_acquired[ry, rx] < 300.0
    finally:
        h.pool.shutdown()
        h2.pool.shutdown()


def test_mature_recording_remaps_kits_and_grade_memory(tmp_path):
    h = _small_hive(islands=[1, 2, 3])
    try:
        h.set_learning(False)
        h.sample_kits = True
        h.tick()
        rng = np.random.default_rng(0)
        for attr in b.NODE_KIT_STATE:
            arr = getattr(h, attr)
            arr[:] = rng.integers(0, 2, arr.shape) if arr.dtype == np.bool_ else rng.integers(0, 90, arr.shape) / 32
        h.node_kit_exec[:] = b.KIT_BOUND * np.tanh(h.node_kit_raw)
        h.worlds[0].drill[0] = 1  # sparring worlds are skipped, so recorded worlds 0, 1 are saved worlds 1, 2
        h.save(tmp_path / "mature.pt")
        rec = off._RecordingHive(tmp_path / "mature.pt", mode="mature", seeds=None, scatter=0.0, sample_lay=False,
                                 device="cpu")
        rec.pool.shutdown()
        assert rec.kits_live and len(rec.worlds) == 2
        for attr in (*b.NODE_KIT_STATE, "node_kit_exec"):
            np.testing.assert_array_equal(getattr(rec, attr), getattr(h, attr)[1:], err_msg=attr)
    finally:
        h.pool.shutdown()


def _kit_batch(om, nodes, t_len=2, n_reg=4):
    torch.manual_seed(3)
    k = len(nodes)
    near = torch.zeros((t_len, 1, b.KNOWN + 2, n_reg, n_reg))
    near[:, :, w.N_CHANNELS] = 1.0
    return {
        "near": near, "globals": torch.zeros((t_len, 1, b.GLOBALS)),
        "raw_voice": torch.zeros((t_len, 1, b.MESSAGES, n_reg, n_reg)),
        "lay_active": torch.zeros((t_len, 1), dtype=torch.bool), "valid": torch.ones((t_len, 1), dtype=torch.bool),
        "returns": torch.zeros((t_len, 1)), "reg_returns": torch.zeros((t_len, 1, n_reg, n_reg)),
        "horizon_targets": torch.zeros((t_len, 1, len(b.HORIZONS))), "adv": torch.zeros((t_len, 1)),
        "kit_t": torch.zeros(k, dtype=torch.long), "kit_b": torch.zeros(k, dtype=torch.long),
        "kit_node": torch.tensor(nodes), "kit_region": torch.zeros(k, dtype=torch.long),
        "kit_node_feat": torch.zeros((k, b.NODE_KIT_FEAT_DIM)), "kit_grade_mem": torch.zeros((k, b.GRADE_MEM_DIM)),
        "kit_prev": torch.zeros((k, b.KIT_DIM)), "kit_z": torch.randn((k, b.KIT_DIM)),
        "kit_adv": torch.linspace(-1, 1, k), "kit_iw": torch.ones(k),
    }


def test_core_kits_never_train_cerebrate_only_dims():
    """Core trials leave the Cerebrate field and rally weights untouched; Cerebrate trials train every float."""
    c = b.CASTE_KIT_DIM
    o_dir = b.KIT_DIR_FEAT + b.KIT_RANK * b.KIT_BODY_FEAT
    idle = [base + k for base in (0, c) for k in (8, o_dir + 8, o_dir + b.KIT_DIR_FEAT + 8)] + list(range(2 * c, b.KIT_DIM))
    assert b.KIT_DIM == 174 and np.flatnonzero(~b.CORE_KIT_MASK).tolist() == sorted(idle)
    used = np.flatnonzero(b.CORE_KIT_MASK)
    torch.manual_seed(0)
    om, teacher = b.Overmind("standard"), b.Overmind("standard").eval()
    with torch.no_grad():
        for net in (om, teacher):
            net.kit_head[-1].bias.normal_(0, 0.3)
        teacher.kit_logstd.uniform_(-1.7, -0.1)
    for nodes, use_awr in (([0, 0], True), ([0, 0], False), ([2, 5], True)):
        om.zero_grad()
        loss, _ = off.awr_loss(om, _kit_batch(om, nodes), use_awr=use_awr, teacher_overmind=teacher, kl_weight=1.0)
        loss.backward()
        for grad in (om.kit_logstd.grad, om.kit_head[-1].bias.grad, om.kit_head[-1].weight.grad.abs().amax(1)):
            assert bool((grad[used] != 0).all())
            assert bool((grad[idle] == 0).all()) if nodes[0] == 0 else bool((grad[idle] != 0).all())

    # Those floats really are inert for Core drones, which never receive a rally call.
    st = torch.from_numpy(_random_senses(np.random.default_rng(1), 64))
    kit = torch.randn((64, b.KIT_DIM))
    noisy = kit + 5.0 * torch.from_numpy(~b.CORE_KIT_MASK)
    for x, y in zip(b.kit_action_logp(st, kit), b.kit_action_logp(st, noisy)):
        assert torch.equal(x, y)


def test_kit_kl_is_the_exact_gaussian_divergence():
    torch.manual_seed(0)
    om, teacher = b.Overmind("standard").eval(), b.Overmind("standard").eval()
    with torch.no_grad():
        for net in (om, teacher):
            net.kit_head[-1].bias.normal_(0, 0.3)
            net.kit_logstd.uniform_(-1.7, -0.1)
    batch = _kit_batch(om, [0, 4])
    batch["kit_iw"] = torch.tensor([0.5, 1.5])
    kl = {}
    for name, kit_weight in (("with", 1.0), ("without", 0.0)):
        _, m = off.awr_loss(om, batch, teacher_overmind=teacher, kl_weight=1.0, kit_weight=kit_weight)
        kl[name] = m["kl"]
    # Zero output weights make the generator's mean its bias, independent of the input.
    dist = [torch.distributions.Normal(net.kit_head[-1].bias, net.kit_logstd.exp()) for net in (teacher, om)]
    per_dim = torch.distributions.kl_divergence(*dist)
    core = per_dim[torch.from_numpy(b.CORE_KIT_MASK)].mean()
    expected = 0.5 * (0.5 * core + 1.5 * per_dim.mean()) / 2
    assert kl["with"] - kl["without"] == pytest.approx(expected.item(), rel=1e-4)


def _write_shard(path, t_len, events, *, end_acquired, valid_ep=None, acquired=None, n_reg=4, meta=None):
    """A minimal replay shard. events: (thought, world, node, exclusive end)."""
    n_w = len(end_acquired)
    acq = torch.zeros((t_len, n_w)) if acquired is None else acquired
    ev = torch.tensor(events)
    k = len(events)
    lead = (t_len, n_w)
    torch.save({
        "version": b.SAVE_VERSION, "map_size": n_reg * b.REGION,
        "near": torch.zeros((*lead, b.KNOWN + 2, n_reg, n_reg), dtype=torch.float16),
        "globals": torch.zeros((*lead, b.GLOBALS), dtype=torch.float16),
        "raw_voice": torch.zeros((*lead, b.MESSAGES, n_reg, n_reg), dtype=torch.float16),
        "lay_active": torch.zeros(lead, dtype=torch.bool), "lay_kind": torch.zeros(lead, dtype=torch.int8),
        "lay_region": torch.zeros(lead, dtype=torch.int16), "lay_strain": torch.zeros(lead, dtype=torch.int8),
        "lay_morph": torch.zeros(lead, dtype=torch.int8),
        "lay_trait_z": torch.zeros((*lead, w.N_TRAITS), dtype=torch.float16),
        "lay_legal": torch.zeros((*lead, w.N_BROODS, n_reg * n_reg), dtype=torch.bool),
        "lay_may_wait": torch.ones(lead, dtype=torch.bool),
        "acquired": acq, **({} if end_acquired[0] is None else {"end_acquired": torch.tensor(end_acquired)}),
        "bio_acquired": torch.zeros((*lead, n_reg, n_reg), dtype=torch.float16), "biomass": acq.clone(),
        "valid_ep": torch.ones(lead, dtype=torch.bool) if valid_ep is None else valid_ep,
        "returns": torch.zeros(lead), "reg_returns": torch.zeros((*lead, n_reg, n_reg)),
        "kit_th": ev[:, 0].short(), "kit_world": ev[:, 1].short(), "kit_node": ev[:, 2].to(torch.int8),
        "kit_end_th": ev[:, 3].short(), "kit_region": torch.zeros(k, dtype=torch.int16),
        "kit_node_feat": torch.zeros((k, b.NODE_KIT_FEAT_DIM), dtype=torch.float16),
        "kit_grade_mem": torch.zeros((k, b.GRADE_MEM_DIM), dtype=torch.float16),
        "kit_prev": torch.zeros((k, b.KIT_DIM), dtype=torch.float16),
        "kit_z": torch.zeros((k, b.KIT_DIM), dtype=torch.float16),
        "meta": meta or {},
    }, path)
    return path


def test_terminal_kit_advantages_use_exact_boundaries(tmp_path):
    """The final thought's intake counts, defeat and episode end stop bootstrapping, a review at T-1 does not."""
    t_len, value = 8, 7.0
    om = b.Overmind("standard")
    with torch.no_grad():  # V_ref is exactly `value` at every thought
        om.worth.weight.zero_()
        om.worth.bias.fill_(value)
    acquired = torch.zeros((t_len, 4))
    acquired[:, 3] = torch.tensor([0, 1, 1, 1, 1, 3, 3, 3])  # world 3 earns 2 more during thought 4, then is lost
    valid = torch.ones((t_len, 4), dtype=torch.bool)
    valid[5:, 3] = False
    events = [
        (0, 0, 0, t_len), (0, 1, 0, t_len),              # identical until the final thought's intake: 5 against 1
        (0, 2, 0, t_len - 1), (t_len - 1, 2, 0, t_len),  # a genuine review at T - 1 of a surviving world
        (0, 3, 0, 2), (2, 3, 0, 5),                      # a review, then defeat during thought 4
    ]
    raw = torch.tensor([5.0 - value, 1.0 - value, value - value, 4.0 - value, 1.0 + value - value, 2.0 - value])
    shard = _write_shard(tmp_path / "t1.pt", t_len, events, end_acquired=[5.0, 1.0, 4.0, 3.0],
                         acquired=acquired, valid_ep=valid)
    arch = off.ReplayArchive([shard], chunk_len=4)
    arch.calibrate_advantages(om, torch.device("cpu"), chunk_len=4)
    adv = arch.shards[0]["kit_adv"]
    torch.testing.assert_close(adv, (raw - raw.mean()) / raw.std(correction=0), atol=1e-4, rtol=0)
    assert adv[0] > adv[1]

    # Shards without the T+1 boundary still load, crediting nothing to the final thought.
    old = _write_shard(tmp_path / "old.pt", t_len, events, end_acquired=[None] * 4, acquired=acquired, valid_ep=valid)
    arch = off.ReplayArchive([old], chunk_len=4)
    arch.calibrate_advantages(om, torch.device("cpu"), chunk_len=4)
    assert arch.shards[0]["kit_adv"][0] == arch.shards[0]["kit_adv"][1]


def test_recorded_defeat_closes_kits_after_the_fatal_thought(tmp_path, monkeypatch):
    """A world lost on ANY tick of thought th, its first included, ends its kits at th + 1 with nothing ahead."""
    for fatal_tick in (3 * b.THOUGHT_EVERY + 1, 3 * b.THOUGHT_EVERY + 5, 4 * b.THOUGHT_EVERY):
        real_step = off._RecordingHive._step

        def step(self):
            real_step(self)
            s = self.worlds[0]
            if int(s.clock[w.TICK]) == fatal_tick:
                s.n_alive[0] = False
                s.clock[w.DEFEATED] = 1

        monkeypatch.setattr(off._RecordingHive, "_step", step)
        off.record_shard(None, tmp_path / "lost.pt", seeds=[1, 2], thoughts=6, map_size=64, device="cpu", log_every=0)
        monkeypatch.undo()
        d = torch.load(tmp_path / "lost.pt", weights_only=True)
        assert d["valid_ep"][:, 0].tolist() == [True] * 4 + [False] * 2
        assert d["kit_world"].tolist() == [0, 1]
        assert d["kit_end_th"].tolist() == [4, 6]


def test_kit_importance_weights_balance_birth_and_reviews(tmp_path):
    """Inclusion probabilities match the real sampler, and iw * p_inc is constant over every reachable event."""
    chunk, t_len = 32, 200
    ths = [0, 5, 31, 32, 40, 64, 128, 170, 199]
    shard = _write_shard(tmp_path / "iw.pt", t_len, [(th, 0, 0, th + 1) for th in ths], end_acquired=[0.0])
    arch = off.ReplayArchive([shard], chunk_len=chunk)
    d = arch.shards[0]
    p, iw = d["kit_p_inc"], d["kit_iw"]
    max_start = t_len - chunk
    each = 0.55 / (max_start + 1)
    assert float(p[0]) == pytest.approx(0.45 + each)
    assert float(p[5]) == pytest.approx(each * (chunk - off.WARMUP_THOUGHTS))
    assert float(iw.mean()) == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(iw.double() * p, (iw[0].double() * p[0]).expand(len(p)), rtol=1e-5, atol=0)
    assert float(iw[5] / iw[0]) == pytest.approx(float(p[0] / p[5]), rel=1e-5)

    # Tag each event through its advantage to count how often the real sampler serves it.
    d["kit_adv"] = torch.arange(len(ths), dtype=torch.float32)
    rng, hits, draws = np.random.default_rng(0), np.zeros(len(ths)), 6000
    for _ in range(draws):
        batch = arch.sample_batch(1, rng, torch.device("cpu"))
        if "kit_adv" in batch:
            ids = batch["kit_adv"].long()
            hits[ids.numpy()] += 1
            assert torch.equal(batch["kit_iw"], iw[ids]) and bool((batch["kit_node"] == 0).all())
    sigma = np.sqrt(p.numpy() * (1 - p.numpy()) / draws)
    assert (np.abs(hits / draws - p.numpy()) < 4.5 * sigma + 1e-9).all()

    # A short world always starts at 0; events inside the tail guard are unreachable and weigh nothing.
    assert off.kit_inclusion_prob(torch.tensor([0, 31, 32]), 0, chunk).tolist() == [1.0, 1.0, 0.0]
    arch = off.ReplayArchive([shard], chunk_len=chunk, tail_guard=20)
    assert float(arch.shards[0]["kit_iw"][-1]) == 0.0
    assert float(arch.shards[0]["kit_iw"][:-1].mean()) == pytest.approx(1.0, abs=1e-5)

    # Full 5-year episodes: the ~38x oversampled birth is really corrected, not clipped away by the cap.
    long = off.kit_inclusion_prob(torch.tensor([0, 1024]), b.EPISODE_THOUGHTS - 64, 64)
    assert 36 < float(long[0] / long[1]) < 41


def test_kit_iw_scales_the_kit_loss():
    om = b.Overmind("standard").eval()
    batch = _kit_batch(om, [0, 3])
    parts = []
    for iw in ([1.0, 0.0], [0.0, 1.0], [0.25, 1.75]):
        batch["kit_iw"] = torch.tensor(iw)
        parts.append(off.awr_loss(om, batch)[1]["kit"])
    assert parts[2] == pytest.approx(0.25 * parts[0] + 1.75 * parts[1], rel=1e-4)


@pytest.mark.parametrize("sample_kit, freeze, moved", [(True, False, True), (True, True, False), (False, False, False)])
def test_kit_std_freezes_on_request_or_for_noiseless_archives(tmp_path, sample_kit, freeze, moved):
    shard = tmp_path / "s.pt"
    meta = off.record_shard(None, shard, seeds=[1], thoughts=20, sample_kit=sample_kit, map_size=64, device="cpu",
                            log_every=0)
    assert meta["sample_kit"] is sample_kit and meta["drone_policy"] == "kit"
    off.train_xxl_awr([shard], None, tmp_path / "o.pt", size="standard", phase1_steps=1, phase2_steps=1, grad_accum=1,
                      batch_size=1, chunk_len=20, device="cpu", freeze_kit_std=freeze)
    out = torch.load(tmp_path / "o.pt", weights_only=True)
    assert out["awr_meta"]["freeze_kit_std"] is not moved
    initial = torch.full((b.KIT_DIM,), b.KIT_LOGSTD_INIT)
    assert torch.equal(out["brain"]["overmind.kit_logstd"], initial) is not moved


def test_awr_marks_checkpoints_that_did_not_train_kits_as_legacy(tmp_path):
    shard = tmp_path / "s.pt"
    kw = dict(size="standard", phase1_steps=1, phase2_steps=0, grad_accum=1, batch_size=1, chunk_len=8, device="cpu")
    off.record_shard(None, shard, seeds=[1], thoughts=8, map_size=64, device="cpu", log_every=0)
    off.train_xxl_awr([shard], None, tmp_path / "a.pt", kit_weight=0.0, **kw)
    assert b.read_save_info(tmp_path / "a.pt")["drone_policy"] == "legacy"
    meta = off.record_shard(None, shard, seeds=[1], thoughts=8, map_size=64, device="cpu", log_every=0,
                            use_starter_kits=False)
    assert meta["kit_events"] == 0 and meta["drone_policy"] == "legacy"
    off.train_xxl_awr([shard], None, tmp_path / "b.pt", **kw)
    assert b.read_save_info(tmp_path / "b.pt")["drone_policy"] == "legacy"

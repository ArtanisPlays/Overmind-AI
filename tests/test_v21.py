"""Comprehensive v21 verification tests covering all review findings & individual Overmind credit."""

import numpy as np
import pytest
import torch

import evaluate as ev
from overmind import brain as b, offline as off, world as w


def test_individual_overmind_credit_differentiates_same_region_actors_and_prevents_slot_reuse_leak():
    """Actors in the same region receive distinct individual Overmind counterfactual credit;
    slot reuse after death assigns a fresh u_uid so newborns never inherit a predecessor's credit."""
    torch.manual_seed(11)
    h = b.Hive(11, device="cpu", size="standard", islands=[11], map_size=64, episode_ticks=20000)
    try:
        # 1. Two drones on the EXACT SAME tile with different states & actions get different COMA advantages.
        s = h.worlds[0]
        y, x = int(s.core[0]), int(s.core[1])
        views = torch.randn(1, 1, b.OVERMIND_CHANNELS, h.n_regions, h.n_regions)
        rec = torch.zeros(1, h.n_tokens, h.brain.overmind.recall.hidden_size)
        raw, laying, _ = h.brain.overmind(views, rec)
        ctx_g, ctx_s = laying[10], laying[11]
        # Make critic heads non-degenerate so Q(z, s, a) varies meaningfully with state & action.
        with torch.no_grad():
            for p in h.brain.overmind.drone_q_net.parameters():
                p.normal_(0.0, 0.25)
            h.brain.overmind.drone_q_act.weight.normal_(0.0, 0.25)
            h.brain.overmind.drone_q_sig.weight.normal_(0.0, 0.25)
            for p in h.brain.overmind.cereb_move_q_net.parameters():
                p.normal_(0.0, 0.25)
            for p in h.brain.overmind.cereb_tac_q_net.parameters():
                p.normal_(0.0, 0.25)

        th_idx = torch.zeros(2, dtype=torch.long)
        pos = torch.tensor([[y, x], [y, x]], dtype=torch.long)
        stats = torch.zeros(2, w.N_STATS)
        stats[0, w.KIND] = 0.0  # worker
        stats[0, w.LOAD] = 0.8
        stats[1, w.KIND] = 1.0  # fighter on exact same tile
        stats[1, w.ENERGY] = 0.4
        stats[:, w.CAN_EAT] = 1.0
        stats[:, w.CAN_ATTACK] = 1.0
        stats[:, w.CAN_GATHER] = 1.0
        msg = torch.zeros(2, b.MESSAGES)
        act_lp, sig_lp = h.brain(stats, msg)
        actions = torch.tensor([w.GATHER, w.ATTACK], dtype=torch.long)
        signals = torch.tensor([0, 1], dtype=torch.long)
        _, _, adv_act, adv_sig = h.brain.overmind.drone_individual_credit(
            ctx_g, ctx_s, th_idx, pos, stats, msg, act_lp.exp(), sig_lp.exp(), actions, signals,
        )
        assert not torch.allclose(adv_act[0], adv_act[1], atol=1e-4)
        assert not torch.allclose(adv_sig[0], adv_sig[1], atol=1e-4)

        # 2. Two Cerebrates in the exact same region with different migration commands get distinct Q credit.
        c_feat = torch.tensor([
            [1.0, 0.1, 0.5, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.1, 0.5, 1.0, 1.0, 0.0, 0.0],
        ], dtype=torch.float32)
        cmds = torch.tensor([[0.0, 0.0], [0.9, -0.4]], dtype=torch.float32)
        q_move = h.brain.overmind.cereb_move_q(ctx_g, ctx_s, th_idx, pos, c_feat, cmds)
        assert not torch.allclose(q_move[0], q_move[1], atol=1e-4)

        # 3. Cerebrate fine tactical critic distinguishes different tactical directives at the same cell.
        fobs = torch.randn(1, b.KNOWN + 2).repeat(2, 1)
        faura = torch.ones(2, 1)
        cv = torch.stack((torch.zeros(b.MESSAGES), torch.full((b.MESSAGES,), 0.4)), dim=0)
        q_tac = h.brain.overmind.cereb_tac_q(ctx_g, ctx_s, th_idx, pos, fobs, faura, cv)
        assert not torch.allclose(q_tac[0], q_tac[1], atol=1e-4)

        # 4. Death and slot reuse: u_uid increments strictly, cleared to 0 on death, never reused!
        alive_slots = np.flatnonzero(s.u_alive)
        slot0 = int(alive_slots[0])
        uid_before = int(s.u_uid[slot0])
        assert uid_before > 0
        # Kill slot0 directly via _kill_unit, then hatch/place a new drone into slot0.
        r_buf = np.zeros(w.MAX_UNITS, np.float32)
        d_buf = np.zeros(w.MAX_UNITS, np.bool_)
        py, px = int(s.u_y[slot0]), int(s.u_x[slot0])
        w._kill_unit(s, slot0, r_buf, d_buf, w.HUNTED)
        assert not s.u_alive[slot0] and int(s.u_uid[slot0]) == 0
        acted = np.zeros(w.MAX_UNITS, np.bool_)
        assert w._place_unit(s, acted, py, px, w.WORKER, 1, 0, owner=0)
        assert s.u_alive[slot0]
        uid_after = int(s.u_uid[slot0])
        assert uid_after > uid_before

        # 5. Full rollout records distinct uids and trains individual drone & Cerebrate critics cleanly.
        for _ in range(b.ROLLOUT + 8):
            h.tick()
        assert h.rounds >= 1
        assert "drone_q_loss" in h.info
        assert len(h.sample) == 11  # includes s_uid, s_morph
    finally:
        h.pool.shutdown()


def test_cumulative_external_acquisition_separate_from_conservation_and_no_camp_loot_exploit():
    """Cumulative acquisition counts accepted worker deposits + Creep intake once, excluding overflow,
    free spawns, egg laying, deaths, and upkeep; nonlethal camp hits cannot farm infinite meat."""
    s = w.new_world(19, map_size=64)
    s.terrain[:] = w.LAND
    s.u_alive[:] = False
    s.u_uid[:] = 0
    s.occ[:] = 0
    s.food[:] = 0.0
    s.meat[:] = 0.0
    s.store[0] = w.STORE_CAP - 0.5  # only 0.5 room before overflow!
    s.bio_delta[:] = 0.0
    s.bio_acquired[:] = 0.0
    s.total_acquired[0] = 0.0

    cy, cx = int(s.core[0]), int(s.core[1])
    assert w.seed_drone(s, cy + 1, cx, w.WORKER)
    u = int(s.occ[cy + 1, cx] - 1)
    s.u_energy[u] = w.trait_max_energy(w.WORKER, float(s.u_traits[u, w.T_HAUL]))
    s.u_cargo[u] = 1.5  # exceeds remaining 0.5 store room by 1.0!
    actions = np.zeros(w.MAX_UNITS, np.int64)
    actions[u] = w.GATHER  # no-op on empty tile so worker doesn't snack from store before dropping cargo
    signals = np.zeros(w.MAX_UNITS, np.int64)
    r = np.zeros(w.MAX_UNITS, np.float32)
    d = np.zeros(w.MAX_UNITS, np.bool_)
    cache = w.new_cache(64)
    w.step_cached(s, cache, actions, signals, r, d)
    # Overflow excluded: exactly 0.5 accepted into store and counted once in acquisition.
    assert s.total_acquired[0] == pytest.approx(0.5, abs=1e-4)
    assert float(s.bio_acquired.sum()) == pytest.approx(0.5, abs=1e-4)

    # Spending food on an egg changes neither bio_delta nor total_acquired.
    s.store[0] = 10.0
    s.bio_acquired[:] = 0.0
    seen = np.ones((64, 64), dtype=np.bool_)
    acq_before = float(s.total_acquired[0])
    laid = w.lay(s, w.WORKER, cy // 16, cx // 16, 16, seen, 1, 0)
    assert laid > 0
    assert float(s.total_acquired[0]) == pytest.approx(acq_before, abs=1e-6)
    assert float(s.bio_acquired.sum()) == pytest.approx(0.0, abs=1e-6)

    # Nonlethal camp hits draw strictly from camp C_STORE (zero store -> zero meat dropped).
    hy, hx = (cy + 18, cx) if cy + 22 < 64 else (cy - 18, cx)
    assert w.found_colony_at(s, hy, hx)
    s.colonies[0, w.C_STORE] = 0.0
    s.meat[:] = 0.0
    # Clear around camp and place a fighter adjacent to camp.
    for yy in range(hy - 2, hy + 3):
        for xx in range(hx - 2, hx + 3):
            if (yy, xx) != (hy, hx) and s.occ[yy, xx] < 0:
                s.c_kind[-s.occ[yy, xx] - 1] = w.NONE
                s.occ[yy, xx] = 0
    assert w.seed_drone(s, hy - 1, hx, w.FIGHTER)
    f = int(s.occ[hy - 1, hx] - 1)
    s.u_traits[f, w.T_BITE] = 0.3
    actions[:] = 0
    actions[f] = w.ATTACK
    w.step_cached(s, cache, actions, signals, r, d)
    assert float(s.meat.sum()) == pytest.approx(0.0, abs=1e-6)
    # With 0.25 in camp store, chip loot is capped at 0.25 and drains C_STORE to 0.
    s.colonies[0, w.C_STORE] = 0.25
    w.step_cached(s, cache, actions, signals, r, d)
    assert float(s.meat.sum()) == pytest.approx(0.25, abs=1e-3)
    assert float(s.colonies[0, w.C_STORE]) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("size", ["standard", "xxl"])
def test_ppo_replay_reset_boundary_matches_fresh_inference(size):
    """Mid-rollout staggered resets isolate GRU recall and XXL Temporal KV with zero cross-episode leak,
    and warmup truncations do NOT act as zero-value terminals."""
    torch.manual_seed(42)
    h = b.Hive(42, device="cpu", size=size, islands=[101, 202], map_size=64,
               episode_ticks=80, stagger_episodes=True)
    h._use_graph = False
    # Force fp32 precision for exact numerical comparison.
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        # Advance 129 ticks so rollout 2 (ticks 64..127, containing world 1's mid-rollout reset at tick 80)
        # finishes and swaps into h.studying on tick 129!
        for _ in range(129):
            h.tick()
        m = h.studying
        # World 1 hit tick 80 inside rollout 2 -> hive_done[1, 1] is True, reset_mask[2, 1] is True!
        assert bool(m.hive_done[:, 1].any())
        reset_k = int(m.hive_done[:, 1].nonzero()[0].item())
        assert bool(h.rollout_reset_mask[reset_k + 1, 1])

        # Replay rollout with reset_mask vs fresh 1-world inference starting at thought reset_k + 1.
        om = h.brain.overmind
        om.eval()
        with torch.no_grad():
            raw_replay, _, _ = om(
                m.views, m.recall, kv_cache=m.temporal_kv, kv_valid=m.temporal_kv_valid,
                reset_mask=h.rollout_reset_mask,
            )
            raw_replay = raw_replay.view(b.THOUGHTS, 2, b.MESSAGES, h.n_regions, h.n_regions)
            # Fresh 1-world run from zero recall & empty KV on world 1's post-reset views!
            fresh_views = m.views[reset_k + 1:, 1:2]
            fresh_rec = torch.zeros(1, h.n_tokens, om.recall.hidden_size)
            raw_fresh, _, _ = om(fresh_views, fresh_rec, kv_cache=None)
            raw_fresh = raw_fresh.view(-1, b.MESSAGES, h.n_regions, h.n_regions)
            diff = (raw_replay[reset_k + 1:, 1] - raw_fresh).abs().max().item()
        assert diff < 1e-4, f"Replay leaked across reset boundary ({size}): max diff = {diff}"
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        h.pool.shutdown()


def test_warmup_truncation_bootstraps_and_cuts_trace():
    """Warmup truncations set hive_trunc (not hive_done), preserve value bootstrap, and cut GAE trace."""
    h = b.Hive(7, device="cpu", size="standard", islands=[1, 2], map_size=64,
               episode_ticks=128, stagger_episodes=True)
    try:
        # World 0 has warmup limit 64; world 1 has full limit 128.
        assert h._ep_warmup == [True, False]
        assert h._ep_limits == [64, 128]
        for _ in range(64):
            h.tick()
        # Tick 64 ended rollout 1 (k_done=7 for world 0): warmup truncation recorded in hive_trunc, NOT hive_done!
        assert bool(h.recording.hive_trunc[b.THOUGHTS - 1, 0])
        assert not bool(h.recording.hive_done[b.THOUGHTS - 1, 0])
        assert h.episodes_done == 0
        # Trigger _finish_rollout on tick 65 -> world 0's target at truncation step must bootstrap from V_k, not 0!
        h.recording.hive_value[b.THOUGHTS - 1, 0] = 2.5
        h.recording.hive_reward[b.THOUGHTS - 1, 0] = 0.1
        h.tick()
        assert h.hive_target[b.THOUGHTS - 1, 0].item() == pytest.approx(2.6, abs=1e-4)
    finally:
        h.pool.shutdown()


def test_full_save_resume_preserves_episode_state_and_transfer_resets_cleanly(tmp_path):
    """Exact reproduction of tick-129 staggered save/resume: same-run resume preserves all episode state;
    transfer to a larger map (or weights_only=True) resets episode state cleanly."""
    ckpt = tmp_path / "staggered.pt"
    h1 = b.Hive(55, device="cpu", size="standard", islands=[10, 20], map_size=64,
                episode_ticks=80, stagger_episodes=True)
    try:
        for _ in range(129):
            h1.tick()
        h1.trainer_meta["step"] = 129
        h1.trainer_meta["best_mean_acq"] = 12.34
        h1.save(ckpt)
        snap = (
            h1.ep_start_bio.copy(),
            h1.ep_start_acq.copy(),
            list(h1._ep_limits),
            list(h1._ep_warmup),
            int(h1._next_seed),
            list(h1.completed_gains),
            list(h1.completed_net_gains),
            int(h1.episodes_done),
            dict(h1.trainer_meta),
        )
    finally:
        h1.pool.shutdown()

    # Same-run resume
    h2 = b.Hive(55, device="cpu", size="standard", islands=[10, 20], map_size=64,
                episode_ticks=80, stagger_episodes=True)
    try:
        h2.load(ckpt, weights_only=False)
        assert np.allclose(h2.ep_start_bio, snap[0])
        assert np.allclose(h2.ep_start_acq, snap[1])
        assert h2._ep_limits == snap[2]
        assert h2._ep_warmup == snap[3]
        assert h2._next_seed == snap[4]
        assert h2.completed_gains == snap[5]
        assert h2.completed_net_gains == snap[6]
        assert h2.episodes_done == snap[7]
        assert h2.trainer_meta == snap[8]
    finally:
        h2.pool.shutdown()

    # Transfer to larger 96x96 map -> resets episode counters cleanly while transferring weights!
    h3 = b.Hive(99, device="cpu", size="standard", islands=[30, 40], map_size=96,
                episode_ticks=80, stagger_episodes=True)
    try:
        h3.load(ckpt)
        assert h3.episodes_done == 0
        assert h3.completed_gains == []
        assert h3.trainer_meta == {}
        assert h3._ep_warmup == [True, False]
    finally:
        h3.pool.shutdown()


def test_evaluate_trial_matches_training_and_returns_laid_count(tmp_path):
    """evaluate.Trial._place returns laid count (no None > 0 crash at tick 8) and matches training episode_ticks."""
    ckpt = tmp_path / "eval_v21.pt"
    h = b.Hive(3, device="cpu", size="standard", islands=[3], map_size=64, episode_ticks=20000)
    try:
        h.save(ckpt)
    finally:
        h.pool.shutdown()

    res = ev.evaluate(ckpt, ticks=24, islands=[1500, 1501], seed=7, device="cpu")
    assert res["map_size"] == 64
    assert res["episode_ticks"] == b.EPISODE_TICKS
    assert "mean_acquired_biomass" in res and "mean_net_biomass" in res and "defeat_rate" in res
    assert len(res["islands"]) == 2


def test_bounded_stratified_sampling_never_exceeds_cap_or_drops_workers():
    """With >40,000 fighters, stratified sampling stays <= MAX_SAMPLES and preserves strong worker coverage."""
    n_f, n_w = 50_000, 12_000
    fighter_mask = torch.cat((torch.ones(n_f, dtype=torch.bool), torch.zeros(n_w, dtype=torch.bool)))
    keep = b.Hive._stratified_sample_mask(n_f + n_w, fighter_mask, b.MAX_SAMPLES, torch.device("cpu"))
    assert int(keep.sum().item()) <= b.MAX_SAMPLES
    kept_w = int((keep & ~fighter_mask).sum().item())
    kept_f = int((keep & fighter_mask).sum().item())
    assert kept_w == n_w  # all 12k workers preserved (< 75% share)
    assert kept_f == b.MAX_SAMPLES - n_w


def test_emergency_cargo_consumption_at_critical_hunger_consistent_across_paths():
    """Critically hungry workers (< CARGO_EAT_THRESHOLD) can eat their own cargo with identical masks
    and execution in both reference and cached paths, without altering acquisition or conservation ledgers."""
    for use_cached in (False, True):
        s = w.new_world(29, map_size=64)
        s.terrain[:] = w.LAND
        s.food[:] = 0.0
        s.meat[:] = 0.0
        s.u_alive[:] = False
        s.occ[:] = 0
        # Place worker far from Core on barren land with cargo.
        wy, wx = (int(s.core[0]) + 20) % 64, (int(s.core[1]) + 20) % 64
        if wy < 4 or wy > 59:
            wy = 10
        if wx < 4 or wx > 59:
            wx = 10
        assert w.seed_drone(s, wy, wx, w.WORKER)
        u = int(s.occ[wy, wx] - 1)
        max_e = w.trait_max_energy(w.WORKER, float(s.u_traits[u, w.T_HAUL]))
        s.u_cargo[u] = 0.6
        # Above threshold: cannot eat cargo.
        s.u_energy[u] = 0.50 * max_e
        stats = np.zeros((w.MAX_UNITS, w.N_STATS), np.float32)
        cache = w.new_cache(64)
        w.feel_cached(s, cache, stats) if use_cached else w.feel(s, stats)
        assert stats[u, w.CAN_EAT] == 0.0
        assert not w._within_reach(s, u)[0]

        # Below critical threshold: CAN_EAT == 1.0 across all sensing paths, and EAT consumes cargo cleanly.
        s.u_energy[u] = 0.15 * max_e
        w.feel_cached(s, cache, stats) if use_cached else w.feel(s, stats)
        assert stats[u, w.CAN_EAT] == 1.0
        assert w._within_reach(s, u)[0]

        s.bio_delta[:] = 0.0
        s.bio_acquired[:] = 0.0
        acq0 = float(s.total_acquired[0])
        actions = np.zeros(w.MAX_UNITS, np.int64)
        signals = np.zeros(w.MAX_UNITS, np.int64)
        actions[u] = w.EAT
        r = np.zeros(w.MAX_UNITS, np.float32)
        d = np.zeros(w.MAX_UNITS, np.bool_)
        w.step_cached(s, cache, actions, signals, r, d) if use_cached else w.step(s, actions, signals, r, d)
        assert s.u_cargo[u] < 0.6
        assert s.u_energy[u] > 0.15 * max_e
        assert float(s.bio_delta.sum()) == pytest.approx(0.0, abs=1e-6)
        assert float(s.bio_acquired.sum()) == pytest.approx(0.0, abs=1e-6)
        assert float(s.total_acquired[0]) == pytest.approx(acq0, abs=1e-6)


def test_strict_episode_genuine_extinction_and_fatal_core_breach_vs_sandbox():
    """Finite curriculum episodes (STRICT_EPISODE=1) disable free spores, make Core breach fatal,
    and end the episode immediately on defeat; sandbox mode (episode_ticks=0) preserves recovery."""
    # 1. Strict curriculum mode: no free spores, extinction triggers DEFEATED & Hive reset.
    h = b.Hive(17, device="cpu", size="standard", islands=[17], map_size=64, episode_ticks=20000)
    try:
        s = h.worlds[0]
        assert int(s.clock[w.STRICT_EPISODE]) == 1
        s.u_alive[:] = False
        s.u_uid[:] = 0
        s.e_alive[:] = False
        s.n_alive[1:] = False
        s.occ[:] = 0
        s.store[0] = 0.0
        for _ in range(b.THOUGHT_EVERY):
            h.tick()
        # World 0 hit genuine extinction -> hive_done True, defeats == 1, reset to fresh alive colony!
        assert h.defeats == 1
        assert h.episodes_done == 1
        assert bool(h.recording.hive_done[0, 0])
        assert h.worlds[0].u_alive.sum() > 0
        assert int(h.worlds[0].clock[w.DEFEATED]) == 0
    finally:
        h.pool.shutdown()

    # 2. Stalled unhatchable OUTPOST egg with 0 drones & 0 Cerebrates triggers immediate defeat (no zombie stall).
    s_stall = w.new_world(22, map_size=64)
    s_stall.clock[w.STRICT_EPISODE] = 1
    s_stall.u_alive[:] = False
    s_stall.n_alive[1:] = False
    s_stall.e_alive[:] = False
    s_stall.store[0] = 0.2  # < BASE_EGG_COST[WORKER] and < e_left * OUTPOST_FEED
    assert w._add_egg(s_stall, w.OUTPOST, int(s_stall.core[0]) + 1, int(s_stall.core[1]), 100.0, 1, 1)
    w._check_defeat(s_stall)
    assert int(s_stall.clock[w.DEFEATED]) == 1

    # 3. Strict Core breach is fatal (no 20% HP restore).
    s_strict = w.new_world(21, map_size=64)
    s_strict.clock[w.STRICT_EPISODE] = 1
    r, d = np.zeros(w.MAX_UNITS, np.float32), np.zeros(w.MAX_UNITS, np.bool_)
    w._collapse_core(s_strict, 0, r, d)
    assert s_strict.n_hp[0] == 0.0
    assert not s_strict.n_alive[0]
    assert int(s_strict.clock[w.DEFEATED]) == 1

    # 3. Sandbox mode (STRICT_EPISODE=0) preserves 20% Core recovery & emergency spores.
    s_box = w.new_world(21, map_size=64)
    s_box.clock[w.STRICT_EPISODE] = 0
    w._collapse_core(s_box, 0, r, d)
    assert s_box.n_hp[0] == pytest.approx(0.20 * w.CORE_HP)
    assert int(s_box.clock[w.DEFEATED]) == 0
    s_box.u_alive[:] = False
    s_box.e_alive[:] = False
    s_box.clock[w.TICK] = w.SPORE_INTERVAL
    w._arrivals(s_box)
    assert s_box.e_alive.sum() >= 1

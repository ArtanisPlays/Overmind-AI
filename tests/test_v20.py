"""Verification tests for v20 architecture:
1. Exact lay affordability & no false timer reset.
2. Exact conserved biomass & per-region bio_delta law (free spores = 0).
3. Zero independent behavioral drone rewards.
4. Variable-sized curriculum worlds (64..256) & zero-shot transfer.
5. Absorbed Seer heads & Overmind centralized credit assignment.
6. Finite-horizon 5-year episode termination and auto-reset.
"""

import numpy as np
import pytest
import torch

from overmind import brain as b
from overmind import world as w


def test_lay_options_guarantee_strict_affordability_and_no_timer_reset():
    s = w.new_world(7, map_size=64)
    s.terrain[:, :] = w.LAND
    s.core[:] = (32, 32)
    s.n_y[0], s.n_x[0] = 32, 32
    s.egg[:, :] = 0
    s.e_alive[:] = False
    seen = np.ones((64, 64), dtype=np.bool_)
    cache = w.new_cache(64)

    # Set store right on the knife edge: only the nearest tiles in region (1, 1) are affordable,
    # while the region center (24, 24) is farther and MORE expensive.
    base_w = w.trait_egg_cost(w.WORKER, 0.5, 0.5, 0.5, 0.5)
    # Closest tile in region (1,1) is (31,31), dist=sqrt(2)=1.414; center (24,24) has dist=11.31.
    d_near = np.hypot(32 - 31, 32 - 31)
    d_center = np.hypot(32 - 24, 32 - 24)
    s.store[0] = base_w * (1.0 + w.DISTANCE_COST * ((d_near + d_center) * 0.5))

    costs = np.full((w.N_BROODS, 4, 4), base_w, dtype=np.float32)
    opts_c = w.lay_options_for_cached(s, cache, seen, b.REGION, costs)
    opts_u = w.lay_options_for(s, seen, b.REGION, costs)
    assert np.array_equal(opts_c, opts_u)
    assert opts_c[w.WORKER, 1, 1]  # nearest tiles in (1,1) are affordable!

    # Calling lay() MUST succeed on every single trial (never picks an unaffordable corner tile!).
    for trial in range(10):
        s.egg[:, :] = 0
        s.e_alive[:] = False
        s.store[0] = base_w * (1.0 + w.DISTANCE_COST * ((d_near + d_center) * 0.5))
        laid = w.lay(s, w.WORKER, 1, 1, b.REGION, seen, 1, 0, 0.5, 0.5, 0.5, 0.5)
        assert laid >= 1, f"lay() failed on trial {trial} despite lay_options_for saying legal"

    # Also verify _place returns 0 and _lay does NOT reset last_laid when store is empty.
    h = b.Hive(5, dreams=0, size="standard", map_size=64, device="cpu")
    try:
        h.worlds[0].store[0] = 0.0
        h.last_laid[0] = 123
        laid0 = h._place(0, w.WORKER, 1, 1, seen)
        assert laid0 == 0
        assert h.last_laid[0] == 123
    finally:
        h.pool.shutdown()


def test_exact_biomass_conservation_and_zero_independent_rewards():
    s = w.new_world(19, map_size=64)
    cache = w.new_cache(64)
    # Starting free drones (u_brood == 0) contribute 0 to earned biomass; total_biomass == store / 100.
    assert w.earned_biomass(s) == pytest.approx(0.0, abs=1e-6)
    assert w.total_biomass(s) == pytest.approx(float(s.store[0]) / 100.0, abs=1e-6)

    seen = np.ones((64, 64), dtype=np.bool_)
    actions = np.zeros(w.MAX_UNITS, dtype=np.int64)
    signals = np.zeros(w.MAX_UNITS, dtype=np.int64)
    reward = np.zeros(w.MAX_UNITS, dtype=np.float32)
    done = np.zeros(w.MAX_UNITS, dtype=np.bool_)
    rng = np.random.default_rng(42)

    s.clock[w.OUTPOSTS_ON] = 1
    s.store[0] = 30.0
    for block in range(25):
        s.bio_delta[:] = 0.0
        b_before = w.total_biomass(s)
        # Lay some paid workers/fighters occasionally to exercise laying + feeding + hatching + deaths.
        if block % 4 == 0:
            opts = w.lay_options(s, seen, b.REGION)
            for k in (w.WORKER, w.FIGHTER, w.OUTPOST):
                spots = np.argwhere(opts[k])
                if len(spots):
                    ry, rx = spots[0]
                    w.lay(s, k, int(ry), int(rx), b.REGION, seen, block + 1, 1)
                    break
        for _ in range(8):
            actions[:] = rng.integers(0, w.N_ACTIONS, size=w.MAX_UNITS)
            signals[:] = rng.integers(0, w.N_SIGNALS, size=w.MAX_UNITS)
            w.step_cached(s, cache, actions, signals, reward, done)
            # Zero independent behavioral rewards anywhere!
            assert np.all(reward == 0.0)
        b_after = w.total_biomass(s)
        delta_sum = float(s.bio_delta.sum()) / 100.0
        assert delta_sum == pytest.approx(b_after - b_before, abs=1e-4), (
            f"Block {block}: bio_delta sum {delta_sum:.6f} != actual delta {b_after - b_before:.6f}"
        )


def test_variable_curriculum_sizes_zero_shot_transfer_and_centralized_credit(tmp_path):
    # Train on a tiny 64x64 starter island from scratch with centralized Overmind credit.
    h64 = b.Hive(11, dreams=1, size="standard", map_size=64, episode_ticks=80, device="cpu")
    try:
        assert not hasattr(h64, "seer")
        assert len(h64.outlook) == 3
        assert h64.n_regions == 4 and h64.n_fine == 16 and h64.n_tokens == 17

        w_reg0 = h64.brain.overmind.region_worth.weight.detach().clone()
        w_fc0 = h64.brain.overmind.forecast_head.weight.detach().clone()
        w_drone0 = h64.brain.act.weight.detach().clone()

        # Run past 1 episode boundary (80 ticks) and 2 rollouts (130 ticks) to trigger critic learning + episode reset.
        for _ in range(136):
            h64.tick()
        while h64.lessons:
            h64._learn_one()

        assert h64.episodes_done >= 1
        assert h64.rounds >= 2
        # During critic warmup (rounds < CRITIC_WARMUP), critics learn while actors stay gated.
        assert not torch.equal(h64.brain.overmind.region_worth.weight, w_reg0)
        assert not torch.equal(h64.brain.overmind.forecast_head.weight, w_fc0)
        assert torch.equal(h64.brain.act.weight, w_drone0)

        # Once rounds reach HIVE_CRITIC_WARMUP, centralized COMA credit trains the drone actor too.
        h64.rounds = b.HIVE_CRITIC_WARMUP
        for _ in range(72):
            h64.tick()
        while h64.lessons:
            h64._learn_one()
        assert not torch.equal(h64.brain.act.weight, w_drone0)

        ckpt = tmp_path / "brain_64.pt"
        h64.save_brain(ckpt)
    finally:
        h64.pool.shutdown()

    # Zero-shot transfer the exact 64x64 brain weights onto 128x128 and 256x256 worlds!
    for ms in (128, 256):
        h = b.Hive(23, dreams=0, size="standard", map_size=ms, device="cpu")
        try:
            mode = h.load(ckpt, weights_only=True)
            assert mode == "weights_only"
            h.set_learning(False)
            for _ in range(12):
                h.tick()
            assert h.view.shape[-1] == ms // b.REGION
            assert torch.isfinite(h.all_moods).all()
        finally:
            h.pool.shutdown()

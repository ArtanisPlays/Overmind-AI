"""Tests for v22: 5 per-morph template drone nets, 3 independent Brood Cerebrate nets,
pure-macro Overmind + reserve=0.5, v21->v22 migration, and 5yr-shaped --freeze-overmind COMA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import overmind.brain as b
import overmind.world as w


def test_five_morph_template_nets_are_completely_independent():
    brain = b.Brain("standard")
    stats = torch.zeros((b.N_TEMPLATES, w.N_STATS))
    stats[:, w.CAN_GATHER] = 1.0
    stats[:, w.CAN_ATTACK] = 1.0
    stats[:, w.CAN_EAT] = 1.0
    stats[b.WORKER_TEMPLATES:, w.KIND] = 1.0
    msg = torch.zeros((b.N_TEMPLATES, b.MESSAGES))
    morphs = torch.arange(b.N_TEMPLATES, dtype=torch.long)

    lp0, sp0 = brain(stats, msg, morph=morphs)
    # Perturb ONLY template 0 (W0) weights: W1, F0, F1, F2 must remain bit-for-bit identical!
    with torch.no_grad():
        brain.t_act_w[0].add_(0.75)
        brain.t_reflex_w[0].add_(0.25)
    lp1, sp1 = brain(stats, msg, morph=morphs)
    assert not torch.allclose(lp0[0], lp1[0])
    for tm in range(1, b.N_TEMPLATES):
        assert torch.equal(lp0[tm], lp1[tm])
        assert torch.equal(sp0[tm], sp1[tm])

    # Egg laying -> hatch preserves exact morph template (W1=1, F2=4) in world state.
    s = w.new_world(7, map_size=64)
    s.store[0] = 50.0
    seen = np.ones((64, 64), dtype=np.bool_)
    cy, cx = int(s.core[0]), int(s.core[1])
    ry, rx = cy // b.REGION, cx // b.REGION
    laid_w = w.lay(s, w.WORKER, ry, rx, b.REGION, seen, 1, 0, 0.5, 0.5, 0.5, 0.5, 1)
    assert laid_w > 0
    w_eggs = np.flatnonzero(s.e_alive & (s.e_kind == w.WORKER))
    assert len(w_eggs) > 0 and all(int(s.e_morph[e]) == 1 for e in w_eggs)

    laid_f = w.lay(s, w.FIGHTER, ry, rx, b.REGION, seen, 2, 0, 0.5, 0.5, 0.5, 0.5, 4)
    assert laid_f > 0
    f_eggs = np.flatnonzero(s.e_alive & (s.e_kind == w.FIGHTER))
    assert len(f_eggs) > 0 and all(int(s.e_morph[e]) == 4 for e in f_eggs)

    # Hatch them and verify u_morph matches egg morph.
    s.e_left[s.e_alive] = 0.01
    w._brood_lives(s, np.zeros(w.MAX_UNITS, dtype=np.bool_))
    hatched_f = np.flatnonzero(s.u_alive & (s.u_kind == w.FIGHTER))
    assert len(hatched_f) > 0 and all(int(s.u_morph[u]) == 4 for u in hatched_f)


def test_three_brood_cerebrate_nets_start_silent_and_route_independently():
    cer = b.Cerebrate()
    assert len(cer.broods) == w.CEREBRATE_BROODS == 3
    fine_obs = torch.randn(2, b.KNOWN + 2, 16, 16)
    brood_aura = torch.zeros(2, 3, 16, 16)
    brood_aura[0, 0, 2:6, 2:6] = 1.0  # Brood I only on world 0
    brood_aura[1, 2, 8:12, 8:12] = 1.0  # Brood III only on world 1

    # Freshly initialized Brood nets MUST emit exact zeros (silent baseline).
    out0 = cer(fine_obs, brood_aura)
    assert torch.equal(out0, torch.zeros_like(out0))

    # Give Brood I and Brood III distinct non-zero heads and verify strict isolation.
    with torch.no_grad():
        cer.broods[0].head.bias.fill_(1.0)
        cer.broods[2].head.bias.fill_(-1.0)
    out1 = cer(fine_obs, brood_aura)
    assert float(out1[0, :, 3, 3].mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(out1[0, :, 10, 10].abs().max()) == 0.0
    assert float(out1[1, :, 10, 10].mean()) == pytest.approx(-1.0, abs=1e-5)
    assert float(out1[1, :, 3, 3].abs().max()) == 0.0

    # Backprop on world 0 ONLY (Brood I alive) must leave Brood II and Brood III gradients None/zero.
    cer.zero_grad(set_to_none=True)
    loss = cer(fine_obs[:1], brood_aura[:1]).square().sum()
    loss.backward()
    assert cer.broods[0].head.bias.grad is not None and float(cer.broods[0].head.bias.grad.abs().sum()) > 0
    assert cer.broods[1].head.bias.grad is None
    assert cer.broods[2].head.bias.grad is None


def test_freeze_overmind_5yr_coma_preserves_macro_and_trains_drones_and_brood_cerebrates():
    h = b.Hive(seed=19, dreams=1, size="standard", map_size=64, episode_ticks=2000, device="cpu")
    try:
        h.freeze_overmind = True
        h.rounds = b.HIVE_CRITIC_WARMUP
        # Plant a Brood I Cerebrate on world 0 so Brood I gets live tactical COMA credit too.
        cy, cx = int(h.worlds[0].core[0]), int(h.worlds[0].core[1])
        h.worlds[0].n_alive[1] = True
        h.worlds[0].n_y[1], h.worlds[0].n_x[1] = cy, min(58, cx + 6)
        h.worlds[0].n_hp[1] = w.OUTPOST_HP
        h.worlds[0].n_role[1] = 1
        # Verify pure macro Overmind voice is muted and initial reserve is 0.5.
        assert h.overmind_voice_on is False
        assert float(h.worlds[0].reserve[0]) == pytest.approx(w.RESERVE)

        w_what0 = h.brain.overmind.what.weight.detach().clone()
        w_worth0 = h.brain.overmind.worth.weight.detach().clone()
        w_fc0 = h.brain.overmind.forecast_head.weight.detach().clone()
        w_dq0 = h.brain.overmind.drone_q_act.weight.detach().clone()
        w_cq0 = h.brain.overmind.cereb_tac_q_net[0].weight.detach().clone()
        w_dr0 = h.brain.t_act_w.detach().clone()
        w_b0 = h.brain.cerebrate.broods[0].head.weight.detach().clone()
        w_b1 = h.brain.cerebrate.broods[1].head.weight.detach().clone()

        for _ in range(72):
            h.tick()
        while h.lessons:
            h._learn_one()

        # Overmind global voice must stay zero.
        assert float(h.heard.abs().max()) == 0.0
        # Frozen Overmind macro + 5yr value heads must be bit-for-bit UNCHANGED!
        assert torch.equal(h.brain.overmind.what.weight, w_what0)
        assert torch.equal(h.brain.overmind.worth.weight, w_worth0)
        assert torch.equal(h.brain.overmind.forecast_head.weight, w_fc0)
        # COMA Q-critics, template drone nets, and active Brood I Cerebrate MUST update!
        assert not torch.equal(h.brain.overmind.drone_q_act.weight, w_dq0)
        assert not torch.equal(h.brain.overmind.cereb_tac_q_net[0].weight, w_cq0)
        assert not torch.equal(h.brain.t_act_w, w_dr0)
        assert not torch.equal(h.brain.cerebrate.broods[0].head.weight, w_b0)
        # Inactive Brood II (no Brood II on board) stays untouched!
        assert torch.equal(h.brain.cerebrate.broods[1].head.weight, w_b1)
    finally:
        h.pool.shutdown()


def test_v21_xl_gen3_migrates_cleanly_to_v22_if_present():
    ckpt = Path("saves/v21_xl_gen3/awr.pt")
    if not ckpt.exists():
        pytest.skip("v21_xl_gen3 checkpoint not present")
    h = b.Hive(seed=7, dreams=0, size="xl", map_size=64, episode_ticks=20000, device="cpu")
    try:
        mode = h.load(ckpt, weights_only=True)
        assert mode == "weights_only"
        # Migrated W0 == W1 and F0 == F1 == F2 initially, and all 3 Brood heads start silent (0.0).
        assert torch.equal(h.brain.t_act_w[0], h.brain.t_act_w[1])
        assert torch.equal(h.brain.t_act_w[2], h.brain.t_act_w[3])
        assert torch.equal(h.brain.t_act_w[2], h.brain.t_act_w[4])
        for b_net in h.brain.cerebrate.broods:
            assert float(b_net.head.weight.abs().max()) == 0.0
        h.set_learning(False)
        for _ in range(16):
            h.tick()
    finally:
        h.pool.shutdown()

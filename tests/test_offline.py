"""Smoke and math tests for offline multi-lineage archive recording and AWR training."""

import torch

from overmind import brain as b
from overmind import offline as off


def test_realized_returns_exact_discount():
    # Constant biomass B=2.0 -> discounted return G_t must equal exactly 2.0 everywhere!
    bio = torch.full((64, 3), 2.0)
    ret = off.compute_realized_returns(bio, gamma=0.995)
    assert torch.allclose(ret, torch.full_like(ret, 2.0), atol=1e-5)

    # Higher future biomass must produce strictly higher early return.
    ramp = torch.linspace(0.5, 2.5, 100)[:, None]
    r_ramp = off.compute_realized_returns(ramp, gamma=0.99)
    assert float(r_ramp[0, 0]) > 0.5
    assert float(r_ramp[-1, 0]) > float(r_ramp[0, 0])


def test_global_awr_preserves_cross_chunk_advantage_contrast():
    """High-advantage B=1 chunks must produce strictly larger policy loss scale than low-advantage chunks."""
    torch.manual_seed(0)
    om = b.Overmind("standard").eval()
    T, B = 4, 1
    legal = torch.ones((T, B, b.w.N_BROODS, b.REGIONS * b.REGIONS), dtype=torch.bool)
    base_batch = {
        "near": torch.randn(T, B, b.KNOWN + 2, b.REGIONS, b.REGIONS),
        "globals": torch.randn(T, B, b.GLOBALS),
        "raw_voice": torch.randn(T, B, b.MESSAGES, b.REGIONS, b.REGIONS),
        "lay_active": torch.ones((T, B), dtype=torch.bool),
        "lay_kind": torch.zeros((T, B), dtype=torch.long),
        "lay_region": torch.zeros((T, B), dtype=torch.long),
        "lay_strain": torch.zeros((T, B), dtype=torch.long),
        "lay_morph": torch.zeros((T, B), dtype=torch.long),
        "lay_trait_z": torch.zeros((T, B, b.w.N_TRAITS)),
        "lay_legal": legal,
        "lay_may_wait": torch.ones((T, B), dtype=torch.bool),
        "returns": torch.ones((T, B)),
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


def test_record_shard_and_awr_end_to_end(tmp_path):
    # Create a tiny standard teacher save with worlds so both fresh & mature recording are tested.
    teacher = b.Hive(11, dreams=1, size="standard", device="cpu")
    try:
        for _ in range(16):
            teacher.tick()
        ckpt = tmp_path / "teacher.pt"
        teacher.save(ckpt)
    finally:
        teacher.pool.shutdown()

    shard_fresh = tmp_path / "fresh.pt"
    shard_mature = tmp_path / "mature.pt"
    m1 = off.record_shard(ckpt, shard_fresh, mode="fresh", seeds=[201, 202], thoughts=20,
                          scatter=0.1, sample_lay=True, device="cpu", log_every=0)
    m2 = off.record_shard(ckpt, shard_mature, mode="mature", seeds=[0], thoughts=20,
                          scatter=0.0, sample_lay=False, device="cpu", log_every=0)
    assert m1["n_worlds"] == 2 and m1["thoughts"] == 20
    assert m2["n_worlds"] == 1 and m2["thoughts"] == 20

    out_ckpt = tmp_path / "awr_out.pt"
    res = off.train_xxl_awr(
        [shard_fresh, shard_mature],
        donor_ckpt=ckpt,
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
    loaded = b.Hive(99, dreams=0, size="standard", device="cpu")
    try:
        loaded.load(out_ckpt)
        loaded.tick()
    finally:
        loaded.pool.shutdown()

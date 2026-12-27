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

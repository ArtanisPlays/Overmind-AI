import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate as ev
import overmind
from overmind import brain as b
from overmind import offline as off
from overmind import parallel


@pytest.fixture
def checkpoint(tmp_path):
    hive = b.Hive(seed=11, dreams=0, size="standard", map_size=64, episode_ticks=200, device="cpu")
    path = tmp_path / "brain.pt"
    with torch.no_grad():  # fresh kits are exactly zero, which would hide kit_scale
        for name, p in hive.brain.overmind.named_parameters():
            if name.startswith("kit_") and name.endswith("bias"):
                p.add_(0.3)
    hive.save_brain(path)
    hive.pool.shutdown()
    return path


def _describe(value, fail=False):
    if fail:
        raise RuntimeError(f"job {value} failed")
    return value, os.getpid(), os.cpu_count()


def test_jobs_keep_their_order_and_run_in_limited_worker_processes():
    before = os.environ.get("PYTHON_CPU_COUNT")
    results = parallel.run_jobs(_describe, [dict(value=i) for i in range(5)], workers=2, threads=3)
    assert [value for value, _, _ in results] == list(range(5))
    pids = {pid for _, pid, _ in results}
    assert os.getpid() not in pids and len(pids) <= 2
    assert {cpus for _, _, cpus in results} == {3}
    assert os.environ.get("PYTHON_CPU_COUNT") == before
    with pytest.raises(RuntimeError, match="job 1 failed"):
        parallel.run_jobs(_describe, [dict(value=0), dict(value=1, fail=True)], workers=2)


def test_one_worker_stays_in_this_process():
    assert parallel.run_jobs(_describe, [dict(value=1), dict(value=2)], workers=1)[1][1] == os.getpid()
    assert parallel.run_jobs(_describe, [], workers=4) == []


def test_shared_evaluation_matches_a_single_process(checkpoint):
    options = dict(path=checkpoint, ticks=104, seed=7, device="cpu", map_size=64)
    whole = ev.evaluate(**options, islands=[100, 101, 102])
    muted = ev.evaluate(**options, islands=[103], muted=True)
    shared, shared_muted = ev.evaluate_many(
        [dict(options, islands=[100, 101, 102]), dict(options, islands=[103], muted=True)],
        workers=2, islands_per_job=2)
    for one, other in ((whole, shared), (muted, shared_muted)):
        assert one.keys() == other.keys()
        assert [r["island"] for r in one["islands"]] == [r["island"] for r in other["islands"]]
        for a, c in zip(one["islands"], other["islands"]):
            for key in ("acquired_biomass", "population", "egg_spend", "delivered"):
                assert c[key] == pytest.approx(a[key], abs=1e-6), key
        for key in ("mean_acquired_biomass", "median_acquired_biomass", "std_acquired_biomass", "mean_population",
                    "defeat_rate", "regional_saturation_96", "regional_saturation_final"):
            assert other[key] == pytest.approx(one[key], abs=1e-6), key
        for key in ("egg_traits", "egg_trait_std"):
            for name, traits in one[key].items():
                assert (traits is None) == (other[key][name] is None)
                if traits is not None:
                    np.testing.assert_allclose(other[key][name], traits, atol=1e-5)


@pytest.mark.parametrize("scale", [0.0, 1.0, 3.0])
def test_kit_scale_multiplies_raw_kits(checkpoint, scale):
    trial = ev.Trial(checkpoint, [100], seed=7, device="cpu", map_size=64, use_starter_kits=True, kit_scale=scale)
    try:
        trial.tick()
        raw = trial.node_kit_raw[0, 0]
        assert np.abs(raw).max() > 0.0
        np.testing.assert_allclose(trial.node_kit_exec[0, 0], b.KIT_BOUND * np.tanh(raw * scale), rtol=1e-5)
    finally:
        trial.pool.shutdown()


def test_shards_are_recorded_together_and_reused(tmp_path):
    jobs = [dict(teacher_path=None, out_path=tmp_path / f"s{i}.pt", seeds=seeds, thoughts=8, map_size=64,
                 size="standard", device="cpu", log_every=0) for i, seeds in enumerate(([1], [2, 3]))]
    metas = parallel.record_shards(jobs, workers=2)
    assert [m["seeds"] for m in metas] == [[1], [2, 3]]
    archive = off.ReplayArchive([job["out_path"] for job in jobs], chunk_len=4)
    assert len(archive.windows) == 3

    written = [Path(job["out_path"]).stat().st_mtime_ns for job in jobs]
    assert parallel.record_shards(jobs, workers=2) == metas
    assert [Path(job["out_path"]).stat().st_mtime_ns for job in jobs] == written
    for change in (dict(seeds=[9]), dict(kit_noise_scale=0.5), dict(sample_kit=False), dict(frontier_raids=True)):
        with pytest.raises(ValueError, match=next(iter(change))):
            parallel.record_shards([{**jobs[0], **change}])
    with pytest.raises(ValueError, match="own out_path"):
        parallel.record_shards([jobs[0], jobs[0]])


def test_short_teacher_names_match_across_computers():
    windows, linux = r"C:\hive\saves\gen1\awr.pt", "/content/saves/gen1/awr.pt"
    assert parallel._short_name(windows) == parallel._short_name(linux) == "gen1/awr.pt"
    assert parallel._short_name("/content/saves/gen2/awr.pt") != "gen1/awr.pt"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows has this efficiency mode")
def test_windows_accepts_full_speed():
    assert overmind.forbid_efficiency_mode()

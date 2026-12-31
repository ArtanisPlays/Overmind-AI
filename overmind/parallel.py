"""Run independent rollouts in separate processes.

One rollout process keeps little more than one CPU core busy: a tick is mostly Python, and the GPU
forward is a small part of it. Threads can't help with that, but whole processes can.
"""

import inspect
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import offline

WORKERS = 4  # about 2.7x one process on a 10-core laptop with an RTX 4050; 8 workers reach about 3.2x
THREADS = 2  # simulation threads per worker


@contextmanager
def _worker_environment(threads: int):
    """Workers read these when they start. The parent's own thread pools already exist and don't change."""
    names = ("PYTHON_CPU_COUNT", "OMP_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, str(threads)))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _warm_up():
    """Fill numba's on-disk cache once, so that a rules change isn't compiled by every worker at the same time."""
    with TemporaryDirectory() as folder:
        offline.record_shard(None, Path(folder) / "warm.pt", seeds=[1], thoughts=2, map_size=64,
                             device="cpu", log_every=0)


def run_jobs(fn, jobs: list[dict], workers: int = WORKERS, threads: int = THREADS) -> list:
    """Call fn(**job) for every job and return the results in the same order. Jobs start in list order.

    fn must be a module-level function. The first failure cancels the jobs that haven't started and is raised.
    Scripts that call this need the usual `if __name__ == "__main__":` guard.
    """
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")
    workers = min(workers, len(jobs))
    if workers <= 1:
        return [fn(**job) for job in jobs]
    with _worker_environment(threads), ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        pool.submit(_warm_up).result()
        futures = [pool.submit(fn, **job) for job in jobs]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        return [future.result() for future in futures]


def _recipe(job: dict) -> dict:
    """The settings that make two recordings interchangeable, spelled the way record_shard saves them."""
    call = inspect.signature(offline.record_shard).bind(**job)
    call.apply_defaults()
    a = call.arguments
    recipe = {key: a[key] for key in ("mode", "thoughts", "scatter", "gamma", "sample_lay", "kit_noise_scale", "frontier_raids",
                                    "place_explore", "clones")}
    explores = a["sample_lay"] if a["sample_kit"] is None else a["sample_kit"]
    recipe["sample_kit"] = bool(explores and a["kit_noise_scale"] > 0.0)
    recipe["teacher"] = _short_name(a["teacher_path"])
    if a["mode"] == "fresh":  # mature recordings take their map and islands from the teacher
        recipe.update(map_size=a["map_size"], seeds=list(a["seeds"]))
    return recipe


def _short_name(teacher) -> str:
    """Run folder and file name: enough to tell teachers apart, and the same on every computer."""
    return "scratch" if teacher in (None, "scratch") else "/".join(str(teacher).replace("\\", "/").split("/")[-2:])


def _existing_meta(job: dict) -> dict:
    """Metadata of a shard that is already on disk, or an error if it was recorded with other settings."""
    meta = offline.load_shard(job["out_path"], mmap=True, names=("meta",))["meta"]
    saved = {"place_explore": 0.0, "clones": 0, **meta, "teacher": _short_name(meta["teacher"])}
    different = {key: (saved.get(key), want) for key, want in _recipe(job).items() if saved.get(key) != want}
    if different:
        raise ValueError(f"{job['out_path']} was already recorded with other settings (saved, wanted): {different}")
    return meta


def record_shards(jobs: list[dict], workers: int = WORKERS, threads: int = THREADS) -> list[dict]:
    """Record several replay shards at once. Each job holds the arguments of offline.record_shard.

    Finished shards are kept if another one fails, and are reused when the same jobs are run again.
    Returns the shards' metadata in the order of `jobs`.
    """
    paths = [Path(job["out_path"]).resolve() for job in jobs]
    if len(set(paths)) != len(paths):
        raise ValueError("Every shard needs its own out_path")
    metas = [_existing_meta(job) if path.exists() else None for job, path in zip(jobs, paths)]
    # The biggest shards go first, so that none of them is left running alone at the end.
    todo = sorted((i for i, meta in enumerate(metas) if meta is None), key=lambda i: -len(jobs[i].get("seeds") or ()))
    for i, meta in zip(todo, run_jobs(offline.record_shard, [jobs[i] for i in todo], workers, threads)):
        metas[i] = meta
    return metas

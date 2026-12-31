"""One generation on a rented GPU: measure, record, train, evaluate.

Started by bootstrap.py on the VM. Every stage skips work that is already on disk, so running it again continues.
"""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import evaluate as ev
from overmind import brain, choir, instincts, offline, parallel, wishes

FIRST_SEED = 30000  # recordings must never share islands with an evaluation


def _speed(checkpoint, folder, index, count, seconds):
    """World-ticks per second of one recorder while `count` of them run together."""
    hive = offline._RecordingHive(Path(checkpoint), mode="fresh", seeds=[90000 + 100 * index + k for k in range(32)],
                                  scatter=0.0, sample_lay=True, kit_noise_scale=0.7, map_size=64)
    try:
        for _ in range(80):
            hive.tick()
        (Path(folder) / str(index)).touch()
        deadline = time.time() + 300
        while len(list(Path(folder).iterdir())) < count:
            if time.time() > deadline:
                raise TimeoutError("the other recorders never got ready")
            time.sleep(0.05)
        start, ticks = time.perf_counter(), 0
        while time.perf_counter() - start < seconds:
            hive.tick()
            ticks += 1
        return ticks * 32 / (time.perf_counter() - start)
    finally:
        hive.pool.shutdown()


def choose_workers(args) -> int:
    path = args.out / "workers.json"
    if path.exists():
        return json.loads(path.read_text())["workers"]
    speeds = {}
    for count in args.try_workers:
        folder = args.shards / f"ready_{count}_{time.time_ns()}"
        folder.mkdir(parents=True)
        jobs = [dict(checkpoint=args.checkpoint, folder=folder, index=i, count=count, seconds=args.bench_seconds)
                for i in range(count)]
        speeds[count] = sum(parallel.run_jobs(_speed, jobs, workers=count))
        print(f"  {count:2d} workers: {speeds[count]:7.0f} world-ticks/s", flush=True)
    best = max(speeds.values())
    workers = min(count for count, speed in speeds.items() if speed >= 0.95 * best)
    path.write_text(json.dumps({"workers": workers, "speeds": speeds}))
    return workers


def record(args, workers) -> tuple[list[Path], Path]:
    """--mix shares the islands between 64x64, 96x96 and 128x128. Every fourth shard has Frontier Raids."""
    jobs, seed = [], args.first_seed
    for map_size, share, size in zip((64, 96, 128), args.mix, (32, 16, 16)):
        for i in range(max(1, round(args.islands * share / size)) if share else 0):
            jobs.append(dict(teacher_path=args.checkpoint, out_path=args.shards / f"g2_{map_size}_{i:03d}.pt",
                             seeds=list(range(seed, seed + size)), map_size=map_size, thoughts=args.thoughts,
                             kit_noise_scale=0.7, sample_kit=True, frontier_raids=i % 4 == 3, log_every=0,
                             # 64x64 rarely has a second place where a Cerebrate could live, and moving at random costs
                             # biomass, so it is better tried in copies
                             place_explore=0.0 if map_size == 64 or args.clones else 0.25, clones=args.clones))
            seed += size
    # With --voice the Cerebrates speak, and learn from all their calls so far after every round of games. So the
    # recording is their school as well, and the Overmind sees what they do once they know how to follow its wishes.
    brain_path, rounds = args.checkpoint, args.voice or 1
    if args.voice:
        brain_path = args.out / "voice_0.pt"
        if not brain_path.exists():
            choir.give_voice(args.checkpoint, brain_path)
    metas, done = [], []
    for i in range(rounds):
        now = [dict(job, teacher_path=brain_path) for job in jobs[i::rounds]]
        metas += parallel.record_shards(now, workers=workers)
        done += now
        if args.voice:
            taught = args.out / f"voice_{i + 1}.pt"
            if not taught.exists():
                lesson = choir.learn([job["out_path"].with_suffix(".calls") for job in done], brain_path, taught)
                (args.out / f"voice_{i + 1}.json").write_text(json.dumps(lesson))
            brain_path = taught
    (args.out / "recording.json").write_text(json.dumps(metas))
    print(f"  {len(jobs)} shards, {seed - args.first_seed} islands, mean acquired {np.mean([m['mean_ep_acquired'] for m in metas]):.0f}",
          flush=True)
    return [job["out_path"] for job in jobs], brain_path


def distill(args, size) -> Path:
    """A smaller Overmind first copies the recorder's brain on games that are already on disk."""
    out = args.out / f"{size}_copy.pt"
    if not out.exists():
        shards = sorted(p for folder in args.distill for p in folder.glob("*.pt"))
        offline.train_xxl_awr(
            shards, args.checkpoint, out, size=size, teacher_ckpt=args.checkpoint, kl_weight=1.0, policy_scale=0.0,
            phase1_steps=0, phase2_steps=args.distill_steps, grad_accum=4, batch_size=args.batch_size,
            chunk_len=64, lr=3e-4, kit_lr_mult=2.0, freeze_kit_std=True, seed=2501, final_calibration=False)
    return out


def train(args, size, shards, recorder) -> Path:
    out = args.out / f"{size}.pt"
    if out.exists():
        return out
    live = sum(int(offline.load_shard(p, mmap=True, names=("valid_ep",))["valid_ep"].sum()) for p in shards)
    accum, batch, chunk = 4, args.batch_size, 64
    steps = max(4, math.ceil(args.epochs * live / (accum * batch * chunk)))
    warm = max(1, steps // 8)
    print(f"  {size}: {live:,} thoughts from living hives, {steps:,} steps for {args.epochs} passes", flush=True)
    if torch.cuda.get_device_properties(0).total_memory > 20e9:
        # XXL recomputes activations to fit a 6 GB card. With room to keep them, training is about 15% faster.
        brain.SIZE_SPECS["xxl"] = (*brain.SIZE_SPECS["xxl"][:-1], False)
    # XL continues from the recorder's brain. XXL starts with a fresh Overmind and no teacher, so that it can find
    # its own strategies. It only takes over the drone and Cerebrate nets, which this training doesn't touch.
    start = dict(donor_ckpt=None, resume_from=recorder) if size == "xl" else dict(donor_ckpt=recorder)
    if size == "large" and args.distill:
        start = dict(donor_ckpt=None, resume_from=distill(args, size))
    elif size == brain.save_size(args.checkpoint):
        start = dict(donor_ckpt=None, resume_from=recorder)
    offline.train_xxl_awr(
        shards, out_path=out, size=size, **start,
        phase1_steps=warm, phase2_steps=steps - warm, grad_accum=accum, batch_size=batch, chunk_len=chunk, lr=args.lr,
        kit_weight=12.0, kit_weight_end=3.0, kit_lr_mult=5.0, freeze_kit_std=True, seed=2402,
        final_calibration=False, state_path=args.out / f"{size}.state.pt", save_every=args.save_every)
    return out


def want(args, size, shards, trained) -> Path:
    """The trained Overmind works out what to want from its Cerebrates."""
    out = args.out / f"{size}_wants.pt"
    if not out.exists():
        torch.cuda.empty_cache()
        lesson = wishes.learn(shards, trained, out)
        (args.out / f"{size}_wants.json").write_text(json.dumps(lesson))
    return out


def study(args, size, shards, trained) -> Path:
    """The Overmind learns from the copied games what its drones need and what to lean towards in which situation."""
    out = args.out / f"{size}_clones.pt"
    if not out.exists():
        torch.cuda.empty_cache()
        lesson = instincts.study([p for p in shards if p.with_suffix(".clones").exists()], trained, out)
        (args.out / f"{size}_clones.json").write_text(json.dumps(lesson))
    return out


def _los(difference, rng) -> float:
    means = difference[rng.integers(0, len(difference), (20000, len(difference)))].mean(1)
    return float(((means > 0).mean() + 0.5 * (means == 0).mean()) * 100)


def _answers(result, job) -> bool:
    """Whether an older result is of the same brain under the same conditions."""
    return (Path(result["checkpoint"]).resolve() == Path(job["path"]).resolve() and result["map_size"] == job["map_size"]
            and result["ticks"] == job["ticks"] and result["kit_scale"] == job.get("kit_scale", 1.0) and not result["frontier_raids"]
            and [row["island"] for row in result["islands"]] == list(job["islands"]))


def compare(args, workers, brains):
    path = args.out / "evaluation.json"
    if not path.exists():
        names, jobs = [], []
        islands = range(args.eval_seed, args.eval_seed + args.eval_islands)
        for name, checkpoint in brains.items():
            for kits in (1.0,) if args.brief else (1.0, 0.0):
                names.append(f"{name} 64 {'kits' if kits else 'no kits'}")
                jobs.append(dict(path=checkpoint, islands=islands[:args.eval_islands], map_size=64, ticks=args.eval_ticks,
                                 use_starter_kits=True, kit_scale=kits))
            if args.voice and name != "gen1" and not args.brief:
                names.append(f"{name} 64 silent")
                jobs.append(dict(path=checkpoint, islands=islands[:args.eval_islands], map_size=64, ticks=args.eval_ticks,
                                 use_starter_kits=True, voice=False))
            for map_size in (size for size, share in zip((96, 128), args.mix[1:]) if share):
                names.append(f"{name} {map_size} kits")
                jobs.append(dict(path=checkpoint, islands=islands[:args.eval_islands // 2], map_size=map_size,
                                 ticks=args.eval_ticks, use_starter_kits=True))
        known = [r for p in args.known_eval for r in json.loads(p.read_text()).values()]
        results = [next((r for r in known if _answers(r, job)), None) for job in jobs]
        missing = [i for i, r in enumerate(results) if r is None]
        for i, r in zip(missing, ev.evaluate_many([jobs[i] for i in missing], workers=workers)):
            results[i] = r
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(dict(zip(names, results))))
        partial.replace(path)
    evaluation = json.loads(path.read_text())
    acquired = {name: np.array([row["acquired_biomass"] for row in result["islands"]]) for name, result in evaluation.items()}
    rng = np.random.default_rng(0)
    for name, a in acquired.items():
        print(f"  {name:18s} mean {a.mean():6.0f} +- {1.96 * a.std(ddof=1) / len(a) ** 0.5:4.0f}  median {np.median(a):6.0f}  n={len(a)}")
    for name, result in evaluation.items():
        if result.get("forecast") and name.endswith(" kits") and not name.endswith("no kits"):
            f = result["forecast"]
            print(f"  {name:18s} foresaw {100 * f['explained']:.0f}% of what came on these new islands (knowing only the year: "
                  f"{100 * f['year_only']:.0f}%). Per year it expected {[round(x) if x is not None else None for x in f['expected']]}, "
                  f"real {[round(x) if x is not None else None for x in f['real']]}")
    pairs = [(f"{x} {m} kits", f"{y} {m} kits") for m in (64, 96, 128) for x, y in (("large", "gen1"), ("xl", "gen1"), ("xxl", "gen1"), ("xxl", "xl"))]
    pairs += [(f"{x} 64 kits", f"{x} 64 {y}") for x in brains for y in ("no kits", "silent")]
    for x, y in pairs:
        if x in acquired and y in acquired:
            d = acquired[x] - acquired[y]
            print(f"  LOS {_los(d, rng):5.1f}%  {x} over {y}: {d.mean():+.0f} +- {1.96 * d.std(ddof=1) / len(d) ** 0.5:.0f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="small results: checkpoints, training state and reports")
    p.add_argument("--shards", type=Path, required=True, help="recorded islands, about 1 MB each")
    p.add_argument("--islands", type=int, default=2560)
    p.add_argument("--mix", type=float, nargs=3, default=(0.6, 0.2, 0.2), help="shares of 64x64, 96x96 and 128x128 islands")
    p.add_argument("--pool", nargs="*", default=[], help="older recordings to train on as well, such as saves/v25_l_gen1/shards/g2_64_*.pt")
    p.add_argument("--voice", type=int, default=0, metavar="ROUNDS", help="let Cerebrates speak, and learn after each of this many rounds of recording")
    p.add_argument("--clones", type=int, default=0, help="copies of every game, two at a time, in which hives live a year in opposite ways")
    p.add_argument("--brief", action="store_true", help="only compare whole brains in the evaluation, not what kits and voices do")
    p.add_argument("--thoughts", type=int, default=2500)
    p.add_argument("--epochs", type=float, default=2.5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--sizes", nargs="+", default=["xxl"], choices=("large", "xl", "xxl"))
    p.add_argument("--distill", type=Path, nargs="*", default=[], help="folders of older shards on which L first copies the recorder")
    p.add_argument("--distill-steps", type=int, default=800)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--try-workers", type=int, nargs="+", default=[4, 8, 16, 24, 32])
    p.add_argument("--bench-seconds", type=float, default=15)
    p.add_argument("--eval-islands", type=int, default=128)
    p.add_argument("--eval-seed", type=int, default=20000, help="first island of the evaluation, never one that was recorded")
    p.add_argument("--known-eval", type=Path, nargs="*", default=[], help="older evaluation.json files whose results may be reused")
    p.add_argument("--eval-ticks", type=int, default=20000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.shards.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def status(stage, **more):
        partial = args.out / "status.partial"
        partial.write_text(json.dumps({"stage": stage, "minutes": round((time.time() - started) / 60, 1), **more}))
        partial.replace(args.out / "status.json")
        print(f"\n[{(time.time() - started) / 60:6.1f} min] {stage}", flush=True)

    try:
        status("choosing the number of workers")
        workers = choose_workers(args)
        status(f"recording with {workers} workers")
        shards, recorder = record(args, workers)
        shards += sorted(p for pattern in args.pool for p in Path().glob(pattern))
        brains = {"gen1": args.checkpoint}  # gen1 is the recorder in every comparison
        for size in args.sizes:
            status(f"training {size}")
            brains[size] = train(args, size, shards, recorder)
            if args.voice:
                status(f"{size} learns what to want")
                brains[size] = want(args, size, shards, brains[size])
            if args.clones:
                status(f"{size} learns from copied games")
                brains[size] = study(args, size, shards, brains[size])
        status("evaluating")
        torch.cuda.empty_cache()
        compare(args, workers, brains)
        status("done")
    except BaseException as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

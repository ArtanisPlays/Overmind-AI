"""From-scratch variable-island curriculum trainer (v20).

Mass-produces parallel small islands (default 64x64) with phase-decorrelated 5-year episodes
(20,000 ticks) optimizing exact conserved total biomass gained M(T_end) - M(0), then transfers
zero-shot to larger curriculum islands (96 -> 128 -> 192 -> 256).

Usage:
    python train_curriculum.py --size xl --map-size 64 --worlds 32 --ticks 80000
    python train_curriculum.py --size xxl --map-size 64 --worlds 32 --ticks 80000
    python train_curriculum.py --size xl --map-size 96 --worlds 24 --resume saves/v20_xl_64/latest.pt --ticks 80000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from overmind import brain as b, world as w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="xl", choices=("standard", "large", "xl", "xxl"))
    p.add_argument("--map-size", type=int, default=64, choices=(64, 96, 128, 160, 192, 256))
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--episode-ticks", type=int, default=b.EPISODE_TICKS)
    p.add_argument("--ticks", type=int, default=60000, help="Wall ticks to run (total world-ticks = ticks * worlds)")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume/transfer from")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--no-stagger", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir or (Path("saves") / f"v20_{args.size}_{args.map_size}")
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    metrics_path = out_dir / "metrics.jsonl"

    islands = [args.seed + 1009 * i for i in range(args.worlds)]
    hive = b.Hive(
        seed=args.seed,
        size=args.size,
        islands=islands,
        map_size=args.map_size,
        episode_ticks=args.episode_ticks,
        stagger_episodes=not args.no_stagger,
    )
    if args.resume is not None and args.resume.exists():
        hive.load(args.resume)
        print(f"Resumed/transferred brain from {args.resume}", flush=True)
    elif latest.exists() and args.resume is None:
        hive.load(latest)
        print(f"Resumed existing checkpoint {latest}", flush=True)

    params = sum(param.numel() for param in hive.brain.overmind.parameters())
    print(
        f"v20 Curriculum Training | size={args.size} ({params:,} params) | "
        f"map={args.map_size}x{args.map_size} ({hive.n_regions}x{hive.n_regions} regions) | "
        f"worlds={args.worlds} | horizon={args.episode_ticks:,}t | out={out_dir}",
        flush=True,
    )

    t_start = time.perf_counter()
    t_prev = t_start
    best_mean_gain = -1e9
    last_ep_idx = 0

    for step in range(1, args.ticks + 1):
        hive.tick()
        if step % args.log_every == 0 or step == args.ticks:
            now = time.perf_counter()
            dt = max(1e-6, now - t_prev)
            tps = args.log_every / dt if step % args.log_every == 0 else (step % args.log_every) / dt
            wtps = tps * args.worlds
            t_prev = now

            pops = [int(s.u_alive.sum()) for s in hive.worlds]
            workers = [int((s.u_alive & (s.u_kind == w.WORKER)).sum()) for s in hive.worlds]
            fighters = [int((s.u_alive & (s.u_kind == w.FIGHTER)).sum()) for s in hive.worlds]
            cerebs = [int(s.n_alive[1:].sum()) for s in hive.worlds]
            bios = [b.swarm_biomass(s) * 100.0 for s in hive.worlds]
            stores = [float(s.store[0]) for s in hive.worlds]
            sacks = [int(s.counters[w.CAMPS_SACKED]) for s in hive.worlds]

            new_gains = hive.completed_gains[last_ep_idx:]
            last_ep_idx = len(hive.completed_gains)
            recent_gains = hive.completed_gains[-32:]
            mean_ep_gain = float(np.mean(recent_gains)) if recent_gains else float("nan")
            max_ep_gain = float(np.max(recent_gains)) if recent_gains else float("nan")
            vram_gb = (torch.cuda.max_memory_reserved() / 1e9) if torch.cuda.is_available() else 0.0

            rec = {
                "step": step,
                "world_ticks": step * args.worlds,
                "elapsed_s": round(now - t_start, 1),
                "tps": round(tps, 1),
                "wtps": round(wtps, 0),
                "rounds": hive.rounds,
                "episodes": hive.episodes_done,
                "new_ep_count": len(new_gains),
                "ep_gain_mean32": round(mean_ep_gain, 2) if recent_gains else None,
                "ep_gain_max32": round(max_ep_gain, 2) if recent_gains else None,
                "live_bio_mean": round(float(np.mean(bios)), 2),
                "live_bio_max": round(float(np.max(bios)), 2),
                "store_mean": round(float(np.mean(stores)), 2),
                "pop_mean": round(float(np.mean(pops)), 1),
                "workers_mean": round(float(np.mean(workers)), 1),
                "fighters_mean": round(float(np.mean(fighters)), 1),
                "cerebs_mean": round(float(np.mean(cerebs)), 2),
                "sacks_sum": int(sum(sacks)),
                "hive_val_loss": round(float(hive.info.get("hive_value_loss", 0.0)), 4),
                "reg_val_loss": round(float(hive.info.get("reg_value_loss", 0.0)), 4),
                "forecast_loss": round(float(hive.info.get("forecast_loss", 0.0)), 4),
                "act_ent": round(float(hive.info.get("act_entropy", 0.0)), 3),
                "vram_gb": round(vram_gb, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            ep_str = f"5yrGain={mean_ep_gain:+6.1f} (max {max_ep_gain:+6.1f})" if recent_gains else "5yrGain=warming"
            print(
                f"t={step:6,d} ({step*args.worlds/1e6:5.2f}M wt) | {tps:5.1f} t/s ({wtps:5.0f} wt/s) | "
                f"ep={hive.episodes_done:3d} {ep_str} | "
                f"bio={np.mean(bios):5.1f} (st={np.mean(stores):4.1f}) pop={np.mean(pops):4.1f} "
                f"(W={np.mean(workers):4.1f} F={np.mean(fighters):3.1f} C={np.mean(cerebs):3.1f}) | "
                f"vL={rec['hive_val_loss']:.4f} rL={rec['reg_val_loss']:.4f} fL={rec['forecast_loss']:.4f} | "
                f"VRAM={vram_gb:.2f}G",
                flush=True,
            )

            if len(recent_gains) >= 16 and mean_ep_gain > best_mean_gain:
                best_mean_gain = mean_ep_gain
                hive.save(best_path)

        if step % args.save_every == 0 or step == args.ticks:
            hive.save(latest)

    print(f"Done! Saved {latest} (best 32-ep mean 5yr gain: {best_mean_gain:+.1f})", flush=True)


if __name__ == "__main__":
    main()

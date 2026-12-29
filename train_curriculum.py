"""From-scratch variable-island curriculum trainer (v21).

Mass-produces parallel small islands (default 64x64) with phase-decorrelated 5-year episodes
(20,000 ticks) optimizing exact cumulative NEW external biomass acquired over 5 years, with
individual Overmind counterfactual critics and strict defeat rules, then transfers zero-shot
to larger curriculum islands (96 -> 128 -> 192 -> 256).

Usage:
    python train_curriculum.py --size xl --map-size 64 --worlds 32 --ticks 80000
    python train_curriculum.py --size xl --map-size 64 --worlds 32 --resume saves/v21_xl_64/latest.pt --ticks 80000
    python train_curriculum.py --size xl --map-size 96 --worlds 24 --transfer saves/v21_xl_64/best.pt --ticks 80000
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
    p.add_argument("--ticks", type=int, default=60000, help="Additional wall ticks to run")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--resume", type=Path, default=None, help="Same-run full-state checkpoint to resume")
    p.add_argument("--transfer", type=Path, default=None, help="Brain-only checkpoint to transfer onto a new map")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=20000,
                   help="Evaluate frozen checkpoint on held-out islands for best.pt selection (0 disables)")
    p.add_argument("--eval-worlds", type=int, default=8, help="Number of held-out islands for frozen best.pt eval")
    p.add_argument("--eval-ticks", type=int, default=None, help="Ticks per frozen eval (default: --episode-ticks)")
    p.add_argument("--freeze-overmind", action="store_true",
                   help="Freeze Overmind macro trunk/laying/5yr-critics; train only COMA Q-critics, 5 template drone nets, and 3 Brood Cerebrate nets")
    p.add_argument("--cold-start-cerebrates", action="store_true",
                   help="Re-initialize all 3 Brood Cerebrate nets with zero-init silent heads before training")
    p.add_argument("--cold-start-drones", action="store_true",
                   help="Re-initialize all 5 morph-template drone reflex nets before training")
    p.add_argument("--no-stagger", action="store_true")
    args = p.parse_args()

    if args.resume is not None and args.transfer is not None:
        p.error("Cannot pass both --resume and --transfer; choose one explicitly.")
    if args.resume is not None and not args.resume.exists():
        p.error(f"--resume checkpoint does not exist: {args.resume}")
    if args.transfer is not None and not args.transfer.exists():
        p.error(f"--transfer checkpoint does not exist: {args.transfer}")

    out_dir = args.out_dir or (Path("saves") / f"v21_{args.size}_{args.map_size}")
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
    if args.transfer is not None:
        mode = hive.load(args.transfer, weights_only=True)
        print(f"Transferred brain weights from {args.transfer} onto fresh {args.map_size}x{args.map_size} islands (restore={mode})", flush=True)
    elif args.resume is not None:
        mode = hive.load(args.resume, weights_only=False, strict_resume=True)
        print(f"Resumed full state from {args.resume} (restore={mode}, episodes={hive.episodes_done}, rounds={hive.rounds})", flush=True)
    elif latest.exists():
        mode = hive.load(latest, weights_only=False, strict_resume=True)
        print(f"Resumed existing checkpoint {latest} (restore={mode}, episodes={hive.episodes_done}, rounds={hive.rounds})", flush=True)

    if args.cold_start_cerebrates:
        hive.brain.cold_start_cerebrates()
        print("Cold-started all 3 Brood Cerebrate nets (silent zero-init heads).", flush=True)
    if args.cold_start_drones:
        hive.brain.cold_start_drones()
        print("Cold-started all 5 morph-template drone reflex nets.", flush=True)
    if args.freeze_overmind:
        hive.freeze_overmind = True
        print("Freeze-Overmind mode ON: Overmind 5-year macro/values frozen; training COMA critics + 5 template drone nets + 3 Brood Cerebrates.", flush=True)

    params = sum(param.numel() for param in hive.brain.overmind.parameters())
    start_step = int(hive.trainer_meta.get("step", 0))
    best_mean_acq = float(hive.trainer_meta.get("best_mean_acq", -1e9))
    last_ep_idx = len(hive.completed_gains)
    print(
        f"v21 Curriculum Training | size={args.size} ({params:,} params) | "
        f"map={args.map_size}x{args.map_size} ({hive.n_regions}x{hive.n_regions} regions) | "
        f"worlds={args.worlds} | horizon={args.episode_ticks:,}t | start_step={start_step:,} | out={out_dir}",
        flush=True,
    )

    t_start = time.perf_counter()
    t_prev = t_start

    for local_step in range(1, args.ticks + 1):
        step = start_step + local_step
        hive.tick()
        if local_step % args.log_every == 0 or local_step == args.ticks:
            now = time.perf_counter()
            dt = max(1e-6, now - t_prev)
            n_dt = args.log_every if local_step % args.log_every == 0 else (local_step % args.log_every)
            tps = n_dt / dt
            wtps = tps * args.worlds
            t_prev = now

            pops = [int(s.u_alive.sum()) for s in hive.worlds]
            workers = [int((s.u_alive & (s.u_kind == w.WORKER)).sum()) for s in hive.worlds]
            fighters = [int((s.u_alive & (s.u_kind == w.FIGHTER)).sum()) for s in hive.worlds]
            cerebs = [int(s.n_alive[1:].sum()) for s in hive.worlds]
            acqs = [float(s.total_acquired[0]) for s in hive.worlds]
            bios = [b.swarm_biomass(s) * 100.0 for s in hive.worlds]
            stores = [float(s.store[0]) for s in hive.worlds]
            sacks = [int(s.counters[w.CAMPS_SACKED]) for s in hive.worlds]

            new_gains = hive.completed_gains[last_ep_idx:]
            last_ep_idx = len(hive.completed_gains)
            recent_acq = hive.completed_gains[-32:]
            recent_net = hive.completed_net_gains[-32:]
            mean_ep_acq = float(np.mean(recent_acq)) if recent_acq else float("nan")
            max_ep_acq = float(np.max(recent_acq)) if recent_acq else float("nan")
            mean_ep_net = float(np.mean(recent_net)) if recent_net else float("nan")
            vram_gb = (torch.cuda.max_memory_reserved() / 1e9) if torch.cuda.is_available() else 0.0

            rec = {
                "step": step,
                "world_ticks": step * args.worlds,
                "elapsed_s": round(now - t_start, 1),
                "tps": round(tps, 1),
                "wtps": round(wtps, 0),
                "rounds": hive.rounds,
                "episodes": hive.episodes_done,
                "defeats": hive.defeats,
                "new_ep_count": len(new_gains),
                "ep_acq_mean32": round(mean_ep_acq, 2) if recent_acq else None,
                "ep_acq_max32": round(max_ep_acq, 2) if recent_acq else None,
                "ep_net_mean32": round(mean_ep_net, 2) if recent_net else None,
                "live_acq_mean": round(float(np.mean(acqs)), 2),
                "live_bio_mean": round(float(np.mean(bios)), 2),
                "store_mean": round(float(np.mean(stores)), 2),
                "pop_mean": round(float(np.mean(pops)), 1),
                "workers_mean": round(float(np.mean(workers)), 1),
                "fighters_mean": round(float(np.mean(fighters)), 1),
                "cerebs_mean": round(float(np.mean(cerebs)), 2),
                "sacks_sum": int(sum(sacks)),
                "hive_val_loss": round(float(hive.info.get("hive_value_loss", 0.0)), 4),
                "reg_val_loss": round(float(hive.info.get("reg_value_loss", 0.0)), 4),
                "forecast_loss": round(float(hive.info.get("forecast_loss", 0.0)), 4),
                "drone_q_loss": round(float(hive.info.get("drone_q_loss", 0.0)), 4),
                "cereb_q_loss": round(float(hive.info.get("cereb_q_loss", 0.0)), 4),
                "act_ent": round(float(hive.info.get("act_entropy", 0.0)), 3),
                "vram_gb": round(vram_gb, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            ep_str = f"5yrAcq={mean_ep_acq:6.1f} (max {max_ep_acq:6.1f}, net {mean_ep_net:+5.1f})" if recent_acq else "5yrAcq=warming"
            print(
                f"t={step:6,d} ({step*args.worlds/1e6:5.2f}M wt) | {tps:5.1f} t/s ({wtps:5.0f} wt/s) | "
                f"ep={hive.episodes_done:3d} (def={hive.defeats}) {ep_str} | "
                f"acq={np.mean(acqs):5.1f} bio={np.mean(bios):5.1f} pop={np.mean(pops):4.1f} "
                f"(W={np.mean(workers):4.1f} F={np.mean(fighters):3.1f} C={np.mean(cerebs):3.1f}) | "
                f"vL={rec['hive_val_loss']:.4f} dQ={rec['drone_q_loss']:.4f} fL={rec['forecast_loss']:.4f} | "
                f"VRAM={vram_gb:.2f}G",
                flush=True,
            )

            hive.trainer_meta["step"] = step

        if local_step % args.save_every == 0 or local_step == args.ticks:
            hive.trainer_meta["step"] = step
            hive.trainer_meta["best_mean_acq"] = best_mean_acq
            hive.save(latest)

        if args.eval_every > 0 and (local_step % args.eval_every == 0 or local_step == args.ticks):
            from evaluate import evaluate as eval_frozen
            cand_path = out_dir / "_eval_candidate.pt"
            hive.save_brain(cand_path)
            eval_ticks = args.eval_ticks if args.eval_ticks is not None else (args.episode_ticks or b.EPISODE_TICKS)
            eval_islands = list(range(95000, 95000 + args.eval_worlds))
            ev = eval_frozen(cand_path, ticks=eval_ticks, islands=eval_islands, seed=7,
                             device=hive.device, map_size=args.map_size, episode_ticks=args.episode_ticks)
            cand_path.unlink(missing_ok=True)
            ev_mean = float(ev["mean_acquired_biomass"])
            ev_med = float(ev["median_acquired_biomass"])
            ev_def = float(ev["defeat_rate"]) * 100.0
            print(
                f"  [Frozen Eval t={step:,}] held-out {args.eval_worlds}w x {eval_ticks:,}t: "
                f"mean={ev_mean:.1f} med={ev_med:.1f} defeat={ev_def:.1f}%",
                flush=True,
            )
            if ev_mean > best_mean_acq:
                best_mean_acq = ev_mean
                hive.trainer_meta["best_mean_acq"] = best_mean_acq
                hive.trainer_meta["best_eval_step"] = step
                hive.save(best_path)
                print(f"  -> New best.pt promoted (held-out mean={ev_mean:.1f})", flush=True)

    print(f"Done! Saved {latest} (best held-out mean acquired: {best_mean_acq:.1f})", flush=True)


if __name__ == "__main__":
    main()

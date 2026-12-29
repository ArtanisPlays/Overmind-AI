"""Start the hive.

    uv run main.py                     continue the saved world, or begin a new one
    uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
    uv run main.py --brain FILE        drop an old brain snapshot into the current world
    uv run main.py --size xl           continue or start an independent 5M-parameter hive
    uv run main.py --headless 20000    live 20,000 ticks without a window, then save
"""

import argparse
import shutil
import time
from pathlib import Path

SAVES = Path(__file__).parent / "saves"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--brain", type=Path)
    parser.add_argument("--size", choices=("standard", "large", "xl", "xxl"),
                        help="Overmind size (inferred from --brain, otherwise standard)")
    parser.add_argument("--map-size", type=int, default=None, choices=(64, 96, 128, 160, 192, 256),
                        help="Curriculum island size in tiles (64..256, multiple of 16; inferred from save on resume)")
    parser.add_argument("--episode-ticks", type=int, default=20000,
                        help="Episode length in ticks (default 20,000 = 5 years; 0 disables auto-reset)")
    parser.add_argument("--headless", type=int, metavar="TICKS")
    parser.add_argument("--watch", action="store_true", help="inference-only mode (pauses hidden dreams, ~4x faster)")
    args = parser.parse_args()

    print("Waking the hive (the first start after a rules change compiles for up to a minute)...", flush=True)
    from overmind.brain import DREAMS, LOADABLE_VERSIONS, SAVE_VERSION, Hive, read_save_info, save_size, save_version

    size = args.size or "standard"
    if args.brain:
        if not args.brain.exists():
            parser.error(f"--brain checkpoint does not exist: {args.brain}")
        try:
            size = save_size(args.brain)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.size and args.size != size:
            parser.error(f"{args.brain} requires --size {size}")
    save_dir = SAVES if size == "standard" else SAVES / size
    latest = save_dir / "latest.pt"
    seed = args.seed if args.seed is not None else int(time.time()) % 100_000

    # Inspect existing save metadata before constructing Hive so resume never silently starts fresh.
    version = save_version(latest) if latest.exists() else None
    outdated = version is not None and version not in LOADABLE_VERSIONS
    will_resume = latest.exists() and not args.new and not outdated
    map_size = args.map_size if args.map_size is not None else 256
    dreams = DREAMS
    if will_resume:
        info = read_save_info(latest)
        if not info["has_worlds"]:
            parser.error(f"{latest} is a weights-only snapshot and cannot be resumed as a world; pass --new --brain {latest}")
        if args.map_size is not None and args.map_size != info["map_size"]:
            parser.error(
                f"Cannot resume {latest} (map_size={info['map_size']}) with --map-size {args.map_size}. "
                f"Pass --new to start a fresh {args.map_size}x{args.map_size} world."
            )
        map_size = info["map_size"]
        dreams = max(0, info["n_worlds"] - 1)

    hive = Hive(seed, size=size, dreams=dreams, map_size=map_size, episode_ticks=args.episode_ticks)
    params = sum(p.numel() for p in hive.brain.overmind.parameters())
    print(f"Overmind {size} ({params:,} parameters, map={map_size}x{map_size}, worlds={len(hive.worlds)}) · saves in {save_dir}")
    if latest.exists() and (args.new or outdated):
        name = {1: "splitting_hive", SAVE_VERSION: "world"}.get(version, f"hive_v{version}")
        backup = save_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
        if args.brain and args.brain.resolve() == latest.resolve():
            args.brain = backup
        latest.rename(backup)
        print(f"Previous world kept as {backup.name}")
        if outdated:
            print("It comes from an older kind of hive that can't run here, so a new one begins.")
        tag = {1: "v1-splitting-hive", 4: "v2-smart-drones", 5: "3af6854", 6: "9309554", 7: "1afb1ff", 8: "bcbc18f", 9: "e24d7d5", 10: "e536716", 11: "6364854", 12: "9322f74"}.get(version)
        if tag and outdated:
            print(f"To revisit it: git checkout {tag}, then rename the file back to latest.pt")
    elif will_resume:
        restore_mode = hive.load(latest, weights_only=False, strict_resume=True)
        if version < SAVE_VERSION:
            backup = save_dir / f"before_v{SAVE_VERSION}.pt"
            if not backup.exists():
                shutil.copy2(latest, backup)
            print(f"Upgraded v{version} -> v{SAVE_VERSION} in memory. Original save kept as {backup.name}")
        print(f"Continuing the saved world (restore={restore_mode}, tick={int(hive.world.clock[0]):,})")
    if args.watch:
        hive.set_learning(False)
        print("Watch mode: learning paused (~4x faster inference; saves on exit)")
    if args.brain:
        restore_mode = hive.load(args.brain, weights_only=True)
        print(f"Loaded brain weights from {args.brain} (restore={restore_mode})")

    if args.headless:
        start = time.perf_counter()
        for n in range(1, args.headless + 1):
            hive.tick()
            if n % 1000 == 0:
                rate = n / (time.perf_counter() - start)
                print(f"{n:7,} ticks   hive {hive.world.u_alive.sum():4d}   {rate:.0f} ticks/s", flush=True)
        hive.save(latest)
    else:
        from overmind.viewer import Viewer

        Viewer(hive, save_dir).run()


if __name__ == "__main__":
    main()

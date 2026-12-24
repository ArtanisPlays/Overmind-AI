"""Start the hive.

    uv run main.py                     continue the saved world, or begin a new one
    uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
    uv run main.py --brain FILE        drop an old brain snapshot into the current world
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
    parser.add_argument("--headless", type=int, metavar="TICKS")
    args = parser.parse_args()

    print("Waking the hive (the first start after a rules change compiles for up to a minute)...", flush=True)
    from overmind.brain import Hive

    latest = SAVES / "latest.pt"
    seed = args.seed if args.seed is not None else int(time.time()) % 100_000
    hive = Hive(seed)
    if latest.exists() and args.new:
        backup = SAVES / f"world_{time.strftime('%Y%m%d_%H%M%S')}.pt"
        latest.rename(backup)
        print(f"Previous world kept as {backup.name}")
    elif latest.exists():
        if hive.load(latest):
            backup = SAVES / f"before_migration_{time.time_ns()}.pt"
            shutil.copy2(latest, backup)
            print(f"Kept the original two-layer world as {backup.name}")
        print("Continuing the saved world")
    if args.brain:
        hive.load(args.brain)
        print(f"Loaded brain from {args.brain}")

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

        Viewer(hive, SAVES).run()


if __name__ == "__main__":
    main()

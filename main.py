"""Start the hive.

    uv run main.py                     continue the saved world, or begin a new one
    uv run main.py --new --seed 7      begin a new world (the old save is kept as a backup)
    uv run main.py --brain FILE        drop an old brain snapshot into the current world
    uv run main.py --headless 20000    live 20,000 ticks without a window, then save
"""

import argparse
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
    from overmind.brain import SAVE_VERSION, Hive, save_version

    latest = SAVES / "latest.pt"
    seed = args.seed if args.seed is not None else int(time.time()) % 100_000
    hive = Hive(seed)
    outdated = latest.exists() and save_version(latest) != SAVE_VERSION
    if latest.exists() and (args.new or outdated):
        version = save_version(latest)
        name = {1: "splitting_hive", SAVE_VERSION: "world"}.get(version, f"hive_v{version}")
        backup = SAVES / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
        latest.rename(backup)
        print(f"Previous world kept as {backup.name}")
        if outdated:
            print("It comes from an older kind of hive that can't run here, so a new one begins.")
        tag = {1: "v1-splitting-hive", 4: "v2-smart-drones", 5: "3af6854", 6: "9309554", 7: "1afb1ff", 8: "bcbc18f"}.get(version)
        if tag and outdated:
            print(f"To revisit it: git checkout {tag}, then rename the file back to latest.pt")
    elif latest.exists():
        hive.load(latest)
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

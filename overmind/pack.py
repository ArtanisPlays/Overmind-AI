"""Compress recordings that are already on disk, without loss.

    python -m overmind.pack saves/v25_l_gen1/shards

Every file is read back and compared before it replaces the original. The Overmind's voice is left out if no drone
could hear it, unless --keep-voice is given.
"""

import argparse
from pathlib import Path

import torch

from . import brain as b
from . import offline


def pack(path: Path, keep_voice: bool = False) -> tuple[int, int]:
    """Compress one recording in place. Returns its size before and after."""
    before = path.stat().st_size
    if "packed" in torch.load(path, map_location="cpu", weights_only=True, mmap=True):
        return before, before
    data = offline.load_shard(path)
    if not keep_voice and data.get("version", 0) >= 25 and not b.OVERMIND_DRONE_VOICE:
        data.pop("raw_voice", None)
    trial = path.with_suffix(".packed")
    offline.save_shard(trial, data)
    back = offline.load_shard(trial)
    if set(back) != set(data) or not all(
            torch.equal(value, back[name]) and value.dtype == back[name].dtype if torch.is_tensor(value) else value == back[name]
            for name, value in data.items()):
        trial.unlink()
        raise RuntimeError(f"{path} doesn't survive packing, so it was left alone")
    trial.replace(path)
    return before, path.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--keep-voice", action="store_true")
    args = p.parse_args()
    sizes = [pack(path, args.keep_voice) for folder in args.folders for path in sorted(folder.glob("*.pt"))]
    print(f"{len(sizes)} recordings: {sum(s[0] for s in sizes) / 1e9:.2f} GB -> {sum(s[1] for s in sizes) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

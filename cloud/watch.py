"""Start a session on a Colab VM and look after it from this computer.

    colab new -s sky-gpu --gpu G4
    python cloud/watch.py sky-gpu saves/v24_xl_gen1/awr.pt saves/v24_gen2

Checks in every 7 minutes, which also keeps Colab from reclaiming the VM, and copies new results to the output
folder. Stops the VM once everything is done and downloaded. After a failure the VM is left running for a look.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVERY = 7 * 60


def colab(*args, timeout=600):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1"}
    return subprocess.run(["colab", *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, env=env)


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def ping(session):
    result = colab("exec", "-s", session, "--timeout", 60, "-f", HERE / "ping.py", timeout=120)
    for line in result.stdout.splitlines():
        if line.startswith("PING "):
            return json.loads(line[5:])
    raise RuntimeError((result.stderr or result.stdout).strip()[-400:] or "no answer")


def fetch(session, files, folder, have):
    """Download files that are new or have changed. Returns the names that couldn't be fetched."""
    failed = []
    for name, (size, modified) in files.items():
        if have.get(name) == modified:
            continue
        part = folder / f"{name}.part"
        try:
            result = colab("download", "-s", session, f"/content/out/{name}", part, timeout=900)
            # A log or training state can change while it is copied. Finished files can't.
            if not part.exists() or (part.stat().st_size != size and name.endswith(".pt")):
                raise RuntimeError((result.stderr or result.stdout).strip()[-200:] or "incomplete")
            part.replace(folder / name)
            have[name] = modified
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            part.unlink(missing_ok=True)
            failed.append(name)
            say(f"couldn't download {name} ({size / 1e6:.0f} MB): {error}")
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--session-args", default="", help="passed on to session.py, e.g. '--islands 640 --sizes xl'")
    p.add_argument("--branch", default="parallel-rollouts")
    p.add_argument("--keep", action="store_true", help="don't stop the VM at the end")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    prepare = args.folder / "_prepare.py"
    prepare.write_text("import pathlib; pathlib.Path('/content/gen1').mkdir(exist_ok=True)\n")
    colab("exec", "-s", args.session, "-f", prepare)
    prepare.unlink()
    say("uploading the checkpoint")
    uploaded = colab("upload", "-s", args.session, args.checkpoint, "/content/gen1/awr.pt")
    if uploaded.returncode:
        sys.exit(f"Upload failed: {(uploaded.stderr or uploaded.stdout).strip()[-600:]}")
    say("installing and starting the session")
    started = colab("exec", "-s", args.session, "--timeout", 0, "--env", f"OVERMIND_ARGS={args.session_args}",
                    "--env", f"OVERMIND_BRANCH={args.branch}", "-f", HERE / "bootstrap.py", timeout=1800)
    print(started.stdout, flush=True)
    if started.returncode or "session" not in started.stdout:
        sys.exit(f"Start failed: {started.stderr.strip()[-1500:]}")

    have, misses, last_tries = {}, 0, 0
    time.sleep(60)
    while True:
        try:
            now, misses = ping(args.session), 0
        except (RuntimeError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            misses += 1
            say(f"no answer ({misses} in a row): {error}")
            if misses >= 5:
                sys.exit("Lost the VM. Start a new one and run this again: finished downloads are in the output folder.")
            time.sleep(60)
            continue
        status = now["status"] or {"stage": "starting"}
        say(f"{status['stage']} | {status.get('minutes', 0)} min | GPU {now['gpu']} | {now['shards']} shards")
        print("    " + "\n    ".join(now["log"][-6:]), flush=True)
        failed = fetch(args.session, now["files"], args.folder, have)
        if status["stage"] == "done" and not failed:
            if not args.keep:
                say("everything is here, stopping the VM")
                print(colab("stop", "-s", args.session).stdout, flush=True)
            return
        if status["stage"] == "done":
            last_tries += 1
            if last_tries == 3:
                sys.exit(f"Finished, but these files won't download: {failed}. The VM is still running and costs units.")
        if status["stage"] == "failed" or not now["alive"] and status["stage"] != "done":
            sys.exit(f"The session stopped: {status.get('error', 'the process is gone')}. The VM is still running and costs units.")
        time.sleep(EVERY)


if __name__ == "__main__":
    main()

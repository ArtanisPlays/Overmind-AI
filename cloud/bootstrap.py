"""Runs in the Colab kernel: installs the project and starts session.py detached from the notebook.

Safe to run again: it updates the code and continues the session, unless one is already running.
"""

import os
import shutil
import subprocess
from pathlib import Path

BRANCH = os.environ.get("OVERMIND_BRANCH", "parallel-rollouts")
REPO = "https://github.com/ArtanisPlays/Overmind-AI.git"
CODE, OUT, SHARDS = Path("/content/overmind"), Path("/content/out"), Path("/content/shards")
CHECKPOINT = Path("/content/gen1/awr.pt")


def sh(command, **options):
    print("$", command, flush=True)
    subprocess.run(command, shell=True, check=True, **options)


def running():
    pid = OUT / "session.pid"
    return pid.exists() and Path(f"/proc/{pid.read_text().strip()}/cmdline").exists()


OUT.mkdir(exist_ok=True)
if running():
    print("The session is already running.")
else:
    assert CHECKPOINT.exists(), f"upload the checkpoint to {CHECKPOINT} first"
    sh("nvidia-smi; nproc; free -g | head -2; df -h /content | tail -1")
    if CODE.exists():
        sh(f"git fetch -q --depth 1 origin {BRANCH} && git reset -q --hard FETCH_HEAD", cwd=CODE)
    else:
        sh(f"git clone -q --depth 1 --branch {BRANCH} {REPO} {CODE}")
    if shutil.which("uv") is None:
        sh("pip install -q uv")
    sh("uv sync --no-dev --frozen -q", cwd=CODE)
    sh(".venv/bin/python -c \"import torch; x = torch.ones(8, device='cuda'); "
       "print(torch.__version__, torch.cuda.get_device_name(), float(x.sum()))\"", cwd=CODE)
    command = [str(CODE / ".venv/bin/python"), "-u", "cloud/session.py", "--checkpoint", str(CHECKPOINT),
               "--out", str(OUT), "--shards", str(SHARDS), *os.environ.get("OVERMIND_ARGS", "").split()]
    with (OUT / "session.log").open("a") as log:
        process = subprocess.Popen(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    (OUT / "session.pid").write_text(str(process.pid))
    print(f"Started session {process.pid}")

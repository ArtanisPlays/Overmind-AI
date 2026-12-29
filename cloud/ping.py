"""Runs in the Colab kernel at every check-in: reports progress and what there is to download."""

import json
import subprocess
from pathlib import Path

OUT = Path("/content/out")
pid = OUT / "session.pid"
status = OUT / "status.json"
log = OUT / "session.log"
print("PING " + json.dumps({
    "alive": pid.exists() and Path(f"/proc/{pid.read_text().strip()}/cmdline").exists(),
    "status": json.loads(status.read_text()) if status.exists() else None,
    "gpu": subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader",
                          shell=True, capture_output=True, text=True).stdout.strip(),
    "shards": len(list(Path("/content/shards").glob("*.pt"))),
    "files": {p.name: [p.stat().st_size, p.stat().st_mtime] for p in sorted(OUT.iterdir())
              if p.suffix in (".pt", ".json", ".log")},
    "log": log.read_text(errors="replace").splitlines()[-12:] if log.exists() else [],
}))

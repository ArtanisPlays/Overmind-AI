import json
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "cloud"))
import watch


class FakeColab:
    """Plays back one ping per check-in. A ping of None is a dropped connection."""

    def __init__(self, pings, broken_downloads=()):
        self.pings, self.broken = list(pings), list(broken_downloads)
        self.calls, self.now = [], None

    def __call__(self, *args, timeout=600):
        args = [str(a) for a in args]
        self.calls.append(args)
        out = ""
        if args[0] == "exec" and args[-1].endswith("bootstrap.py"):
            out = "Started session 5"
        elif args[0] == "exec" and args[-1].endswith("ping.py"):
            self.now = self.pings.pop(0)
            if self.now is None:
                return CompletedProcess(args, 1, "", "connection lost")
            out = "noise\nPING " + json.dumps(self.now)
        elif args[0] == "download":
            name = args[3].rsplit("/", 1)[1]
            size = self.now["files"][name][0]
            if name in self.broken:
                self.broken.remove(name)
                size -= 1
            Path(args[4]).write_bytes(b"x" * size)
        return CompletedProcess(args, 0, out, "")


def ping(stage, files=None, alive=True, **status):
    return dict(alive=alive, status=dict(stage=stage, **status), gpu="50 %", shards=3, files=files or {}, log=["a", "b"])


def run(monkeypatch, tmp_path, fake):
    waits = []
    monkeypatch.setattr(watch, "colab", fake)
    monkeypatch.setattr(watch.time, "sleep", waits.append)
    monkeypatch.setattr(sys, "argv", ["watch.py", "gpu", "brain.pt", str(tmp_path / "results")])
    watch.main()
    return waits


def test_results_are_downloaded_once_and_the_vm_is_stopped(monkeypatch, tmp_path):
    fake = FakeColab([ping("recording"), None, ping("training xxl", {"xl.pt": [9, 1.0]}),
                      ping("done", {"xl.pt": [9, 1.0], "xxl.pt": [20, 2.0]}, alive=False),
                      ping("done", {"xl.pt": [9, 1.0], "xxl.pt": [20, 2.0]}, alive=False)], broken_downloads=["xxl.pt"])
    waits = run(monkeypatch, tmp_path, fake)
    assert waits.count(7 * 60) == 3
    fetched = [c[3].rsplit("/", 1)[1] for c in fake.calls if c[0] == "download"]
    assert fetched == ["xl.pt", "xxl.pt", "xxl.pt"]  # the truncated one is fetched again before the VM goes
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["xl.pt", "xxl.pt"]
    assert fake.calls[-1] == ["stop", "-s", "gpu"]


@pytest.mark.parametrize("pings, message", [
    ([ping("failed", error="RuntimeError: boom")], "boom"),
    ([ping("training xl", alive=False)], "process is gone"),
    ([None] * 5, "Lost the VM"),
    ([ping("done", {"xl.pt": [9, 1.0]}, alive=False)] * 3, "won't download"),
])
def test_trouble_is_reported_and_leaves_the_vm_alone(monkeypatch, tmp_path, pings, message):
    fake = FakeColab(pings, broken_downloads=["xl.pt"] * 3)
    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, tmp_path, fake)
    assert not any(call[0] == "stop" for call in fake.calls)

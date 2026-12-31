import ctypes
import sys
from pathlib import Path


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def forbid_efficiency_mode() -> bool:
    """Ask Windows to keep this process off the slow efficiency cores, where it likes to put programs without a window.

    Simulations run about 1.8x faster this way on a laptop with both kinds of cores.
    """
    if sys.platform != "win32":
        return False
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    full_speed = _PowerThrottling(1, 1, 0)  # control execution speed: never throttle it
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(full_speed), ctypes.sizeof(full_speed)))


forbid_efficiency_mode()


def forget_old_rules(folder=Path(__file__).parent):
    """Drop compiled code of other modules that is older than the rules in world.py.

    Numba only notices when a function's own file changes. But compiled code contains the rules it was built with, so
    after a change it would go on with the old ones.
    """
    changed = (folder / "world.py").stat().st_mtime
    for place in (folder / "__pycache__", folder.parent / "__pycache__"):
        for index in place.glob("*.nbi"):
            try:
                if not index.name.startswith("world.") and index.stat().st_mtime < changed:
                    index.unlink()
            except OSError:
                pass  # another process was faster


forget_old_rules()

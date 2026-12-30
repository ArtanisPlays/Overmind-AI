import ctypes
import sys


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

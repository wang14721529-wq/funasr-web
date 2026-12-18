"""Cross-platform process memory inspection and post-inference reclamation."""

from __future__ import annotations

import gc
import os
import sys
from typing import Any


def trim_working_set() -> bool:
    """Release inactive working-set pages back to the OS on Windows.

    On non-Windows platforms this is a safe no-op returning ``False``.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetProcessWorkingSetSize.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        k32.SetProcessWorkingSetSize.restype = wintypes.BOOL
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        return bool(
            k32.SetProcessWorkingSetSize(
                k32.GetCurrentProcess(),
                ctypes.c_void_p(-1),
                ctypes.c_void_p(-1),
            )
        )
    except Exception:
        return False


def mem_snapshot() -> dict[str, Any]:
    """Return a snapshot of process RAM (and CUDA VRAM if available) in MB."""
    out: dict[str, Any] = {}
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PMC),
                wintypes.DWORD,
            ]
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            counters = PMC()
            counters.cb = ctypes.sizeof(PMC)
            psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            out["ws_mb"] = round(counters.WorkingSetSize / 1048576, 1)
            out["peak_ws_mb"] = round(counters.PeakWorkingSetSize / 1048576, 1)
            out["commit_mb"] = round(counters.PrivateUsage / 1048576, 1)
            out["pagefile_mb"] = round(counters.PagefileUsage / 1048576, 1)
        except Exception as exc:
            out["error"] = str(exc)
    else:
        # POSIX fallback: read /proc/self/status on Linux or resource.getrusage.
        proc_status = "/proc/self/status"
        if os.path.isfile(proc_status):
            try:
                with open(proc_status, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            out["ws_mb"] = round(int(line.split()[1]) / 1024, 1)
                        elif line.startswith("VmHWM:"):
                            out["peak_ws_mb"] = round(int(line.split()[1]) / 1024, 1)
            except Exception:
                pass
        if "ws_mb" not in out:
            try:
                import resource

                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                # macOS reports bytes; Linux reports KiB.
                divisor = 1048576.0 if sys.platform == "darwin" else 1024.0
                out["peak_ws_mb"] = round(rss / divisor, 1)
            except Exception:
                pass

    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            out["cuda_alloc_mb"] = round(torch.cuda.memory_allocated() / 1048576, 1)
            out["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / 1048576, 1)
    except Exception:
        pass

    return out


def cleanup_after_task() -> None:
    """Reclaim Python objects, CUDA cache blocks, and Windows working-set pages."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    trim_working_set()

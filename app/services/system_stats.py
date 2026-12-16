"""CPU, memory and database readings for the Dashboard, using only the standard library.

CPU and memory work on Windows and Linux. Elsewhere, or if a reading fails, the values are None.
"""

import ctypes
import sqlite3
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from app.config import get_settings

SAMPLE_SECONDS = 0.3
UNKNOWN: Dict[str, Optional[float]] = {
    "cpu_percent": None, "memory_percent": None, "memory_total_gb": None, "app_memory_mb": None,
}


def _cpu_percent(read_times: Callable[[], Tuple[int, int]]) -> Optional[float]:
    """read_times returns (idle, total) counters. CPU use is the non-idle share between two readings."""
    idle_before, total_before = read_times()
    time.sleep(SAMPLE_SECONDS)
    idle_after, total_after = read_times()
    total = total_after - total_before
    if total <= 0:
        return None
    return min(100.0, max(0.0, 100 * (1 - (idle_after - idle_before) / total)))


def _windows() -> Dict[str, Optional[float]]:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def read_times() -> Tuple[int, int]:
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes failed")
        idle_t, kernel_t, user_t = ((t.dwHighDateTime << 32) + t.dwLowDateTime for t in (idle, kernel, user))
        return idle_t, kernel_t + user_t  # kernel time already includes idle time

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in
            ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
             "quota_peak_non_paged", "quota_non_paged", "pagefile", "peak_pagefile")]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(MemoryStatus)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("GlobalMemoryStatusEx failed")

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
    process = ProcessMemory()
    process.size = ctypes.sizeof(ProcessMemory)
    found = kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(process), process.size)

    return {
        "cpu_percent": _cpu_percent(read_times),
        "memory_percent": float(memory.load),
        "memory_total_gb": memory.total / 2**30,
        "app_memory_mb": process.working_set / 2**20 if found else None,
    }


def _linux() -> Dict[str, Optional[float]]:
    def read_times() -> Tuple[int, int]:
        values = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        return values[3] + values[4], sum(values)

    def kilobytes(path: str) -> Dict[str, int]:
        pairs = (line.split(":", 1) for line in Path(path).read_text().splitlines() if "kB" in line)
        return {name: int(value.split()[0]) for name, value in pairs}

    memory = kilobytes("/proc/meminfo")
    return {
        "cpu_percent": _cpu_percent(read_times),
        "memory_percent": 100 * (1 - memory["MemAvailable"] / memory["MemTotal"]),
        "memory_total_gb": memory["MemTotal"] / 2**20,
        "app_memory_mb": kilobytes("/proc/self/status")["VmRSS"] / 1024,
    }


def machine() -> Dict[str, Optional[float]]:
    """CPU and memory use right now, plus the memory used by this app."""
    try:
        if sys.platform == "win32":
            return _windows()
        if sys.platform.startswith("linux"):
            return _linux()
    except Exception:
        pass  # a dashboard tile is never worth an error page
    return dict(UNKNOWN)


QUERIES = [
    ("Run history", "checkpoints.sqlite",
     "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC LIMIT 20"),
    ("Approvals and emails", "audit.sqlite", "SELECT decision, COUNT(*) FROM approvals GROUP BY decision"),
]


def databases(repeats: int = 15) -> List[dict]:
    """Size of each SQLite database and how long a typical read takes right now (median)."""
    results = []
    for name, filename, query in QUERIES:
        path = get_settings().runtime_dir / filename
        if not path.exists():
            continue
        query_ms = None
        try:
            with closing(sqlite3.connect(path, timeout=2)) as db:
                times = []
                for _ in range(repeats):
                    started = time.perf_counter()
                    db.execute(query).fetchall()
                    times.append((time.perf_counter() - started) * 1000)
            query_ms = statistics.median(times)
        except sqlite3.Error:
            pass
        results.append({"name": name, "size_mb": path.stat().st_size / 2**20, "query_ms": query_ms})
    return results

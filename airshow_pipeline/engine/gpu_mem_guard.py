import os
import gc
import time
import threading
from contextlib import contextmanager

# ==============================================================================
# Cross-Platform GPU Execution Mutex & Adaptive VRAM / RAM Coordinator
# - Works natively on BOTH Linux (Docker / NVIDIA Container Toolkit via fcntl.flock
#   + /proc/meminfo) AND Windows (Kernel Named Mutex + GlobalMemoryStatusEx).
# - Auto-scales CuPy device pool cap to ~92-95% of ANY NVIDIA GPU (8GB RTX 4060,
#   12GB/16GB/24GB RTX 4090, 40GB/80GB A100) while preserving anti-spill headroom!
# ==============================================================================

_IS_WINDOWS = (os.name == "nt")
_LOCAL_THREAD_STATE = threading.local()

if _IS_WINDOWS:
    import ctypes
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_ABANDONED = 0x00000080
    _WAIT_TIMEOUT = 0x00000102

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
else:
    import fcntl


def get_ram_gb():
    """Return (avail_gb, total_gb, used_pct) cleanly on both Linux and Windows."""
    if _IS_WINDOWS:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        _kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        avail = ms.ullAvailPhys / (1024.0 ** 3)
        total = ms.ullTotalPhys / (1024.0 ** 3)
        return avail, total, float(ms.dwMemoryLoad)

    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except Exception:
        return 16.0, 32.0, 50.0
    total = max(total_kb / (1024.0 ** 2), 0.1)
    avail = avail_kb / (1024.0 ** 2)
    used_pct = max(0.0, min(100.0, (1.0 - avail / total) * 100.0))
    return avail, total, used_pct


def get_gpu_info():
    """Return multi-vendor GPU telemetry (NVIDIA CUDA, AMD ROCm, Intel/AMD OpenCL, or CPU)."""
    try:
        from . import device_backend as db
        be = db.detect_compute_backend()
        if be["backend"] in ("cuda", "rocm"):
            import cupy as cp
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            mp = cp.get_default_memory_pool()
            return {
                "available": True,
                "backend": be["backend"],
                "vendor": be["vendor"],
                "name": be["device_name"],
                "free_mb": round(free_b / (1024 ** 2), 1),
                "used_mb": round((total_b - free_b) / (1024 ** 2), 1),
                "total_mb": round(total_b / (1024 ** 2), 1),
                "pool_used_mb": round(mp.used_bytes() / (1024 ** 2), 1),
                "pool_total_mb": round(mp.total_bytes() / (1024 ** 2), 1),
            }
        if be["backend"] == "opencl":
            return {
                "available": True,
                "backend": "opencl",
                "vendor": be["vendor"],
                "name": be["device_name"],
                "free_mb": be["free_vram_mb"],
                "used_mb": 0.0,
                "total_mb": be["total_vram_mb"],
                "pool_used_mb": 0.0,
                "pool_total_mb": 0.0,
            }
        return {
            "available": False,
            "backend": "cpu",
            "vendor": be["vendor"],
            "name": be["device_name"],
            "free_mb": 0.0,
            "used_mb": 0.0,
            "total_mb": 0.0,
        }
    except Exception as exc:
        return {"available": False, "backend": "cpu", "error": str(exc)}


def wait_for_ram_headroom(min_free_gb=3.5, max_wait_s=60.0):
    t0 = time.time()
    while True:
        avail, _, _ = get_ram_gb()
        if avail >= min_free_gb:
            return avail
        gc.collect()
        if time.time() - t0 >= max_wait_s:
            return avail
        time.sleep(0.5)


def release_gpu_memory(cupy_mod=None, trim_pinned=True):
    if cupy_mod is None:
        try:
            import cupy as cupy_mod
        except Exception:
            gc.collect()
            return
    try:
        cupy_mod.cuda.Stream.null.synchronize()
    except Exception:
        pass
    try:
        cupy_mod.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    if trim_pinned:
        try:
            cupy_mod.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    gc.collect()


def get_dynamic_vram_cap_bytes(cupy_mod=None, target_util=0.95):
    """
    Dynamically compute the safe high-utilization VRAM cap for ANY NVIDIA GPU (6GB..80GB+)
    without ANY hardcoded GB values:
      - Targets ~95% of total device VRAM while preserving an anti-spill OS/driver margin
        (4% of total VRAM, clamped to [256 MiB, 640 MiB]), and never exceeds currently
        available free VRAM + blocks already owned by CuPy's memory pool!
    """
    if cupy_mod is None:
        import cupy as cupy_mod
    mp = cupy_mod.get_default_memory_pool()
    free_b, total_b = cupy_mod.cuda.runtime.memGetInfo()
    # Anti-spill safety margin scales proportionally with GPU size (320MB on 8GB, 640MB on 24GB+)
    margin_b = int(min(max(total_b * 0.04, 256 * 1024 ** 2), 640 * 1024 ** 2))
    target_b = int(total_b * float(target_util)) - int(min(total_b * 0.02, 256 * 1024 ** 2))
    avail_for_pool = free_b + mp.total_bytes() - margin_b
    cap_b = min(target_b, avail_for_pool)
    env_lim = os.environ.get("AIRSHOW_MAX_VRAM_GB", "").strip()
    if env_lim:
        cap_b = min(cap_b, int(float(env_lim) * (1024 ** 3)))
    env_util = os.environ.get("AIRSHOW_VRAM_TARGET_UTIL", "").strip()
    if env_util:
        cap_b = min(cap_b, int(total_b * float(env_util)))
    floor_b = min(int(total_b * 0.50), max(int(1.0 * (1024 ** 3)), avail_for_pool))
    return max(floor_b, cap_b)


def should_trim_vram_pool(cupy_mod=None, trim_ratio=0.84):
    """Return True when CuPy's cached pool exceeds trim_ratio of the GPU's live dynamic VRAM cap."""
    try:
        if cupy_mod is None:
            import cupy as cupy_mod
        mp = cupy_mod.get_default_memory_pool()
        lim = mp.get_limit()
        if lim <= 0:
            lim = get_dynamic_vram_cap_bytes(cupy_mod=cupy_mod)
        return mp.total_bytes() > int(lim * float(trim_ratio))
    except Exception:
        return False


def configure_cupy_vram_limit(max_vram_gb=None, cupy_mod=None, target_util=0.95):
    """
    Dynamically cap CuPy device memory pool to eat ~95% of whatever NVIDIA GPU is present
    without spilling into host shared RAM or triggering OOM.
    """
    if cupy_mod is None:
        try:
            import cupy as cupy_mod
        except Exception:
            return
    try:
        mp = cupy_mod.get_default_memory_pool()
        cap_b = get_dynamic_vram_cap_bytes(cupy_mod=cupy_mod, target_util=target_util)
        if max_vram_gb is not None:
            cap_b = min(cap_b, int(float(max_vram_gb) * (1024 ** 3)))
        mp.set_limit(size=int(cap_b))
    except Exception:
        pass


@contextmanager
def gpu_slot(max_vram_gb=None, min_free_ram_gb=3.0, release_on_exit=True, timeout_s=600.0):
    """Reentrant cross-process GPU mutex on both Linux (flock) and Windows (CreateMutexW)."""
    depth = getattr(_LOCAL_THREAD_STATE, "gpu_depth", 0)
    if depth > 0:
        _LOCAL_THREAD_STATE.gpu_depth = depth + 1
        try:
            yield
        finally:
            _LOCAL_THREAD_STATE.gpu_depth = depth
        return

    wait_for_ram_headroom(min_free_gb=min_free_ram_gb, max_wait_s=min(30.0, timeout_s))

    if _IS_WINDOWS:
        h_mutex = _kernel32.CreateMutexW(None, False, "Local\\AirshowPipeline_GPU_Slot")
        if not h_mutex:
            raise RuntimeError("Failed to create Windows GPU mutex")
        acquired = False
        try:
            t0 = time.time()
            while True:
                res = _kernel32.WaitForSingleObject(h_mutex, 2000)
                if res in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                    acquired = True
                    break
                if res == _WAIT_TIMEOUT:
                    if time.time() - t0 >= timeout_s:
                        raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for GPU slot")
                    continue
                raise RuntimeError(f"WaitForSingleObject failed: {res}")
            configure_cupy_vram_limit(max_vram_gb=max_vram_gb)
            _LOCAL_THREAD_STATE.gpu_depth = 1
            yield
        finally:
            _LOCAL_THREAD_STATE.gpu_depth = 0
            if release_on_exit:
                release_gpu_memory()
            if acquired:
                _kernel32.ReleaseMutex(h_mutex)
            _kernel32.CloseHandle(h_mutex)
    else:
        lock_path = os.environ.get("AIRSHOW_GPU_LOCK_PATH", "/tmp/airshow_pipeline_gpu.lock")
        fd = open(lock_path, "a+")
        acquired = False
        try:
            t0 = time.time()
            while True:
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.time() - t0 >= timeout_s:
                        raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for GPU slot")
                    time.sleep(0.25)
            configure_cupy_vram_limit(max_vram_gb=max_vram_gb)
            _LOCAL_THREAD_STATE.gpu_depth = 1
            yield
        finally:
            _LOCAL_THREAD_STATE.gpu_depth = 0
            if release_on_exit:
                release_gpu_memory()
            if acquired:
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            fd.close()

"""Runtime diagnostics and evidence from a single end-to-end video run.

Nothing in this module downloads models or treats missing CUDA as a CPU result.
CUDA memory values describe PyTorch's allocator, not total board consumption.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


def write_json_exclusive(path, value):
    """Publish a complete JSON file, refusing to replace any existing target."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".cinemarestore-report-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _tool_check(name):
    executable = shutil.which(name)
    result = {"available": False, "path": executable, "version": None}
    if executable is None:
        result["error"] = f"Install {name} and place it on PATH"
        return result
    try:
        version = subprocess.run([executable, "-version"], capture_output=True,
                                 text=True, timeout=15, check=True)
        result.update(available=True, version=version.stdout.splitlines()[0])
        if name == "ffmpeg":
            encoders = subprocess.run([executable, "-hide_banner", "-encoders"],
                                      capture_output=True, text=True, timeout=15, check=True)
            names = {line.split()[1] for line in encoders.stdout.splitlines()
                     if len(line.split()) >= 2 and len(line.split()[0]) == 6}
            result["required_encoders"] = {key: key in names for key in ("libx264", "aac")}
            result["lossless_encoders"] = {key: key in names for key in ("ffv1", "flac")}
            result["available"] = all(result["required_encoders"].values())
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        result["available"] = False
        result["error"] = str(error)
    return result


def _dependency_check(name):
    try:
        module = importlib.import_module(name)
        result = {"available": True, "version": getattr(module, "__version__", "unknown")}
        if name == "cv2":
            result["features"] = {
                "dis_optical_flow": hasattr(module, "DISOpticalFlow_create"),
                "tensorflow_dnn": hasattr(getattr(module, "dnn", None), "readNetFromTensorflow"),
            }
            # Bicubic and scene-fusion do not require a TensorFlow importer.
            # Record the optional FSRCNN capability without blocking CPU tools.
            result["available"] = result["features"]["dis_optical_flow"]
        return result
    except (ImportError, OSError, RuntimeError) as error:
        return {"available": False, "version": None, "error": str(error)}


def cuda_diagnostics():
    """Inspect an optional PyTorch installation without requiring it for CPU."""
    result = {"torch_installed": False, "available": False, "devices": []}
    try:
        torch = importlib.import_module("torch")
        result.update(torch_installed=True, torch_version=torch.__version__,
                      torch_cuda_version=torch.version.cuda)
        result["available"] = bool(torch.cuda.is_available())
        if result["available"]:
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                result["devices"].append({
                    "index": index, "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "compute_capability": [properties.major, properties.minor],
                })
    except (ImportError, OSError, RuntimeError) as error:
        result["available"] = False
        result["error"] = str(error)
    return result


def doctor(*, require_cuda=False):
    """Return observable prerequisites, without claiming restoration quality."""
    dependencies = {name: _dependency_check(name) for name in ("numpy", "scipy", "cv2")}
    executables = {name: _tool_check(name) for name in ("ffmpeg", "ffprobe")}
    cuda = cuda_diagnostics()
    python_supported = sys.version_info >= (3, 11)
    cpu_ready = python_supported and all(item["available"] for item in dependencies.values())
    cpu_ready = cpu_ready and all(item["available"] for item in executables.values())
    return {
        "schema_version": 1,
        "scope": "Installed execution prerequisites; no model, quality or GPU performance certification",
        "python": platform.python_version(), "platform": platform.platform(),
        "python_supported": python_supported, "dependencies": dependencies,
        "executables": executables, "cuda": cuda,
        "cpu_ready": bool(cpu_ready), "requires_cuda": require_cuda,
        "ready": bool(cpu_ready and (not require_cuda or cuda["available"])),
    }


def _peak_rss():
    """resource reports process-lifetime high water, not just this operation."""
    try:
        import resource
        factor = 1 if sys.platform == "darwin" else 1024
        return {"self_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor),
                "child_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * factor),
                "scope": "Process-lifetime high-water RSS; child maximum is not simultaneous aggregate RAM"}
    except (ImportError, OSError, ValueError):
        return {"self_peak_rss_bytes": None, "child_max_rss_bytes": None,
                "scope": "RSS measurement unavailable on this platform"}


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def profile_video(source, output, *, profile_path=None, vram_budget_gib=32.0,
                  device="cpu", method="bicubic", **run_options):
    """Run the actual video path once and save measured evidence atomically.

    Use a fresh CLI process for comparable RSS numbers. CUDA timing is
    synchronized and includes model loading, decoding, restoration and encoding.
    The budget gate covers PyTorch reserved memory, not all GPU driver memory.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if isinstance(vram_budget_gib, bool) or not math.isfinite(vram_budget_gib) or vram_budget_gib <= 0:
        raise ValueError("VRAM budget must be finite and positive")
    if device == "cuda" and method not in ("realesrgan-x2plus", "basicvsr-reds4-x2", "refiner-x2", "refiner-detail-x2"):
        raise ValueError("CUDA profiling requires a CUDA-capable restoration method")
    source, output = Path(source).resolve(), Path(output).resolve()
    profile_path = Path(profile_path).resolve() if profile_path else output.with_suffix(".profile.json")
    protected = {source, output, output.with_suffix(".report.json"), output.with_suffix(".frames.jsonl")}
    if profile_path in protected:
        raise ValueError("profile report must have a separate path from the video and its sidecars")
    if profile_path.exists():
        raise FileExistsError("profile report exists; choose a new output name")
    torch, cuda = None, None
    if device == "cuda":
        try:
            torch = importlib.import_module("torch")
        except ImportError as error:
            raise RuntimeError("CUDA profiling requires a compatible PyTorch installation") from error
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no CPU fallback or GPU measurement was made")
        torch.cuda.synchronize()
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        free_before, total = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        cuda = {"device_index": torch.cuda.current_device(), "device_name": properties.name,
                "total_memory_bytes": int(total), "free_memory_before_bytes": int(free_before),
                "allocated_before_bytes": int(torch.cuda.memory_allocated()),
                "reserved_before_bytes": int(torch.cuda.memory_reserved()),
                "torch_version": torch.__version__, "cuda_version": torch.version.cuda}
    # Import lazily so doctor/help remain usable when optional backends are absent.
    from restore_video import run
    started = time.perf_counter()
    restoration = run(source, output, method=method, device=device, **run_options)
    if torch is not None:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if cuda is not None:
        cuda.update(
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
            free_memory_after_bytes=int(torch.cuda.mem_get_info()[0]),
            budget_gib=float(vram_budget_gib),
            budget_bytes=int(vram_budget_gib * 1024 ** 3),
            scope="PyTorch allocator peaks; driver/context and other processes are excluded",
        )
        cuda["within_allocator_budget"] = cuda["peak_reserved_bytes"] <= cuda["budget_bytes"]
    report_file = output.with_suffix(".report.json")
    report = {
        "schema_version": 1, "status": "completed",
        "scope": "One actual end-to-end run including model load, decode, restoration and encode; no quality claim",
        "method": method, "device": device, "source_sha256": restoration["input_sha256"],
        "output_sha256": _sha256(output),
        "restoration_report_sha256": _sha256(report_file),
        "frames": restoration["frames"], "input_dimensions": restoration["input_dimensions"],
        "output_dimensions": restoration["output_dimensions"],
        "elapsed_seconds": elapsed,
        "end_to_end_frames_per_second": restoration["frames"] / max(elapsed, 1e-12),
        "rss": _peak_rss(), "cuda": cuda,
        "allocator_budget_passed": cuda["within_allocator_budget"] if cuda is not None else None,
        "python": platform.python_version(), "platform": platform.platform(),
        "model": restoration.get("model"),
    }
    write_json_exclusive(profile_path, report)
    return report

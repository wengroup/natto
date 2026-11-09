"""Timing and run records shared by the natto.ops benchmarks."""

import hashlib
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def time_step(run, device: torch.device, warmup: int, repeats: int) -> dict:
    """Time ``run``, each call bracketed by device synchronization.

    Returns:
        Warm-up times, the median, quartiles and minimum of the timed calls in ms,
        and on CUDA the peak memory of the timed calls, in total and above what was
        allocated before them.
    """
    warm = []
    for _ in range(warmup):
        sync(device)
        t = time.perf_counter()
        run()
        sync(device)
        warm.append(time.perf_counter() - t)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(repeats):
        sync(device)
        t = time.perf_counter()
        run()
        sync(device)
        times.append(time.perf_counter() - t)

    out = dict(
        warmup_ms=[1e3 * t for t in warm],
        median_ms=1e3 * statistics.median(times),
        q1_ms=1e3 * np.percentile(times, 25),
        q3_ms=1e3 * np.percentile(times, 75),
        min_ms=1e3 * min(times),
        repeats=repeats,
    )
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        out.update(peak_mib=peak / 2**20, temporary_peak_mib=(peak - base) / 2**20)

    return out


def source_state(path: Path) -> dict:
    """The code under a directory, committed or not.

    Returns:
        ``path``, git ``head`` and ``branch``, whether the tree under ``path`` is
        ``dirty``, and ``diff_sha256``, a hash of its uncommitted changes (tracked
        and untracked, ignored files excluded). The git entries are None outside a
        git repository.
    """

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, check=True
        ).stdout

    state = dict(path=str(path), head=None, branch=None, dirty=None, diff_sha256=None)
    try:
        head = git("rev-parse", "HEAD").decode().strip()
        branch = git("rev-parse", "--abbrev-ref", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary", "--no-ext-diff", "--", ".")
        others = git("ls-files", "--others", "--exclude-standard", "-z", "--", ".")
    except (OSError, subprocess.CalledProcessError):
        return state

    untracked = sorted(name for name in others.split(b"\0") if name)
    digest = hashlib.sha256(diff)
    for name in untracked:
        digest.update(name + b"\0")
        digest.update((path / name.decode()).read_bytes())

    return dict(
        path=str(path),
        head=head,
        branch=branch,
        dirty=bool(diff or untracked),
        diff_sha256=digest.hexdigest(),
    )


def environment(device: torch.device) -> dict:
    import natto

    env = dict(
        natto=dict(
            version=getattr(natto, "__version__", None),
            **source_state(Path(natto.__file__).parent),
        ),
        # the benchmark scripts themselves: workloads, timing and memory accounting
        benchmark=source_state(Path(__file__).resolve().parent),
        torch=torch.__version__,
        python=platform.python_version(),
        host=platform.node(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count(),
        device=str(device),
    )
    if device.type == "cuda":
        env.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        )

    return env

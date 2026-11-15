"""Explicit GPU execution settings and portable, compatibility-checked profiles.

Use ``gpu_execution`` around the forward and backward workload to apply a manual
schedule or saved profile. No timing, compilation search or profile writes occur
in this context. Missing or incompatible entries use the ordinary defaults.
"""

import hashlib
import json
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import torch


@dataclass(frozen=True)
class TritonSchedule:
    """Supported Triton launch settings, independent of model parameters.

    Args:
        block_f: Channels per tile: 16, 32 or 64.
        num_warps: Warps per program: 1, 2 or 4.
        shared_events: Events reduced per shared output row: 32, 64 or 128.
        algorithm: ``default`` follows the operator strategy; ``direct`` or
            ``harmonic`` overrides it where harmonic reuse is applicable.
            ``receiver`` experimentally groups indexed g outputs; other outputs
            use direct execution. Group preparation is included in the call.
    """

    block_f: int = 32
    num_warps: int = 1
    shared_events: int = 64
    algorithm: str = "default"

    def __post_init__(self):
        _validate(
            self,
            dict(
                block_f=(16, 32, 64), num_warps=(1, 2, 4), shared_events=(32, 64, 128)
            ),
        )


@dataclass(frozen=True)
class TileLangSchedule:
    """Supported TileLang tile and thread settings.

    Args:
        block_e: Ordinary events per tile: 1, 4 or 8.
        block_f: Channels per tile: 32 or 64.
        threads: Threads per block: 64 or 128; at least block_f so every reduced
            channel has a physical writer.
        shared_events: Events reduced per shared output row: 16, 32 or 64.
        algorithm: ``default``, ``direct``, ``harmonic`` or ``receiver``, as in
            TritonSchedule. Receiver groups use block_e incoming events per tile.
    """

    block_e: int = 4
    block_f: int = 32
    threads: int = 128
    shared_events: int = 32
    algorithm: str = "default"

    def __post_init__(self):
        _validate(
            self,
            dict(
                block_e=(1, 4, 8),
                block_f=(32, 64),
                threads=(64, 128),
                shared_events=(16, 32, 64),
            ),
        )
        if self.threads < self.block_f:
            raise ValueError("threads must cover every reduced channel")


class GPUProfile:
    """Saved schedules for matching devices, software and contraction workloads.

    Use ``load`` for an existing JSON profile, then pass it to ``gpu_execution``.
    Hits and misses count dispatch decisions; incompatible environments count as
    misses. Profiles contain no learned parameters and never trigger tuning.
    """

    def __init__(self):
        self.entries = {}
        self._keys = {}
        self.environments = {}
        self.hits = self.misses = 0

    @classmethod
    def load(cls, path):
        """Load and validate a JSON profile.

        Args:
            path: Profile filename.

        Returns:
            A profile ready for explicit application.

        Raises:
            ValueError: For an unsupported schema or invalid schedule.
        """
        data = json.loads(Path(path).read_text())
        if data.get("schema") != 1:
            raise ValueError("unsupported GPU profile schema")
        profile = cls()
        profile.environments = data["environments"]
        for entry in data["entries"]:
            key = entry["key"]
            schedule = _schedule_type(key["backend"])(**entry["schedule"])
            profile.entries[_digest(key)] = (key, schedule)

        return profile

    def save(self, path):
        """Atomically save schedules and their compatibility metadata as JSON.

        Args:
            path: Destination filename; an existing file is replaced.
        """
        path = Path(path)
        data = dict(
            schema=1,
            environments=self.environments,
            entries=[dict(key=k, schedule=asdict(s)) for k, s in self.entries.values()],
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            json.dump(data, f, indent=2)
            f.write("\n")
        temporary.replace(path)

    def _select(self, backend, op, out, tensors):
        digest, key = self._key(backend, op, out, tensors)
        entry = self.entries.get(digest)
        if entry is not None:
            self.hits += 1

            return entry[1]
        self.misses += 1

        return DEFAULTS[backend]

    def _key(self, backend, op, out, tensors):
        from natto.ops.fused import SLOTS, Rows

        like = next(iter(tensors.values()))
        slots = []
        for name in SLOTS:
            slot = op.slots[name]
            mode = slot.rows if isinstance(slot.rows, Rows) else "indexed"
            tensor = tensors.get(name)
            layout = (
                None
                if tensor is None
                else (
                    tuple(tensor.shape[1:]),
                    tuple(sorted(range(tensor.ndim), key=lambda i: tensor.stride(i))),
                    tuple(s == 0 for s in tensor.stride()),
                )
            )
            slots.append((mode, slot.channel, _size_bucket(slot.num_rows), layout))
        signature = (
            backend,
            like.device,
            like.dtype,
            op.table.fingerprint,
            op.default_harmonic,
            bool(op.table.harmonic),
            out,
            _size_bucket(op.num_events),
            tuple(slots),
        )
        if signature not in self._keys:
            key = _workload_key(backend, op, out, tensors)
            self._keys[signature] = (_digest(key), key)

        return self._keys[signature]


@contextmanager
def gpu_execution(*, profile=None, triton=None, tilelang=None):
    """Apply GPU settings to the enclosed forward and derivative workload.

    Args:
        profile: GPUProfile or JSON filename. Missing entries fall back to defaults.
        triton: Optional TritonSchedule; overrides the profile for Triton.
        tilelang: Optional TileLangSchedule; overrides the profile for TileLang.

    Yields:
        The loaded profile, or None. Inspect its hit/miss counts if desired.

    Raises:
        TypeError: If a manual schedule has the wrong backend type.
        NotImplementedError: When a specialized fixed-schedule frame kernel is
            reached under a relevant manual setting or profile.
    """
    for value, cls in ((triton, TritonSchedule), (tilelang, TileLangSchedule)):
        if value is not None and not isinstance(value, cls):
            raise TypeError(f"expected {cls.__name__}")
    if profile is not None and not isinstance(profile, GPUProfile):
        profile = GPUProfile.load(profile)
    token = _ACTIVE.set(_Execution(profile, dict(triton=triton, tilelang=tilelang)))
    try:
        yield profile
    finally:
        _ACTIVE.reset(token)


def _selected_schedule(backend, op, out, tensors):
    policy = _ACTIVE.get() or op._execution
    if policy is None:
        return DEFAULTS[backend]

    return policy._select(backend, op, out, tensors)


def _require_default_execution(backend, op):
    # Match ordinary dispatch, including a policy captured for later backward.
    policy = _ACTIVE.get() or op._execution
    if policy is None:
        return
    if isinstance(policy, _Execution):
        if policy.profile is None and policy.manual[backend] is None:
            return
    raise NotImplementedError(
        "so2 rotation and output kernels use fixed schedules; manual "
        "GPU settings, profiles and calibration are unsupported for these stages. "
        "Run so2 without an execution policy or select the fused strategy."
    )


def _prepare_harmonic():
    # Active profiles/tuning may select harmonic reuse, independently of the
    # operator's default. A separate prepared table avoids altering that default.
    return _ACTIVE.get() is not None


def _use_harmonic(schedule, op):
    return schedule.algorithm == "harmonic" or (
        schedule.algorithm == "default" and op.default_harmonic
    )


def _use_receiver(schedule, op, out):
    return (
        schedule.algorithm == "receiver"
        and out == "g"
        and isinstance(op.slots[out].rows, torch.Tensor)
    )


def _receiver_groups(op):
    # Metadata belongs to this autograd graph, never a process-wide graph cache.
    # Preserve original event indices so edge inputs and their gradients retain
    # their original order. Reuse the same permutation in higher derivatives.
    groups = getattr(op, "_receiver_groups", None)
    if groups is None:
        rows = op.slots["g"].rows
        permutation = torch.argsort(rows, stable=True)
        boundaries = torch.arange(op.slots["g"].num_rows + 1, device=rows.device)
        offsets = torch.searchsorted(rows[permutation], boundaries)
        groups = permutation, offsets
        op._receiver_groups = groups

    return groups


def _workload_key(backend, op, out, tensors):
    from natto.ops.fused import SLOTS, Rows

    like = next(iter(tensors.values()))
    environment = _device_environment(backend, like.device.index)
    slots = []
    for name in SLOTS:
        slot = op.slots[name]
        rows = slot.rows
        mode = (
            "identity"
            if rows is Rows.IDENTITY
            else "shared"
            if rows is Rows.SINGLE
            else "indexed"
        )
        tensor = tensors.get(name)
        layout = (
            None
            if tensor is None
            else dict(
                dimensions=list(tensor.shape[1:]),
                stride_order=sorted(range(tensor.ndim), key=lambda i: tensor.stride(i)),
                broadcast=[s == 0 for s in tensor.stride()],
            )
        )
        slots.append(
            dict(
                name=name,
                mode=mode,
                channel=slot.channel,
                rows=_size_bucket(slot.num_rows),
                layout=layout,
            )
        )

    return dict(
        backend=backend,
        environment=_digest(environment),
        dtype=str(like.dtype),
        table=op.table.fingerprint,
        output=out,
        default_harmonic=op.default_harmonic,
        harmonic_available=bool(op.table.harmonic),
        events=_size_bucket(op.num_events),
        slots=slots,
    )


def _size_bucket(size):
    return 0 if size == 0 else 1 if size <= 1024 else 2 if size <= 32768 else 3


@lru_cache(maxsize=None)
def _device_environment(backend, device):
    properties = torch.cuda.get_device_properties(device)
    return dict(
        backend=backend,
        gpu=properties.name,
        capability=[properties.major, properties.minor],
        multiprocessors=properties.multi_processor_count,
        memory=properties.total_memory,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        compiler=version(backend),
        revision=_kernel_revision(),
    )


@lru_cache(maxsize=1)
def _kernel_revision():
    root = Path(__file__).parent
    names = (
        "gpu.py",
        "fused.py",
        "fused_plans.py",
        "triton/kernels.py",
        "triton/harmonic.py",
        "tilelang/kernels.py",
        "tilelang/harmonic.py",
        "tilelang/receiver.py",
    )

    return hashlib.sha256(
        b"".join((root / name).read_bytes() for name in names)
    ).hexdigest()


def _schedule_type(backend):
    if backend not in ("triton", "tilelang"):
        raise ValueError(f"GPU schedule backend must be triton or tilelang: {backend}")

    return TritonSchedule if backend == "triton" else TileLangSchedule


def _validate(schedule, choices):
    for name, allowed in choices.items():
        value = getattr(schedule, name)
        if type(value) is not int or value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}")
    algorithms = ("default", "direct", "harmonic", "receiver")
    if schedule.algorithm not in algorithms:
        raise ValueError(f"algorithm must be one of {algorithms}")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class _Execution:
    def __init__(self, profile, manual):
        self.profile, self.manual = profile, manual

    def _select(self, backend, op, out, tensors):
        if self.manual[backend] is not None:
            return self.manual[backend]
        if self.profile is not None:
            return self.profile._select(backend, op, out, tensors)

        return DEFAULTS[backend]


DEFAULTS = dict(triton=TritonSchedule(), tilelang=TileLangSchedule())
_ACTIVE = ContextVar("natto_gpu_execution", default=None)

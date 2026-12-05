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
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import torch


@dataclass(frozen=True)
class TritonSchedule:
    """Supported Triton launch settings, independent of model parameters.

    Args:
        atomic_order: "acq_rel" (unchanged default) or experimental "relaxed".
            Controls accumulation ordering; GPU scope and atomicity are unchanged.
        block_f: Channels per tile: 16, 32 or 64.
        num_warps: Warps per program: 1, 2 or 4.
        shared_events: Events reduced per shared output row: 32, 64 or 128.
        shared_output_partition: ``serial`` (default) or ``component`` to give
            each shared channelled weight-output component its own program.
            Requires explicit direct or generated arithmetic; other slots are
            unchanged. Composes with atomic or two-stage weight reduction.
        weight_reduction: ``atomic`` or opt-in ``two_stage`` for shared,
            channelled weight outputs. Two stages use direct or generated partial contractions
            and a CUDA sum; a single event block retains ordinary execution.
        contraction: ``default`` follows the operator strategy; ``direct``,
            ``harmonic_first`` or ``generated`` selects contraction arithmetic.
            Harmonic-ineligible slots and two-stage harmonic weight outputs
            use direct arithmetic.
        message_reduction: ``atomic`` or ``receiver_grouped`` for indexed g outputs.
            receiver_segmented uses generated arithmetic on eight receiver-sorted
            edges per tile for channelled indexed g outputs.
            Receiver grouping currently requires explicit ``direct`` arithmetic;
            other output slots retain ordinary accumulation.
    """

    atomic_order: str = "acq_rel"
    block_f: int = 32
    num_warps: int = 1
    shared_events: int = 64
    shared_output_partition: str = "serial"
    contraction: str = "default"
    message_reduction: str = "atomic"
    weight_reduction: str = "atomic"

    def __post_init__(self):
        _validate(
            self,
            dict(
                block_f=(16, 32, 64), num_warps=(1, 2, 4), shared_events=(32, 64, 128)
            ),
        )
        if self.atomic_order not in ("acq_rel", "relaxed"):
            raise ValueError("atomic_order must be acq_rel or relaxed")
        if self.shared_output_partition not in ("serial", "component"):
            raise ValueError("shared_output_partition must be serial or component")
        if self.shared_output_partition == "component" and self.contraction not in (
            "direct",
            "generated",
        ):
            raise ValueError(
                "component partition requires direct or generated contraction"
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
        weight_reduction: ``atomic`` or ``two_stage``, as in TritonSchedule.
        contraction: As in TritonSchedule.
        message_reduction: As in TritonSchedule. Receiver groups use block_e
            incoming events per tile.
        receiver_output_group: Maximum consecutive output components per block for
            generated, atomically accumulated edge messages. Defaults to one.
        weight_layout: ``default`` or experimental ``channel_contiguous`` storage
            for channelled, per-event weight outputs. Logical shapes are unchanged;
            shared weights and other output slots retain their ordinary layout.
    """

    block_e: int = 4
    block_f: int = 32
    threads: int = 128
    shared_events: int = 32
    contraction: str = "default"
    message_reduction: str = "atomic"
    weight_reduction: str = "atomic"
    weight_layout: str = "default"
    receiver_output_group: int = 1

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
        if (
            type(self.receiver_output_group) is not int
            or self.receiver_output_group < 1
        ):
            raise ValueError("receiver_output_group must be a positive integer")
        if self.receiver_output_group > 1 and (
            self.contraction != "generated"
            or self.message_reduction == "receiver_grouped"
        ):
            raise ValueError("output grouping requires generated edge messages")
        if self.weight_layout not in ("default", "channel_contiguous"):
            raise ValueError("weight_layout must be default or channel_contiguous")
        if self.threads < self.block_f:
            raise ValueError("threads must cover every reduced channel")


class FixedGPUProfile:
    """Select a fixed schedule by output slot, independently of graph and model size.

    Args:
        backend: Triton or TileLang backend selected by the model.
        base: Schedule used for ordinary contractions.
        event_weight: Overrides for channelled per-event weight outputs.
        shared_weight: Overrides for channelled shared weight outputs.
    """

    def __init__(self, backend, base, event_weight=None, shared_weight=None):
        self.backend = backend
        schedule = _schedule_type(backend)
        self.base = schedule(**base)
        self.event_weight = replace(self.base, **(event_weight or {}))
        self.shared_weight = replace(self.base, **(shared_weight or {}))

    def _select(self, backend, op, out, tensors):
        from natto.ops.fused import Rows

        if backend != self.backend:
            return DEFAULTS[backend]
        if out == "w" and op.slots[out].channel:
            if op.slots[out].rows is Rows.IDENTITY:
                return self.event_weight
            if op.slots[out].rows is Rows.SINGLE:
                return self.shared_weight

        return self.base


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
        if data.get("schema") != 2:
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
            schema=2,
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
            _weight_output_layout(backend, op, out),
            _size_bucket(op.num_events),
            tuple(slots),
        )
        if signature not in self._keys:
            key = _workload_key(backend, op, out, tensors)
            self._keys[signature] = (_digest(key), key)

        return self._keys[signature]


def gpu_execution_active() -> bool:
    """Return whether the caller has supplied an execution policy in this context."""
    return _ACTIVE.get() is not None


@contextmanager
def gpu_execution(*, profile=None, triton=None, tilelang=None):
    """Apply GPU settings to the enclosed forward and derivative workload.

    Args:
        profile: FixedGPUProfile, saved GPUProfile, or JSON filename. Missing
            entries in saved profiles fall back to defaults.
        triton: Optional TritonSchedule; overrides the profile for Triton.
        tilelang: Optional TileLangSchedule; overrides the profile for TileLang.

    Yields:
        The active profile, or None. Saved GPUProfile instances track hits and misses.

    Raises:
        TypeError: If a manual schedule has the wrong backend type.
        NotImplementedError: When a specialized fixed-schedule frame kernel is
            reached under a relevant manual setting or profile.
    """
    for value, cls in ((triton, TritonSchedule), (tilelang, TileLangSchedule)):
        if value is not None and not isinstance(value, cls):
            raise TypeError(f"expected {cls.__name__}")
    if profile is not None and not isinstance(profile, (FixedGPUProfile, GPUProfile)):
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


@dataclass(frozen=True)
class _ResolvedExecution:
    contraction: str
    receiver: bool
    two_stage: bool
    segmented: bool
    harmonic_groups: object = None


def _resolve_execution(schedule, op, out):
    """Resolve slot eligibility once for both backends, without tensor operations.

    Harmonic requests use direct arithmetic for ineligible slots and two-stage
    weight outputs. Receiver grouping applies only to indexed g outputs; weight
    reduction applies only to shared channelled w outputs spanning several tiles.
    """
    from natto.ops.fused import Rows

    arithmetic = schedule.contraction
    if arithmetic == "default":
        arithmetic = "harmonic_first" if op.default_harmonic else "direct"
    two_stage = (
        schedule.weight_reduction == "two_stage"
        and out == "w"
        and op.slots[out].rows is Rows.SINGLE
        and op.slots[out].channel
        and op.slots[out].num_rows == 1
        and op.num_events > schedule.shared_events
    )
    receiver = (
        schedule.message_reduction == "receiver_grouped"
        and out == "g"
        and isinstance(op.slots[out].rows, torch.Tensor)
    )
    groups = None
    if arithmetic == "harmonic_first":
        groups = None if two_stage else op.harmonic_groups(out)
        if groups is None:
            arithmetic = "direct"

    segmented = (
        schedule.message_reduction == "receiver_segmented"
        and out == "g"
        and op.slots[out].channel
        and isinstance(op.slots[out].rows, torch.Tensor)
    )

    return _ResolvedExecution(arithmetic, receiver, two_stage, segmented, groups)


@dataclass
class _ReceiverLayout:
    rows: torch.Tensor
    version: int | None
    num_rows: int
    order: torch.Tensor
    offsets: torch.Tensor | None = None


def _receiver_layout(op):
    slot = op.slots["g"]
    rows = slot.rows
    # Inference tensors have no mutation counter. Rebuild their layout on use.
    version = None if torch.is_inference(rows) else rows._version
    cached = getattr(op, "_receiver_layout", None)
    if (
        version is not None
        and cached is not None
        and cached.rows is rows
        and cached.version == version
        and cached.num_rows == slot.num_rows
    ):
        return cached
    layout = _ReceiverLayout(
        rows, version, slot.num_rows, torch.argsort(rows, stable=True)
    )
    op._receiver_layout = layout if version is not None else None

    return layout


def _receiver_order(op):
    return _receiver_layout(op).order


def _receiver_groups(op):
    layout = _receiver_layout(op)
    if layout.offsets is None:
        boundaries = torch.arange(layout.num_rows + 1, device=layout.rows.device)
        layout.offsets = torch.searchsorted(layout.rows[layout.order], boundaries)

    return layout.order, layout.offsets


def _weight_output_layout(backend, op, out):
    # Older profiles did not distinguish these two writes. Keep unaffected
    # keys stable and require a fresh measurement for the ambiguous entries.
    slot = op.slots["w"]
    if (
        backend == "triton"
        and out == "w"
        and slot.channel
        and isinstance(slot.rows, torch.Tensor)
        and not op.slots["y"].channel
    ):
        return (
            "channel_contiguous"
            if op.channel_contiguous_weight_grad
            else "component_contiguous"
        )

    return None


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

    key = dict(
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
    layout = _weight_output_layout(backend, op, out)
    if layout is not None:
        key["output_layout"] = layout

    return key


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
        "codegen.py",
        "triton/generated.py",
        "triton/segmented.py",
        "tilelang/generated.py",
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
    if schedule.weight_reduction not in ("atomic", "two_stage"):
        raise ValueError("weight_reduction must be atomic or two_stage")
    arithmetics = ("default", "direct", "harmonic_first", "generated")
    if schedule.contraction not in arithmetics:
        raise ValueError(f"contraction must be one of {arithmetics}")
    if schedule.message_reduction not in (
        "atomic",
        "receiver_grouped",
        "receiver_segmented",
    ):
        raise ValueError("unknown message_reduction")
    if (
        schedule.message_reduction == "receiver_segmented"
        and schedule.contraction != "generated"
    ):
        raise ValueError("receiver_segmented requires generated contraction")
    if (
        schedule.message_reduction == "receiver_grouped"
        and schedule.contraction != "direct"
    ):
        raise ValueError("receiver reduction currently requires contraction='direct'")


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

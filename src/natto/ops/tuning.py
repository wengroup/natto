"""Explicit, bounded schedule searches for fused GPU contractions.

The tuning context observes the workload the caller actually executes, including
backward and double backward. It checks each encountered contraction against a
float64 PyTorch reference, measures eligible schedules, and saves a reusable
profile. Normal execution never enters this search.
"""

import copy
import json
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch

from natto.ops.gpu import (
    _ACTIVE,
    DEFAULTS,
    GPUProfile,
    _device_environment,
    _digest,
)


@contextmanager
def tune_gpu(path, *, warmup=3, repeats=10):
    """Tune the enclosed float32 forward/backward workload and save its profile.

    Args:
        path: New JSON profile filename. Candidate timings and rejection reasons
            are written alongside it to ``<path>.trials.jsonl``.
        warmup: Untimed calls per candidate after its validation/compilation.
        repeats: Timed calls per candidate; at least three.

    Yields:
        GPUProfile containing the selected settings. Include first and second
        derivatives in the workload to tune their contractions too. Missing
        contraction profiles fall back to ordinary defaults when applied later.

    Raises:
        FileExistsError: If either output already exists.
        ValueError: For invalid measurement settings or non-float32 GPU inputs.
        RuntimeError: If no candidate passes the numerical checks.
        NotImplementedError: When the workload reaches a fixed-schedule frame
            kernel. Its rotation and output stages do not support calibration.
    """
    path = Path(path)
    trials = Path(str(path) + ".trials.jsonl")
    if path.exists() or trials.exists():
        raise FileExistsError(f"tuning outputs already exist: {path}")
    if warmup < 1 or repeats < 3:
        raise ValueError("tuning needs at least one warmup and three repeats")
    tuner = _Tuner(path, trials, warmup, repeats)
    token = _ACTIVE.set(tuner)
    completed = False
    try:
        yield tuner
        completed = True
    finally:
        _ACTIVE.reset(token)
        tuner.save(path)
    if completed and not tuner.entries:
        raise RuntimeError(
            "tuning workload contained no nonempty fused GPU contractions"
        )


class _Tuner(GPUProfile):
    def __init__(self, path, trials, warmup, repeats):
        super().__init__()
        self.path, self.trials = path, trials
        self.warmup, self.repeats = warmup, repeats

    def _select(self, backend, op, out, tensors):
        digest, key = self._key(backend, op, out, tensors)
        if digest in self.entries:
            return self.entries[digest][1]
        like = next(iter(tensors.values()))
        if like.dtype != torch.float32:
            raise ValueError("GPU tuning uses float32; float64 is reference-only")
        environment = _device_environment(backend, like.device.index)
        self.environments[_digest(environment)] = environment
        start = time.perf_counter()
        sample, inputs = _sample(op, tensors)
        from natto.ops.fused import TorchBackend

        reference_op, reference_inputs = _reference_sample(sample, inputs)
        reference = TorchBackend(chunk=2**18).contract(
            reference_op, out, reference_inputs
        )
        del reference_op, reference_inputs
        reference_ms = 1000 * (time.perf_counter() - start)
        candidates = _candidates(backend, op, out)
        accepted = []
        for schedule in candidates:
            record = dict(
                key=key,
                schedule=asdict(schedule),
                reference_ms=reference_ms,
                events=op.num_events,
                rows={s: v.num_rows for s, v in op.slots.items()},
                input_shapes={s: list(v.shape) for s, v in tensors.items()},
            )
            setup = time.perf_counter()
            try:
                value = _launch(backend, sample, out, inputs, schedule)
                torch.cuda.synchronize(like.device)
                record.update(_errors(value, reference))
                record["setup_ms"] = 1000 * (time.perf_counter() - setup)

                # Every launch allocates a freshly zeroed output; atomic sums
                # cannot leak from validation or an earlier timed invocation.
                def run():
                    return _launch(backend, op, out, tensors, schedule)

                for _ in range(self.warmup):
                    run()
                torch.cuda.synchronize(like.device)
                samples = []
                torch.cuda.reset_peak_memory_stats(like.device)
                base = torch.cuda.memory_allocated(like.device)
                for _ in range(self.repeats):
                    before = time.perf_counter()
                    run()
                    torch.cuda.synchronize(like.device)
                    samples.append(1000 * (time.perf_counter() - before))
                record.update(
                    status="passed",
                    samples_ms=samples,
                    median_ms=statistics.median(samples),
                    temporary_peak_bytes=torch.cuda.max_memory_allocated(like.device)
                    - base,
                )
                accepted.append((record["median_ms"], schedule))
            except Exception as error:
                record.update(
                    status="rejected",
                    error=f"{type(error).__name__}: {error}",
                    setup_ms=1000 * (time.perf_counter() - setup),
                )
            with self.trials.open("a") as file:
                file.write(json.dumps(record) + "\n")
        if not accepted:
            raise RuntimeError(f"no validated GPU schedule for {backend}/{out}")
        best = min(accepted, key=lambda value: value[0])[1]
        self.entries[digest] = (key, best)
        self.save(self.path)

        return best


def _launch(backend, op, out, tensors, schedule):
    if backend == "triton":
        from natto.ops.triton.kernels import contract
    else:
        from natto.ops.tilelang.kernels import contract

    return contract(op, out, tensors, schedule=schedule)


def _candidates(backend, op, out):
    from natto.ops.fused import Rows

    default = DEFAULTS[backend]
    shared = op.slots[out].rows is Rows.SINGLE
    if backend == "triton":
        alternate = (
            replace(default, shared_events=32)
            if shared
            else replace(default, block_f=64, num_warps=2)
        )
    else:
        alternate = (
            replace(default, shared_events=16)
            if shared
            else replace(default, block_e=8)
        )
    arithmetics = (
        ("direct", "harmonic_first")
        if op.harmonic_groups(out) is not None
        else ("direct",)
    )

    return [
        replace(s, contraction=a) for s in (default, alternate) for a in arithmetics
    ]


def _sample(op, tensors):
    """Bound reference events while preserving input strides and row modes."""
    from natto.ops.fused import Rows, Slot

    events = min(op.num_events, 137)
    slots, inputs = {}, {}
    for name, slot in op.slots.items():
        if slot.rows is Rows.SINGLE:
            rows, count = Rows.SINGLE, 1
        elif slot.rows is Rows.IDENTITY:
            rows, count = Rows.IDENTITY, events
        else:
            rows, count = slot.rows[:events], slot.num_rows
            if name not in tensors:
                # Outputs have no input strides to preserve. Compact their row
                # labels while retaining indexed reduction and repeated rows.
                selected, rows = torch.unique(rows, sorted=True, return_inverse=True)
                count = selected.numel()
        slots[name] = Slot(rows, count, slot.channel)
        if name in tensors:
            value = tensors[name].detach()
            # Prefix views preserve exact strides, including broadcast/overlap.
            # Keep indexed buffers and their row numbers intact: gathering rows
            # would pack the input and validate a different kernel layout.
            inputs[name] = value[:events] if rows is Rows.IDENTITY else value
    sample = copy.copy(op)
    sample.slots, sample.num_events = slots, events

    return sample, inputs


def _reference_sample(sample, tensors):
    """Compact touched rows before promotion; candidate inputs remain untouched."""
    from natto.ops.fused import Rows, Slot

    slots, inputs = {}, {}
    for name, slot in sample.slots.items():
        value = tensors.get(name)
        if isinstance(slot.rows, Rows):
            slots[name] = slot
        else:
            selected, rows = torch.unique(slot.rows, sorted=True, return_inverse=True)
            slots[name] = Slot(rows, selected.numel(), slot.channel)
            if value is not None:
                value = value.index_select(0, selected)
        if value is not None:
            inputs[name] = value.double()
    reference = copy.copy(sample)
    reference.slots = slots
    reference.table = copy.deepcopy(sample.table).double()

    return reference, inputs


def _errors(value, reference):
    # Same bounds as the existing float32 GPU operator acceptance tests.
    value = value.detach().double()
    if not torch.isfinite(value).all() or not torch.isfinite(reference).all():
        raise ValueError("nonfinite candidate or reference")
    if not value.numel():
        return dict(relative_l2=0.0, relative_peak=0.0)
    error = value - reference
    peak = reference.abs().max()
    if peak == 0:
        if error.abs().max() > 1e-6:
            raise ValueError("zero-reference absolute error exceeds 1e-6")

        return dict(relative_l2=0.0, relative_peak=0.0)
    l2, maximum = (
        (error.norm() / reference.norm()).item(),
        (error.abs().max() / peak).item(),
    )
    if max(l2, maximum) > 5e-6:
        raise ValueError(f"float32 error exceeds 5e-6: L2={l2}, peak={maximum}")

    return dict(relative_l2=l2, relative_peak=maximum)

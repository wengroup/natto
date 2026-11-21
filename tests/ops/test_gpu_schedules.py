"""Execution profile reuse, safe fallback and GPU schedule correctness."""

import json
from dataclasses import replace

import pytest
import torch

from natto.ops import (
    GPUProfile,
    TileLangSchedule,
    TritonSchedule,
    gpu,
    gpu_execution,
    tune_gpu,
)
from natto.ops.fused import Contraction, Rows, Slot, TermTable, TorchBackend


def test_profile_roundtrip_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gpu, "_device_environment", lambda backend, device: {"gpu": "one"}
    )
    table = TermTable([(0, 0, 0, 0, 1)], dict(q=1, a=1, b=1, c=1))

    def workload(events):
        slots = {s: Slot(Rows.IDENTITY, events) for s in ("g", "x", "w", "y")}
        op = Contraction(table, events, slots, TorchBackend())
        values = {s: torch.ones(events, 3, 1) for s in ("x", "w", "y")}

        return op, values

    op, values = workload(31)
    profile = GPUProfile()
    key = gpu._workload_key("triton", op, "g", values)
    schedule = TritonSchedule(
        block_f=64,
        num_warps=2,
        contraction="generated",
        shared_output_partition="component",
    )
    profile.entries[gpu._digest(key)] = (key, schedule)
    path = tmp_path / "profile.json"
    profile.save(path)
    loaded = GPUProfile.load(path)
    op, values = workload(137)
    with gpu_execution(profile=loaded):
        assert gpu._selected_schedule("triton", op, "g", values) == schedule
        with gpu_execution(triton=TritonSchedule()):
            assert gpu._selected_schedule("triton", op, "g", values) == TritonSchedule()
        assert gpu._selected_schedule("triton", op, "g", values) == schedule
        # An uncovered graph-size range falls back without adding a profile entry.
        large, tensors = workload(1025)
        assert gpu._selected_schedule("triton", large, "g", tensors) == TritonSchedule()
    assert gpu._selected_schedule("triton", op, "g", values) == TritonSchedule()
    assert len(loaded.entries) == 1
    monkeypatch.setattr(
        gpu, "_device_environment", lambda backend, device: {"gpu": "two"}
    )
    incompatible = GPUProfile.load(path)
    with gpu_execution(profile=incompatible):
        assert gpu._selected_schedule("triton", op, "g", values) == TritonSchedule()
    assert incompatible.hits == 0 and incompatible.misses == 1


def test_profile_distinguishes_indexed_weight_output_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "_device_environment", lambda *_: {"gpu": "one"})
    table = TermTable([(0, 0, 0, 0, 1)], dict(q=1, a=1, b=1, c=1))
    slots = dict(
        g=Slot(Rows.IDENTITY, 2),
        x=Slot(Rows.IDENTITY, 2),
        y=Slot(Rows.IDENTITY, 2, channel=False),
        w=Slot(torch.zeros(2, dtype=torch.long), 1),
    )
    op = Contraction(table, 2, slots, TorchBackend())
    values = dict(g=torch.ones(2, 3, 1), x=torch.ones(2, 3, 1), y=torch.ones(2, 1))
    profile = GPUProfile()
    for flag, block in ((False, 16), (True, 64)):
        op.channel_contiguous_weight_grad = flag
        digest, key = profile._key("triton", op, "w", values)
        profile.entries[digest] = (key, TritonSchedule(block_f=block))
    path = tmp_path / "layouts.json"
    profile.save(path)
    loaded = GPUProfile.load(path)
    for flag, block in ((True, 64), (False, 16)):
        op.channel_contiguous_weight_grad = flag
        assert loaded._select("triton", op, "w", values).block_f == block


def test_schedule_layout_constraints():
    with pytest.raises(ValueError):
        TritonSchedule(block_f=48)
    with pytest.raises(ValueError):
        TileLangSchedule(threads=32, block_f=64)
    with pytest.raises(TypeError):
        with gpu_execution(triton=TileLangSchedule()):
            pass


def test_calibration_preserves_strided_inputs():
    from natto.ops.tuning import _sample

    events = 200
    table = TermTable([(0, 0, 0, 0, 1), (0, 1, 1, 1, -0.5)], dict(q=1, a=2, b=2, c=2))
    slots = dict(
        g=Slot(Rows.IDENTITY, events),
        x=Slot(torch.arange(events) % 17, 17),
        w=Slot(Rows.IDENTITY, events),
        y=Slot(Rows.SINGLE, 1),
    )
    op = Contraction(table, events, slots, TorchBackend())
    values = dict(
        x=torch.arange(17 * 16.0).reshape(17, 2, 8).transpose(1, 2),
        w=torch.arange(events * 16.0).reshape(events, 2, 8).transpose(1, 2),
        y=torch.ones(1, 1, 2).expand(1, 8, 2),
    )
    sample, inputs = _sample(op, values)
    assert sample.num_events == 137
    for name, value in values.items():
        assert inputs[name].stride() == value.stride()
        assert inputs[name].data_ptr() == value.data_ptr()
    assert inputs["w"].stride() == (16, 1, 8)
    expected = op("g", **values)[:137]
    torch.testing.assert_close(sample("g", **inputs), expected)


def test_calibration_reference_bounds_indexed_storage():
    from natto.ops.tuning import _reference_sample, _sample

    events, rows = 200, 10000
    table = TermTable([(0, 0, 0, 0, 1), (0, 1, 1, 1, -0.5)], dict(q=1, a=2, b=2, c=2))
    indices = 9000 + torch.arange(events) % 10
    slots = dict(
        g=Slot(indices, rows),
        x=Slot(indices, rows),
        w=Slot(Rows.IDENTITY, events),
        y=Slot(Rows.SINGLE, 1),
    )
    op = Contraction(table, events, slots, TorchBackend())
    values = dict(
        x=torch.arange(rows * 16.0).reshape(rows, 2, 8).transpose(1, 2),
        w=torch.ones(events, 8, 2),
        y=torch.ones(1, 8, 2),
    )
    sample, inputs = _sample(op, values)
    reference, promoted = _reference_sample(sample, inputs)
    assert sample.slots["g"].num_rows == reference.slots["g"].num_rows == 10
    assert reference.slots["x"].num_rows == promoted["x"].shape[0] == 10
    assert all(slot.num_rows <= 137 for slot in reference.slots.values())
    assert sum(t.numel() for t in promoted.values()) <= (137 + 10 + 1) * 16
    assert inputs["x"].data_ptr() == values["x"].data_ptr()
    assert inputs["x"].stride() == (16, 1, 8)
    torch.testing.assert_close(
        sample("g", **inputs).double(), reference("g", **promoted)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_manual_schedule_derivatives(backend):
    pytest.importorskip(backend)
    from .test_gpu_contraction import _check_contraction_slots

    schedules = dict(
        triton=TritonSchedule(block_f=16, num_warps=4, shared_events=128),
        tilelang=TileLangSchedule(block_e=8, block_f=64, threads=64, shared_events=64),
    )
    for arithmetic in ("direct", "harmonic_first"):
        with gpu_execution(
            **{backend: replace(schedules[backend], contraction=arithmetic)}
        ):
            _check_contraction_slots(torch.float32, True, backend, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_tuned_profile_derivatives(tmp_path, backend, monkeypatch):
    pytest.importorskip(backend)
    from natto.ops import tuning

    from .test_gpu_contraction import _check_contraction_slots

    candidates, launch = tuning._candidates, tuning._launch

    def with_bad_candidate(name, op, out):
        return [gpu.DEFAULTS[name], *candidates(name, op, out)]

    def corrupt_candidate(name, op, out, tensors, schedule):
        result = launch(name, op, out, tensors, schedule)
        if schedule.contraction == "default":
            return result + 1e6

        return result

    monkeypatch.setattr(tuning, "_candidates", with_bad_candidate)
    monkeypatch.setattr(tuning, "_launch", corrupt_candidate)
    path = tmp_path / "profile.json"
    with tune_gpu(path, warmup=1, repeats=3) as profile:
        _check_contraction_slots(torch.float32, True, backend, True)
    assert {key["output"] for key, _ in profile.entries.values()} == {
        "g",
        "x",
        "w",
        "y",
    }
    loaded = GPUProfile.load(path)
    with gpu_execution(profile=loaded):
        _check_contraction_slots(torch.float32, True, backend, True)
    assert loaded.hits and loaded.misses == 0
    trials = [
        json.loads(line)
        for line in path.with_name(path.name + ".trials.jsonl").read_text().splitlines()
    ]
    assert any(row["status"] == "rejected" for row in trials)
    assert all(
        schedule.contraction != "default" for _, schedule in loaded.entries.values()
    )


@pytest.mark.parametrize("schedule_type", [TritonSchedule, TileLangSchedule])
def test_independent_reductions_and_arithmetic(schedule_type):
    # Both backends reject unavailable compositions before launching any work.
    for arithmetic in ("default", "harmonic_first", "generated"):
        with pytest.raises(ValueError):
            schedule_type(contraction=arithmetic, message_reduction="receiver_grouped")
    table = TermTable([(0, 0, 0, 0, 1)], dict(q=1, a=1, b=1, c=1))
    events = 137
    slots = dict(
        g=Slot(torch.arange(events) % 31, 31),
        x=Slot(Rows.IDENTITY, events),
        w=Slot(Rows.SINGLE, 1),
        y=Slot(Rows.IDENTITY, events, channel=False),
    )
    op = Contraction(table, events, slots, TorchBackend())
    schedule = schedule_type(
        contraction="direct",
        message_reduction="receiver_grouped",
        weight_reduction="two_stage",
    )
    message = gpu._resolve_execution(schedule, op, "g")
    weights = gpu._resolve_execution(schedule, op, "w")
    assert message.receiver and not message.two_stage
    assert weights.two_stage and not weights.receiver
    generated = gpu._resolve_execution(
        schedule_type(contraction="generated", weight_reduction="two_stage"), op, "w"
    )
    assert generated.contraction == "generated" and generated.two_stage
    harmonic = gpu._resolve_execution(
        schedule_type(contraction="harmonic_first", weight_reduction="two_stage"),
        op,
        "w",
    )
    assert harmonic.contraction == "direct" and harmonic.two_stage


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("contraction", ["direct", "harmonic_first", "generated"])
@pytest.mark.parametrize("shared_y", [False, True])
def test_relaxed_atomic_derivatives(contraction, shared_y):
    """Relaxed accumulation preserves every output slot and two derivatives."""
    pytest.importorskip("triton")
    from .test_gpu_contraction import _check_contraction_slots

    with gpu_execution(
        triton=TritonSchedule(contraction=contraction, atomic_order="relaxed")
    ):
        _check_contraction_slots(torch.float32, shared_y, "triton", True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("contraction", ["direct", "harmonic_first", "generated"])
@pytest.mark.parametrize("shared_y", [False, True])
def test_channel_contiguous_weight_derivatives(contraction, shared_y):
    """Per-edge weight layout preserves all slots and higher derivatives."""
    pytest.importorskip("tilelang")
    from .test_gpu_contraction import _check_contraction_slots

    with gpu_execution(
        tilelang=TileLangSchedule(
            contraction=contraction, weight_layout="channel_contiguous"
        )
    ):
        _check_contraction_slots(
            torch.float32, shared_y, "tilelang", True, weight_rows=Rows.IDENTITY
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_receiver_derivatives():
    """A partial final component group preserves the message and its derivatives."""
    pytest.importorskip("tilelang")
    from .test_gpu_contraction import _check_contraction_slots

    schedule = TileLangSchedule(contraction="generated", receiver_output_group=2)
    with gpu_execution(tilelang=schedule):
        _check_contraction_slots(
            torch.float32, False, "tilelang", True, indexed_output=True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("contraction", ["direct", "generated"])
@pytest.mark.parametrize("reduction", ["atomic", "two_stage"])
def test_component_partition_derivatives(contraction, reduction):
    """Component ownership preserves partial tiles, unused outputs and two VJPs."""
    pytest.importorskip("triton")
    from .test_gpu_contraction import _check_contraction_slots

    with gpu_execution(
        triton=TritonSchedule(
            contraction=contraction,
            shared_output_partition="component",
            shared_events=32,
            weight_reduction=reduction,
            atomic_order="relaxed",
        )
    ):
        _check_contraction_slots(torch.float32, False, "triton", False)

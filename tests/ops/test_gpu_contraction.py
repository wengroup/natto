"""GPU contraction checks shared by Triton and TileLang."""

import copy

import pytest
import torch

from natto.ops.fused import (
    INDEX,
    SLOTS,
    Contraction,
    Rows,
    Slot,
    TermTable,
    TorchBackend,
    select_backend,
)

from .helpers import check_gpu_precision


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_radial_weight_gradient_retained_graph():
    """A spatial contraction must support repeated force queries on one graph."""
    pytest.importorskip("triton")
    table = TermTable(
        [(0, 0, 0, 0, 1.0), (1, 0, 0, 1, -0.5)], dict(q=2, a=1, b=1, c=2)
    ).cuda()
    pairs = torch.tensor([1, 0, 0, 1, 2], device="cuda")
    slots = dict(
        g=Slot(Rows.IDENTITY, 5),
        x=Slot(Rows.IDENTITY, 5),
        w=Slot(pairs, 3),
        y=Slot(Rows.IDENTITY, 5, channel=False),
    )
    op = Contraction(table, 5, slots, select_backend("triton"))
    x = torch.randn(5, 32, 1, device="cuda", requires_grad=True)
    y = torch.randn(5, 2, device="cuda", requires_grad=True)
    w = torch.randn(3, 2, 32, device="cuda", requires_grad=True)
    output = op("g", x=x, y=y, w=w.transpose(1, 2))
    reference = x.squeeze(-1) * (
        w[pairs, 0] * y[:, 0:1] - 0.5 * w[pairs, 1] * y[:, 1:2]
    )
    expected = torch.autograd.grad(reference.sum(), (x, w, y))
    for retain in (True, False):
        actual = torch.autograd.grad(output.sum(), (x, w, y), retain_graph=retain)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_channel_free_indexed_weight_double_backward():
    pytest.importorskip("triton")
    table = TermTable([(0, 0, 0, 0, 1)], dict(q=1, a=1, b=1, c=1)).cuda()
    rows = torch.zeros(2, device="cuda", dtype=torch.long)
    slots = dict(
        g=Slot(Rows.IDENTITY, 2),
        x=Slot(Rows.IDENTITY, 2),
        y=Slot(Rows.IDENTITY, 2, channel=False),
        w=Slot(rows, 1, channel=False),
    )
    op = Contraction(table, 2, slots, select_backend("triton"))
    x = (
        torch.tensor([2.0, 3.0, 4.0, 5.0], device="cuda", dtype=torch.float32)
        .reshape(2, 2, 1)
        .requires_grad_()
    )
    y = x.new_tensor([[2.0], [3.0]])
    w = x.new_ones((1, 1), requires_grad=True)
    result = op("g", x=x, y=y, w=w)
    (dw,) = torch.autograd.grad(result.sum(), w, create_graph=True)
    torch.testing.assert_close(dw, x.new_tensor([[37.0]]))
    (dx,) = torch.autograd.grad(dw.sum(), x)
    torch.testing.assert_close(dx, y[:, None, :].expand_as(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shared_y", [False, True])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize(
    "harmonic, generated",
    [(False, False), (True, False), (False, True)],
    ids=["direct", "harmonic", "generated"],
)
def test_contraction_slots(dtype, shared_y, backend, harmonic, generated):
    """Check every output slot, partial tiles, unused components and strided inputs."""
    if generated and dtype != torch.float32:
        pytest.skip("Generated GPU acceptance uses float32 with a float64 Torch oracle")
    pytest.importorskip(backend)
    from natto.ops import TileLangSchedule, TritonSchedule, gpu_execution

    schedule = TritonSchedule if backend == "triton" else TileLangSchedule
    with gpu_execution(
        **{backend: schedule(contraction="generated" if generated else "default")}
    ):
        _check_contraction_slots(dtype, shared_y, backend, harmonic)


def _check_contraction_slots(
    dtype, shared_y, backend, harmonic, *, weight_rows=Rows.SINGLE, indexed_output=False
):
    """Check values and two derivatives under the caller's execution policy."""
    events, channels = 35, 33
    table = TermTable(
        [
            (0, 0, 0, 0, 0.5),
            (0, 0, 0, 1, -0.25),
            (1, 0, 1, 1, -0.75),
            (1, 1, 0, 1, 1.25),
            (2, 1, 1, 0, -2.0),
        ],
        dict(q=4, a=3, b=3, c=3),
        harmonic=harmonic,
    ).to(device="cuda", dtype=dtype)
    slots = dict(
        g=Slot(torch.arange(events, device="cuda") % 5, 5)
        if indexed_output
        else Slot(Rows.IDENTITY, events),
        x=Slot(torch.arange(events, device="cuda") % 3, 4),
        w=Slot(weight_rows, 1 if weight_rows is Rows.SINGLE else events),
        y=Slot(
            Rows.SINGLE if shared_y else Rows.IDENTITY,
            1 if shared_y else events,
            channel=False,
        ),
    )
    generator = torch.Generator(device="cuda").manual_seed(19)
    values = {}
    for slot in SLOTS:
        shape = (slots[slot].num_rows,)
        if slots[slot].channel:
            shape += (channels,)
        shape += (2 * table.sizes[INDEX[slot]],)
        values[slot] = torch.randn(
            shape, device="cuda", dtype=dtype, generator=generator
        )[..., ::2].requires_grad_()
    reference = Contraction(table, events, slots, TorchBackend())
    candidate = Contraction(table, events, slots, select_backend(backend))
    oracle = (
        Contraction(copy.deepcopy(table).double(), events, slots, TorchBackend())
        if dtype == torch.float32
        else None
    )

    for out in SLOTS:
        inputs = {s: values[s] for s in SLOTS if s != out}

        def evaluate(op, data=inputs):
            output = op(out, **data)
            first = torch.autograd.grad(
                output.square().sum(), tuple(data.values()), create_graph=True
            )
            second = torch.autograd.grad(
                sum(g.sum() for g in first), tuple(data.values())
            )

            return (output, *first, *second)

        expected = evaluate(reference)
        actual = evaluate(candidate)
        if dtype == torch.float32:
            # Preserve quantized input values when measuring arithmetic error.
            promoted = {
                slot: value.detach().double().requires_grad_()
                for slot, value in inputs.items()
            }
            accurate = evaluate(oracle, promoted)
            check_gpu_precision(expected, accurate)
            check_gpu_precision(actual, accurate)
        else:
            for value, ref in zip(actual, expected):
                torch.testing.assert_close(value, ref, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("events, empty_terms", [(0, False), (9, True)])
def test_empty_contraction(events, empty_terms):
    """Empty work preserves zero outputs and differentiability without a launch."""
    pytest.importorskip("tilelang")
    table = TermTable(
        [] if empty_terms else [(0, 0, 0, 0, 1.0)], dict(q=1, a=1, b=1, c=1)
    ).cuda()
    slots = {s: Slot(Rows.IDENTITY, events) for s in SLOTS}
    op = Contraction(table, events, slots, select_backend("tilelang"))
    inputs = {
        s: torch.ones(events, 1, 1, device="cuda", requires_grad=True)
        for s in SLOTS
        if s != "g"
    }
    output = op("g", **inputs)
    first = torch.autograd.grad(output.sum(), tuple(inputs.values()), create_graph=True)
    second = torch.autograd.grad(sum(g.sum() for g in first), tuple(inputs.values()))
    for value in (output, *first, *second):
        assert torch.count_nonzero(value) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize(
    "harmonic, generated",
    [(False, False), (True, False), (False, True)],
    ids=["direct", "harmonic", "generated"],
)
def test_graph_sizes_and_strides_reuse_kernel(
    monkeypatch, varying, harmonic, generated
):
    """TileLang graph-size/layout changes must not recompile or pack inputs."""
    pytest.importorskip("tilelang")
    from natto.ops import TileLangSchedule
    from natto.ops.tilelang import generated as generated_kernels
    from natto.ops.tilelang import harmonic as harmonic_kernels
    from natto.ops.tilelang import kernels

    factory = kernels._kernel
    harmonic_factory = harmonic_kernels.kernel
    generated_factory = generated_kernels.kernel
    compiled = []
    pointers = []
    prepared = []

    def tracked_factory(factory, *args):
        kernel = factory(*args)
        compiled.append(kernel)

        def launch(*buffers):
            pointers.append([t.data_ptr() for t in buffers[:3]])
            prepared.append(tuple(t.data_ptr() for t in buffers[4:-1]))

            return kernel(*buffers)

        return launch

    # Generated arithmetic delegates to the shared kernel; track its outer
    # factory only, rather than wrapping the same launch twice.
    if not generated:
        monkeypatch.setattr(
            kernels, "_kernel", lambda *args: tracked_factory(factory, *args)
        )
    monkeypatch.setattr(
        harmonic_kernels,
        "kernel",
        lambda *args: tracked_factory(harmonic_factory, *args),
    )

    def track_generated(plan, group=1):
        factory = generated_factory(plan, group)

        return lambda *args: tracked_factory(factory, *args)

    monkeypatch.setattr(generated_kernels, "kernel", track_generated)
    table = TermTable(
        [(0, 0, 0, 0, 1.0)], dict(q=2, a=2, b=2, c=2), harmonic=harmonic
    ).to(device="cuda", dtype=torch.float32)
    for out in SLOTS:
        compiled.clear()
        prepared.clear()
        for events, atoms, strided in [(9, 4, True), (35, 7, False), (17, 5, True)]:
            slots = dict(
                g=Slot(torch.arange(events, device="cuda") % atoms, atoms),
                x=Slot(torch.arange(events, device="cuda") % atoms, atoms),
                w=Slot(Rows.SINGLE, 1),
                y=Slot(Rows.IDENTITY, events, channel=False),
            )
            values = {}
            for slot in SLOTS:
                rows = slots[slot].num_rows
                shape = (rows, 2, 33) if slots[slot].channel else (rows, 2)
                value = torch.ones(shape, device="cuda", dtype=torch.float32)
                if varying:
                    # Small integers keep exact-count checks while making wrong
                    # row/channel/component strides observable after cache reuse.
                    value.copy_(
                        torch.arange(value.numel(), device="cuda").reshape(shape) % 7
                        + 1
                    )
                if slots[slot].channel:
                    value = value.transpose(1, 2)
                values[slot] = value if strided else value.contiguous()
            op = Contraction(table, events, slots, TorchBackend())
            inputs = {s: values[s] for s in SLOTS if s != out}
            expected = op.backend.contract(op, out, inputs)
            actual = kernels.contract(
                op,
                out,
                inputs,
                schedule=TileLangSchedule(
                    contraction="generated" if generated else "default"
                ),
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert pointers[-1] == [t.data_ptr() for t in inputs.values()]
        assert all(kernel is compiled[0] for kernel in compiled)
        assert all(pointer == prepared[0] for pointer in prepared)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("events", [0, 137])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize("out_channel", [True, False])
def test_receiver_grouped_derivatives(events, backend, out_channel):
    """Unsorted, uneven receivers preserve strided inputs and second derivatives."""
    pytest.importorskip(backend)
    from natto.ops import TileLangSchedule, TritonSchedule, gpu_execution

    torch.manual_seed(23)
    channels, atoms = 40, 31
    table = TermTable(
        [(0, 0, 0, 0, 0.5), (0, 1, 1, 1, -0.25), (1, 0, 1, 0, 0.75)],
        dict(q=3, a=3, b=3, c=3),
    ).to(device="cuda", dtype=torch.float32)
    receiver = torch.randint(0, atoms - 1, (events,), device="cuda")
    receiver[: events // 2] = 0
    slots = dict(
        g=Slot(receiver, atoms, channel=out_channel),
        x=Slot(torch.randint(atoms, (events,), device="cuda"), atoms),
        w=Slot(Rows.IDENTITY, events),
        y=Slot(Rows.IDENTITY, events, channel=False),
    )
    values = {
        name: torch.randn(
            (slot.num_rows, channels, 6) if slot.channel else (slot.num_rows, 6),
            device="cuda",
            dtype=torch.float32,
        )[..., ::2].requires_grad_()
        for name, slot in slots.items()
        if name != "g"
    }

    def evaluate(op, inputs):
        result = op("g", **inputs)
        first = torch.autograd.grad(
            result.square().mean(), tuple(inputs.values()), create_graph=True
        )
        second = torch.autograd.grad(
            sum(value.sum() for value in first), tuple(inputs.values())
        )

        return (result, *first, *second)

    oracle = Contraction(copy.deepcopy(table).double(), events, slots, TorchBackend())
    promoted = {
        name: value.detach().double().requires_grad_() for name, value in values.items()
    }
    accurate = evaluate(oracle, promoted)
    reference = evaluate(Contraction(table, events, slots, TorchBackend()), values)
    op = Contraction(table, events, slots, select_backend(backend))
    schedule = TritonSchedule if backend == "triton" else TileLangSchedule
    with gpu_execution(
        **{
            backend: schedule(
                contraction="direct", message_reduction="receiver_grouped"
            )
        }
    ):
        actual = evaluate(op, values)
    check_gpu_precision(reference, accurate)
    check_gpu_precision(actual, accurate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize(
    "events, arithmetic",
    [(0, "direct"), (1, "direct"), (137, "direct"), (137, "generated")],
)
def test_two_stage_shared_weights(backend, events, arithmetic):
    """Partial shared-weight sums preserve strided inputs and higher derivatives."""
    pytest.importorskip(backend)
    from natto.ops import TileLangSchedule, TritonSchedule, gpu_execution

    torch.manual_seed(29)
    channels = 40
    table = TermTable(
        [(0, 0, 0, 0, 0.5), (0, 1, 1, 1, -0.25), (1, 0, 1, 0, 0.75)],
        dict(q=3, a=3, b=3, c=3),
    ).to(device="cuda", dtype=torch.float32)
    slots = {s: Slot(Rows.IDENTITY, events) for s in SLOTS}
    slots["w"] = Slot(Rows.SINGLE, 1)
    values = {
        s: torch.randn(events, channels, 6, device="cuda", dtype=torch.float32)[
            ..., ::2
        ].requires_grad_()
        for s in SLOTS
        if s != "w"
    }

    def evaluate(op, data):
        result = op("w", **data)
        first = torch.autograd.grad(
            result.square().mean(), tuple(data.values()), create_graph=True
        )
        second = torch.autograd.grad(
            sum(value.sum() for value in first), tuple(data.values())
        )

        return (result, *first, *second)

    oracle = Contraction(copy.deepcopy(table).double(), events, slots, TorchBackend())
    promoted = {
        name: value.detach().double().requires_grad_() for name, value in values.items()
    }
    accurate = evaluate(oracle, promoted)
    check_gpu_precision(
        evaluate(Contraction(table, events, slots, TorchBackend()), values), accurate
    )
    schedule = TritonSchedule if backend == "triton" else TileLangSchedule
    op = Contraction(table, events, slots, select_backend(backend))
    with gpu_execution(
        **{backend: schedule(weight_reduction="two_stage", contraction=arithmetic)}
    ):
        actual = evaluate(op, values)
    check_gpu_precision(actual, accurate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tilelang_generated_source_lifetime():
    """Factory eviction releases source despite compiler-retained macro objects."""
    pytest.importorskip("tilelang")
    import gc
    import linecache
    import weakref

    from natto.ops.tilelang.generated import kernel

    gc.collect()
    before = set(linecache.cache)
    plan = (((((0, 0), (1, 0)), ((137, 2, 0),)),),)
    factory = kernel(plan)
    owner = weakref.ref(factory)
    filenames = {
        name
        for name in set(linecache.cache).difference(before)
        if name.startswith("<natto-generated-")
    }
    assert len(filenames) == 1
    # Populate the real compiler cache, not just the outer Python LRU.
    compiled = factory(
        (1, 1),
        (1, 1),
        (1, 1),
        (1, 1),
        1,
        138,
        "float32",
        False,
        False,
        True,
        4,
        32,
        128,
        False,
    )
    del compiled, factory
    kernel.cache_clear()
    gc.collect()
    assert owner() is None
    assert not filenames.intersection(linecache.cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_segmented_unsorted_receiver_gradients(backend):
    """Unsorted receivers cross tile boundaries through double backward."""
    pytest.importorskip(backend)
    from natto.ops import TileLangSchedule, TritonSchedule, gpu_execution

    schedule = TritonSchedule if backend == "triton" else TileLangSchedule
    with gpu_execution(
        **{
            backend: schedule(
                contraction="generated", message_reduction="receiver_segmented"
            )
        }
    ):
        _check_contraction_slots(
            torch.float32, False, backend, False, indexed_output=True
        )


@pytest.mark.parametrize("inference", [False, True])
def test_receiver_layout_after_map_changes(inference):
    from types import SimpleNamespace

    from natto.ops.gpu import _receiver_groups, _receiver_order

    with torch.inference_mode(inference):
        rows = torch.tensor([0, 0, 1])
        op = SimpleNamespace(slots={"g": Slot(rows, 2)})
        _receiver_groups(op)
        rows.copy_(torch.tensor([1, 0, 1]))
        assert _receiver_order(op).tolist() == [1, 0, 2]
        order, offsets = _receiver_groups(op)
        assert offsets.tolist() == [0, 1, 3]
        replacement = rows.clone()
        replacement.copy_(torch.tensor([0, 1, 0]))
        op.slots["g"] = Slot(replacement, 3)
        order, offsets = _receiver_groups(op)
        assert order.tolist() == [0, 2, 1]
        assert offsets.tolist() == [0, 2, 3, 3]

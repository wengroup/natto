"""Framed message passing, including geometric derivatives and empty graphs."""

import pytest
import torch

from natto.ops import Harmonics, MessageTP

from .helpers import check_gpu_precision
from .test_product import paths


@pytest.mark.parametrize("backend", ["torch", "triton", "tilelang"])
def test_framed_message_derivatives(backend):
    device = "cpu" if backend == "torch" else "cuda"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip(backend)
    dtype = torch.float64 if device == "cpu" else torch.float32
    generator = torch.Generator().manual_seed(13)
    L, atoms, events, channels = 3, 31, 137, 33
    selected = paths(L, L, [0, 1, 2, 3])
    candidate = MessageTP(
        selected, L, L, [0, 1, 2, 3], "so2", parity=True, backend=backend
    ).to(device, dtype)
    oracle = MessageTP(selected, L, L, [0, 1, 2, 3], "dense", parity=True).to(
        device, torch.float64
    )
    sender, receiver = torch.randint(
        atoms - 1, (2, events * 2), generator=generator
    ).to(device)[:, ::2]
    x = torch.randn(atoms, 2, channels, 16, generator=generator)
    v = torch.randn(events, 3, generator=generator)
    v[:7] = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.6, 0.8],
            [1e-9, 0.6, 0.8],
            [-1e-9, 0.6, 0.8],
        ]
    )
    W = torch.randn(events, 1, len(selected), channels, generator=generator)
    data = tuple(t.to(device, dtype).requires_grad_() for t in (x, v, W))

    def outputs(tp, inputs):
        x, v, W = inputs
        harmonics = Harmonics(L).to(device, v.dtype)
        y = harmonics(torch.nn.functional.normalize(v, dim=-1))
        result = tp(x, y, W, sender, receiver, atoms)
        grads = torch.autograd.grad(result.square().mean(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), inputs)

        return result, *grads, *second

    actual = outputs(candidate, data)
    expected = outputs(
        oracle, tuple(t.detach().double().requires_grad_() for t in data)
    )
    if device == "cuda":
        check_gpu_precision(actual, expected)
    else:
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=1e-10, atol=1e-10)


def test_framed_empty_message():
    tp = MessageTP(paths(1, 1, [0, 1]), 1, 1, [0, 1], "so2").double()
    x = torch.ones(3, 1, 2, 4, dtype=torch.float64, requires_grad=True)
    y = torch.empty(0, 4, dtype=torch.float64, requires_grad=True)
    W = torch.empty(
        0, 1, len(tp.edge.expression.paths), 2, dtype=torch.float64, requires_grad=True
    )
    index = torch.empty(0, dtype=torch.long)
    out = tp(x, y, W, index, index, 3)
    assert out.shape == x.shape
    assert torch.count_nonzero(out) == 0
    gradients = torch.autograd.grad(out.sum(), (x, y, W))
    for grad in gradients:
        assert torch.count_nonzero(grad) == 0


@pytest.mark.parametrize("L", [3, 4])
def test_float32_construction_preserves_double_coefficients(L):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        selected = paths(L, L, list(range(L + 1)))
        frame = MessageTP(selected, L, L, list(range(L + 1)), "so2").double()
        dense = MessageTP(selected, L, L, list(range(L + 1)), "dense").double()
        generator = torch.Generator().manual_seed(19)
        x = torch.randn(3, 1, 2, (L + 1) ** 2, generator=generator, dtype=torch.float64)
        v = torch.randn(5, 3, generator=generator, dtype=torch.float64)
        w = torch.randn(
            5, 1, len(selected), 2, generator=generator, dtype=torch.float64
        )
        sender = torch.tensor([0, 1, 2, 0, 1])
        receiver = torch.tensor([1, 2, 0, 2, 1])

        def evaluate(plan):
            inputs = tuple(t.clone().requires_grad_() for t in (x, v, w))
            features, vectors, weights = inputs
            harmonics = Harmonics(L).double()(
                torch.nn.functional.normalize(vectors, dim=-1)
            )
            value = plan(features, harmonics, weights, sender, receiver, 3)
            gradients = torch.autograd.grad(value.square().mean(), inputs)

            return value, *gradients

        # Lazy table composition also occurs while the default remains float32.
        for actual, expected in zip(evaluate(frame), evaluate(dense)):
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("stage", ["rotation", "output"])
@pytest.mark.parametrize("policy", ["manual", "profile", "tuning", "captured"])
def test_frame_execution_policy_is_explicit(stage, policy, tmp_path):
    from types import SimpleNamespace

    from natto.ops.frame_output import FrameOutputBackend
    from natto.ops.gpu import _ACTIVE, GPUProfile, TritonSchedule, gpu_execution
    from natto.ops.linear import RotationBackend
    from natto.ops.tuning import tune_gpu

    cls = RotationBackend if stage == "rotation" else FrameOutputBackend
    backend = cls(SimpleNamespace(name="triton"))
    op = SimpleNamespace(_execution=None)
    tensors = {"x": torch.ones(1, 1, 1, dtype=torch.float32)}
    if policy == "captured":
        with gpu_execution(triton=TritonSchedule()):
            op._execution = _ACTIVE.get()
        with pytest.raises(NotImplementedError):
            backend.contract(op, "g", tensors)
    else:
        context = (
            tune_gpu(tmp_path / "profile.json")
            if policy == "tuning"
            else gpu_execution(profile=GPUProfile())
            if policy == "profile"
            else gpu_execution(triton=TritonSchedule())
        )
        with pytest.raises(NotImplementedError), context:
            # Rejection happens before CUDA allocation/import; no GPU is needed
            # to verify that these policies cannot silently bypass frame stages.
            backend.contract(op, "g", tensors)

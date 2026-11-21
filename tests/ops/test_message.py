"""The fused message TP against gather, dense edge TP and scatter."""

import pytest
import torch

from natto.ops import AtomTP, EdgeTP, Harmonics, MessageTP, WeightRows

from .helpers import check, check_gpu_precision, close, random_features
from .test_product import paths

F = 3
# repeated receivers and senders, a self-edge and an atom with no edges (4)
SENDER = torch.tensor([1, 2, 0, 3, 1, 1, 2, 0, 3])
RECEIVER = torch.tensor([0, 0, 1, 1, 2, 3, 3, 3, 3])
NA = 5


def message(strategy, L1, L2, parity, **kwargs):
    L3 = list(range(max(L1, L2) + 1))
    p = paths(L1, L2, L3)

    return MessageTP(p, L1, L2, L3, strategy, parity, **kwargs), len(p)


@pytest.mark.parametrize(
    "S, S_w, parity",
    [
        (1, 1, False),  # one sector
        (2, 1, False),  # two sectors sharing the weights
        (2, 2, True),  # parity routing, a weight per input sector
        (1, 1, True),  # one input sector feeding two
    ],
)
def test_fused(S, S_w, parity):
    # values, first and second derivatives in the atom features, the edge vectors
    # and the weights; a small chunk splits the edges
    ref, P = message("dense", 2, 2, parity)
    new, _ = message("fused", 2, 2, parity, backend="torch", chunk=200)
    h = Harmonics(2)
    E = len(SENDER)
    x = random_features((NA, S, F), 2, seed=0)
    v = torch.randn(E, 3, generator=torch.Generator().manual_seed(1)).double()
    W = torch.randn(E, S_w, P, F, generator=torch.Generator().manual_seed(2)).double()

    def run(tp):
        def f(x, v, W):
            y = h(torch.nn.functional.normalize(v, dim=-1))

            return tp(x, y, W, SENDER, RECEIVER, NA)

        return f

    check(run(ref), run(new), (x, v, W))


def test_fused_rejects_short_weight_rows():
    tp, paths = message("fused", 0, 0, False, backend="torch")
    x = torch.ones(2, 1, 1, 1)
    with pytest.raises(ValueError):
        tp(
            x,
            torch.ones(2, 1),
            torch.ones(1, 1, paths, 1),
            SENDER[:2],
            RECEIVER[:2],
            2,
            weight_rows=torch.zeros(1, dtype=torch.long),
        )


@pytest.mark.parametrize("strategy", ["dense", "fused"])
@pytest.mark.parametrize("bad", [-1, 2])
def test_weight_row_bounds(strategy, bad):
    tp, paths = message(strategy, 0, 0, False)
    x = torch.ones(2, 1, 1, 1)
    w = torch.tensor([2.0, 3.0]).reshape(2, 1, paths, 1)
    edges = torch.arange(2)
    args = (x, torch.ones(2, 1), w, edges, edges, 2)
    rows = torch.tensor([1, 0])
    prepared = WeightRows(rows, len(w))
    expected = tp(*args, weight_rows=rows)
    rows[0] = bad
    with pytest.raises(ValueError):
        tp(*args, weight_rows=rows)
    with pytest.raises(ValueError):
        WeightRows(rows, len(w))
    torch.testing.assert_close(tp(*args, weight_rows=prepared), expected)


def test_table_follows_kernel_input():
    tp, _ = message("fused", 1, 1, False, backend="torch")
    plan = tp.edge.plan
    single = plan.contraction_table(1, 1, torch.empty(0, dtype=torch.float32))
    like = torch.empty(0, dtype=torch.float64)
    double = plan.contraction_table(1, 1, like)
    assert single.coef.dtype == torch.float32
    assert double.coef.dtype == torch.float64
    assert plan.contraction_table(1, 1, like) is double
    torch.testing.assert_close(double.coef, single.exact("coef", like), rtol=0, atol=0)
    if torch.cuda.is_available():
        gpu = plan.contraction_table(1, 1, like.cuda())
        assert gpu.coef.is_cuda
        assert not double.coef.is_cuda


def test_fused_no_edges():
    # cast before the first call: the lazily built table takes the input dtype
    tp, P = message("fused", 1, 1, False, backend="torch")
    tp = tp.double()
    x = random_features((NA, 1, F), 1).requires_grad_(True)
    y = torch.zeros(0, 4, dtype=torch.float64)
    W = torch.zeros(0, 1, P, F, dtype=torch.float64)
    none = torch.zeros(0, dtype=torch.long)
    out = tp(x, y, W, none, none, NA)
    close(out, torch.zeros(NA, 1, F, 4, dtype=torch.float64))
    (g,) = torch.autograd.grad(out.sum(), x)
    close(g, torch.zeros_like(x))
    assert tp.edge.plan.tables["1_1"].coef.dtype == torch.float64


@pytest.mark.parametrize("E", [5, 0])
def test_fused_edges(E):
    # the TP of each edge, without a sum: one x and W broadcast over the edges,
    # and no edges
    L3 = [0, 1, 2]
    p = paths(2, 2, L3)
    ref = EdgeTP(p, 2, 2, L3, "dense", parity=True)
    new = MessageTP(p, 2, 2, L3, "fused", parity=True, backend="torch")
    h = Harmonics(2)
    x = random_features((1, 2, F), 2, seed=0)
    v = torch.randn(E, 3, generator=torch.Generator().manual_seed(1)).double()
    W = torch.randn(1, 2, len(p), F, generator=torch.Generator().manual_seed(2))

    def run(f):
        return lambda x, v, W: f(x, h(torch.nn.functional.normalize(v, dim=-1)), W)

    check(run(ref), run(new.edges), (x, v, W.double()))


@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_backend(backend):
    # chosen when the operator is built, the same for every operator
    import importlib

    kernels = importlib.import_module(f"natto.ops.{backend}")

    tp, P = message("fused", 1, 1, False)
    assert tp.edge.backend.name == tp.edge.plan.backend.name == "torch"
    with pytest.raises(ValueError, match="backend must be"):
        message("fused", 1, 1, False, backend="auto")
    if not kernels.AVAILABLE:
        with pytest.raises(RuntimeError, match="not installed"):
            AtomTP(paths(1, 1, [0]), 1, 1, [0], "fused", backend=backend)
    else:
        # no fallback: CPU inputs to a GPU backend raise
        tp, P = message("fused", 1, 1, False, backend=backend)
        x = random_features((NA, 1, F), 1)
        y = torch.zeros(len(SENDER), 4, dtype=torch.float64)
        W = torch.zeros(len(SENDER), 1, P, F, dtype=torch.float64)
        with pytest.raises(RuntimeError, match="CUDA"):
            tp(x, y, W, SENDER, RECEIVER, NA)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("S, S_w, parity", [(1, 1, False), (2, 2, True)])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize("strategy", ["fused", "fused_harmonic"])
def test_fused_message_gpu(dtype, S, S_w, parity, backend, strategy):
    # the kernels against the PyTorch backend, with first and second derivatives
    pytest.importorskip(backend)
    torch_tp, P = message("fused", 3, 3, parity, backend="torch")
    gpu_tp, _ = message(strategy, 3, 3, parity, backend=backend)
    h = Harmonics(3).cuda()
    g = torch.Generator().manual_seed(0)
    E, Na, F = 137, 31, 40
    sender, receiver = torch.randint(Na, (2, E), generator=g).cuda()
    x = torch.randn(Na, S, F, 16, generator=g).to("cuda", dtype)
    v = torch.randn(E, 3, generator=g).to("cuda", dtype)
    W = torch.randn(E, S_w, P, F, generator=g).to("cuda", dtype)
    args = tuple(t.requires_grad_(True) for t in (x, v, W))

    # Ragged tiles, repeated graph rows and both channel blocks remain covered.
    def outputs(tp, inputs=args, harmonics=h):
        out = tp(inputs[0], harmonics(torch.nn.functional.normalize(inputs[1], dim=-1)), inputs[2],
                 sender, receiver, Na)  # fmt: skip
        grads = torch.autograd.grad(out.pow(2).sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(t.sum() for t in grads), inputs)

        return (out, *grads, *second)

    actual = outputs(gpu_tp.cuda())
    assert bool(gpu_tp.edge.plan.tables[f"{S}_{S_w}"].harmonic) == (
        strategy == "fused_harmonic"
    )
    reference = outputs(torch_tp.cuda())
    if dtype == torch.float32:
        promoted = tuple(t.detach().double().requires_grad_() for t in args)
        oracle = outputs(torch_tp.double(), promoted, h.double())
        check_gpu_precision(reference, oracle)
        check_gpu_precision(actual, oracle)
    else:
        for expected, value in zip(reference, actual):
            torch.testing.assert_close(value, expected)

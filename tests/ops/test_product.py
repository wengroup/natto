"""Every evaluation strategy of the natto.ops tensor products against dense."""

import itertools

import pytest
import torch

from natto.expression import get_tp_expression
from natto.ops import ATOM_STRATEGIES, EDGE_STRATEGIES, AtomTP, EdgeTP, Harmonics

from .helpers import (
    check,
    check_gpu_precision,
    close,
    evaluate_expression,
    random_features,
)

E, F = 5, 3


def paths(L1, L2, L3, polar=False):
    """Paths (l1, l2, l3) by output weight; ``polar`` keeps even l1 + l2 + l3."""
    return [
        (l1, l2, l3)
        for l3 in L3
        for l1, l2 in itertools.product(range(L1 + 1), range(L2 + 1))
        if abs(l1 - l2) <= l3 <= l1 + l2 and not (polar and (l1 + l2 + l3) % 2)
    ]


def edge_check(strategy, L1, L2, L3=None, S=1, parity=False, polar=False):
    L3 = list(range(max(L1, L2) + 1)) if L3 is None else L3
    p = paths(L1, L2, L3, polar)
    ref = EdgeTP(p, L1, L2, L3, "dense", parity)
    new = EdgeTP(p, L1, L2, L3, strategy, parity)
    h = Harmonics(L2)
    g = torch.Generator().manual_seed(1)
    x = random_features((E, S, F), L1, seed=0)
    v = torch.randn(E, 3, generator=g)
    W = torch.randn(E, S, len(p), F, generator=g)

    # y is always the harmonics of an edge direction, so differentiate by the edge
    def edge(tp):
        return lambda x, v, W: tp(x, h(torch.nn.functional.normalize(v, dim=-1)), W)

    check(edge(ref), edge(new), (x, v, W))
    # each path alone, odd paths included
    for k in range(len(p)):
        one = torch.zeros_like(W)
        one[..., k, :] = W[..., k, :]
        close(edge(new)(x, v, one), edge(ref)(x, v, one))


@pytest.mark.parametrize("strategy", [s for s in EDGE_STRATEGIES if s != "dense"])
def test_edge(strategy):
    # two sectors routed by the parity of l2, and y wider than x
    edge_check(strategy, 2, 3, S=2, parity=True)


@pytest.mark.parametrize("strategy", [s for s in EDGE_STRATEGIES if s != "dense"])
@pytest.mark.parametrize(
    "L1, L2, L3, S, parity, polar",
    [
        # reads only the scalar of the wider y: no direction to rotate
        (0, 2, [0], 1, False, False),
        # a selected output leaves the higher weights of y unread
        (2, 2, [1], 1, False, False),
        # one input sector feeding two by parity, over a subset of paths
        (2, 2, None, 1, True, True),
    ],
)
def test_edge_cases(strategy, L1, L2, L3, S, parity, polar):
    edge_check(strategy, L1, L2, L3, S, parity, polar)


@pytest.mark.parametrize("strategy", EDGE_STRATEGIES)
@pytest.mark.parametrize("p", [[(0, 0, 0)], paths(1, 1, [0, 1])])
def test_edge_broadcast(strategy, p):
    # batched edges with one x and W for all: the output keeps the edge batch, also
    # when y does not enter the values (scalar paths); against dense on explicitly
    # expanded inputs
    L1, L2 = max(l1 for l1, _, _ in p), max(l2 for _, l2, _ in p)
    L3 = sorted({l3 for _, _, l3 in p})
    ref = EdgeTP(p, L1, L2, L3, "dense")
    new = EdgeTP(p, L1, L2, L3, strategy)
    h = Harmonics(L2)
    x = random_features((1, F), L1, seed=0)
    v = torch.randn(E, 3, generator=torch.Generator().manual_seed(1))
    W = torch.randn(1, len(p), F, generator=torch.Generator().manual_seed(2))

    def edge(tp, expand):
        def f(x, v, W):
            if expand:
                x, W = x.expand(E, *x.shape), W.expand(E, *W.shape)

            return tp(x, h(torch.nn.functional.normalize(v, dim=-1)), W)

        return f

    check(edge(ref, True), edge(new, False), (x, v, W))


def test_edge_frame_poles():
    # +-x, where the frame is the identity or a flip, the chart boundary n_x = 0,
    # and directions just either side of it and of the poles
    eps = 1e-9
    v = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.6, 0.8],
            [eps, 0.6, 0.8],
            [-eps, 0.6, 0.8],
            [1.0, eps, -eps],
            [-1.0, eps, eps],
        ]
    )
    p = paths(2, 2, [0, 1, 2])
    ref = EdgeTP(p, 2, 2, [0, 1, 2], "dense", parity=True)
    new = EdgeTP(p, 2, 2, [0, 1, 2], "so2_reference", parity=True)
    h = Harmonics(2)
    x = random_features((len(v), 2, F), 2, seed=0)
    W = torch.randn(len(v), 2, len(p), F, generator=torch.Generator().manual_seed(2))

    def edge(tp):
        return lambda x, v, W: tp(x, h(torch.nn.functional.normalize(v, dim=-1)), W)

    check(edge(ref), edge(new), (x, v, W))


@pytest.mark.parametrize("L1, L2, L3", [(2, 3, [0, 1, 2]), (0, 2, [0])])
def test_dense_matches_expression(L1, L2, L3):
    # dense against the exact terms; y carries no sector or channel and the weights
    # no sector, so the evaluation broadcasts them
    p = paths(L1, L2, L3)
    p = p[::2] + p[1::2]  # paths need not be grouped by output weight
    x = random_features((E, 2, F), L1, seed=0)
    y = random_features((E,), L2, seed=1)
    W = torch.randn(E, 1, len(p), F, generator=torch.Generator().manual_seed(2))
    z = EdgeTP(p, L1, L2, L3)(x, y, W)
    expr = get_tp_expression(p, L1=L1, L2=L2)
    close(z, evaluate_expression(expr, x, y[:, None, None], W.mT))


def atom_check(strategy, L1, L2, L3, Nz, table, only=None):
    p = paths(L1, L2, L3) if only is None else only
    ref = AtomTP(p, L1, L2, L3, "dense", Nz)
    new = AtomTP(p, L1, L2, L3, strategy, Nz)
    g = torch.Generator().manual_seed(3)
    shape = (len(p), F) if Nz == 1 else (2, 2, len(p), F)
    W = torch.randn(((3,) if table else ()) + shape, generator=g)
    index = torch.tensor([0, 2, 1, 1, 0]) if table else None
    x = random_features((E, Nz, F), L1, seed=1)
    # the self-product, as in the hyper moment, then the general one
    if L1 == L2:
        check(
            lambda x, W: ref(x, x, W, index), lambda x, W: new(x, x, W, index), (x, W)
        )
    if not strategy.startswith("self"):
        y = random_features((E, Nz, F), L2, seed=2)
        check(
            lambda x, y, W: ref(x, y, W, index),
            lambda x, y, W: new(x, y, W, index),
            (x, y, W),
        )


@pytest.mark.parametrize("strategy", [s for s in ATOM_STRATEGIES if s != "dense"])
def test_atom(strategy):
    # two sectors and a weight table indexed per atom
    atom_check(strategy, 2, 2, [0, 1, 2], Nz=2, table=True)


@pytest.mark.parametrize(
    "strategy, L1, L2, L3, Nz, table, only",
    [
        # unequal inputs, as in the later hyper-moment products, and selected
        # outputs that leave weight 1 of y unread
        ("shared", 2, 1, [0, 3], 1, False, None),
        ("folded", 2, 1, [0, 3], 1, False, None),
        ("fused", 2, 1, [0, 3], 1, False, None),
        # one sector, a table, and an output weight with a single path
        ("shared", 1, 1, [0, 2], 1, True, None),
        ("folded", 1, 1, [0, 2], 1, True, None),
        ("self", 1, 1, [0, 2], 1, True, None),
        ("self_folded", 1, 1, [0, 2], 1, True, None),
        # only the antisymmetric path x (x) x: zero within a sector, nonzero
        # between two
        ("self", 1, 1, [1], 1, False, [(1, 1, 1)]),
        ("self_folded", 1, 1, [1], 1, False, [(1, 1, 1)]),
        ("self", 1, 1, [1], 2, False, [(1, 1, 1)]),
        ("self_folded", 1, 1, [1], 2, False, [(1, 1, 1)]),
    ],
)
def test_atom_cases(strategy, L1, L2, L3, Nz, table, only):
    atom_check(strategy, L1, L2, L3, Nz, table, only)


@pytest.mark.parametrize(
    "strategy",
    [s for s in ATOM_STRATEGIES if s != "dense" and not s.startswith("self")],
)
@pytest.mark.parametrize(
    "x_batch, y_batch",
    [
        ((1,), (3,)),  # x broadcast over the rows of y
        ((0,), (0,)),  # no atoms
    ],
)
def test_atom_broadcast(strategy, x_batch, y_batch):
    p = paths(1, 1, [0, 1, 2])
    ref = AtomTP(p, 1, 1, [0, 1, 2], "dense")
    new = AtomTP(p, 1, 1, [0, 1, 2], strategy)
    x = random_features(x_batch + (1, 2), 1, seed=1)
    y = random_features(y_batch + (1, 2), 1, seed=2)
    W = torch.randn(len(p), 2, generator=torch.Generator().manual_seed(3))
    W = W.double()
    assert new(x, y, W).shape == ref(x, y, W).shape
    check(ref, new, (x, y, W))


def test_self_strategy_needs_x():
    tp = AtomTP(paths(1, 1, [0]), 1, 1, [0], "self")
    x = random_features((E, 1, F), 1)
    with pytest.raises(ValueError, match="needs y to be x"):
        tp(x, x.clone(), torch.ones(1, F))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("Nz, table", [(1, False), (2, True), (2, False)])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_fused_atom_gpu(dtype, Nz, table, backend):
    # the GPU kernels against dense on the GPU, values and two derivatives, at
    # a size where every program shape is used: blocks of atoms summed into one
    # weight row without a table, atomics into table rows with one
    pytest.importorskip(backend)
    L, N, F = 3, 131, 40
    p = paths(L, L, list(range(L + 1)))
    ref = AtomTP(p, L, L, list(range(L + 1)), "dense", Nz).cuda()
    new = AtomTP(p, L, L, list(range(L + 1)), "fused", Nz, backend=backend).cuda()
    g = torch.Generator().manual_seed(0)
    shape = ((4,) if table else ()) + ((len(p), F) if Nz == 1 else (2, 2, len(p), F))
    W = torch.randn(shape, generator=g).to("cuda", dtype).requires_grad_(True)
    x = torch.randn(N, Nz, F, 16, generator=g).to("cuda", dtype).requires_grad_(True)
    index = torch.randint(4, (N,), generator=g).cuda() if table else None

    # 131 atoms span multiple 64-event reduction blocks and a partial block.
    def outputs(tp, feature=x, weight=W):
        out = tp(feature, feature, weight, index)
        grads = torch.autograd.grad(
            out.pow(2).sum(), (feature, weight), create_graph=True
        )
        second = torch.autograd.grad(sum(t.sum() for t in grads), (feature, weight))

        return (out, *grads, *second)

    actual, reference = outputs(new), outputs(ref)
    if dtype == torch.float32:
        oracle = outputs(
            ref.double(),
            x.detach().double().requires_grad_(),
            W.detach().double().requires_grad_(),
        )
        check_gpu_precision(reference, oracle)
        check_gpu_precision(actual, oracle)
    else:
        for expected, value in zip(reference, actual):
            torch.testing.assert_close(value, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tilelang_self_product_dispatch(monkeypatch):
    """Shared self-products can fold weights; independent slots retain their adjoints."""
    pytest.importorskip("tilelang")
    p = paths(2, 2, [0, 1, 2])
    op = AtomTP(p, 2, 2, [0, 1, 2], "fused", 2, backend="tilelang").cuda()
    dense = AtomTP(p, 2, 2, [0, 1, 2], "dense", 2).cuda()
    x = torch.randn(5, 2, 3, 9, device="cuda", requires_grad=True)
    w = torch.randn(2, 2, len(p), 3, device="cuda", requires_grad=True)
    used = []
    contract = op.backend.contract

    def track(plan, out, operands):
        if out == "g":
            used.append(len(plan.table))

        return contract(plan, out, operands)

    monkeypatch.setattr(op.backend, "contract", track)
    op(x, x, w)
    y = x.detach().requires_grad_()
    actual = torch.autograd.grad(op(x, y, w).square().sum(), (x, y))
    expected = torch.autograd.grad(dense(x, y, w).square().sum(), (x, y))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    op(x, x, w.unsqueeze(0), torch.zeros(5, device="cuda", dtype=torch.long))
    assert used[0] < used[1] == used[2]

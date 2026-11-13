"""Shared inputs and the term-by-term reference for the natto.ops tests."""

import functools

import numpy as np
import torch

from natto.compact import get_compact_harmonic, get_monomials
from natto.ops import width


def random_features(shape: tuple, L: int, seed: int = 0) -> torch.Tensor:
    """Random compact features (..., (L + 1)^2) in float64."""
    g = torch.Generator().manual_seed(seed)

    return torch.randn(shape + (width(L),), generator=g, dtype=torch.float64)


def rotation(seed: int, proper: bool = True) -> torch.Tensor:
    """A random rotation (proper) or rotoinversion (improper)."""
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    Q = Q * torch.sign(torch.diagonal(R))
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]

    return Q if proper else -Q


def harmonics(n: np.ndarray, L: int) -> np.ndarray:
    """Compact harmonics of weights 0, ..., L of one unit vector, from natto."""
    out = []
    for ell in range(L + 1):
        monomials = [np.prod(n ** np.array(m)) for m in get_monomials(ell)]
        out.append(get_compact_harmonic(ell).numpy() @ monomials)

    return np.concatenate(out)


def evaluate_expression(expr, x, y, w):
    """A natto expression with batched inputs and path weights, term by term.

    Args:
        expr: The `natto.expression.TPExpression`.
        x: First input, shape (..., (L1 + 1)^2).
        y: Second input, shape (..., (L2 + 1)^2).
        w: Path weights, shape (..., len(expr.paths)).

    Returns:
        The output weights concatenated in increasing order, broadcast over the
        batch shapes of x, y and w, shape (..., sum(2 l3 + 1)).
    """
    offsets, size = {}, 0
    for l3 in expr.output_weights:
        offsets[l3] = size
        size += 2 * l3 + 1
    batch = torch.broadcast_shapes(x.shape[:-1], y.shape[:-1], w.shape[:-1])
    out = x.new_zeros(batch + (size,))
    for p, ((_, _, l3), terms) in enumerate(zip(expr.paths, expr.terms)):
        for t in terms:
            value = expr.coefficient(p, t) * x[..., t.a] * y[..., t.b]
            out[..., offsets[l3] + t.output] += w[..., p] * value

    return out


def close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def check(f_ref, f, args):
    """Values, first and second derivatives of f against f_ref."""
    args = tuple(t.clone().requires_grad_(True) for t in args)
    close(f(*args), f_ref(*args))
    # an input the output does not depend on has zero derivatives
    grad = functools.partial(
        torch.autograd.grad, allow_unused=True, materialize_grads=True
    )
    ga = grad(f_ref(*args).pow(2).sum(), args, create_graph=True)
    gb = grad(f(*args).pow(2).sum(), args, create_graph=True)
    for u, v in zip(ga, gb):
        close(v, u)
    ha = grad(sum(g.sum() for g in ga), args)
    hb = grad(sum(g.sum() for g in gb), args)
    for u, v in zip(ha, hb):
        close(v, u)


def check_gpu_precision(actual, reference):
    """Check float32 accuracy against a same-input float64 oracle.

    Both relative L2 and maximum error relative to the largest reference entry
    must be at most 5e-6. An entirely zero oracle uses an absolute 1e-6 bound.
    Each output/derivative tensor is checked independently, including finiteness.
    """
    for index, (value, oracle) in enumerate(zip(actual, reference, strict=True)):
        assert value.shape == oracle.shape, f"shape mismatch in output {index}"
        assert value.dtype == torch.float32, f"expected float32 output {index}"
        assert oracle.dtype == torch.float64, f"expected float64 oracle {index}"
        value, oracle = value.detach().double(), oracle.detach()
        assert torch.isfinite(value).all(), f"nonfinite output {index}"
        assert torch.isfinite(oracle).all(), f"nonfinite oracle {index}"
        if not oracle.numel():
            continue
        error = value - oracle
        peak = oracle.abs().max()
        if peak == 0:
            assert error.abs().max() <= 1e-6, f"zero-oracle output {index}"
            continue
        relative_l2 = error.norm() / oracle.norm()
        scaled_max = error.abs().max() / peak
        assert relative_l2 <= 5e-6, f"output {index}: relative L2 {relative_l2.item()}"
        assert scaled_max <= 5e-6, f"output {index}: scaled max {scaled_max.item()}"

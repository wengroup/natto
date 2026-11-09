"""Tests for the tensor-product expressions of `natto.expression`."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from natto.compact import (
    get_compact_coupling,
    get_compact_harmonic,
    get_compact_rotation,
    get_lift,
    get_monomials,
)
from natto.expression import align_x, get_tp_expression, share, symmetrize


def all_paths(L1, L2, L3):
    return [
        (l1, l2, l3)
        for l3 in range(L3 + 1)
        for l1, l2 in itertools.product(range(L1 + 1), range(L2 + 1))
        if abs(l1 - l2) <= l3 <= l1 + l2
    ]


def path_value(expr, p, x, y):
    """Path p of an expression on single inputs, term by term, without w_p."""
    l3 = expr.paths[p][2]
    z = np.zeros(2 * l3 + 1)
    for t in expr.terms[p]:
        z[t.output] += expr.coefficient(p, t) * x[t.a] * y[t.b]

    return z


@pytest.mark.parametrize("L", [1, 2, 3])
def test_matches_coupling(L):
    # every path, odd ones included, against its dense compact coupling
    expr = get_tp_expression(all_paths(L, L, L))
    rng = np.random.default_rng(L)
    x, y = rng.normal(size=(2, (L + 1) ** 2))
    for p, (l1, l2, l3) in enumerate(expr.paths):
        K = get_compact_coupling(l1, l2, l3).numpy()
        xs, ys = x[l1 * l1 : (l1 + 1) ** 2], y[l2 * l2 : (l2 + 1) ** 2]
        np.testing.assert_allclose(
            path_value(expr, p, x, y),
            np.einsum("ijk, j, k -> i", K, xs, ys),
            atol=1e-12,
        )


def test_sharing_accounts_for_every_term():
    # the analysis only groups terms: each term uses exactly one listed product
    expr = get_tp_expression(all_paths(2, 2, 2))
    sharing = share(expr)
    used = sorted(u for users in sharing.users for u in users)
    assert used == [
        (p, n) for p, terms in enumerate(expr.terms) for n in range(len(terms))
    ]
    for (a, b), users in zip(sharing.products, sharing.users):
        for p, n in users:
            assert (expr.terms[p][n].a, expr.terms[p][n].b) == (a, b)
    assert sharing.shared


@pytest.mark.parametrize("L", [1, 2, 3])
def test_symmetrize_self_product(L):
    expr = get_tp_expression(all_paths(L, L, L))
    sym = symmetrize(expr)
    x = np.random.default_rng(10 + L).normal(size=(L + 1) ** 2)
    for p in range(len(expr.paths)):
        np.testing.assert_allclose(
            path_value(sym, p, x, x), path_value(expr, p, x, x), atol=1e-12
        )
    # antisymmetric paths vanish; nothing else does
    for (l1, l2, l3), terms in zip(sym.paths, sym.terms):
        assert (len(terms) == 0) == (l1 == l2 and (l1 + l2 + l3) % 2 == 1)
    assert sym.counts()["terms"] < expr.counts()["terms"]


def harmonics(n, L):
    """Compact harmonics of weights 0, ..., L of the unit vector n, flattened."""
    out = []
    for ell in range(L + 1):
        monomials = [np.prod(n ** np.array(m)) for m in get_monomials(ell)]
        out.append(get_compact_harmonic(ell).numpy() @ monomials)

    return np.concatenate(out)


def test_align_x():
    # in a frame with Q n = x, each path is its aligned map between rotations:
    # K_p(x, h(n)) = D(Q)^-1 M_p D(Q) x
    L = 3
    expr = get_tp_expression(all_paths(L, L, L))
    rng = np.random.default_rng(0)
    x, n = rng.normal(size=(L + 1) ** 2), rng.normal(size=3)
    n /= np.linalg.norm(n)
    v = n - np.eye(3)[0]
    Q = np.diag([1.0, 1.0, -1.0]) @ (np.eye(3) - 2 * np.outer(v, v) / (v @ v))
    Dx = np.concatenate(
        [
            get_compact_rotation(Q, ell) @ x[ell**2 : (ell + 1) ** 2]
            for ell in range(L + 1)
        ]
    )
    for p, M in enumerate(align_x(expr)):
        l3 = expr.paths[p][2]
        np.testing.assert_allclose(
            path_value(expr, p, x, harmonics(n, L)),
            get_compact_rotation(Q.T, l3) @ (M.numpy() @ Dx),
            atol=1e-12,
        )


def _cartesian(q, ell):
    U = get_lift(ell).numpy().reshape(3**ell, 2 * ell + 1)

    return (U @ q).reshape((3,) * ell) if ell else q[0]


def _A(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _ax(B):
    return np.array([B[2, 1], B[0, 2], B[1, 0]])


_I = np.eye(3)

# Scalar s, vector v, symmetric traceless Q (first input), then t, w, P (second):
# each path through weight two as a Cartesian expression and its constant
EXPLICIT = {
    (0, 0, 0): (lambda s, t: s * t, 1),
    (0, 1, 1): (lambda s, w: s * w, 1),
    (0, 2, 2): (lambda s, P: s * P, 1),
    (1, 0, 1): (lambda v, t: v * t, 1),
    (1, 1, 0): (lambda v, w: v @ w, 1),
    (1, 1, 1): (lambda v, w: np.cross(v, w), 1),
    (1, 1, 2): (
        lambda v, w: np.outer(v, w) + np.outer(w, v) - 2 / 3 * (v @ w) * _I,
        Fraction(3, 4),
    ),
    (1, 2, 1): (lambda v, P: P @ v, 1),
    (1, 2, 2): (lambda v, P: _A(v) @ P - P @ _A(v), Fraction(2, 3)),
    (2, 0, 2): (lambda Q, t: Q * t, 1),
    (2, 1, 1): (lambda Q, w: Q @ w, 1),
    (2, 1, 2): (lambda Q, w: _A(w) @ Q - Q @ _A(w), Fraction(-2, 3)),
    (2, 2, 0): (lambda Q, P: np.trace(Q @ P), Fraction(2, 3)),
    (2, 2, 1): (lambda Q, P: _ax(Q @ P - P @ Q), Fraction(-4, 9)),
    (2, 2, 2): (lambda Q, P: Q @ P + P @ Q - 2 / 3 * np.trace(Q @ P) * _I, 1),
}


@pytest.mark.parametrize("path", list(EXPLICIT))
def test_explicit_weight_two(path):
    # every path through weight two is its Cartesian expression times a constant
    l1, l2, l3 = path
    form, constant = EXPLICIT[path]
    expr = get_tp_expression([path])
    rng = np.random.default_rng(sum(path))
    x = rng.standard_normal((l1 + 1) ** 2)
    y = rng.standard_normal((l2 + 1) ** 2)
    z = _cartesian(path_value(expr, 0, x, y), l3)
    a = _cartesian(x[l1 * l1 :], l1)
    b = _cartesian(y[l2 * l2 :], l2)
    np.testing.assert_allclose(z, float(constant) * np.asarray(form(a, b)), atol=1e-14)

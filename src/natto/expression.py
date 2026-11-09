"""Exact expressions of weighted tensor products in compact coordinates.

A weighted tensor product of compact features x (weights 0, ..., L1) and y (weights
0, ..., L2) sums the couplings of its paths p = (l1, l2, l3), each scaled by a
coefficient w_p:

    z[l3, i] = sum_p w_p sum_jk K_p[i, j, k] x[l1, j] y[l2, k].

`get_tp_expression` writes this sum out exactly, path by path, as its nonzero terms
c x[a] y[b] with the coefficients folded from the compact couplings. That form is
canonical and shares nothing between paths or output components. `share` finds which
products x[a] y[b] recur, and in which paths and outputs. `symmetrize` rewrites the
expression of a self-product, where x = y, merging terms that differ only by the
order of their factors. `align_x` fixes y to the harmonics of the x direction,
leaving a linear map of x per path.

Compact features are flattened in weight order: weight l occupies positions
l^2, ..., (l + 1)^2 - 1, the layout of `natto.compact`.
"""

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

from natto.compact import (
    CompactArray,
    get_compact_coupling,
    get_compact_harmonic,
    get_monomials,
)
from natto.rational import square_free_split

Path = tuple[int, int, int]


@dataclass(frozen=True)
class Term:
    """One nonzero term ``coefficient * sqrt(radicand) * x[a] * y[b]`` of a path.

    Attributes:
        output: Component i of the path's output weight l3, 0 <= i < 2 l3 + 1.
        a: Index into the flattened first input.
        b: Index into the flattened second input.
        coefficient: The rational part of the coefficient; the path's radicand
            gives the rest.
    """

    output: int
    a: int
    b: int
    coefficient: Fraction


@dataclass(frozen=True)
class TPExpression:
    """A weighted tensor product as the exact nonzero terms of each path.

    Attributes:
        paths: The paths (l1, l2, l3), in the order of their coefficients w_p.
        L1: Maximum weight of the first input, which sets its layout; it may exceed
            every l1 of the paths.
        L2: Maximum weight of the second input, likewise.
        terms: For each path, its nonzero terms, ordered by output component.
        radicands: For each path, the square-free integer whose square root
            multiplies all its coefficients.
    """

    paths: tuple[Path, ...]
    L1: int
    L2: int
    terms: tuple[tuple[Term, ...], ...]
    radicands: tuple[int, ...]

    @property
    def path_L1(self) -> int:
        """The largest l1 of the paths; inputs above it are not read."""
        return max(p[0] for p in self.paths)

    @property
    def path_L2(self) -> int:
        """The largest l2 of the paths; inputs above it are not read."""
        return max(p[1] for p in self.paths)

    @property
    def output_weights(self) -> tuple[int, ...]:
        """The output weights, in increasing order."""
        return tuple(sorted({l3 for _, _, l3 in self.paths}))

    def coefficient(self, path: int, term: Term) -> float:
        """The float value of a term's coefficient on the given path."""
        return float(term.coefficient) * math.sqrt(self.radicands[path])

    def counts(self) -> dict[str, int]:
        """The size of the expression.

        Returns:
            ``terms``: the nonzero terms; ``products``: the distinct products
            x[a] y[b] among them.
        """
        return dict(
            terms=sum(len(t) for t in self.terms), products=len(share(self).products)
        )


@dataclass(frozen=True)
class Sharing:
    """Which products x[a] y[b] recur across the paths and outputs of an expression.

    Attributes:
        products: The distinct products, as index pairs (a, b), in order of first
            use.
        users: For each product, the (path, term index) pairs that use it.
    """

    products: tuple[tuple[int, int], ...]
    users: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def shared(self) -> tuple[int, ...]:
        """The products used by more than one term."""
        return tuple(i for i, u in enumerate(self.users) if len(u) > 1)


def get_tp_expression(
    paths: tuple[Path, ...] | list[Path],
    normalize: str = "legendre",
    L1: int | None = None,
    L2: int | None = None,
) -> TPExpression:
    """The exact terms of a weighted tensor product over the given paths.

    Args:
        paths: The paths (l1, l2, l3), one coefficient w_p each, in order.
        normalize: Normalization of the couplings, as for
            `natto.compact.get_compact_coupling`.
        L1: Maximum weight of the first input; the largest l1 of the paths if None.
        L2: Maximum weight of the second input; the largest l2 of the paths if None.

    Returns:
        The expression; nothing is shared between paths or output components.

    Raises:
        ValueError: If there are no paths, a path violates the triangle condition,
            or reads an input weight above L1 or L2.
    """
    return _get_tp_expression(tuple(tuple(p) for p in paths), normalize, L1, L2)


@functools.cache
def share(expression: TPExpression) -> Sharing:
    """Find the products that the terms of an expression have in common.

    Args:
        expression: The expression to analyze; it is not changed.

    Returns:
        The distinct products and the terms that use each.
    """
    index: dict[tuple[int, int], int] = {}
    users: list[list[tuple[int, int]]] = []
    for p, terms in enumerate(expression.terms):
        for n, t in enumerate(terms):
            i = index.setdefault((t.a, t.b), len(index))
            if i == len(users):
                users.append([])
            users[i].append((p, n))

    return Sharing(tuple(index), tuple(tuple(u) for u in users))


@functools.cache
def symmetrize(expression: TPExpression) -> TPExpression:
    """The expression of a self-product, with x[a] x[b] and x[b] x[a] merged.

    When both inputs are the same tensor, terms that differ only by the order of
    their two factors combine into one, with a <= b, and terms whose coefficients
    cancel are dropped. A path with l1 = l2 and odd l1 + l2 + l3 is antisymmetric in
    its two inputs and loses all its terms.

    Args:
        expression: An expression whose two inputs have the same maximum weight.

    Returns:
        An expression equal to the original whenever x = y.

    Raises:
        ValueError: If the inputs have different maximum weights.
    """
    if expression.L1 != expression.L2:
        raise ValueError("A self-product needs inputs of the same maximum weight.")

    paths = []
    for p, terms in enumerate(expression.terms):
        merged: dict[tuple[int, int, int], Fraction] = {}
        for t in terms:
            key = (t.output, min(t.a, t.b), max(t.a, t.b))
            merged[key] = merged.get(key, Fraction(0)) + t.coefficient
        paths.append(
            tuple(Term(i, a, b, c) for (i, a, b), c in sorted(merged.items()) if c)
        )

    return TPExpression(
        paths=expression.paths,
        L1=expression.L1,
        L2=expression.L2,
        terms=tuple(paths),
        radicands=expression.radicands,
    )


@functools.cache
def align_x(
    expression: TPExpression, normalize: str = "legendre"
) -> tuple[CompactArray, ...]:
    """Each path with y the compact harmonics h of the unit vector x.

    Every rotation Q with Q n = x turns a product with the harmonics of n into this
    one: K_p(x, h(n)) = D(Q)^-1 K_p(D(Q) x, h(x)), with D the compact rotations. Only
    the x^l2 monomial of h_l2 survives at x, so h(x) is a fixed sparse vector, and
    each path becomes the linear map

        M_p[i, a] = sum_b K_p[i, a, b] h_l2(x)[b].

    Args:
        expression: The expression; its second input is replaced.
        normalize: Normalization of the harmonics, as for
            `natto.compact.get_compact_harmonic`.

    Returns:
        For each path, M_p of shape (2 l3 + 1, (L1 + 1)^2), with the column of x[a]
        at its flattened index a.
    """
    maps = []
    for p, ((_, l2, l3), terms) in enumerate(zip(expression.paths, expression.terms)):
        h = get_compact_harmonic(l2, normalize=normalize)
        x_axis = get_monomials(l2).index((l2, 0, 0))
        root, radicand = square_free_split(expression.radicands[p] * h.radicand)
        entries: dict[tuple[int, int], Fraction] = {}
        for t in terms:
            value = h.entries.get((t.b - l2 * l2, x_axis), Fraction(0))
            key = (t.output, t.a)
            entries[key] = entries.get(key, Fraction(0)) + root * t.coefficient * value
        shape = (2 * l3 + 1, (expression.L1 + 1) ** 2)
        maps.append(
            CompactArray(shape, {k: v for k, v in entries.items() if v}, radicand)
        )

    return tuple(maps)


@functools.cache
def _get_tp_expression(
    paths: tuple[Path, ...], normalize: str, L1: int | None, L2: int | None
) -> TPExpression:
    if not paths:
        raise ValueError("A tensor product needs at least one path.")
    path_L1, path_L2 = max(p[0] for p in paths), max(p[1] for p in paths)
    L1 = path_L1 if L1 is None else L1
    L2 = path_L2 if L2 is None else L2
    if path_L1 > L1 or path_L2 > L2:
        raise ValueError(f"A path reads an input weight above L1={L1} or L2={L2}.")

    terms, radicands = [], []
    for l1, l2, l3 in paths:
        K = get_compact_coupling(l1, l2, l3, normalize=normalize)
        radicands.append(K.radicand)
        terms.append(
            tuple(
                Term(i, l1 * l1 + j, l2 * l2 + k, value)
                for (i, j, k), value in sorted(K.entries.items())
            )
        )

    return TPExpression(
        paths=paths,
        L1=L1,
        L2=L2,
        terms=tuple(terms),
        radicands=tuple(radicands),
    )

"""Compact coordinates of irreducible Cartesian tensors.

An ICT of weight l is a symmetric traceless rank-l tensor. Its full array has 3^l
entries but only 2l + 1 of them are independent. This module stores a chosen set of
2l + 1 literal components and builds, exactly, every operator that works in those
coordinates.

## The retained components

Write T(a, b, c) for the component of a symmetric tensor with a indices x, b indices
y and c indices z. Tracelessness gives, for c >= 2,

    T(a, b, c) = -T(a + 2, b, c - 2) - T(a, b + 2, c - 2),

so every component reduces to those with at most one z index. These are retained, in
the order

    x^l, x^(l-1) y, ..., y^l,   x^(l-1) z, ..., y^(l-1) z,

for example (xx, xy, yy, xz, yz) at weight two. Axes are numbered x, y, z = 0, 1, 2,
the order of natto's arrays.

## The maps

- The lift U_l (3^l x (2l+1), integer) rebuilds the full tensor, T = U_l q.
- The selection S_l ((2l+1) x 3^l, 0/1) gathers the retained components, q = S_l T.
  S_l U_l = I; on a raw tensor that is not an ICT, a gather does not project.
- The metric G_l = U_l^T U_l gives the Frobenius product, <T, T'> = q^T G_l q'.
- The compact coupling K^C = S_d K (U_a (x) U_b), of shape (2d+1, 2a+1, 2b+1).
- The compact harmonic, c_l S_l E_l n^(x)l, as a polynomial in the components of n.
- The compact rotation D_l(R) = S_l R^(x)l U_l, and its generators J_l.
- The compact extraction S_l A and embedding B U_l of a physical tensor space.

Everything is exact until `CompactArray.numpy`, and cached by its arguments. The
cached objects are shared, so they are immutable: entries and dictionaries of
operators are read-only mappings, and `numpy` and `exact` return new arrays.
"""

import functools
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from natto.coupling import get_coupling_operator
from natto.harmonics import get_harmonic_operator
from natto.reduction import (
    Basis,
    get_embedding_operators,
    get_extraction_operators,
)
from natto.symbolic import Operator, _nonzero_entries


@dataclass(frozen=True)
class CompactArray:
    """An exact sparse array: nonzero entries with rational values, times a root.

    The array is `sqrt(radicand)` times the entries, the convention `Operator` uses,
    so an orthonormal head map stays exact.

    Attributes:
        shape: The shape of the array.
        entries: The nonzero entries, keyed by their index tuple, as a read-only
            mapping over a private copy of what is passed in.
        radicand: The square-free integer whose square root multiplies every entry.
    """

    shape: tuple[int, ...]
    entries: Mapping[tuple[int, ...], Fraction]
    radicand: int = 1

    def __post_init__(self):
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))

    def __reduce__(self):
        # a read-only mapping cannot be pickled or copied by itself
        return (CompactArray, (self.shape, dict(self.entries), self.radicand))

    @property
    def nnz(self) -> int:
        """The number of nonzero entries."""
        return len(self.entries)

    def numpy(self) -> np.ndarray:
        """The array as a dense float64 numpy array, new on every call."""
        out = np.zeros(self.shape, dtype=np.float64)
        for index, value in self.entries.items():
            out[index] = float(value)
        if self.radicand != 1:
            out = out * math.sqrt(self.radicand)

        return out

    def exact(self) -> np.ndarray:
        """A new dense object array of `Fraction`, ignoring the radicand."""
        out = np.full(self.shape, Fraction(0), dtype=object)
        for index, value in self.entries.items():
            out[index] = value

        return out


def num_components(ell: int) -> int:
    """The number of independent components of a weight-l ICT, 2l + 1."""
    _check_weight(ell)

    return 2 * ell + 1


@functools.cache
def get_retained_components(ell: int) -> tuple[tuple[int, int, int], ...]:
    """The retained components of weight l, as axis counts (a, b, c), in order.

    `a`, `b` and `c` count the indices x, y and z, so (1, 0, 1) is T_xz. The first
    l + 1 have no z, from x^l down to y^l; the last l have one.
    """
    _check_weight(ell)
    no_z = [(a, ell - a, 0) for a in range(ell, -1, -1)]
    one_z = [(a, ell - 1 - a, 1) for a in range(ell - 1, -1, -1)]

    return tuple(no_z + one_z)


@functools.cache
def get_retained_indices(ell: int) -> tuple[tuple[int, ...], ...]:
    """The full-array index of each retained component, its indices sorted.

    The selection gathers each component at this index; any permutation of it would
    do, since the tensor is symmetric.
    """
    return tuple(_counts_to_index(counts) for counts in get_retained_components(ell))


@functools.cache
def get_monomials(ell: int) -> tuple[tuple[int, int, int], ...]:
    """The degree-l monomials x^a y^b z^c, as exponents, in a fixed order.

    The order is decreasing in a, then in b. The compact harmonic is a matrix over
    these.
    """
    _check_weight(ell)

    return tuple(
        (a, b, ell - a - b) for a in range(ell, -1, -1) for b in range(ell - a, -1, -1)
    )


@functools.cache
def get_lift(ell: int) -> CompactArray:
    """The lift U_l, which rebuilds the full ICT from its compact components.

    Entry (alpha, j), with alpha a full index tuple, is the integer coefficient of
    retained component j in component alpha. It follows from repeating the trace
    recurrence on the axis counts of alpha.
    """
    retained = {counts: j for j, counts in enumerate(get_retained_components(ell))}
    entries = {}
    for alpha in itertools.product(range(3), repeat=ell):
        for counts, value in _reduce_counts(_index_to_counts(alpha)).items():
            entries[(*alpha, retained[counts])] = Fraction(value)

    return CompactArray((3,) * ell + (2 * ell + 1,), entries)


@functools.cache
def get_lift_rows(ell: int) -> CompactArray:
    """The distinct rows of the lift U_l, one per monomial, in `get_monomials` order.

    A row of U_l depends only on the axis counts (a, b, c) of its full index, so
    the (l + 1)(l + 2) / 2 rows of the monomials are all of its distinct rows. They
    come from the trace recurrence directly, without the 3^l rows of `get_lift`.

    Args:
        ell: The weight.

    Returns:
        Shape (number of monomials, 2 l + 1); row m is U_l at any full index with
        the axis counts of monomial m.
    """
    retained = {counts: j for j, counts in enumerate(get_retained_components(ell))}
    entries = {}
    for m, counts in enumerate(get_monomials(ell)):
        for key, value in _reduce_counts(counts).items():
            entries[(m, retained[key])] = Fraction(value)

    return CompactArray((len(get_monomials(ell)), 2 * ell + 1), entries)


@functools.cache
def get_selection(ell: int) -> CompactArray:
    """The selection S_l, which gathers the retained components of a full tensor.

    Entry (j, alpha) is one where alpha is the sorted index of retained component j.
    """
    entries = {
        (j, *alpha): Fraction(1) for j, alpha in enumerate(get_retained_indices(ell))
    }

    return CompactArray((2 * ell + 1,) + (3,) * ell, entries)


@functools.cache
def get_metric(ell: int) -> CompactArray:
    """The metric G_l = U_l^T U_l, the Frobenius product in compact coordinates.

    It is a positive definite integer matrix: G_l[j, k] counts, with the reconstruction
    coefficients as weights, the full components that retained components j and k
    both contribute to.
    """
    # Permutations of a Cartesian index share one lift row. Count them once.
    retained = {counts: j for j, counts in enumerate(get_retained_components(ell))}
    entries = {}
    for counts in get_monomials(ell):
        a, b, _ = counts
        multiplicity = math.comb(ell, a) * math.comb(ell - a, b)
        row = _reduce_counts(counts)
        for left, u in row.items():
            for right, v in row.items():
                key = retained[left], retained[right]
                entries[key] = entries.get(key, 0) + multiplicity * u * v

    size = len(retained)

    return CompactArray(
        (size, size), {key: Fraction(value) for key, value in entries.items() if value}
    )


@functools.cache
def get_compact_coupling(
    l1: int, l2: int, l3: int, normalize: str = "legendre"
) -> CompactArray:
    """The compact coupling K^C = S_l3 K (U_l1 (x) U_l2), of shape (2l3+1, 2l1+1, 2l2+1).

    With x and y the compact components of X and Y, the compact components of their
    weight-l3 coupling are z_i = sum_jk K^C[i, j, k] x_j y_k. Paths with odd
    l1 + l2 + l3 carry one Levi-Civita symbol, and pick up det R under an improper
    rotation.

    Args:
        l1: Weight of the first input.
        l2: Weight of the second input.
        l3: Weight of the output.
        normalize: Passed to `natto.get_coupling_operator`.

    Raises:
        ValueError: If the weights violate the triangle condition.
    """
    for ell in (l1, l2, l3):
        _check_weight(ell)
    if not abs(l1 - l2) <= l3 <= l1 + l2:
        raise ValueError(f"({l1}, {l2}) -> {l3} violates the triangle condition")

    K = get_coupling_operator(l1, l2, l3, normalize=normalize)
    full = _exact_entries(K, ("z", "x", "y"))
    rows = {alpha: i for i, alpha in enumerate(get_retained_indices(l3))}
    lift1 = _lift_rows(l1)
    lift2 = _lift_rows(l2)

    entries: dict[tuple[int, int, int], Fraction] = {}
    for index, value in full.items():
        i = rows.get(index[:l3])
        if i is None:
            continue
        beta, gamma = index[l3 : l3 + l1], index[l3 + l1 :]
        for j, u in lift1[beta]:
            for k, v in lift2[gamma]:
                key = (i, j, k)
                entries[key] = entries.get(key, Fraction(0)) + value * u * v
    entries = {key: value for key, value in entries.items() if value != 0}

    return CompactArray((2 * l3 + 1, 2 * l1 + 1, 2 * l2 + 1), entries, K.radicand)


@functools.cache
def get_compact_harmonic(ell: int, normalize: str = "legendre") -> CompactArray:
    """The compact harmonic of weight l, as a matrix over the degree-l monomials.

    Row j, column m is the coefficient of monomial m (`get_monomials`) in retained
    component j of the Cartesian harmonic of a unit vector n. It already includes
    the multiplicity l! / (a! b! c!) of each monomial in the polyadic, and the trace
    projection, which a gather alone would not do.

    Args:
        ell: The weight.
        normalize: Passed to `natto.get_harmonic_operator`; `legendre` makes the
            harmonic generate the Legendre polynomials.
    """
    H = get_harmonic_operator(ell, normalize=normalize)
    order = ("ict", *(f"vector_{k + 1}" for k in range(ell)))
    full = _exact_entries(H, order)
    rows = {alpha: j for j, alpha in enumerate(get_retained_indices(ell))}
    columns = {counts: m for m, counts in enumerate(get_monomials(ell))}

    entries: dict[tuple[int, int], Fraction] = {}
    for index, value in full.items():
        j = rows.get(index[:ell])
        if j is None:
            continue
        key = (j, columns[_index_to_counts(index[ell:])])
        entries[key] = entries.get(key, Fraction(0)) + value
    entries = {key: value for key, value in entries.items() if value != 0}

    return CompactArray((2 * ell + 1, len(columns)), entries, H.radicand)


@functools.cache
def get_compact_generators(ell: int) -> tuple[CompactArray, CompactArray, CompactArray]:
    """The compact rotation generators J_l(e_x), J_l(e_y), J_l(e_z).

    J_l(a) is the derivative of D_l(exp(t [a]_x)) at t = 0, with [a]_x v = a x v. It
    is S_l (sum over slots of [a]_x acting on that slot) U_l, an integer matrix, and
    satisfies J^T G + G J = 0.
    """
    lift = _lift_columns(ell)
    size = 2 * ell + 1
    generators = []
    for axis in range(3):
        cross = _cross_matrix(axis)
        entries = {}
        for i, alpha in enumerate(get_retained_indices(ell)):
            for j in range(size):
                value = 0
                for slot in range(ell):
                    for beta_slot in range(3):
                        c = cross[alpha[slot]][beta_slot]
                        if c == 0:
                            continue
                        beta = alpha[:slot] + (beta_slot,) + alpha[slot + 1 :]
                        value += c * lift[j].get(beta, 0)
                if value:
                    entries[i, j] = Fraction(value)
        generators.append(CompactArray((size, size), entries))

    return tuple(generators)


def get_compact_rotation(R: np.ndarray, ell: int) -> np.ndarray:
    """The compact rotation D_l(R) = S_l R^(x)l U_l, numerically.

    Then D_l(R1 R2) = D_l(R1) D_l(R2), D_l(R)^-1 = D_l(R^T) and
    D_l(R)^T G_l D_l(R) = G_l. It is not orthogonal unless G_l is the identity.

    Args:
        R: An orthogonal 3 x 3 matrix, or a batch of them with shape (..., 3, 3).
        ell: The weight.

    Returns:
        An array of shape (..., 2l+1, 2l+1).
    """
    R = np.asarray(R, dtype=np.float64)
    lift = get_lift(ell).numpy().reshape(3**ell, 2 * ell + 1)
    rows = []
    for alpha in get_retained_indices(ell):
        row = np.ones(R.shape[:-2] + (1,))
        for a in alpha:
            row = (row[..., :, None] * R[..., a, None, :]).reshape(R.shape[:-2] + (-1,))
        rows.append(row)
    rows = np.stack(rows, axis=-2)

    return rows @ lift


@functools.cache
def get_compact_extraction(
    n: int, symmetry: str | None = None, basis: Basis = "dual"
) -> Mapping[tuple[int, int], CompactArray]:
    """The compact extraction S_l A_lp of each weight and channel of a tensor space.

    Entry (j, alpha) of the operator keyed (l, p) takes a rank-n Cartesian tensor,
    flattened over its n indices, to compact component j of its channel-p ICT of
    weight l. No full ICT is formed.

    Args:
        n: Rank of the Cartesian tensor.
        symmetry: Its intrinsic symmetry, as for `natto.get_reduction`.
        basis: `dual` or `orthonormal`, as for `natto.get_reduction`.
    """
    operators = get_extraction_operators(n, symmetry=symmetry, basis=basis)
    result = {}
    for (ell, p), A in operators.items():
        full = _exact_entries(A, ("ict", "gct"))
        rows = {alpha: j for j, alpha in enumerate(get_retained_indices(ell))}
        entries = {}
        for index, value in full.items():
            j = rows.get(index[:ell])
            if j is not None:
                entries[(j, *index[ell:])] = value
        result[ell, p] = CompactArray((2 * ell + 1,) + (3,) * n, entries, A.radicand)

    return MappingProxyType(result)


@functools.cache
def get_compact_embedding(
    n: int, symmetry: str | None = None, basis: Basis = "dual"
) -> Mapping[tuple[int, int], CompactArray]:
    """The compact embedding B_lp U_l of each weight and channel of a tensor space.

    Entry (alpha, j) of the operator keyed (l, p) takes compact component j of a
    channel-p ICT of weight l to its contribution at index alpha of the rank-n
    tensor. Summing over every weight and channel rebuilds the tensor.

    Args:
        n: Rank of the Cartesian tensor.
        symmetry: Its intrinsic symmetry, as for `natto.get_reduction`.
        basis: `dual` or `orthonormal`, as for `natto.get_reduction`.
    """
    operators = get_embedding_operators(n, symmetry=symmetry, basis=basis)
    result = {}
    for (ell, p), B in operators.items():
        full = _exact_entries(B, ("gct", "ict"))
        lift = _lift_rows(ell)
        entries: dict[tuple[int, ...], Fraction] = {}
        for index, value in full.items():
            gamma, alpha = index[:n], index[n:]
            for j, u in lift[alpha]:
                key = (*gamma, j)
                entries[key] = entries.get(key, Fraction(0)) + value * u
        entries = {key: value for key, value in entries.items() if value != 0}
        result[ell, p] = CompactArray((3,) * n + (2 * ell + 1,), entries, B.radicand)

    return MappingProxyType(result)


def _check_weight(ell: int) -> None:
    if isinstance(ell, bool) or not isinstance(ell, int) or ell < 0:
        raise ValueError(f"The weight must be a nonnegative int, got {ell!r}")


def _index_to_counts(index: Sequence[int]) -> tuple[int, int, int]:
    return (index.count(0), index.count(1), index.count(2))


def _counts_to_index(counts: tuple[int, int, int]) -> tuple[int, ...]:
    a, b, c = counts
    return (0,) * a + (1,) * b + (2,) * c


@functools.cache
def _reduce_counts(counts: tuple[int, int, int]) -> Mapping[tuple[int, int, int], int]:
    """A component with these axis counts, as integer multiples of retained ones."""
    a, b, c = counts
    if c <= 1:
        return MappingProxyType({counts: 1})
    result: dict[tuple[int, int, int], int] = {}
    for reduced in ((a + 2, b, c - 2), (a, b + 2, c - 2)):
        for key, value in _reduce_counts(reduced).items():
            result[key] = result.get(key, 0) - value

    return MappingProxyType({key: value for key, value in result.items() if value})


@functools.cache
def _lift_rows(ell: int) -> Mapping[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """For each full index, its nonzero lift entries as (column, integer) pairs."""
    lift = get_lift(ell)
    rows: dict[tuple[int, ...], list] = {
        alpha: [] for alpha in itertools.product(range(3), repeat=ell)
    }
    for index, value in lift.entries.items():
        rows[index[:-1]].append((index[-1], int(value)))

    return MappingProxyType({alpha: tuple(pairs) for alpha, pairs in rows.items()})


@functools.cache
def _lift_columns(ell: int) -> tuple[Mapping[tuple[int, ...], int], ...]:
    """For each retained component, the full indices it contributes to."""
    columns: list[dict] = [{} for _ in range(2 * ell + 1)]
    for index, value in get_lift(ell).entries.items():
        columns[index[-1]][index[:-1]] = int(value)

    return tuple(MappingProxyType(column) for column in columns)


def _cross_matrix(axis: int) -> list[list[int]]:
    """[e_axis]_x, the matrix with [a]_x v = a x v."""
    a = [0, 0, 0]
    a[axis] = 1
    return [
        [0, -a[2], a[1]],
        [a[2], 0, -a[0]],
        [-a[1], a[0], 0],
    ]


def _exact_entries(
    operator: Operator, order: Sequence[str]
) -> dict[tuple[int, ...], Fraction]:
    """The nonzero entries of an operator, exactly, ignoring its radicand.

    The axes follow the groups in `order`, as `Operator.evaluate` arranges them.
    """
    signature = operator.signature
    axes = [slot for name in order for slot in signature.slots(name)]
    size = signature.size
    stride = [0] * size
    for position, slot in enumerate(axes):
        stride[slot] = 3 ** (size - 1 - position)

    flat: dict[int, Fraction] = {}
    for term, coefficient in operator.terms.items():
        indices, signs = _nonzero_entries(term, stride)
        for index, sign in zip(indices.tolist(), signs.tolist()):
            flat[index] = flat.get(index, Fraction(0)) + coefficient * int(sign)

    entries = {}
    for index, value in flat.items():
        if value != 0:
            entries[tuple(int(d) for d in np.unravel_index(index, (3,) * size))] = value

    return entries

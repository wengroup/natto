"""Tests for the compact coordinates of `natto.compact`.

Every compact operator is checked against the full Cartesian operator it comes from:
lifting a compact result must give the full result. The exact identities -- the
round trip, the metric, covariance under proper and improper rotations -- are checked
on top of that, and a few counts are pinned so that a
change of convention shows up as a failing number rather than a silent drift.
"""

import copy
import itertools
import pickle
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg

from natto.compact import (
    CompactArray,
    get_compact_coupling,
    get_compact_embedding,
    get_compact_extraction,
    get_compact_generators,
    get_compact_harmonic,
    get_compact_rotation,
    get_lift,
    get_lift_rows,
    get_metric,
    get_monomials,
    get_retained_components,
    get_selection,
)
from natto.coupling import get_coupling_operator
from natto.harmonics import get_harmonic_operator
from natto.intrinsic_symmetry import impose_symmetry
from natto.natural_projector import get_random_natural_tensor
from natto.reduction import get_extraction_operators, get_gram_matrices
from natto.symbolic import act
from natto.utils import is_symmetric_traceless

#: Weights the single-weight maps are checked at, past the L = 3 of the models.
WEIGHTS = range(6)

#: Every ordered triangle-allowed path through L = 3, and a selection at weight 4.
PATHS = [
    (a, b, d)
    for a, b, d in itertools.product(range(4), repeat=3)
    if abs(a - b) <= d <= a + b
] + [(4, 4, 4), (4, 4, 0), (4, 3, 1), (2, 4, 3), (4, 2, 4), (3, 4, 5), (4, 3, 6)]

#: Physical tensor spaces of the heads, with their irreducible content.
SPACES = [
    (2, None),
    (2, "ij=ji"),
    (3, None),
    (3, "ijk=ikj"),
    (4, "ijkl=jikl=klij"),
]

RTOL = 1e-12


def flat(array: np.ndarray, ell: int) -> np.ndarray:
    """Flatten the leading l axes of 3 into one."""
    return array.reshape((3**ell,) + array.shape[ell:])


def compact(T: np.ndarray, ell: int) -> np.ndarray:
    """The compact components of a full ICT, by the selection."""
    return flat(get_selection(ell).numpy().T, ell).T @ T.reshape(-1)


def lift(q: np.ndarray, ell: int) -> np.ndarray:
    """The full ICT of compact components."""
    return (flat(get_lift(ell).numpy(), ell) @ q).reshape((3,) * ell)


def random_rotation(seed: int, proper: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q if proper else -Q


def rotate_full(T: np.ndarray, R: np.ndarray) -> np.ndarray:
    for axis in range(T.ndim):
        T = np.moveaxis(np.tensordot(R, T, axes=([1], [axis])), 0, axis)
    return T


def test_order():
    assert get_retained_components(0) == ((0, 0, 0),)
    assert get_retained_components(1) == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    # xx, xy, yy, xz, yz
    assert get_retained_components(2) == (
        (2, 0, 0),
        (1, 1, 0),
        (0, 2, 0),
        (1, 0, 1),
        (0, 1, 1),
    )
    # xxx, xxy, xyy, yyy, xxz, xyz, yyz
    assert get_retained_components(3) == (
        (3, 0, 0),
        (2, 1, 0),
        (1, 2, 0),
        (0, 3, 0),
        (2, 0, 1),
        (1, 1, 1),
        (0, 2, 1),
    )
    for ell in WEIGHTS:
        components = get_retained_components(ell)
        assert len(components) == 2 * ell + 1
        assert all(c <= 1 and a + b + c == ell for a, b, c in components)


@pytest.mark.parametrize("ell", WEIGHTS)
def test_round_trip(ell):
    U = flat(get_lift(ell).numpy(), ell)
    S = flat(get_selection(ell).numpy().T, ell).T
    np.testing.assert_array_equal(S @ U, np.eye(2 * ell + 1))
    # integer and exact
    assert all(v.denominator == 1 for v in get_lift(ell).entries.values())


@pytest.mark.parametrize("ell", WEIGHTS)
def test_lift_is_natural(ell):
    U = get_lift(ell).numpy()
    for j in range(2 * ell + 1):
        assert is_symmetric_traceless(U[..., j], atol=0, rtol=0)


@pytest.mark.parametrize("ell", WEIGHTS)
def test_lift_rows(ell):
    # the rows by monomial, built without the 3^l rows, are those of the full lift
    U = get_lift(ell).exact()
    rows = get_lift_rows(ell).exact()
    for m, (a, b, c) in enumerate(get_monomials(ell)):
        assert (rows[m] == U[(0,) * a + (1,) * b + (2,) * c]).all()


@pytest.mark.parametrize("ell", WEIGHTS)
def test_reconstruct(ell):
    T = get_random_natural_tensor(ell, seed=ell)
    np.testing.assert_allclose(lift(compact(T, ell), ell), T, atol=1e-12)


def test_gather_does_not_project():
    # a raw polyadic is not traceless, so its gather lifts to something else
    n = np.array([0.3, -0.5, 0.8])
    raw = np.einsum("i,j->ij", n, n)
    assert not np.allclose(lift(compact(raw, 2), 2), raw)


@pytest.mark.parametrize("ell", WEIGHTS)
def test_metric(ell):
    G = get_metric(ell).numpy()
    np.testing.assert_array_equal(G, G.T)
    assert np.linalg.eigvalsh(G).min() > 0
    x = compact(get_random_natural_tensor(ell, seed=1), ell)
    y = compact(get_random_natural_tensor(ell, seed=2), ell)
    frobenius = np.sum(lift(x, ell) * lift(y, ell))
    np.testing.assert_allclose(x @ G @ y, frobenius, rtol=RTOL)


def test_metric_two():
    expected = [
        [2, 0, 1, 0, 0],
        [0, 2, 0, 0, 0],
        [1, 0, 2, 0, 0],
        [0, 0, 0, 2, 0],
        [0, 0, 0, 0, 2],
    ]
    np.testing.assert_array_equal(get_metric(2).numpy(), expected)


def test_metric_condition():
    # the report quotes about 1, 3, 4.4 and 11.6
    conditions = [np.linalg.cond(get_metric(ell).numpy()) for ell in (1, 2, 3, 4)]
    np.testing.assert_allclose(conditions, [1, 3, 4.4415, 11.6427], rtol=1e-4)


@pytest.mark.parametrize("path", PATHS)
def test_coupling(path):
    a, b, d = path
    X = get_random_natural_tensor(a, seed=10 + a)
    Y = get_random_natural_tensor(b, seed=20 + b)
    full = act(get_coupling_operator(a, b, d), X, Y)
    K = get_compact_coupling(a, b, d).numpy()
    z = np.einsum("ijk,j,k->i", K, compact(X, a), compact(Y, b))
    np.testing.assert_allclose(lift(z, d), full, atol=1e-12 * max(1, abs(full).max()))


@pytest.mark.parametrize("path", PATHS)
def test_coupling_exact(path):
    K = get_compact_coupling(*path)
    assert K.radicand == 1
    assert all(isinstance(v, Fraction) for v in K.entries.values())


@pytest.mark.parametrize(
    "L, parity, dense, nnz",
    [
        (2, 0, 363, 87),
        (2, 1, 252, 56),
        (3, 0, 1875, 396),
        (3, 1, 1561, 320),
    ],
)
def test_coupling_counts(L, parity, dense, nnz):
    # pinned counts, so a change of convention fails here
    paths = [
        p
        for p in itertools.product(range(L + 1), repeat=3)
        if abs(p[0] - p[1]) <= p[2] <= p[0] + p[1] and sum(p) % 2 == parity
    ]
    arrays = [get_compact_coupling(*p) for p in paths]
    assert sum(int(np.prod(K.shape)) for K in arrays) == dense
    assert sum(K.nnz for K in arrays) == nnz


def test_cross_product():
    # (1, 1) -> 1 is the right-handed cross product: axes are x, y, z = 0, 1, 2
    x, y = np.array([0.2, -1.1, 0.7]), np.array([1.3, 0.4, -0.5])
    K = get_compact_coupling(1, 1, 1).numpy()
    np.testing.assert_allclose(np.einsum("ijk,j,k->i", K, x, y), np.cross(x, y))


@pytest.mark.parametrize("path", PATHS)
def test_axis_parity(path):
    # an even coupling needs even axis counts in total, an odd one odd in each axis
    a, b, d = path
    target = (sum(path) % 2,) * 3
    comps = [get_retained_components(ell) for ell in (d, a, b)]
    for i, j, k in get_compact_coupling(*path).entries:
        total = np.add(np.add(comps[0][i], comps[1][j]), comps[2][k]) % 2
        assert tuple(total) == target


@pytest.mark.parametrize("ell", WEIGHTS)
def test_rotation(ell):
    R1, R2 = random_rotation(1), random_rotation(2)
    D = lambda R: get_compact_rotation(R, ell)  # noqa: E731
    G = get_metric(ell).numpy()
    np.testing.assert_allclose(D(R1 @ R2), D(R1) @ D(R2), atol=1e-12)
    np.testing.assert_allclose(D(R1) @ D(R1.T), np.eye(2 * ell + 1), atol=1e-12)
    np.testing.assert_allclose(D(R1).T @ G @ D(R1), G, atol=1e-11)
    T = get_random_natural_tensor(ell, seed=3)
    for R in (R1, random_rotation(3, proper=False)):
        np.testing.assert_allclose(
            D(R) @ compact(T, ell), compact(rotate_full(T, R), ell), atol=1e-12
        )


def test_rotation_batch():
    R = np.stack([random_rotation(s) for s in range(4)])
    batch = get_compact_rotation(R, 3)
    for k in range(4):
        np.testing.assert_allclose(batch[k], get_compact_rotation(R[k], 3))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("proper", [True, False])
def test_covariance(path, proper):
    a, b, d = path
    R = random_rotation(7, proper=proper)
    K = get_compact_coupling(a, b, d).numpy()
    x = compact(get_random_natural_tensor(a, seed=4), a)
    y = compact(get_random_natural_tensor(b, seed=5), b)
    D = lambda ell: get_compact_rotation(R, ell)  # noqa: E731
    left = np.einsum("ijk,j,k->i", K, D(a) @ x, D(b) @ y)
    sign = np.linalg.det(R) ** (sum(path) % 2)
    right = sign * D(d) @ np.einsum("ijk,j,k->i", K, x, y)
    np.testing.assert_allclose(left, right, atol=1e-11 * max(1, abs(right).max()))


@pytest.mark.parametrize("ell", WEIGHTS)
def test_generators(ell):
    G = get_metric(ell).numpy()
    t = 1e-6
    for axis, J in enumerate(get_compact_generators(ell)):
        J = J.numpy()
        np.testing.assert_allclose(J.T @ G + G @ J, 0, atol=0)
        a = np.zeros(3)
        a[axis] = 1
        cross = np.cross(a, np.eye(3)).T  # [a]_x, column j is a x e_j
        plus = get_compact_rotation(scipy.linalg.expm(t * cross), ell)
        minus = get_compact_rotation(scipy.linalg.expm(-t * cross), ell)
        np.testing.assert_allclose((plus - minus) / (2 * t), J, atol=1e-7)


@pytest.mark.parametrize("ell", WEIGHTS)
def test_harmonic(ell):
    h = get_compact_harmonic(ell).numpy()
    H = get_harmonic_operator(ell)
    rng = np.random.default_rng(ell)
    for _ in range(3):
        n = rng.standard_normal(3)
        n /= np.linalg.norm(n)
        monomials = np.array([np.prod(n ** np.array(m)) for m in get_monomials(ell)])
        full = act(H, *[n] * ell)
        np.testing.assert_allclose(lift(h @ monomials, ell), full, atol=1e-12)


def test_harmonic_two():
    # H_2(n) = 3/2 n n^T - 1/2 I on the unit sphere; at n = z its components are
    # (-1/2, 0, -1/2, 0, 0)
    h = get_compact_harmonic(2).numpy()
    monomials = np.array(
        [np.prod(np.array([0, 0, 1.0]) ** m) for m in get_monomials(2)]
    )
    np.testing.assert_allclose(h @ monomials, [-0.5, 0, -0.5, 0, 0])
    assert get_compact_harmonic(1).numpy().tolist() == np.eye(3).tolist()


@pytest.mark.parametrize("n, symmetry", SPACES)
@pytest.mark.parametrize("basis", ["dual", "orthonormal"])
def test_heads(n, symmetry, basis):
    rng = np.random.default_rng(n)
    T = rng.standard_normal((3,) * n)
    if symmetry is not None:
        T = impose_symmetry(T, symmetry)
    extraction = get_compact_extraction(n, symmetry, basis)
    embedding = get_compact_embedding(n, symmetry, basis)
    full = get_extraction_operators(n, symmetry=symmetry, basis=basis)
    assert extraction.keys() == embedding.keys() == full.keys()

    rebuilt = np.zeros_like(T)
    for key, A in extraction.items():
        ell = key[0]
        q = A.numpy().reshape(2 * ell + 1, -1) @ T.reshape(-1)
        # the same as the gather of the full ICT
        np.testing.assert_allclose(q, compact(act(full[key], T), ell), atol=1e-12)
        rebuilt += (embedding[key].numpy().reshape(-1, 2 * ell + 1) @ q).reshape(
            T.shape
        )
    np.testing.assert_allclose(rebuilt, T, atol=1e-12)


@pytest.mark.parametrize("n, symmetry", SPACES)
def test_head_metric(n, symmetry):
    # <B_p U x, B_q U y> = g_pq x^T G y, with g the channel Gram matrix
    embedding = get_compact_embedding(n, symmetry, "dual")
    grams = get_gram_matrices(n, symmetry=symmetry)
    for (ell, p), Bp in embedding.items():
        for (ell2, q), Bq in embedding.items():
            if ell2 != ell:
                continue
            Bp_, Bq_ = (B.numpy().reshape(-1, 2 * ell + 1) for B in (Bp, Bq))
            g = float(grams[ell][p - 1][q - 1])
            np.testing.assert_allclose(
                Bp_.T @ Bq_, g * get_metric(ell).numpy(), atol=1e-12
            )


def test_bad_path():
    with pytest.raises(ValueError):
        get_compact_coupling(1, 1, 3)
    with pytest.raises(ValueError):
        get_lift(-1)


def test_cached_objects_are_immutable():
    K = get_compact_coupling(1, 1, 1)
    before = K.numpy()
    key = next(iter(K.entries))
    with pytest.raises(TypeError):
        K.entries[key] = Fraction(7)
    with pytest.raises(TypeError):
        del K.entries[key]
    # the array of `numpy` is new, so changing it cannot reach the cache
    K.numpy()[key] = 7.0
    assert get_compact_coupling(1, 1, 1) is K
    np.testing.assert_array_equal(K.numpy(), before)

    extraction = get_compact_extraction(2, "ij=ji")
    with pytest.raises(TypeError):
        extraction[0, 1] = None
    with pytest.raises(TypeError):
        extraction[0, 1].entries[0, 0, 0] = Fraction(7)


def test_compact_array_copies():
    entries = {(0, 0): Fraction(1, 2)}
    array = CompactArray((1, 1), entries, 2)
    # the array holds its own copy of the entries
    entries[0, 0] = Fraction(7)
    assert array.entries[0, 0] == Fraction(1, 2)
    for clone in (copy.deepcopy(array), pickle.loads(pickle.dumps(array))):
        assert clone == array
        assert clone.nnz == 1

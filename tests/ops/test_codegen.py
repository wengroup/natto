"""Exact algebra checks for generated contractions, independent of GPU compilers."""

import gc
import inspect
import linecache
from fractions import Fraction
from functools import lru_cache

import pytest

from natto.ops.codegen import compile_source, emit, expressions


@pytest.mark.parametrize("output", range(4))
def test_factoring_preserves_independent_slots(output):
    """Factoring preserves coefficients and slot identity, including empty outputs."""
    indices = ((0, 0, 0, 0), (0, 0, 0, 1), (1, 0, 1, 0), (1, 1, 0, 1))
    coefficients = tuple(Fraction(n, 7) for n in (1, -2, 3, -4))
    columns = tuple(c for c in range(4) if c != output)
    inputs = [[Fraction(2 * s + c + 1, 3) for c in range(2)] for s in range(3)]
    plan = expressions(indices, output, columns, 3)
    for component, groups in enumerate(plan):
        expected = Fraction(0)
        for n, row in enumerate(indices):
            if row[output] == component:
                term = coefficients[n]
                for s, c in enumerate(columns):
                    term *= inputs[s][row[c]]
                expected += term
        namespace = dict(inputs=inputs, coefficients=coefficients)
        source = "\n".join(
            emit(
                groups, lambda s, c: f"inputs[{s}][{c}]", lambda n: f"coefficients[{n}]"
            )
        )
        exec(source, namespace)
        assert namespace["value"] == expected


def test_generated_source_follows_cached_kernel_lifetime():
    """Architecture sweeps retain source only for kernels that are still live."""
    filenames = set()

    @lru_cache(maxsize=4)
    def build(value):
        source = f"def kernel():\n    return {value}\n"
        kernel = compile_source(source, dict(__name__=__name__), "kernel")
        filenames.add(kernel.__code__.co_filename)

        return kernel

    for value in range(140):
        assert build(value)() == value
    gc.collect()
    assert len(filenames.intersection(linecache.cache)) == 4
    assert "return 139" in inspect.getsource(build(139))
    build.cache_clear()
    gc.collect()
    assert not filenames.intersection(linecache.cache)


def test_generated_source_shared_owners():
    """Collecting one kernel must not remove another kernel's identical source."""
    source = "def kernel():\n    return offset\n"
    first = compile_source(source, dict(__name__=__name__, offset=1), "kernel")
    second = compile_source(source, dict(__name__=__name__, offset=2), "kernel")
    filename = first.__code__.co_filename
    del first
    gc.collect()
    assert second() == 2
    assert inspect.getsource(second) == source
    del second
    gc.collect()
    assert filename not in linecache.cache


def test_failed_generation_releases_source():
    """Compiler exceptions must not leave orphan source records."""
    before = set(linecache.cache)
    with pytest.raises(RuntimeError):
        compile_source('raise RuntimeError("generation failed")\n', {}, "kernel")
    assert not set(linecache.cache).difference(before)


def test_custom_kernel_arithmetic_matches_dense_adjoint():
    """Frozen inference uses the same prepared coefficients for forward and forces."""
    import torch

    from natto.ops import EdgeTP

    paths = [(0, 1, 1), (1, 1, 0), (1, 1, 2), (1, 0, 1)]
    args = (paths, 1, 1, [0, 1, 2])
    gen = torch.Generator().manual_seed(27)
    values = {
        slot: torch.randn(size, dtype=torch.float64, generator=gen, requires_grad=True)
        for slot, size in (("x", 4), ("y", 4), ("w", 4), ("g", 9))
    }
    x, y, w = (values[key] for key in ("x", "y", "w"))
    output = EdgeTP(*args)(x[None, None], y, w[None, :, None]).flatten()
    gradients = torch.autograd.grad(output @ values["g"], (x, y, w))
    arithmetic = EdgeTP(*args, strategy="fused").generated_arithmetic(1, 1, x)
    for slot, expected in zip(("g", "x", "y", "w"), (output, *gradients), strict=True):
        groups, inputs = arithmetic.for_slot(slot)
        actual = []
        for row in groups:
            namespace = dict(
                inputs=[values[k] for k in inputs], coef=arithmetic.coefficients
            )
            lines = emit(row, lambda i, j: f"inputs[{i}][{j}]", lambda k: f"coef[{k}]")
            exec("\n".join(lines), namespace)
            actual.append(torch.as_tensor(namespace["value"], dtype=x.dtype))
        torch.testing.assert_close(torch.stack(actual), expected)

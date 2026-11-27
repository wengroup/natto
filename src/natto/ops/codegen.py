"""Internal fixed-index expressions for GPU contractions.

Expressions retain every independent input component and coefficient. Factoring
is confined to one output component so live temporaries do not span outputs.
"""

import hashlib
import linecache
import threading
import weakref
from functools import lru_cache
from itertools import combinations


class ContractionArithmetic:
    """Prepared arithmetic for custom kernels with caller-supplied operand loads."""

    def __init__(self, table, like):
        self._table = table
        self.coefficients = table.exact("coef", like)

    def for_slot(self, slot):
        """Return expression groups and ordered input names for an output slot."""
        from natto.ops.fused import INDEX, SLOTS

        inputs = tuple(s for s in SLOTS if s != slot)
        width = self._table.sizes[INDEX[slot]]
        groups = expressions(
            self._table.component_indices,
            "qabc".index(INDEX[slot]),
            tuple("qabc".index(INDEX[s]) for s in inputs),
            width,
        )
        return groups, inputs


@lru_cache(maxsize=128)
def expressions(indices, output_column, input_columns, width):
    """Group each output by the pair that eliminates most repeated products.

    Args:
        indices: Immutable rows of component indices, in original coefficient order.
        output_column: Column selecting the output component.
        input_columns: Three columns in backend input order (A, B, C).
        width: Output width, including components with no nonzero terms.

    Returns:
        A tuple per output, containing groups ``(pair, terms)``. The pair holds
        two ``(input_slot, component)`` entries. Each term is
        ``(coefficient_offset, remaining_input_slot, component)``. Empty outputs
        have no groups; coefficient offsets always address the unsorted table.
    """
    outputs = []
    for output in range(width):
        terms = [
            (n, tuple(row[c] for c in input_columns))
            for n, row in enumerate(indices)
            if row[output_column] == output
        ]
        candidates = []
        for pair in combinations(range(3), 2):
            remaining = next(i for i in range(3) if i not in pair)
            groups = {}
            for n, components in terms:
                key = tuple((s, components[s]) for s in pair)
                groups.setdefault(key, []).append((n, remaining, components[remaining]))
            candidates.append(
                tuple((key, tuple(value)) for key, value in groups.items())
            )
        # Each group needs two multiplications after its weighted linear sum.
        # Stable pair order breaks ties without changing coefficient order within a group.
        outputs.append(min(candidates, key=len))

    return tuple(outputs)


def emit(groups, load, coefficient):
    """Emit shared component loads and factored products as scalar assignments.

    Args:
        groups: One output's groups returned by ``expressions``.
        load: Callable mapping an input slot and component to source text.
        coefficient: Callable mapping an original coefficient offset to source text.

    Returns:
        Source lines defining component temporaries, products, and ``value``.
    """
    components = set()
    for pair, terms in groups:
        components.update(pair)
        components.update((slot, component) for _, slot, component in terms)
    names = {(s, c): f"v{s}_{c}" for s, c in sorted(components)}
    lines = [f"{name} = {load(s, c)}" for (s, c), name in names.items()]
    products = []
    for i, (pair, terms) in enumerate(groups):
        weighted = " + ".join(f"{coefficient(n)} * {names[s, c]}" for n, s, c in terms)
        lines.append(f"p{i} = {names[pair[0]]} * {names[pair[1]]} * ({weighted})")
        products.append(f"p{i}")
    lines.append("value = " + (" + ".join(products) if products else "0.0"))

    return lines


def compile_source(source, namespace, name, *, owner=None):
    """Compile generated Python while keeping its source inspectable by the JIT.

    Args:
        source: Internally generated Python source, never user-supplied code.
        namespace: Compiler imports and module name available to the source.
        name: Generated function to return.
        owner: Optional lifetime owner, such as the returned kernel factory.
            By default, the generated callable owns its source entry.

    Returns:
        The generated function, including its compiler decorator.
    """
    filename = f"<natto-generated-{hashlib.sha256(source.encode()).hexdigest()}>"
    with _SOURCE_LOCK:
        count, entry = _SOURCES.get(
            filename, (0, (len(source), None, source.splitlines(True), filename))
        )
        _SOURCES[filename] = (count + 1, entry)
        linecache.cache[filename] = entry
    try:
        scope = dict(namespace)
        exec(compile(source, filename, "exec"), scope)
        kernel = scope[name]
        # The callback holds no reference to the kernel. Distinct live kernels
        # can share a source filename, so only the final owner removes it.
        weakref.finalize(kernel if owner is None else owner, _release_source, filename)
    except BaseException:
        _release_source(filename)
        raise

    return kernel


def _release_source(filename):
    with _SOURCE_LOCK:
        count, entry = _SOURCES[filename]
        if count > 1:
            _SOURCES[filename] = (count - 1, entry)
        else:
            del _SOURCES[filename]
            if linecache.cache.get(filename) is entry:
                del linecache.cache[filename]


_SOURCE_LOCK = threading.RLock()
_SOURCES = {}

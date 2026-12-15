r"""Fused evaluation of a weighted tensor product as one four-way contraction.

A weighted TP over a set of events (the edges of a graph, or the atoms) is the
derivative of the scalar

    Phi(g, x, w, y) = \sum_events \sum_terms k g[r_g, f, a] x[r_x, f, b]
                      w[r_w, f, q] y[r_y, f, c],

where each of the four tensors has rows, an optional channel axis f and its own
component index, and each event reads one row of each: the receiver and sender
atoms and the edge, for a message, or the atom and its weight-table row, for an
atom TP. The terms (q, a, b, c, k) are the nonzero coefficients of the TP with the
sectors folded in. The TP output is dPhi/dg, and its derivatives are again
derivatives of Phi: the derivative of dPhi/ds in t, applied to an upstream
gradient u, is dPhi/dt with u in place of s. So one operation, ``contract``,
gives the output, its gradients and every higher derivative, which is what force
training needs. Nothing per event is kept between the products of one term: no
gathered features, messages or per-edge partial sums are formed.

Backends: PyTorch, in chunks of events, and optional Triton and TileLang
CUDA kernels; an operator chooses its backend once, when
it is built (`select_backend`).
"""

import copy
import dataclasses
import enum
import hashlib
import typing

import numpy as np
import torch
from torch import Tensor

from natto.ops.buffers import ExactBuffers
from natto.ops.gpu import _ACTIVE

SlotName = typing.Literal["g", "x", "w", "y"]
#: The four tensors and the component index each one reads
SLOTS: tuple[SlotName, ...] = ("g", "x", "w", "y")
INDEX: dict[SlotName, str] = dict(g="a", x="b", w="q", y="c")


class Rows(enum.Enum):
    """Row mappings known without reading any index: event n reads row n
    (``IDENTITY``), or every event reads row 0 (``SINGLE``)."""

    IDENTITY = enum.auto()
    SINGLE = enum.auto()


#: How the events map to the rows of a slot: one of ``Rows``, or the row of each
#: event, a long tensor of shape (num_events,), in general
RowMap = Rows | Tensor


@dataclasses.dataclass(frozen=True)
class Slot:
    """How the events read one of the four tensors.

    Attributes:
        rows: The row mapping. It is declared, never inspected: a slot that is
            written takes plain stores under ``IDENTITY``, a sum over the events
            under ``SINGLE`` and accumulation under an index tensor.
        num_rows: The number of rows.
        channel: Whether the tensor has a channel axis: (rows, F, components)
            rather than (rows, components).
    """

    rows: RowMap
    num_rows: int
    channel: bool = True


class Backend(typing.Protocol):
    """Where contractions run; chosen once, when an operator is built, by
    `select_backend`. The result does not depend on it."""

    name: str

    def contract(self, op: "Contraction", out: SlotName, tensors: dict) -> Tensor:
        """dPhi/d(out) from the other three slots, see `Contraction.__call__`."""
        ...


class TorchBackend:
    """PyTorch operations, in chunks of events.

    Args:
        chunk: The target number of (event, channel, term) products per step. A
            step takes whole events, at least one, so a step exceeds the target
            when channels x terms > chunk. Not a peak-memory bound: a few
            temporaries of that size coexist.
    """

    name = "torch"

    def __init__(self, chunk: int = 2**24):
        if chunk < 1:
            raise ValueError(f"chunk must be positive; got {chunk}")
        self.chunk = chunk

    def contract(self, op: "Contraction", out: SlotName, tensors: dict) -> Tensor:
        return _contract_torch(op, out, tensors, self.chunk)


class TritonBackend:
    """The Triton kernel (`natto.ops.triton`), for CUDA tensors only.

    Raises:
        RuntimeError: If Triton is not installed.
    """

    name = "triton"

    def __init__(self):
        from natto.ops import triton as kernels

        if not kernels.AVAILABLE:
            raise RuntimeError(
                "the triton backend needs Triton, which is not installed"
            )

    def contract(self, op: "Contraction", out: SlotName, tensors: dict) -> Tensor:
        # the device is known only now: modules are often built on the CPU
        if not next(iter(tensors.values())).is_cuda:
            raise RuntimeError(
                "the triton backend needs CUDA tensors; use backend='torch' on the CPU"
            )
        from natto.ops import triton as kernels

        return kernels.contract(op, out, tensors)


class TileLangBackend:
    """Optional TileLang CUDA backend for tiled fused contractions.

    Raises:
        RuntimeError: If TileLang is not installed.
    """

    name = "tilelang"

    def __init__(self):
        from natto.ops import tilelang as kernels

        if not kernels.AVAILABLE:
            raise RuntimeError(
                "the tilelang backend needs TileLang, which is not installed"
            )

    def contract(self, op: "Contraction", out: SlotName, tensors: dict) -> Tensor:
        if not next(iter(tensors.values())).is_cuda:
            raise RuntimeError(
                "the tilelang backend needs CUDA tensors; use backend='torch' on the CPU"
            )
        from natto.ops import tilelang as kernels

        return kernels.contract(op, out, tensors)


def select_backend(backend: str = "torch", chunk: int = 2**24) -> Backend:
    """The backend of an operator, chosen when it is built.

    Args:
        backend: ``torch``, ``triton`` or ``tilelang``. GPU backends require
            their optional compiler package and CUDA tensors on every call.
        chunk: For ``torch``, see `TorchBackend`.

    Returns:
        A `TorchBackend`, `TritonBackend` or `TileLangBackend`.

    Raises:
        ValueError: For an unknown backend.
        RuntimeError: If the selected GPU compiler is not installed.
    """
    if backend == "torch":
        return TorchBackend(chunk)
    if backend == "triton":
        return TritonBackend()
    if backend == "tilelang":
        return TileLangBackend()
    raise ValueError(f"backend must be torch, triton or tilelang; got {backend!r}")


class TermTable(ExactBuffers):
    """The nonzero terms (q, a, b, c, k) of a contraction.

    ``sizes`` holds the range of each index. Each contraction reads the terms
    grouped by the index it writes: ``order_<i>`` sorts them by index i and
    ``start_<i>`` holds the offset of each value of i.

    Args:
        terms: (q, a, b, c, coefficient) of each term; terms with the same indices
            add up.
        sizes: The range of q, a, b and c.
        harmonic: Prepare groups contracting the channel-free y slot first.
    """

    def __init__(
        self, terms: list[tuple], sizes: dict[str, int], harmonic: bool = False
    ):
        super().__init__()
        self.sizes = dict(sizes)
        merged: dict[tuple, float] = {}
        for *index, k in terms:
            merged[tuple(index)] = merged.get(tuple(index), 0.0) + k
        merged = {i: k for i, k in merged.items() if k != 0.0}
        indices = np.array(list(merged), dtype=np.int64).reshape(-1, 4)
        coefficients = np.array(list(merged.values()), dtype=float)
        self.fingerprint = hashlib.sha256(
            indices.tobytes()
            + coefficients.tobytes()
            + repr(sorted(sizes.items())).encode()
        ).hexdigest()
        # Immutable CPU indices survive device moves; generation never copies GPU
        # metadata back to the host. Coefficients still come from ExactBuffers.
        self.component_indices = tuple(tuple(int(v) for v in row) for row in indices)
        self.register_exact("coef", coefficients)
        for column, key in enumerate("qabc"):
            values = indices[:, column]
            order = np.argsort(values, kind="stable")
            start = np.concatenate(
                [[0], np.cumsum(np.bincount(values, minlength=sizes[key]))]
            )
            self.register_buffer(key, torch.from_numpy(values), persistent=False)
            self.register_buffer(f"order_{key}", torch.from_numpy(order), False)
            self.register_buffer(f"start_{key}", torch.from_numpy(start), False)
            # Derivative contractions read the other slots in SLOTS order.
            columns = [
                "qabc".index(INDEX[slot]) for slot in SLOTS if INDEX[slot] != key
            ]
            packed = indices[order][:, columns].T.copy()
            self.register_buffer(f"indices_{key}", torch.from_numpy(packed), False)
            self.register_exact(f"coef_{key}", coefficients[order])
        self.harmonic = torch.nn.ModuleDict()
        if harmonic:
            for key in "abq":
                self.harmonic[key] = _HarmonicGroups(
                    indices, coefficients, "qab".index(key), sizes[key]
                )

    def __len__(self) -> int:
        return len(self.coef)


class _HarmonicGroups(ExactBuffers):
    """Fixed groups sharing a harmonic contraction across feature channels."""

    def __init__(self, indices, coefficients, output_column, width):
        super().__init__()
        # Input rows are (q, a, b, c); each group fixes (q, a, b) and sums over c.
        # output_column selects q/a/b (0/1/2). Groups are contiguous by output.
        # For G groups and M=max_terms, both kernels consume:
        #   pairs: (2, G), the two remaining channelled indices in g/x/w slot
        #       order (a, b, q), omitting the output slot.
        #   output_start: (width + 1,), half-open group offsets for each output;
        #       the last offset is G and unused outputs have equal offsets.
        #   harmonic_index, coef: (M, G), c indices and coefficients, term-major.
        #       Short groups are padded with index 0 and coefficient 0. Kernels
        #       mask zero coefficients before loading y, so padding is inactive.
        # max_groups is the largest output group count (at least 1 for tiling).
        groups = {}
        for n, index in enumerate(indices):
            groups.setdefault(tuple(index[:3]), []).append(n)
        keys = sorted(groups, key=lambda key: key[output_column])
        counts = np.bincount(
            np.array([key[output_column] for key in keys], dtype=np.int64),
            minlength=width,
        )
        self.max_groups = max(1, int(counts.max(initial=0)))
        # g, x, w slot order corresponds to columns a, b, q.
        columns = [c for c in (1, 2, 0) if c != output_column]
        pairs = np.array([[key[c] for c in columns] for key in keys], dtype=np.int64)
        self.max_terms = max((len(groups[key]) for key in keys), default=1)
        harmonic_index = np.zeros((self.max_terms, len(keys)), dtype=np.int64)
        harmonic_coef = np.zeros((self.max_terms, len(keys)), dtype=np.float64)
        for group, key in enumerate(keys):
            terms = groups[key]
            harmonic_index[: len(terms), group] = indices[terms, 3]
            harmonic_coef[: len(terms), group] = coefficients[terms]
        arrays = dict(
            pairs=pairs.reshape(-1, 2).T.copy(),
            output_start=np.concatenate([[0], np.cumsum(counts)]),
            harmonic_index=harmonic_index,
        )
        for name, array in arrays.items():
            self.register_buffer(name, torch.from_numpy(array), persistent=False)
        self.register_exact("coef", harmonic_coef)


class Contraction:
    """One evaluation of Phi: the terms, and how the events read the tensors.

    Args:
        table: The terms.
        num_events: Number of events.
        slots: How the events read each of the four tensors.
        backend: Where it runs.
        harmonic: Default harmonic strategy, independent of prepared groups.
            None follows whether the table has harmonic groups.
    """

    def __init__(
        self,
        table: TermTable,
        num_events: int,
        slots: dict[SlotName, Slot],
        backend: Backend,
        harmonic: bool | None = None,
    ):
        self.default_harmonic = bool(table.harmonic) if harmonic is None else harmonic
        self._execution = None
        self.channel_contiguous_weight_grad = False
        self.table, self.num_events = table, num_events
        self.slots, self.backend = slots, backend

    def __call__(self, out: SlotName, **tensors: Tensor) -> Tensor:
        """dPhi/d(out), differentiable to any order.

        Args:
            out: The slot to differentiate by.
            tensors: The other three slots: (rows, F, components) with a channel
                axis, (rows, components) without.

        Returns:
            Shaped as the ``out`` slot.
        """
        inputs = [tensors[s] for s in SLOTS if s != out]

        # Autograd may execute derivatives on a worker thread without the
        # caller's ContextVar. Carry the explicit policy with this graph.
        op = self
        policy = _ACTIVE.get()
        if policy is not None and policy is not self._execution:
            op = copy.copy(self)
            op._execution = policy

        return _Contract.apply(op, out, *inputs)

    def harmonic_groups(self, out: SlotName) -> _HarmonicGroups | None:
        """Return prepared groups when this contraction supports harmonic reuse.

        Args:
            out: The output slot, including derivative slots.

        Returns:
            Prepared groups, or None for direct evaluation. Reuse requires a
            channel-free y input and channelled g, x and w slots.
        """
        key = INDEX[out]
        if (
            key in self.table.harmonic
            and not self.slots["y"].channel
            and all(self.slots[s].channel for s in ("g", "x", "w"))
        ):
            return self.table.harmonic[key]

        return None

    def output_shape(self, out: SlotName, num_channels: int) -> tuple[int, ...]:
        slot, width = self.slots[out], self.table.sizes[INDEX[out]]
        if slot.channel:
            return (slot.num_rows, num_channels, width)

        return (slot.num_rows, width)


class _Contract(torch.autograd.Function):
    """dPhi/d(out) from the other three slots, with derivatives of the same form."""

    @staticmethod
    def forward(ctx, op: Contraction, out: SlotName, *inputs: Tensor) -> Tensor:
        ctx.op, ctx.out = op, out
        ctx.save_for_backward(*inputs)
        tensors = dict(zip([s for s in SLOTS if s != out], inputs))

        if torch.autograd._profiler_enabled():
            slot = op.slots[out]
            rows = (
                "identity"
                if slot.rows is Rows.IDENTITY
                else "shared"
                if slot.rows is Rows.SINGLE
                else "indexed"
            )
            channels = "channelled" if slot.channel else "channel_sum"
            label = f"tp/{type(op.backend).__name__}/{out}/{rows}/{channels}"
            with torch.profiler.record_function(label):
                return op.backend.contract(op, out, tensors)

        return op.backend.contract(op, out, tensors)

    @staticmethod
    def backward(ctx, grad: Tensor):
        op, out = ctx.op, ctx.out
        slots = [s for s in SLOTS if s != out]
        tensors = dict(zip(slots, ctx.saved_tensors), **{out: grad})
        needed = dict(zip(slots, ctx.needs_input_grad[2:]))
        radial = (
            needed.get("w", False)
            and op.backend.name == "triton"
            and op.slots["w"].channel
            and isinstance(op.slots["w"].rows, Tensor)
            and not op.slots["y"].channel
            and tensors["w"].stride(1) == 1
        )
        # Finish the two consumers of the projected weights before allocating
        # their gradient. Keep the original input order for autograd's return.
        release_weights = (
            radial
            and out == "g"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        order = ("x", "y", "w") if release_weights else slots
        grads = dict.fromkeys(slots)
        for s in order:
            if not needed[s]:
                continue
            if s == "w" and release_weights:
                # Retained graphs must keep the original tensors for the next pass.
                ctx.maybe_clear_saved_tensors()
                del tensors["w"]

            # Match the projection layout in differentiable backward and when
            # releasing radial weights to avoid a full transpose copy.
            radial_adjoint = (
                s == "w" and radial and (torch.is_grad_enabled() or release_weights)
            )
            derivative = op
            if radial_adjoint != op.channel_contiguous_weight_grad:
                derivative = copy.copy(op)
                derivative.channel_contiguous_weight_grad = radial_adjoint
            grads[s] = derivative(s, **{t: tensors[t] for t in SLOTS if t != s})

        return None, None, *grads.values()


def _contract_torch(
    op: Contraction, out: SlotName, tensors: dict, chunk: int
) -> Tensor:
    """Per chunk of events, every term's product at once, then summed by index."""
    table = op.table
    num_channels = max(t.shape[1] for s, t in tensors.items() if op.slots[s].channel)
    like = next(iter(tensors.values()))
    result = like.new_zeros(op.output_shape(out, num_channels))
    if not op.num_events or not len(table):
        return result
    coef = table.exact("coef", like)
    target = getattr(table, INDEX[out])
    output_width = table.sizes[INDEX[out]]
    step = max(1, chunk // (num_channels * len(table)))
    for start in range(0, op.num_events, step):
        events = slice(start, min(start + step, op.num_events))
        P = coef
        for s, t in tensors.items():
            P = P * _gather(op.slots[s], INDEX[s], table, t, events)  # (n, F|1, terms)
        if not op.slots[out].channel:
            P = P.sum(1)
        part = P.new_zeros(P.shape[:-1] + (output_width,)).index_add_(-1, target, P)
        rows = op.slots[out].rows
        if rows is Rows.IDENTITY:
            result[events] += part
        elif rows is Rows.SINGLE:
            result[0] += part.sum(0)
        else:
            result.index_add_(0, rows[events], part)

    return result


def _gather(slot: Slot, key: str, table, t: Tensor, events: slice) -> Tensor:
    """The values of one slot that each event and term reads: (n, F or 1, terms)."""
    if slot.rows is Rows.IDENTITY:
        t = t[events]
    elif slot.rows is Rows.SINGLE:
        t = t[:1]  # broadcast over the events
    else:
        t = t[slot.rows[events]]
    index = getattr(table, key)

    return t[..., index] if slot.channel else t[:, None, index]


def broadcast_rows(shape: tuple, batch: tuple, device) -> RowMap:
    """The row each event reads of a tensor with batch shape ``shape`` broadcast to
    ``batch``, both flattened: ``IDENTITY`` if the shapes are equal."""
    if tuple(shape) == tuple(batch):
        return Rows.IDENTITY
    n = int(np.prod(shape, dtype=np.int64))
    rows = torch.arange(n, device=device).reshape(shape)

    return rows.expand(batch).reshape(-1)

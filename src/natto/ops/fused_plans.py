"""The ``fused`` strategies: the edge and atom TPs as contractions of `natto.ops.fused`.

Each plan turns the terms of a TP, sectors included, into a `TermTable` and
evaluates the TP as one contraction over its events: the edges, or the atoms. The
plans adapt the feature layout (..., S, F, W) to the slots of the contraction and
back, and declare how the events read each slot. ``FusedEdge`` also sums the TP of
every edge onto its receiver atom, reading the sender features from the atom
array, for `natto.ops.MessageTP`.
"""

import math
import typing
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor, nn

from natto.expression import TPExpression
from natto.ops._atom_layout import AtomLayoutBackend
from natto.ops.buffers import width
from natto.ops.fused import (
    Backend,
    Contraction,
    RowMap,
    Rows,
    Slot,
    SlotName,
    TermTable,
    TileLangBackend,
    broadcast_rows,
)
from natto.ops.gpu import _ACTIVE, _prepare_harmonic


class FusedEdge(nn.Module):
    """The edge TP as one contraction over the edges.

    The term table depends on the sectors of x and of the weights, which the inputs
    set, so a table is prepared at the first call with each sector layout, in the
    dtype and on the device of the inputs; module casts recast it afterwards.

    Args:
        expr: The exact terms.
        L3: The output weights, in the order of the output.
        parity: Route sectors by the parity of l2, as in `natto.ops.EdgeTP`.
        backend: Where the contractions run.
        harmonic: Contract the channel-free harmonic first on GPU backends.
            PyTorch keeps the direct reference evaluation.
    """

    def __init__(
        self,
        expr: TPExpression,
        L3: list[int],
        parity: bool,
        backend: Backend,
        harmonic: bool = False,
    ):
        super().__init__()
        self.expression, self.L3 = expr, list(L3)
        self.parity, self.backend = parity, backend
        self.harmonic = harmonic and backend.name != "torch"
        self.tables = nn.ModuleDict()  # by the sectors of x and of the weights
        self.one_sector_terms = sum(len(t) for t in expr.terms)

    def forward(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor:
        """The TP of each edge; batch shapes broadcast as in `natto.ops.EdgeTP`.

        Args:
            x: Shape (..., S, F, (L1 + 1)^2).
            y: Shape (..., (L2 + 1)^2).
            W: Path weights, shape (..., S or 1, P, F).

        Returns:
            Shape (..., S', F, sum(2 l3 + 1)).
        """
        shapes = dict(x=x.shape[:-3], y=y.shape[:-1], w=W.shape[:-3])
        batch = torch.broadcast_shapes(*shapes.values())
        num_events = math.prod(batch)
        slots = {
            s: Slot(broadcast_rows(shape, batch, x.device), math.prod(shape))
            for s, shape in shapes.items()
        }
        slots["y"] = Slot(slots["y"].rows, slots["y"].num_rows, channel=False)
        slots["g"] = Slot(Rows.IDENTITY, num_events)
        h = self._contract(
            x.reshape(-1, *x.shape[-3:]),
            y.reshape(-1, y.shape[-1]),
            W.reshape(-1, *W.shape[-3:]),
            num_events,
            slots,
        )

        return h.reshape(*batch, *h.shape[1:])

    def message(
        self,
        x: Tensor,
        y: Tensor,
        W: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_receivers: int,
        *,
        weight_rows: Tensor | None = None,
    ) -> Tensor:
        """The TP of each edge with its sender's features, summed onto receivers.

        Args:
            x: Atom features, shape (Na, S, F, (L1 + 1)^2).
            y: Edge inputs, shape (E, (L2 + 1)^2).
            W: Path weights, shape (R, S or 1, P, F). R equals E when
                weight_rows is omitted.
            sender: Sender atom of each edge, shape (E,).
            receiver: Receiver atom of each edge, shape (E,).
            num_receivers: Number of receiver atoms.
            weight_rows: Optional (E,) index into the first axis of W.

        Returns:
            Shape (num_receivers, S', F, sum(2 l3 + 1)).
        """
        return self.indexed_product(
            x, y, W, sender, None, weight_rows, receiver, num_receivers
        )

    def indexed_product(
        self, x, y, W, x_rows, y_rows, w_rows, output_rows, num_outputs
    ):
        """Contract row-indexed operands, with identity rows for omitted maps."""
        num_events = num_outputs if output_rows is None else len(output_rows)
        output_rows = Rows.IDENTITY if output_rows is None else output_rows
        slots: dict[SlotName, Slot] = dict(
            g=Slot(output_rows, num_outputs),
            x=Slot(Rows.IDENTITY if x_rows is None else x_rows, len(x)),
            w=Slot(Rows.IDENTITY if w_rows is None else w_rows, len(W)),
            y=Slot(Rows.IDENTITY if y_rows is None else y_rows, len(y), channel=False),
        )

        return self._contract(x, y, W, num_events, slots)

    def multiplications(self) -> dict[str, int] | None:
        """Direct algebra count; harmonic reuse depends on channel tiling."""
        if self.harmonic:
            return None

        return dict(channel=3 * self.one_sector_terms, row=0, forward=0)

    def _contract(self, x, y, W, num_events: int, slots: dict) -> Tensor:
        """x (Nx, S, F, W1), y (Ny, W2) and W (Nw, S_w, P, F), read as ``slots``
        declares, to (Ng, S', F, W3)."""
        sectors, weight_sectors = x.shape[1], W.shape[1]
        table = self.contraction_table(sectors, weight_sectors, x)
        op = Contraction(table, num_events, slots, self.backend, harmonic=self.harmonic)
        x_slot = x.transpose(1, 2).flatten(2)  # (Nx, F, S W1)
        w_slot = W.flatten(1, 2).transpose(1, 2)  # (Nw, F, S_w P)
        h = op("g", x=x_slot, w=w_slot, y=y)  # (Ng, F, S' W3)
        output_sectors = 2 if self.parity else sectors
        output_width = table.sizes["a"] // output_sectors

        return h.unflatten(2, (output_sectors, output_width)).transpose(1, 2)

    def contraction_table(
        self, sectors: int, weight_sectors: int, like: Tensor
    ) -> TermTable:
        """Return cached sparse terms for an external contraction kernel.

        Args:
            sectors: Number of feature sectors.
            weight_sectors: Number of weight sectors.
            like: Tensor supplying the table device and dtype.

        Returns:
            Contraction terms in the plan's component order.
        """

        if weight_sectors not in (1, sectors):
            raise ValueError(f"W has {weight_sectors} sectors; x has {sectors}")
        prepare = self.harmonic or _prepare_harmonic()
        key = f"{sectors}_{weight_sectors}"
        if prepare and not self.harmonic:
            key += "_harmonic"
        if key in self.tables:
            table = typing.cast(TermTable, self.tables[key])
            if table.coef.device == like.device and table.coef.dtype == like.dtype:
                return table
        # Keep one active table per sector layout. A caller may still be using
        # the previous table in backward, so replace it instead of casting it.
        table = edge_table(
            self.expression,
            self.L3,
            sectors,
            weight_sectors,
            self.parity,
            harmonic=prepare,
        )
        table = table.to(device=like.device, dtype=like.dtype)
        self.tables[key] = table

        return table


class FusedAtom(nn.Module):
    """The atom TP as one contraction over the atoms, every sector product included.

    Output sector d of the products of sectors e and f, d = e XOR f, reads the
    weights (e, f, p); a weight table is read through the row ``index`` selects.
    The term table is built here and follows module casts.

    Args:
        expr: The exact terms.
        L3: The output weights, in the order of the output.
        Nz: Number of sectors, 1 or 2.
        backend: Where the contractions run.
    """

    requires_identical_inputs = False

    def __init__(
        self,
        expr: TPExpression,
        L3: list[int],
        Nz: int,
        backend: Backend,
        *,
        even_only: bool = False,
    ):
        super().__init__()
        self.Nz, self.num_paths, self.backend = Nz, len(expr.paths), backend
        self.output_sectors = 1 if even_only else Nz
        self.table = atom_table(expr, L3, Nz, even_only=even_only)
        self.symmetric = (
            _symmetric_atom_weights(self.table)
            if isinstance(backend, TileLangBackend) and expr.L1 == expr.L2
            else None
        )
        self.atom_layout = (
            AtomLayoutBackend(backend.name)
            if backend.name in ("triton", "tilelang")
            and Nz == 2
            and expr.L1 == expr.L2 == 3
            else None
        )
        self.one_sector_terms = sum(len(t) for t in expr.terms)

    def forward(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None = None
    ) -> Tensor:
        """The arguments and output of `natto.ops.AtomTP`."""
        # x, y and the index broadcast to one batch of atoms; each reads its rows
        # through an index map rather than an expanded copy
        shapes = [x.shape[:-3], y.shape[:-3]]
        if index is not None:
            shapes.append(index.shape)
        batch = torch.broadcast_shapes(*shapes)
        num_events, num_channels = math.prod(batch), x.shape[-2]
        W = W.reshape(-1, self.Nz * self.Nz * self.num_paths, num_channels)
        table = self.table
        if self.symmetric is not None and x is y and index is None:
            table = self.symmetric
            W = table.exact("weight_transform", W) @ W
        w_rows: RowMap
        if index is None:
            w_rows = Rows.SINGLE  # one set of weights for every atom
        else:
            w_rows = index.expand(batch).reshape(-1)
        slots: dict[SlotName, Slot] = dict(
            g=Slot(Rows.IDENTITY, num_events),
            x=Slot(broadcast_rows(x.shape[:-3], batch, x.device), x.shape[:-3].numel()),
            w=Slot(w_rows, W.shape[0]),
            y=Slot(broadcast_rows(y.shape[:-3], batch, y.device), y.shape[:-3].numel()),
        )
        if (
            self.atom_layout is not None
            and x is y
            and index is None
            and x.ndim == 4
            and x.is_cuda
            and x.dtype == W.dtype == torch.float32
            and _ACTIVE.get() is None
        ):
            # Preserve (atom, sector, channel, component) for features and their adjoints.
            op = Contraction(table, num_events, slots, self.atom_layout)
            z = op("g", x=x, w=W.transpose(1, 2), y=y)
        else:
            op = Contraction(table, num_events, slots, self.backend)
            # M x M uses the same packed features in both differentiable slots.
            packed_x = x.reshape(-1, *x.shape[-3:]).transpose(1, 2).flatten(2)
            packed_y = (
                packed_x
                if y is x
                else y.reshape(-1, *y.shape[-3:]).transpose(1, 2).flatten(2)
            )
            z = op("g", x=packed_x, w=W.transpose(1, 2), y=packed_y)
        output_width = self.table.sizes["a"] // self.output_sectors

        return (
            z.unflatten(2, (self.output_sectors, output_width))
            .transpose(1, 2)
            .reshape(*batch, self.output_sectors, num_channels, output_width)
        )

    def multiplications(self) -> dict[str, int]:
        """Each term multiplies its coefficient by x, y and the weight."""
        return dict(channel=3 * self.one_sector_terms, row=0, forward=0)


def _symmetric_atom_weights(table: TermTable) -> TermTable | None:
    """Collect identical component products, preserving independent path weights."""
    groups = defaultdict(dict)
    coefficients = table.exact("coef", torch.empty((), dtype=torch.float64)).tolist()
    for (q, output, i, j), coefficient in zip(
        table.component_indices, coefficients, strict=True
    ):
        row = groups[output, min(i, j), max(i, j)]
        row[q] = row.get(q, 0.0) + coefficient

    # Proportional combinations of path weights share one transformed weight row.
    combinations = {}
    terms = []
    for (output, i, j), row in groups.items():
        nonzero = sorted((q, value) for q, value in row.items() if value)
        if nonzero:
            scale = nonzero[0][1]
            rule = tuple((q, value / scale) for q, value in nonzero)
            q = combinations.setdefault(rule, len(combinations))
            terms.append((q, output, i, j, scale))
    if not terms or len(terms) == len(table):
        return None

    transform = np.zeros((len(combinations), table.sizes["q"]))
    for rule, index in combinations.items():
        for q, value in rule:
            transform[index, q] = value
    symmetric = TermTable(terms, dict(table.sizes, q=len(combinations)))
    symmetric.register_exact("weight_transform", transform)

    return symmetric


def edge_table(
    expr: TPExpression,
    L3: list[int],
    S: int,
    S_w: int,
    parity: bool,
    harmonic: bool = False,
) -> TermTable:
    """The terms of the edge TP with sectors.

    q = (sector of W, path), a = (output sector, component), b = (input sector,
    component), c = component of y; with ``parity`` input sector s feeds output
    sector s XOR (l2 mod 2). ``harmonic`` prepares channel-shared intermediates.
    """
    P, W1, W2 = len(expr.paths), width(expr.L1), width(expr.L2)
    W3 = sum(2 * l3 + 1 for l3 in L3)
    offset = dict(zip(L3, np.cumsum([0] + [2 * l3 + 1 for l3 in L3])))
    S_out = 2 if parity else S
    terms = []
    for s in range(S):
        for p, ((_, l2, l3), path) in enumerate(zip(expr.paths, expr.terms)):
            d = s ^ (l2 % 2) if parity else s
            q = (s if S_w > 1 else 0) * P + p
            for t in path:
                a = d * W3 + offset[l3] + t.output
                terms.append((q, a, s * W1 + t.a, t.b, expr.coefficient(p, t)))

    return TermTable(
        terms, dict(q=S_w * P, a=S_out * W3, b=S * W1, c=W2), harmonic=harmonic
    )


def atom_table(
    expr: TPExpression, L3: list[int], Nz: int, *, even_only: bool = False
) -> TermTable:
    """The terms of the atom TP with sectors.

    q = (e, f, path), a = (e XOR f, component), b = (e, component of x),
    c = (f, component of y); with one sector, q is the path.
    """
    P, W1, W2 = len(expr.paths), width(expr.L1), width(expr.L2)
    W3 = sum(2 * l3 + 1 for l3 in L3)
    offset = dict(zip(L3, np.cumsum([0] + [2 * l3 + 1 for l3 in L3])))
    terms = []
    for e in range(Nz):
        for f in range(Nz):
            if even_only and e != f:
                continue
            for p, ((_, _, l3), path) in enumerate(zip(expr.paths, expr.terms)):
                q = (e * Nz + f) * P + p
                for t in path:
                    a = (e ^ f) * W3 + offset[l3] + t.output
                    b, c = e * W1 + t.a, f * W2 + t.b
                    terms.append((q, a, b, c, expr.coefficient(p, t)))
    sizes = dict(q=Nz * Nz * P, a=(1 if even_only else Nz) * W3, b=Nz * W1, c=Nz * W2)

    return TermTable(terms, sizes)

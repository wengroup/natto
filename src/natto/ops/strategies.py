"""Evaluation strategies of the compact tensor products of `natto.ops.product`.

Each strategy is a plan built once from the exact terms of a
`natto.expression.TPExpression` and the output weights. The terms say nothing
about reuse; each plan chooses its own, and all of them give the same outputs and
derivatives:

- ``dense``: one weighted ``einsum`` per output weight, including path and
  sector sums; PyTorch chooses the contraction order.
- ``shared``: each distinct product x[a] y[b] is formed once
  (`natto.expression.share`), contracted with the coefficients of every path, and
  scaled by the path weights.
- ``harmonic_first`` (edge TP): y has no channel, so sum_b c y[b] is formed once
  per edge for each (path, output component, a), then applied to x[a] per channel.
- ``so2_reference`` (edge TP): each edge is rotated so its direction is x, where every
  path is a fixed sparse matrix (`natto.expression.align_x`); the output is rotated
  back. It needs y to be the harmonics of the edge direction.
- ``self`` (atom TP, for x = y only): ``shared`` on the symmetrized terms
  (`natto.expression.symmetrize`), where x[a] x[b] and x[b] x[a] are one product
  and antisymmetric paths vanish.
- ``folded`` (atom TP): the path weights do not depend on the batch row, only on the
  channel and possibly on an indexed table, so sum_p w_p c_p is formed once per
  forward pass, and the weights cost nothing per row. Terms of different paths
  with the same output component and product become one.
- ``self_folded`` (atom TP, x = y): ``folded`` on the symmetrized terms.
- ``fused``: every term, sectors included, evaluated per edge or atom as one
  contraction (`natto.ops.fused_plans`), with no partial sums or products kept
  between terms; on CUDA with Triton, one kernel per derivative.

Different hardware may favor different strategies, so each is a separate plan
selected by name. A plan is what ``EdgeTP`` or ``AtomTP`` calls (`EdgePlan`,
`AtomPlan`). Most strategies are partial-sum implementations (`_PartialSums`):
weighted sums of products per (path, output component), then assigned to the
outputs; `_EdgeSums` and `_AtomSums` adapt them to the plan interfaces. The fused
plans and the self-product plan implement the interfaces directly.
"""

import math
import typing
from functools import partial

import numpy as np
import torch
from torch import Tensor, nn

from natto.expression import TPExpression, align_x, share, symmetrize
from natto.ops.buffers import ExactBuffers, coupling, rank_slice, width
from natto.ops.frame import EDGE_FRAME_MULTIPLICATIONS, CompactRotation, edge_frame
from natto.ops.frame_fused import FusedFrame
from natto.ops.fused import Backend
from natto.ops.fused_plans import FusedAtom, FusedEdge


class EdgeContext(typing.NamedTuple):
    """What an edge plan forms once per edge, before the per-channel work.

    Attributes:
        y: The harmonics, or a contraction of them (``harmonic_first``).
        D: D_l(Q) of the edge frame, l = 0, ..., L1; None without a frame.
        D_inv: D_l(Q)^-1 for the output weights; None without a frame.
    """

    y: Tensor
    D: list[Tensor] | None = None
    D_inv: list[Tensor] | None = None


class EdgePlan(typing.Protocol):
    """What ``EdgeTP`` calls: ``forward(x, y, W)`` with the arguments and output
    of `natto.ops.EdgeTP`, and ``multiplications``, as in `_PartialSums`."""

    def __call__(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor: ...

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
    ) -> Tensor: ...

    def multiplications(self) -> dict[str, int] | None: ...


class AtomPlan(typing.Protocol):
    """What ``AtomTP`` calls: ``forward(x, y, W, index)`` with the arguments and
    output of `natto.ops.AtomTP`, and ``multiplications``, as in `_PartialSums`. A
    plan with ``requires_identical_inputs`` takes y = x only."""

    requires_identical_inputs: bool

    def __call__(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None
    ) -> Tensor: ...

    def multiplications(self) -> dict[str, int] | None: ...


class EdgePlanFactory(typing.Protocol):
    """Builds an `EdgePlan` from the terms, the output weights, the sector routing
    and the backend."""

    def __call__(
        self, expr: TPExpression, L3: list[int], parity: bool, backend: Backend
    ) -> EdgePlan: ...


class AtomPlanFactory(typing.Protocol):
    """Builds an `AtomPlan` from the terms, the output weights, the number of
    sectors and the backend."""

    def __call__(
        self, expr: TPExpression, L3: list[int], Nz: int, backend: Backend
    ) -> AtomPlan: ...


class _PartialSums(nn.Module):
    """A TP evaluated as weighted partial sums, then assigned to the outputs.

    Subclasses provide ``row_path``, the path of each of the K partial sums, and
    either ``coefficients``, an :class:`ExactBuffers` with ``A``, which assigns the
    partial sums to the output components, or their own ``combine``.
    ``partial(x, y, W, index)`` takes x, y broadcast to (..., S, F, W1|W2) and path
    weights W (..., S, P, F), or a table (T, ..., P, F) that ``index`` selects per
    batch row, and returns the weighted partial sums (..., S, F, K). An edge TP
    calls ``prepare`` once per batch row, then ``edge_partial`` and ``finish``.
    """

    def partial(self, x: Tensor, y: Tensor, W: Tensor, index=None) -> Tensor:
        raise NotImplementedError

    def combine(self, S: Tensor) -> Tensor:
        """Partial sums (..., F, K) to the output components."""
        return S @ self.coefficients.exact("A", S)

    def prepare(self, y: Tensor) -> EdgeContext:
        return EdgeContext(y)

    def edge_partial(self, x: Tensor, ctx: EdgeContext, W: Tensor) -> Tensor:
        return self.partial(x, ctx.y, W)

    def finish(self, S: Tensor, ctx: EdgeContext) -> Tensor:
        return self.combine(S)

    def multiplications(self) -> dict[str, int]:
        """The multiplications this plan executes for one sector.

        Every matrix product counts at the full size of its operands, zeros
        included; additions, gathers and sector routing are not counted.

        Returns:
            ``channel``: per batch row and channel; ``row``: per batch row, shared
            by its channels; ``forward``: per channel once per forward pass, or
            per table row with an indexed table.
        """
        raise NotImplementedError

    def _combine_multiplications(self) -> int:
        """The assignment of the partial sums: a dense matrix product."""
        return math.prod(self.coefficients.exact("A", torch.zeros(())).shape)


class _DensePlan(nn.Module):
    """Grouped weighted einsums over compact coupling blocks.

    Each output weight is evaluated in one einsum, including path weights and
    sector routing. PyTorch chooses the contraction order.
    """

    requires_identical_inputs = False

    def __init__(
        self,
        expr: TPExpression,
        L3: list[int],
        *,
        channel_y: bool = False,
        parity: bool = False,
        Nz: int = 1,
    ):
        super().__init__()
        self.channel_y, self.parity, self.Nz = channel_y, parity, Nz
        self.coefficients = ExactBuffers()
        self.blocks = []
        self.path_slices = []
        W1, W2 = width(expr.L1), width(expr.L2)
        for g, l3 in enumerate(L3):
            group = [p for p, path in enumerate(expr.paths) if path[2] == l3]
            size = 2 * l3 + 1
            self.blocks.append((len(group), size))
            contiguous = bool(group) and group == list(range(group[0], group[-1] + 1))
            self.path_slices.append(
                slice(group[0], group[-1] + 1) if contiguous else None
            )
            if not group:
                continue
            H = np.zeros((len(group), size, W1, W2))
            for n, path in enumerate(group):
                l1, l2, _ = expr.paths[path]
                H[n, :, rank_slice(l1), rank_slice(l2)] = coupling(l1, l2, l3)
            self.coefficients.register_exact(f"H{g}", H)
            if not contiguous:
                self.register_buffer(f"paths{g}", _indices(group), persistent=False)
            if parity:
                route = torch.zeros(2, 2, len(group))
                for n, path in enumerate(group):
                    odd = expr.paths[path][1] % 2
                    for sector in range(2):
                        route[sector ^ odd, sector, n] = 1
                self.register_buffer(f"route{g}", route, persistent=False)
        if channel_y and Nz == 2:
            self.register_buffer(
                "sectors",
                torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]),
                persistent=False,
            )

    def forward(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None = None
    ) -> Tensor:
        W = _gather(W, index)
        if self.channel_y:
            batch = torch.broadcast_shapes(
                x.shape[:-3], y.shape[:-3], W.shape[: -(2 if self.Nz == 1 else 4)]
            )
            sectors = self.Nz
        else:
            batch = torch.broadcast_shapes(x.shape[:-3], y.shape[:-1], W.shape[:-3])
            sectors = max(x.shape[-3], W.shape[-3])
        output_sectors = 2 if self.parity else sectors
        result = []
        for g, (paths, size) in enumerate(self.blocks):
            if not paths:
                result.append(x.new_zeros((*batch, output_sectors, x.shape[-2], size)))
                continue
            H = self.coefficients.exact(f"H{g}", x)
            selection = self.path_slices[g]
            if selection is None:
                weights = W.index_select(-2, getattr(self, f"paths{g}"))
            else:
                weights = W[..., selection, :]
            if self.channel_y and self.Nz == 2:
                out = torch.einsum(
                    "def,pabc,...efpF,...eFb,...fFc->...dFa",
                    self.sectors.to(x),
                    H,
                    weights,
                    x,
                    y,
                )
            elif self.channel_y:
                out = torch.einsum("pabc,...pF,...sFb,...sFc->...sFa", H, weights, x, y)
            elif self.parity:
                route = getattr(self, f"route{g}")[:, :sectors].to(x)
                out = torch.einsum(
                    "dep,pabc,...epF,...eFb,...c->...dFa", route, H, weights, x, y
                )
            else:
                out = torch.einsum("pabc,...spF,...sFb,...c->...sFa", H, weights, x, y)
            result.append(out)

        return torch.cat(result, dim=-1)

    def multiplications(self) -> None:
        """The weighted einsum's work depends on PyTorch's contraction planner."""
        return None


class _GatherScatterMessage:
    """Receiver sum for plans that evaluate one product per edge."""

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
        """Gather sender features and sum the weighted products onto receivers."""
        if weight_rows is not None:
            W = W.index_select(0, weight_rows)
        messages = self(x[sender], y, W)
        out = messages.new_zeros((num_receivers, *messages.shape[1:]))

        return out.index_add(0, receiver, messages)


class _DenseEdge(_GatherScatterMessage, _DensePlan):
    """Dense weighted products with ordinary receiver accumulation."""


def _dense_edge(
    expr: TPExpression, L3: list[int], parity: bool, backend: Backend
) -> EdgePlan:
    return _DenseEdge(expr, L3, parity=parity)


def _dense_atom(
    expr: TPExpression, L3: list[int], Nz: int, backend: Backend
) -> AtomPlan:
    return _DensePlan(expr, L3, channel_y=True, Nz=Nz)


class _ProductPlan(_PartialSums):
    """Each distinct product once, one row per nonzero (path, output) sum."""

    def __init__(self, expr: TPExpression, L3: list[int], channel_y: bool = False):
        super().__init__()
        self.channel_y = channel_y
        sharing = share(expr)
        product_of = {pair: n for n, pair in enumerate(sharing.products)}
        rows, row_path, columns, size = _rows(expr, L3)
        C = np.zeros((len(row_path), len(sharing.products)))
        for p, terms in enumerate(expr.terms):
            for t in terms:
                C[rows[p, t.output], product_of[t.a, t.b]] += expr.coefficient(p, t)
        self.coefficients = ExactBuffers()
        self.coefficients.register_exact("C", C)  # (rows, products)
        self.coefficients.register_exact("A", _assign(columns, size))
        # symmetrization can cancel every product, as in x (x) x of an
        # antisymmetric path; empty index buffers then give zeros of the right shape
        a_idx, b_idx = (
            _indices([a for a, _ in sharing.products]),
            _indices([b for _, b in sharing.products]),
        )
        self.register_buffer("a_idx", a_idx, persistent=False)
        self.register_buffer("b_idx", b_idx, persistent=False)
        self.register_buffer("row_path", _indices(row_path), persistent=False)

    def partial(self, x: Tensor, y: Tensor, W: Tensor, index=None) -> Tensor:
        yb = y[..., self.b_idx]
        if not self.channel_y:  # an edge harmonic, shared by sectors and channels
            yb = yb[..., None, None, :]
        P = x[..., self.a_idx] * yb
        S = P @ self.coefficients.exact("C", P).T  # (..., S, F, rows)

        return S * _row_weights(W, self.row_path, index)

    def multiplications(self) -> dict[str, int]:
        products, rows = len(self.a_idx), len(self.row_path)
        channel = products + rows * products + rows + self._combine_multiplications()

        return dict(channel=channel, row=0, forward=0)


class _FoldedPlan(_PartialSums):
    """Path weights folded into the coefficients once, before the per-row work.

    The weights of an ``AtomTP`` are shared by all batch rows, or by those with the same table
    index, so sum_p w_p c_p is formed once per channel (and table row) for each output
    component and product, and terms of different paths with the same output and
    product, as in a symmetrized self-product, merge into one.
    """

    def __init__(self, expr: TPExpression, L3: list[int]):
        super().__init__()
        sharing = share(expr)
        product_of = {pair: n for n, pair in enumerate(sharing.products)}
        _, _, _, size = _rows(expr, L3)
        offset = dict(zip(L3, np.cumsum([0] + [2 * l3 + 1 for l3 in L3])))
        entries: dict[tuple[int, int], int] = {}  # (column, product) -> entry
        values = []
        for p, ((_, _, l3), terms) in enumerate(zip(expr.paths, expr.terms)):
            for t in terms:
                key = (offset[l3] + t.output, product_of[t.a, t.b])
                values.append((entries.setdefault(key, len(entries)), p, t))
        Cf = np.zeros((len(entries), len(expr.paths)))
        for k, p, t in values:
            Cf[k, p] += expr.coefficient(p, t)
        self.coefficients = ExactBuffers()
        self.coefficients.register_exact("Cf", Cf)  # (entries, P)
        self.coefficients.register_exact("A", _assign([c for c, _ in entries], size))
        # symmetrization can cancel every product, as in x (x) x of an
        # antisymmetric path; empty index buffers then give zeros of the right shape
        a_idx, b_idx = (
            _indices([a for a, _ in sharing.products]),
            _indices([b for _, b in sharing.products]),
        )
        self.register_buffer("a_idx", a_idx, persistent=False)
        self.register_buffer("b_idx", b_idx, persistent=False)
        self.register_buffer(
            "entry_product", _indices([n for _, n in entries]), persistent=False
        )

    def fold(self, W: Tensor) -> Tensor:
        """Path weights (..., P, F) to folded coefficients (..., F, entries)."""
        return W.transpose(-1, -2) @ self.coefficients.exact("Cf", W).T

    def partial(self, x: Tensor, y: Tensor, W: Tensor, index=None) -> Tensor:
        M = _gather(self.fold(W), index)  # folded once, then read per row
        P = x[..., self.a_idx] * y[..., self.b_idx]

        return P[..., self.entry_product] * M

    def multiplications(self) -> dict[str, int]:
        entries, paths = self.coefficients.exact("Cf", torch.zeros(())).shape
        channel = len(self.a_idx) + entries + self._combine_multiplications()

        return dict(channel=channel, row=0, forward=entries * paths)


class _SelfProductPlan(nn.Module):
    """An atom plan on the symmetrized terms, where the two factors are one tensor.

    With two sectors, x_e (x) x_f is a self-product only for e = f, which gives
    output sector 0; the products of x_0 and x_1, which give sector 1, keep all
    their terms.

    Args:
        sums: The partial-sum implementation, built from (expression, L3).
        expr: The exact terms.
        L3: The output weights.
        Nz: Number of sectors, 1 or 2.
    """

    requires_identical_inputs = True

    def __init__(
        self,
        sums: typing.Callable[[TPExpression, list[int]], "_PartialSums"],
        expr: TPExpression,
        L3: list[int],
        Nz: int,
    ):
        super().__init__()
        self.Nz = Nz
        self.symmetric = sums(symmetrize(expr), L3)
        # the cross-sector products of two sectors are not self-products
        self.general = sums(expr, L3) if Nz == 2 else None

    def forward(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None = None
    ) -> Tensor:
        sym, gen = self.symmetric, self.general
        if self.Nz == 1:
            return sym.combine(sym.partial(x, x, W.unsqueeze(-3), index))
        # output 0 sums x_e (x) x_e, output 1 the cross terms
        Wd = W.diagonal(dim1=-4, dim2=-3).movedim(-1, -3)  # (T?, e, P, F)
        same = sym.combine(sym.partial(x, x, Wd, index).sum(-3, keepdim=True))
        x0, x1 = x[..., :1, :, :], x[..., 1:, :, :]
        cross = gen.partial(x0, x1, W[..., 0, 1, :, :].unsqueeze(-3), index)
        cross = cross + gen.partial(x1, x0, W[..., 1, 0, :, :].unsqueeze(-3), index)

        return torch.cat([same, gen.combine(cross)], dim=-3)

    def multiplications(self) -> dict[str, int]:
        """Those of the symmetrized plan: one sector is one self-product."""
        return self.symmetric.multiplications()


class _HarmonicFirstPlan(_PartialSums):
    """y contracted first, once per edge, then applied to x per channel."""

    def __init__(self, expr: TPExpression, L3: list[int]):
        super().__init__()
        rows, row_path, columns, size = _rows(expr, L3)
        pairs: dict[tuple[int, int], int] = {}  # (row, a) -> pair
        entries = []
        for p, terms in enumerate(expr.terms):
            for t in terms:
                pair = pairs.setdefault((rows[p, t.output], t.a), len(pairs))
                entries.append((pair, t.b, expr.coefficient(p, t)))
        G = np.zeros((len(pairs), width(expr.L2)))  # the whole declared input
        for pair, b, value in entries:
            G[pair, b] += value
        B = np.zeros((len(pairs), len(row_path)))
        B[np.arange(len(pairs)), [r for r, _ in pairs]] = 1.0
        self.coefficients = ExactBuffers()
        self.coefficients.register_exact("G", G)  # (pairs, W2)
        self.coefficients.register_exact("B", B)  # (pairs, rows)
        self.coefficients.register_exact("A", _assign(columns, size))
        self.register_buffer("a_idx", _indices([a for _, a in pairs]), persistent=False)
        self.register_buffer("row_path", _indices(row_path), persistent=False)

    def prepare(self, y: Tensor) -> EdgeContext:
        return EdgeContext(y @ self.coefficients.exact("G", y).T)  # (..., pairs)

    def partial(self, x: Tensor, T: Tensor, W: Tensor, index=None) -> Tensor:
        X = x[..., self.a_idx] * T[..., None, None, :]  # (..., S, F, pairs)
        S = X @ self.coefficients.exact("B", X)  # (..., S, F, rows)

        return S * _row_weights(W, self.row_path, index)

    def multiplications(self) -> dict[str, int]:
        pairs, W2 = self.coefficients.exact("G", torch.zeros(())).shape
        rows = len(self.row_path)
        channel = pairs + pairs * rows + rows + self._combine_multiplications()

        return dict(channel=channel, row=pairs * W2, forward=0)


class _EdgeFramePlan(_PartialSums):
    """The edge TP in the frame where the edge direction is x.

    y must be the harmonics h(n) of the edge direction n, whose weight-1 part is n.
    A rotation Q with Q n = x gives TP(x, h(n)) = D(Q)^-1 TP(D(Q) x, h(x)), and
    h(x) is a constant sparse vector, so each path is a fixed sparse matrix
    M_p = K_p(., h(x)), exact from natto's `align_x`. Per edge and channel this
    rotates the input, applies the
    weighted M_p, and rotates the output back. The result does not depend on which
    Q is chosen; two charts keep Q smooth for every direction. When every path has
    l2 = 0, nothing depends on the direction and there is no frame.
    """

    def __init__(self, expr: TPExpression, L3: list[int]):
        super().__init__()
        rows, row_path, columns, size = _rows(expr, L3)
        self.L1, self.L3 = expr.path_L1, list(L3)  # only the inputs the paths read
        self.framed = expr.path_L2 > 0
        M = np.zeros((len(row_path), width(self.L1)))
        for p, M_p in enumerate(align_x(expr)):  # each path with y = h(x), exact
            for (i, a), value in M_p.entries.items():
                M[rows[p, i], a] = float(value) * math.sqrt(M_p.radicand)
        keep = np.flatnonzero(np.abs(M).sum(-1) > 0)  # rows that vanish at x drop
        self.coefficients = ExactBuffers()
        self.coefficients.register_exact("M", M[keep])  # (rows, W1)
        self.coefficients.register_exact("A", _assign([columns[r] for r in keep], size))
        self.register_buffer(
            "row_path", _indices([row_path[r] for r in keep]), persistent=False
        )
        if self.framed:
            self.rotation = CompactRotation(max(self.L1, *L3))

    def prepare(self, y: Tensor) -> EdgeContext:
        if not self.framed:
            return EdgeContext(y)
        Q = edge_frame(y[..., 1:4])  # (..., 3, 3), Q n = x; h_1(n) = n
        D = self.rotation(Q, self.L1)  # the inputs
        D_inv = self.rotation(Q.mT, max(self.L3))  # D(Q)^-1 = D(Q^T), the outputs

        return EdgeContext(y, D, D_inv)

    def edge_partial(self, x: Tensor, ctx: EdgeContext, W: Tensor) -> Tensor:
        x = x[..., : width(self.L1)]
        if ctx.D is not None:  # D(Q) x
            x = torch.cat(
                [
                    x[..., rank_slice(ell)] @ ctx.D[ell].unsqueeze(-3).mT
                    for ell in range(self.L1 + 1)
                ],
                dim=-1,
            )
        S = x @ self.coefficients.exact("M", x).T  # (..., S, F, rows)

        return S * _row_weights(W, self.row_path, None)

    def finish(self, S: Tensor, ctx: EdgeContext) -> Tensor:
        z = self.combine(S)  # in the edge frame, output weights concatenated
        if ctx.D_inv is None:
            return z
        out, start = [], 0
        for ell in self.L3:
            out.append(
                z[..., start : start + 2 * ell + 1] @ ctx.D_inv[ell].unsqueeze(-3).mT
            )
            start += 2 * ell + 1

        return torch.cat(out, dim=-1)

    def multiplications(self) -> dict[str, int]:
        rows, W1 = self.coefficients.exact("M", torch.zeros(())).shape
        channel = rows * W1 + rows + self._combine_multiplications()
        row = 0
        if self.framed:  # rotate in and out per channel; the frame per edge
            channel += sum((2 * ell + 1) ** 2 for ell in range(self.L1 + 1))
            channel += sum((2 * ell + 1) ** 2 for ell in self.L3)
            row = EDGE_FRAME_MULTIPLICATIONS + sum(
                self.rotation.multiplications(L) for L in (self.L1, max(self.L3))
            )

        return dict(channel=channel, row=row, forward=0)


def _rows(expr: TPExpression, L3: list[int]):
    """Rows of nonzero (path, output component) sums and the output columns."""
    offsets, size = {}, 0
    for l3 in L3:
        offsets[l3] = size
        size += 2 * l3 + 1
    rows: dict[tuple[int, int], int] = {}
    row_path, columns = [], []
    for p, ((_, _, l3), terms) in enumerate(zip(expr.paths, expr.terms)):
        for t in terms:
            if (p, t.output) not in rows:
                rows[p, t.output] = len(rows)
                row_path.append(p)
                columns.append(offsets[l3] + t.output)

    return rows, row_path, columns, size


def _indices(values: list[int]) -> Tensor:
    """An index buffer; long also when empty."""
    return torch.tensor(values, dtype=torch.long)


def _assign(columns: list[int], size: int) -> np.ndarray:
    A = np.zeros((len(columns), size))
    A[np.arange(len(columns)), columns] = 1.0

    return A


def _row_weights(W: Tensor, row_path: Tensor, index: Tensor | None) -> Tensor:
    """Path weights (..., P, F), or a table if indexed, to (..., F, rows)."""
    return _gather(W, index)[..., row_path, :].transpose(-1, -2)


def _gather(W: Tensor, index: Tensor | None) -> Tensor:
    """Indexed table (T, ...) to per-row (N, ...); unchanged without index."""
    return W if index is None else W[index]


class _EdgeSums(_GatherScatterMessage, nn.Module):
    """An edge plan from partial sums, with the sector routing of ``parity``.

    Args:
        sums: The partial-sum implementation.
        expr: The exact terms, for the l2 of each path.
        parity: Route sectors by the parity of l2, as in `natto.ops.EdgeTP`.
    """

    def __init__(self, sums: _PartialSums, expr: TPExpression, parity: bool):
        super().__init__()
        self.sums, self.parity = sums, parity
        if parity:
            l2 = torch.tensor([l2 for _, l2, _ in expr.paths])
            odd = (l2[sums.row_path] % 2).bool()
            self.register_buffer("odd_rows", odd, persistent=False)

    def forward(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor:
        # the batch shape is that of x, y and W broadcast, whether or not a strategy
        # reads y: x carries it into every plan (a view, no copy)
        batch = torch.broadcast_shapes(x.shape[:-3], y.shape[:-1], W.shape[:-3])
        x = x.expand(*batch, *x.shape[-3:])
        ctx = self.sums.prepare(y)
        S = self.sums.edge_partial(x, ctx, W)  # (..., S, F, rows)
        if self.parity:
            if S.shape[-3] == 2:  # rows of odd l2 move to the other sector
                S = torch.where(self.odd_rows, S.flip(-3), S)
            else:
                zero = torch.zeros_like(S)
                S = torch.cat(
                    [
                        torch.where(self.odd_rows, zero, S),
                        torch.where(self.odd_rows, S, zero),
                    ],
                    dim=-3,
                )

        return self.sums.finish(S, ctx)

    def multiplications(self) -> dict[str, int]:
        return self.sums.multiplications()


class _AtomSums(nn.Module):
    """An atom plan from partial sums: output sector d sums the products of
    sectors e and f with e XOR f = d.

    Args:
        sums: The partial-sum implementation.
        Nz: Number of sectors, 1 or 2.
    """

    requires_identical_inputs = False

    def __init__(self, sums: _PartialSums, Nz: int):
        super().__init__()
        self.sums, self.Nz = sums, Nz
        if Nz == 2:
            # S_z2[d, e, f] = 1 if e XOR f == d
            S = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
            self.register_buffer("S_z2", S, persistent=False)

    def forward(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None = None
    ) -> Tensor:
        sums = self.sums
        if self.Nz == 1:  # x, y (..., 1, F, W), W (T?, P, F)
            return sums.combine(sums.partial(x, y, W.unsqueeze(-3), index))
        # x, y (..., 2, F, W), W (T?, e, f, P, F)
        S = sums.partial(x[..., :, None, :, :], y[..., None, :, :, :], W, index)
        S = torch.einsum("def, ...efFk -> ...dFk", self.S_z2.to(S), S)

        return sums.combine(S)

    def multiplications(self) -> dict[str, int]:
        return self.sums.multiplications()


#: A partial-sum implementation built from the terms and the output weights
_SumsFactory = typing.Callable[[TPExpression, list[int]], _PartialSums]


def _edge(sums: _SumsFactory) -> EdgePlanFactory:
    """An edge strategy from a partial-sum implementation."""

    def build(
        expr: TPExpression, L3: list[int], parity: bool, backend: Backend
    ) -> EdgePlan:
        return _EdgeSums(sums(expr, L3), expr, parity)

    return build


def _atom(sums: _SumsFactory) -> AtomPlanFactory:
    """An atom strategy from a partial-sum implementation."""

    def build(expr: TPExpression, L3: list[int], Nz: int, backend: Backend) -> AtomPlan:
        return _AtomSums(sums(expr, L3), Nz)

    return build


def _self(sums: _SumsFactory) -> AtomPlanFactory:
    """A self-product atom strategy, see `_SelfProductPlan`."""

    def build(expr: TPExpression, L3: list[int], Nz: int, backend: Backend) -> AtomPlan:
        return _SelfProductPlan(sums, expr, L3, Nz)

    return build


def _channel_y(sums: type[_PartialSums]) -> _SumsFactory:
    """The partial sums of an atom TP, where y has channels."""
    return lambda expr, L3: sums(expr, L3, channel_y=True)


#: Edge TP strategies by name
EDGE_STRATEGIES: dict[str, EdgePlanFactory] = {
    "dense": _dense_edge,
    "shared": _edge(_ProductPlan),
    "harmonic_first": _edge(_HarmonicFirstPlan),
    "so2_reference": _edge(_EdgeFramePlan),
    "fused": FusedEdge,
    "so2": FusedFrame,
    "fused_harmonic": partial(FusedEdge, harmonic=True),
}

#: Atom TP strategies by name
ATOM_STRATEGIES: dict[str, AtomPlanFactory] = {
    "dense": _dense_atom,
    "shared": _atom(_channel_y(_ProductPlan)),
    "folded": _atom(_FoldedPlan),
    "self": _self(_channel_y(_ProductPlan)),
    "self_folded": _self(_FoldedPlan),
    "fused": FusedAtom,
}


def edge_plan(
    strategy: str, expr: TPExpression, L3: list[int], parity: bool, backend: Backend
) -> EdgePlan:
    """The plan of an edge TP by strategy name, see `natto.ops.EdgeTP`.

    Raises:
        ValueError: For a strategy not in ``EDGE_STRATEGIES``.
    """
    return _lookup(EDGE_STRATEGIES, strategy)(expr, list(L3), parity, backend)


def atom_plan(
    strategy: str, expr: TPExpression, L3: list[int], Nz: int, backend: Backend
) -> AtomPlan:
    """The plan of an atom TP by strategy name, see `natto.ops.AtomTP`.

    Raises:
        ValueError: For a strategy not in ``ATOM_STRATEGIES``.
    """
    return _lookup(ATOM_STRATEGIES, strategy)(expr, list(L3), Nz, backend)


_Factory = typing.TypeVar("_Factory")


def _lookup(strategies: dict[str, _Factory], strategy: str) -> _Factory:
    if strategy not in strategies:
        raise ValueError(
            f"strategy must be one of {tuple(strategies)}; got {strategy!r}"
        )

    return strategies[strategy]


#: The general counterpart of each atom strategy, for products that are not x (x) x
GENERAL_STRATEGY = {
    "dense": "dense",
    "shared": "shared",
    "folded": "folded",
    "self": "shared",
    "self_folded": "folded",
    "fused": "fused",
}

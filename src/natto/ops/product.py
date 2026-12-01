r"""Batched compact tensor products with given path weights.

A tensor product of compact features x and y over paths p = (l1, l2, l3) sums the
couplings of its paths, each scaled by a path weight:

    z[l3] = \sum_p W_p K_p(x[l1], y[l2]).

The weights are inputs, per channel and possibly per row of the batch; how they
are produced, learned or not, is up to the caller. Features carry a sector axis S:
1 without a Z2 grading, 2 with one, where sector 1 is odd. ``EdgeTP`` takes a
second input without sectors or channels, such as the harmonics of an edge;
``AtomTP`` takes two feature tensors. The evaluation strategy is chosen by name
(see `natto.ops.strategies`); all strategies give the same outputs and derivatives.
Where the ``fused`` strategy runs is chosen separately, by ``backend`` and
``chunk``, when the operator is built; the other strategies run as PyTorch
operations.
"""

from torch import Tensor, nn

from natto.expression import get_tp_expression
from natto.ops.fused import select_backend
from natto.ops.strategies import atom_plan, edge_plan

Path = tuple[int, int, int]


class EdgeTP(nn.Module):
    r"""Tensor product of features with a second input that has no channel.

    With ``parity=False`` each sector keeps its own: z[e] = \sum_p W_{e p}
    K_p(x[e], y). With ``parity=True``, weight l2 of y is odd for odd l2, so path p
    takes input sector e to output sector e XOR (l2 mod 2); one input sector then
    gives two output sectors.

    Args:
        paths: The paths (l1, l2, l3), in the order of the weights.
        L1: Maximum weight of x, which sets its layout.
        L2: Maximum weight of y, likewise.
        L3: The output weights, in the order of the output; a weight without paths
            gives zeros.
        strategy: One of ``EDGE_STRATEGIES``. ``so2_reference`` and ``so2`` need y to be the
            harmonics of a unit vector, as made by `natto.ops.Harmonics`.
            ``fused`` uses direct contraction; ``fused_harmonic`` opts into
            channel-shared harmonic contraction on either GPU backend. On
            PyTorch both use the direct reference. ``so2`` rotates into
            an x-aligned Cartesian frame, applies the exact aligned maps, and
            rotates back using the selected backend; it keeps per-edge intermediates.
        parity: Route sectors by the parity of l2, as above.
        backend: Where the fused strategies run: ``torch``, ``triton`` or ``tilelang``.
            GPU backends require their optional compiler at construction and
            CUDA inputs on each call. See `natto.ops.fused.select_backend`.
        chunk: For the fused strategies on PyTorch, the target number of (row, channel,
            term) products per step, at least one row; see
            `natto.ops.fused.TorchBackend`.

    Example::

        tp = EdgeTP([(1, 1, 0), (1, 1, 2)], 1, 1, [0, 2], strategy="so2_reference")
        z = tp(x, Harmonics(1)(n), W)  # x (E, 1, F, 4), W (E, 1, 2, F)
    """

    def __init__(
        self,
        paths: list[Path],
        L1: int,
        L2: int,
        L3: list[int],
        strategy: str = "dense",
        parity: bool = False,
        backend: str = "torch",
        chunk: int = 2**24,
    ):
        super().__init__()
        self.strategy = strategy
        self.parity = parity
        self.backend = select_backend(backend, chunk)
        self.expression = get_tp_expression(paths, L1=L1, L2=L2)
        self.plan = edge_plan(strategy, self.expression, L3, parity, self.backend)

    @property
    def supports_indexed(self) -> bool:
        """Whether this plan can contract directly into indexed output rows."""
        return hasattr(self.plan, "message")

    def indexed(
        self, x, y, W, input_rows, output_rows, num_outputs, *, weight_rows=None
    ):
        """Contract event operands using explicit feature, weight and output rows.

        Each event reads x at input_rows and accumulates into output_rows.
        Weight rows, when supplied, must already be validated by the caller.
        Use only with a plan that supports indexed execution.
        """
        if not self.supports_indexed:
            raise ValueError(f"{self.strategy!r} has no indexed contraction")

        return self.plan.message(
            x, y, W, input_rows, output_rows, num_outputs, weight_rows=weight_rows
        )

    @property
    def supports_indexed_product(self) -> bool:
        """Whether this plan accepts independent operand row maps."""
        return hasattr(self.plan, "indexed_product")

    def indexed_product(
        self,
        x,
        y,
        W,
        output_rows,
        num_outputs,
        *,
        x_rows=None,
        y_rows=None,
        weight_rows=None,
    ):
        """Sum fused products into output rows using independent operand row maps.

        Each optional integer map selects one valid operand row per event.
        An omitted operand map reads in event order. With output_rows=None,
        each event writes its own row and num_outputs gives the event count.
        """
        if not self.supports_indexed_product:
            raise ValueError(
                f"{self.strategy!r} does not support independent operand rows"
            )

        return self.plan.indexed_product(
            x, y, W, x_rows, y_rows, weight_rows, output_rows, num_outputs
        )

    def generated_arithmetic(self, input_sectors, weight_sectors, like):
        """Prepare slot expressions and coefficients for a custom fused kernel."""
        from natto.ops.codegen import ContractionArithmetic

        return ContractionArithmetic(
            self.plan.contraction_table(input_sectors, weight_sectors, like), like
        )

    def forward(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor:
        """
        Args:
            x: Shape (..., S, F, (L1 + 1)^2).
            y: Shape (..., (L2 + 1)^2).
            W: Path weights, shape (..., S or 1, P, F).

        Returns:
            Shape (..., S, F, sum(2 l3 + 1)), with S = 2 under ``parity`` and the
            batch shape ... of x, y and W broadcast.
        """
        return self.plan(x, y, W)


class AtomTP(nn.Module):
    r"""Tensor product of two feature tensors with the same sectors and channels.

    With one sector, z = \sum_p W_p K_p(x, y). With two, output sector d sums the
    products of sectors e and f with e XOR f = d, each with its own weights
    W_{e f p}. The weights may be one set for the whole batch or a table whose rows
    ``index`` selects per batch row, so that strategies such as ``folded`` work
    once per table row instead of once per batch row.

    With the fused TileLang backend, passing the same tensor as both operands
    and one set of path weights for all atoms allows symmetric component terms
    to be combined. Indexed weight tables use the general contraction.

    Args:
        paths: The paths (l1, l2, l3), in the order of the weights.
        L1: Maximum weight of x, which sets its layout.
        L2: Maximum weight of y, likewise.
        L3: The output weights, in the order of the output; a weight without paths
            gives zeros.
        strategy: One of ``ATOM_STRATEGIES``. ``self`` and ``self_folded`` need y to
            be x.
        Nz: Number of sectors, 1 or 2.
        backend: Where ``fused`` runs: ``torch``, ``triton`` or ``tilelang``.
            GPU backends require their optional compiler at construction and
            CUDA inputs on each call. See `natto.ops.fused.select_backend`.
        even_only: Return just output sector zero of a fused two-sector product.
            Both input sectors and the original path-weight indexing are retained.
        chunk: For ``fused`` on PyTorch, the target number of (row, channel,
            term) products per step, at least one row; see
            `natto.ops.fused.TorchBackend`.
    """

    def __init__(
        self,
        paths: list[Path],
        L1: int,
        L2: int,
        L3: list[int],
        strategy: str = "dense",
        Nz: int = 1,
        backend: str = "torch",
        chunk: int = 2**24,
        *,
        even_only: bool = False,
    ):
        super().__init__()
        if Nz not in (1, 2):
            raise ValueError(f"Nz must be 1 or 2; got {Nz}")
        self.strategy = strategy
        self.Nz = Nz
        self.backend = select_backend(backend, chunk)
        self.expression = get_tp_expression(paths, L1=L1, L2=L2)
        if even_only:
            from natto.ops.fused_plans import FusedAtom

            if strategy != "fused" or Nz != 2:
                raise ValueError("even_only requires a fused two-sector atom TP")
            self.plan = FusedAtom(self.expression, L3, Nz, self.backend, even_only=True)
        else:
            self.plan = atom_plan(strategy, self.expression, L3, Nz, self.backend)

    def forward(
        self, x: Tensor, y: Tensor, W: Tensor, index: Tensor | None = None
    ) -> Tensor:
        """
        Args:
            x: Shape (..., Nz, F, (L1 + 1)^2).
            y: Shape (..., Nz, F, (L2 + 1)^2).
            W: Path weights, shape (P, F) for Nz = 1 and (2, 2, P, F) for Nz = 2,
                or a table of them with a leading axis T if ``index`` is given.
            index: Row of the table for each batch row, shape (...), or None.

        Returns:
            Shape (..., S_out, F, sum(2 l3 + 1)). S_out is one with
            even_only=True and Nz otherwise. Both inputs retain Nz sectors.

        Raises:
            ValueError: If a ``self`` strategy gets a y that is not x.
        """
        if self.plan.requires_identical_inputs and y is not x:
            raise ValueError(f"The {self.strategy!r} strategy needs y to be x.")

        return self.plan(x, y, W, index)

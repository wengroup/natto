r"""Message passing with an edge tensor product, gathered and scattered in one op.

For an edge e from sender j(e) to receiver i(e),

    h[i] = \sum_{e: i(e) = i} TP(x[j(e)], y[e], W[e]),

with the TP of `natto.ops.EdgeTP`. ``MessageTP`` evaluates it with any edge
strategy: most gather the sender features, apply ``EdgeTP`` and scatter the
messages; ``so2`` performs rotations and aligned contraction with per-edge
intermediates, gathering in its input rotation and scattering in its output rotation; ``fused`` and ``fused_harmonic`` use one contraction over the edges (`natto.ops.fused`) that
reads the sender features from the atom array and adds each edge's result to its
receiver, without a graph-wide array of gathered features or messages. Its
derivatives, in the features, the edge inputs and the weights, to any order, are
contractions of the same kind: the feature gradient adds onto senders, the weight
and edge-input gradients stay per edge.
"""

from torch import Tensor, nn

from natto.ops.frame_fused import FusedFrame
from natto.ops.fused_plans import FusedEdge
from natto.ops.product import EdgeTP, Path
from natto.ops.strategies import EDGE_STRATEGIES

#: Strategies of ``MessageTP``: the edge strategies
MESSAGE_STRATEGIES = tuple(EDGE_STRATEGIES)


class MessageTP(nn.Module):
    r"""Edge TP of sender features with edge inputs, summed onto receivers.

    The sectors of x and W, the parity routing and the execution options are those
    of `natto.ops.EdgeTP`, which this module holds as ``edge``.

    Args:
        paths: The paths (l1, l2, l3), in the order of the weights.
        L1: Maximum weight of x, which sets its layout.
        L2: Maximum weight of y, likewise.
        L3: The output weights, in the order of the output.
        strategy: One of ``MESSAGE_STRATEGIES``. The fused strategies do not form the
            gathered features or the messages; the others gather the sender
            features of every edge and apply ``EdgeTP``. ``so2`` instead
            gathers/scatters within its rotations but retains edge-frame intermediates.
        parity: Route sectors by the parity of l2, as in ``EdgeTP``.
        backend: For the fused strategies, see ``EdgeTP``.
        chunk: For the fused strategies, see ``EdgeTP``.

    Example::

        tp = MessageTP([(1, 1, 0), (1, 1, 2)], 1, 1, [0, 2], strategy="fused")
        h = tp(x, Harmonics(1)(n), W, sender, receiver, len(x))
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
        self.edge = EdgeTP(paths, L1, L2, L3, strategy, parity, backend, chunk)

    @property
    def strategy(self) -> str:
        return self.edge.strategy

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        W: Tensor,
        sender: Tensor,
        receiver: Tensor,
        num_receivers: int,
    ) -> Tensor:
        """
        Args:
            x: Atom features, shape (Na, S, F, (L1 + 1)^2).
            y: Edge inputs, shape (E, (L2 + 1)^2).
            W: Path weights, shape (E, S or 1, P, F).
            sender: Sender atom of each edge, shape (E,).
            receiver: Receiver atom of each edge, shape (E,).
            num_receivers: Number of receiver atoms.

        Returns:
            Shape (num_receivers, S', F, sum(2 l3 + 1)), with S' = 2 under
            ``parity``.
        """
        plan = self.edge.plan
        if isinstance(plan, (FusedEdge, FusedFrame)):
            return plan.message(x, y, W, sender, receiver, num_receivers)
        m = self.edge(x[sender], y, W)
        out = m.new_zeros((num_receivers, *m.shape[1:]))

        return out.index_add(0, receiver, m)

    def edges(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor:
        """The TP of each edge, without a sum: `natto.ops.EdgeTP`, whose batch
        shapes broadcast.

        Args:
            x: Shape (..., S, F, (L1 + 1)^2).
            y: Shape (..., (L2 + 1)^2).
            W: Path weights, shape (..., S or 1, P, F).

        Returns:
            Shape (..., S', F, sum(2 l3 + 1)).
        """
        return self.edge(x, y, W)

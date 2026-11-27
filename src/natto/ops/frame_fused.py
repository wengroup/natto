"""Weighted edge products evaluated in a Cartesian edge-aligned frame.

The plan rotates each input rank once, applies exact aligned coupling maps, and
rotates each output rank back once. Message passing reads the original sender
array and accumulates the final rotation directly onto receivers. Rotated input
features live per edge; aligned output features stay inside the GPU kernel.
The existing contraction backends supply all derivatives.
"""

import math

import torch
from torch import Tensor, nn

from natto.expression import TPExpression, align_x
from natto.ops.buffers import width
from natto.ops.frame import CompactRotation, edge_frame
from natto.ops.frame_output import FrameOutputBackend, frame_output_table
from natto.ops.fused import Contraction, Rows, Slot, TermTable, broadcast_rows
from natto.ops.fused_plans import FusedEdge
from natto.ops.linear import RotationBackend


class FusedFrame(nn.Module):
    """Edge-aligned Cartesian products using the selected contraction backend.

    Args:
        expr: Exact tensor-product paths and their declared input ranks.
        L3: Output ranks, in their packed order.
        parity: Route sectors by the parity of each harmonic rank.
        backend: Backend used for rotations and aligned contractions.

    The harmonic input must be the Legendre-normalized compact harmonics of a
    unit direction. This plan preserves Cartesian storage throughout.
    """

    def __init__(self, expr: TPExpression, L3: list[int], parity: bool, backend):
        super().__init__()
        self.expression, self.L3 = expr, list(L3)
        self.parity, self.backend = parity, backend
        self.rotation_backend = RotationBackend(backend)
        self.output_backend = FrameOutputBackend(backend)
        # Scalar features are invariant under rotation: rotating their output
        # back just reconstructs the harmonics already supplied by the caller.
        self.scalar_plan = (
            FusedEdge(expr, L3, parity, backend) if expr.path_L1 == 0 else None
        )
        self.framed = expr.path_L2 > 0
        self.rotation = CompactRotation(max(expr.L1, *L3))
        self.tables = nn.ModuleDict()
        self.aligned = align_x(expr)

    def forward(self, x: Tensor, y: Tensor, W: Tensor) -> Tensor:
        """Evaluate weighted edge products in their aligned frames.

        Args:
            x: Features, shape (..., S, F, (L1+1)^2).
            y: Unit-direction harmonics, shape (..., (L2+1)^2).
            W: Path weights, shape (..., S or 1, P, F).

        Returns:
            Shape (..., S_out, F, sum(2*l+1)), with broadcast batch dimensions.
        """
        if self.scalar_plan is not None:
            return self.scalar_plan(x, y, W)
        shapes = dict(x=x.shape[:-3], y=y.shape[:-1], w=W.shape[:-3])
        batch = torch.broadcast_shapes(*shapes.values())
        events = math.prod(batch)
        slots = {
            name: Slot(broadcast_rows(shape, batch, x.device), math.prod(shape))
            for name, shape in shapes.items()
        }
        slots["g"] = Slot(Rows.IDENTITY, events)
        result = self._contract(
            x.reshape(-1, *x.shape[-3:]),
            y.reshape(-1, y.shape[-1]),
            W.reshape(-1, *W.shape[-3:]),
            events,
            slots,
        )

        return result.reshape(*batch, *result.shape[1:])

    def message(self, x, y, W, sender, receiver, num_receivers, *, weight_rows=None):
        """Evaluate sender features and accumulate onto receiver atoms.

        Args:
            x: Atom features, shape (Na, S, F, (L1+1)^2).
            y: Edge harmonics, shape (E, (L2+1)^2).
            W: Edge weights, shape (E, S or 1, P, F).
            sender: Sender indices, shape (E,).
            receiver: Receiver indices, shape (E,).
            num_receivers: Number of output atoms.
            weight_rows: Optional index mapping edges to weight rows.

        Returns:
            Features of shape (num_receivers, S_out, F, sum(2*l+1)).
        """
        if weight_rows is not None:
            W = W.index_select(0, weight_rows)
        if self.scalar_plan is not None:
            return self.scalar_plan.message(x, y, W, sender, receiver, num_receivers)
        events = sender.numel()
        slots = dict(
            g=Slot(receiver, num_receivers),
            x=Slot(sender, len(x)),
            y=Slot(Rows.IDENTITY, events),
            w=Slot(Rows.IDENTITY, events),
        )

        return self._contract(x, y, W, events, slots)

    def multiplications(self):
        """No hardware-independent operation count is assigned to this plan."""
        return None

    def _contract(self, x, y, W, events, slots):
        sectors, weight_sectors = x.shape[1], W.shape[1]
        if weight_sectors not in (1, sectors):
            raise ValueError("Weight sectors must be one or match input sectors")
        output_sectors = 2 if self.parity else sectors
        key = f"{sectors}_{weight_sectors}"
        if key not in self.tables:
            self.tables[key] = self._tables(sectors, weight_sectors).to(x)
        tables = self.tables[key]
        features = x.transpose(1, 2).flatten(2)
        weights = W.flatten(1, 2).transpose(1, 2)
        one = x.new_ones((1, 1))
        if not self.framed:
            # Scalar harmonics need neither a frame nor rotations.
            local_slots = dict(slots, y=Slot(Rows.SINGLE, 1, channel=False))
            result = Contraction(tables["aligned"], events, local_slots, self.backend)(
                "g", x=features, w=weights, y=one
            )
        else:
            Q = edge_frame(y[:, 1:4])
            if self.expression.L1 == max(self.L3):
                # Share launches for the polynomial recurrence when both sides
                # require the same ranks. Keep unequal ranges separate.
                pair = self.rotation(torch.stack((Q, Q.mT), dim=1))
                D = [value[:, 0] for value in pair]
                inverse = [value[:, 1] for value in pair]
            else:
                D = self.rotation(Q, self.expression.L1)
                inverse = self.rotation(Q.mT, max(self.L3))
            forward_values = torch.cat([value.flatten(-2) for value in D], dim=-1)
            inverse_values = torch.cat(
                [inverse[ell].flatten(-2) for ell in self.L3], dim=-1
            )
            rotation_slots = dict(
                g=Slot(Rows.IDENTITY, events),
                x=slots["x"],
                w=Slot(Rows.SINGLE, 1, channel=False),
                y=Slot(slots["y"].rows, slots["y"].num_rows, channel=False),
            )
            rotated = Contraction(
                tables["input"], events, rotation_slots, self.rotation_backend
            )("g", x=features, w=one, y=forward_values)
            output_slots = dict(
                slots,
                x=Slot(Rows.IDENTITY, events),
                y=Slot(slots["y"].rows, slots["y"].num_rows, channel=False),
            )
            result = Contraction(
                tables["product"], events, output_slots, self.output_backend
            )("g", x=rotated, w=weights, y=inverse_values)
        output_width = sum(2 * ell + 1 for ell in self.L3)

        return result.unflatten(-1, (output_sectors, output_width)).transpose(1, 2)

    def _tables(self, sectors, weight_sectors):
        expr = self.expression
        W1, W3, paths = (
            width(expr.L1),
            sum(2 * ell + 1 for ell in self.L3),
            len(expr.paths),
        )
        output_sectors = 2 if self.parity else sectors
        offsets, start = {}, 0
        for ell in self.L3:
            offsets[ell] = start
            start += 2 * ell + 1
        terms = []
        for sector in range(sectors):
            for path, ((_, ell2, ell3), aligned) in enumerate(
                zip(expr.paths, self.aligned)
            ):
                out_sector = sector ^ (ell2 % 2) if self.parity else sector
                q = (sector if weight_sectors > 1 else 0) * paths + path
                for (out, inp), coefficient in aligned.entries.items():
                    terms.append(
                        (
                            q,
                            out_sector * W3 + offsets[ell3] + out,
                            sector * W1 + inp,
                            0,
                            float(coefficient) * math.sqrt(aligned.radicand),
                        )
                    )
        tables = nn.ModuleDict(
            dict(
                aligned=TermTable(
                    terms,
                    dict(
                        q=weight_sectors * paths,
                        a=output_sectors * W3,
                        b=sectors * W1,
                        c=1,
                    ),
                )
            )
        )
        if self.framed:
            tables["input"] = _rotation_table(list(range(expr.L1 + 1)), sectors)
            tables["output"] = _rotation_table(self.L3, output_sectors)
            tables["product"] = frame_output_table(tables["aligned"], tables["output"])

        return tables


def _rotation_table(ranks, sectors):
    size = sum(2 * ell + 1 for ell in ranks)
    matrix_size = sum((2 * ell + 1) ** 2 for ell in ranks)
    terms = []
    for sector in range(sectors):
        start, matrix_start = 0, 0
        for ell in ranks:
            n = 2 * ell + 1
            for i in range(n):
                for j in range(n):
                    terms.append(
                        (
                            0,
                            sector * size + start + i,
                            sector * size + start + j,
                            matrix_start + i * n + j,
                            1.0,
                        )
                    )
            start += n
            matrix_start += n * n

    table = TermTable(
        terms, dict(q=1, a=sectors * size, b=sectors * size, c=matrix_size)
    )
    positions = dict(g=1, x=2, y=3)
    for out in positions:
        inputs = [name for name in positions if name != out]
        count = matrix_size if out == "y" else sectors * size
        groups = [[] for _ in range(count)]
        for term in terms:
            groups[term[positions[out]]].append(
                tuple(term[positions[name]] for name in inputs)
            )
        length = 1 << (max(map(len, groups)) - 1).bit_length()
        for index in range(2):
            values = torch.full((count, length), -1, dtype=torch.long)
            for row, pairs in enumerate(groups):
                values[row, : len(pairs)] = torch.tensor(
                    [pair[index] for pair in pairs], dtype=torch.long
                )
            table.register_buffer(f"linear_{out}_{index}", values, persistent=False)

    return table

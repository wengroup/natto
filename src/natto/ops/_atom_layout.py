"""GPU execution of the magnetic self-product in native atom feature layout."""

import torch

from natto.ops.fused import INDEX, SLOTS
from natto.ops.gpu import DEFAULTS


class AtomLayoutBackend:
    """Evaluate the four multilinear contractions with native x and y feature axes."""

    def __init__(self, name):
        self.name = name

    def contract(self, op, out, tensors):
        """Read x/y in atom layout and return each derivative in its operand layout."""
        inputs = [s for s in SLOTS if s != out]
        values = [
            tensors[s] if s in ("x", "y") else tensors[s].unsqueeze(1) for s in inputs
        ]
        events = op.num_events
        channels = values[0].shape[2]
        shared = out == "w"
        feature = out in ("x", "y")
        sectors = 2 if feature else 1
        key = INDEX[out]
        width = op.table.sizes[key]
        result = values[0].new_zeros(
            (1 if shared else events, sectors, channels, width // sectors)
        )
        if events and result.numel() and len(op.table):
            with torch.cuda.device(result.device):
                indices = getattr(op.table, "indices_" + key)
                coef = op.table.exact("coef_" + key, result)
                start = getattr(op.table, "start_" + key)
                schedule = DEFAULTS[self.name]
                if self.name == "triton":
                    import triton

                    from natto.ops.triton.kernels import _contract_kernel

                    block = schedule.shared_events if shared else 1
                    strides = [
                        k
                        for slot, v in zip(
                            (out, *inputs), (result, *values), strict=True
                        )
                        for k in (
                            0 if slot == "w" else v.stride(0),
                            v.stride(2),
                            v.stride(3),
                        )
                    ]
                    _contract_kernel[
                        (
                            triton.cdiv(events, block),
                            triton.cdiv(channels, schedule.block_f),
                            1,
                        )
                    ](
                        result,
                        *values,
                        *([None] * 4),  # implicit operand rows
                        *indices.unbind(),
                        coef,
                        start,
                        None,  # no receiver permutation
                        None,  # no receiver offsets
                        width,
                        events,
                        channels,
                        *strides,
                        True,
                        shared,
                        schedule.atomic_order,
                        block,
                        schedule.block_f,
                        False,
                        False,
                        False,
                        *(v.shape[3] for v in (*values, result)),
                        *(v.stride(1) for v in (*values, result)),
                        num_warps=schedule.num_warps,
                    )
                else:
                    from natto.ops.tilelang.atom_layout import kernel

                    kernel(
                        *(tuple(v.shape[1:]) for v in (*values, result)),
                        len(op.table),
                        -1 if shared else inputs.index("w"),
                        schedule.shared_events if shared else schedule.block_e,
                        schedule.block_f,
                        schedule.threads,
                    )(*values, indices, coef, start, result)

        return result if feature else result.squeeze(1)

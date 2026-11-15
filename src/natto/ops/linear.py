"""Execution of fixed sparse linear maps used by Cartesian frame rotations."""

import torch

from natto.ops._kernel_utils import _rows, _strides
from natto.ops.fused import Rows
from natto.ops.gpu import _require_default_execution


class RotationBackend:
    """Internal bilinear specialization of a rotation's four-slot contraction.

    The weight slot is the fixed scalar one and never requires a gradient. The
    existing contraction autograd supplies the input, matrix and higher
    derivatives, using the same padded pairs in each direction.
    """

    def __init__(self, backend):
        self.backend, self.name = backend, backend.name

    def contract(self, op, out, tensors):
        like = next(iter(tensors.values()))
        if self.name == "torch" or like.dtype != torch.float32:
            return self.backend.contract(op, out, tensors)
        _require_default_execution(self.name, op)
        if not like.is_cuda:
            raise RuntimeError("GPU rotations require CUDA inputs")
        inputs = [s for s in ("g", "x", "y") if s != out]
        channels = max(t.shape[1] for s, t in tensors.items() if op.slots[s].channel)
        shape = op.output_shape(out, channels)
        result = like.new_zeros(shape)
        if not op.num_events or not len(op.table) or 0 in shape:
            return result
        values = [
            tensors[s] if op.slots[s].channel else tensors[s].unsqueeze(1)
            for s in inputs
        ]
        target = result if op.slots[out].channel else result.unsqueeze(1)
        maps = [
            _rows(op.slots[s].rows, op.num_events, like.device) for s in (out, *inputs)
        ]
        indices = [getattr(op.table, f"linear_{out}_{i}") for i in range(2)]
        atomic, channel = op.slots[out].rows is not Rows.IDENTITY, op.slots[out].channel
        if self.name == "triton":
            import triton

            from natto.ops.triton.linear import kernel

            terms = indices[0].shape[1]
            grid = (
                (op.num_events, triton.cdiv(channels, 32), triton.cdiv(shape[-1], 4))
                if channel
                else (op.num_events, triton.cdiv(shape[-1], 4))
            )
            kernel[grid](
                target,
                *values,
                *maps,
                *indices,
                channels,
                shape[-1],
                terms,
                *target.stride(),
                *_strides(values[0]),
                *_strides(values[1]),
                CHANNEL=channel,
                ATOMIC=atomic,
                BF=32,
                BO=4,
                BT=triton.next_power_of_2(terms),
                num_warps=4,
            )
        else:
            from natto.ops.tilelang.linear import kernel

            execute = kernel(
                tuple(values[0].shape[1:]),
                tuple(values[1].shape[1:]),
                tuple(target.shape[1:]),
                channels,
                indices[0].shape[1],
                channel,
                atomic,
            )
            execute(*values, torch.stack(maps), *indices, target)

        return result

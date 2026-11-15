"""Factorized aligned products followed by output rotation.

The complete four-slot contraction is retained as the numerical reference and
for its autograd identities. GPU execution forms the latent aligned features
inside a block, then applies the output rotation without a global edge array.
"""

import torch
from torch import nn

from natto.ops._kernel_utils import _rows, _strides
from natto.ops.buffers import ExactBuffers
from natto.ops.fused import INDEX, Rows, TermTable
from natto.ops.gpu import _require_default_execution


class FrameOutputBackend:
    """Internal execution of the factorized aligned-map/output-rotation product."""

    def __init__(self, backend):
        self.backend, self.name = backend, backend.name

    def contract(self, op, out, tensors):
        like = next(iter(tensors.values()))
        if self.name == "torch" or like.dtype != torch.float32:
            return self.backend.contract(op, out, tensors)
        _require_default_execution(self.name, op)
        if not like.is_cuda:
            raise RuntimeError("GPU frame products require CUDA inputs")
        stage = op.table.stages[out]
        channels = max(t.shape[1] for s, t in tensors.items() if op.slots[s].channel)
        result = like.new_zeros(op.output_shape(out, channels))
        if not op.num_events or not len(op.table) or 0 in result.shape:
            return result
        values = [
            tensors[s] if op.slots[s].channel else tensors[s].unsqueeze(1)
            for s in stage.inputs
        ]
        target = result if op.slots[out].channel else result.unsqueeze(1)
        maps = [
            _rows(op.slots[s].rows, op.num_events, like.device)
            for s in (out, *stage.inputs)
        ]
        first, second = stage.first, stage.second
        coefficients = (
            stage.exact("first_coef", like),
            stage.exact("second_coef", like),
        )
        channel, atomic = op.slots[out].channel, op.slots[out].rows is not Rows.IDENTITY
        if self.name == "triton":
            import triton

            from natto.ops.triton.frame_output import kernel

            grid = (op.num_events, triton.cdiv(channels, 16) if channel else 1)
            kernel[grid](
                target,
                *values,
                *maps,
                first,
                second,
                *coefficients,
                channels,
                result.shape[-1],
                stage.latent,
                first.shape[-1],
                second.shape[-1],
                *target.stride(),
                *_strides(values[0]),
                *_strides(values[1]),
                *_strides(values[2]),
                CHANNEL=channel,
                ATOMIC=atomic,
                BF=16,
                BK=triton.next_power_of_2(stage.latent),
                BO=triton.next_power_of_2(result.shape[-1]),
                num_warps=8,
            )
        else:
            from natto.ops.tilelang.frame_output import kernel

            execute = kernel(
                *(tuple(v.shape[1:]) for v in values),
                tuple(target.shape[1:]),
                channels,
                stage.latent,
                first.shape[-1],
                second.shape[-1],
                channel,
                atomic,
            )
            execute(*values, torch.stack(maps), first, second, *coefficients, target)

        return result


def frame_output_table(aligned, rotation):
    """Compose exact table coefficients and prepare both derivative factorizations."""
    m = _terms(aligned)
    r = _terms(rotation)
    by_latent = {}
    for q, k, i, _, coefficient in m:
        by_latent.setdefault(k, []).append((q, i, coefficient))
    terms = [
        (q, a, i, c, coefficient * scale)
        for _, a, k, c, scale in r
        for q, i, coefficient in by_latent.get(k, [])
    ]
    table = TermTable(
        terms,
        dict(
            q=aligned.sizes["q"],
            a=rotation.sizes["a"],
            b=aligned.sizes["b"],
            c=rotation.sizes["c"],
        ),
    )
    latent = aligned.sizes["a"]
    forward = [(k, i, q, coefficient) for q, k, i, _, coefficient in m]
    reverse = [(k, a, c, coefficient) for _, a, k, c, coefficient in r]
    stages = {
        "g": (
            ("x", "w", "y"),
            forward,
            [(a, k, c, coefficient) for _, a, k, c, coefficient in r],
        ),
        "x": (
            ("g", "y", "w"),
            reverse,
            [(i, k, q, coefficient) for q, k, i, _, coefficient in m],
        ),
        "w": (
            ("g", "y", "x"),
            reverse,
            [(q, k, i, coefficient) for q, k, i, _, coefficient in m],
        ),
        "y": (
            ("x", "w", "g"),
            forward,
            [(c, k, a, coefficient) for _, a, k, c, coefficient in r],
        ),
    }
    table.stages = nn.ModuleDict(
        {
            out: _Stages(inputs, first, second, latent, table.sizes[INDEX[out]])
            for out, (inputs, first, second) in stages.items()
        }
    )

    return table


class _Stages(ExactBuffers):
    """Two sparse bilinear sums, connected by a latent component axis."""

    def __init__(self, inputs, first, second, latent, outputs):
        super().__init__()
        self.inputs, self.latent = inputs, latent
        # first/second: (2, component, padded_terms); -1 marks absent pairs.
        # Coefficients have shape (component, padded_terms), padded with zeros.
        # The second map's first index reads the latent result of the first map.
        for name, terms, size in (
            ("first", first, latent),
            ("second", second, outputs),
        ):
            groups = [[] for _ in range(size)]
            for out, a, b, value in terms:
                groups[out].append((a, b, value))
            width = 1 << (max(1, max(map(len, groups), default=0)) - 1).bit_length()
            indices = torch.full((2, size, width), -1, dtype=torch.long)
            coefficients = torch.zeros(size, width, dtype=torch.float64)
            for row, group in enumerate(groups):
                for j, (a, b, value) in enumerate(group):
                    indices[:, row, j] = torch.tensor((a, b))
                    coefficients[row, j] = value
            self.register_buffer(name, indices, persistent=False)
            self.register_exact(name + "_coef", coefficients.numpy())


def _terms(table):
    indices = zip(*(getattr(table, name).tolist() for name in "qabc"))

    # Composition must use the preserved source, never the current dtype buffer.
    coefficients = table.exact(
        "coef", torch.empty((), dtype=torch.float64, device="cpu")
    ).tolist()

    return [(*index, value) for index, value in zip(indices, coefficients)]

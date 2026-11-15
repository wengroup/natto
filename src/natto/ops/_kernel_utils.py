"""Row maps and broadcast strides shared by specialized GPU contractions."""

import torch

from natto.ops.fused import Rows


def _rows(rows, events, device):
    if rows is Rows.IDENTITY:
        return torch.arange(events, device=device)
    if rows is Rows.SINGLE:
        return torch.zeros(events, dtype=torch.long, device=device)

    return rows.contiguous()


def _strides(value):
    return (
        value.stride(0),
        0 if value.shape[1] == 1 else value.stride(1),
        value.stride(2),
    )

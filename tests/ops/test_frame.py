"""Compact rotations and edge frames."""

import numpy as np
import torch

from natto.compact import get_compact_rotation
from natto.ops import CompactRotation, edge_frame

from .helpers import rotation


def test_compact_rotation():
    # the shared recurrence against natto's S_l R^(x)l U_l, rotoinversions included
    Q = torch.stack([rotation(s, proper) for s in range(4) for proper in (True, False)])
    D = CompactRotation(4)(Q)
    for ell in range(5):
        np.testing.assert_allclose(
            D[ell].numpy(), get_compact_rotation(Q.numpy(), ell), atol=1e-14
        )


def test_edge_frame():
    # a proper rotation taking n to x, also at the poles and the chart boundary
    n = torch.nn.functional.normalize(torch.randn(6, 3), dim=-1)
    n = torch.cat([n, torch.tensor([[1.0, 0, 0], [-1, 0, 0], [0, 0.6, 0.8]])])
    Q = edge_frame(n)
    # Float32 inputs remain float32 even under the suite's float64 default.
    assert edge_frame(n.float()).dtype == torch.float32
    eye = torch.eye(3).expand_as(Q)
    torch.testing.assert_close(Q @ Q.mT, eye)
    torch.testing.assert_close(torch.det(Q), torch.ones(len(n)))
    torch.testing.assert_close((Q @ n[..., None])[..., 0], eye[:, 0])

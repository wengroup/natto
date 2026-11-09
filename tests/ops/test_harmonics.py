import numpy as np
import pytest
import torch

from natto.compact import get_compact_rotation
from natto.ops import Harmonics, rank_slice

from .helpers import harmonics, rotation


def test_harmonics_values():
    n = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    h = Harmonics(4)(n)
    for k in range(len(n)):
        np.testing.assert_allclose(h[k].numpy(), harmonics(n[k].numpy(), 4), atol=1e-14)


@pytest.mark.parametrize("proper", [True, False])
def test_harmonics_covariance(proper):
    # h_l(R n) = D_l(R) h_l(n); for a rotoinversion D_l carries the sign (-1)^l
    L = 4
    R = rotation(3, proper)
    n = torch.nn.functional.normalize(torch.randn(7, 3), dim=-1)
    H = Harmonics(L)
    left, right = H(n @ R.T), H(n)
    for ell in range(L + 1):
        D = torch.tensor(get_compact_rotation(R.numpy(), ell))
        torch.testing.assert_close(
            left[:, rank_slice(ell)], right[:, rank_slice(ell)] @ D.T
        )


def test_harmonics_derivatives():
    H = Harmonics(3)
    n = torch.nn.functional.normalize(torch.randn(3, 3), dim=-1).requires_grad_(True)
    assert torch.autograd.gradcheck(H, (n,))
    assert torch.autograd.gradgradcheck(H, (n,))

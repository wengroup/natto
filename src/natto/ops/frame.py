"""Edge frames and compact rotations.

A rotation R acts on compact weight-l components by D_l(R) = S_l R^(x)l U_l, with
D_l(R1 R2) = D_l(R1) D_l(R2) and D_l(R)^-1 = D_l(R^T). `edge_frame` gives, for each
edge direction n, a rotation Q with Q n = x, smooth in n on each of two charts.
"""

import torch
from torch import Tensor

from natto.compact import get_lift_rows, get_monomials, get_retained_components
from natto.ops.buffers import ExactBuffers


class CompactRotation(ExactBuffers):
    """Compact rotation matrices D_l(Q) of weights 0, ..., L.

    Row (a, b, c) of D_l(Q), the retained component with a x, b y and c z indices,
    holds the degree-l polynomial (q_x . t)^a (q_y . t)^b (q_z . t)^c in the rows
    q_i of Q, contracted with the lift: D_l[(a, b, c), j] = sum_m coeff_m U_l[m, j].
    Every such polynomial is one linear factor times a polynomial of degree l - 1
    with c = 0, so all weights share one recurrence. Neither the construction nor
    the forward pass forms a 3^l array: the lift rows of the monomials come from
    `natto.compact.get_lift_rows`.

    Args:
        L: Maximum weight.
    """

    def __init__(self, L: int):
        super().__init__()
        self.L = L
        parents = {(0, 0, 0): 0}  # polynomials with c = 0 of the previous degree
        for ell in range(1, L + 1):
            monomials = get_monomials(ell)
            previous = get_monomials(ell - 1)
            # out[m] = sum_i P[m - e_i] q_i; index len(previous) reads a zero column
            shift = torch.full((3, len(monomials)), len(previous), dtype=torch.long)
            for k, m in enumerate(monomials):
                for axis in range(3):
                    if m[axis] > 0:
                        down = list(m)
                        down[axis] -= 1
                        shift[axis, k] = previous.index(tuple(down))
            self.register_buffer(f"shift_{ell}", shift, persistent=False)
            rows, axes = [], []
            for a, b, c in get_retained_components(ell):
                if c:
                    rows.append(parents[(a, b, 0)])
                    axes.append(2)
                elif a:
                    rows.append(parents[(a - 1, b, 0)])
                    axes.append(0)
                else:
                    rows.append(parents[(0, b - 1, 0)])
                    axes.append(1)
            self.register_buffer(f"parent_{ell}", torch.tensor(rows), persistent=False)
            self.register_buffer(f"axis_{ell}", torch.tensor(axes), persistent=False)
            parents = {
                (a, b, 0): k
                for k, (a, b, c) in enumerate(get_retained_components(ell))
                if c == 0
            }
            # the lift rows of the monomials, (monomials, 2l + 1), built directly
            self.register_exact(f"U_{ell}", get_lift_rows(ell).numpy())

    def forward(self, Q: Tensor, L: int | None = None) -> list[Tensor]:
        """
        Args:
            Q: Rotations, shape (..., 3, 3).
            L: Maximum weight to form, at most the one built for; all if None.

        Returns:
            D_l(Q) for l = 0, ..., L, each of shape (..., 2l + 1, 2l + 1).
        """
        L = self.L if L is None else L
        D = [Q.new_ones(Q.shape[:-2] + (1, 1))]
        P = Q.new_ones(Q.shape[:-2] + (1, 1))  # (..., polynomials, monomials)
        for ell in range(1, L + 1):
            parent = P[..., getattr(self, f"parent_{ell}"), :]  # (..., 2l + 1, M')
            factor = Q[..., getattr(self, f"axis_{ell}"), :]  # (..., 2l + 1, 3)
            parent = torch.cat([parent, torch.zeros_like(parent[..., :1])], dim=-1)
            shift = getattr(self, f"shift_{ell}")  # (3, M)
            P = sum(parent[..., shift[i]] * factor[..., i, None] for i in range(3))
            D.append(P @ self.exact(f"U_{ell}", Q))
            P = P[..., : ell + 1, :]  # the c = 0 polynomials come first

        return D

    def multiplications(self, L: int | None = None) -> int:
        """Multiplications of one ``forward`` up to weight L: the products with the
        linear factors, then the matrix product with the lift rows."""
        L = self.L if L is None else L
        count = 0
        for ell in range(1, L + 1):
            monomials = getattr(self, f"shift_{ell}").shape[1]
            count += 3 * (2 * ell + 1) * monomials + (2 * ell + 1) ** 2 * monomials

        return count


#: Multiplications of `edge_frame` per direction: K @ K, the division by the
#: denominator and the flip of the second chart, which ``torch.where`` evaluates too
EDGE_FRAME_MULTIPLICATIONS = 27 + 9 + 9


def edge_frame(n: Tensor) -> Tensor:
    """A rotation Q with Q n = x for each unit vector n.

    For n_x >= 0, Q turns n to x about the axis n x x. For n_x < 0 it turns n to -x
    and then by pi about z. Each chart is a rational function of n with a
    denominator of at least 1, so Q and its derivatives are finite everywhere,
    including n = x, n = -x and the chart boundary n_x = 0.

    Args:
        n: Unit vectors, shape (..., 3).

    Returns:
        Rotations, shape (..., 3, 3).
    """
    c = n[..., 0]
    pos = c >= 0
    # v = n x x for the first chart, n x (-x) = -v for the second
    v = torch.stack([torch.zeros_like(c), n[..., 2], -n[..., 1]], dim=-1)
    v = torch.where(pos[..., None], v, -v)
    zero = torch.zeros_like(c)
    K = torch.stack(
        [
            torch.stack([zero, -v[..., 2], v[..., 1]], dim=-1),
            torch.stack([v[..., 2], zero, -v[..., 0]], dim=-1),
            torch.stack([-v[..., 1], v[..., 0], zero], dim=-1),
        ],
        dim=-2,
    )  # [v]_x
    denom = torch.where(pos, 1 + c, 1 - c)  # >= 1 on each chart
    eye = torch.eye(3, dtype=n.dtype, device=n.device)
    Q = eye + K + (K @ K) / denom[..., None, None]
    flip = torch.tensor([-1.0, -1.0, 1.0], dtype=n.dtype, device=n.device)

    return torch.where(pos[..., None, None], Q, flip[:, None] * Q)

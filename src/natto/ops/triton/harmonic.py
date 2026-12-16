"""Harmonic-first edge contractions shared across a channel tile."""

import triton
import triton.language as tl

from natto.ops.triton.kernels import row_index


@triton.jit
def contract_kernel(
    Out, A, B, Y, rows_out, rows_a, rows_b, rows_y, pairs_a, pairs_b,
    harmonic_index, coef, output_start, num_comp, num_events, F,
    so_r, so_f, so_k, sa_r, sa_f, sa_k, sb_r, sb_f, sb_k, sy_r, sy_k,
    ATOMIC: tl.constexpr, ATOMIC_ORDER: tl.constexpr, EVENTS: tl.constexpr, BLOCK: tl.constexpr,
    GROUPS: tl.constexpr, TERMS: tl.constexpr
):  # fmt: skip
    """Contract y once per group/event, then reuse it across channel lanes."""
    e0 = tl.program_id(0) * EVENTS
    e1 = tl.minimum(e0 + EVENTS, num_events)
    r_out = row_index(rows_out, e0)
    f = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for o in range(num_comp):
        lo = tl.load(output_start + o)
        hi = tl.load(output_start + o + 1)
        acc = tl.zeros([BLOCK], dtype=Out.dtype.element_ty)
        for ev in range(e0, e1):
            a_base = A + row_index(rows_a, ev) * sa_r + f * sa_f
            b_base = B + row_index(rows_b, ev) * sb_r + f * sb_f
            y_base = Y + row_index(rows_y, ev) * sy_r
            for group in range(lo, hi):
                h = tl.full((), 0, Out.dtype.element_ty)
                for n in tl.static_range(TERMS):
                    k = tl.load(coef + n * GROUPS + group)
                    c = tl.load(harmonic_index + n * GROUPS + group)
                    h += k * tl.load(y_base + c * sy_k, mask=k != 0, other=0)
                ia = tl.load(pairs_a + group)
                ib = tl.load(pairs_b + group)
                va = tl.load(a_base + ia * sa_k, mask=f < F, other=0)
                vb = tl.load(b_base + ib * sb_k, mask=f < F, other=0)
                acc += h * va * vb
        if hi > lo:
            target = Out + r_out * so_r + f * so_f + o * so_k
            if ATOMIC:
                tl.atomic_add(target, acc, mask=f < F, sem=ATOMIC_ORDER)
            else:
                tl.store(target, acc, mask=f < F)

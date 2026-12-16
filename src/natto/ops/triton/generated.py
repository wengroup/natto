"""Generated factored Triton contractions using ordinary event/channel schedules."""

from functools import lru_cache
from textwrap import indent

import triton
import triton.language as tl

from natto.ops.codegen import compile_source, emit
from natto.ops.triton.kernels import row_index


@lru_cache(maxsize=128)
def kernel(plan, split_output=False):
    parts = [_PREFIX]
    for output, groups in enumerate(plan):

        def load(slot, component):
            name = "abc"[slot]

            return (
                f"tl.load({name}_base + {component} * s{name}_k, mask=mask, other=0.0)"
            )

        arithmetic = "\n".join(
            "            " + line
            for line in emit(groups, load, lambda n: f"tl.load(coef + {n})")
        )
        source = _OUTPUT.format(arithmetic=arithmetic, output=output)
        if split_output:
            source = f"    if tl.program_id(2) == {output}:\n" + indent(source, "    ")
        parts.append(source)

    return compile_source(
        "".join(parts),
        dict(__name__=__name__, triton=triton, tl=tl, row_index=row_index),
        "_contract_kernel",
    )


_PREFIX = '''@triton.jit
def _contract_kernel(
    Out, A, B, C, rows_out, rows_a, rows_b, rows_c, coef, num_events, F,
    so_r, so_f, so_k, sa_r, sa_f, sa_k, sb_r, sb_f, sb_k, sc_r, sc_f, sc_k,
    OUT_CHANNEL: tl.constexpr, ATOMIC: tl.constexpr, ATOMIC_ORDER: tl.constexpr, EVENTS: tl.constexpr,
    BLOCK: tl.constexpr, PARTIAL: tl.constexpr,
):  # fmt: skip
    """Out[r_out, f, o] (+)= sum_events sum_n k A[r_a, f, ia] B[r_b, f, ib] C[r_c, f, ic]
    over the terms n of component o; without OUT_CHANNEL, summed over f too."""
    e0 = tl.program_id(0) * EVENTS
    e1 = tl.minimum(e0 + EVENTS, num_events)
    if PARTIAL:
        r_out = tl.program_id(0).to(tl.int64)
    else:
        r_out = row_index(rows_out, e0)
    if OUT_CHANNEL:
        f = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        f_blocks = 1
    else:
        f = tl.arange(0, BLOCK)
        f_blocks = tl.cdiv(F, BLOCK)
'''

_OUTPUT = """    acc = tl.zeros([BLOCK], dtype=Out.dtype.element_ty)
    for fb in range(f_blocks):
        ff = f + fb * BLOCK
        mask = ff < F
        for ev in range(e0, e1):
            a_base = A + row_index(rows_a, ev) * sa_r + ff * sa_f
            b_base = B + row_index(rows_b, ev) * sb_r + ff * sb_f
            c_base = C + row_index(rows_c, ev) * sc_r + ff * sc_f
{arithmetic}
            acc += value
    if OUT_CHANNEL:
        target = Out + r_out * so_r + f * so_f + {output} * so_k
        if ATOMIC:
            tl.atomic_add(target, acc, mask=f < F, sem=ATOMIC_ORDER)
        else:
            tl.store(target, acc, mask=f < F)
    else:
        target = Out + r_out * so_r + {output} * so_k
        if ATOMIC:
            tl.atomic_add(target, tl.sum(acc), sem=ATOMIC_ORDER)
        else:
            tl.store(target, tl.sum(acc))
"""

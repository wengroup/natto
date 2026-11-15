"""The Triton kernel of `natto.ops.fused.Contraction`.

One kernel evaluates dPhi/d(out) for any of the four slots. A program takes a
block of channels and one event, or, when every event writes the same row (the
weight gradient of an atom TP without a table), a block of events that it sums
before writing. For each output component it loops over the terms of that
component, reading the three other slots at the event's rows; slots without a
channel axis have a channel stride of zero. Rows that several events write (the
receivers and senders of a message, the rows of a weight table) are added with
atomics, others stored.
"""

import torch
import triton
import triton.language as tl

from natto.ops.fused import INDEX, SLOTS, Contraction, Rows, Slot, SlotName
from natto.ops.gpu import _selected_schedule, _use_harmonic


@triton.jit
def _contract_kernel(
    Out, A, B, C, rows_out, rows_a, rows_b, rows_c, idx_a, idx_b, idx_c, coef,
    start, permutation, offsets, num_comp, num_events, F,
    so_r, so_f, so_k, sa_r, sa_f, sa_k, sb_r, sb_f, sb_k, sc_r, sc_f, sc_k,
    OUT_CHANNEL: tl.constexpr, ATOMIC: tl.constexpr, EVENTS: tl.constexpr,
    BLOCK: tl.constexpr, GROUPED: tl.constexpr,
):  # fmt: skip
    """Out[r_out, f, o] (+)= sum_events sum_n k A[r_a, f, ia] B[r_b, f, ib] C[r_c, f, ic]
    over the terms n of component o; without OUT_CHANNEL, summed over f too."""
    if GROUPED:
        r_out = tl.program_id(0)
        e0 = tl.load(offsets + r_out)
        e1 = tl.load(offsets + r_out + 1)
    else:
        e0 = tl.program_id(0) * EVENTS
        e1 = tl.minimum(e0 + EVENTS, num_events)
        r_out = tl.load(rows_out + e0).to(tl.int64)
    if OUT_CHANNEL:
        f = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        f_blocks = 1
    else:
        f = tl.arange(0, BLOCK)
        f_blocks = tl.cdiv(F, BLOCK)
    for o in range(num_comp):
        lo = tl.load(start + o)
        hi = tl.load(start + o + 1)
        acc = tl.zeros([BLOCK], dtype=Out.dtype.element_ty)
        for fb in range(f_blocks):
            ff = f + fb * BLOCK
            mask = ff < F
            for position in range(e0, e1):
                ev = tl.load(permutation + position) if GROUPED else position
                a_base = A + tl.load(rows_a + ev).to(tl.int64) * sa_r + ff * sa_f
                b_base = B + tl.load(rows_b + ev).to(tl.int64) * sb_r + ff * sb_f
                c_base = C + tl.load(rows_c + ev).to(tl.int64) * sc_r + ff * sc_f
                for n in range(lo, hi):
                    ia = tl.load(idx_a + n)
                    ib = tl.load(idx_b + n)
                    ic = tl.load(idx_c + n)
                    va = tl.load(a_base + ia * sa_k, mask=mask, other=0.0)
                    vb = tl.load(b_base + ib * sb_k, mask=mask, other=0.0)
                    vc = tl.load(c_base + ic * sc_k, mask=mask, other=0.0)
                    acc += tl.load(coef + n) * va * vb * vc
        if hi > lo:
            if OUT_CHANNEL:
                target = Out + r_out * so_r + f * so_f + o * so_k
                if ATOMIC:
                    tl.atomic_add(target, acc, mask=f < F)
                else:
                    tl.store(target, acc, mask=f < F)
            else:
                target = Out + r_out * so_r + o * so_k
                if ATOMIC:
                    tl.atomic_add(target, tl.sum(acc))
                else:
                    tl.store(target, tl.sum(acc))


def contract(
    op: Contraction, out: SlotName, tensors: dict, *, schedule=None
) -> torch.Tensor:
    """Evaluate dPhi/d(out) with the selected GPU schedule.

    Args:
        op: Contraction metadata and coefficient table.
        out: Output slot, including derivative slots.
        tensors: Values of the other three slots.
        schedule: Optional validated TritonSchedule; otherwise use the explicit
            execution context or ordinary defaults.

    Returns:
        Tensor with the output slot shape and input precision.
    """
    table, slots = op.table, op.slots
    inputs = [s for s in SLOTS if s != out]
    like = tensors[inputs[0]]
    num_channels = max(t.shape[1] for s, t in tensors.items() if slots[s].channel)
    output_width = table.sizes[INDEX[out]]
    shape = op.output_shape(out, num_channels)
    if not op.num_events or not len(table) or 0 in shape:
        return like.new_zeros(shape)
    schedule = schedule or _selected_schedule("triton", op, out, tensors)
    result = like.new_zeros(shape)

    def row_map(slot: Slot) -> torch.Tensor:
        if slot.rows is Rows.IDENTITY:
            return torch.arange(op.num_events, device=like.device)
        if slot.rows is Rows.SINGLE:
            return torch.zeros(op.num_events, dtype=torch.long, device=like.device)

        return slot.rows.contiguous()

    rows = {s: row_map(slots[s]) for s in SLOTS}
    groups = op.harmonic_groups(out) if _use_harmonic(schedule, op) else None
    if groups is not None:
        _launch_harmonic(op, out, tensors, result, rows, groups, schedule)

        return result
    packed = getattr(table, f"indices_{INDEX[out]}")
    index = dict(zip(inputs, packed.unbind(0)))
    coef = table.exact(f"coef_{INDEX[out]}", like)
    start = getattr(table, f"start_{INDEX[out]}")

    # the mappings are as the caller declares them, never read back from the GPU:
    # rows that several events may write take atomics; when every event writes
    # one row, a program first sums a block of events
    out_rows = slots[out].rows
    block = schedule.shared_events if out_rows is Rows.SINGLE else 1
    channel_blocks = (
        triton.cdiv(num_channels, schedule.block_f) if slots[out].channel else 1
    )
    grouped = (
        schedule.algorithm == "receiver"
        and out == "g"
        and isinstance(out_rows, torch.Tensor)
    )
    permutation, offsets = rows[out], rows[out]  # unused in the direct kernel
    if grouped:
        permutation, offsets = _receiver_groups(op)
    programs = slots[out].num_rows if grouped else triton.cdiv(op.num_events, block)
    grid = (programs, channel_blocks)
    a, b, c = (tensors[s] for s in inputs)
    # One warp covers the 32-channel tile without idle warps.
    _contract_kernel[grid](
        result, a, b, c, rows[out], rows[inputs[0]], rows[inputs[1]], rows[inputs[2]],
        index[inputs[0]], index[inputs[1]], index[inputs[2]], coef, start,
        permutation, offsets, output_width, op.num_events, num_channels,
        *_strides(slots[out], result),
        *_strides(slots[inputs[0]], a), *_strides(slots[inputs[1]], b),
        *_strides(slots[inputs[2]], c),
        OUT_CHANNEL=slots[out].channel,
        ATOMIC=not grouped and out_rows is not Rows.IDENTITY, GROUPED=grouped,
        EVENTS=block, BLOCK=schedule.block_f, num_warps=schedule.num_warps,
    )  # fmt: skip

    return result


def _launch_harmonic(op, out, tensors, result, rows, groups, schedule):
    """Launch harmonic reuse with the same row and stride semantics as direct."""
    from natto.ops.triton.harmonic import contract_kernel

    inputs = [s for s in SLOTS if s != out]
    a, b, y = (tensors[s] for s in inputs)
    slots = op.slots
    block = schedule.shared_events if slots[out].rows is Rows.SINGLE else 1
    channels = result.shape[1]
    grid = (triton.cdiv(op.num_events, block), triton.cdiv(channels, schedule.block_f))
    contract_kernel[grid](
        result, a, b, y, rows[out], rows[inputs[0]], rows[inputs[1]], rows["y"],
        groups.pairs[0], groups.pairs[1], groups.harmonic_index,
        groups.exact("coef", a), groups.output_start, result.shape[2],
        op.num_events, channels, *_strides(slots[out], result),
        *_strides(slots[inputs[0]], a), *_strides(slots[inputs[1]], b),
        y.stride(0), y.stride(1), ATOMIC=slots[out].rows is not Rows.IDENTITY,
        EVENTS=block, BLOCK=schedule.block_f, GROUPS=groups.pairs.shape[1],
        TERMS=groups.max_terms, num_warps=schedule.num_warps
    )  # fmt: skip


def _strides(slot, tensor):
    if slot.channel:
        return tensor.stride(0), tensor.stride(1), tensor.stride(2)

    return tensor.stride(0), 0, tensor.stride(1)


def _receiver_groups(op):
    # Metadata belongs to this autograd graph, never a process-wide graph cache.
    # Preserve original event indices so edge inputs and their gradients retain
    # their original order. Reuse the same permutation in higher derivatives.
    groups = getattr(op, "_receiver_groups", None)
    if groups is None:
        rows = op.slots["g"].rows
        permutation = torch.argsort(rows, stable=True)
        boundaries = torch.arange(op.slots["g"].num_rows + 1, device=rows.device)
        offsets = torch.searchsorted(rows[permutation], boundaries)
        groups = permutation, offsets
        op._receiver_groups = groups

    return groups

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

from natto.ops.fused import INDEX, SLOTS, Contraction, Rows, SlotName
from natto.ops.gpu import (
    _receiver_groups,
    _receiver_order,
    _resolve_execution,
    _selected_schedule,
)


@triton.jit
def row_index(rows, event):
    if rows is None:
        return event.to(tl.int64)
    else:
        return tl.load(rows + event).to(tl.int64)


@triton.jit
def _component_offset(i, stride, sector_stride, WIDTH: tl.constexpr):
    if WIDTH:
        return (i // WIDTH) * sector_stride + (i % WIDTH) * stride
    return i * stride


@triton.jit
def _contract_kernel(
    Out, A, B, C, rows_out, rows_a, rows_b, rows_c, idx_a, idx_b, idx_c, coef,
    start, permutation, offsets, num_comp, num_events, F,
    so_r, so_f, so_k, sa_r, sa_f, sa_k, sb_r, sb_f, sb_k, sc_r, sc_f, sc_k,
    OUT_CHANNEL: tl.constexpr, ATOMIC: tl.constexpr, ATOMIC_ORDER: tl.constexpr, EVENTS: tl.constexpr,
    BLOCK: tl.constexpr, GROUPED: tl.constexpr, PARTIAL: tl.constexpr, SPLIT_OUTPUT: tl.constexpr,
    WA: tl.constexpr = 0, WB: tl.constexpr = 0, WC: tl.constexpr = 0, WO: tl.constexpr = 0,
    sector_a=0, sector_b=0, sector_c=0, sector_o=0,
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
    first = tl.program_id(2) if SPLIT_OUTPUT else 0
    stop = first + 1 if SPLIT_OUTPUT else num_comp
    for o in range(first, stop):
        lo = tl.load(start + o)
        hi = tl.load(start + o + 1)
        acc = tl.zeros([BLOCK], dtype=Out.dtype.element_ty)
        for fb in range(f_blocks):
            ff = f + fb * BLOCK
            mask = ff < F
            for position in range(e0, e1):
                ev = tl.load(permutation + position) if GROUPED else position
                a_base = A + row_index(rows_a, ev) * sa_r + ff * sa_f
                b_base = B + row_index(rows_b, ev) * sb_r + ff * sb_f
                c_base = C + row_index(rows_c, ev) * sc_r + ff * sc_f
                for n in range(lo, hi):
                    ia = tl.load(idx_a + n)
                    ib = tl.load(idx_b + n)
                    ic = tl.load(idx_c + n)
                    va = tl.load(
                        a_base + _component_offset(ia, sa_k, sector_a, WA),
                        mask=mask,
                        other=0.0,
                    )
                    vb = tl.load(
                        b_base + _component_offset(ib, sb_k, sector_b, WB),
                        mask=mask,
                        other=0.0,
                    )
                    vc = tl.load(
                        c_base + _component_offset(ic, sc_k, sector_c, WC),
                        mask=mask,
                        other=0.0,
                    )
                    acc += tl.load(coef + n) * va * vb * vc
        # Partial buffers are uninitialized: write unused components as zero too.
        if PARTIAL or hi > lo:
            if OUT_CHANNEL:
                target = (
                    Out
                    + r_out * so_r
                    + f * so_f
                    + _component_offset(o, so_k, sector_o, WO)
                )
                if ATOMIC:
                    tl.atomic_add(target, acc, mask=f < F, sem=ATOMIC_ORDER)
                else:
                    tl.store(target, acc, mask=f < F)
            else:
                target = Out + r_out * so_r + _component_offset(o, so_k, sector_o, WO)
                if ATOMIC:
                    tl.atomic_add(target, tl.sum(acc), sem=ATOMIC_ORDER)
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
    execution = _resolve_execution(schedule, op, out)
    two_stage = execution.two_stage
    # Keep neighboring channels together for atomic adds to atom features.
    indexed_feature = (
        out in ("g", "x")
        and slots[out].channel
        and isinstance(slots[out].rows, torch.Tensor)
    )
    if op.channel_contiguous_weight_grad or indexed_feature:
        rows, channels, components = shape
        result = like.new_zeros((rows, components, channels)).transpose(1, 2)
    elif two_stage or (
        execution.contraction == "generated"
        and slots[out].rows is Rows.IDENTITY
        and shape[0] == op.num_events
    ):
        # Generated direct stores cover even components with no terms.
        result = like.new_empty(shape)
    else:
        result = like.new_zeros(shape)

    # Implicit rows use the event number, with zero row stride for shared weights.
    rows = {
        s: slot.rows.contiguous() if isinstance(slot.rows, torch.Tensor) else None
        for s, slot in slots.items()
    }
    groups = execution.harmonic_groups
    if groups is not None:
        _launch_harmonic(op, out, tensors, result, rows, groups, schedule)

        return result
    # the mappings are as the caller declares them, never read back from the GPU:
    # rows that several events may write take atomics; when every event writes
    # one row, a program first sums a block of events
    out_rows = slots[out].rows
    block = schedule.shared_events if out_rows is Rows.SINGLE else 1
    channel_blocks = (
        triton.cdiv(num_channels, schedule.block_f) if slots[out].channel else 1
    )
    grouped = execution.receiver
    permutation, offsets = rows[out], rows[out]  # unused in the direct kernel
    if grouped:
        permutation, offsets = _receiver_groups(op)
    programs = slots[out].num_rows if grouped else triton.cdiv(op.num_events, block)
    split_output = (
        schedule.shared_output_partition == "component"
        and out == "w"
        and out_rows is Rows.SINGLE
        and slots[out].channel
    )
    grid = (programs, channel_blocks, output_width if split_output else 1)
    target = like.new_empty((programs, *shape[1:])) if two_stage else result
    a, b, c = (tensors[s] for s in inputs)
    if execution.contraction == "generated":
        from natto.ops.codegen import expressions
        from natto.ops.triton.generated import kernel

        plan = expressions(
            table.component_indices,
            "qabc".index(INDEX[out]),
            tuple("qabc".index(INDEX[s]) for s in inputs),
            output_width,
        )
        if execution.segmented:
            from natto.ops.triton.segmented import kernel as segmented_kernel

            order = _receiver_order(op)
            maps = [
                order if rows[s] is None else rows[s][order] for s in (out, *inputs)
            ]
            grid = (triton.cdiv(op.num_events, 8), channel_blocks, output_width)
            segmented_kernel(plan)[grid](
                result,
                maps[0],
                a,
                b,
                c,
                *maps[1:],
                table.exact("coef", like),
                op.num_events,
                num_channels,
                *result.stride(),
                *(stride for s in inputs for stride in _strides(slots[s], tensors[s])),
                8,
                schedule.block_f,
                schedule.atomic_order,
                num_warps=schedule.num_warps,
            )

            return result
        kernel(plan, split_output)[grid](
            target,
            a,
            b,
            c,
            rows[out],
            rows[inputs[0]],
            rows[inputs[1]],
            rows[inputs[2]],
            table.exact("coef", like),
            op.num_events,
            num_channels,
            *_strides(slots[out], target, partial=two_stage),
            *_strides(slots[inputs[0]], a),
            *_strides(slots[inputs[1]], b),
            *_strides(slots[inputs[2]], c),
            ATOMIC_ORDER=schedule.atomic_order,
            OUT_CHANNEL=slots[out].channel,
            ATOMIC=not two_stage and out_rows is not Rows.IDENTITY,
            PARTIAL=two_stage,
            EVENTS=block,
            BLOCK=schedule.block_f,
            num_warps=schedule.num_warps,
        )
    else:
        packed = getattr(table, f"indices_{INDEX[out]}")
        index = dict(zip(inputs, packed.unbind(0)))
        coef = table.exact(f"coef_{INDEX[out]}", like)
        start = getattr(table, f"start_{INDEX[out]}")
        _contract_kernel[grid](
            target, a, b, c, rows[out], rows[inputs[0]], rows[inputs[1]], rows[inputs[2]],
            index[inputs[0]], index[inputs[1]], index[inputs[2]], coef, start,
            permutation, offsets, output_width, op.num_events, num_channels,
            *_strides(slots[out], target, partial=two_stage),
            *_strides(slots[inputs[0]], a), *_strides(slots[inputs[1]], b),
            *_strides(slots[inputs[2]], c),
            ATOMIC_ORDER=schedule.atomic_order,
            OUT_CHANNEL=slots[out].channel,
            ATOMIC=not grouped and not two_stage and out_rows is not Rows.IDENTITY,
            GROUPED=grouped, PARTIAL=two_stage, SPLIT_OUTPUT=split_output,
            EVENTS=block, BLOCK=schedule.block_f, num_warps=schedule.num_warps,
        )  # fmt: skip
    if two_stage:
        torch.sum(target, dim=0, keepdim=True, out=result)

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
        0 if slots["y"].rows is Rows.SINGLE else y.stride(0), y.stride(1), ATOMIC=slots[out].rows is not Rows.IDENTITY,
        ATOMIC_ORDER=schedule.atomic_order,
        EVENTS=block, BLOCK=schedule.block_f, GROUPS=groups.pairs.shape[1],
        TERMS=groups.max_terms, num_warps=schedule.num_warps
    )  # fmt: skip


def _strides(slot, tensor, *, partial=False):
    # A two-stage reduction writes separate partial rows before summing.
    row = 0 if slot.rows is Rows.SINGLE and not partial else tensor.stride(0)
    if slot.channel:
        return row, tensor.stride(1), tensor.stride(2)

    return row, 0, tensor.stride(1)

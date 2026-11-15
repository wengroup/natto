"""TileLang execution of the fused contraction and its derivative contractions.

Event/channel tiles accumulate one output component in local fragments. Shared
output rows reduce events within the block before global accumulation; outputs
without a channel axis reduce channels within the block. No gathered feature or
message array is materialized. Row counts and input strides are runtime values;
transposed weights are read directly without packing.
"""

import tilelang
import tilelang.language as T
import torch

from natto.ops.fused import INDEX, SLOTS, Contraction, Rows, SlotName
from natto.ops.gpu import (
    _receiver_groups,
    _selected_schedule,
    _use_harmonic,
    _use_receiver,
)


def contract(
    op: Contraction, out: SlotName, tensors: dict, *, schedule=None
) -> torch.Tensor:
    """Evaluate a contraction with bounded event/channel fragments on CUDA.

    Args:
        op: Contraction metadata and exact coefficient table.
        out: Output slot, including derivative slots.
        tensors: Values of the other three slots.
        schedule: Optional validated TileLangSchedule; otherwise use the explicit
            execution context or ordinary defaults.

    Returns:
        Tensor with the output slot's shape and input precision.

    Raises:
        ValueError: For a dtype other than float32 or float64.
    """
    table, slots = op.table, op.slots
    inputs = [s for s in SLOTS if s != out]
    like = tensors[inputs[0]]
    if like.dtype not in (torch.float32, torch.float64):
        raise ValueError("TileLang contractions support float32 and float64")
    channels = max(t.shape[1] for s, t in tensors.items() if slots[s].channel)
    shape = op.output_shape(out, channels)
    if not op.num_events or not len(table) or 0 in shape:
        return like.new_zeros(shape)
    schedule = schedule or _selected_schedule("tilelang", op, out, tensors)
    result = like.new_zeros(shape)

    def rows(s):
        mapping = slots[s].rows
        if mapping is Rows.IDENTITY:
            return torch.arange(op.num_events, device=like.device)
        if mapping is Rows.SINGLE:
            return torch.zeros(op.num_events, device=like.device, dtype=torch.long)

        return mapping

    maps = torch.stack([rows(s) for s in [out, *inputs]])
    values = [
        (tensors[s] if slots[s].channel else tensors[s].unsqueeze(1)) for s in inputs
    ]
    target = result if slots[out].channel else result.unsqueeze(1)
    groups = op.harmonic_groups(out) if _use_harmonic(schedule, op) else None
    if groups is not None:
        _launch_harmonic(op, out, values, maps, target, groups, channels, schedule)

        return result
    if _use_receiver(schedule, op, out):
        _launch_receiver(op, out, values, maps, target, channels, schedule)

        return result
    indices = getattr(table, f"indices_{INDEX[out]}")
    coefficients = table.exact(f"coef_{INDEX[out]}", like)
    starts = getattr(table, f"start_{INDEX[out]}")
    shared = slots[out].rows is Rows.SINGLE
    kernel = _kernel(
        tuple(values[0].shape[1:]),
        tuple(values[1].shape[1:]),
        tuple(values[2].shape[1:]),
        tuple(target.shape[1:]),
        channels,
        len(table),
        str(like.dtype).removeprefix("torch."),
        shared,
        slots[out].rows is not Rows.IDENTITY,
        slots[out].channel,
        schedule.shared_events if shared else schedule.block_e,
        schedule.block_f,
        schedule.threads,
    )
    kernel(*values, maps, indices, coefficients, starts, target)

    return result


def _launch_harmonic(op, out, values, maps, target, groups, channels, schedule):
    """Launch harmonic tiles without preparing direct-only metadata."""
    from natto.ops.tilelang.harmonic import kernel as harmonic_kernel

    shared = op.slots[out].rows is Rows.SINGLE
    execute = harmonic_kernel(
        tuple(values[0].shape[1:]),
        tuple(values[1].shape[1:]),
        tuple(values[2].shape[1:]),
        tuple(target.shape[1:]),
        channels,
        groups.pairs.shape[1],
        groups.max_terms,
        1 << (groups.max_groups - 1).bit_length(),
        str(target.dtype).removeprefix("torch."),
        shared,
        op.slots[out].rows is not Rows.IDENTITY,
        schedule.shared_events if shared else schedule.block_e,
        schedule.block_f,
        schedule.threads,
    )
    execute(
        *values,
        maps,
        groups.pairs,
        groups.harmonic_index,
        groups.exact("coef", values[0]),
        groups.output_start,
        target,
    )


def _launch_receiver(op, out, values, maps, target, channels, schedule):
    """Reduce incoming event tiles within a receiver-owned block."""
    from natto.ops.tilelang.receiver import kernel

    permutation, offsets = _receiver_groups(op)
    execute = kernel(
        tuple(values[0].shape[1:]),
        tuple(values[1].shape[1:]),
        tuple(values[2].shape[1:]),
        tuple(target.shape[1:]),
        channels,
        len(op.table),
        str(target.dtype).removeprefix("torch."),
        op.slots[out].channel,
        schedule.block_e,
        schedule.block_f,
        schedule.threads,
    )
    execute(
        *values,
        maps,
        getattr(op.table, f"indices_{INDEX[out]}"),
        op.table.exact(f"coef_{INDEX[out]}", values[0]),
        getattr(op.table, f"start_{INDEX[out]}"),
        permutation,
        offsets,
        target,
    )


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def _kernel(
    a_dims,
    b_dims,
    c_dims,
    o_dims,
    channels,
    terms,
    dtype,
    shared,
    atomic,
    out_channel,
    block_e,
    block_f,
    threads,
):
    """Specialize only model dimensions and schedule, never graph sizes/strides."""
    events = T.dynamic("events")
    a_shape = (T.dynamic("a_rows"), *a_dims)
    b_shape = (T.dynamic("b_rows"), *b_dims)
    c_shape = (T.dynamic("c_rows"), *c_dims)
    o_shape = (T.dynamic("o_rows"), *o_dims)
    a_strides = tuple(T.dynamic(f"a_stride_{i}", "int64") for i in range(3))
    b_strides = tuple(T.dynamic(f"b_stride_{i}", "int64") for i in range(3))
    c_strides = tuple(T.dynamic(f"c_stride_{i}", "int64") for i in range(3))
    width = o_dims[1]

    @T.prim_func
    def main(
        A: T.StridedTensor(a_shape, a_strides, dtype),
        B: T.StridedTensor(b_shape, b_strides, dtype),
        C: T.StridedTensor(c_shape, c_strides, dtype),
        RowsMap: T.Tensor((4, events), "int64"),
        Index: T.Tensor((3, terms), "int64"),
        Coef: T.Tensor((terms,), dtype),
        Start: T.Tensor((width + 1,), "int64"),
        Out: T.Tensor(o_shape, dtype),
    ):
        with T.Kernel(
            T.ceildiv(events, block_e),
            T.ceildiv(channels, block_f),
            width,
            threads=threads,
        ) as (be, bf, o):
            acc = T.alloc_fragment((block_e, block_f), dtype)
            by_channel = T.alloc_fragment((block_f,), dtype)
            by_event = T.alloc_fragment((block_e,), dtype)
            total = T.alloc_fragment((1,), dtype)
            # Stage reduced fragments through shared memory so atomics have an
            # explicit physical writer, independent of fragment replication.
            reduced = T.alloc_shared((block_f,), dtype)
            reduced_events = T.alloc_shared((block_e,), dtype)
            scalar = T.alloc_shared((1,), dtype)
            tx = T.get_thread_binding()
            T.clear(acc)
            for n in T.serial(Start[o], Start[o + 1]):
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        acc[i, j] += (
                            Coef[n]
                            * A[RowsMap[1, e], f if a_shape[1] != 1 else 0, Index[0, n]]
                            * B[RowsMap[2, e], f if b_shape[1] != 1 else 0, Index[1, n]]
                            * C[RowsMap[3, e], f if c_shape[1] != 1 else 0, Index[2, n]]
                        )
            if shared:
                T.reduce_sum(acc, by_channel, dim=0)
                if out_channel:
                    T.copy(by_channel, reduced)
                    T.sync_threads()
                    if tx < block_f and bf * block_f + tx < channels:
                        T.atomic_add(Out[0, bf * block_f + tx, o], reduced[tx])
                else:
                    T.reduce_sum(by_channel, total, dim=0)
                    T.copy(total, scalar)
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_add(Out[0, 0, o], scalar[0])
            elif out_channel:
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        if atomic:
                            T.atomic_add(Out[RowsMap[0, e], f, o], acc[i, j])
                        else:
                            Out[RowsMap[0, e], f, o] = acc[i, j]
            else:
                T.reduce_sum(acc, by_event, dim=1)
                T.copy(by_event, reduced_events)
                T.sync_threads()
                if tx < block_e:
                    e = be * block_e + tx
                    if e < events:
                        T.atomic_add(Out[RowsMap[0, e], 0, o], reduced_events[tx])

    return main

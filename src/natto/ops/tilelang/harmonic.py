"""Harmonic-first edge contractions with shared per-tile intermediates."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(
    a_dims,
    b_dims,
    y_dims,
    o_dims,
    channels,
    groups,
    terms,
    max_groups,
    dtype,
    shared,
    atomic,
    block_e,
    block_f,
    threads,
    channel_contiguous=False,
):
    """Form a harmonic tile before evaluating its channel-dependent products."""
    events = T.dynamic("events")
    a_shape = (T.dynamic("a_rows"), *a_dims)
    b_shape = (T.dynamic("b_rows"), *b_dims)
    y_shape = (T.dynamic("y_rows"), *y_dims)
    o_shape = (T.dynamic("o_rows"), *o_dims)
    a_strides = tuple(T.dynamic(f"a_stride_{i}", "int64") for i in range(3))
    b_strides = tuple(T.dynamic(f"b_stride_{i}", "int64") for i in range(3))
    y_strides = tuple(T.dynamic(f"y_stride_{i}", "int64") for i in range(3))
    o_strides = (
        (o_dims[0] * o_dims[1], 1, o_dims[0])
        if channel_contiguous
        else (o_dims[0] * o_dims[1], o_dims[1], 1)
    )
    width = o_dims[1]

    @T.prim_func
    def main(
        A: T.StridedTensor(a_shape, a_strides, dtype),
        B: T.StridedTensor(b_shape, b_strides, dtype),
        Y: T.StridedTensor(y_shape, y_strides, dtype),
        RowsMap: T.Tensor((4, events), "int64"),
        Pair: T.Tensor((2, groups), "int64"),
        HarmonicIndex: T.Tensor((terms, groups), "int64"),
        Coef: T.Tensor((terms, groups), dtype),
        OutputStart: T.Tensor((width + 1,), "int64"),
        Out: T.StridedTensor(o_shape, o_strides, dtype),
    ):
        with T.Kernel(
            T.ceildiv(events, block_e),
            T.ceildiv(channels, block_f),
            width,
            threads=threads,
        ) as (be, bf, o):
            h = T.alloc_fragment((block_e, max_groups), dtype)
            shared_h = T.alloc_shared((block_e, max_groups), dtype)
            acc = T.alloc_fragment((block_e, block_f), dtype)
            by_channel = T.alloc_fragment((block_f,), dtype)
            reduced = T.alloc_shared((block_f,), dtype)
            tx = T.get_thread_binding()
            T.clear(h)
            for i, j in T.Parallel(block_e, max_groups):
                e = be * block_e + i
                g = OutputStart[o] + j
                if e < events and g < OutputStart[o + 1]:
                    for n in T.serial(terms):
                        if Coef[n, g] != 0:
                            h[i, j] += (
                                Coef[n, g] * Y[RowsMap[3, e], 0, HarmonicIndex[n, g]]
                            )
            T.copy(h, shared_h)
            T.sync_threads()
            T.clear(acc)
            for g in T.serial(OutputStart[o], OutputStart[o + 1]):
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        acc[i, j] += (
                            shared_h[i, g - OutputStart[o]]
                            * A[RowsMap[1, e], f if a_shape[1] != 1 else 0, Pair[0, g]]
                            * B[RowsMap[2, e], f if b_shape[1] != 1 else 0, Pair[1, g]]
                        )
            if shared:
                T.reduce_sum(acc, by_channel, dim=0)
                T.copy(by_channel, reduced)
                T.sync_threads()
                if tx < block_f and bf * block_f + tx < channels:
                    T.atomic_add(Out[0, bf * block_f + tx, o], reduced[tx])
            else:
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        if atomic:
                            T.atomic_add(Out[RowsMap[0, e], f, o], acc[i, j])
                        else:
                            Out[RowsMap[0, e], f, o] = acc[i, j]

    return main

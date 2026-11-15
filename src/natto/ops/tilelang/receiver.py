"""Receiver-owned TileLang accumulation for indexed message outputs.

Incoming events remain in their original input arrays. A permutation and offsets
identify each receiver's events, which are accumulated before writing the result.
"""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(
    a_dims,
    b_dims,
    c_dims,
    o_dims,
    channels,
    terms,
    dtype,
    out_channel,
    block_e,
    block_f,
    threads,
):
    """Compile a receiver reduction with dynamic graph sizes and input strides.

    Args:
        a_dims: First input's channel and component dimensions.
        b_dims: Second input's channel and component dimensions.
        c_dims: Third input's channel and component dimensions.
        o_dims: Output's channel and component dimensions.
        channels: Feature channels, including those reduced for scalar outputs.
        terms: Number of coupling terms.
        dtype: Tensor scalar dtype name.
        out_channel: Whether output retains the channel axis.
        block_e: Incoming events processed concurrently per tile.
        block_f: Channels per tile.
        threads: Physical threads per block, at least block_f.

    Returns:
        A compiled contraction accepting inputs, row maps, coupling metadata,
        the event permutation, receiver offsets and the output buffer.
    """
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
        Permutation: T.Tensor((events,), "int64"),
        Offsets: T.Tensor((o_shape[0] + 1,), "int64"),
        Out: T.Tensor(o_shape, dtype),
    ):
        with T.Kernel(
            o_shape[0], T.ceildiv(channels, block_f), width, threads=threads
        ) as (receiver, bf, o):
            acc = T.alloc_fragment((block_e, block_f), dtype)
            by_channel = T.alloc_fragment((block_f,), dtype)
            total = T.alloc_fragment((1,), dtype)
            reduced = T.alloc_shared((block_f,), dtype)
            scalar = T.alloc_shared((1,), dtype)
            tx = T.get_thread_binding()
            T.clear(acc)
            for group in T.serial(
                T.ceildiv(Offsets[receiver + 1] - Offsets[receiver], block_e)
            ):
                for n in T.serial(Start[o], Start[o + 1]):
                    for i, j in T.Parallel(block_e, block_f):
                        position = Offsets[receiver] + group * block_e + i
                        f = bf * block_f + j
                        if position < Offsets[receiver + 1] and f < channels:
                            e = Permutation[position]
                            acc[i, j] += (
                                Coef[n]
                                * A[
                                    RowsMap[1, e],
                                    f if a_shape[1] != 1 else 0,
                                    Index[0, n],
                                ]
                                * B[
                                    RowsMap[2, e],
                                    f if b_shape[1] != 1 else 0,
                                    Index[1, n],
                                ]
                                * C[
                                    RowsMap[3, e],
                                    f if c_shape[1] != 1 else 0,
                                    Index[2, n],
                                ]
                            )
            T.reduce_sum(acc, by_channel, dim=0)
            if out_channel:
                # Shared staging gives each reduced channel one physical writer.
                T.copy(by_channel, reduced)
                T.sync_threads()
                if tx < block_f and bf * block_f + tx < channels:
                    Out[receiver, bf * block_f + tx, o] = reduced[tx]
            else:
                T.reduce_sum(by_channel, total, dim=0)
                T.copy(total, scalar)
                T.sync_threads()
                if tx == 0:
                    # Multiple channel tiles contribute to a channel-free output.
                    T.atomic_add(Out[receiver, 0, o], scalar[0])

    return main

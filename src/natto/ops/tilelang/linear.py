"""Tiled sparse linear maps and channel-reduced matrix gradients."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(a_dims, b_dims, o_dims, channels, terms, out_channel, atomic):
    events = T.dynamic("events")
    a_shape = (T.dynamic("a_rows"), *a_dims)
    b_shape = (T.dynamic("b_rows"), *b_dims)
    o_shape = (T.dynamic("o_rows"), *o_dims)
    a_strides = tuple(T.dynamic(f"a_stride_{i}", "int64") for i in range(3))
    b_strides = tuple(T.dynamic(f"b_stride_{i}", "int64") for i in range(3))
    width = o_dims[1]
    block_f, block_o = 32, 4

    @T.prim_func
    def main(
        A: T.StridedTensor(a_shape, a_strides, "float32"),
        B: T.StridedTensor(b_shape, b_strides, "float32"),
        RowsMap: T.Tensor((3, events), "int64"),
        IA: T.Tensor((width, terms), "int64"),
        IB: T.Tensor((width, terms), "int64"),
        Out: T.Tensor(o_shape, "float32"),
    ):
        with T.Kernel(
            events,
            T.ceildiv(channels, block_f) if out_channel else 1,
            T.ceildiv(width, block_o),
            threads=128,
        ) as (e, bf, bo):
            products = T.alloc_fragment((block_f, block_o, terms), "float32")
            sums = T.alloc_fragment((block_f, block_o), "float32")
            if out_channel:
                shared = T.alloc_shared((block_f, block_o), "float32")
            else:
                reduced = T.alloc_fragment((block_o,), "float32")
                total = T.alloc_fragment((block_o,), "float32")
                shared_total = T.alloc_shared((block_o,), "float32")
                T.clear(total)
            tx = T.get_thread_binding()
            for fb in T.serial(1 if out_channel else T.ceildiv(channels, block_f)):
                for f, o, t in T.Parallel(block_f, block_o, terms):
                    col = bo * block_o + o
                    channel = (bf if out_channel else fb) * block_f + f
                    products[f, o, t] = 0.0
                    if col < width and channel < channels:
                        ia = IA[col, t]
                        ib = IB[col, t]
                        if ia >= 0 and ib >= 0:
                            products[f, o, t] = (
                                A[RowsMap[1, e], channel if a_dims[0] != 1 else 0, ia]
                                * B[RowsMap[2, e], channel if b_dims[0] != 1 else 0, ib]
                            )
                T.reduce_sum(products, sums, dim=2)
                if out_channel:
                    T.copy(sums, shared)
                    T.sync_threads()
                    f, o = tx // block_o, tx % block_o
                    if bf * block_f + f < channels and bo * block_o + o < width:
                        if atomic:
                            T.atomic_add(
                                Out[RowsMap[0, e], bf * block_f + f, bo * block_o + o],
                                shared[f, o],
                            )
                        else:
                            Out[RowsMap[0, e], bf * block_f + f, bo * block_o + o] = (
                                shared[f, o]
                            )
                else:
                    T.reduce_sum(sums, reduced, dim=0)
                    for o in T.Parallel(block_o):
                        total[o] += reduced[o]
            if not out_channel:
                T.copy(total, shared_total)
                T.sync_threads()
                if tx < block_o and bo * block_o + tx < width:
                    if atomic:
                        T.atomic_add(
                            Out[RowsMap[0, e], 0, bo * block_o + tx], shared_total[tx]
                        )
                    else:
                        Out[RowsMap[0, e], 0, bo * block_o + tx] = shared_total[tx]

    return main

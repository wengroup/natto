"""Shared-memory aligned features fused with output rotation."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(
    a_dims, b_dims, c_dims, o_dims, channels, latent, t1, t2, out_channel, atomic
):
    events = T.dynamic("events")
    a_shape, b_shape, c_shape = (
        (T.dynamic("a_rows"), *a_dims),
        (T.dynamic("b_rows"), *b_dims),
        (T.dynamic("c_rows"), *c_dims),
    )
    o_shape = (T.dynamic("o_rows"), *o_dims)
    a_strides = tuple(T.dynamic(f"a_stride_{i}", "int64") for i in range(3))
    b_strides = tuple(T.dynamic(f"b_stride_{i}", "int64") for i in range(3))
    c_strides = tuple(T.dynamic(f"c_stride_{i}", "int64") for i in range(3))
    width = o_dims[1]
    bf, bk, bo, threads = (
        16,
        1 << (latent - 1).bit_length(),
        1 << (width - 1).bit_length(),
        256,
    )

    @T.prim_func
    def frame_output(
        A: T.StridedTensor(a_shape, a_strides, "float32"),
        B: T.StridedTensor(b_shape, b_strides, "float32"),
        C: T.StridedTensor(c_shape, c_strides, "float32"),
        Maps: T.Tensor((4, events), "int64"),
        First: T.Tensor((2, latent, t1), "int64"),
        Second: T.Tensor((2, width, t2), "int64"),
        FC: T.Tensor((latent, t1), "float32"),
        SC: T.Tensor((width, t2), "float32"),
        Out: T.Tensor(o_shape, "float32"),
    ):
        with T.Kernel(
            events, T.ceildiv(channels, bf) if out_channel else 1, threads=threads
        ) as (e, fblock):
            first_products = T.alloc_fragment((bf, bk, t1), "float32")
            first_sum = T.alloc_fragment((bf, bk), "float32")
            shared_latent = T.alloc_shared((bf, bk), "float32")
            second_products = T.alloc_fragment((bf, bo, t2), "float32")
            second_sum = T.alloc_fragment((bf, bo), "float32")
            if out_channel:
                shared_output = T.alloc_shared((bf, bo), "float32")
            else:
                reduced = T.alloc_fragment((bo,), "float32")
                total = T.alloc_fragment((bo,), "float32")
                shared_total = T.alloc_shared((bo,), "float32")
                T.clear(total)
            tx = T.get_thread_binding()
            for block in T.serial(1 if out_channel else T.ceildiv(channels, bf)):
                for f, k, t in T.Parallel(bf, bk, t1):
                    channel = (fblock if out_channel else block) * bf + f
                    first_products[f, k, t] = 0.0
                    if k < latent and channel < channels:
                        a, b = First[0, k, t], First[1, k, t]
                        if a >= 0 and b >= 0:
                            first_products[f, k, t] = (
                                FC[k, t]
                                * A[Maps[1, e], channel if a_dims[0] != 1 else 0, a]
                                * B[Maps[2, e], channel if b_dims[0] != 1 else 0, b]
                            )
                T.reduce_sum(first_products, first_sum, dim=2)
                T.copy(first_sum, shared_latent)
                T.sync_threads()
                for f, o, t in T.Parallel(bf, bo, t2):
                    channel = (fblock if out_channel else block) * bf + f
                    second_products[f, o, t] = 0.0
                    if o < width and channel < channels:
                        k, c = Second[0, o, t], Second[1, o, t]
                        if k >= 0 and c >= 0:
                            second_products[f, o, t] = (
                                SC[o, t]
                                * shared_latent[f, k]
                                * C[Maps[3, e], channel if c_dims[0] != 1 else 0, c]
                            )
                T.reduce_sum(second_products, second_sum, dim=2)
                if out_channel:
                    T.copy(second_sum, shared_output)
                    T.sync_threads()
                    for i in T.serial(T.ceildiv(bf * bo, threads)):
                        flat = tx + i * threads
                        f, o = flat // bo, flat % bo
                        if f < bf and o < width and fblock * bf + f < channels:
                            if atomic:
                                T.atomic_add(
                                    Out[Maps[0, e], fblock * bf + f, o],
                                    shared_output[f, o],
                                )
                            else:
                                Out[Maps[0, e], fblock * bf + f, o] = shared_output[
                                    f, o
                                ]
                else:
                    T.reduce_sum(second_sum, reduced, dim=0)
                    for o in T.Parallel(bo):
                        total[o] += reduced[o]
                T.sync_threads()
            if not out_channel:
                T.copy(total, shared_total)
                T.sync_threads()
                for i in T.serial(T.ceildiv(bo, threads)):
                    o = tx + i * threads
                    if o < width:
                        if atomic:
                            T.atomic_add(Out[Maps[0, e], 0, o], shared_total[o])
                        else:
                            Out[Maps[0, e], 0, o] = shared_total[o]

    return frame_output

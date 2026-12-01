"""TileLang contraction on native two-sector atom features and their adjoints."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda", execution_backend="tvm_ffi")
def kernel(
    a_dims, b_dims, c_dims, out_dims, terms, weight_input, block_e, block_f, threads
):
    events = T.dynamic("events")
    # A negative index means the shared weight is the output of this contraction.
    shared = weight_input == -1
    sectors, channels, width = out_dims

    def strides(name):
        return tuple(T.dynamic(f"{name}{i}", "int64") for i in range(4))

    @T.prim_func
    def main(
        A: T.StridedTensor(
            (1 if weight_input == 0 else events, *a_dims), strides("sa"), "float32"
        ),
        B: T.StridedTensor(
            (1 if weight_input == 1 else events, *b_dims), strides("sb"), "float32"
        ),
        C: T.StridedTensor(
            (1 if weight_input == 2 else events, *c_dims), strides("sc"), "float32"
        ),
        indices: T.Tensor((3, terms), "int64"),
        coef: T.Tensor((terms,), "float32"),
        start: T.Tensor((sectors * width + 1,), "int64"),
        out: T.Tensor((1 if shared else events, *out_dims), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(events, block_e),
            T.ceildiv(channels, block_f),
            sectors * width,
            threads=threads,
        ) as (be, bf, o):
            acc = T.alloc_fragment((block_e, block_f), "float32")
            reduced = T.alloc_fragment((block_f,), "float32")
            scratch = T.alloc_shared((block_f,), "float32")
            T.clear(acc)
            for n in T.serial(start[o], start[o + 1]):
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        ia, ib, ic = indices[0, n], indices[1, n], indices[2, n]
                        acc[i, j] += (
                            coef[n]
                            * A[
                                0 if weight_input == 0 else e,
                                ia // a_dims[2],
                                f,
                                ia % a_dims[2],
                            ]
                            * B[
                                0 if weight_input == 1 else e,
                                ib // b_dims[2],
                                f,
                                ib % b_dims[2],
                            ]
                            * C[
                                0 if weight_input == 2 else e,
                                ic // c_dims[2],
                                f,
                                ic % c_dims[2],
                            ]
                        )
            if shared:
                T.reduce_sum(acc, reduced, dim=0)
                T.copy(reduced, scratch)
                T.sync_threads()
                tx = T.get_thread_binding()
                if tx < block_f and bf * block_f + tx < channels:
                    T.atomic_add(
                        out[0, o // width, bf * block_f + tx, o % width], scratch[tx]
                    )
            else:
                for i, j in T.Parallel(block_e, block_f):
                    e = be * block_e + i
                    f = bf * block_f + j
                    if e < events and f < channels:
                        out[e, o // width, f, o % width] = acc[i, j]

    return main

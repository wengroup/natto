"""Generated TileLang expressions with the ordinary fragment reduction layout."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from natto.ops.codegen import compile_source, emit


@lru_cache(maxsize=128)
def kernel(plan, group=1, *, segmented=False):
    from natto.ops.tilelang.kernels import _build_kernel

    blocks = [
        "@T.macro",
        "def arithmetic(A, B, C, RowsMap, Index, Coef, Start, acc, be, bf, o,",
        "               events, channels, block_e, block_f):",
    ]
    for output, groups in enumerate(plan):
        if not groups:
            continue

        def load(slot, component):
            name = "ABC"[slot]

            return f"{name}[RowsMap[{slot + 1}, e], f if {name}.shape[1] != 1 else 0, {component}]"

        lines = emit(groups, load, lambda n: f"Coef[{n}]")
        blocks.append(f"    if o == {output}:")
        blocks.extend(
            [
                "        for i, j in T.Parallel(block_e, block_f):",
                "            e = be * block_e + i",
                "            f = bf * block_f + j",
                "            if e < events and f < channels:",
            ]
        )
        blocks.extend("                " + line for line in lines)
        blocks.append("                acc[i, j] = value")
    if not any(plan):
        blocks.append("    T.evaluate(0)")
    # TileLang retains specialization arguments in its JIT cache. Scope each
    # compiler cache to the bounded generated factory, not the global direct JIT.
    execute = tilelang.jit(target="cuda", execution_backend="tvm_ffi")(_build_kernel)

    def factory(*args):
        return execute(*args, arithmetic=arithmetic, group=group, segmented=segmented)

    # The frontend can retain parsed macros independently. Source ownership is
    # therefore attached to our factory, which alone initiates specialization.
    arithmetic = compile_source(
        "\n".join(blocks) + "\n",
        dict(__name__=__name__, T=T),
        "arithmetic",
        owner=factory,
    )

    return factory

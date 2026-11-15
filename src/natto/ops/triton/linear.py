"""Batched sparse linear maps and their matrix gradients for edge rotations."""

import triton
import triton.language as tl


@triton.jit
def kernel(
    Out,
    A,
    B,
    RO,
    RA,
    RB,
    IA,
    IB,
    F: tl.constexpr,
    WIDTH: tl.constexpr,
    NT: tl.constexpr,
    sor,
    sof,
    sok,
    sar,
    saf,
    sak,
    sbr,
    sbf,
    sbk,
    CHANNEL: tl.constexpr,
    ATOMIC: tl.constexpr,
    BF: tl.constexpr,
    BO: tl.constexpr,
    BT: tl.constexpr,
):
    e = tl.program_id(0)
    tile = tl.program_id(2) if CHANNEL else tl.program_id(1)
    o = tile * BO + tl.arange(0, BO)
    t = tl.arange(0, BT)
    ia = tl.load(
        IA + o[:, None] * NT + t[None, :], (o[:, None] < WIDTH) & (t[None, :] < NT), -1
    )
    ib = tl.load(
        IB + o[:, None] * NT + t[None, :], (o[:, None] < WIDTH) & (t[None, :] < NT), -1
    )
    ra, rb, ro = tl.load(RA + e), tl.load(RB + e), tl.load(RO + e)
    f = tl.arange(0, BF)
    if CHANNEL:
        f += tl.program_id(1) * BF
        va = tl.load(
            A + ra * sar + f[:, None, None] * saf + ia[None, :, :] * sak,
            (f[:, None, None] < F) & (ia[None, :, :] >= 0),
            0.0,
        )
        vb = tl.load(
            B + rb * sbr + f[:, None, None] * sbf + ib[None, :, :] * sbk,
            (f[:, None, None] < F) & (ib[None, :, :] >= 0),
            0.0,
        )
        value = tl.sum(va * vb, 2)
        target = Out + ro * sor + f[:, None] * sof + o[None, :] * sok
        mask = (f[:, None] < F) & (o[None, :] < WIDTH)
        if ATOMIC:
            tl.atomic_add(target, value, mask)
        else:
            tl.store(target, value, mask)
    else:
        value = tl.zeros([BO], tl.float32)
        for fb in range(tl.cdiv(F, BF)):
            ff = f + fb * BF
            va = tl.load(
                A + ra * sar + ff[:, None, None] * saf + ia[None, :, :] * sak,
                (ff[:, None, None] < F) & (ia[None, :, :] >= 0),
                0.0,
            )
            vb = tl.load(
                B + rb * sbr + ff[:, None, None] * sbf + ib[None, :, :] * sbk,
                (ff[:, None, None] < F) & (ib[None, :, :] >= 0),
                0.0,
            )
            value += tl.sum(tl.sum(va * vb, 2), 0)
        target = Out + ro * sor + o * sok
        if ATOMIC:
            tl.atomic_add(target, value, o < WIDTH)
        else:
            tl.store(target, value, o < WIDTH)

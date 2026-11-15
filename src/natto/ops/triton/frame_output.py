"""Aligned features fused with output rotation inside one GPU program."""

import triton
import triton.language as tl


@triton.jit
def kernel(
    Out,
    A,
    B,
    C,
    RO,
    RA,
    RB,
    RC,
    First,
    Second,
    FC,
    SC,
    F: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    sor,
    sof,
    sok,
    sar,
    saf,
    sak,
    sbr,
    sbf,
    sbk,
    scr,
    scf,
    sck,
    CHANNEL: tl.constexpr,
    ATOMIC: tl.constexpr,
    BF: tl.constexpr,
    BK: tl.constexpr,
    BO: tl.constexpr,
):
    e = tl.program_id(0)
    ro, ra, rb, rc = (
        tl.load(RO + e).to(tl.int64),
        tl.load(RA + e).to(tl.int64),
        tl.load(RB + e).to(tl.int64),
        tl.load(RC + e).to(tl.int64),
    )
    k, t = tl.arange(0, BK), tl.arange(0, T1)
    ia = tl.load(First + k[:, None] * T1 + t[None, :], k[:, None] < K, -1)
    ib = tl.load(First + K * T1 + k[:, None] * T1 + t[None, :], k[:, None] < K, -1)
    fc = tl.load(FC + k[:, None] * T1 + t[None, :], k[:, None] < K, 0.0)
    o, s = tl.arange(0, BO), tl.arange(0, T2)
    ik = tl.load(Second + o[:, None] * T2 + s[None, :], o[:, None] < WIDTH, -1)
    ic = tl.load(
        Second + WIDTH * T2 + o[:, None] * T2 + s[None, :], o[:, None] < WIDTH, -1
    )
    sc = tl.load(SC + o[:, None] * T2 + s[None, :], o[:, None] < WIDTH, 0.0)
    f = tl.arange(0, BF)
    total = tl.zeros([BO], tl.float32)
    for fb in range(1 if CHANNEL else tl.cdiv(F, BF)):
        ff = f + (tl.program_id(1) if CHANNEL else fb) * BF
        a = tl.load(
            A + ra * sar + ff[:, None, None] * saf + ia[None, :, :] * sak,
            (ff[:, None, None] < F) & (ia[None, :, :] >= 0),
            0.0,
        )
        b = tl.load(
            B + rb * sbr + ff[:, None, None] * sbf + ib[None, :, :] * sbk,
            (ff[:, None, None] < F) & (ib[None, :, :] >= 0),
            0.0,
        )
        latent = tl.sum(a * b * fc[None, :, :], 2)
        gather = tl.broadcast_to(
            tl.maximum(ik.reshape(BO * T2), 0)[None, :], (BF, BO * T2)
        )
        u = tl.gather(latent, gather, axis=1).reshape(BF, BO, T2)
        c = tl.load(
            C + rc * scr + ff[:, None, None] * scf + ic[None, :, :] * sck,
            (ff[:, None, None] < F) & (ic[None, :, :] >= 0),
            0.0,
        )
        value = tl.sum(u * c * sc[None, :, :], 2)
        if CHANNEL:
            target = Out + ro * sor + ff[:, None] * sof + o[None, :] * sok
            mask = (ff[:, None] < F) & (o[None, :] < WIDTH)
            if ATOMIC:
                tl.atomic_add(target, value, mask)
            else:
                tl.store(target, value, mask)
        else:
            total += tl.sum(value, 0)
    if not CHANNEL:
        target = Out + ro * sor + o * sok
        if ATOMIC:
            tl.atomic_add(target, total, o < WIDTH)
        else:
            tl.store(target, total, o < WIDTH)

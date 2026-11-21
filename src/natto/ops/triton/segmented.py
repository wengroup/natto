"""Generated Triton contractions over receiver-sorted eight-edge tiles."""

from functools import lru_cache

import triton
import triton.language as tl

from natto.ops.codegen import compile_source, emit

PREFIX = """@triton.jit
def _seg(Out,rows,A,B,C,ra,rb,rc,coef,N,F,so0,so1,so2,sa0,sa1,sa2,sb0,sb1,sb2,sc0,sc1,sc2,E:tl.constexpr,BF:tl.constexpr,ORDER:tl.constexpr):
    start=tl.program_id(0).to(tl.int64)*E
    ev=start+tl.arange(0,E)
    f=tl.program_id(1).to(tl.int64)*BF+tl.arange(0,BF)
    ids=tl.load(rows+ev,ev<N,-1)
    mask=(ev[:,None]<N)&(f[None,:]<F)
    a=A+tl.load(ra+ev,ev<N,0).to(tl.int64)[:,None]*sa0+f[None,:]*sa1
    b=B+tl.load(rb+ev,ev<N,0).to(tl.int64)[:,None]*sb0+f[None,:]*sb1
    c=C+tl.load(rc+ev,ev<N,0).to(tl.int64)[:,None]*sc0+f[None,:]*sc1
    prior=tl.load(rows+start-1,start>0,-1)
    after=tl.load(rows+start+E,start+E<N,-1)
"""


@lru_cache(maxsize=64)
def kernel(plan):
    parts = [PREFIX]
    for o, groups in enumerate(plan):
        parts.append(f"    if tl.program_id(2)=={o}:\n")

        def load(slot, component):
            n = "abc"[slot]
            return f"tl.load({n}+{component}*s{n}2,mask,0.)"

        parts.extend(
            "        " + line + "\n"
            for line in emit(groups, load, lambda n: f"tl.load(coef+{n})")
        )
        parts.append(f"""        cursor=start
        while cursor<tl.minimum(start+E,N):
            row=tl.load(rows+cursor).to(tl.int64)
            hits=ids==row
            total=tl.sum(tl.where(hits[:,None],value,0.),0)
            target=Out+row*so0+f*so1+{o}*so2
            if row==prior or row==after:
                tl.atomic_add(target,total,f<F,sem=ORDER)
            else:
                tl.store(target,total,f<F)
            cursor+=tl.sum(hits.to(tl.int32),0)
""")
    return compile_source(
        "".join(parts), dict(__name__=__name__, triton=triton, tl=tl), "_seg"
    )

"""The GPU kernel of `natto.ops.fused`, in Triton.

``AVAILABLE`` says whether Triton could be imported; ``contract`` then evaluates a
`natto.ops.fused.Contraction` on CUDA tensors.
"""

try:
    import triton  # noqa: F401
except ImportError:
    AVAILABLE = False
else:
    AVAILABLE = True
    from natto.ops.triton.kernels import contract

__all__ = ["AVAILABLE", "contract"]

"""Optional TileLang CUDA execution for fused contractions."""

try:
    import tilelang  # noqa: F401
except ImportError:
    AVAILABLE = False
else:
    AVAILABLE = True
    from natto.ops.tilelang.kernels import contract

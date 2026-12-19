"""coda：成分数据分析最小实现。"""
from .core import (
    aitchison_distance, alr, alr_inv, clr, clr_inv, closure, ilr, ilr_inv,
    multiplicative_replacement, variation_matrix,
)

__all__ = [
    "closure", "clr", "clr_inv", "alr", "alr_inv", "ilr", "ilr_inv",
    "multiplicative_replacement", "aitchison_distance", "variation_matrix",
]
__version__ = "0.1.0"

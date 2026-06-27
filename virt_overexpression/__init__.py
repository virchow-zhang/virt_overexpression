"""
virt_overexpression — CUDA-native single-cell virtual gene overexpression.

Models 2-fold (configurable) gene overexpression within the scTenifold
framework by amplifying positive incoming regulatory edges of the target
gene in the consensus WT tensor. Reuses virt_knock's GPU-accelerated
PC network construction, manifold alignment, and differential regulation.

Pipeline:
    1. QC filtering (reuses virt_knock)
    2. PC network construction (CUDA-accelerated randomized SVD)
    3. Tensor decomposition (bootstrap mean)
    4. Virtual overexpression (amplify target gene's positive edges × oe_fold)
    5. Manifold alignment (GPU Laplacian eigenmaps)
    6. Differential regulation (chi-square + FDR)
    7. Enrichment analysis (GSEA + ORA, optional)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .core import (
    virtual_overexpression,
    scTenifoldOECUDA,
)
from .enrichment import (
    run_enrichment_all,
    run_gsea_prerank,
    run_ora_enrichr,
    resolve_enrichr_libraries,
    SPECIES_PRESETS,
)

__version__ = "0.1.0"
__all__ = [
    "virtual_overexpression",
    "scTenifoldOECUDA",
    "run_enrichment_all",
    "run_gsea_prerank",
    "run_ora_enrichr",
    "resolve_enrichr_libraries",
    "SPECIES_PRESETS",
]

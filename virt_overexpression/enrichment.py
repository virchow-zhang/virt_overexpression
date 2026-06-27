"""
Enrichment analysis for virtual overexpression results.

Re-exports all enrichment functions from virt_knock.enrichment so that
virt_overexpression users have a single consistent import path.
"""
import sys
import warnings

from virt_knock.enrichment import (
    SPECIES_PRESETS,
    DEFAULT_GSEA_LIBRARIES,
    DEFAULT_ORA_LIBRARIES,
    resolve_enrichr_libraries,
    run_enrichment_all,
    run_gsea_prerank,
    run_ora_enrichr,
)

__all__ = [
    "SPECIES_PRESETS",
    "DEFAULT_GSEA_LIBRARIES",
    "DEFAULT_ORA_LIBRARIES",
    "resolve_enrichr_libraries",
    "run_enrichment_all",
    "run_gsea_prerank",
    "run_ora_enrichr",
]

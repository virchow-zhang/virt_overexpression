"""OE enrichment with explicit FDR selection and error reporting."""
from pathlib import Path

from virt_knock.enrichment import (
    DEFAULT_GSEA_LIBRARIES, DEFAULT_ORA_LIBRARIES, SPECIES_PRESETS,
    resolve_enrichr_libraries, run_gsea_prerank, run_ora_enrichr,
)


def run_enrichment_all(dreg_df, out_dir, ora_p_cutoff=.05, gsea_libraries=None,
                       ora_libraries=None, species=None, verbose=True):
    """Require the requested adjusted cutoff, even when fewer than three pass."""
    if species is not None and species not in SPECIES_PRESETS:
        raise ValueError(f"Unknown species: {species}")
    if not 0 <= ora_p_cutoff <= 1:
        raise ValueError("ora_p_cutoff must be in [0, 1]")
    gsea, ora = resolve_enrichr_libraries(species, gsea_libraries, ora_libraries)
    result = {"gsea": {}, "ora": {}}
    if dreg_df["Z"].nunique() < 2:
        return result
    genes = dreg_df.loc[dreg_df["adjusted_p-value"] < ora_p_cutoff, "Gene"].dropna().unique()
    if gsea:
        result["gsea"] = run_gsea_prerank(
            dreg_df, str(Path(out_dir) / "gsea"), libraries=gsea, verbose=verbose)
    if len(genes) >= 3 and ora:
        result["ora"] = run_ora_enrichr(
            genes.tolist(), str(Path(out_dir) / "ora"), libraries=ora, verbose=verbose)
    missing = set(gsea) - set(result["gsea"])
    if len(genes) >= 3:
        missing.update(set(ora) - set(result["ora"]))
    if missing:
        raise RuntimeError(f"Missing enrichment results for {sorted(missing)}")
    return result

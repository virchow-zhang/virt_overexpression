# virt_overexpression — CUDA-Native Single-Cell Virtual Gene Overexpression

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**GPU-accelerated virtual gene overexpression** — the OE companion to [virt_knock](https://github.com/virchow-zhang/virt_knock).

Built on the scTenifold framework, `virt_overexpression` simulates **quantitative gene overexpression** (default 2-fold) by amplifying the positive incoming regulatory edges of the target gene in the consensus gene regulatory network (GRN). Reuses `virt_knock`'s CUDA-accelerated pipeline for ~5–7× faster PC network construction compared to CPU.

> **Pair with `virt_knock` for full KO + OE dual-mode analysis**:
> - `virt_knock` → simulate gene knockout (zero out regulatory edges)
> - `virt_overexpression` → simulate gene overexpression (amplify regulatory edges)

---

## How It Works

```
Expression matrix          PC networks (bootstrap)        Manifold alignment          Differential regulation       Enrichment analysis
(genes × cells)    ──►     (GPU randomized SVD)    ──►    (GPU Laplacian eigh)  ──►   (chi-square + FDR)    ──►   (GSEA + ORA)
        │                          │                              │                          │                        │
        ▼                          ▼                              ▼                          ▼                        ▼
   QC filtering            Tensor decomposition            WT vs OE embedding         Ranked gene list          GO / KEGG / Reactome
                          (bootstrap mean)                distance per gene         (p-value sorted)         pathway enrichment
```

### Overexpression Strategy

The algorithm follows a **three-level fallback strategy** (matching the R `scTenifoldOverexpression` implementation):

| Level | Condition | Operation |
|-------|-----------|-----------|
| **1** | Target gene's **row** (incoming edges) has positive values | Amplify positive edges × `oe_fold` |
| **2** | Row has no positive edges, but **column** (outgoing edges) does | Use column as target, amplify × `oe_fold` |
| **3** | Neither row nor column has positive edges | Spearman correlation-based edge imputation from expression data |

This ensures robust results even for genes with sparse network connectivity.

---

## Installation

```bash
# Requires virt_knock (installed automatically as dependency)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# Install virt_overexpression
pip install "virt_overexpression[enrich] @ git+https://github.com/virchow-zhang/virt_overexpression.git"
```

Or from source:

```bash
git clone https://github.com/virchow-zhang/virt_overexpression.git
cd virt_overexpression
pip install -e ".[enrich]"
```

---

## Quick Start

### CLI

```bash
# Basic overexpression (2-fold, default)
virt_overexpression -i expression.tsv -g ETS1

# Custom fold factor
virt_overexpression -i expression.tsv -g ETS1 --oe-fold 1.5

# Use all cells with multi-network averaging (recommended)
virt_overexpression -i expression.tsv -g ETS1 --no-bootstrap -n 10

# Overexpress with enrichment analysis (GSEA + ORA)
virt_overexpression -i expression.tsv -g ETS1 --no-bootstrap -n 10 --enrich

# Mouse-specific enrichment
virt_overexpression -i expression.tsv -g Ets1 --no-bootstrap -n 10 --enrich --species mouse

# Multiple genes
virt_overexpression -i expression.tsv -g ETS1,FOXP3 -n 10 -c 500

# Custom output
virt_overexpression -i expression.tsv -g ETS1 -o ./results
```

### Python API

```python
import pandas as pd
from virt_overexpression import scTenifoldOECUDA

# Load expression matrix (genes × cells)
data = pd.read_csv("expression.tsv", sep="\t", index_col=0)

# Run virtual overexpression (2-fold)
sc = scTenifoldOECUDA(
    data=data,
    oe_genes=["Ets1"],
    oe_fold=2.0,
    n_nets=10,
    n_samp_cells=500,
    n_comp=3,
    q=0.95,
)
result = sc.run()

# Top differentially regulated genes
print(result.head(20))

# Save results
result.to_csv("overexpression_results.csv")
```

### Low-level API

```python
from virt_overexpression import virtual_overexpression
from virt_knock.core import (
    run_qc, build_pc_networks, tensor_decompose_mean,
    strict_direction, manifold_alignment, differential_regulation,
)

# 1. QC
qc_data = run_qc(data, min_lib_size=1000)

# 2. Build PC networks (GPU)
networks = build_pc_networks(qc_data, n_nets=10, n_samp_cells=500)

# 3. Tensor decomposition
wt_tensor = tensor_decompose_mean(networks, qc_data.index)

# 4. Overexpression (custom fold)
oe_tensor = virtual_overexpression(
    wt_tensor, ["Ets1"], oe_fold=2.0, expression_data=qc_data
)

# 5. Manifold alignment (GPU)
ma = manifold_alignment(wt_tensor, oe_tensor, d=2)

# 6. Differential regulation
result = differential_regulation(ma, ko_genes=["Ets1"])
```

---

## Enrichment Analysis

```python
from virt_overexpression import run_enrichment_all

# Human (default)
run_enrichment_all(dreg_df=result, out_dir="./enrichment")

# Mouse
run_enrichment_all(dreg_df=result, out_dir="./enrichment_mouse", species="mouse")

# Custom libraries
run_enrichment_all(
    dreg_df=result,
    out_dir="./enrichment_custom",
    gsea_libraries=["KEGG_2021_Human", "Reactome_2022"],
    ora_libraries=["KEGG_2021_Human"],
)
```

Run GSEA prerank on all genes ranked by Z-score and/or ORA on significantly regulated genes — identical interface to virt_knock.

---

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--input` | *(required)* | Expression matrix (tsv/csv, genes × cells) |
| `-g`, `--genes` | *(required)* | Gene name(s) to overexpress (comma-separated) |
| `--oe-fold` | `2.0` | Overexpression fold factor |
| `-o`, `--output` | `./output` | Base output directory |
| `--no-timestamp` | `false` | Disable timestamped subdirectory |
| `--enrich` | `false` | Run enrichment analysis (GSEA + ORA) |
| `--species` | `human` | Species for enrichment (`human` or `mouse`) |
| `-n`, `--n-nets` | `10` | Number of bootstrap networks |
| `-c`, `--n-cells` | `500` | Cells per subsample |
| `--all-cells` | `false` | Use all cells |
| `--no-bootstrap` | `false` | No cell subsampling |
| `--n-comp` | `3` | PC components per gene regression |
| `--q` | `0.95` | Edge pruning quantile |
| `--ma-dim` | `2` | Manifold alignment dimension |
| `--seed` | `42` | Random seed |

---

## Output Structure

```
output/Ets1_n10_20260607_120000/
├── overexpression_Ets1_d_regulation.csv     # 7 columns: Gene, Distance, Z, FC, p-value, adjusted_p-value
└── enrichment/                              # Only with --enrich
    ├── gsea/
    │   ├── gsea_GO_Biological_Process_2023/
    │   ├── gsea_KEGG_2021_Human/
    │   └── gsea_Reactome_2022/
    └── ora/
        ├── ora_GO_Biological_Process_2023/
        ├── ora_KEGG_2021_Human/
        └── ora_Reactome_2022/
```

---

## Input Format

Tab-separated expression matrix:

```
Gene    Cell_1  Cell_2  ...  Cell_N
Xkr4    0.0     0.0     ...  1.2
Ets1    3.5     2.1     ...  0.0
...     ...     ...     ...  ...
```

- First column: gene names (unique)
- First row: cell barcodes
- Values: raw or normalised expression counts

---

## Batch Pipeline

The `examples/batch_oe.py` script runs overexpression on all genes in a list, reusing the shared WT tensor:

```bash
# Full analysis with enrichment
python examples/batch_oe.py \
    --matrix expression.csv.gz \
    --gene-list oe_genes.txt \
    --output ./output_batch

# GPU-only mode (skip enrichment)
python examples/batch_oe.py \
    --matrix expression.csv.gz \
    --gene-list oe_genes.txt \
    --output ./output_batch \
    --no-enrich

# Custom fold factor
python examples/batch_oe.py \
    --matrix expression.csv.gz \
    --gene-list oe_genes.txt \
    --output ./output_batch \
    --oe-fold 1.5
```

Resume-friendly — re-running skips genes whose results already exist.

---

## Dependencies

- [virt_knock](https://github.com/virchow-zhang/virt_knock) — GPU-accelerated scTenifoldKnk pipeline (automatically installed)
- PyTorch 2.0+ with CUDA
- numpy, pandas, scipy, tqdm
- gseapy (optional, for enrichment analysis)

---

## Citation

If you use `virt_overexpression`, please cite:

- **Method**: Osorio, D. et al. (2022). *scTenifoldKnk: An efficient virtual knockout tool for gene function predictions via single-cell gene regulatory network perturbation.* Patterns, 3(3), 100434. [DOI: 10.1016/j.patter.2022.100434](https://doi.org/10.1016/j.patter.2022.100434)
- **GPU acceleration**: [virt_knock](https://github.com/virchow-zhang/virt_knock) — CUDA-native implementation of scTenifoldKnk
- **Software**: `virt_overexpression` (this repository)

---

## License

MIT — see [LICENSE](LICENSE) for details.

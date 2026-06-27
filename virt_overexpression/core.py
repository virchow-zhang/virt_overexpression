"""
Core algorithm: virtual overexpression pipeline with CUDA acceleration.

Models gene overexpression by amplifying the positive incoming regulatory
edges of the target gene in the consensus WT tensor.  This implements the
three-level strategy from the R scTenifoldOverexpression workflow:

    Level 1 — Amplify positive edges in the target gene's row (incoming).
    Level 2 — Fall back to the target gene's column (outgoing).
    Level 3 — Correlation-based edge imputation from expression data.

Reference
---------
Osorio, D. et al. (2022). scTenifoldKnk: An efficient virtual knockout tool
for gene function predictions via single-cell gene regulatory network
perturbation. Patterns, 3(3), 100434.
"""

import time
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from scipy import stats

# Reuse virt_knock's GPU-accelerated pipeline steps
from virt_knock.core import (
    run_qc,
    build_pc_networks,
    tensor_decompose_mean,
    strict_direction,
    manifold_alignment,
    differential_regulation,
    cal_fdr,
    _tlog,
    DEVICE,
    DTYPE,
    N_COMP,
    Q_THRESH,
    STRICT_LAMBDA,
    MA_DIM,
    DEFAULT_RANDOM_SEED,
)

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

warnings.filterwarnings("ignore")

# ─── Overexpression ──────────────────────────────────────────────────────────

OE_FOLD = 2.0
OE_MAX_CORR_GENES = 50
OE_CORR_BASE_QUANTILE = 0.75
OE_MIN_EDGE_WEIGHT = 0.1


def _corr_fallback(
    gene: str,
    expression_data: pd.DataFrame,
    wt_tensor: pd.DataFrame,
    base_quantile: float = OE_CORR_BASE_QUANTILE,
    max_genes: int = OE_MAX_CORR_GENES,
    min_edge: float = OE_MIN_EDGE_WEIGHT,
) -> np.ndarray:
    """Level 3 fallback: impute positive edges via Spearman correlation.

    Computes Spearman correlation between the target gene's expression
    and all other genes, then assigns edge weights proportional to the
    top correlated genes using the global positive-edge quantile as a
    baseline.
    """
    expr_log = np.log1p(expression_data.values.astype(np.float64))
    target_idx = expression_data.index.get_loc(gene)
    target_expr = expr_log[target_idx, :]

    corrs = np.full(expr_log.shape[0], np.nan)
    for i in range(expr_log.shape[0]):
        corrs[i] = stats.spearmanr(expr_log[i, :], target_expr)[0]
    corrs[target_idx] = np.nan

    abs_corrs = np.abs(corrs)
    candidate_order = np.argsort(abs_corrs)[::-1]
    candidate_order = candidate_order[np.isfinite(abs_corrs[candidate_order])]
    top_candidates = candidate_order[:max_genes]

    global_pos = wt_tensor.values[np.isfinite(wt_tensor.values) & (wt_tensor.values > 0)]
    base_weight = (
        np.quantile(global_pos, base_quantile)
        if len(global_pos) > 0
        else 1.0
    )
    if not np.isfinite(base_weight) or base_weight <= 0:
        base_weight = 1.0

    top_corrs = abs_corrs[top_candidates]
    corr_max = top_corrs.max()
    if corr_max <= 0:
        corr_max = 1.0

    result = np.zeros(len(expression_data.index), dtype=np.float64)
    for rank, idx in enumerate(top_candidates):
        scaled = top_corrs[rank] / corr_max
        result[idx] = base_weight * max(scaled, min_edge)

    return result


def virtual_overexpression(
    wt_tensor: pd.DataFrame,
    oe_genes: List[str],
    oe_fold: float = OE_FOLD,
    expression_data: Optional[pd.DataFrame] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Simulate virtual overexpression by amplifying regulatory edges.

    Strategy (mirrors the R scTenifoldOverexpression implementation):

        1. For each OE gene, inspect its **row** in the WT tensor
           (incoming regulatory edges from all other genes).
        2. If positive edges exist → multiply them by ``oe_fold``.
        3. If the row has no positive edges, fall back to the **column**
           (outgoing edges) and use those as the target.
        4. If neither row nor column has positive edges, impute edges
           via Spearman correlation from ``expression_data`` (if provided).

    Parameters
    ----------
    wt_tensor : pd.DataFrame
        Consensus WT adjacency matrix (genes × genes).  ``wt_tensor[i,j]``
        represents the influence of gene *j* on gene *i* after strict
        direction and transposition (i.e. row = incoming regulation).
    oe_genes : list of str
        Gene name(s) to overexpress.
    oe_fold : float
        Overexpression fold factor (default: 2.0).  Positive edges of the
        target gene are multiplied by this value.
    expression_data : pd.DataFrame, optional
        Genes × cells expression matrix (post-QC).  Only needed for the
        correlation-based Level 3 fallback.
    verbose : bool
        Print progress messages.

    Returns
    -------
    pd.DataFrame
        Overexpressed tensor with same index/columns as *wt_tensor*.
    """
    oe = wt_tensor.copy()
    n_genes = len(oe.index)

    for g in oe_genes:
        if g not in oe.index:
            if verbose:
                print(f"  [OE] Warning: '{g}' not found in WT tensor, skipping")
            continue

        row = oe.loc[g, :].values.copy()
        pos_mask = (row > 0) & np.isfinite(row)

        # Level 1: amplify positive incoming edges in the row
        if pos_mask.any():
            row[pos_mask] *= oe_fold
            if verbose:
                n_pos = pos_mask.sum()
                print(f"  [OE] {g}: {n_pos}/{n_genes} positive incoming edges ×{oe_fold}")

        # Level 2: fall back to the column (outgoing edges)
        else:
            col = oe[g].values.copy()
            pos_mask_col = (col > 0) & np.isfinite(col)
            if pos_mask_col.any():
                col[pos_mask_col] *= oe_fold
                row = col
                if verbose:
                    n_pos = pos_mask_col.sum()
                    print(f"  [OE] {g}: no positive incoming, "
                          f"using {n_pos} outgoing edges ×{oe_fold}")
            # Level 3: correlation-based imputation
            elif expression_data is not None and g in expression_data.index:
                if verbose:
                    print(f"  [OE] {g}: no positive edges found, "
                          f"falling back to correlation imputation")
                row = _corr_fallback(g, expression_data, wt_tensor)
                # Apply fold to imputed edges
                pos_mask = (row > 0) & np.isfinite(row)
                if pos_mask.any():
                    row[pos_mask] *= oe_fold
            else:
                if verbose:
                    print(f"  [OE] {g}: no positive edges found, leaving unchanged")

        oe.loc[g, :] = row

    np.fill_diagonal(oe.values, 0)
    return oe


# ─── High-level API ──────────────────────────────────────────────────────────

class scTenifoldOECUDA:
    """Virtual overexpression workflow (CUDA-accelerated).

    Reuses virt_knock's GPU pipeline for QC, PC-network construction,
    tensor decomposition, manifold alignment, and differential regulation.
    The only substitution is Step 4: ``virtual_knockout`` → ``virtual_overexpression``.

    Parameters
    ----------
    data : pd.DataFrame
        genes × cells expression matrix.
    oe_genes : str or list of str
        Gene name(s) to overexpress.
    oe_fold : float
        Overexpression fold factor (default: 2.0).
    n_nets : int
        Number of bootstrap PC networks.
    n_samp_cells : int or None
        Cells per subsample (None = all cells).
    n_comp : int
        PC components per gene regression.
    q : float
        Quantile threshold for edge pruning.
    strict_lambda : float
        Direction pruning strength (0 = off).
    ma_dim : int
        Manifold alignment dimension.
    random_state : int
        Seed for reproducibility.
    qc_kws : dict, optional
        Keyword arguments forwarded to :func:`run_qc`.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        oe_genes: List[str],
        oe_fold: float = OE_FOLD,
        n_nets: int = 10,
        n_samp_cells: Optional[int] = 500,
        n_comp: int = N_COMP,
        q: float = Q_THRESH,
        strict_lambda: float = STRICT_LAMBDA,
        ma_dim: int = MA_DIM,
        random_state: int = DEFAULT_RANDOM_SEED,
        qc_kws: Optional[dict] = None,
    ):
        self.data = data
        self.oe_genes = oe_genes if isinstance(oe_genes, list) else [oe_genes]
        self.oe_fold = oe_fold
        self.n_nets = n_nets
        self.n_samp_cells = n_samp_cells
        self.n_comp = n_comp
        self.q = q
        self.strict_lambda = strict_lambda
        self.ma_dim = ma_dim
        self.random_state = random_state
        self.qc_kws = qc_kws or {}

        # Intermediate results
        self.qc_data: Optional[pd.DataFrame] = None
        self.networks: Optional[List[np.ndarray]] = None
        self.wt_tensor: Optional[pd.DataFrame] = None
        self.oe_tensor: Optional[pd.DataFrame] = None
        self.ma_result: Optional[pd.DataFrame] = None
        self.d_reg: Optional[pd.DataFrame] = None

    def run(self) -> pd.DataFrame:
        """Execute the full pipeline and return differential regulation table."""
        t_total = time.perf_counter()

        # 1. QC
        _tlog("Step 1/6: Quality Control")
        t0 = time.perf_counter()
        self.qc_data = run_qc(self.data, **self.qc_kws)
        _tlog(f"  → {self.qc_data.shape[0]} genes × {self.qc_data.shape[1]} cells "
              f"({time.perf_counter()-t0:.1f}s)")

        missing = [g for g in self.oe_genes if g not in self.qc_data.index]
        if missing:
            raise ValueError(f"OE genes not found after QC: {missing}")

        # 2. PC networks
        _tlog("Step 2/6: PC Network Construction (CUDA)")
        t0 = time.perf_counter()
        self.networks = build_pc_networks(
            self.qc_data,
            n_nets=self.n_nets,
            n_samp_cells=self.n_samp_cells,
            n_comp=self.n_comp,
            q=self.q,
            random_state=self.random_state,
        )
        _tlog(f"  → {len(self.networks)} networks ({time.perf_counter()-t0:.1f}s)")

        # 3. Tensor decomposition
        _tlog("Step 3/6: Tensor Decomposition")
        t0 = time.perf_counter()
        self.wt_tensor = tensor_decompose_mean(
            self.networks, self.qc_data.index.to_numpy()
        )
        del self.networks
        _tlog(f"  → WT tensor {self.wt_tensor.shape} ({time.perf_counter()-t0:.1f}s)")

        wt_arr = strict_direction(self.wt_tensor.values, self.strict_lambda).T.copy()
        np.fill_diagonal(wt_arr, 0)
        self.wt_tensor = pd.DataFrame(
            wt_arr, index=self.wt_tensor.index, columns=self.wt_tensor.columns
        )

        # 4. Overexpression
        _tlog(f"Step 4/6: Virtual Overexpression of {self.oe_genes} (×{self.oe_fold})")
        t0 = time.perf_counter()
        self.oe_tensor = virtual_overexpression(
            self.wt_tensor,
            self.oe_genes,
            oe_fold=self.oe_fold,
            expression_data=self.qc_data,
        )
        _tlog(f"  → OE tensor {self.oe_tensor.shape} ({time.perf_counter()-t0:.1f}s)")

        # 5. Manifold alignment
        _tlog("Step 5/6: Manifold Alignment (GPU)")
        t0 = time.perf_counter()
        self.ma_result = manifold_alignment(
            self.wt_tensor, self.oe_tensor, d=self.ma_dim
        )
        _tlog(f"  → {self.ma_result.shape} ({time.perf_counter()-t0:.1f}s)")

        # 6. Differential regulation
        _tlog("Step 6/6: Differential Regulation")
        t0 = time.perf_counter()
        self.d_reg = differential_regulation(
            self.ma_result,
            n_ko_genes=len(self.oe_genes),
            ko_genes=self.oe_genes,
        )
        _tlog(f"  → {self.d_reg.shape[0]} genes tested ({time.perf_counter()-t0:.1f}s)")

        _tlog(f"Total: {time.perf_counter()-t_total:.1f}s")
        return self.d_reg

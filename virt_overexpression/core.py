"""Virtual edge-weight perturbations on virt_knock 0.6.3 regulator-by-target networks."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from virt_knock import differential_regulation, manifold_alignment, scTenifoldKnkCUDA

OE_FOLD = 2.0


def _targets(genes):
    names = [genes] if isinstance(genes, str) else list(genes)
    if not names or not all(isinstance(g, str) and g.strip() for g in names):
        raise ValueError("Supply at least one nonempty gene symbol")
    return list(dict.fromkeys(names))


def _settings(fold, direction, fallback):
    if isinstance(fold, (bool, np.bool_)) or not np.isfinite(float(fold)) or float(fold) < 1:
        raise ValueError("oe_fold must be finite and >= 1 (1 is the identity control)")
    if direction not in ("incoming", "outgoing"):
        raise ValueError("edge_direction must be incoming or outgoing")
    if fallback not in ("none", "opposite", "correlation"):
        raise ValueError("fallback must be none, opposite or correlation")


def _validate_expression(data):
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Expected a nonempty genes x cells DataFrame")
    if not data.index.is_unique or not all(isinstance(g, str) and g.strip() for g in data.index):
        raise ValueError("Gene symbols must be nonempty, unique strings")
    vals = data.to_numpy()
    if vals.dtype.kind not in "iuf" or not np.isfinite(vals).all() or vals.min() < 0:
        raise ValueError("Expression values must be finite and nonnegative")


def _correlations(expression, genes, target, allowed):
    """Return up to 50 positive Spearman coefficients, indexed in WT order."""
    if not genes.isin(expression.index).all():
        raise ValueError("Expression matrix is missing WT genes")
    pos = expression.index.get_indexer(genes)
    data = expression.to_numpy()
    y = rankdata(data[pos[target]])
    y -= y.mean()
    length = np.linalg.norm(y)
    if length == 0:
        return []
    y /= length
    candidates = np.flatnonzero(allowed)
    ranked = []
    for start in range(0, len(candidates), 256):
        idx = candidates[start:start + 256]
        rows = rankdata(data[pos[idx]], axis=1)
        rows -= rows.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(rows, axis=1)
        rho = np.divide(rows @ y, denom, out=np.zeros_like(denom), where=denom > 0)
        ranked.extend((int(i), float(r)) for i, r in zip(idx, rho) if r > 1e-12)
    return sorted(ranked, key=lambda pair: (-pair[1], genes[pair[0]]))[:50]


def _positive_scale(wt):
    # Do not invent a unit-sized edge if the entire WT has no positive weights.
    positive = wt[wt > 0]
    return float(np.quantile(positive, .75)) if positive.size else 0.0


def virtual_overexpression(
    wt_tensor: pd.DataFrame,
    oe_genes: str | list[str],
    oe_fold: float = OE_FOLD,
    expression_data: pd.DataFrame | None = None,
    verbose: bool = True,
    *,
    edge_direction: str = "incoming",
    fallback: str = "opposite",
) -> pd.DataFrame:
    """Scale positive WT edges once. WT rows are regulators, columns are targets.

    The optional opposite-axis fallback updates that axis in place. Explicit
    correlation mode may add edges to empty positions on the preferred axis.
    Per-target decisions are available in result.attrs["oe_actions"].
    """
    names = _targets(oe_genes)
    _settings(oe_fold, edge_direction, fallback)
    fold = float(oe_fold)
    genes = wt_tensor.index
    if (wt_tensor.empty or not genes.is_unique or not genes.equals(wt_tensor.columns)
            or not all(isinstance(g, str) and g.strip() for g in genes)):
        raise ValueError("WT requires identical ordered axes of unique gene symbols")
    missing = [g for g in names if g not in genes]
    if missing:
        raise ValueError(f"Unknown OE genes: {missing}")
    wt = wt_tensor.to_numpy(dtype=float)
    if not np.isfinite(wt).all() or np.any(np.diag(wt) != 0):
        raise ValueError("WT must be finite with a zero diagonal")
    out = wt.copy()
    actions = {}
    scale = None
    for gene in names:
        i = genes.get_loc(gene)
        incoming = edge_direction == "incoming"
        primary = wt[:, i] if incoming else wt[i, :]
        other = wt[i, :] if incoming else wt[:, i]
        choice = edge_direction
        count = 0
        if fold == 1:
            choice = "identity"
        elif (primary > 0).any() or (fallback != "none" and (other > 0).any()):
            if not (primary > 0).any():
                incoming = not incoming
                choice = "incoming" if incoming else "outgoing"
            src = wt[:, i] if incoming else wt[i, :]
            dest = out[:, i] if incoming else out[i, :]
            mask = src > 0
            # Always read original weights, even where two targets share an edge.
            dest[mask] = src[mask] * fold
            count = int(mask.sum())
        elif fallback == "correlation" and expression_data is not None:
            if scale is None:
                _validate_expression(expression_data)
                scale = _positive_scale(wt)
            allowed = primary == 0
            allowed[i] = False
            hits = _correlations(expression_data, genes, i, allowed) if scale else []
            dest = out[:, i] if incoming else out[i, :]
            for j, r in hits:
                dest[j] = scale * (fold - 1) * (r / hits[0][1])
            count = len(hits)
            choice = "correlation" if hits else "unchanged"
        else:
            choice = "unchanged"
        actions[gene] = {"action": choice, "edges": count}
        if verbose:
            print(f"  [OE] {gene}: {choice}, {count} edges, fold={fold:g}")
    if not np.isfinite(out).all():
        raise ValueError("oe_fold produced non-finite weights")
    result = pd.DataFrame(out, index=genes, columns=wt_tensor.columns)
    result.attrs["oe_actions"] = actions
    return result


def _neutral(genes):
    return pd.DataFrame({
        "Gene": genes, "Distance": 0., "boxcox_transformed_distance": 0.,
        "Z": 0., "FC": 0., "p-value": 1., "adjusted_p-value": 1.,
    })


class scTenifoldOECUDA:
    """Build one WT via virt_knock.prepare(), then run one or more OE scenarios.

    Input is raw counts in genes × cells order. Pass oe_genes to run() to reuse
    a prepared WT with different targets. Network options are fixed at creation.
    """

    def __init__(
        self, data, oe_genes, oe_fold=OE_FOLD, n_nets=10, n_samp_cells=500,
        n_comp=3, q=.9, strict_lambda=0., ma_dim=2, random_state=42, qc_kws=None,
        *, edge_direction="incoming", fallback="opposite", cpm=True,
        pc_method="exact", td_method="cp", td_k=3, td_max_iter=1000,
        rng_mode="r", prior_network=None, empirical_null=False,
    ):
        _validate_expression(data)
        self.oe_genes = _targets(oe_genes)
        _settings(oe_fold, edge_direction, fallback)
        if n_nets < 1 or n_comp < 2 or ma_dim < 1 or not 0 <= q <= 1 or not 0 <= strict_lambda <= 1:
            raise ValueError("Invalid network count, component count, dimension, q or strict_lambda")
        if n_samp_cells is not None and n_samp_cells <= n_comp:
            raise ValueError("Sample size must exceed n_comp")
        if pc_method == "randomized" and (n_comp > 13 or (n_samp_cells or data.shape[1]) < 13):
            raise ValueError("virt_knock 0.6.3 randomized PCR requires >=13 cells and <=13 components")
        self.data = data
        self.oe_fold = float(oe_fold)
        self.edge_direction = edge_direction
        self.fallback = fallback
        self.ma_dim = ma_dim
        self.empirical_null = empirical_null
        self.n_nets, self.n_samp_cells, self.n_comp = n_nets, n_samp_cells, n_comp
        self.q, self.strict_lambda, self.random_state = q, strict_lambda, random_state
        self.qc_kws = dict(qc_kws or {})
        self._network = scTenifoldKnkCUDA(
            data=data, n_nets=n_nets, n_samp_cells=n_samp_cells,
            n_comp=n_comp, q=q, strict_lambda=strict_lambda, random_state=random_state,
            qc_kws=self.qc_kws, pc_method=pc_method, td_method=td_method,
            td_k=td_k, td_max_iter=td_max_iter, cpm=cpm, rng_mode=rng_mode,
            prior_network=prior_network, direction=False,
        )
        self.qc_data = self.wt_tensor = self.oe_tensor = None
        self.networks = self.ma_result = self.d_reg = None

    def prepare(self):
        """Prepare the regulator-by-target WT once, without invoking KO."""
        if self.wt_tensor is None:
            self._network.prepare()
            self.qc_data = self._network.qc_counts
            self.wt_tensor = self._network.wt_tensor
        return self

    def run(self, oe_genes=None):
        """Run a joint OE, always reading from the same unperturbed network."""
        names = self.oe_genes if oe_genes is None else _targets(oe_genes)
        self.oe_tensor = self.ma_result = self.d_reg = None
        self.prepare()
        wt = self.wt_tensor
        if self.ma_dim >= 2 * len(wt):
            raise ValueError("ma_dim must be smaller than twice the gene count")
        self.oe_tensor = virtual_overexpression(
            wt, names, self.oe_fold, self.qc_data, edge_direction=self.edge_direction,
            fallback=self.fallback,
        )
        actions = self.oe_tensor.attrs["oe_actions"]
        active = [name for name in names if actions[name]["edges"]]
        if not active or np.array_equal(wt.to_numpy(), self.oe_tensor.to_numpy()):
            warnings.warn("No effective OE perturbation; returning neutral scores", stacklevel=2)
            self.d_reg = _neutral(wt.index)
        else:
            if len(active) == len(wt):
                raise ValueError("At least one non-perturbed gene is required")
            self.ma_result = manifold_alignment(wt, self.oe_tensor, d=self.ma_dim)
            self.d_reg = differential_regulation(
                self.ma_result, ko_genes=active, empirical_null=self.empirical_null,
            )
            if not np.isfinite(self.d_reg.drop(columns="Gene").to_numpy()).all():
                raise ValueError("Undefined differential regulation statistics; check baseline variance")
        self.d_reg.attrs["oe_actions"] = actions
        return self.d_reg

# virt_overexpression

Model a change in positive edge weights on a single-cell regulatory network.
Version **0.2.0** uses the network preparation and directed alignment functions
from [virt_knock 0.6.3](https://github.com/virchow-zhang/virt_knock/tree/96f92aa0e51627c7b448ba6c81ac0457faa7c58e).
The two packages have independent version numbers.

**Interpretation.** A fold of 2 doubles selected edge weights in a fitted
network. It does not double observed RNA counts or establish a causal effect.
The OE rule is a heuristic. The [scTenifoldKnk paper](https://doi.org/10.1016/j.patter.2022.100434)
describes the underlying knockout framework. No equivalence to a separate
R overexpression implementation has been established.

## Install

From this source tree with Python 3.10+ and Git, install the pinned GitHub
backend and this package together. For an NVIDIA machine, first install the
[PyTorch build](https://pytorch.org/get-started/locally/) for your driver.

```bash
python -m pip install -r requirements.txt .
# Optional enrichment
python -m pip install -r requirements.txt ".[enrich]"
virt_overexpression --version
```

Set `VIRT_KNOCK_DEVICE=cpu` or `VIRT_KNOCK_DEVICE=cuda` before import
to force a backend. The default automatically selects CUDA when available.

## Network and edge convention

Use raw nonnegative counts with one gene per row, unique gene symbols in the
first column and cell names in the header. The default WT follows the
0.6.3 backend's QC, CPM normalization, exact PC regression, CP-ALS and
orientation steps. **WT.loc[regulator, target]** is the directed edge from
the regulator to the target. Use the prepared WT as-is.

- The default `--edge-direction incoming` selects a target's **column**.
  Use `outgoing` for its **row**. Negative weights remain untouched.
- `--fallback opposite` (default) tries the other direction if the preferred
  axis has no positive edges. It updates the selected axis in place.
  `--fallback none` enforces a single direction.
- `--fallback correlation` tries the opposite axis, then optionally imputes
  missing weights on the preferred axis using post-QC expression. Only zero
  positions with positive Spearman correlation are eligible. Up to 50 receive
  the 75th percentile of positive WT weights times `(fold - 1) * rho / max_rho`.
  No positive scale, constant targets or no candidates leave the target
  unchanged. Treat these inferred edges as exploratory.
- Each edge uses its original WT weight once, even for shared edges and
  repeated symbols. Fold must be finite and at least 1. Fold 1 and unchanged
  networks return zero distances and scores with both p-values equal to 1.
- The backend computes directed manifold alignment and differential regulation.
  Active targets are excluded by name from the reference mean squared
  distance. Undefined statistics raise an error.

## CLI

```bash
virt_overexpression -i counts.tsv -g G0 -n 3 -c 500 --oe-fold 1.5
virt_overexpression -i counts.csv.gz -g G0,G1 --all-cells -n 1 --fallback none
virt_overexpression -i counts.tsv -g G0 --enrich --species mouse
virt_overexpression --help
```

Comma-separated targets are perturbed **jointly**. Missing or ambiguous symbols
stop the command. CSV and TSV are recognized by suffix, with `--sep` as an
override. Use `--cells-in-rows` only for transposed input. Both `--all-cells`
and `--no-bootstrap` keep the requested network count. Use `-n 1` to fit a
single network on all cells.

The output directory contains a seven-column CSV and a JSON record of
parameters, package versions, resolved targets and per-target actions. Reusing
the same directory with `--no-timestamp` can replace existing outputs.
Enrichment is optional and uses external services. ORA requires at least
three distinct genes below the adjusted cutoff. A missing library result
causes the combined enrichment call to fail.

## Python

```python
import pandas as pd
from virt_overexpression import scTenifoldOECUDA, virtual_overexpression

data = pd.read_csv("counts.tsv", sep="\t", index_col=0)
model = scTenifoldOECUDA(data, "G0", oe_fold=2, n_nets=3, n_samp_cells=500)
model.prepare()
scores = model.run()
print(scores.head(), scores.attrs["oe_actions"])
joint = model.run(["G0", "G1"])  # same WT, new joint scenario
perturbed = virtual_overexpression(model.wt_tensor, "G0", 1.5, fallback="none")
```

Use `edge_direction="outgoing"` for row-first selection. For the legacy
approximation, use `cpm=False, pc_method="randomized", td_method="mean",
q=0.95, rng_mode="numpy"`. These settings do not reproduce historical bugs.
The randomized backend needs at least 13 sampled cells and supports up to 13
components. Use the default exact method for other sizes.

## Independent targets and resume

```bash
python examples/batch_oe.py -m counts.csv.gz -g genes.txt -o results --no-enrich
python examples/batch_oe.py -m counts.csv.gz -g genes.txt -o results --species mouse
```

Use one symbol per line. Each target is evaluated against one shared WT.
Batch defaults to all cells and enables enrichment unless `--no-enrich` is
specified. A manifest checks the input contents, network settings, backend
and WT file. Per-target state records the WT generation, perturbation
settings, score checksum and enrichment completion separately. Failed
enrichments can be retried without recomputing scores. `--force-wt` rebuilds
the network and invalidates scores. `--no-resume` recomputes scores only.
The log and summary cover the current list, including reused scores. Keep
separate directories for unrelated analyses. Older files are left in place.

## Validation

```bash
python -m pip install pytest
VIRT_KNOCK_DEVICE=cpu python -m pytest -q
# On an NVIDIA machine with the package installed
VIRT_KNOCK_DEVICE=cuda python -m pytest -q
python benchmark/parity.py
```

See [AUDIT.md](AUDIT.md) for the migration review and limitations.

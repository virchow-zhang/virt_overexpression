"""Single and joint overexpression CLI, with shared batch options."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import virt_knock

from . import __version__, run_enrichment_all, scTenifoldOECUDA


def parser_for(batch=False):
    p = argparse.ArgumentParser(description="Virtual overexpression on genes x cells counts")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-i", "-m", "--input", "--matrix", required=True)
    p.add_argument("-o", "--output", type=Path, required=batch, default=Path("output"))
    if batch:
        p.add_argument("-g", "--gene-list", required=True, type=Path)
        p.add_argument("--no-enrich", dest="enrich", action="store_false")
        p.add_argument("--no-resume", action="store_true")
        p.add_argument("--force-wt", action="store_true")
        p.add_argument("--gsea-libs", nargs="+")
        p.add_argument("--ora-libs", nargs="+")
    else:
        p.add_argument("-g", "--genes", required=True, help="Comma-separated joint targets")
        p.add_argument("--no-timestamp", action="store_true")
        p.add_argument("--enrich", action="store_true")
    p.add_argument("--sep", help="Default comma for CSV files, tab otherwise")
    p.add_argument("--cells-in-rows", action="store_true")
    p.add_argument("--oe-fold", type=float, default=2.)
    p.add_argument("--edge-direction", choices=("incoming", "outgoing"), default="incoming")
    p.add_argument("--fallback", choices=("none", "opposite", "correlation"), default="opposite")
    p.add_argument("--species", choices=("human", "mouse"), default="human")
    p.add_argument("-n", "--n-nets", type=int, default=10)
    p.add_argument("-c", "-s", "--n-cells", "--n-samp-cells", type=int,
                   default=None if batch else 500)
    p.add_argument("--all-cells", "--no-bootstrap", action="store_true")
    p.add_argument("--n-comp", type=int, default=3)
    p.add_argument("--q", "--q-thresh", type=float, default=.9)
    p.add_argument("--strict-lambda", type=float, default=0.)
    p.add_argument("--ma-dim", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-lib-size", type=float, default=1000)
    p.add_argument("--min-percent", type=float, default=.05)
    p.add_argument("--min-exp-avg", type=float, default=.05)
    p.add_argument("--no-cpm", action="store_true")
    p.add_argument("--pc-method", choices=("exact", "randomized"), default="exact")
    p.add_argument("--td-method", choices=("cp", "mean"), default="cp")
    p.add_argument("--td-k", type=int, default=3)
    p.add_argument("--td-max-iter", type=int, default=1000)
    p.add_argument("--rng-mode", choices=("r", "numpy"), default="r")
    p.add_argument("--empirical-null", action="store_true")
    return p


def read_matrix(args):
    csv = args.input.lower().endswith((".csv", ".csv.gz", ".csv.bz2", ".csv.xz"))
    sep = args.sep or ("," if csv else "\t")
    if sep.lower() in ("tab", "\\t"):
        sep = "\t"
    # Preserve literal symbols such as NA and leading zeros.
    frame = pd.read_csv(args.input, sep=sep, keep_default_na=False,
                        dtype=str if args.cells_in_rows else {0: str})
    if frame.shape[1] < 2:
        raise ValueError("Expected at least one data column, check --sep")
    data = frame.set_index(frame.columns[0])
    if args.cells_in_rows:
        data = data.T.apply(pd.to_numeric, errors="raise")
    data.index = data.index.astype(str)
    return data


def resolve(targets, index):
    folded = {}
    for name in index:
        folded.setdefault(name.casefold(), []).append(name)
    resolved = []
    for name in targets:
        name = name.strip()
        matches = [name] if name in index else folded.get(name.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous target: {name!r}")
        symbol = matches[0]
        if not symbol or symbol in (".", "..") or any(c in symbol for c in "/\\\n\r\t"):
            raise ValueError(f"Invalid output name: {symbol!r}")
        resolved.append(symbol)
    if not resolved:
        raise ValueError("No targets specified")
    return list(dict.fromkeys(resolved))


def network_options(a):
    return dict(
        n_nets=a.n_nets, n_samp_cells=None if a.all_cells else a.n_cells,
        n_comp=a.n_comp, q=a.q, strict_lambda=a.strict_lambda, random_state=a.seed,
        qc_kws=dict(min_lib_size=a.min_lib_size, min_percent=a.min_percent,
                    min_exp_avg=a.min_exp_avg),
        cpm=not a.no_cpm, pc_method=a.pc_method, td_method=a.td_method,
        td_k=a.td_k, td_max_iter=a.td_max_iter, rng_mode=a.rng_mode,
    )


def perturbation_options(a):
    return dict(oe_fold=a.oe_fold, edge_direction=a.edge_direction, fallback=a.fallback,
                ma_dim=a.ma_dim, empirical_null=a.empirical_null)


def save_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = parser_for()
    args = parser.parse_args()
    try:
        data = read_matrix(args)
        names = resolve(args.genes.split(","), data.index)
        options = {**network_options(args), **perturbation_options(args)}
        model = scTenifoldOECUDA(data, names, **options)
        result = model.run()
    except ValueError as exc:
        parser.error(str(exc))
    tag = "_".join(names[:3])
    out = args.output
    if not args.no_timestamp:
        out = out / f"{tag}_n{args.n_nets}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"overexpression_{tag}_d_regulation.csv"
    result.to_csv(path, index=False)
    save_json(path.with_suffix(".json"), {
        "version": __version__, "virt_knock": virt_knock.__version__,
        "targets": names, "options": options, "actions": result.attrs["oe_actions"],
    })
    print(f"Results saved to {path}")
    print(result.head(20).to_string(index=False))
    if args.enrich:
        run_enrichment_all(result, str(out / "enrichment"), species=args.species)


if __name__ == "__main__":
    main()

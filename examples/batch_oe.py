#!/usr/bin/env python3
"""Independent OE targets sharing a WT network and resumable stage metadata."""

import hashlib
import json
import os
import torch
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd
import virt_knock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from virt_overexpression import __version__, run_enrichment_all, scTenifoldOECUDA
from virt_overexpression.cli import (
    network_options, parser_for, perturbation_options, read_matrix, resolve, save_json,
)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state(path):
    try:
        raw = json.loads(path.read_text())
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_table(frame, path, **kwargs):
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, **kwargs)
    temp.replace(path)


def prepared(args, model, network, input_hash):
    wt_path = args.output / "WT_tensor.csv.gz"
    manifest = args.output / "wt.json"
    key = dict(matrix=input_hash, cells_in_rows=args.cells_in_rows, sep=args.sep,
               network=network, version=__version__, backend=virt_knock.__version__,
               device=os.environ.get("VIRT_KNOCK_DEVICE", "auto"),
               cuda=torch.cuda.is_available(), torch=str(torch.__version__))
    previous = state(manifest)
    if (not args.force_wt and previous.get("key") == key and previous.get("generation")
            and wt_path.is_file() and digest(wt_path) == previous.get("digest")):
        qc = virt_knock.run_qc(model.data, **model.qc_kws)
        # pandas 3.1+ uses round-trip parsing by default.
        version = tuple(int(x) for x in pd.__version__.split(".")[:2])
        precision = {} if version >= (3, 1) else {"float_precision": "round_trip"}
        raw = pd.read_csv(wt_path, keep_default_na=False, dtype={0: str}, **precision)
        wt = raw.set_index(raw.columns[0])
        if wt.index.equals(qc.index) and wt.columns.equals(qc.index):
            model.wt_tensor, model.qc_data = wt, qc
            return previous["generation"]
    model.prepare()
    save_table(model.wt_tensor, wt_path, compression="gzip")
    generation = uuid4().hex
    save_json(manifest, dict(key=key, generation=generation, digest=digest(wt_path)))
    return generation


def analyze(args, model, key, gene, row):
    folder = args.output / gene
    folder.mkdir(exist_ok=True)
    meta = folder / "progress.json"
    csv = folder / f"overexpression_{gene}_d_regulation.csv"
    saved = state(meta)
    if (not args.no_resume and saved.get("scores") == key and csv.is_file()
            and saved.get("digest") == digest(csv)):
        result = pd.read_csv(csv, keep_default_na=False, dtype={"Gene": str})
    else:
        result = model.run([gene])
        save_table(result, csv, index=False)
        saved = dict(scores=key, digest=digest(csv), action=result.attrs["oe_actions"][gene])
        save_json(meta, saved)
    row.update(n_sig=int((result["adjusted_p-value"] < .05).sum()), n_total=len(result),
               top_gene=result.iloc[0]["Gene"], top_pval=result.iloc[0]["p-value"],
               action=saved["action"]["action"], status="OK")
    if not args.enrich:
        return
    if result["Z"].nunique() < 2:
        row.update(status="OK+NO_SIGNAL")
        return
    options = dict(gsea_libraries=args.gsea_libs, ora_libraries=args.ora_libs, species=args.species)
    enrich_dir = folder / "enrichment"
    if saved.get("enrichment") != options or not enrich_dir.is_dir():
        run_enrichment_all(result, str(enrich_dir), **options)
        saved["enrichment"] = options
        save_json(meta, saved)
    row.update(status="OK+ENRICH")


def main():
    parser = parser_for(batch=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    input_hash = digest(args.input)
    data = read_matrix(args)
    lines = args.gene_list.read_text().splitlines()
    targets = resolve([s for s in lines if s.strip()], data.index)
    network = network_options(args)
    pert = perturbation_options(args)
    model = scTenifoldOECUDA(data, targets, **network, **pert)
    generation = prepared(args, model, network, input_hash)
    key = {"wt": generation, **pert}
    (args.output / "oe_gene_list.txt").write_text("\n".join(targets) + "\n")
    rows, failed = [], []
    for gene in targets:
        row = {"Gene": gene}
        try:
            analyze(args, model, key, gene, row)
        except Exception as exc:
            row["status"] = f"FAILED: {exc}"
            print(f"{gene}: {exc}", file=sys.stderr)
            failed.append(gene)
        rows.append(row)
    table = pd.DataFrame(rows, columns=[
        "Gene", "n_sig", "n_total", "top_gene", "top_pval", "action", "status",
    ])
    save_table(table, args.output / "batch_log.tsv", sep="\t", index=False)
    summary = table.dropna(subset=["n_total"])[["Gene", "n_sig", "n_total"]]
    save_table(summary, args.output / "batch_summary.tsv", sep="\t", index=False)
    if failed:
        raise SystemExit(f"Failed OE targets: {failed}")


if __name__ == "__main__":
    main()

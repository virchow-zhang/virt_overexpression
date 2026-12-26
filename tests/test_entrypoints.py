import json
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from examples import batch_oe
from virt_overexpression import cli, enrichment


@pytest.fixture
def inputs(tmp_path):
    path = tmp_path / "input.csv"
    data = pd.DataFrame(np.random.default_rng(8).poisson(100, (20, 36)),
                        index=[f"G{i}" for i in range(20)])
    data.to_csv(path)
    return path, tmp_path / "results"


def test_cli_joint_targets(monkeypatch, inputs):
    path, out = inputs
    cmd = ["virt_overexpression", "-i", str(path), "-o", str(out), "--all-cells",
           "--td-method", "mean", "-n", "1", "--no-timestamp", "-g"]
    monkeypatch.setattr(sys, "argv", cmd + ["g0,G1,G1"])
    cli.main()
    file = out / "overexpression_G0_G1_d_regulation.csv"
    assert pd.read_csv(file).shape == (20, 7)
    info = json.loads(file.with_suffix(".json").read_text())
    assert info["targets"] == ["G0", "G1"]
    assert info["virt_knock"] == "0.6.3"
    monkeypatch.setattr(sys, "argv", cmd + ["G0,unknown"])
    with pytest.raises(SystemExit):
        cli.main()


@pytest.fixture
def batch(inputs, monkeypatch):
    path, out = inputs
    names = path.with_suffix(".txt")
    names.write_text("G0\nG1\n")
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["batch_oe", "-m", str(path), "-g", str(names),
                                          "-o", str(out), "-n", "1", "--td-method",
                                          "mean", "--q-thresh", ".7", *args])
        batch_oe.main()
        return out
    return run


def test_batch_resume_and_cache(batch, inputs):
    path, _ = inputs
    out = batch("--no-enrich")
    summary = out / "batch_summary.tsv"
    before = summary.read_text()
    assert pd.read_csv(summary, sep="\t").Gene.tolist() == ["G0", "G1"]
    def generation():
        return json.loads((out / "wt.json").read_text())["generation"]
    first = generation()
    batch("--no-enrich")
    assert summary.read_text() == before and generation() == first
    batch("--no-enrich", "--oe-fold", "1")
    assert generation() == first
    scores = pd.read_csv(out / "G0" / "overexpression_G0_d_regulation.csv")
    assert scores["Distance"].max() == 0
    data = pd.read_csv(path, index_col=0)
    data.iloc[0] = data.iloc[0].values[::-1]
    data.to_csv(path)
    batch("--no-enrich")
    assert generation() != first
    second = generation()
    batch("--no-enrich", "--force-wt")
    assert generation() != second


def test_failed_enrichment_retries_without_rescoring(batch, monkeypatch):
    out = batch("--no-enrich")
    mock = Mock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(batch_oe, "run_enrichment_all", mock)
    monkeypatch.setattr(batch_oe.scTenifoldOECUDA, "run", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit, match="Failed OE"):
        batch()
    # G1 has no positive edges. It must never reach enrichment.
    assert mock.call_count == 1
    assert "OK+NO_SIGNAL" in (out / "batch_log.tsv").read_text()
    assert "OK+ENRICH" not in (out / "batch_log.tsv").read_text()
    mock.side_effect = lambda result, folder, **kw: batch_oe.Path(folder).mkdir()
    batch()
    batch()
    assert mock.call_count == 2


def test_enrichment_never_relaxes_adjusted_cutoff(monkeypatch, tmp_path):
    df = pd.DataFrame({"Gene": list("ABC"), "Z": [1., .4, -.2],
                       "adjusted_p-value": [.04]*3, "p-value": [.02, .03, .04]})
    ora = Mock(return_value={"db": object()})
    monkeypatch.setattr(enrichment, "run_ora_enrichr", ora)
    kw = dict(gsea_libraries=[], ora_libraries=["db"])
    enrichment.run_enrichment_all(df, tmp_path, ora_p_cutoff=.01, **kw)
    ora.assert_not_called()
    enrichment.run_enrichment_all(df, tmp_path, **kw)
    ora.assert_called_once()
    ora.return_value = {}
    with pytest.raises(RuntimeError, match="Missing enrichment"):
        enrichment.run_enrichment_all(df, tmp_path, **kw)


def test_explicit_transpose_and_exact_names(inputs):
    path, _ = inputs
    data = pd.read_csv(path, index_col=0)
    data.index = ["001", "NA"] + data.index[2:].tolist()
    data.to_csv(path)
    parser = cli.parser_for()
    args = parser.parse_args(["-i", str(path), "-g", "001"])
    a = cli.read_matrix(args)
    data.T.to_csv(path)
    args.cells_in_rows = True
    b = cli.read_matrix(args)
    np.testing.assert_array_equal(a, b)
    assert list(a.index) == list(b.index) == data.index.tolist()


def test_ambiguous_case_and_invalid_path():
    with pytest.raises(ValueError, match="ambiguous"):
        cli.resolve(["Ab"], pd.Index(["AB", "ab"]))
    with pytest.raises(ValueError, match="Invalid output"):
        cli.resolve([".."], pd.Index([".."]))

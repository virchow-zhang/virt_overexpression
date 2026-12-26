"""Synthetic directed networks, identity controls and backend integration."""
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
import virt_knock
import virt_overexpression as oe


def frame(data):
    return pd.DataFrame(data, index=list("ABC"), columns=list("ABC"))


@pytest.fixture
def counts():
    return pd.DataFrame(np.random.default_rng(123).poisson(100, (24, 40)),
                        index=[f"G{i}" for i in range(24)])


def test_incoming_updates_column_and_preserves_sign():
    wt = frame([[0, 4, -1], [2, 0, 0], [-3, 1, 0]])
    original = wt.copy()
    got = oe.virtual_overexpression(wt, "A", 1.5)
    pd.testing.assert_frame_equal(wt, original)
    np.testing.assert_array_equal(got, [[0, 4, -1], [3, 0, 0], [-3, 1, 0]])
    assert oe.virtual_overexpression(wt, "A", edge_direction="outgoing").loc["A", "B"] == 8


def test_opposite_never_copies_an_axis():
    wt = frame([[0., 2., -.5], [-3., 0., 0.], [0., 0., 0.]])
    got = oe.virtual_overexpression(wt, ["A"])
    assert got.attrs["oe_actions"]["A"]["action"] == "outgoing"
    np.testing.assert_array_equal(got, [[0., 4., -.5], [-3., 0., 0.], [0., 0., 0.]])
    pd.testing.assert_frame_equal(oe.virtual_overexpression(wt, "A", fallback="none"), wt)


def test_duplicates_shared_edges_and_permutations():
    wt = frame([[0., 2., 0.], [0., 0., 0.], [0., 0., 0.]])
    a = oe.virtual_overexpression(wt, ["A", "B", "A"])
    b = oe.virtual_overexpression(wt.iloc[::-1, ::-1], ["B", "A"])
    assert a.loc["A", "B"] == 4
    pd.testing.assert_frame_equal(a, b.iloc[::-1, ::-1])


def test_imputation_label_order_identity_and_negative_correlations():
    wt = frame([[0., 0., 0.], [0., 0., .5], [0., 0., 0.]])
    x = pd.DataFrame([[5, 4, 3, 2], [1, 2, 3, 4], [1, 3, 4, 5]], index=list("CAB"))
    kwargs = dict(expression_data=x, fallback="correlation")
    got = oe.virtual_overexpression(wt, "A", 2., **kwargs)
    assert got.loc["B", "A"] == .5 and got.loc["C", "A"] == 0
    np.testing.assert_array_equal(np.diag(got), 0.)
    pd.testing.assert_frame_equal(oe.virtual_overexpression(wt, "A", 1., **kwargs), wt)
    pd.testing.assert_frame_equal(oe.virtual_overexpression(wt, "A", expression_data=x*0,
                                                           fallback="correlation"), wt)
    pd.testing.assert_frame_equal(oe.virtual_overexpression(wt*0, "A", **kwargs), wt*0)
    assert oe.virtual_overexpression(wt, "A", expression_data=x).equals(wt)


@pytest.mark.parametrize("fold", [0., -1., .5, np.nan, np.inf, True])
def test_invalid_fold(fold):
    with pytest.raises(ValueError, match="oe_fold"):
        oe.virtual_overexpression(frame(np.zeros((3, 3))), "A", fold)


def test_invalid_network_and_names():
    wt = frame(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="axes"):
        oe.virtual_overexpression(wt.iloc[::-1], "A")
    with pytest.raises(ValueError, match="Unknown"):
        oe.virtual_overexpression(wt, ["A", "missing"])
    with pytest.raises(ValueError, match="finite"):
        oe.virtual_overexpression(wt + np.nan, "A")


@pytest.mark.parametrize("method", ["cp", "mean"])
def test_shared_network_and_scores(counts, method):
    opts = dict(n_nets=2, n_samp_cells=35, q=.7, td_method=method, td_max_iter=30)
    expected = virt_knock.scTenifoldKnkCUDA(counts, **opts).prepare().wt_tensor
    model = oe.scTenifoldOECUDA(counts, "G0", **opts)
    result = model.run()
    pd.testing.assert_frame_equal(model.wt_tensor, expected)
    assert result.shape == (24, 7) and np.isfinite(result.iloc[:, 1:].values).all()
    assert result["p-value"].is_monotonic_increasing
    assert result["adjusted_p-value"].between(0, 1).all()
    assert result["Distance"].max() > 0
    with patch.object(model._network, "prepare", side_effect=AssertionError):
        model.run(["G1"])
    pd.testing.assert_frame_equal(model.wt_tensor, expected)


def test_fold_one_skips_alignment(counts):
    model = oe.scTenifoldOECUDA(counts, "G0", oe_fold=1, n_nets=1,
                               td_method="mean", n_samp_cells=None)
    with patch("virt_overexpression.core.manifold_alignment", side_effect=AssertionError):
        with pytest.warns(UserWarning, match="No effective"):
            out = model.run()
    assert (out[["Z", "FC", "Distance"]] == 0).all().all()
    assert (out[["p-value", "adjusted_p-value"]] == 1).all().all()


def test_labels_and_constant_negative_edges():
    wt = frame([[0., 0., 0.], [-1., 0., .8], [0., 0., 0.]])
    x = pd.DataFrame([[1, 2, 3], [1, 2, 3], [1, 2, 4]], index=list("ABC"))
    out = oe.virtual_overexpression(wt, "A", expression_data=x, fallback="correlation")
    assert out.loc["B", "A"] == -1. and out.loc["C", "A"] == .8
    with pytest.raises(ValueError, match="missing"):
        oe.virtual_overexpression(wt, "A", expression_data=x.iloc[:2], fallback="correlation")


def test_fractional_fold_and_joint_isolation(counts):
    model = oe.scTenifoldOECUDA(counts, ["G0", "G1"], oe_fold=1.5,
                                td_method="mean", n_samp_cells=None, n_nets=1, q=.3)
    model.prepare()
    original = model.wt_tensor.copy()
    a = model.run()
    b = model.run(["G1", "G0", "G0"])
    pd.testing.assert_frame_equal(original, model.wt_tensor)
    pd.testing.assert_frame_equal(a, b)

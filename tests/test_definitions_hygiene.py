"""Tests for definition (macro) expansion: capture avoidance, selections, output axes."""
import pytest
import torch

from sltn import Signature, Interpretation, Real


def _names(phi) -> str:
    return repr(phi)


def test_body_quantifier_does_not_capture_argument():
    sig = Signature("s")
    sig.sort("E")
    sig.variable("y", "E")
    sig.predicate("R2", ["E", "E"])
    sig.define("Rel", ["a"], "exists y: R2(a, y)")
    phi = sig.parse("forall y: Rel(y)")
    text = _names(phi)
    assert "R2(y, y)" not in text
    assert "y'" in text


def test_a_declared_name_that_is_an_alias_of_a_parameter_is_ambiguous():
    sig = Signature("s")
    sig.sort("E")
    sig.variable("y", "E")
    sig.constant("c1", "E")
    sig.predicate("R2", ["E", "E"])
    with pytest.raises(ValueError, match="'c1' in its body is both a declared symbol and an alias"):
        sig.define("D", ["c"], "R2(c, c1)")
    sig.define("D", ["a"], "R2(a, c1)")
    assert "R2(y, c1)" in _names(sig.parse("D(y)"))


def test_selection_axis_follows_call_site_axis():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("S")
    sig.structural_variable("s", "S")
    sig.structural_variable("t", "S")
    sig.variable("X", "E", dims=["S"])
    sig.variable("x", "E", dims=["S"])
    sig.predicate("C", ["E"])
    sig.define("First", ["X[s]"], "C(X[s][s=0])")
    phi = sig.parse("forall x: First(x[t])")
    interp = Interpretation(sig)
    interp[sig.sorts["E"]] = Real
    interp[sig.variables["x"]] = torch.rand(3, 4, 1)
    interp[sig.predicates["C"]] = lambda e: torch.sigmoid(e)
    out = interp(phi)
    assert out.value.numel() == 1


def test_call_names_the_output_axes():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "E")
    sig.predicate("PerStep", ["E"], output_dims=["T"])
    sig.define("PS", ["a"], "PerStep(a)[t]", output_axes=["t"])
    assert repr(sig.parse("PS(x)[t1]")) == repr(sig.parse("PerStep(x)[t1]"))
    with pytest.raises(ValueError, match="output axis"):
        sig.parse("PS(x)")


def test_output_axes_of_a_compound_body():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "E")
    sig.predicate("PerStep", ["E"], output_dims=["T"])
    sig.define("Both", ["a"], "PerStep(a)[t] & PerStep(a)[t]", output_axes=["t"])
    assert repr(sig.parse("Both(x)[t1]")) == repr(sig.parse("PerStep(x)[t1] & PerStep(x)[t1]"))


def test_parameter_with_different_axis_annotations():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("S")
    sig.structural_variable("s", "S")
    sig.structural_variable("t", "S")
    sig.variable("X", "E", dims=["S"])
    sig.variable("x", "E", dims=["S"])
    sig.predicate("C", ["E"])
    sig.structural_relation("next", ["S", "S"])
    sig.define("Inc", ["X[s]"], "forall s1 | next(s, s1): (C(X[s]) -> C(X[s1]))")
    assert repr(sig.parse("Inc(x[t])")) == repr(sig.parse("forall s1 | next(t, s1): (C(x[t]) -> C(x[s1]))"))

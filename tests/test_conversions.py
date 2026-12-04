"""Conversions between terms and formulas.

Formula strings never spell a conversion; the parser inserts one wherever the
position needs it. A term of sort Bool in formula position is a TermFormula, and
a formula passed as a Bool argument is a FormulaTerm.
"""
import pytest
import torch

from sltn import Interpretation, Signature, Type
from sltn.fol.formula import (
    And,
    AtomicFormula,
    Forall,
    FormulaAxisSelect,
    FormulaTerm,
    TermFormula,
)
from sltn.fol.term import FunctionApplication, TermAxisSelect
from sltn.fol.walk import _walk_ast


@pytest.fixture
def sig():
    sig = Signature("conv")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "S")
    sig.variable("z", "S")
    sig.variable("w", "S", dims=["T"])
    sig.predicate("P", ["S"])
    sig.predicate("Pb", ["Bool"])
    sig.function("f", ["S"], "S")
    sig.function("g", ["S"], "Bool")
    sig.define("Id", ["p"], "p")
    return sig


def _conversions(node):
    found = []
    _walk_ast(node, lambda n: found.append(type(n)) if isinstance(n, (TermFormula, FormulaTerm)) else None)
    return found


def test_bool_term_as_formula(sig):
    body = sig.parse("forall x: g(x)").formula
    assert isinstance(body, TermFormula) and isinstance(body.term, FunctionApplication)


@pytest.mark.parametrize("src, inner", [
    ("forall x: Pb(P(x))", AtomicFormula),
    ("forall x: Pb(P(x) & P(x))", And),
    ("Pb(forall x: P(x))", Forall),
])
def test_formula_as_argument(sig, src, inner):
    atom = sig.parse(src)
    atom = atom.formula if isinstance(atom, Forall) else atom
    (arg,) = atom.args
    assert isinstance(arg, FormulaTerm) and isinstance(arg.formula, inner)
    assert str(atom) in str(sig.parse(src))        # printed without any conversion syntax


def test_selection_keeps_the_kind_of_its_base(sig):
    # A selection on a formula argument is a formula inside the conversion, and a
    # selection on a Bool term in formula position is a term inside it.
    (arg,) = sig.parse("forall w: Pb(P(w[t])[t=0])").formula.args
    assert isinstance(arg, FormulaTerm) and isinstance(arg.formula, FormulaAxisSelect)
    body = sig.parse("forall w: g(w[t])[t=0]").formula
    assert isinstance(body, TermFormula) and isinstance(body.term, TermAxisSelect)


def test_conversions_do_not_stack(sig):
    # A formula passed through a definition comes back as the formula itself.
    assert _conversions(sig.parse("forall x: Id(P(x))")) == []
    assert _conversions(sig.parse("forall x: Pb(Id(P(x)))")) == [FormulaTerm]


def test_formula_argument_needs_a_bool_parameter(sig):
    with pytest.raises(TypeError, match="'f': argument 0 has sort 'Bool', expected 'S'"):
        sig.parse("forall x: P(f(P(x)))")


@pytest.mark.parametrize("src, msg", [
    ("Pb(forall z, z: P(z))", "more than once"),
    ("forall x: Pb(exists z: P(x))", "never used"),
])
def test_quantifier_inside_an_argument_is_validated(sig, src, msg):
    # Quantifiers inside arguments were not visited by the validation.
    with pytest.raises(ValueError, match=msg):
        sig.parse(src)


def test_formula_argument_passes_its_truth_values(sig):
    interp = Interpretation(sig)
    interp["S"] = Type("S", shape=(1,))
    interp["x"] = torch.rand(4, 1)
    interp["P"] = lambda v: torch.sigmoid(v)
    interp["Pb"] = lambda b: b
    assert torch.allclose(interp("forall x: Pb(P(x))").value, interp("forall x: P(x)").value)


def test_structural_relation_as_argument():
    # A structural relation is a formula, so it can be passed as a Bool argument:
    # its grounding is given to the symbol as data, aligned on the relation's axes.
    sig = Signature("rel")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("w", "S", dims=["T"])
    sig.predicate("Calm", ["S", "Bool"])
    sig.structural_relation("next", ["T", "T"])
    arg = sig.parse("Calm(w[t], next(t, t1))").args[1]
    assert isinstance(arg, FormulaTerm) and str(arg) == "next(t, t1)"
    interp = Interpretation(sig)
    interp["S"] = Type("S", shape=(1,))
    interp["w"] = torch.rand(2, 3, 1)
    interp["next"] = torch.diag(torch.ones(2), 1)
    interp["Calm"] = lambda v, m: m
    value = interp("forall w: forall t, t1: Calm(w[t], next(t, t1))").value
    # Both are 0 up to the stable shifts of the quantifiers over w and over t, t1.
    assert torch.allclose(value, interp("forall t, t1: next(t, t1)").value, atol=1e-5)

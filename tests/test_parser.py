"""Tests for the sLTN lexer and parser."""
import warnings

import pytest

from sltn import Signature
from sltn.fol.formula import AtomicFormula, Forall, Implies, TermFormula
from sltn.fol.term import FunctionApplication
from sltn.parse.tokenizer import tokenize


@pytest.fixture
def sig():
    s = Signature("p")
    S = s.sort("S")
    s.dimension("T")
    s.structural_variable("t", "T")
    s.predicate("A", [S])
    s.predicate("B", [S])
    s.predicate("Rain", [])
    s.predicate("eq", [S, S], infix=True)
    s.function("+", [S, S], S, infix=True)
    s.function("*", [S, S], S, infix=True)
    s.variable("x", S)
    s.variable("y", S, dims=["T"])
    return s


def test_negative_selection_index(sig):
    assert sig.parse("A(y[t][t=-1])") is not None


def test_non_ascii_digit_is_not_an_index():
    with pytest.raises(ValueError):
        tokenize("x[t=\u0663]", {})


def test_unicode_aliases(sig):
    assert isinstance(sig.parse("A(x) \u21d2 B(x)"), Implies)
    with pytest.raises(ValueError, match="nsupported"):
        sig.parse("A(x) -> \u22a4")


def test_nullary_predicate_needs_parentheses(sig):
    phi = sig.parse("Rain() -> Rain()")
    assert isinstance(phi.left, AtomicFormula) and isinstance(phi.right, AtomicFormula)
    # The bare form was accepted as a formula; a bare name is now always a term.
    for bad in ("Rain -> Rain()", "Rain", "not Rain", "A(x) & Rain"):
        with pytest.raises(TypeError, match=r"'Rain' is a nullary predicate; write 'Rain\(\)'"):
            sig.parse(bad)


def test_nullary_predicate_with_output_axes_needs_parentheses():
    # 'A[s]' read like an annotated variable but was parsed as 'A()[s]'.
    s = Signature("n")
    S = s.dimension("S")
    s.structural_variable("s", S)
    s.predicate("A", [], output_dims=[S])
    assert isinstance(s.parse("forall s: A()[s]").formula, AtomicFormula)
    with pytest.raises(TypeError, match=r"'A' is a nullary predicate; write 'A\(\)\[s\]'"):
        s.parse("forall s: A[s]")


def test_bare_predicate_with_arguments_gets_apply_hint(sig):
    with pytest.raises(TypeError, match=r"'A' is a predicate; apply it to its arguments"):
        sig.parse("A & B(x)")


def test_infix_function_is_left_associative(sig):
    phi = sig.parse("x + x * x eq x")
    assert isinstance(phi, AtomicFormula)
    lhs = phi.args[0]
    assert isinstance(lhs, FunctionApplication) and lhs.name == "*"
    assert isinstance(lhs.args[0], FunctionApplication) and lhs.args[0].name == "+"


def test_parenthesised_infix_term(sig):
    assert isinstance(sig.parse("(x + x) eq x"), AtomicFormula)


def test_infix_predicates_cannot_chain(sig):
    with pytest.raises(ValueError, match="can't be chained"):
        sig.parse("x eq x eq x")


def test_bare_term_parses_as_term(sig):
    assert isinstance(sig.parse("x + x"), FunctionApplication)
    with pytest.raises(TypeError, match=r"'A\(x\) & B\(x\)' is a formula, not a term\."):
        sig.parse_term("A(x) & B(x)")


@pytest.mark.parametrize("name", ["|", "a b", "(", "1x"])
def test_invalid_infix_names_rejected(name):
    s = Signature("p")
    s.sort("S")
    with pytest.raises(ValueError):
        s.predicate(name, ["S", "S"], infix=True)


@pytest.mark.parametrize("name", ["=>", "&", "forall"])
def test_reserved_names_rejected(name):
    s = Signature("p")
    s.sort("S")
    with pytest.raises(ValueError, match="reserved"):
        s.predicate(name, ["S", "S"], infix=True)


def test_longest_match_for_user_symbols():
    kinds = [t.text for t in tokenize("a && b ~= c", {"&&": "pred", "~=": "pred"})]
    assert "&&" in kinds and "~=" in kinds


def test_selection_then_infix(sig):
    sig.predicate("=d", ["S", "S"], infix=True)
    assert isinstance(sig.parse("y[t][t=0] =d x"), AtomicFormula)


def test_term_macro_infix_and_prefix(sig):
    sig.define("double", ["a"], "a + a", output_sort="S")
    assert isinstance(sig.parse("double(x) eq x"), AtomicFormula)


def test_narrow_quantifier_scope_warns(sig):
    with pytest.warns(UserWarning, match="quantified and free"):
        phi = sig.parse("forall x: A(x) -> B(x)")
    assert isinstance(phi, Implies) and isinstance(phi.left, Forall)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(sig.parse("forall x: (A(x) -> B(x))"), Forall)


def test_empty_annotation_is_an_error(sig):
    with pytest.raises(ValueError):
        sig.parse("A(y[])")


# ---------------------------------------------------------------------------
# Round trip: printing a parsed formula and parsing it again changes nothing.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def round_trip_interp():
    import torch
    import sltn
    torch.manual_seed(0)
    sig = sltn.Signature("round_trip")
    sig.sort("S")
    sig.dimension("T")
    for name in ["d", "e"]:
        sig.structural_variable(name, "T")
    sig.variable("x", "S", dims=["T"])
    sig.variable("u", "S")
    sig.variable("v", "S")
    sig.constant("c", "S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    sig.predicate("R", ["S", "S"])
    sig.function("+", ["S", "S"], "S", infix=True)
    sig.predicate("<", ["S", "S"], infix=True)
    sig.predicate("Rise", ["S"], input_dims=["T"], output_dims=["T"])
    sig.structural_relation("nx", ["T", "T"])

    interp = sltn.Interpretation(sig)
    interp["S"] = sltn.Type("R1", shape=(1,))
    interp["x"], interp["u"], interp["v"], interp["c"] = (
        torch.rand(3, 4, 1), torch.rand(3, 1), torch.rand(2, 1), torch.rand(1))
    interp["P"] = lambda a: torch.sigmoid(3 * a - 1)
    interp["Q"] = lambda a: torch.sigmoid(1 - 2 * a)
    interp["R"] = lambda a, b: torch.sigmoid(3 * (a - b))
    interp["+"] = lambda a, b: (a + b) / 2
    interp["<"] = lambda a, b: torch.sigmoid(4 * (b - a))
    interp["Rise"] = lambda a: torch.sigmoid(a - a.roll(1, 1))
    days = torch.arange(4)
    interp["nx"] = (days.unsqueeze(1) + 1 == days.unsqueeze(0)).float()
    return sig, interp


@pytest.mark.filterwarnings("ignore:.*occur both quantified and free")  # narrow scope on purpose
@pytest.mark.parametrize("formula", [
    "P(u) & Q(u) or P(u)",
    "P(u) -> Q(u) -> P(u)",
    "not P(u) & Q(u)",
    "(P(u) <-> Q(u)) <-> P(u)",
    "forall u: P(u) -> Q(u)",
    "exists u: forall v: R(u, v)",
    "forall u, u1: R(u, u1)",
    "forall u | P(u): Q(u) & P(u)",
    "c + u < u + c & P(u)",
    "u + c + u < c",
    "forall d, e | nx(d, e): (P(x[d]) -> P(x[e]))",
    "Rise(x[d])[e] & P(x[d])",
    "(P(x[d]) & Q(x[e]))[d=-1][e=0]",
    "{ forall u: P(u), exists u: Q(u) }",
])
def test_parse_round_trip_keeps_formula_and_denotation(round_trip_interp, formula):
    """parse(repr(phi)) prints as phi and has the same denotation."""
    import torch
    sig, interp = round_trip_interp
    phi = sig.parse(formula)
    again = sig.parse(repr(phi))
    assert repr(again) == repr(phi)
    a, b = interp(phi), interp(again)
    assert a.axis_names == b.axis_names
    assert torch.allclose(a.value, b.value)

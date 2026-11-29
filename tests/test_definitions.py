"""Focused tests for sltn.parse.definitions: definition expansion edge cases not
already exercised indirectly via test_signature.py's `sig.define(...)` calls.
"""
import pytest

from sltn import Signature
from sltn.fol.formula import KB, And, AtomicFormula, Or
from sltn.parse.definitions import (
    _collect_all_structural_axis_strings,
    _resolve_dst_clash_with_struct_quantifiers,
)
from sltn.parse.parser import parse_raw
from sltn.parse.tokenizer import _base_name_of

# ---------------------------------------------------------------------------
# _base_name_of
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name, expected",
    [
        ("x", "x"),
        ("x1", "x"),
        ("x12", "x"),
        ("x'", "x"),
        ("x''", "x"),
        ("t1", "t"),
        ("abc", "abc"),
    ],
)
def test_base_name_of(name, expected):
    assert _base_name_of(name) == expected


# ---------------------------------------------------------------------------
# Numbered-alias substitution (P1, P2, … for definition parameters)
# ---------------------------------------------------------------------------

def test_define_numbered_alias_resolves_to_call_site_variable_alias():
    """``Def(a)`` with body referencing the formal param's ``P1`` alias should
    substitute in the call-site variable's own ``a1`` alias, not a fresh name.
    """
    sig = Signature("s")
    S = sig.sort("S")
    sig.predicate("Sim", ["S", "S"])
    sig.variable("a", S)
    sig.define("Cross", ["U"], "Sim(U, U1)")

    phi = sig.parse("Cross(a)")
    assert isinstance(phi, AtomicFormula)
    assert phi.pred_name == "Sim"
    arg_names = [a.name for a in phi.args]
    assert arg_names == ["a", "a1"]


# ---------------------------------------------------------------------------
# Definitions used inside KB clause lists
# ---------------------------------------------------------------------------

def test_define_expands_inside_kb_clause_list():
    sig = Signature("s")
    S = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    sig.variable("x", S)
    sig.define("Both", ["a"], "P(a) & Q(a)")

    kb = sig.parse("{ forall x: Both(x), forall x: P(x) }")
    assert isinstance(kb, KB)
    assert len(kb.clauses) == 2
    assert isinstance(kb.clauses[0].formula, And)


# ---------------------------------------------------------------------------
# Recursive / multi-level definition composition
# ---------------------------------------------------------------------------

def test_define_three_level_recursive_composition():
    """A definition can call another definition, which calls a third."""
    sig = Signature("s")
    S = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.variable("x", S)

    sig.define("L0", ["a"], "P(a)")
    sig.define("L1", ["a"], "L0(a) & L0(a)")
    sig.define("L2", ["a"], "L1(a) or L1(a)")

    phi = sig.parse("L2(x)")
    assert isinstance(phi, Or)
    assert isinstance(phi.left, And)
    assert isinstance(phi.left.left, AtomicFormula)
    assert phi.left.left.pred_name == "P"


def test_define_reused_twice_with_different_arguments_is_independent():
    """Expanding the same definition twice with different call-site arguments
    must not let one expansion's substitutions leak into the other.
    """
    sig = Signature("s")
    S = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.variable("x", S)
    sig.variable("y", S)
    sig.define("Id", ["a"], "P(a)")

    phi = sig.parse("Id(x) & Id(y)")
    assert isinstance(phi, And)
    assert phi.left.args[0].name == "x"
    assert phi.right.args[0].name == "y"


# ---------------------------------------------------------------------------
# Multiple numbered aliases (P1, P2, …) in a single definition body
# ---------------------------------------------------------------------------

def test_define_multiple_numbered_aliases_chain():
    """A body may reference several numbered aliases (`a1`, `a2`, …) of the
    same formal parameter; each must resolve to the corresponding numbered
    alias of the call-site variable.
    """
    sig = Signature("s")
    S = sig.sort("S")
    sig.predicate("Sim", ["S", "S"])
    sig.variable("x", S)
    sig.define("Chain", ["a"], "Sim(a, a1) & Sim(a1, a2)")

    phi = sig.parse("Chain(x)")
    assert isinstance(phi, And)
    assert [a.name for a in phi.left.args] == ["x", "x1"]
    assert [a.name for a in phi.right.args] == ["x1", "x2"]


# ---------------------------------------------------------------------------
# Structural-axis capture avoidance
# ---------------------------------------------------------------------------

def test_body_annotation_names_the_argument_axis():
    """The body's ``X[s]`` names the axis of the argument, whatever the call site wrote:
    ``Wrap(x[s1])`` is ``Emb(x[s])[d]``."""
    sig = Signature("s")
    Tok = sig.sort("Tok")
    s = sig.dimension("S")
    d = sig.dimension("D")
    sig.structural_variable("s", s)
    sig.structural_variable("d", d)
    sig.predicate("Emb", [Tok], output_dims=[d])
    sig.variable("x", Tok, dims=[s])
    sig.define("Wrap", ["X"], "Emb(X[s])[d]")

    phi = sig.parse("Wrap(x[s1])")
    assert isinstance(phi, AtomicFormula)
    assert phi.structural_axes == ["d"]
    assert phi.free_structural_variables == {"s", "d"}


def test_struct_binder_clash_renames_nested_binders_apart():
    """Renaming binders of ``s1`` must keep the inner and outer scopes apart."""
    sig = Signature("s")
    S = sig.dimension("S")
    sig.structural_variable("s", S)
    sig.predicate("A", [], output_dims=[S])
    raw = parse_raw("forall s1: (A()[s1] & forall s1: A()[s1])", sig, "formula")

    _resolve_dst_clash_with_struct_quantifiers(raw, "s1")

    inner = raw.formula.right
    outer_name, inner_name = raw.var_names[0], inner.var_names[0]
    assert "s1" not in {outer_name, inner_name} and outer_name != inner_name
    assert _collect_all_structural_axis_strings(raw.formula.left) == {outer_name}
    assert _collect_all_structural_axis_strings(inner) == {inner_name}


# ---------------------------------------------------------------------------
# Checks on the body of a definition
# ---------------------------------------------------------------------------

def _body_check_sig():
    sig = Signature("body")
    sig.sort("S")
    sig.variable("u", "S")
    sig.predicate("P", ["S"])
    return sig


def test_define_rejects_a_recursive_definition():
    sig = _body_check_sig()
    with pytest.raises(ValueError, match="recursive"):
        sig.define("Loop", ["a"], "Loop(a) & P(a)")


@pytest.mark.parametrize("body, msg", [
    ("Rain -> P(a)", r"'Rain' is a nullary predicate; write 'Rain\(\)'"),
    ("P & P(a)", r"'P' is a predicate; apply it to its arguments"),
])
def test_define_rejects_bare_predicate_names(body, msg):
    # The body was accepted and failed only where the definition was used.
    sig = _body_check_sig()
    sig.predicate("Rain", [])
    with pytest.raises(TypeError, match=msg):
        sig.define("Wet", ["a"], body)
    assert "Wet" not in sig.definitions
    sig.define("Wet", ["a"], "Rain() -> P(a)")


def test_redeclared_definitions_forming_a_cycle_are_reported_when_parsed():
    sig = _body_check_sig()
    sig.define("A", ["a"], "P(a)")
    sig.define("B", ["a"], "A(a)")
    with pytest.warns(UserWarning, match="already declared"):
        sig.define("A", ["a"], "B(a)")
    with pytest.raises(ValueError, match="A -> B -> A"):
        sig.parse("A(u)")


def test_define_rejects_an_undeclared_symbol_in_the_body():
    sig = _body_check_sig()
    with pytest.raises(NameError, match="Definition 'D': its body uses 'Zzz'"):
        sig.define("D", ["a"], "Zzz(a)")


def test_define_warns_about_an_unused_parameter():
    sig = _body_check_sig()
    with pytest.warns(UserWarning, match=r"parameter\(s\) \['b'\] do not occur"):
        sig.define("D", ["a", "b"], "P(a)")


# ---------------------------------------------------------------------------
# A defined symbol has the denotation of the formula written out by hand.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, params, body, use, by_hand", [
    ("Both", ["a"], "P(a) & Q(a)", "Both(u) or Both(c)", "(P(u) & Q(u)) or (P(c) & Q(c))"),
    ("Imp", ["a", "b"], "P(a) -> Q(b)", "Imp(u, c) & Imp(c, u)", "(P(u) -> Q(c)) & (P(c) -> Q(u))"),
    ("Ex", ["a"], "exists u: R(a, u)", "forall u: Ex(u)", "forall u: exists u1: R(u, u1)"),
    ("Cap", ["phi"], "forall v: (phi & P(v))", "Cap(Q(v))", "forall v1: (Q(v) & P(v1))"),
    ("Swap", ["a", "b"], "R(b, a)", "Swap(u, v) & Swap(v, u)", "R(v, u) & R(u, v)"),
    ("Twice", ["a"], "f(f(a))", "P(Twice(Twice(u)))", "P(f(f(f(f(u)))))"),
    ("Always", ["phi"], "forall d: phi", "Always(P(x[d]))", "forall d: P(x[d])"),
    ("FNext", ["a"], "forall e | nx(d, e): P(a[e])", "forall d: FNext(x)", "forall d: forall e | nx(d, e): P(x[e])"),
    ("Sel", ["phi"], "phi[d=0]", "Sel(P(x[d]) & Q(x[d]))", "(P(x[d]) & Q(x[d]))[d=0]"),
])
def test_definition_matches_hand_expansion(name, params, body, use, by_hand):
    import torch

    from sltn import Interpretation, Type
    torch.manual_seed(0)
    sig = Signature("by_hand")
    sig.sort("S")
    sig.dimension("T")
    for n in ["d", "e"]:
        sig.structural_variable(n, "T")
    sig.variable("x", "S", dims=["T"])
    sig.variable("u", "S")
    sig.variable("v", "S")
    sig.constant("c", "S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    sig.predicate("R", ["S", "S"])
    sig.function("f", ["S"], "S")
    sig.structural_relation("nx", ["T", "T"])
    sig.define(name, params, body)

    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    interp["x"], interp["u"], interp["v"], interp["c"] = (
        torch.rand(3, 4, 1), torch.rand(3, 1), torch.rand(2, 1), torch.rand(1))
    interp["P"] = lambda a: torch.sigmoid(3 * a - 1)
    interp["Q"] = lambda a: torch.sigmoid(1 - 2 * a)
    interp["R"] = lambda a, b: torch.sigmoid(3 * (a - b))
    interp["f"] = lambda a: 1 - a
    days = torch.arange(4)
    interp["nx"] = (days.unsqueeze(1) + 1 == days.unsqueeze(0)).float()

    a, b = interp(use), interp(by_hand)
    assert a.axis_names == b.axis_names
    assert torch.allclose(a.value, b.value)


# ---------------------------------------------------------------------------
# Annotations on arguments (option A: the body's annotation names the axis)
# ---------------------------------------------------------------------------

def _axis_sig():
    sig = Signature("axes")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "S", dims=["T"])
    sig.variable("y", "S", dims=["T"])
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    sig.function("sm", ["S"], "S", input_dims=["T"], output_dims=["T"])
    sig.structural_relation("nx", ["T", "T"])
    return sig


def test_call_site_axis_is_not_captured_by_a_body_quantifier():
    sig = _axis_sig()
    sig.define("Some", ["a"], "exists t1: (P(a[t1]) & Q(y[t]))")
    assert repr(sig.parse("Some(x[t])")) == repr(sig.parse("exists t1: (P(x[t1]) & Q(y[t]))"))


def test_body_annotation_applies_to_a_compound_argument():
    sig = _axis_sig()
    sig.define("NextOf", ["a"], "forall t1 | nx(t, t1): P(a[t1])")
    phi = sig.parse("NextOf(sm(x[t])[t])")
    assert repr(phi) == repr(sig.parse("forall t1 | nx(t, t1): P(sm(x[t1])[t1])"))


def test_alias_of_a_parameter_follows_the_alias_rules():
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.predicate("R", ["S", "S"])
    sig.define("Cross", ["U"], "R(U, U') & R(U, U12)")
    assert repr(sig.parse("Cross(u)")) == repr(sig.parse("R(u, u') & R(u, u12)"))


def test_alias_of_a_parameter_needs_a_variable_argument():
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.predicate("R", ["S", "S"])
    sig.function("f", ["S"], "S")
    sig.define("Cross", ["U"], "R(U, U1)")
    with pytest.raises(TypeError, match="alias of parameter 'U'"):
        sig.parse("Cross(f(u))")

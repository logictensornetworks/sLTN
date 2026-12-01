"""Focused tests for sltn.parse.definitions: definition expansion edge cases not
already exercised indirectly via test_signature.py's `sig.define(...)` calls.
"""
import warnings

import pytest

from sltn import Signature
from sltn.fol.formula import KB, And, AtomicFormula, Or
from sltn.parse.tokenizer import base_name_of

# ---------------------------------------------------------------------------
# base_name_of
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
    assert base_name_of(name) == expected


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
    sig.define("Wrap", ["X[s]"], "Emb(X[s])[d]", output_axes=["d"])

    phi = sig.parse("Wrap(x[s1])[d1]")
    assert isinstance(phi, AtomicFormula)
    assert phi.structural_axes == ["d1"]
    assert phi.free_structural_variables == {"s1", "d1"}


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
    ("Always", ["phi[d]"], "forall d: phi", "Always(P(x[d]))", "forall d: P(x[d])"),
    ("FNext", ["a[e]"], "forall e | nx(d, e): P(a[e])", "forall d: FNext(x[e])[d]", "forall d: forall e | nx(d, e): P(x[e])"),
    ("Psi", ["a[d]"], "P(a[d]) -> (forall d, e | nx(d, e): (P(a[d]) -> Q(a[e])))", "Psi(x[e])",
     "P(x[e]) -> (forall d, e' | nx(d, e'): (P(x[d]) -> Q(x[e'])))"),
    ("Sel", ["phi[d]"], "phi[d=0]", "Sel(P(x[d]) & Q(x[d]))", "(P(x[d]) & Q(x[d]))[d=0]"),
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
    sig.define(name, params, body, output_axes=["d"] if name == "FNext" else None)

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
    sig.define("Some", ["a[t]", "b[t]"], "exists t1: (P(a[t1]) & Q(b[t]))")
    assert repr(sig.parse("Some(x[t], y[t])")) == repr(sig.parse("exists t1: (P(x[t1]) & Q(y[t]))"))
    assert repr(sig.parse("Some(x[t1], y[t1])")) == repr(sig.parse("exists t1': (P(x[t1']) & Q(y[t1]))"))


def test_body_annotation_applies_to_a_compound_argument():
    sig = _axis_sig()
    sig.define("NextOf", ["a[t1]"], "forall t1 | nx(t, t1): P(a[t1])", output_axes=["t"])
    phi = sig.parse("NextOf(sm(x[t])[t])[t]")
    assert repr(phi) == repr(sig.parse("forall t1 | nx(t, t1): P(sm(x[t1])[t1])"))


@pytest.mark.parametrize(("params", "body", "call", "expansion"), [
    (["U"], "exists U1: R(U, U1)", "D(u)", "exists u1: R(u, u1)"),               # bound
    (["U"], "exists U': R(U, U')", "D(u1)", "exists u1': R(u1, u1')"),           # alias of an alias
    (["x"], "exists x1: R(x, x1)", "D(u)", "exists u1: R(u, u1)"),               # the parameter shadows x
    (["U", "phi"], "exists U1: (R(U, U1) & phi)", "D(u, R(u1, u))",              # no capture
     "exists u1': (R(u, u1') & R(u1, u))"),
    (["U"], "exists U1: (R(U, U1) & D2(U1))", "D(u)",
     "exists u1: (R(u, u1) & (exists u11: R(u1, u11)))"),
])
def test_an_alias_of_a_parameter_is_the_alias_of_the_argument(params, body, call, expansion):
    sig = _axis_sig()            # declares x, which a parameter below shadows
    sig.variable("u", "S")
    sig.predicate("R", ["S", "S"])
    sig.define("D2", ["V"], "exists V1: R(V, V1)")
    sig.define("D", params, body)
    assert repr(sig.parse(call)) == repr(sig.parse(expansion))


def test_an_alias_of_a_parameter_with_axes_takes_its_axes():
    sig = _axis_sig()
    sig.structural_relation("nx2", ["T", "T"])
    sig.predicate("R", ["S", "S"])
    sig.define("D", ["a[t]"], "forall a1: (R(a[t], a1[t]) & R(a, a1))")
    phi = sig.parse("D(x[t5])")
    assert repr(phi) == repr(sig.parse("forall x1: (R(x[t5], x1[t5]) & R(x[t5], x1[t5]))"))


def test_an_alias_of_a_parameter_is_bound_in_the_body():
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.predicate("R", ["S", "S"])
    with pytest.raises(ValueError, match="'U1', an alias of the parameter 'U', occurs free"):
        sig.define("D", ["U"], "R(U, U1)")
    assert "D" not in sig.definitions


def test_a_parameter_is_never_an_alias_of_another_parameter():
    """With the parameters x and x1, x1 is a parameter; x12 is an alias of x1, x2 of x."""
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.variable("z", "S")
    sig.function("f", ["S"], "S")
    sig.predicate("R", ["S", "S"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # x1 is used, so no warning
        sig.define("D", ["x", "x1"], "R(x, x1)")
        sig.define("E", ["x", "x1"], "exists x12, x2: (R(x1, x12) & R(x, x2))")
    assert repr(sig.parse("D(f(u), z)")) == repr(sig.parse("R(f(u), z)"))
    assert repr(sig.parse("E(u, z)")) == repr(sig.parse("exists z2, u2: (R(z, z2) & R(u, u2))"))


def test_an_alias_of_a_parameter_needs_a_variable_argument():
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.constant("c", "S")
    sig.function("f", ["S"], "S")
    sig.predicate("R", ["S", "S"])
    sig.define("D", ["U"], "exists U1: R(U, U1)")
    for call in ["D(c)", "D(f(u))"]:
        with pytest.raises(ValueError, match="an alias of the parameter 'U', so the argument of 'U' must be a variable"):
            sig.parse(call)


# ---------------------------------------------------------------------------
# Closed bodies: the head names every free name of the body
# ---------------------------------------------------------------------------

def test_free_variable_of_the_body_must_be_a_parameter():
    sig = _axis_sig()
    sig.variable("u", "S")
    sig.predicate("R", ["S", "S"])
    with pytest.raises(ValueError, match=r"\['u'\] occur free in its body .* not parameters"):
        sig.define("WithU", ["a"], "R(a, u)")


def test_free_axis_left_by_the_body_is_reported_at_the_call():
    sig = _axis_sig()
    sig.define("Next", ["a[t1]"], "forall t1 | nx(t, t1): P(a[t1])")
    with pytest.raises(ValueError, match=r"In 'Next\(x\[t\]\)'.*leaves the axis/axes \['t'\] free"):
        sig.parse("Next(x[t])")


def test_axis_consumed_in_the_body_is_renamed_apart_from_the_call():
    sig = Signature("consumed")
    sig.sort("S")
    sig.dimension("V")
    sig.structural_variable("v", "V")
    sig.variable("x", "S")
    sig.variable("z", "S", dims=["V"])
    sig.constant("Tab", "Bool", dims=["V"])
    sig.function("Enc", ["S"], "Bool", output_dims=["V"])
    sig.predicate("Eq", ["Bool", "Bool"], input_dims=["V", "V"])
    sig.predicate("P", ["S"])
    sig.define("Match", ["a", "b"], "Eq(Enc(a)[v], Tab[v]) & b")
    phi = sig.parse("Match(x, P(z[v]))")
    assert repr(phi) == repr(sig.parse("Eq(Enc(x)[v'], Tab[v']) & P(z[v])"))
    assert phi.free_structural_variables == {"v"}


def test_error_in_an_expansion_names_the_call():
    sig = _axis_sig()
    sig.define("All", ["phi"], "forall t: phi")   # binds no axis of its argument
    with pytest.raises(ValueError, match=r"In 'All\(P\(x\[t\]\)\)', which expands to .*no effect"):
        sig.parse("All(P(x[t]))")


def test_shared_head_axis_must_be_named_once():
    sig = _axis_sig()
    sig.define("Same", ["a[t]", "b[t]"], "P(a[t]) & Q(b[t])")
    with pytest.raises(ValueError, match="both 't' and 't1'"):
        sig.parse("Same(x[t], y[t1])")


def test_axis_selected_in_an_argument_is_not_brought_by_the_call():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("S")
    sig.structural_variable("s", "S")
    sig.structural_variable("t", "S")
    sig.variable("x", "E", dims=["S"])
    sig.predicate("C", ["E"])
    sig.structural_relation("next", ["S", "S"])
    sig.define("Both", ["a", "b[s]"], "a & (exists t | next(s, t): C(b[t]))")
    phi = sig.parse("Both(C(x[t][t=0]), x[s])")
    assert repr(phi) == "(C(x[t][t=0]) ∧ (∃ t | next(s, t): C(x[t])))"


def test_leak_inside_a_renamed_argument_is_reported_even_if_the_caller_binds_it():
    sig = Signature("s")
    sig.sort("E")
    sig.dimension("T")
    sig.dimension("U")
    sig.structural_variable("t", "T")
    sig.structural_variable("u", "U")
    sig.variable("z", "E", dims=["T"])
    sig.predicate("P", ["E"], output_dims=["U"])
    sig.define("L", ["a[t]"], "P(a[t])[u]")
    sig.define("Id2", ["b[t]"], "exists t1: b[t1]")
    with pytest.raises(ValueError, match=r"In 'L\(z\[t5\]\)'.*leaves the axis/axes \['u'\]"):
        sig.parse("forall z: forall u: Id2(L(z[t5]))")

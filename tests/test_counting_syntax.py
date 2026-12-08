"""Counting quantifiers in formulas: ∃≥k, ∃≤k, ∃=k and ∃!, their parsing, their Logic keys and
their evaluation."""

import itertools

import pytest
import torch

import sltn
import sltn.interpretation.operators as ops
from sltn import Count, Exists, Interpretation, Logic, Signature

SEMANTICS = [ops.CountGodel(), ops.CountProbabilistic(), ops.CountLukasiewicz()]
RELATIONS = ("at_least", "at_most", "exactly")


@pytest.fixture
def sig():
    sig = Signature("count")
    sig.sort("A")
    sig.variable("x", "A")
    sig.variable("y", "A")
    sig.predicate("P", ["A"])
    sig.predicate("G", ["A"])
    sig.predicate("R", ["A", "A"])
    return sig


@pytest.fixture
def interp(sig):
    interp = Interpretation(sig)
    interp["A"] = sltn.Type("R1", shape=(1,))
    interp["x"] = torch.tensor([[0.9], [0.2], [0.7], [0.1], [0.6]])
    interp["y"] = torch.tensor([[0.5], [0.8], [0.3]])
    interp["P"] = lambda a: a
    interp["G"] = lambda a: (a > 0.15).float()
    interp["R"] = lambda a, b: a * b
    return interp


def _px(interp):
    return interp["x"][:, 0]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, relation, k, printed", [
    ("∃≥2 x: P(x)", "at_least", 2, "∃≥2 x: P(x)"),
    ("exists>=2 x: P(x)", "at_least", 2, "∃≥2 x: P(x)"),
    ("∃≤3 x: P(x)", "at_most", 3, "∃≤3 x: P(x)"),
    ("exists<=3 x: P(x)", "at_most", 3, "∃≤3 x: P(x)"),
    ("∃=0 x: P(x)", "exactly", 0, "∃=0 x: P(x)"),
    ("exists=12 x: P(x)", "exactly", 12, "∃=12 x: P(x)"),
    ("∃! x: P(x)", "exactly", 1, "∃! x: P(x)"),
    ("exists! x: P(x)", "exactly", 1, "∃! x: P(x)"),
    ("∃=1 x: P(x)", "exactly", 1, "∃! x: P(x)"),
    ("∃! x | G(x): P(x)", "exactly", 1, "∃! x | G(x): P(x)"),
    ("∃=2 x, y: R(x, y)", "exactly", 2, "∃=2 x, y: R(x, y)"),
    ("∃≥1 (x, y): R(x, y)", "at_least", 1, "∃≥1 (x, y): R(x, y)"),
])
def test_counting_quantifiers_parse_and_print_back(sig, text, relation, k, printed) -> None:
    f = sig.parse(text)
    assert isinstance(f, Count) and (f.relation, f.k) == (relation, k)
    assert repr(f) == printed
    assert repr(sig.parse(repr(f))) == printed


def test_counting_quantifier_binds_like_the_other_quantifiers(sig) -> None:
    f = sig.parse("∀ y: (∃! x: R(x, y) <=> ¬∃≥2 x: R(x, y))")
    # printed as ∃ is: a quantifier on the left of a connective is parenthesised
    assert repr(f) == "∀ y: ((∃! x: R(x, y)) ↔ ¬∃≥2 x: R(x, y))"
    assert repr(sig.parse("∀ y: (∃ x: R(x, y) <=> ¬∃ x: R(x, y))")) == "∀ y: ((∃ x: R(x, y)) ↔ ¬∃ x: R(x, y))"
    assert repr(sig.parse(repr(f))) == repr(f)
    assert isinstance(sig.parse("∃ x: P(x)"), Exists)
    assert isinstance(sig.parse("exists x: P(x)"), Exists)


@pytest.mark.parametrize("text", ["∃≥ x: P(x)", "∃=-1 x: P(x)", "exists<= x: P(x)", "∃ ≥2 x: P(x)",
                                  "∃≥1.5 x: P(x)", "∃!2 x: P(x)"])
def test_counting_quantifier_needs_an_integer_count(sig, text) -> None:
    with pytest.raises(ValueError):
        sig.parse(text)


def test_count_node_checks_its_arguments(sig) -> None:
    body = sig.parse("P(x)")
    for k in (-1, 1.5, True):
        with pytest.raises(ValueError, match="at least 0"):
            Count(["x"], body, relation="exactly", k=k)
    with pytest.raises(ValueError, match="relation"):
        Count(["x"], body, relation="more_than", k=1)


def test_counting_quantifier_checks_its_variables(sig) -> None:
    with pytest.raises(ValueError, match="never used"):
        sig.parse("∃≥2 x, y: P(x)")


def test_counting_quantifier_in_a_definition(sig, interp) -> None:
    sig.define("UniqueP", [], "∃! x: P(x)")
    sig.define("SomeR", ["a"], "∃≥2 x: R(x, a)")
    assert repr(sig.parse("UniqueP()")) == "∃! x: P(x)"
    # the bound x is renamed apart from the argument x
    f = sig.parse("∀ x: SomeR(x)")
    assert isinstance(f.formula, Count) and f.formula.k == 2 and f.formula.var_names != ["x"]
    assert torch.allclose(interp(f).value, interp("∀ x: ∃≥2 x1: R(x1, x)").value)


# ---------------------------------------------------------------------------
# Logic keys
# ---------------------------------------------------------------------------

def test_default_counting_semantics_is_probabilistic(interp) -> None:
    assert isinstance(interp.logic["#"], ops.CountProbabilistic)
    assert interp.logic["count"] is interp.logic["#"]
    assert interp.logic["#,x"] is interp.logic["#"]
    assert isinstance(Logic.classical().Count, ops.CountGodel)
    assert isinstance(Logic.classical().StructCount, ops.CountGodel)


def test_counting_semantics_per_variable_and_alias(sig, interp) -> None:
    godel = ops.CountGodel()
    interp.logic["#,x"] = godel
    assert interp.logic["#,x"] is godel
    assert interp.logic["#,x1"] is godel                 # an alias of x
    assert interp.logic["#,y"] is interp.logic["#"]
    assert interp.logic["∃,x"] is interp.logic["∃"]      # the existential of x is unchanged
    logic = Logic(VarAgg={"y": {"#": godel}}).with_defaults()
    assert logic.quantifier_op("count", "y") is godel


def test_counting_semantics_of_a_dimension() -> None:
    sig = Signature("days")
    sig.sort("S")
    sig.dimension("T", labels=list(range(20)))
    sig.dimension("U")
    sig.structural_variable("t", "T")
    sig.structural_variable("u", "U")
    interp = Interpretation(sig)
    assert isinstance(interp.logic["#,t"], ops.CountProbabilistic)
    assert isinstance(interp.logic["#,u"], ops.CountProbabilistic)
    assert interp.logic["#,T"] is interp.logic["#,t"]
    assert interp.logic["#,t"] is not interp.logic["#,u"]           # one per dimension
    interp.logic["#,t"] = ops.CountProbabilistic()
    assert isinstance(interp.logic["#,T"], ops.CountProbabilistic)
    interp.logic = Logic(StructCount=ops.CountGodel())
    assert isinstance(interp.logic["#,u"], ops.CountGodel)


def test_unknown_quantifier_key_lists_the_counting_key() -> None:
    with pytest.raises(KeyError, match="'#'"):
        Logic()["?,x"]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
@pytest.mark.parametrize("relation", RELATIONS)
def test_formula_value_is_the_semantics_of_the_count(interp, sem, relation) -> None:
    interp.logic["#"] = sem
    symbol = {"at_least": "≥", "at_most": "≤", "exactly": "="}[relation]
    for k in range(7):
        got = interp(f"∃{symbol}{k} x: P(x)").value
        assert torch.allclose(got, getattr(sem, relation)(_px(interp), k)), k


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_guard_leaves_out_instances(interp, sem) -> None:
    interp.logic["#"] = sem
    kept = _px(interp)[_px(interp) > 0.15]
    for k in range(4):
        assert torch.allclose(interp(f"∃={k} x | G(x): P(x)").value, sem.exactly(kept, k))
        assert torch.allclose(interp(f"∃≥{k} x | G(x): P(x)").value, sem.at_least(kept, k))


@pytest.mark.parametrize("relation, k, expected", [
    ("≥", 0, 1.0), ("≥", 1, 0.0), ("≤", 0, 1.0), ("≤", 2, 1.0), ("=", 0, 1.0), ("=", 1, 0.0)])
def test_empty_guard_counts_zero_instances(sig, interp, relation, k, expected) -> None:
    sig.predicate("Never", ["A"])
    interp["Never"] = lambda a: torch.zeros_like(a)
    assert interp(f"∃{relation}{k} x | Never(x): P(x)").value.item() == expected


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_several_variables_are_counted_jointly(interp, sem) -> None:
    interp.logic["#"] = sem
    pairs = (_px(interp)[:, None] * interp["y"][:, 0][None, :]).flatten()
    for k in (0, 1, 2, 5):
        assert torch.allclose(interp(f"∃={k} x, y: R(x, y)").value, sem.exactly(pairs, k))


def test_diagonal_group_counts_the_pairs_on_the_diagonal(sig, interp) -> None:
    interp["y"] = torch.tensor([[0.5], [0.8], [0.3], [0.9], [0.4]])
    diagonal = _px(interp) * interp["y"][:, 0]
    sem = interp.logic["#"]
    assert torch.allclose(interp("∃=2 (x, y): R(x, y)").value, sem.exactly(diagonal, 2))


def test_count_inside_another_quantifier_keeps_the_outer_axis(interp) -> None:
    r = interp("∃! x: R(x, y)")
    assert r.axis_names[0] == "y" and r.value.shape[0] == 3
    table = _px(interp)[:, None] * interp["y"][:, 0][None, :]          # (x, y)
    assert torch.allclose(r.value[..., 0] if r.value.dim() > 1 else r.value,
                          interp.logic["#"].exactly(table, 1, dim=0))


def test_variables_with_different_semantics_are_rejected(interp) -> None:
    interp.logic["#,x"] = ops.CountGodel()
    with pytest.raises(ValueError, match="counted jointly"):
        interp("∃=2 x, y: R(x, y)")
    interp.logic["#,y"] = interp.logic["#,x"]
    interp("∃=2 x, y: R(x, y)")


def test_variables_with_separate_instances_of_one_semantics_are_counted_jointly(interp) -> None:
    interp.logic["#,x"] = ops.CountGodel()
    interp.logic["#,y"] = ops.CountGodel()
    interp("∃=2 x, y: R(x, y)")


def test_classical_logic_counts_crisp_truth_values(interp) -> None:
    classical = interp.with_updates(logic=Logic.classical())
    # with the threshold 0.5, P holds for 0.9, 0.7 and 0.6
    for k, (least, most, exactly) in enumerate([(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)]):
        assert classical(f"∃≥{k} x: P(x)").value.item() == least, k
        assert classical(f"∃≤{k} x: P(x)").value.item() == most, k
        assert classical(f"∃={k} x: P(x)").value.item() == exactly, k


def test_counting_over_a_structural_variable() -> None:
    sig = Signature("days")
    sig.sort("S")
    sig.dimension("T", labels=list(range(4)))
    sig.structural_variable("t", "T")
    sig.variable("x", "S", dims=["T"])
    sig.predicate("Ill", ["S"], input_dims=["T"], output_dims=["T"])
    interp = Interpretation(sig)
    interp["S"] = sltn.Type("R1", shape=(1,))
    interp["x"] = torch.rand(3, 4, 1)
    interp["Ill"] = lambda v: v
    r = interp("∃≥2 t: Ill(x[t])[t]")
    sem = interp.logic["#,t"]
    assert torch.allclose(r.value.reshape(-1), sem.at_least(interp["x"][..., 0], 2, dim=1))


def test_default_at_least_decreases_with_the_count(interp) -> None:
    for formula in ("P(x)", "R(x, y)"):
        values = [interp(f"∃≥{k} x: {formula}").value for k in range(7)]
        assert all((a >= b).all() for a, b in itertools.pairwise(values))
        exactly = sum(interp(f"∃={k} x: {formula}").value for k in range(6))
        assert torch.allclose(exactly, torch.ones_like(exactly))


def test_gradient_reaches_the_counted_instances(sig) -> None:
    interp = Interpretation(sig)
    interp["A"] = sltn.Type("R1", shape=(1,))
    w = torch.tensor([0.3, 0.6, 0.2, 0.8], requires_grad=True)
    interp["x"] = torch.zeros(4, 1)
    interp["P"] = lambda a: w[:, None].expand_as(a)
    interp("∃! x: P(x)").value.sum().backward()
    assert torch.isfinite(w.grad).all() and (w.grad != 0).all()

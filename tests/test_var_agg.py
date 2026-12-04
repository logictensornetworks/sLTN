"""Aggregation operators set per variable, logic["∀,x"] / logic["∃,x"] for a variable x."""
import pytest
import torch

from sltn import Interpretation, Signature, Type
from sltn.interpretation import Logic
from sltn.interpretation.operators import (
    AggregAczelAlsinaDual,
    AggregMin,
    AggregPMean,
    AggregPMeanError,
)


@pytest.fixture
def sig():
    sig = Signature("vars")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "S")
    sig.variable("y", "S")
    sig.variable("k", "S")
    sig.predicate("P", ["S"])
    sig.predicate("R", ["S", "S"])
    return sig


def ground(interp):
    torch.manual_seed(0)
    interp["S"] = Type("S", shape=(1,))
    interp["x"] = torch.rand(4, 1)
    interp["y"] = torch.rand(3, 1)
    interp["k"] = torch.tensor([[0.0], [0.0], [0.95]])
    interp["P"] = lambda a: a
    interp["R"] = lambda a, b: a * b
    return interp


def test_a_variable_key_sets_the_quantifiers_over_that_variable_only(sig):
    i = ground(Interpretation(sig))
    op = AggregAczelAlsinaDual()
    i.logic["∃,k"] = op
    assert i.logic.VarAgg == {"k": {"exists": op}} and i.logic.StructAgg is None
    assert i.logic["∃,k"] is op and i.logic.quantifier_entry("exists", "k") is op
    assert i.logic["∃,x"] is i.logic.Exists                  # no entry: the operator over variables
    assert i.logic["∀,k"] is i.logic.Forall
    # ∃ k: one value at 0.95 makes it close to 0.95, while the mean over x is unchanged
    assert i("∃ k: P(k)").value.item() == pytest.approx(op(torch.tensor([0.0, 0.0, 0.95])).item())
    assert i("∃ x: P(x)").value.item() == pytest.approx(i.logic.Exists(i["x"].view(-1)).item(), rel=1e-4)


def test_an_alias_uses_the_entry_of_its_variable(sig):
    i = ground(Interpretation(sig))
    i.logic["∃,k1"] = AggregAczelAlsinaDual()                # set through an alias
    assert set(i.logic.VarAgg) == {"k"}
    assert i("∃ k1: P(k1)").value.item() == pytest.approx(i("∃ k: P(k)").value.item())
    assert i("∃ k1: P(k1)").value.item() > 0.9


def test_a_key_set_before_the_signature_is_resolved_once_it_is_attached(sig):
    logic = Logic()
    op = AggregMin()
    logic["∀,x"] = op                                        # no signature: x could be structural
    logic["∀,t"] = AggregPMean(p=3)
    i = Interpretation(sig, logic=logic)
    assert i.logic.VarAgg == {"x": {"forall": op}}
    assert set(i.logic.StructAgg) == {"t"}
    assert i.logic["∀,x"] is op and isinstance(i.logic["∀,T"], AggregPMean)


def test_structural_keys_are_unchanged(sig):
    i = Interpretation(sig)
    op = AggregPMean(p=3)
    i.logic["∀,t"] = op
    assert i.logic.VarAgg is None and i.logic["∀,T"] is op


def test_different_operators_in_one_quantifier_are_nested_last_variable_innermost(sig):
    i = ground(Interpretation(sig))
    i.logic["∀,y"] = AggregMin()
    x, y = i["x"].view(-1), i["y"].view(-1)
    inner = (x[:, None] * y[None, :]).min(dim=1).values      # ∀ y: min, for every x
    expected = i.logic.Forall(inner, dim=0)                  # ∀ x: the default ∀ over variables
    assert i("∀ x, y: R(x, y)").value.item() == pytest.approx(expected.item(), rel=1e-5)
    assert i("∀ x, y: R(x, y)").value.item() == pytest.approx(i("∀ x: ∀ y: R(x, y)").value.item(), rel=1e-5)


def test_nested_operators_with_a_guard_leave_out_outer_instances_without_inner_ones(sig):
    sig.predicate("G", ["S", "S"])
    i = ground(Interpretation(sig))
    i["x"] = torch.tensor([[0.1], [0.2], [0.8], [0.9]])
    i["y"] = torch.tensor([[0.1], [0.5], [0.95]])
    i["G"] = lambda a, b: (a + b > 1.1).float()            # x = 0.1 has no y in the guard
    i.logic["∀,y"] = AggregMin()
    x, y = i["x"].view(-1), i["y"].view(-1)
    guard = (x[:, None] + y[None, :] > 1.1).float()
    body = x[:, None] * y[None, :]
    inner = torch.where(guard > 0, body, torch.ones_like(body)).min(dim=1).values
    kept = guard.amax(dim=1) > 0
    assert not kept[0] and kept[1:].all()
    expected = i.logic.Forall(inner[kept], dim=0)
    assert i("∀ x, y | G(x, y): R(x, y)").value.item() == pytest.approx(expected.item(), rel=1e-4)


def test_a_diagonal_group_takes_the_entry_of_its_variable_and_rejects_a_conflict(sig):
    i = ground(Interpretation(sig))
    i["y"] = torch.rand(4, 1)                                # one axis for x and y
    op = AggregPMeanError(p=4)
    i.logic["∀,y"] = op
    pairs = (i["x"] * i["y"]).view(-1)
    assert i("∀ (x, y): R(x, y)").value.item() == pytest.approx(op(pairs).item(), rel=1e-5)
    i.logic["∀,x"] = AggregMin()
    with pytest.raises(ValueError, match="share one axis"):
        i("∀ (x, y): R(x, y)")


def test_a_classical_logic_replaces_the_entries(sig):
    i = ground(Interpretation(sig))
    i.logic["∃,k"] = AggregAczelAlsinaDual()
    i.logic = Logic.classical()
    assert i.logic.VarAgg is None and isinstance(i.logic["∃,k"], type(i.logic.Exists))


def test_repr_lists_the_entries(sig):
    i = Interpretation(sig)
    i.logic["∃,k"] = AggregAczelAlsinaDual()
    assert "(∃ k) : AggregAczelAlsinaDual" in repr(i.logic)


def test_two_names_of_one_dimension_or_variable_update_one_entry(sig):
    logic = Logic()
    logic["∀,t"] = AggregMin()                               # no signature: kept under 't'
    i = Interpretation(sig, logic=logic)
    op = AggregPMean(p=3)
    i.logic["∀,T"] = op                                      # the same dimension, under its own name
    assert i.logic.StructAgg == {"t": {"forall": op}} and i.logic["∀,t1"] is op
    i.logic["∃,k"] = AggregMin()
    i.logic["∃,k1"] = op                                     # an alias of k
    assert i.logic.VarAgg == {"k": {"exists": op}}

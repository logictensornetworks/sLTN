"""Unit tests for the exact (non-smoothed) fuzzy operators."""

import pytest
import torch

from sltn.interpretation.operators import (
    AndLuk,
    ImpliesGodel,
    ImpliesGoguen,
    ImpliesLuk,
    OrLuk,
)

# ---------------------------------------------------------------------------
# Operators carry no smoothing options
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [ImpliesGodel, ImpliesGoguen, AndLuk, OrLuk, ImpliesLuk])
@pytest.mark.parametrize("kw", ["smooth", "beta", "smoothing_method"])
def test_operators_reject_smoothing_options(cls, kw):
    with pytest.raises(TypeError):
        cls(**{kw: 1})


def test_godel_and_goguen_are_exact():
    v = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    x, y = torch.meshgrid(v, v, indexing="ij")
    godel = torch.where(x <= y, torch.ones_like(x), y)
    assert torch.equal(ImpliesGodel()(x, y), godel)
    r = ImpliesGoguen()(x, y)
    assert torch.all(r[x <= y] == 1.0)
    assert torch.allclose(r[x > y], (y / x)[x > y], atol=1e-5)


def test_stable_lukasiewicz_is_exact_up_to_pi0():
    zero, half, one = torch.tensor(0.0), torch.tensor(0.5), torch.tensor(1.0)
    assert AndLuk()(zero, zero) == 0.0
    assert AndLuk()(half, half) < 1e-5
    assert torch.isclose(AndLuk()(one, torch.tensor(0.75)), torch.tensor(0.75), atol=1e-5)
    assert torch.isclose(ImpliesLuk()(zero, zero), one, atol=1e-5)


def test_stable_lukasiewicz_gradient_is_finite():
    x = torch.rand(50, requires_grad=True)
    y = torch.rand(50, requires_grad=True)
    AndLuk()(x, y).sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()



# ---------------------------------------------------------------------------
# Stable Łukasiewicz operators
# ---------------------------------------------------------------------------

def test_stable_lukasiewicz_operators_stay_in_unit_interval():
    """Stable Łukasiewicz operators remain strictly within [0, 1] across the unit grid."""
    from sltn.interpretation.operators import AndLuk, ImpliesLuk, OrLuk
    v = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    x, y = torch.meshgrid(v, v, indexing="ij")
    for op in (AndLuk(stable=True), OrLuk(stable=True), ImpliesLuk(stable=True)):
        r = op(x, y)
        assert torch.all((r >= 0.0) & (r <= 1.0)), op
    one, zero = torch.tensor(1.0), torch.tensor(0.0)
    assert AndLuk(stable=True)(one, one) == 1.0
    assert OrLuk(stable=True)(zero, zero) == 0.0
    assert ImpliesLuk(stable=True)(one, zero) == 0.0


def test_stable_lukasiewicz_and_in_a_formula_with_crisp_values():
    """Crisp {0, 1} predicate values evaluated under stable Łukasiewicz satisfy Bool constraints."""
    from sltn import Interpretation, Signature, Type
    from sltn.interpretation import Logic
    from sltn.interpretation.operators import AndLuk, ImpliesLuk, OrLuk
    sig = Signature("luk")
    sig.sort("S"); sig.variable("x", "S")
    sig.predicate("A", ["S"]); sig.predicate("B", ["S"])
    i = Interpretation(sig)
    i.logic = Logic(And=AndLuk(stable=True), Or=OrLuk(stable=True), Implies=ImpliesLuk(stable=True))
    i["S"] = Type("S", shape=(1,), axis_names=["feat"])
    i["x"] = torch.rand(4, 1)
    i["A"] = lambda a: torch.ones_like(a)
    i["B"] = lambda a: torch.ones_like(a)
    assert torch.all(i("A(x) & B(x)").value == 1.0)
    assert torch.all(i("A(x) -> B(x)").value <= 1.0)


# ---------------------------------------------------------------------------
# Small connective issues
# ---------------------------------------------------------------------------

def test_not_godel_preserves_dtype():
    from sltn.interpretation.operators import NotGodel
    x = torch.tensor([0.0, 0.5], dtype=torch.float64)
    assert NotGodel()(x).dtype == torch.float64


def test_lukasiewicz_reprs_are_complete():
    assert repr(AndLuk()) == "AndLuk(stable=True, eps=1e-06)"
    assert repr(ImpliesLuk()) == "ImpliesLuk(stable=True, eps=1e-06)"

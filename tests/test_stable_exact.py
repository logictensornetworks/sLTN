"""Stable operators: exact values and the gradients of the shifted formula."""
import itertools

import pytest
import torch

import sltn
import sltn.interpretation.operators as ops
from sltn import Interpretation, Logic, Signature

BINARY = {
    "AndProd": ops.AndProd(),
    "AndAczelAlsina": ops.AndAczelAlsina(p=2),
    "AndPMean p=0.5": ops.AndPMean(p=0.5),
    "AndCos": ops.AndCos(),
    "AndLuk": ops.AndLuk(),
    "OrProbSum": ops.OrProbSum(),
    "OrAczelAlsina": ops.OrAczelAlsina(p=2),
    "ImpliesReichenbach": ops.ImpliesReichenbach(),
    "ImpliesGoguen": ops.ImpliesGoguen(),
    "ImpliesLuk": ops.ImpliesLuk(),
    "EquivSimilarity p=0.5": ops.EquivSimilarity(p=0.5),
}
AGGREGATORS = {
    "AggregProd": ops.AggregProd(),
    "AggregProbSum": ops.AggregProbSum(),
    "AggregAczelAlsina": ops.AggregAczelAlsina(p=2),
    "AggregAczelAlsinaDual": ops.AggregAczelAlsinaDual(p=2),
    "AggregGeometricMean": ops.AggregGeometricMean(),
    "AggregPMean p=2": ops.AggregPMean(p=2),
    "AggregPMean p=0.5": ops.AggregPMean(p=0.5),
    "AggregPMeanError p=2": ops.AggregPMeanError(p=2),
}
# Classical value of the faithful operators on crisp arguments.
CLASSICAL_BINARY = {
    "AndProd": lambda a, b: a and b, "AndAczelAlsina": lambda a, b: a and b,
    "AndCos": lambda a, b: a and b,
    "AndLuk": lambda a, b: a and b, "OrProbSum": lambda a, b: a or b,
    "OrAczelAlsina": lambda a, b: a or b, "ImpliesReichenbach": lambda a, b: (not a) or b,
    "ImpliesGoguen": lambda a, b: (not a) or b, "ImpliesLuk": lambda a, b: (not a) or b,
    "EquivSimilarity p=0.5": lambda a, b: a == b,
}
CLASSICAL_AGGREGATORS = {
    "AggregProd": all, "AggregAczelAlsina": all, "AggregGeometricMean": all,
    "AggregProbSum": any, "AggregAczelAlsinaDual": any,
}


@pytest.mark.parametrize("name", CLASSICAL_BINARY)
def test_crisp_arguments_give_the_classical_value(name):
    op = BINARY[name]
    for a, b in itertools.product((0.0, 1.0), repeat=2):
        got = op(torch.tensor([a]), torch.tensor([b])).item()
        assert got == float(CLASSICAL_BINARY[name](bool(a), bool(b))), (a, b, got)


@pytest.mark.parametrize("name", CLASSICAL_AGGREGATORS)
def test_crisp_arguments_give_the_classical_quantifier(name):
    op = AGGREGATORS[name]
    for values in itertools.product((0.0, 1.0), repeat=3):
        got = op(torch.tensor(values), dim=0).item()
        assert got == float(CLASSICAL_AGGREGATORS[name](map(bool, values))), (values, got)


# The operators with a stabilised formula of their own; the duals (∨, Reichenbach) take
# theirs from their conjunction, and Łukasiewicz needs none.
OWN_FORMULA = {name: op for name, op in BINARY.items() if hasattr(op, "_formula")}


@pytest.mark.parametrize("name", OWN_FORMULA)
def test_binary_value_is_exact_and_gradient_is_that_of_the_shifted_formula(name):
    op = OWN_FORMULA[name]
    extra = {"p": op.p} if isinstance(op, ops.AndPMean) else {}
    torch.manual_seed(0)
    x = torch.rand(50, dtype=torch.float64, requires_grad=True)
    y = torch.rand(50, dtype=torch.float64, requires_grad=True)
    out = op(x, y)
    assert torch.allclose(out.detach(), op._formula(x, y, **extra, stable=False).detach(), rtol=1e-12, atol=1e-15)
    gx, gy = torch.autograd.grad(out.sum(), (x, y))
    sx, sy = torch.autograd.grad(op._formula(x, y, **extra, stable=True).sum(), (x, y))
    assert torch.allclose(gx, sx) and torch.allclose(gy, sy)


@pytest.mark.parametrize("name", BINARY)
def test_binary_is_finite_at_0_and_1(name):
    op = BINARY[name]
    grid = torch.tensor([0.0, 1.0, 0.5])
    x, y = torch.meshgrid(grid, grid, indexing="ij")
    x, y = x.reshape(-1).requires_grad_(), y.reshape(-1).requires_grad_()
    out = op(x, y)
    gx, gy = torch.autograd.grad(out.sum(), (x, y))
    assert torch.isfinite(out).all() and torch.isfinite(gx).all() and torch.isfinite(gy).all()
    assert ((out >= 0) & (out <= 1)).all()


@pytest.mark.parametrize("name", AGGREGATORS)
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_aggregator_is_finite_at_0_and_1(name, masked):
    op = AGGREGATORS[name]
    xs = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.5], [0.0, 0.3, 1.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 0.0, 0.5], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]) if masked else None
    out = op(xs, dim=1, mask=mask)
    (g,) = torch.autograd.grad(out.sum(), xs)
    assert torch.isfinite(out).all() and torch.isfinite(g).all()
    assert ((out >= 0) & (out <= 1)).all()


def _shifted(op, xs):
    """The shifted formula of *op* over the last dim of *xs*, that of its ∀ for a dual."""
    if isinstance(op, ops.AggregDual):
        return 1 - _shifted(op.agg_op, 1 - xs)
    return op._formula(xs, 1, False, None, stable=True)


@pytest.mark.parametrize("name", AGGREGATORS)
def test_aggregator_value_is_exact_and_gradient_is_that_of_the_shifted_formula(name):
    op = AGGREGATORS[name]
    torch.manual_seed(0)
    xs = torch.rand(4, 30, dtype=torch.float64, requires_grad=True)
    out = op(xs, dim=1)
    assert torch.allclose(out.detach(), op(xs, dim=1, stable=False).detach(), rtol=1e-12, atol=1e-15)
    (g,) = torch.autograd.grad(out.sum(), xs)
    (s,) = torch.autograd.grad(_shifted(op, xs).sum(), xs)
    assert torch.allclose(g, s)


def test_false_guard_with_a_quantifier_is_empty():
    # ∃ y: R(x, y) is false for every x, so the guard selects no x and ∀ is 1.
    sig = Signature("guard")
    sig.sort("D")
    sig.variable("x", "D")
    sig.variable("y", "D")
    sig.predicate("R", ["D", "D"])
    sig.predicate("P", ["D"])
    interp = Interpretation(sig)
    interp["D"] = sltn.Type("D", shape=(1,))
    interp["x"] = torch.zeros(4, 1)
    interp["y"] = torch.zeros(3, 1)
    interp["R"] = lambda a, b: torch.zeros(*torch.broadcast_shapes(a.shape[:-1], b.shape[:-1]), 1)
    interp["P"] = lambda a: torch.full((*a.shape[:-1], 1), 0.2)
    for logic in (Logic().with_defaults(), Logic(Forall=ops.AggregAczelAlsina(p=2)).with_defaults()):
        interp.logic = logic
        assert interp("∀ x | (∃ y: R(x, y)): P(x)").value.item() == 1.0
        assert interp("∃ x | (∃ y: R(x, y)): P(x)").value.item() == 0.0


@pytest.mark.parametrize("eps", [1e-6, 1e-9, 1e-12, 1e-16])
def test_the_cosine_t_norm_has_a_finite_gradient_at_1_for_a_small_eps(eps):
    # The shift acts on 1 - x, which float32 represents near 0 for any small eps.
    x = torch.tensor([1.0, 1.0, 0.9, 0.0], requires_grad=True)
    y = torch.tensor([1.0, 0.5, 0.9, 1.0], requires_grad=True)
    op = ops.AndCos(eps=eps)
    out = op(x, y)
    assert torch.allclose(out, ops.AndCos(stable=False)(x, y))
    gx, gy = torch.autograd.grad(out.sum(), (x, y))
    assert torch.isfinite(gx).all() and torch.isfinite(gy).all()


def test_the_default_eps_keeps_the_gradients_finite():
    xs = torch.tensor([[0.0, 1.0, 0.5], [0.0, 0.0, 0.0], [1e-30, 1.0, 1.0]], requires_grad=True)
    for op in (ops.AggregPMean(p=0.5), ops.AggregSchweizerSklar(p=0.5), ops.AggregSchweizerSklar(p=0),
               ops.AggregGeometricMean(), ops.AggregPMeanError(p=0.5), ops.AggregAczelAlsina(p=2)):
        (g,) = torch.autograd.grad(op(xs, dim=1).sum(), xs)
        assert torch.isfinite(g).all(), op
    for op in (ops.AndCos(), ops.ImpliesGoguen(), ops.AndPMean(p=0.5)):
        x = torch.tensor([0.0, 1.0, 0.0, 1.0], requires_grad=True)
        y = torch.tensor([0.0, 0.0, 1.0, 1.0], requires_grad=True)
        gx, gy = torch.autograd.grad(op(x, y).sum(), (x, y))
        assert torch.isfinite(gx).all() and torch.isfinite(gy).all(), op


def test_negative_p_is_rejected():
    for op in (ops.AggregPMean(p=-1), ops.AggregSchweizerSklar(p=-2)):
        with pytest.raises(ValueError, match="at least 0"):
            op(torch.rand(3))
    for op in (ops.AggregPMeanError(p=-1), ops.AggregYager(p=0)):
        with pytest.raises(ValueError, match="above 0"):
            op(torch.rand(3))
    with pytest.raises(ValueError, match="above 0"):
        ops.AndPMean(p=-1)(torch.rand(3), torch.rand(3))


@pytest.mark.parametrize("name", OWN_FORMULA)
def test_stable_shifted_gives_the_shifted_formula(name):
    op = OWN_FORMULA[name]
    extra = {"p": op.p} if isinstance(op, ops.AndPMean) else {}
    x = torch.tensor([0.0, 1.0, 0.3], requires_grad=True)
    y = torch.tensor([1.0, 0.0, 0.6], requires_grad=True)
    out = op(x, y, stable="shifted")
    expected = op._formula(x, y, **extra, stable=True)
    assert torch.equal(out, expected)
    gx, gy = torch.autograd.grad(out.sum(), (x, y))
    sx, sy = torch.autograd.grad(expected.sum(), (x, y))
    assert torch.equal(gx, sx) and torch.equal(gy, sy)


@pytest.mark.parametrize("name", AGGREGATORS)
def test_stable_shifted_aggregator_gives_the_shifted_formula(name):
    op = AGGREGATORS[name]
    xs = torch.tensor([[0.0, 1.0, 0.5], [0.2, 0.9, 0.4]])
    assert torch.equal(op(xs, dim=1, stable="shifted"), _shifted(op, xs))


def test_stable_shifted_as_a_setting():
    op = ops.AndProd(stable="shifted", eps=1e-6)
    assert op(torch.tensor(0.0), torch.tensor(1.0)).item() == pytest.approx(1e-6)
    assert ops.AndProd(eps=1e-6)(torch.tensor(0.0), torch.tensor(1.0)).item() == 0.0

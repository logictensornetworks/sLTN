"""Tests for the equalities of types: the operators and the grounding of equality predicates."""
import pytest
import torch

import sltn
from sltn import Interpretation, Signature, Type
from sltn.interpretation import operators as ops

torch.manual_seed(0)


def _simplex(*shape):
    return torch.softmax(3 * torch.randn(*shape, dtype=torch.float64), -1)


# Each equality, the t-norm it is transitive for, and how to draw values.
EQUALITIES = {
    "Laplacian": (ops.EqualityLaplacian(alpha=2.), ops.AndProd(stable=False), lambda *s: torch.randn(*s, dtype=torch.float64)),
    "Gaussian": (ops.EqualityGaussian(sigma=.7), ops.AndCos(stable=False), lambda *s: torch.randn(*s, dtype=torch.float64)),
    "SimplexCosine": (ops.EqualitySimplexCosine(), ops.AndCos(stable=False), _simplex),
}


@pytest.mark.parametrize("name", EQUALITIES)
def test_equality_is_a_fuzzy_equality(name):
    eq, tnorm, draw = EQUALITIES[name]
    x, y, z = draw(20000, 5), draw(20000, 5), draw(20000, 5)
    assert eq(x, y).shape == (20000, 1)
    assert torch.allclose(eq(x, x), torch.ones(20000, 1, dtype=torch.float64))
    assert torch.allclose(eq(x, y), eq(y, x))
    assert ((eq(x, y) >= 0) & (eq(x, y) <= 1)).all()
    assert (tnorm(eq(x, y), eq(y, z)) <= eq(x, z) + 1e-9).all()


def test_gaussian_and_bhattacharyya_are_not_product_transitive():
    for name in ("Gaussian", "SimplexCosine"):
        eq, _, draw = EQUALITIES[name]
        x, y, z = draw(20000, 5), draw(20000, 5), draw(20000, 5)
        assert (eq(x, y) * eq(y, z) > eq(x, z) + 1e-3).any()


@pytest.mark.parametrize("name", EQUALITIES)
def test_equality_gradient_is_finite_at_equal_values(name):
    eq, _, draw = EQUALITIES[name]
    x = draw(4, 5)
    x[0] = torch.tensor([1., 0., 0., 0., 0.], dtype=torch.float64)   # zeros on the simplex
    x.requires_grad_()
    eq(x, x.detach()).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_scales_must_be_positive():
    with pytest.raises(ValueError, match="alpha"):
        ops.EqualityLaplacian(alpha=0.)(torch.zeros(1, 2), torch.zeros(1, 2))
    with pytest.raises(ValueError, match="sigma"):
        ops.EqualityGaussian(sigma=-1.)(torch.zeros(1, 2), torch.zeros(1, 2))


def _classes(equality, class_type=None):
    sig = Signature("eq")
    sig.sort("Image")
    sig.sort("Class")
    sig.variable("x", "Image")
    sig.variable("y", "Image")
    sig.function("class_of", ["Image"], "Class")
    sig.predicate("=c", ["Class", "Class"], infix=True, equality=True)
    interp = Interpretation(sig, Image=Type("Image", shape=(4,)),
                            Class=class_type or sltn.categorical_type("Class", 3, equality=equality),
                            x=torch.rand(5, 4), y=torch.rand(6, 4))
    interp["class_of"] = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Softmax(-1))
    return sig, interp


def test_equality_predicate_uses_the_equality_of_its_type():
    sig, interp = _classes(ops.EqualitySimplexCosine())
    value = interp("forall x, y: class_of(x) =c class_of(y)").value
    p, q = interp["class_of"](interp["x"]), interp["class_of"](interp["y"])
    expected = interp.logic.Forall(torch.sqrt(p[:, None] * q[None]).sum(-1), dim=(0, 1))
    assert torch.allclose(value, expected)
    assert interp("forall x: class_of(x) =c class_of(x)").value.item() == pytest.approx(1.)
    assert "equality" in sig.predicates["=c"].sig_line()
    assert "(equality of type Class)" in repr(interp)


def test_a_grounding_of_the_equality_predicate_takes_precedence():
    _, interp = _classes(ops.EqualitySimplexCosine())
    interp["=c"] = lambda a, b: (a * b).sum(-1, keepdim=True)
    p = interp["class_of"](interp["x"])
    assert torch.allclose(interp("class_of(x) =c class_of(x)").value.squeeze(), (p * p).sum(-1))


def test_equality_predicate_without_grounding_or_type_equality_raises():
    _, interp = _classes(None, class_type=Type("Class", shape=(3,)))
    with pytest.raises(RuntimeError, match="has no equality"):
        interp("forall x: class_of(x) =c class_of(x)")


def test_equality_predicate_needs_two_arguments_of_one_sort():
    sig, _ = _classes(None)
    with pytest.raises(ValueError, match="same sort"):
        sig.predicate("same", ["Class", "Image"], equality=True)
    with pytest.raises(ValueError, match="same sort"):
        sig.predicate("same", ["Class"], equality=True)


def test_equality_of_a_type_with_several_feature_axes():
    sig = Signature("eq")
    sig.sort("Grid")
    sig.variable("u", "Grid")
    sig.variable("v", "Grid")
    sig.predicate("same", ["Grid", "Grid"], equality=True)
    u, v = torch.randn(3, 2, 4), torch.randn(5, 2, 4)
    interp = Interpretation(sig, Grid=Type("Grid", shape=(2, 4), equality=ops.EqualityGaussian()), u=u, v=v)
    value = interp("same(u, v)").value.squeeze()
    expected = torch.exp(-((u[:, None] - v[None]) ** 2).sum((-2, -1)))
    assert torch.allclose(value, expected)


def test_basic_types_have_default_equalities():
    assert isinstance(sltn.categorical_type("C", 3).equality, ops.EqualitySimplexCosine)
    assert Type("T", shape=(2,)).equality is None
    x, y, z = (torch.rand(20000, 1, dtype=torch.float64) for _ in range(3))
    cases = [  # type, values, t-norm it is transitive for
        (sltn.Bool, (x, y, z), ops.AndLuk()),
        (sltn.Real, (10 * x - 5, 10 * y - 5, 10 * z - 5), ops.AndProd(stable=False)),
        (sltn.PositiveReal, (x + .01, y + .01, z + .01), ops.AndProd(stable=False)),
        (sltn.Complex, (torch.complex(x, y), torch.complex(y, z), torch.complex(z, x)), ops.AndProd(stable=False)),
    ]
    for typ, (a, b, c), tnorm in cases:
        eq = typ.equality
        assert torch.allclose(eq(a, a), torch.ones_like(x)), typ.name
        assert torch.allclose(eq(a, b), eq(b, a)), typ.name
        assert ((eq(a, b) >= 0) & (eq(a, b) <= 1)).all(), typ.name
        assert (tnorm(eq(a, b), eq(b, c)) <= eq(a, c) + 1e-9).all(), typ.name
    crisp = torch.tensor([[0., 1.], [1., 0.]])
    assert torch.equal(sltn.Bool.equality(crisp, torch.tensor([[0., 1.], [0., 0.]])), torch.tensor([[1.], [0.]]))
    i, j = torch.tensor([[3], [4]]), torch.tensor([[3], [5]])
    assert torch.equal(sltn.Int.equality(i, j), torch.tensor([[1.], [0.]]))
    assert sltn.PositiveReal.equality(torch.tensor([[2.]]), torch.tensor([[8.]])).item() == pytest.approx(.25)


def test_product_type_combines_the_base_equality_by_the_product():
    grid = sltn.product_type(sltn.Real, (2, 3))
    u, v = torch.randn(4, 2, 3, 1), torch.randn(4, 2, 3, 1)
    value = grid.equality(u.flatten(-3), v.flatten(-3))
    assert torch.allclose(value, torch.exp(-(u - v).abs().sum((-3, -2, -1)))[:, None])
    assert sltn.product_type(Type("T", shape=(2,)), (3,)).equality is None
    sig = Signature("eq")
    sig.sort("Grid")
    sig.variable("g", "Grid")
    sig.predicate("same", ["Grid", "Grid"], equality=True)
    interp = Interpretation(sig, Grid=grid, g=u)
    assert torch.allclose(interp("same(g, g)").value, torch.ones(4))

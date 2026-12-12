"""Tests for the equalities of types: the operators and the grounding of equality predicates."""
import math
import pickle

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
    "Cosine": (ops.EqualityCosine(), ops.AndCos(stable=False),
               lambda *s: torch.nn.functional.normalize(torch.randn(*s, dtype=torch.float64), dim=-1)),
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
    for name in ("Gaussian", "SimplexCosine", "Cosine"):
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


def test_categorical_equality_against_predictions_and_labels():
    sig = Signature("eq")
    sig.sort("Image")
    sig.sort("Class")
    sig.variable("x", "Image")
    sig.variable("y", "Image")
    sig.variable("c", "Class")
    sig.function("class_of", ["Image"], "Class")
    interp = Interpretation(sig, Image=Type("Image", shape=(4,)), Class=sltn.categorical_type("Class", 3),
                            x=torch.rand(5, 4), y=torch.rand(6, 4), c=torch.eye(3))
    interp["class_of"] = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Softmax(-1))
    p, q = interp["class_of"](interp["x"]), interp["class_of"](interp["y"])
    value = interp("forall x, y: class_of(x) = class_of(y)").value
    assert torch.allclose(value, interp.logic.Forall(torch.sqrt(p[:, None] * q[None]).sum(-1), dim=(0, 1)))
    assert interp("forall x: class_of(x) = class_of(x)").value.item() == pytest.approx(1.)
    # Against a one-hot label, the square root of the truth value of the label.
    assert torch.allclose(interp("class_of(x) = c").value.squeeze(-1), p.sqrt().T, atol=1e-6)


def test_equality_of_a_type_with_several_feature_axes():
    sig = Signature("eq")
    sig.sort("Grid")
    sig.variable("u", "Grid")
    sig.variable("v", "Grid")
    u, v = torch.randn(3, 2, 4), torch.randn(5, 2, 4)
    interp = Interpretation(sig, Grid=Type("Grid", shape=(2, 4), equality=ops.EqualityGaussian()), u=u, v=v)
    value = interp("u = v").value.squeeze()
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


def test_product_type_combines_the_base_equality_by_the_geometric_mean():
    grid = sltn.product_type(sltn.Real, (2, 3))
    u, v = torch.randn(4, 2, 3, 1), torch.randn(4, 2, 3, 1)
    value = grid.equality(u.flatten(-3), v.flatten(-3))
    assert torch.allclose(value, torch.exp(-(u - v).abs().mean((-3, -2, -1)))[:, None])
    # Classical on crisp values: one differing element makes the arrays unequal.
    ints = sltn.product_type(sltn.Int, (3,))
    assert ints.equality(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2, 4]])).item() == 0.
    assert ints.equality(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2, 3]])).item() == 1.
    # Independent of the number of elements, and product-transitive for reals.
    long = sltn.product_type(sltn.Real, (512,))
    x = torch.randn(1, 512, 1)
    assert long.equality(x.flatten(-2), (x + .1).flatten(-2)).item() == pytest.approx(math.exp(-.1), rel=1e-5)
    x, y, z = (torch.randn(5000, 8, dtype=torch.float64) for _ in range(3))
    reals = sltn.product_type(sltn.Real, (8,)).equality
    assert (reals(x, y) * reals(y, z) <= reals(x, z) + 1e-9).all()
    assert sltn.product_type(Type("T", shape=(2,)), (3,)).equality is None
    sig = Signature("eq")
    sig.sort("Grid")
    sig.variable("g", "Grid")
    interp = Interpretation(sig, Grid=grid, g=u)
    assert torch.allclose(interp("g = g").value, torch.ones(4))


def _points():
    sig = Signature("eq")
    sig.sort("P")
    sig.variable("x", "P")
    sig.variable("y", "P")
    sig.variable("v", "Real")
    sig.function("f", ["P"], "P")
    sig.predicate("A", ["P"])
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.predicate("B", ["P"], output_dims=["T"])
    interp = Interpretation(sig, P=Type("P", shape=(2,), equality=ops.EqualityLaplacian()),
                            x=torch.rand(3, 2), y=torch.rand(4, 2), v=torch.rand(5, 1))
    interp["f"] = lambda a: a.flip(-1)
    interp["A"] = lambda a: a[..., :1]
    return sig, interp


def test_builtin_equality_parses_between_terms_of_one_sort():
    sig, _ = _points()
    atom = sig.parse("f(x) = y")
    assert atom.symbol is sig.equality_predicate("P") and atom.symbol.infix
    assert "=" not in sig.predicates
    # Precedence: below infix functions, above the connectives; not chainable.
    assert str(sig.parse("x = y & A(x)")) == str(sig.parse("(x = y) & A(x)"))
    with pytest.raises(ValueError, match="can't be chained"):
        sig.parse("x = y = x")
    with pytest.raises(TypeError, match="same sort"):
        sig.parse("x = v")
    # Counting and selection keep their meaning.
    assert "∃=2" in str(sig.parse("∃=2 x: A(x)"))
    assert str(sig.parse("B(x)[t][t=0] = B(y)[t][t=-1]")).count("=") == 3


def test_builtin_equality_uses_the_equality_of_the_type():
    _, interp = _points()
    x, y = interp["x"], interp["y"]
    value = interp("f(x) = y").value.squeeze(-1)
    assert torch.allclose(value, torch.exp(-torch.linalg.vector_norm(x.flip(-1)[:, None] - y[None], dim=-1)))
    assert interp("forall x: x = x").value.item() == pytest.approx(1.)
    # Between formulas, the equality of Bool; between reals, that of Real.
    a = x[:, :1]
    assert torch.allclose(interp("A(x) = A(x)").value.squeeze(), torch.ones(3))
    assert torch.allclose(interp("A(x) = A(y)").value.squeeze(-1), 1 - (a - y[:, 0]).abs())
    assert torch.allclose(interp("v = v").value.squeeze(), torch.ones(5))


def test_builtin_equality_without_type_equality_raises():
    _, interp = _points()
    interp["P"] = Type("P", shape=(2,))
    with pytest.raises(RuntimeError, match="has no equality"):
        interp("x = y")


def test_unit_type_accepts_directions_and_compares_them_by_the_cosine():
    t = sltn.unit_type("Embedding", 64)
    assert t.shape == (64,) and t.axis_names == ["embedding"] and isinstance(t.equality, ops.EqualityCosine)
    t.validate(torch.nn.functional.normalize(torch.randn(32, 64), dim=-1))   # float32 rounding is accepted
    for bad in (torch.randn(2, 64), torch.zeros(1, 64), torch.full((1, 64), float("nan")), torch.eye(64).long()):
        with pytest.raises(ValueError, match="constraints of type 'Embedding'"):
            t.validate(bad)
    e = torch.eye(2)
    assert torch.allclose(t.equality(e[[0, 0, 0]], torch.stack([e[0], e[1], -e[0]])), torch.tensor([[1.], [.5], [0.]]))
    sig = Signature("eq")
    sig.sort("Embedding")
    sig.variable("u", "Embedding")
    sig.variable("v", "Embedding")
    u = torch.nn.functional.normalize(torch.randn(3, 64), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(4, 64), dim=-1)
    interp = Interpretation(sig, Embedding=t, u=u, v=v)
    assert torch.allclose(interp("u = v").value.squeeze(-1), (1 + u @ v.T) / 2, atol=1e-6)
    assert torch.allclose(interp("u = u").value.squeeze(-1), torch.ones(3))


def test_types_with_equalities_pickle():
    types = [sltn.Bool, sltn.Real, sltn.categorical_type("C", 3), sltn.unit_type("U", 4),
             sltn.product_type(sltn.Real, (2,)), sltn.product_type(sltn.categorical_type("C", 3), (2,))]
    for t in types:
        back = pickle.loads(pickle.dumps(t))
        x = torch.nn.functional.normalize(torch.rand(3, *t.shape).flatten(1), p=1, dim=-1)
        assert torch.allclose(back.equality(x, x.flip(0)), t.equality(x, x.flip(0))), t.name
    sig = Signature("eq")
    sig.sort("G")
    sig.variable("g", "G")
    interp = Interpretation(sig, G=sltn.product_type(sltn.Real, (2,)), g=torch.rand(3, 2, 1))
    back = pickle.loads(pickle.dumps(interp))
    assert torch.allclose(back("g = g").value, interp("g = g").value)


def test_definitions_can_use_the_built_in_equality():
    sig = Signature("eq")
    sig.sort("Colour")
    sig.sort("Point")
    sig.variable("a", "Colour")
    sig.variable("u", "Point")
    sig.constant("red", "Colour")
    sig.define("Red", ["a"], "a = red")
    sig.define("Mixed", ["a", "u"], "a = u")
    interp = Interpretation(sig, Colour=sltn.categorical_type("Colour", 3),
                            a=torch.tensor([[.64, .36, 0.], [0., .25, .75]]), red=torch.tensor([1., 0., 0.]))
    assert torch.allclose(interp("Red(a)").value.flatten(), torch.tensor([.8, 0.]))
    with pytest.raises(TypeError):
        sig.parse("Mixed(a, u)")


def test_categorical_type_accepts_rounding_of_grouped_classes():
    # four confident classes summed into one group give 1 + 1.2e-7 in float32
    groups = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [1., 0.], [0., 1.]])
    digits = torch.tensor([[0.9999999, 3e-8, 3e-8, 3e-8, 1e-9]])
    stage = sltn.categorical_type("Stage", 2)
    stage.validate(digits @ groups)
    assert stage.constraint(torch.tensor([[1 + 1.2e-7, 0.]]))
    assert not stage.constraint(torch.tensor([[1.1, -0.1]]))
    assert not stage.constraint(torch.tensor([[0.7, 0.7]]))


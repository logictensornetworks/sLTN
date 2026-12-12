import pytest
import torch

import sltn.interpretation.operators as fuzzy_ops


def test_andprod_matches_tensor_product() -> None:
    op = fuzzy_ops.AndProd(stable=False)
    x = torch.tensor([0.2, 0.5, 1.0])
    y = torch.tensor([0.3, 0.1, 0.7])

    out = op(x, y)
    assert torch.allclose(out, x * y)


def test_implies_goguen_is_one_when_x_leq_y() -> None:
    op = fuzzy_ops.ImpliesGoguen(stable=False)
    x = torch.tensor([0.1, 0.3, 0.6])
    y = torch.tensor([0.2, 0.3, 0.9])

    out = op(x, y)
    assert torch.allclose(out, torch.ones_like(x))


@pytest.mark.parametrize("stable", [False, True])
def test_implies_goguen_at_zero_antecedent(stable) -> None:
    op = fuzzy_ops.ImpliesGoguen(stable=stable)
    x = torch.tensor([0.0, 0.0, 0.5], requires_grad=True)
    y = torch.tensor([0.0, 0.3, 0.25], requires_grad=True)
    out = op(x, y)
    assert out[0].item() == 1.0 and out[1].item() == 1.0
    assert out[2].item() == pytest.approx(0.25 / (0.5 if not stable else 0.5 * (1 - op.eps) + op.eps), rel=1e-5)
    out.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()


def test_aggreg_pmeanerror_definition() -> None:
    x = torch.tensor([[0.2, 0.8], [0.4, 0.6]])
    p = 2.0

    op = fuzzy_ops.AggregPMeanError(p=p, stable=False)
    pmean = fuzzy_ops.AggregPMean(p=p, stable=False)

    lhs = op(x, dim=0)
    rhs = 1.0 - pmean(1.0 - x, dim=0)

    assert torch.allclose(lhs, rhs)


# ---------------------------------------------------------------------------
# Conjunction
# ---------------------------------------------------------------------------

def test_andmin_matches_elementwise_minimum() -> None:
    op = fuzzy_ops.AndMin()
    x = torch.tensor([0.2, 0.9, 0.5])
    y = torch.tensor([0.7, 0.1, 0.5])

    assert torch.equal(op(x, y), torch.minimum(x, y))


def test_andpmean_p1_is_arithmetic_mean() -> None:
    op = fuzzy_ops.AndPMean(p=1.0, stable=False)
    x = torch.tensor([0.2, 0.6])
    y = torch.tensor([0.4, 0.8])

    assert torch.allclose(op(x, y), (x + y) / 2.0)


def test_andpmean_gradient_flows() -> None:
    op = fuzzy_ops.AndPMean(p=2.0, stable=True)
    x = torch.tensor([0.3, 0.5], requires_grad=True)
    y = torch.tensor([0.4, 0.6], requires_grad=True)

    op(x, y).sum().backward()
    assert x.grad is not None and torch.all(x.grad != 0.0)


def test_andcos_matches_definition() -> None:
    op = fuzzy_ops.AndCos()
    x = torch.tensor([0.3, 0.6])
    y = torch.tensor([0.4, 0.7])

    expected = torch.clamp(x * y - torch.sqrt(1 - x**2) * torch.sqrt(1 - y**2), min=0.0)
    assert torch.allclose(op(x, y), expected)
    assert torch.all(op(x, y) >= 0.0)


def test_andluk_hard_matches_definition() -> None:
    op = fuzzy_ops.AndLuk()
    x = torch.tensor([0.3, 0.8, 1.0])
    y = torch.tensor([0.5, 0.5, 1.0])

    expected = torch.clamp(x + y - 1.0, min=0.0)
    assert torch.allclose(op(x, y), expected)


# ---------------------------------------------------------------------------
# Disjunction
# ---------------------------------------------------------------------------

def test_ormax_matches_elementwise_maximum() -> None:
    op = fuzzy_ops.OrMax()
    x = torch.tensor([0.2, 0.9, 0.5])
    y = torch.tensor([0.7, 0.1, 0.5])

    assert torch.allclose(op(x, y), torch.maximum(x, y))


def test_orprobsum_matches_probabilistic_sum() -> None:
    op = fuzzy_ops.OrProbSum()
    x = torch.tensor([0.2, 0.5])
    y = torch.tensor([0.3, 0.4])

    expected = x + y - x * y
    assert torch.allclose(op(x, y), expected)


def test_orluk_is_dual_of_andluk() -> None:
    or_op = fuzzy_ops.OrLuk()
    and_op = fuzzy_ops.AndLuk()
    x = torch.tensor([0.3, 0.6])
    y = torch.tensor([0.5, 0.7])

    expected = 1.0 - and_op(1.0 - x, 1.0 - y)
    assert torch.allclose(or_op(x, y), expected)


def test_xorclassical_matches_definition() -> None:
    and_op = fuzzy_ops.AndMin()
    neg_op = fuzzy_ops.NotStandard()
    op = fuzzy_ops.XOrClassical(and_op=and_op, neg_op=neg_op)
    x = torch.tensor([0.2, 0.9])
    y = torch.tensor([0.9, 0.9])

    expected = and_op(neg_op(and_op(neg_op(x), neg_op(y))), neg_op(and_op(x, y)))
    assert torch.allclose(op(x, y), expected)


def test_xorclassical_crisp_truth_table() -> None:
    """At crisp (0/1) truth values, XorClassical reduces to the classical XOR table."""
    op = fuzzy_ops.XOrClassical(and_op=fuzzy_ops.AndMin(), neg_op=fuzzy_ops.NotStandard())
    x = torch.tensor([0.0, 0.0, 1.0, 1.0])
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])

    expected = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert torch.allclose(op(x, y), expected)


# ---------------------------------------------------------------------------
# Implication / equivalence
# ---------------------------------------------------------------------------

def test_implies_kleene_dienes_matches_definition() -> None:
    op = fuzzy_ops.ImpliesKleeneDienes()
    x = torch.tensor([0.2, 0.8])
    y = torch.tensor([0.5, 0.3])

    expected = torch.maximum(1.0 - x, y)
    assert torch.allclose(op(x, y), expected)


def test_implies_reichenbach_matches_definition() -> None:
    op = fuzzy_ops.ImpliesReichenbach(stable=False)
    x = torch.tensor([0.2, 0.6])
    y = torch.tensor([0.5, 0.3])

    expected = 1.0 - x + x * y
    assert torch.allclose(op(x, y), expected)


def test_implies_luk_matches_definition() -> None:
    op = fuzzy_ops.ImpliesLuk()
    x = torch.tensor([0.2, 0.8, 0.5])
    y = torch.tensor([0.5, 0.3, 0.5])

    expected = torch.clamp(1.0 - x + y, max=1.0)
    assert torch.allclose(op(x, y), expected)


def test_product_gradient_where_all_arguments_are_one() -> None:
    for stable in (True, False):
        x = torch.ones(4, requires_grad=True)
        fuzzy_ops.AggregProd(stable=stable)(x).backward()
        assert torch.allclose(x.grad, torch.ones(4))
    x = torch.zeros(3, requires_grad=True)
    fuzzy_ops.AggregProbSum()(x).backward()
    assert torch.allclose(x.grad, torch.ones(3))


def test_product_is_computed_directly() -> None:
    # The gradient at an argument 0 is the product of the others, also without stable.
    x = torch.tensor([0., .5, .8], requires_grad=True)
    fuzzy_ops.AggregProd(stable=False)(x).backward()
    assert torch.allclose(x.grad, torch.tensor([.4, 0., 0.]))
    # Aczel-Alsina with p = 1 is the product, over several dimensions and with a soft mask.
    x = torch.rand(3, 4, 5)
    w = torch.rand(3, 4, 5) * (torch.rand(3, 4, 5) > .3)
    for kwargs in ({"dim": (0, 2)}, {"dim": -1, "keepdim": True}, {"dim": -1, "mask": w}):
        assert torch.allclose(fuzzy_ops.AggregAczelAlsina(p=1)(x, **kwargs), fuzzy_ops.AggregProd()(x, **kwargs))
    assert torch.allclose(fuzzy_ops.AggregProd(stable=False)(x, dim=-1, mask=w), (1 - w + w * x).prod(-1))
    # A soft weight at an argument 0 gives a finite gradient.
    x = torch.tensor([0., .5], requires_grad=True)
    fuzzy_ops.AggregProd(stable=False)(x, mask=torch.tensor([.5, 1.])).backward()
    assert torch.isfinite(x.grad).all()


def test_k_below_one_is_rejected_when_assigned() -> None:
    agg = fuzzy_ops.AggregMax(k=2)
    agg.k = 0
    with pytest.raises(ValueError, match="k must be at least 1"):
        agg(torch.rand(3))


# ---------------------------------------------------------------------------
# Negation
# ---------------------------------------------------------------------------

def test_notgodel_matches_definition() -> None:
    op = fuzzy_ops.NotGodel()
    x = torch.tensor([0.0, 0.1, 0.5, 1.0])

    expected = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.equal(op(x), expected)


# ---------------------------------------------------------------------------
# Aggregators
# ---------------------------------------------------------------------------

def test_aggregmin_default_is_true_minimum() -> None:
    op = fuzzy_ops.AggregMin()
    x = torch.tensor([[0.2, 0.8, 0.5]])

    assert torch.allclose(op(x, dim=1), torch.tensor([0.2]))


def test_aggregmin_k_is_the_kth_smallest() -> None:
    op = fuzzy_ops.AggregMin(k=2)
    x = torch.tensor([0.9, 0.1, 0.5, 0.3])

    assert torch.allclose(op(x, dim=0), torch.tensor(0.3))


def test_aggregmax_default_is_true_maximum() -> None:
    op = fuzzy_ops.AggregMax()
    x = torch.tensor([[0.2, 0.8, 0.5]])

    assert torch.allclose(op(x, dim=1), torch.tensor([0.8]))


def test_aggregmax_k_is_the_kth_largest() -> None:
    op = fuzzy_ops.AggregMax(k=2)
    x = torch.tensor([0.9, 0.1, 0.5, 0.3])

    assert torch.allclose(op(x, dim=0), torch.tensor(0.5))


def test_agreggeometricmean_matches_definition() -> None:
    op = fuzzy_ops.AggregGeometricMean(stable=False)
    x = torch.tensor([0.2, 0.5, 0.8])

    expected = torch.exp(torch.mean(torch.log(x)))
    assert torch.allclose(op(x, dim=0), expected)


def test_agreggeometricmean_masked_excludes_zero_weight_entries() -> None:
    op = fuzzy_ops.AggregGeometricMean(stable=False)
    x = torch.tensor([0.2, 0.9, 0.5])
    mask = torch.tensor([True, False, True])

    masked_result = op(x, dim=0, mask=mask)
    unmasked_result = op(x[mask], dim=0)
    assert torch.allclose(masked_result, unmasked_result, atol=1e-4)


def test_default_logic_uses_default_eps():
    # Default Logic operators all inherit DEFAULT_EPS.
    from sltn.interpretation import Logic
    from sltn.interpretation.operators import DEFAULT_EPS
    L = Logic().with_defaults()
    for name in ("And", "Or", "Implies", "Forall", "Exists", "SatAgg"):
        assert getattr(L, name).eps == DEFAULT_EPS, name


def test_and_cos_stable_gradient_is_finite_at_one():
    # sqrt(1 - x^2) has an infinite derivative at 1.
    x = torch.tensor(1.0, requires_grad=True)
    fuzzy_ops.AndCos(stable=True)(x, torch.tensor(0.5)).backward()
    assert torch.isfinite(x.grad)


@pytest.mark.parametrize("op", [fuzzy_ops.AggregPMean(), fuzzy_ops.AggregGeometricMean()])
def test_masked_mean_is_exact_and_empty_guard_is_finite(op):
    # Masked means return exact 1.0 over all-ones inputs and remain finite on an all-false mask.
    xs = torch.ones(5)
    assert op(xs, dim=0, mask=torch.ones(5, dtype=torch.bool)) == 1.0
    assert torch.isfinite(op(xs, dim=0, mask=torch.zeros(5, dtype=torch.bool)))


# AggregMin(k) / AggregMax(k) with k > 1: the k-th smallest / largest value

def test_kth_with_k_larger_than_the_reduced_size() -> None:
    x = torch.tensor([0.9, 0.2, 0.6])
    assert fuzzy_ops.AggregMin(k=5)(x, dim=0).item() == 1.0     # fewer than 5 can fail
    assert fuzzy_ops.AggregMax(k=5)(x, dim=0).item() == 0.0     # 5 cannot hold


def test_kth_with_fewer_than_k_entries_taking_part() -> None:
    x = torch.tensor([0.9, 0.2, 0.6])
    one = torch.tensor([False, True, False])
    assert fuzzy_ops.AggregMin(k=2)(x, dim=0, mask=one).item() == 1.0
    assert fuzzy_ops.AggregMax(k=2)(x, dim=0, mask=one).item() == 0.0
    # a valid 1.0 must not lose a tie against the entry left out
    y = torch.tensor([0.2, 1.0, 0.5])
    assert fuzzy_ops.AggregMin(k=2)(y, dim=0, mask=torch.tensor([True, True, False])).item() == 1.0
    assert fuzzy_ops.AggregMax(k=2)(y, dim=0, mask=torch.tensor([True, False, True])).item() == pytest.approx(0.2)
    empty = torch.zeros(3, dtype=torch.bool)
    assert fuzzy_ops.AggregMin(k=2)(x, dim=0, mask=empty).item() == 1.0
    assert fuzzy_ops.AggregMax(k=2)(x, dim=0, mask=empty).item() == 0.0


def test_kth_over_several_dims_is_taken_jointly() -> None:
    x = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    assert torch.isclose(fuzzy_ops.AggregMin(k=2)(x, dim=[0, 1]), torch.tensor(0.2))
    assert torch.isclose(fuzzy_ops.AggregMax(k=2)(x, dim=[0, 1]), torch.tensor(0.8))
    X = torch.rand(4, 5, 6)
    assert torch.allclose(fuzzy_ops.AggregMin()(X, dim=[1, 2]), X.amin(dim=(1, 2)))
    assert fuzzy_ops.AggregMax()(X, dim=[1, 2], keepdim=True).shape == (4, 1, 1)
    assert fuzzy_ops.AggregMax(k=3)(X, dim=[1, 2], keepdim=True).shape == (4, 1, 1)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_kth_is_the_goedel_counting_quantifier_on_crisp_values(k) -> None:
    import itertools
    x = torch.tensor(list(itertools.product([0.0, 1.0], repeat=4)))
    ones = x.sum(1)
    assert torch.equal(fuzzy_ops.AggregMax(k=k)(x, dim=1), (ones >= k).float())          # at least k hold
    assert torch.equal(fuzzy_ops.AggregMin(k=k)(x, dim=1), ((4 - ones) < k).float())     # fewer than k fail


@pytest.mark.parametrize("k", [1, 2, 3])
def test_kth_min_and_max_are_dual_with_the_same_k(k) -> None:
    x = torch.rand(5, 7)
    mask = torch.rand(5, 7) > 0.3
    for m in (None, mask):
        assert torch.allclose(fuzzy_ops.AggregMin(k=k)(x, dim=1, mask=m),
                              1 - fuzzy_ops.AggregMax(k=k)(1 - x, dim=1, mask=m))


def test_kth_gives_the_gradient_to_the_kth_value_only() -> None:
    x = torch.tensor([0.9, 0.1, 0.5, 0.3], requires_grad=True)
    fuzzy_ops.AggregMax(k=2)(x, dim=0).backward()
    assert x.grad.tolist() == [0.0, 0.0, 1.0, 0.0]


def test_min_and_max_weight_the_entries_as_dubois_prade() -> None:
    x = torch.tensor([[0.2, 0.9, 0.6]], dtype=torch.float64)
    w = torch.tensor([[0.5, 1.0, 0.3]], dtype=torch.float64)
    assert fuzzy_ops.AggregMin()(x, dim=1, mask=w).item() == pytest.approx(0.5)     # min max(1 - w, x)
    assert fuzzy_ops.AggregMax()(x, dim=1, mask=w).item() == pytest.approx(0.9)     # max min(w, x)
    assert fuzzy_ops.AggregMax()(x[:, [0, 2]], dim=1, mask=w[:, [0, 2]]).item() == pytest.approx(0.3)
    # the k-th value is taken over the entries max(1 - w, x), or min(w, x) for max
    assert fuzzy_ops.AggregMin(k=2)(x, dim=1, mask=w).item() == pytest.approx(0.7)
    assert fuzzy_ops.AggregMax(k=2)(x, dim=1, mask=w).item() == pytest.approx(0.3)


def test_min_and_max_pass_a_gradient_to_a_soft_guard() -> None:
    x = torch.tensor([0.2, 0.9], dtype=torch.float64)
    w = torch.tensor([0.5, 1.0], dtype=torch.float64, requires_grad=True)
    fuzzy_ops.AggregMin()(x, dim=0, mask=w).backward()
    assert w.grad.tolist() == [-1.0, 0.0]                                             # the min is 1 - w_0
    w.grad = None
    fuzzy_ops.AggregMax()(torch.tensor([0.8, 0.1], dtype=torch.float64), dim=0, mask=w).backward()
    assert w.grad.tolist() == [1.0, 0.0]                                              # the max is w_0


def test_goedel_counting_with_a_soft_guard_agrees_with_min_and_max() -> None:
    # "at least 1" is max min(w, x) and "at least n" is min min(w, x); the guarded ∃ is the same max
    torch.manual_seed(0)
    x, w = torch.rand(4, 6, dtype=torch.float64), torch.rand(4, 6, dtype=torch.float64)
    godel = fuzzy_ops.CountGodel()
    assert torch.allclose(godel.at_least(x, 1, dim=1, mask=w), fuzzy_ops.AggregMax()(x, dim=1, mask=w))
    assert torch.allclose(godel.at_least(x, 6, dim=1, mask=w), torch.minimum(w, x).min(1).values)


def test_counting_with_a_soft_guard_agrees_with_the_guarded_existential() -> None:
    # the guard of ∃ is read as G ∧ φ, as in counting: "at least 1" is the guarded ∃ of its t-norm
    torch.manual_seed(0)
    x, w = torch.rand(4, 6, dtype=torch.float64), torch.rand(4, 6, dtype=torch.float64)
    assert torch.allclose(fuzzy_ops.CountProduct().at_least(x, 1, dim=1, mask=w),
                          fuzzy_ops.AggregProbSum(stable=False)(x, dim=1, mask=w))
    assert torch.allclose(fuzzy_ops.AggregProbSum(stable=False)(x, dim=1, mask=w), 1 - (1 - w * x).prod(1))


def test_a_soft_guard_bounds_the_influence_of_an_instance() -> None:
    # an instance of weight w lowers a ∀ to 1 - w at most, also when it is false
    x = torch.tensor([0.0], dtype=torch.float64)
    for w in (1e-6, 0.1, 0.5):
        mask = torch.tensor([w], dtype=torch.float64)
        for op in (fuzzy_ops.AggregProd(stable=False), fuzzy_ops.AggregAczelAlsina(p=2, stable=False),
                   fuzzy_ops.AggregLuk(stable=False), fuzzy_ops.AggregMin()):
            assert op(x, mask=mask).item() == pytest.approx(1 - w), (op, w)


def test_goedel_exactly_one_is_max_one_minus_max_two() -> None:
    x = torch.rand(6, 5, dtype=torch.float64)
    max1, max2 = fuzzy_ops.AggregMax(k=1)(x, dim=1), fuzzy_ops.AggregMax(k=2)(x, dim=1)
    goedel = fuzzy_ops.CountGodel().exactly(x, 1, dim=1)
    assert torch.allclose(max1 - max2, goedel)


# Weighted p-means

def test_weighted_pmean_is_exact_with_tiny_weights():
    x = torch.tensor([0.9, 0.2, 0.6])
    w = torch.full((3,), 1e-9)
    assert torch.isclose(fuzzy_ops.AggregPMean(p=1)(x, dim=0, mask=w), x.mean())
    assert torch.isclose(fuzzy_ops.AggregPMeanError(p=1)(x, dim=0, mask=w), x.mean())


def test_pmean_with_p_zero_is_the_geometric_mean():
    x = torch.tensor([0.9, 0.2, 0.6])
    assert torch.isclose(fuzzy_ops.AggregPMean(p=0)(x, dim=0), fuzzy_ops.AggregGeometricMean()(x, dim=0))


# An aggregator built by hand (logic["∀"] = AggregPMeanError()) must be as safe
# as the default one: no NaN gradient when every value is at the boundary.
@pytest.mark.parametrize("op, boundary", [
    (fuzzy_ops.AggregPMeanError(), 1.0),     # every individual satisfies the clause
    (fuzzy_ops.AggregPMean(), 0.0),
    (fuzzy_ops.AggregPMean(p=0), 0.0),
], ids=["pMeanError at 1", "pMean at 0", "geometric mean at 0"])
def test_default_aggregator_gradient_is_finite_at_the_boundary(op, boundary):
    xs = torch.full((4,), boundary, requires_grad=True)
    op(xs, dim=[0]).backward()
    assert torch.isfinite(xs.grad).all()


@pytest.mark.parametrize("op", [fuzzy_ops.AggregPMean(stable=False), fuzzy_ops.AggregGeometricMean(stable=False),
                                fuzzy_ops.AggregMin(), fuzzy_ops.AggregMax()], ids=repr)
def test_aggregator_broadcasts_partial_mask(op) -> None:
    # A mask covering only some dims weights every entry it spans.
    x = torch.rand(2, 3)
    mask = torch.tensor([[1.0], [0.0]])
    assert torch.isclose(op(x, dim=[0, 1], mask=mask), op(x[0], dim=0))


def test_aggregmin_aggregmax_reject_k_below_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        fuzzy_ops.AggregMin(k=0)
    with pytest.raises(ValueError, match="at least 1"):
        fuzzy_ops.AggregMax(k=0)




@pytest.mark.parametrize("cls, component, args", [
    (fuzzy_ops.OrProbSum, "and_op", (torch.tensor(0.5), torch.tensor(0.5))),
    (fuzzy_ops.ImpliesReichenbach, "and_op", (torch.tensor(0.0), torch.tensor(0.0))),
])
@pytest.mark.parametrize("setting, value", [("eps", 0.1), ("stable", False)])
def test_settings_of_a_dual_are_those_of_its_component(cls, component, args, setting, value):
    # The settings are stored on the component only; assigning them on the dual writes
    # them there.
    op = cls()
    setattr(op, setting, value)
    assert getattr(getattr(op, component), setting) == value
    assert getattr(op, setting) == value
    assert op(*args).item() == pytest.approx(cls(**{setting: value})(*args).item(), abs=1e-7)
    assert f"{setting}={value}" in repr(op)


def test_p_can_be_annealed_on_every_aggregator_of_a_logic():
    # Annealing p during training, as in LTN: the read-only p of the duals made
    # 'logic["∀"].p = 6' raise, while 'logic["∃"].p = 6' worked.
    from sltn import Interpretation, Signature
    from sltn.interpretation import Logic
    logic = Interpretation(Signature(), logic=Logic(Forall=fuzzy_ops.AggregPMeanError(),
                                                    Exists=fuzzy_ops.AggregPMean())).logic
    xs = torch.tensor([0.2, 0.9, 0.6])
    for p in (1, 6):
        for key in ("∀", "∃", "SatAgg"):
            logic[key].p = p
        assert logic["∀"](xs).item() == pytest.approx(fuzzy_ops.AggregPMeanError(p=p)(xs).item())
        assert logic["∃"](xs).item() == pytest.approx(fuzzy_ops.AggregPMean(p=p)(xs).item())
        assert logic["SatAgg"].p == p
        assert logic["SatAgg"](xs).item() == pytest.approx(fuzzy_ops.AggregPMeanError(p=p)(xs).item())


@pytest.mark.parametrize("p", [0.5, 1, 2])
def test_pmean_error_is_the_dual_of_pmean(p):
    xs = torch.tensor([[0.0, 0.3, 0.9], [0.5, 1.0, 0.2]])
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.5]])
    dual = fuzzy_ops.AggregDual(fuzzy_ops.AggregPMean(p=p))
    for kwargs in ({"dim": 1}, {"dim": 1, "mask": mask}):
        assert torch.allclose(dual(xs, **kwargs), fuzzy_ops.AggregPMeanError(p=p)(xs, **kwargs))


def _every_operator():
    import inspect

    from sltn.interpretation.operators.base import (
        AggregationOperator,
        ConnectiveOperator,
    )
    for name in fuzzy_ops.__all__:
        cls = getattr(fuzzy_ops, name)
        if inspect.isclass(cls) and not inspect.isabstract(cls) and issubclass(cls, (ConnectiveOperator, AggregationOperator)):
            params = inspect.signature(cls.__init__).parameters
            if "agg_op" in params:
                yield cls(fuzzy_ops.AggregPMean())
            elif "implies_op" in params:
                yield cls(fuzzy_ops.AndProd(), fuzzy_ops.ImpliesReichenbach())
            elif "and_op" in params:
                yield cls(fuzzy_ops.AndProd(), fuzzy_ops.NotStandard())
            else:
                yield cls()


@pytest.mark.parametrize("op", list(_every_operator()), ids=lambda op: type(op).__name__)
def test_an_operator_rejects_settings_it_does_not_have(op):
    # Any attribute could be assigned, so a misspelt setting ('esp') or a setting the
    # operator does not have ('eps' on OrMax, 'p' on AggregMin) was silently ignored.
    with pytest.raises(AttributeError):
        op.esp = 0.1
    if not hasattr(op, "p"):
        with pytest.raises(AttributeError):
            op.p = 4


def test_setting_absent_from_the_component_of_a_dual_is_rejected():
    with pytest.raises(AttributeError):
        fuzzy_ops.OrMax().eps = 0.1           # AndMin has no eps


@pytest.mark.parametrize("cls", [fuzzy_ops.AggregMin, fuzzy_ops.AggregMax])
def test_k_of_min_and_max_takes_effect_when_assigned(cls):
    xs = torch.tensor([0.1, 0.2, 0.3, 0.9])
    op = cls()
    op.k = 3
    assert op(xs).item() == pytest.approx(cls(3)(xs).item())
    with pytest.raises(ValueError, match="at least 1"):
        cls(0)


def test_guard_evaluation_leaves_the_operators_unchanged():
    from sltn import Interpretation, Signature, Type
    sig = Signature("g")
    sig.sort("S")
    sig.variable("x", "S")
    sig.predicate("A", ["S"])
    sig.predicate("B", ["S"])
    interp = Interpretation(sig)
    interp["S"] = Type("S", shape=(1,))
    interp["x"] = torch.rand(4, 1)
    interp["A"] = lambda v: v
    interp["B"] = lambda v: 1 - v
    interp("forall x | ((A(x) -> B(x)) or not A(x)): B(x)")
    assert interp.logic.Implies.stable and interp.logic.Or.stable and interp.logic.And.stable


# ---------------------------------------------------------------------------
# AggregProd / AggregProbSum: the product t-norm and t-conorm over many arguments
# ---------------------------------------------------------------------------

def test_aggregprod_is_the_product_over_the_dims() -> None:
    x = torch.rand(3, 4, 5)
    op = fuzzy_ops.AggregProd(stable=False)
    assert torch.allclose(op(x, dim=1), x.prod(dim=1))
    assert torch.allclose(op(x, dim=(0, 2)), x.prod(dim=2).prod(dim=0))
    assert torch.allclose(op(x, dim=(0, 2), keepdim=True), x.prod(dim=2, keepdim=True).prod(dim=0, keepdim=True))
    assert torch.allclose(op(x), x.prod())


def test_aggregprobsum_is_the_dual_of_aggregprod() -> None:
    x = torch.rand(3, 4)
    op = fuzzy_ops.AggregProbSum(stable=False)
    assert torch.allclose(op(x, dim=1), 1 - (1 - x).prod(dim=1))
    assert op.stable is False and isinstance(op.agg_op, fuzzy_ops.AggregProd)
    assert repr(op) == f"AggregProbSum(stable=False, eps={op.eps})"


def test_aggregprod_mask_leaves_out_entries() -> None:
    x = torch.tensor([[0.5, 0.2, 0.8]])
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    assert torch.allclose(fuzzy_ops.AggregProd(stable=False)(x, dim=1, mask=mask), torch.tensor([0.4]))
    assert torch.allclose(fuzzy_ops.AggregProbSum(stable=False)(x, dim=1, mask=mask), torch.tensor([0.9]))
    empty = torch.zeros_like(mask)
    assert torch.allclose(fuzzy_ops.AggregProd(stable=False)(x, dim=1, mask=empty), torch.tensor([1.0]))


def test_aggregprod_gives_every_argument_a_gradient() -> None:
    """Unlike the min, every argument of the product receives a gradient."""
    x = torch.tensor([0.9, 0.5, 0.7], requires_grad=True)
    fuzzy_ops.AggregProd()(x, dim=0).backward()
    assert (x.grad != 0).all()
    y = torch.tensor([0.9, 0.5, 0.7], requires_grad=True)
    fuzzy_ops.AggregMin()(y, dim=0).backward()
    assert (y.grad != 0).sum() == 1


def test_aggregprod_soft_mask_gradient_is_finite_at_zero() -> None:
    x = torch.tensor([0.0, 0.5], requires_grad=True)
    mask = torch.tensor([0.5, 1.0])
    fuzzy_ops.AggregProd()(x, dim=0, mask=mask).backward()
    assert torch.isfinite(x.grad).all()


def test_aggregprod_as_structural_quantifiers() -> None:
    """Product semantics of G and F over a time axis: ∀ t is the product, ∃ t the
    probabilistic sum, restricted by a guard."""
    from sltn import Interpretation, Signature, Type

    sig = Signature("s")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "S", dims=["T"])
    sig.predicate("P", ["S"])
    sig.structural_relation("After", ["T", "T"])
    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    v = torch.tensor([[0.9, 0.5, 0.8]])
    interp["x"] = v.unsqueeze(-1)
    interp["P"] = lambda a: a
    interp["After"] = torch.triu(torch.ones(3, 3))
    interp.logic["∀,T"] = fuzzy_ops.AggregProd(stable=False)
    interp.logic["∃,T"] = fuzzy_ops.AggregProbSum(stable=False)
    g = interp("(forall t1 | After(t, t1): P(x[t1]))[t=1]").value.reshape(-1)
    f = interp("(exists t1 | After(t, t1): P(x[t1]))[t=1]").value.reshape(-1)
    assert torch.allclose(g, torch.tensor([0.5 * 0.8]))
    assert torch.allclose(f, torch.tensor([1 - 0.5 * 0.2]))


# ---------------------------------------------------------------------------
# AggregAczelAlsina / AggregAczelAlsinaDual: from the product (p = 1) to min/max (p → ∞)
# ---------------------------------------------------------------------------

def test_aczel_alsina_with_p_one_is_the_product() -> None:
    x = torch.rand(3, 4) * 0.98 + 0.01
    mask = torch.tensor([[1.0, 0.0, 1.0, 0.5]])
    for kwargs in ({"dim": 1}, {"dim": (0, 1)}, {"dim": 1, "keepdim": True}, {"dim": 1, "mask": mask}):
        assert torch.allclose(fuzzy_ops.AggregAczelAlsina(p=1, stable=False)(x, **kwargs),
                              fuzzy_ops.AggregProd(stable=False)(x, **kwargs), atol=1e-6)
        assert torch.allclose(fuzzy_ops.AggregAczelAlsinaDual(p=1, stable=False)(x, **kwargs),
                              fuzzy_ops.AggregProbSum(stable=False)(x, **kwargs), atol=1e-6)
    assert fuzzy_ops.AggregAczelAlsina(p=1, stable=False)(x).item() == pytest.approx(x.prod().item(), rel=1e-4)


def test_aczel_alsina_tends_to_min_and_max() -> None:
    x = torch.tensor([[0.3, 0.9, 0.6], [0.8, 0.7, 0.95]])
    for p, tol in ((50, 0.02), (float("inf"), 1e-6)):
        assert torch.allclose(fuzzy_ops.AggregAczelAlsina(p=p, stable=False)(x, dim=1), x.min(dim=1).values, atol=tol)
        assert torch.allclose(fuzzy_ops.AggregAczelAlsinaDual(p=p, stable=False)(x, dim=1), x.max(dim=1).values, atol=tol)


@pytest.mark.parametrize("p", [1, 2, 4, 100])
def test_aczel_alsina_is_classical_on_crisp_values(p) -> None:
    exists = fuzzy_ops.AggregAczelAlsinaDual(p=p, stable=False)
    forall = fuzzy_ops.AggregAczelAlsina(p=p, stable=False)
    x = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]])
    assert exists(x, dim=1).tolist() == [1.0, 0.0, 1.0, 1.0]
    assert torch.allclose(forall(x, dim=1), torch.tensor([0.0, 0.0, 1.0, 0.0]), atol=1e-30)
    # One argument 1 makes the ∃ exactly 1, whatever the others.
    y = torch.tensor([0.3, 0.2, 1.0, 0.4])
    assert exists(y, dim=0).item() == 1.0


@pytest.mark.parametrize("p", [1, 2, 4])
def test_aczel_alsina_is_close_to_classical_near_crisp_values(p) -> None:
    # Unlike a mean, a single argument 1 - δ among zeros keeps its value, for any number of arguments.
    for n in (2, 20, 200):
        x = torch.zeros(n)
        x[3 % n] = 0.99
        assert fuzzy_ops.AggregAczelAlsinaDual(p=p, stable=False)(x, dim=0).item() == pytest.approx(0.99, abs=1e-5)
        assert fuzzy_ops.AggregAczelAlsina(p=p, stable=False)(1 - x, dim=0).item() == pytest.approx(0.01, abs=1e-5)
    assert fuzzy_ops.AggregPMean(p=p, stable=False)(x, dim=0).item() < 0.6


def test_aczel_alsina_mask_leaves_out_entries() -> None:
    x = torch.tensor([[0.5, 0.0, 0.8]])
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    for p in (1, 3):
        assert torch.allclose(fuzzy_ops.AggregAczelAlsina(p=p, stable=False)(x, dim=1, mask=mask),
                              fuzzy_ops.AggregAczelAlsina(p=p, stable=False)(x[:, [0, 2]], dim=1))
    empty = torch.zeros_like(mask)
    assert fuzzy_ops.AggregAczelAlsina(stable=False)(x, dim=1, mask=empty).tolist() == [1.0]
    assert fuzzy_ops.AggregAczelAlsinaDual(stable=False)(x, dim=1, mask=empty).tolist() == [0.0]


@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize("values", [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.2, 0.9, 0.6]])
@pytest.mark.parametrize("p", [1, 2, 8, float("inf")])
def test_aczel_alsina_gradient_is_finite(stable, values, p) -> None:
    mask = torch.tensor([1.0, 0.5, 1.0])
    for op in (fuzzy_ops.AggregAczelAlsina(p=p, stable=stable), fuzzy_ops.AggregAczelAlsinaDual(p=p, stable=stable)):
        for m in (None, mask):
            x = torch.tensor(values, requires_grad=True)
            op(x, dim=0, mask=m).backward()
            assert torch.isfinite(x.grad).all()


def test_aczel_alsina_gives_every_argument_a_gradient() -> None:
    x = torch.tensor([0.9, 0.5, 0.7], requires_grad=True)
    fuzzy_ops.AggregAczelAlsina(p=4)(x, dim=0).backward()
    assert (x.grad > 0).all() and x.grad[1] == x.grad.max()   # the smallest argument gets the largest share


def test_aczel_alsina_settings() -> None:
    op = fuzzy_ops.AggregAczelAlsinaDual(p=3)
    op.p = 5
    assert op.agg_op.p == 5 and repr(op) == f"AggregAczelAlsinaDual(p=5, stable={op.stable}, eps={op.eps})"
    with pytest.raises(ValueError, match="at least 1"):
        fuzzy_ops.AggregAczelAlsina(p=0.5)(torch.rand(3))


def test_aczel_alsina_as_structural_quantifiers() -> None:
    """G and F over a time axis, restricted by a guard, and the duality G φ = ¬F¬φ."""
    from sltn import Interpretation, Signature, Type

    sig = Signature("s")
    sig.sort("S")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    sig.variable("x", "S", dims=["T"])
    sig.predicate("P", ["S"])
    sig.structural_relation("After", ["T", "T"])
    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    v = torch.tensor([[0.9, 0.5, 0.8]])
    interp["x"] = v.unsqueeze(-1)
    interp["P"] = lambda a: a
    interp["After"] = torch.triu(torch.ones(3, 3))
    interp.logic["∀,T"] = fuzzy_ops.AggregAczelAlsina(p=2, stable=False)
    interp.logic["∃,T"] = fuzzy_ops.AggregAczelAlsinaDual(p=2, stable=False)
    g = interp("(forall t1 | After(t, t1): P(x[t1]))[t=1]").value.reshape(-1)
    f = interp("(exists t1 | After(t, t1): P(x[t1]))[t=1]").value.reshape(-1)
    not_f_not = interp("(not exists t1 | After(t, t1): not P(x[t1]))[t=1]").value.reshape(-1)
    u = -torch.log(torch.tensor([0.5, 0.8]))
    assert torch.allclose(g, torch.exp(-u.norm(p=2)).reshape(1))
    e = -torch.log(torch.tensor([0.5, 0.2]))
    assert torch.allclose(f, (1 - torch.exp(-e.norm(p=2))).reshape(1))
    assert torch.allclose(g, not_f_not)


def test_aggregprod_and_aggregprobsum_are_aczel_alsina_with_p_fixed_to_one() -> None:
    prod, probsum = fuzzy_ops.AggregProd(), fuzzy_ops.AggregProbSum()
    assert isinstance(prod, fuzzy_ops.AggregAczelAlsina)
    assert isinstance(probsum, fuzzy_ops.AggregAczelAlsinaDual)
    assert prod.p == probsum.p == 1
    for op in (prod, probsum):
        with pytest.raises(AttributeError, match="p = 1"):
            op.p = 2
    xs = torch.tensor([0.2, 0.9, 0.6])
    assert prod(xs).item() == pytest.approx(xs.prod().item(), rel=1e-5)
    assert probsum(xs).item() == pytest.approx(1 - (1 - xs).prod().item(), rel=1e-5)
    assert repr(prod) == "AggregProd(stable=True, eps=1e-12)"


def test_aczel_alsina_connectives_are_the_aggregators_on_two_arguments() -> None:
    x, y = torch.tensor([0.2, 0.9, 0.6, 1.0, 0.0]), torch.tensor([0.7, 0.3, 0.6, 0.4, 0.8])
    for p in (1, 2, 5):
        both = torch.stack([x, y])
        assert torch.allclose(fuzzy_ops.AndAczelAlsina(p=p)(x, y), fuzzy_ops.AggregAczelAlsina(p=p)(both, dim=0))
        assert torch.allclose(fuzzy_ops.OrAczelAlsina(p=p)(x, y), fuzzy_ops.AggregAczelAlsinaDual(p=p)(both, dim=0))
    # p = 1 is the product and the probabilistic sum, a large p the minimum and the maximum
    assert torch.allclose(fuzzy_ops.AndAczelAlsina(p=1)(x, y), fuzzy_ops.AndProd()(x, y), atol=1e-5)
    assert torch.allclose(fuzzy_ops.OrAczelAlsina(p=1)(x, y), fuzzy_ops.OrProbSum()(x, y), atol=1e-5)
    assert torch.allclose(fuzzy_ops.AndAczelAlsina(p=float("inf"))(x, y), torch.minimum(x, y), atol=1e-5)
    # classical on crisp values, and broadcast like the other connectives
    a, b = torch.tensor([0.0, 0.0, 1.0, 1.0]), torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert torch.allclose(fuzzy_ops.AndAczelAlsina(stable=False)(a, b), torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-30)
    assert fuzzy_ops.OrAczelAlsina(stable=False)(a, b).tolist() == [0.0, 1.0, 1.0, 1.0]
    assert fuzzy_ops.AndAczelAlsina()(torch.rand(3, 1), torch.rand(1, 4)).shape == (3, 4)
    op = fuzzy_ops.OrAczelAlsina(p=3)
    op.p = 4
    assert op.and_op.p == 4 and repr(op) == "OrAczelAlsina(p=4, stable=True, eps=1e-12)"


def test_a_logic_derives_aczel_alsina_disjunction_and_implication_from_its_conjunction() -> None:
    from sltn.interpretation import Logic
    logic = Logic(And=fuzzy_ops.AndAczelAlsina(p=2), Not=fuzzy_ops.NotStandard()).with_defaults()
    x, y = torch.tensor([0.3, 0.8]), torch.tensor([0.6, 0.1])
    assert torch.allclose(logic.Or(x, y), fuzzy_ops.OrAczelAlsina(p=2)(x, y))
    assert torch.allclose(logic.Implies(x, y), fuzzy_ops.OrAczelAlsina(p=2)(1 - x, y))

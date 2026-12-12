"""The aggregators given by an additive generator: AggregYager, AggregLuk, AggregSchweizerSklar."""
from __future__ import annotations

import inspect

import pytest
import torch

from sltn.interpretation.operators import (
    AggregDual,
    AggregGeometricMean,
    AggregLuk,
    AggregPMean,
    AggregPMeanError,
    AggregProd,
    AggregSchweizerSklar,
    AggregYager,
)


def _families(mean=False, stable=False):
    return [AggregLuk(mean=mean, stable=stable), AggregYager(p=2, mean=mean, stable=stable),
            AggregYager(p=0.5, mean=mean, stable=stable)] + [
        AggregSchweizerSklar(p=p, mean=mean, stable=stable) for p in (0, 0.5, 2)]


@pytest.fixture
def xs():
    torch.manual_seed(0)
    return torch.rand(4, 6, dtype=torch.float64) * 0.9 + 0.1


@pytest.fixture
def weights():
    torch.manual_seed(1)
    return torch.rand(4, 6, dtype=torch.float64)


def _ss_tnorm(x, y, p):
    if p == 0:
        return x * y
    return torch.clamp(x ** p + y ** p - 1, min=0) ** (1 / p)


def _yager_tnorm(x, y, p):
    return 1 - torch.clamp(((1 - x) ** p + (1 - y) ** p) ** (1 / p), max=1)


@pytest.mark.parametrize("p", [0, 0.5, 1, 2])
def test_schweizer_sklar_sum_form_iterates_its_t_norm(xs, p) -> None:
    a, b, c = xs[0], xs[1], xs[2]
    expected = _ss_tnorm(_ss_tnorm(a, b, p), c, p)
    assert torch.allclose(AggregSchweizerSklar(p=p, stable=False)(xs[:3], dim=0), expected)


@pytest.mark.parametrize("p", [0.5, 1, 2, 3])
def test_yager_sum_form_iterates_its_t_norm(xs, p) -> None:
    a, b, c = xs[0], xs[1], xs[2]
    expected = _yager_tnorm(_yager_tnorm(a, b, p), c, p)
    assert torch.allclose(AggregYager(p=p, stable=False)(xs[:3], dim=0), expected)


def test_lukasiewicz_is_the_bounded_sum_of_the_errors_and_its_dual_the_bounded_sum(xs) -> None:
    assert torch.allclose(AggregLuk(stable=False)(xs, dim=1), torch.clamp(1 - (1 - xs).sum(1), min=0))
    assert torch.allclose(AggregDual(AggregLuk(stable=False))(xs, dim=1), torch.clamp(xs.sum(1), max=1))
    assert torch.allclose(AggregLuk(stable=False)(xs, dim=1), AggregSchweizerSklar(p=1, stable=False)(xs, dim=1))


@pytest.mark.parametrize("stable", [False, True])
def test_mean_forms_are_the_existing_means(xs, weights, stable) -> None:
    for p in (0.5, 2):
        assert torch.allclose(AggregSchweizerSklar(p=p, mean=True, stable=stable)(xs, dim=1, mask=weights),
                              AggregPMean(p=p, stable=stable)(xs, dim=1, mask=weights))
    for p in (1, 2, 3):
        assert torch.allclose(AggregYager(p=p, mean=True, stable=stable)(xs, dim=1, mask=weights),
                              AggregPMeanError(p=p, stable=stable)(xs, dim=1, mask=weights))
    assert torch.allclose(AggregSchweizerSklar(p=0, mean=True, stable=stable)(xs, dim=1, mask=weights),
                          AggregGeometricMean(stable=stable)(xs, dim=1, mask=weights))
    assert torch.allclose(AggregLuk(mean=True, stable=False)(xs, dim=1), xs.mean(1))


@pytest.mark.parametrize("stable", [False, True])
def test_schweizer_sklar_with_p_zero_is_the_product(xs, weights, stable) -> None:
    assert torch.allclose(AggregSchweizerSklar(p=0, stable=stable)(xs, dim=1, mask=weights),
                          AggregProd(stable=stable)(xs, dim=1, mask=weights))


CRISP = torch.tensor([[1., 1., 1.], [1., 0., 1.], [0., 0., 0.]], dtype=torch.float64)
CLASSICAL = torch.tensor([1., 0., 0.], dtype=torch.float64)


def test_sum_forms_are_classical_on_crisp_values() -> None:
    for op in _families():
        assert torch.equal(op(CRISP, dim=1), CLASSICAL), op


def test_mean_forms_are_classical_on_crisp_values_only_with_an_infinite_g_of_zero() -> None:
    for op in _families(mean=True):
        strict = isinstance(op, AggregSchweizerSklar) and op.p == 0
        assert torch.equal(op(CRISP, dim=1), CLASSICAL) == strict, op


def test_sum_forms_lie_below_the_minimum_and_mean_forms_between_minimum_and_maximum(xs) -> None:
    low, high = xs.min(1).values, xs.max(1).values
    for op in _families():
        assert (op(xs, dim=1) <= low + 1e-12).all(), op
    for op in _families(mean=True):
        value = op(xs, dim=1)
        assert ((low - 1e-12 <= value) & (value <= high + 1e-12)).all(), op


def test_a_crisp_mask_leaves_entries_out(xs) -> None:
    mask = torch.tensor([1., 0., 1., 1., 0., 1.], dtype=torch.float64)
    for op in _families() + _families(mean=True):
        assert torch.allclose(op(xs, dim=1, mask=mask), op(xs[:, mask.bool()], dim=1)), op


def test_in_the_sum_form_the_guard_is_the_antecedent_of_an_implication(xs, weights) -> None:
    # each entry becomes 1 - T(w, 1 - x), the t-conorm of not-w and x, and T is taken over them
    for op in _families() + [AggregProd(stable=False)]:
        pairs = torch.stack([weights, 1 - xs], -1)
        implied = 1 - op(pairs, dim=-1)
        assert torch.allclose(op(xs, dim=1, mask=weights), op(implied, dim=1)), op
    assert torch.allclose(AggregProd(stable=False)(xs, dim=1, mask=weights), (1 - weights + weights * xs).prod(1))


def test_in_the_mean_form_only_the_ratios_of_the_weights_matter(xs, weights) -> None:
    for op in _families(mean=True):
        assert torch.allclose(op(xs, dim=1, mask=weights), op(xs, dim=1, mask=0.01 * weights)), op


def test_the_empty_forall_is_one_with_finite_gradients() -> None:
    for op in _families(stable=True) + _families(mean=True, stable=True):
        x = torch.tensor([0., 0.5, 1.], requires_grad=True)
        w = torch.zeros(3, requires_grad=True)
        value = op(x, mask=w)
        value.backward()
        assert value.item() == 1.0, op
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all(), op


@pytest.mark.parametrize("values", [[0., 1., 1.], [1., 1., 1.], [0., 0., 0.], [0.2, 0.3, 0.1]])
def test_stable_gradients_are_finite_at_the_boundary(values) -> None:
    for op in _families(stable=True) + _families(mean=True, stable=True):
        x = torch.tensor(values, requires_grad=True)
        w = torch.tensor([1., 0.5, 0.], requires_grad=True)
        (op(x) + op(x, mask=w)).backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all(), (op, values)


def test_nilpotent_sum_forms_give_up_and_strict_ones_do_not() -> None:
    x = torch.tensor([0.2, 0.3, 0.9], requires_grad=True)
    for op in (AggregLuk(stable=False), AggregYager(p=2, stable=False), AggregSchweizerSklar(p=2, stable=False)):
        x.grad = None
        value = op(x)
        value.backward()
        assert value.item() == 0.0 and torch.equal(x.grad, torch.zeros(3)), op
    x.grad = None
    AggregSchweizerSklar(p=0)(x).backward()
    assert (x.grad > 0).all()


def test_parameters_are_checked() -> None:
    for op in (AggregYager(p=0), AggregYager(p=-1, mean=True), AggregPMeanError(p=-1)):
        with pytest.raises(ValueError, match="above 0"):
            op(torch.rand(3))
    for op in (AggregSchweizerSklar(p=-1), AggregPMean(p=-2)):
        with pytest.raises(ValueError, match="at least 0"):
            op(torch.rand(3))
    with pytest.raises(AttributeError):
        AggregLuk().q = 2


def test_with_stable_the_value_is_exact_and_the_gradient_shifted(xs) -> None:
    for op in _families(stable=True) + _families(mean=True, stable=True):
        x = xs.clone().requires_grad_()
        value = op(x, dim=1)
        assert torch.allclose(value, op(xs, dim=1, stable=False), rtol=1e-12, atol=1e-15), op
        (grad,) = torch.autograd.grad(value.sum(), x)
        (shifted,) = torch.autograd.grad(op._formula(x, 1, False, None, stable=True).sum(), x)
        assert torch.allclose(grad, shifted), op


def test_a_left_out_entry_changes_nothing() -> None:
    # Whatever its value, even 0 for a generator infinite at 0, an entry of weight 0 leaves
    # the value and the gradients of the other entries as without it.
    for op in _families(stable=True) + _families(mean=True, stable=True):
        for left_out in (0.0, 0.3, 1.0):
            x = torch.tensor([0.4, 0.9, left_out], dtype=torch.float64, requires_grad=True)
            w = torch.tensor([1.0, 0.7, 0.0], dtype=torch.float64, requires_grad=True)
            value = op(x, mask=w)
            value.backward()
            kept = x[:2].detach().clone().requires_grad_()
            expected = op(kept, mask=w[:2].detach())
            expected.backward()
            assert torch.allclose(value, expected) and torch.allclose(x.grad[:2], kept.grad), (op, left_out)
            assert x.grad[2] == 0 and torch.isfinite(w.grad).all(), (op, left_out)


def test_the_empty_forall_of_the_pmean_error_is_one() -> None:
    assert AggregPMeanError()(torch.rand(3), mask=torch.zeros(3)).item() == 1.0


def test_the_pmean_keeps_tiny_values_in_float32() -> None:
    x = torch.full((4,), 1e-4, requires_grad=True)
    value = AggregPMean(p=2, stable=False)(x)
    value.backward()
    assert value.item() == pytest.approx(1e-4, rel=1e-5)
    assert torch.allclose(x.grad, torch.full((4,), 0.25), rtol=1e-4)


def test_a_named_aggregator_fixes_settings_of_its_family() -> None:
    assert repr(AggregPMean(3)) == "AggregPMean(p=3, stable=True, eps=1e-12)"
    assert repr(AggregGeometricMean(False)) == "AggregGeometricMean(stable=False, eps=1e-12)"
    assert AggregPMean().p == 2 and AggregPMean().mean is True
    assert AggregLuk().p == 1 and AggregProd().p == 1 and AggregGeometricMean().p == 0
    assert isinstance(AggregPMean(), AggregSchweizerSklar) and isinstance(AggregPMeanError(), AggregYager)
    assert list(inspect.signature(AggregPMeanError).parameters) == ["p", "stable", "eps"]
    with pytest.raises(TypeError):
        AggregPMean(mean=False)
    with pytest.raises(TypeError):
        AggregPMean(2, p=3)
    with pytest.raises(TypeError):
        AggregGeometricMean(True, 1e-6, 0)


# ---------------------------------------------------------------------------
# Large p: the p-norms are rescaled by their largest term and do not underflow
# ---------------------------------------------------------------------------

def _norm64(u, p, mean):
    """The p-norm (or p-mean) of the rows of u in double precision, rescaled by the largest entry."""
    u = u.double()
    m = u.amax(1, keepdim=True)
    r = (u / m).pow(p)
    return m.squeeze(1) * (r.mean(1) if mean else r.sum(1)).pow(1 / p)


@pytest.mark.parametrize("p", [20, 50, 100])
@pytest.mark.parametrize("stable", [True, False])
def test_power_aggregators_do_not_underflow_for_a_large_p(p, stable):
    torch.manual_seed(0)
    near_0 = torch.rand(8, 30) * 1e-3
    near_1 = 1 - torch.rand(8, 30) * 1e-4
    w = torch.rand(8, 30)
    cases = [
        (AggregPMean(p=p, stable=stable), near_0, lambda x: _norm64(x, p, mean=True)),
        (AggregPMeanError(p=p, stable=stable), near_1, lambda x: 1 - _norm64(1 - x, p, mean=True)),
        (AggregYager(p=p, stable=stable), near_1, lambda x: 1 - _norm64(1 - x, p, mean=False).clamp(max=1)),
    ]
    # the stable operators add the exact value to a surrogate as a correction, with a rounding of
    # the order of the surrogate's last digit
    atol = 1e-7 if stable else 1e-10
    for op, x, reference in cases:
        assert torch.allclose(op(x, dim=1).double(), reference(x), rtol=1e-5, atol=atol), op
        weighted = op(x, dim=1, mask=w).double()
        assert (weighted > 0).all() and (weighted < 1).all(), op


def test_exact_pmean_gradient_does_not_vanish_for_a_large_p():
    x = (torch.rand(1, 30) * 1e-3).requires_grad_(True)
    AggregPMean(p=20, stable=False)(x, dim=1).backward()
    x64 = x.detach().double().requires_grad_(True)
    x64.pow(20).mean(1).pow(1 / 20).backward()
    assert torch.allclose(x.grad.double(), x64.grad, rtol=1e-4, atol=1e-12)

"""Counting quantifiers: CountGodel and CountProduct."""
import itertools

import pytest
import torch

import sltn.interpretation.operators as ops

SEMANTICS = [ops.CountGodel(), ops.CountProduct()]


def _crisp(n):
    return torch.tensor(list(itertools.product([0.0, 1.0], repeat=n)))


# ---------------------------------------------------------------------------
# Properties shared by every semantics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_counting_is_classical_on_crisp_values(sem) -> None:
    for n in (1, 3, 5):
        x = _crisp(n)
        ones = x.sum(1)
        for k in range(n + 2):
            assert torch.allclose(sem.at_least(x, k, dim=1), (ones >= k).float(), atol=1e-6), (n, k)
            assert torch.allclose(sem.exactly(x, k, dim=1), (ones == k).float(), atol=1e-6), (n, k)
            assert torch.allclose(sem.at_most(x, k, dim=1), (ones <= k).float(), atol=1e-6), (n, k)


@pytest.mark.parametrize("sem, exists, forall", [
    (ops.CountGodel(), ops.AggregMax(), ops.AggregMin()),
    (ops.CountProduct(), ops.AggregProbSum(stable=False), ops.AggregProd(stable=False)),
], ids=["godel", "product"])
def test_at_least_one_is_the_existential_and_at_least_n_the_universal(sem, exists, forall) -> None:
    x = torch.rand(4, 6, dtype=torch.float64) * 0.98 + 0.01
    assert torch.allclose(sem.at_least(x, 1, dim=1), exists(x, dim=1), atol=1e-10)
    assert torch.allclose(sem.at_least(x, 6, dim=1), forall(x, dim=1), atol=1e-10)
    assert torch.allclose(sem.at_least(x, 0, dim=1), torch.ones(4, dtype=torch.float64))


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_at_least_decreases_as_the_count_grows(sem) -> None:
    generator = torch.Generator().manual_seed(0)
    for n in (8, 16, 32):
        for dtype in (torch.float32, torch.float64):
            x = torch.rand(100, n, generator=generator).to(dtype)
            values = torch.stack([sem.at_least(x, k, dim=1) for k in range(n + 2)], 1)
            rounding = 4 * torch.finfo(dtype).eps
            assert (values[:, 1:] <= values[:, :-1] + rounding).all(), (n, dtype)


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_at_most_is_not_at_least_one_more(sem) -> None:
    x = torch.rand(3, 5)
    for k in range(6):
        assert torch.allclose(sem.at_most(x, k, dim=1), 1 - sem.at_least(x, k + 1, dim=1))


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_exactly_is_at_least_minus_at_least_one_more_and_adds_up_to_one(sem) -> None:
    x = torch.rand(3, 5, dtype=torch.float64)
    for k in range(7):
        assert torch.allclose(sem.exactly(x, k, dim=1),
                              sem.at_least(x, k, dim=1) - sem.at_least(x, k + 1, dim=1), atol=1e-12)
    total = sum(sem.exactly(x, k, dim=1) for k in range(6))
    assert torch.allclose(total, torch.ones(3, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("sem, tnorm", [
    (ops.CountGodel(), lambda v: v.min(-1).values),
    (ops.CountProduct(), lambda v: v.prod(-1)),
], ids=["godel", "product"])
def test_counting_is_the_moebius_extension_with_the_tnorm(sem, tnorm) -> None:
    # f(x) = sum over the sets A of m(A) T(x_A), with m the Möbius transform of the count on crisp sets
    n = 5
    x = torch.rand(4, n, dtype=torch.float64)
    sets = [A for r in range(n + 1) for A in itertools.combinations(range(n), r)]
    t = {A: tnorm(x[:, list(A)]) if A else torch.ones(4, dtype=torch.float64) for A in sets}
    for k in range(n + 2):
        for f, method in ((lambda B: float(len(B) >= k), sem.at_least), (lambda B: float(len(B) == k), sem.exactly)):
            m = {A: sum((-1) ** (len(A) - r) * f(B) for r in range(len(A) + 1)
                        for B in itertools.combinations(A, r)) for A in sets}
            assert torch.allclose(method(x, k, dim=1), sum(m[A] * t[A] for A in sets), atol=1e-10), k


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_counting_mask_leaves_out_entries(sem) -> None:
    x = torch.tensor([[0.7, 0.95, 0.8, 0.1, 0.3]], dtype=torch.float64)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    for k in range(5):
        assert torch.allclose(sem.at_least(x, k, dim=1, mask=mask), sem.at_least(x[:, [0, 2, 3, 4]], k, dim=1))
        assert torch.allclose(sem.exactly(x, k, dim=1, mask=mask), sem.exactly(x[:, [0, 2, 3, 4]], k, dim=1))


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_counting_over_several_dims_and_keepdim(sem) -> None:
    x = torch.rand(2, 3, 4)
    flat = x.reshape(2, 12)
    assert torch.allclose(sem.at_least(x, 2, dim=(1, 2)), sem.at_least(flat, 2, dim=1))
    assert torch.allclose(sem.exactly(x, 2, dim=(1, 2)), sem.exactly(flat, 2, dim=1))
    assert sem.exactly(x, 2, dim=(1, 2), keepdim=True).shape == (2, 1, 1)


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
@pytest.mark.parametrize("values", [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.5, 0.2], [0.2, 0.9, 0.6, 0.4]])
def test_counting_gradient_is_finite(sem, values) -> None:
    mask = torch.tensor([1.0, 0.5, 1.0, 1.0])
    for k in (0, 1, 2, 3):
        for m in (None, mask):
            for method in (sem.at_least, sem.exactly, sem.at_most):
                x = torch.tensor(values, requires_grad=True)
                y = method(x, k, dim=0, mask=m)
                if y.requires_grad:                          # "at least 0" is the constant 1
                    y.backward()
                    assert torch.isfinite(x.grad).all(), (method.__name__, k)


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_counting_rejects_a_negative_or_fractional_count(sem) -> None:
    for k in (-1, 1.5, True):
        with pytest.raises(ValueError, match="at least 0"):
            sem.at_least(torch.rand(3), k)


# ---------------------------------------------------------------------------
# CountGodel
# ---------------------------------------------------------------------------

def test_godel_counts_with_order_statistics() -> None:
    x = torch.tensor([0.9, 0.1, 0.5, 0.3])
    g = ops.CountGodel()
    assert g.at_least(x, 2).item() == pytest.approx(0.5)
    assert g.exactly(x, 2).item() == pytest.approx(0.5 - 0.3)
    assert g.exactly(x, 0).item() == pytest.approx(1 - 0.9)
    assert g.exactly(x, 4).item() == pytest.approx(0.1)


def test_godel_exactly_passes_a_gradient_to_two_arguments() -> None:
    x = torch.tensor([0.9, 0.1, 0.5, 0.3], requires_grad=True)
    ops.CountGodel().exactly(x, 2).backward()
    assert x.grad.tolist() == [0.0, 0.0, 1.0, -1.0]


# ---------------------------------------------------------------------------
# CountProduct
# ---------------------------------------------------------------------------

def test_product_is_the_sum_of_the_product_terms() -> None:
    x = torch.rand(3, 6, dtype=torch.float64)
    sets = _crisp(6).to(torch.float64)                                       # (64, 6), one row per set
    term = (sets * x.unsqueeze(1) + (1 - sets) * (1 - x.unsqueeze(1))).prod(-1)   # (3, 64)
    count = sets.sum(1)
    prod = ops.CountProduct()
    for k in range(8):
        assert torch.allclose(prod.at_least(x, k, dim=1), (term * (count >= k)).sum(1), atol=1e-12)
        assert torch.allclose(prod.exactly(x, k, dim=1), (term * (count == k)).sum(1), atol=1e-12)


def test_product_soft_weight_multiplies_the_value() -> None:
    x = torch.tensor([0.8, 0.6, 0.3], dtype=torch.float64)
    w = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
    prod = ops.CountProduct()
    assert torch.allclose(prod.exactly(x, 1, mask=w), prod.exactly(w * x, 1))


def test_product_exactly_one_is_a_sum_of_terms() -> None:
    x = torch.tensor([0.5, 0.5])
    assert ops.CountProduct().exactly(x, 1).item() == pytest.approx(0.5)


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_at_least_k_add_up_to_the_sum_of_the_truth_degrees(sem) -> None:
    # The n-argument form of Frank's equation T(x, y) + S(x, y) = x + y.
    torch.manual_seed(0)
    x = torch.rand(50, 7, dtype=torch.float64)
    total = sum(sem.at_least(x, k, dim=1) for k in range(1, 8))
    assert torch.allclose(total, x.sum(1), atol=1e-12)


# ---------------------------------------------------------------------------
# Soft guards and rounding
# ---------------------------------------------------------------------------

def test_goedel_soft_guard_counts_the_minimum() -> None:
    x = torch.tensor([0.8, 0.6, 0.3, 0.9], dtype=torch.float64)
    w = torch.tensor([1.0, 0.4, 0.0, 0.7], dtype=torch.float64)
    godel = ops.CountGodel()
    for k in range(5):
        for method in (godel.at_least, godel.at_most, godel.exactly):
            assert torch.allclose(method(x, k, mask=w), method(torch.minimum(w, x), k))


def test_a_uniform_small_guard_leaves_almost_nothing_to_count() -> None:
    x = torch.full((20,), 0.9, dtype=torch.float64)
    w = torch.full((20,), 0.01, dtype=torch.float64)
    for sem in SEMANTICS:
        assert sem.at_least(x, 1, mask=w).item() < 0.2


@pytest.mark.parametrize("sem", SEMANTICS, ids=repr)
def test_soft_guard_receives_a_gradient(sem) -> None:
    x = torch.tensor([0.8, 0.6, 0.3], dtype=torch.float64)
    w = torch.tensor([0.7, 0.5, 0.2], dtype=torch.float64, requires_grad=True)   # below x where Gödel selects
    sem.at_least(x, 1, mask=w).backward()
    assert w.grad.abs().sum() > 0


def test_product_counts_stay_in_the_unit_interval_in_float32() -> None:
    # The tail is a sum of products, which in float32 can round to 1 + 2e-7; "at most"
    # is then below 0, and Aczél–Alsina with a non-integer p gives a NaN gradient.
    torch.manual_seed(0)
    x = torch.rand(20000, 50)
    prod = ops.CountProduct()
    for k in (0, 1, 2):
        for method in (prod.at_least, prod.at_most, prod.exactly):
            v = method(x, k, dim=1)
            assert (v >= 0).all() and (v <= 1).all()

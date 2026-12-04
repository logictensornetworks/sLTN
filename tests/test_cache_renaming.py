"""The evaluation cache shares a node between occurrences that differ by a renaming of their
structural variables, such as digit(x[n, t]) and digit(x[n1, t])."""
import pytest
import torch
import torch.nn as nn

from sltn import Interpretation, Signature, Type


class Counting(nn.Module):
    """A grounding that counts its calls, optionally with dropout."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.calls = 0
        self.net = nn.Sequential(nn.Linear(2, 2), nn.Dropout(dropout), nn.Softmax(dim=-1))

    def forward(self, x):
        self.calls += 1
        return self.net(x)


@pytest.fixture
def grid():
    sig = Signature("grid")
    for sort in ("Pic", "Digit"):
        sig.sort(sort)
    for dimension in ("N", "T"):
        sig.dimension(dimension)
    sig.structural_variable("n", "N")
    sig.structural_variable("t", "T")
    sig.variable("p", "Pic", dims=["N", "T"])
    sig.function("digit", ["Pic"], "Digit")
    sig.predicate("Zero", ["Digit"])
    sig.predicate("Before", ["Digit", "Digit"])
    sig.structural_relation("Adj", ["N", "N"])
    sig.structural_relation("Next", ["T", "T"])
    interp = Interpretation(sig)
    interp["Pic"] = Type("Pic", shape=(2,))
    interp["Digit"] = Type("Digit", shape=(2,))
    torch.manual_seed(0)
    interp["p"] = torch.rand(3, 4, 5, 2)
    interp["digit"] = Counting()
    interp["Zero"] = lambda d: d[..., :1]
    interp["Before"] = lambda a, b: (a[..., :1] * (1 - b[..., 1:])).clamp(0, 1)   # not symmetric
    interp["Adj"] = (torch.rand(4, 4) > 0.5).float()
    interp["Next"] = torch.diag(torch.ones(4), 1)[:5, :5]
    return sig, interp


def _uncached(interp, formula):
    interp.use_cache = False
    try:
        return interp(formula).value
    finally:
        interp.use_cache = True


@pytest.mark.parametrize("text", [
    "∀ p: ∀ n: ∀ t, t1 | Next(t, t1): (Zero(digit(p[n, t])) → Zero(digit(p[n, t1])))",
    "∀ p: ∀ n, n1 | Adj(n, n1): ∀ t: (Zero(digit(p[n, t])) ∧ Zero(digit(p[n1, t])))",
    "∀ p: ∀ n: ∀ t: (Zero(digit(p[n, t])) ∨ (∃ n1 | Adj(n, n1): Zero(digit(p[n1, t]))))",
])
def test_renamed_occurrences_apply_the_grounding_once_with_the_same_value(grid, text):
    sig, interp = grid
    formula = sig.parse(text)
    expected = _uncached(interp, formula)
    interp["digit"].calls = 0
    value = interp(formula).value
    assert interp["digit"].calls == 1
    assert torch.allclose(value, expected)


def test_a_swap_of_two_variables_of_one_dimension_renames_the_axes_correctly(grid):
    # Before(d[n], d[n1]) and Before(d[n1], d[n]) have the same canonical repr, and the second
    # is the first with n and n1 exchanged. Before is not symmetric, so a wrong renaming shows.
    sig, interp = grid
    formula = sig.parse("∀ p: ∀ t: ∀ n, n1: (Before(digit(p[n, t]), digit(p[n1, t])) "
                        "∧ ¬Before(digit(p[n1, t]), digit(p[n, t])))")
    assert torch.allclose(interp(formula).value, _uncached(interp, formula))


def test_a_stochastic_grounding_gives_one_value_to_renamed_occurrences(grid):
    # With dropout, two applications of the CNN differ. digit(p[n, t]) and digit(p[n, t1]) at
    # t1 = t denote the same picture, so they must have the same value within one evaluation.
    sig, interp = grid
    interp["digit"] = Counting(dropout=0.5)
    interp.train()
    formula = sig.parse("∀ p: ∀ n: ∀ t, t1 | Next(t, t1): (Zero(digit(p[n, t])) ↔ Zero(digit(p[n, t1])))")
    interp(formula)
    assert interp["digit"].calls == 1



def test_occurrences_under_different_diagonal_quantifiers_share_one_evaluation(grid):
    # Under 'forall (p, w)' the batch axis of p is named after the pair, and under 'forall p'
    # after p: the value of digit(p[n, t]) is the same up to that name.
    sig, interp = grid
    sig.variable("w", "Digit")
    interp["w"] = torch.rand(3, 2)
    formula = sig.parse("(∀ p: ∀ n: ∀ t: Zero(digit(p[n, t]))) ∧ (∀ (p, w): ∀ n: ∀ t: Before(digit(p[n, t]), w))")
    expected = _uncached(interp, formula)
    interp["digit"].calls = 0
    value = interp(formula).value
    assert interp["digit"].calls == 1
    assert torch.allclose(value, expected)


def test_variables_that_share_an_axis_are_not_confused_with_independent_ones(grid):
    # Before(digit(p[n, t]), w) under 'forall (p, w)' pairs each episode with its own w, and
    # under 'forall p: forall w' with every w: the two must not share a result.
    sig, interp = grid
    sig.variable("w", "Digit")
    interp["w"] = torch.rand(3, 2)
    formula = sig.parse("(∀ (p, w): ∀ n: ∀ t: Before(digit(p[n, t]), w)) "
                        "∧ (∀ p: ∀ w: ∀ n: ∀ t: Before(digit(p[n, t]), w))")
    assert torch.allclose(interp(formula).value, _uncached(interp, formula))

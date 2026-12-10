from __future__ import annotations

import torch

from .base import BinaryConnectiveOperator, UnaryConnectiveOperator, fuzzy_operator
from .conjunction import AndLuk, AndMin, AndProd
from .negation import NotStandard
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, stable_call


@fuzzy_operator
class ImpliesDual(BinaryConnectiveOperator):
    """
    Given a conjunction and a negation, return the implication A -> B = not (A and not B)

    Its settings are those of its conjunction ``and_op``.
    """
    and_op: BinaryConnectiveOperator
    neg_op: UnaryConnectiveOperator

    @property
    def stable(self):
        """``stable`` of the conjunction, where it is stored; assigning it sets it there."""
        return self.and_op.stable

    @stable.setter
    def stable(self, value):
        self.and_op.stable = value

    @property
    def eps(self):
        """``eps`` of the conjunction, where it is stored; assigning it sets it there."""
        return self.and_op.eps

    @eps.setter
    def eps(self, value):
        self.and_op.eps = value

    def __call__(self, x, y) -> torch.Tensor:

        return self.neg_op(self.and_op(x, self.neg_op(y)))


class ImpliesKleeneDienes(ImpliesDual):
    """
    Kleene Dienes fuzzy implication operator: A -> B = torch.maximum(1. - A, B)
    """
    __slots__ = ()

    def __init__(self):
        super().__init__(and_op=AndMin(), neg_op=NotStandard())

    def __repr__(self) -> str:
        return "ImpliesKleeneDienes()"


class ImpliesReichenbach(ImpliesDual):
    """
    Reichenbach fuzzy implication operator: A -> B = 1 - A + A*B
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndProd(stable=stable, eps=eps), neg_op=NotStandard())

    def __repr__(self) -> str:
        return f"ImpliesReichenbach(stable={self.stable}, eps={self.eps})"


class ImpliesLuk(ImpliesDual):
    """
    Lukasiewicz fuzzy implication operator.
    """
    __slots__ = ()

    def __init__(self):
        super().__init__(and_op=AndLuk(), neg_op=NotStandard())

    def __repr__(self) -> str:
        return "ImpliesLuk()"


@fuzzy_operator
class ImpliesGodel(BinaryConnectiveOperator):
    """
    Godel fuzzy implication operator: 1 if x <= y, else y.
    """

    def __call__(self, x, y) -> torch.Tensor:
        return torch.where(torch.le(x, y), torch.ones_like(x), y)


@fuzzy_operator
class ImpliesGoguen(BinaryConnectiveOperator):
    """
    Goguen fuzzy implication operator: 1 if x <= y, else y / x.
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:
        return stable_call(self, stable, x, y)

    def _formula(self, x, y, *, stable):
        below = torch.le(x, y)
        if stable:
            # The clamp keeps the unselected branch finite, so x = 0 gives no NaN gradient.
            return torch.where(below, torch.ones_like(y), y / pi_0(x, self.eps).clamp_min(self.eps))
        # Where x > y, x is positive; elsewhere the division is by 1 and unused.
        return torch.where(below, torch.ones_like(y), y / torch.where(below, torch.ones_like(x), x))


# Equivalence operators
@fuzzy_operator
class Equiv(BinaryConnectiveOperator):
    """
    Equivalence (<->) fuzzy operator.
    """
    and_op: BinaryConnectiveOperator
    implies_op: BinaryConnectiveOperator

    def __call__(self, x, y) -> torch.Tensor:
        op1 = self.implies_op(x, y)
        op2 = self.implies_op(y, x)
        return self.and_op(op1, op2)


@fuzzy_operator
class EquivSimilarity(BinaryConnectiveOperator):
    """
    Equivalence based on absolute difference: 1 - |x - y|.
    This operator has the benefit of non-vanishing gradients, which can
    be helpful during training.
    """
    p: float = 1
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:
        return stable_call(self, stable, x, y)

    def _formula(self, x, y, *, stable):
        diff = torch.abs(x - y)
        if stable:
            diff = pi_0(diff, self.eps)
        return 1.0 - torch.pow(diff, self.p)

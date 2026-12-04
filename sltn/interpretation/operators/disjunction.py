from __future__ import annotations

import torch

from .base import BinaryConnectiveOperator, UnaryConnectiveOperator, fuzzy_operator
from .conjunction import AndAczelAlsina, AndLuk, AndMin, AndProd
from .negation import NotStandard
from .utils import DEFAULT_EPS, DEFAULT_STABLE


@fuzzy_operator
class OrDual(BinaryConnectiveOperator):
    """
    Classical fuzzy disjunction operator: A ∨ B = ¬ (¬A & ¬B)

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
        return self.neg_op(self.and_op(self.neg_op(x), self.neg_op(y)))


class OrMax(OrDual):
    """
    Godel fuzzy disjunction operator (max operator): A ∨ B = max(A, B)
    """
    __slots__ = ()

    def __init__(self):
        super().__init__(and_op=AndMin(), neg_op=NotStandard())

    def __repr__(self) -> str:
        return "OrMax()"


class OrProbSum(OrDual):
    """
    Goguen fuzzy disjunction operator (probabilistic sum).
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndProd(stable=stable, eps=eps), neg_op=NotStandard())

    def __repr__(self) -> str:
        return f"OrProbSum(stable={self.stable}, eps={self.eps})"


class OrAczelAlsina(OrDual):
    """
    Aczél–Alsina fuzzy disjunction, the dual of :class:`AndAczelAlsina`:
    ``1 - exp(-((-log(1 - x)) ** p + (-log(1 - y)) ** p) ** (1 / p))``. ``p = 1`` is the
    probabilistic sum and ``p → ∞`` the maximum.
    """
    __slots__ = ()

    def __init__(self, p=2, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndAczelAlsina(p=p, stable=stable, eps=eps), neg_op=NotStandard())

    @property
    def p(self):
        """``p`` of the conjunction, where it is stored; assigning it sets it there."""
        return self.and_op.p

    @p.setter
    def p(self, value):
        self.and_op.p = value

    def __repr__(self) -> str:
        return f"OrAczelAlsina(p={self.p}, stable={self.stable}, eps={self.eps})"


class OrLuk(OrDual):
    """
    Lukasiewicz fuzzy disjunction operator.
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndLuk(stable=stable, eps=eps), neg_op=NotStandard())

    def __repr__(self) -> str:
        return f"OrLuk(stable={self.stable}, eps={self.eps})"


@fuzzy_operator
class XOrClassical(BinaryConnectiveOperator):
    """
    XOR fuzzy disjunction operator: A ⊕ B = ¬(¬A & ¬B) & ¬(A & B)
    """
    and_op: BinaryConnectiveOperator
    neg_op: UnaryConnectiveOperator

    def __call__(self, x, y) -> torch.Tensor:
        return self.and_op(self.neg_op(self.and_op(self.neg_op(x), self.neg_op(y))), self.neg_op(self.and_op(x, y)))

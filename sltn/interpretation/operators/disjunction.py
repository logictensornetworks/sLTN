from __future__ import annotations

import torch

from .base import BinaryConnectiveOperator, UnaryConnectiveOperator
from .conjunction import AndLuk, AndMin, AndProd
from .negation import NotStandard
from .utils import DEFAULT_EPS, DEFAULT_STABLE


class OrDual(BinaryConnectiveOperator):
    """
    Classical fuzzy disjunction operator: A ∨ B = ¬ (¬A & ¬B)

    Its settings are those of its conjunction ``and_op``.
    """
    def __init__(self, and_op: BinaryConnectiveOperator, neg_op: UnaryConnectiveOperator):

        self.and_op = and_op
        self.neg_op = neg_op

    @property
    def stable(self):
        """``stable`` of the conjunction. Read-only: set it on ``and_op``."""
        return self.and_op.stable

    @property
    def eps(self):
        """``eps`` of the conjunction. Read-only: set it on ``and_op``."""
        return self.and_op.eps

    def __repr__(self) -> str:
        return f"OrDual(and_op={self.and_op}, neg_op={self.neg_op})"

    def __call__(self, x, y) -> torch.Tensor:
        return self.neg_op(self.and_op(self.neg_op(x), self.neg_op(y)))


class OrMax(OrDual):
    """
    Godel fuzzy disjunction operator (max operator): A ∨ B = max(A, B)
    """
    def __init__(self):
        super().__init__(and_op=AndMin(), neg_op=NotStandard())

    def __repr__(self) -> str:
        return "OrMax()"


class OrProbSum(OrDual):
    """
    Goguen fuzzy disjunction operator (probabilistic sum).
    """
    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndProd(stable=stable, eps=eps), neg_op=NotStandard())

    def __repr__(self) -> str:
        return f"OrProbSum(stable={self.stable}, eps={self.eps})"


class OrLuk(OrDual):
    """
    Lukasiewicz fuzzy disjunction operator.
    """
    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(and_op=AndLuk(stable=stable, eps=eps), neg_op=NotStandard())

    def __repr__(self) -> str:
        return f"OrLuk(stable={self.stable}, eps={self.eps})"


class XOrClassical(BinaryConnectiveOperator):
    """
    XOR fuzzy disjunction operator: A ⊕ B = ¬(¬A & ¬B) & ¬(A & B)
    """
    def __init__(self, and_op: BinaryConnectiveOperator, neg_op: UnaryConnectiveOperator):

        self.and_op = and_op
        self.neg_op = neg_op

    def __repr__(self) -> str:
        return f"XOrClassical(and_op={self.and_op}, neg_op={self.neg_op})"

    def __call__(self, x, y) -> torch.Tensor:
        return self.and_op(self.neg_op(self.and_op(self.neg_op(x), self.neg_op(y))), self.neg_op(self.and_op(x, y)))

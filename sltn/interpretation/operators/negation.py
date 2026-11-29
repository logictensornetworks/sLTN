from __future__ import annotations

import torch

from .base import UnaryConnectiveOperator, fuzzy_operator


@fuzzy_operator
class NotStandard(UnaryConnectiveOperator):
    """Standard fuzzy negation: ¬A = 1 - A."""

    def __call__(self, x) -> torch.Tensor:
        return 1. - x


@fuzzy_operator
class NotGodel(UnaryConnectiveOperator):
    """Gödel (crisp) negation: ¬A = 1 if A == 0 else 0."""

    def __call__(self, x) -> torch.Tensor:
        return torch.eq(x, 0.).to(x.dtype)

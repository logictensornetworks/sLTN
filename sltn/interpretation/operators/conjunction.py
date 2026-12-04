from __future__ import annotations

import torch

from .aggregator import AggregAczelAlsina
from .base import BinaryConnectiveOperator, fuzzy_operator
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, pi_1


@fuzzy_operator
class AndMin(BinaryConnectiveOperator):
    """Gödel fuzzy conjunction operator (minimum T-norm)."""

    def __call__(self, x, y) -> torch.Tensor:
        return torch.minimum(x, y)


@fuzzy_operator
class AndProd(BinaryConnectiveOperator):
    """
    Goguen fuzzy conjunction operator (product operator).
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:

        stable = self.stable if stable is None else stable

        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)

        return torch.mul(x, y)


@fuzzy_operator
class AndAczelAlsina(BinaryConnectiveOperator):
    """Aczél–Alsina fuzzy conjunction, ``exp(-((-log x) ** p + (-log y) ** p) ** (1 / p))``:
    :class:`AggregAczelAlsina` on two arguments. ``p = 1`` is the product (:class:`AndProd`)
    and ``p → ∞`` the minimum (:class:`AndMin`).

    :param p: at least 1; a larger ``p`` gives more of the gradient to the smaller argument.
    :param stable: if True, maps inputs to [eps, 1] with pi_0, so the gradient stays finite at 0.
    """
    p: float = 2
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, p=None, stable=None) -> torch.Tensor:
        aggregate = AggregAczelAlsina(p=self.p if p is None else p,
                                      stable=self.stable if stable is None else stable, eps=self.eps)
        return aggregate(torch.stack(torch.broadcast_tensors(x, y)), dim=0)


@fuzzy_operator
class AndPMean(BinaryConnectiveOperator):
    """
    Power mean fuzzy conjunction operator.

    :param stable: if True, maps inputs to [eps, 1] with pi_0, so the gradient stays finite at 0.
    :param p: exponent for the power mean (p=1 gives arithmetic mean).
    """
    stable: bool = DEFAULT_STABLE
    p: float = 1.
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, p=None, stable=None) -> torch.Tensor:

        stable = self.stable if stable is None else stable
        p = self.p if p is None else p

        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)
        return torch.pow((x**p + y**p) / 2., 1./p)


@fuzzy_operator
class AndCos(BinaryConnectiveOperator):
    """
    Tcos T-norm from B. Moser (https://doi.org/10.1016/j.fss.2006.01.007).
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:

        stable = self.stable if stable is None else stable
        if stable:
            x, y = pi_1(x, self.eps), pi_1(y, self.eps)
        return torch.clamp(torch.mul(x, y) - torch.sqrt(1-x**2) * torch.sqrt(1-y**2), min=0.)


@fuzzy_operator
class AndLuk(BinaryConnectiveOperator):
    """
    Lukasiewicz fuzzy conjunction operator.
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:
        stable = self.stable if stable is None else stable

        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)
        return torch.clamp(x + y - 1., min=0., max=1.)

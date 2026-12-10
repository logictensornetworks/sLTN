from __future__ import annotations

import torch

from .aggregator import AggregAczelAlsina
from .base import BinaryConnectiveOperator, fuzzy_operator
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, stable_call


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
        return stable_call(self, stable, x, y)

    def _formula(self, x, y, *, stable):
        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)
        return torch.mul(x, y)


@fuzzy_operator
class AndAczelAlsina(BinaryConnectiveOperator):
    """Aczél–Alsina fuzzy conjunction, ``exp(-((-log x) ** p + (-log y) ** p) ** (1 / p))``:
    :class:`AggregAczelAlsina` on two arguments. ``p = 1`` is the product (:class:`AndProd`)
    and ``p → ∞`` the minimum (:class:`AndMin`).

    :param p: at least 1; a larger ``p`` gives more of the gradient to the smaller argument.
    :param stable: if True, the gradient is taken on inputs mapped to [eps, 1] with pi_0, so it
        stays finite at 0; the value is exact (see :func:`stable_call`).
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

    :param stable: if True, the gradient is taken on inputs mapped to [eps, 1] with pi_0, so it
        stays finite at 0; the value is exact (see :func:`stable_call`).
    :param p: exponent for the power mean, above 0 (p=1 gives arithmetic mean).
    """
    stable: bool = DEFAULT_STABLE
    p: float = 1.
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, p=None, stable=None) -> torch.Tensor:
        p = self.p if p is None else p
        if not p > 0:
            raise ValueError(f"p must be above 0, got {p}.")
        return stable_call(self, stable, x, y, p=p)

    def _formula(self, x, y, *, p, stable):
        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)
        return torch.pow((x**p + y**p) / 2., 1./p)


@fuzzy_operator
class AndCos(BinaryConnectiveOperator):
    """
    Tcos T-norm from B. Moser (https://doi.org/10.1016/j.fss.2006.01.007):
    ``max(0, x y - sqrt(1 - x ** 2) sqrt(1 - y ** 2))``.

    The roots are singular at 1. They are computed as ``sqrt(a (2 - a))`` with ``a = 1 - x``,
    and with *stable* the gradient is taken with ``a`` shifted by :func:`pi_0`: near 0 float32
    represents ``a + eps`` for any small ``eps``, where ``1 - eps`` rounds to 1.
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:
        return stable_call(self, stable, x, y)

    def _formula(self, x, y, *, stable):
        a, b = 1 - x, 1 - y
        if stable:
            a, b = pi_0(a, self.eps), pi_0(b, self.eps)
        return torch.clamp(x * y - torch.sqrt(a * (2 - a)) * torch.sqrt(b * (2 - b)), min=0.)


@fuzzy_operator
class AndLuk(BinaryConnectiveOperator):
    """
    Lukasiewicz fuzzy conjunction operator, ``max(0, x + y - 1)``.
    """

    def __call__(self, x, y) -> torch.Tensor:
        return torch.clamp(x + y - 1., min=0., max=1.)

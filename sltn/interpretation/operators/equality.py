"""Fuzzy equalities between values of a type, for :class:`~sltn.Type` (``equality=``).

A fuzzy equality ``E`` is reflexive (``E(x, x) = 1``), symmetric, and transitive with
respect to a t-norm ``T``: ``T(E(x, y), E(y, z)) <= E(x, z)``. Which t-norm makes it
transitive depends on the equality, and each class below states it. Any kernel with
values in ``[0, 1]`` and ``k(x, x) = 1`` is transitive for the cosine t-norm
(:class:`AndCos`), the weakest of those listed here (B. Moser, "On representing and
generating kernels by fuzzy equivalence relations", JMLR 7, 2006, Theorem 8).

Each equality takes two tensors whose last axis holds the values and returns their
truth values with that axis of size 1, as a predicate grounding does.
"""
from __future__ import annotations

import torch

from .base import fuzzy_operator
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, stable_call


@fuzzy_operator
class EqualityLaplacian:
    """``exp(-alpha ‖x - y‖)``, with the Euclidean norm.

    Transitive for the product t-norm (:class:`AndProd`), and so for :class:`AndLuk` and
    :class:`AndCos`: ``-log`` generates the product, and ``‖x - y‖`` is a metric. The value
    has a corner at ``x = y``, where the gradient is 0. With ``alpha = 1``, the default
    equality of :data:`~sltn.Real` and :data:`~sltn.Complex`.

    Parameters
    ----------
    alpha : float
        Scale, above 0: the distance at which the truth value is ``1 / e`` is ``1 / alpha``.
    """
    alpha: float = 1.

    def __call__(self, x, y) -> torch.Tensor:
        if not self.alpha > 0:
            raise ValueError(f"alpha must be above 0, got {self.alpha}.")
        return torch.exp(-self.alpha * torch.linalg.vector_norm(x - y, dim=-1, keepdim=True))


@fuzzy_operator
class EqualityGaussian:
    """``exp(-‖x - y‖² / sigma²)``, with the Euclidean norm.

    A kernel with ``k(x, x) = 1``, so transitive for :class:`AndCos`. It is not transitive
    for the product or for :class:`AndLuk` in general, since ``‖x - y‖²`` is not a metric.
    The value is smooth, also at ``x = y``.

    Parameters
    ----------
    sigma : float
        Scale, above 0: the distance at which the truth value is ``1 / e``.
    """
    sigma: float = 1.

    def __call__(self, x, y) -> torch.Tensor:
        if not self.sigma > 0:
            raise ValueError(f"sigma must be above 0, got {self.sigma}.")
        return torch.exp(-((x - y) ** 2).sum(-1, keepdim=True) / self.sigma ** 2)


@fuzzy_operator
class EqualitySimplexCosine:
    """``sum_i sqrt(x_i y_i)``, for values on the simplex (see :func:`~sltn.categorical_type`).

    The cosine of the angle between ``sqrt(x)`` and ``sqrt(y)``, two unit vectors when
    ``x`` and ``y`` sum to 1, known as the Bhattacharyya coefficient: a kernel with
    ``k(x, x) = 1``, so transitive for
    :class:`AndCos`, and not for the product or :class:`AndLuk` in general. The value is
    smooth and every class receives a gradient. It differs from the agreement
    ``sum_i x_i y_i``, which is 1 only when ``x`` and ``y`` are the same one-hot vector.

    Parameters
    ----------
    stable : bool
        If ``True``, the gradient is taken on inputs mapped to ``[eps, 1]`` by
        :func:`pi_0`, so that it stays finite where a value is 0; the value is exact (see
        :func:`stable_call`).
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, x, y, stable=None) -> torch.Tensor:
        return stable_call(self, stable, x, y)

    def _formula(self, x, y, *, stable):
        if stable:
            x, y = pi_0(x, self.eps), pi_0(y, self.eps)
        # Rounding of values that sum to 1 up to float32 precision can give 1 + 1e-7.
        return torch.sqrt(x * y).sum(-1, keepdim=True).clamp(0., 1.)


@fuzzy_operator
class EqualityLukasiewicz:
    """``1 - max_i |x_i - y_i|``, for truth values: the Łukasiewicz biresiduum ``x ↔ y``
    of each pair, combined by the minimum.

    Transitive for :class:`AndLuk`, and so for :class:`AndCos`: ``1 - x`` generates the
    Łukasiewicz t-norm, and ``max_i |x_i - y_i|`` is a metric. Classical on crisp values,
    and the gradient does not vanish. The default equality of :data:`~sltn.Bool`.
    """

    def __call__(self, x, y) -> torch.Tensor:
        return 1. - (x - y).abs().amax(-1, keepdim=True)


@fuzzy_operator
class EqualityCrisp:
    """1 where all values are equal, 0 elsewhere: the classical equality, transitive for every
    t-norm. It gives no gradient. The default equality of :data:`~sltn.Int`.
    """

    def __call__(self, x, y) -> torch.Tensor:
        return (x == y).all(-1, keepdim=True).to(torch.get_default_dtype())


@fuzzy_operator
class EqualityRatio:
    """``prod_i min(x_i, y_i) / max(x_i, y_i)``, for positive values: the product
    biresiduum ``x ↔ y`` of each pair, combined by the product. It is
    ``exp(-sum_i |log x_i - log y_i|)``, so it depends only on the ratios and needs no
    scale.

    Transitive for the product t-norm (:class:`AndProd`), and so for :class:`AndLuk` and
    :class:`AndCos`. The default equality of :data:`~sltn.PositiveReal`.
    """

    def __call__(self, x, y) -> torch.Tensor:
        return (torch.minimum(x, y) / torch.maximum(x, y)).prod(-1, keepdim=True)


@fuzzy_operator
class EqualityCosine:
    """``(1 + cos(x, y)) / 2``, for directions such as normalised embeddings (see
    :func:`~sltn.unit_type`).

    Half the constant kernel plus half the cosine kernel: a kernel with ``k(x, x) = 1``, so
    transitive for :class:`AndCos`, and not for the product or :class:`AndLuk` in general.
    It is 1 for the same direction, 1/2 for orthogonal ones and 0 for opposite ones, needs
    no scale, and is smooth. The vectors are normalised before the cosine is taken.
    """

    def __call__(self, x, y) -> torch.Tensor:
        tiny = torch.finfo(x.dtype).tiny
        cos = (x * y).sum(-1, keepdim=True) / (
            torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(tiny)
            * torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp_min(tiny))
        return ((1. + cos) / 2.).clamp(0., 1.)

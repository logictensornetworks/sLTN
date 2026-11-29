from __future__ import annotations

import torch

from .base import AggregationOperator, fuzzy_operator
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, safe_div


def _mask_weights(xs, mask):
    """Return *xs* and *mask* broadcast to one shape, the mask as float weights.

    Broadcasting lets the weighted means count every entry a partial mask spans.
    """
    return torch.broadcast_tensors(xs, mask.to(xs.dtype))


def _check_k(k: int) -> int:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")
    return k


def _extremum(xs, dim, keepdim, mask, k: int, largest: bool):
    """The mean of the *k* largest (or smallest) values over *dim*: the max (min) for k = 1.

    The *k* values are taken over all the reduced dims jointly. A mask only decides
    whether an entry takes part (weight above 0): soft weights are not used, and the
    mask receives no gradient.
    """
    k = _check_k(k)

    # Normalise dims; None reduces over every dim, as torch.mean does.
    if dim is None:
        dims = list(range(xs.ndim))
    else:
        dims = [dim] if isinstance(dim, int) else list(dim)
    dims = sorted(d % xs.ndim for d in dims)
    kept = [d for d in range(xs.ndim) if d not in dims]

    # Flatten the reduced dims into one trailing dim, so that the k extreme
    # values are taken over all of them jointly, not one dim at a time.
    def flatten(t):
        return t.permute(kept + dims).reshape(*[t.shape[d] for d in kept], -1)

    flat = flatten(xs)
    k    = min(k, flat.shape[-1])

    if mask is None:
        vals, _ = torch.topk(flat, k=k, dim=-1, largest=largest, sorted=False)
        result  = torch.mean(vals, dim=-1)
    else:
        # Masked-out entries are filled with -inf / +inf so they are only
        # selected when fewer than k entries are valid; the mean is then
        # taken over the valid selected entries only.
        xs, w = _mask_weights(xs, mask)
        flat, valid = flatten(xs), flatten(w > 0)
        fill = float("-inf") if largest else float("inf")
        vals, idx = torch.topk(torch.where(valid, flat, fill), k=k, dim=-1,
                               largest=largest, sorted=False)
        sel   = torch.gather(valid, -1, idx)
        count = sel.sum(dim=-1)
        total = torch.where(sel, vals, torch.zeros_like(vals)).sum(dim=-1)
        result = total / count.clamp(min=1)

    if keepdim:
        for d in dims:
            result = result.unsqueeze(d)
    return result


@fuzzy_operator
class AggregMin(AggregationOperator):
    """Min fuzzy aggregation: mean of the bottom-k values (default k=1 is true min).

    Parameters
    ----------
    bottom_k : int
        Number of smallest values to average, at least 1.  Default: 1 (true min).
    """
    bottom_k: int = 1

    def __post_init__(self) -> None:
        _check_k(self.bottom_k)

    def __call__(self, xs, dim=None, keepdim=False, mask=None, bottom_k=None):
        k = self.bottom_k if bottom_k is None else bottom_k
        return _extremum(xs, dim, keepdim, mask, k, largest=False)


@fuzzy_operator
class AggregMax(AggregationOperator):
    """Max fuzzy aggregation: mean of the top-k values (default k=1 is true max).

    Parameters
    ----------
    top_k : int
        Number of largest values to average, at least 1.  Default: 1 (true max).
    """
    top_k: int = 1

    def __post_init__(self) -> None:
        _check_k(self.top_k)

    def __call__(self, xs, dim=None, keepdim=False, mask=None, top_k=None):
        k = self.top_k if top_k is None else top_k
        return _extremum(xs, dim, keepdim, mask, k, largest=True)


@fuzzy_operator
class AggregGeometricMean(AggregationOperator):
    """Geometric mean fuzzy aggregation operator.

    Parameters
    ----------
    stable : bool
        If ``True``, maps inputs to ``[eps, 1]`` with :func:`pi_0` before
        taking the log, so the value and gradient stay finite at 0.
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.

    Notes
    -----
    The geometric mean is the limit of :class:`AggregPMean` as ``p → 0`` and
    behaves like a normalised product, i.e. a soft ∀.  With a mask it is the
    weighted geometric mean ``exp(sum(w_i * log(x_i)) / sum(w_i))``.
    """
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, xs, dim=None, mask=None, keepdim=False, stable=None):
        stable = self.stable if stable is None else stable

        if stable:
            xs = pi_0(xs, self.eps)

        if mask is not None:
            # Zero-weight entries are replaced by 1 (log 1 = 0) so they never
            # contribute and log(0) never gives 0 * -inf = NaN.
            xs, w = _mask_weights(xs, mask)
            safe_xs     = torch.where(w > 0, xs, torch.ones_like(xs))
            log_xs      = torch.log(safe_xs)
            numerator   = torch.sum(w * log_xs, dim=dim, keepdim=keepdim)
            denominator = torch.sum(w,          dim=dim, keepdim=keepdim)
            mean_log    = safe_div(numerator, denominator)
        else:
            mean_log = torch.mean(torch.log(xs), dim=dim, keepdim=keepdim)

        return torch.exp(mean_log)


@fuzzy_operator
class AggregPMean(AggregationOperator):
    """pMean fuzzy aggregation operator, ``(mean(x_i ** p)) ** (1 / p)``.

    For ``p >= 1`` it lies between the arithmetic mean and the max and suits
    ∃; for ``p < 1`` it moves towards the min and suits ∀.  ``p = 0`` is the
    geometric mean.  With a mask it is the weighted mean
    ``(sum(w_i * x_i ** p) / sum(w_i)) ** (1 / p)``.
    """
    p: float = 2
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, xs, dim=None, keepdim=False, mask=None, p=None, stable=None):

        p = self.p if p is None else p
        stable = self.stable if stable is None else stable

        if p == 0:
            # The p-mean tends to the geometric mean as p -> 0.
            return AggregGeometricMean(stable=stable, eps=self.eps)(xs, dim=dim, keepdim=keepdim, mask=mask)

        if stable:
            # Protects inner pow for p < 1
            xs = pi_0(xs, self.eps)

        if mask is not None:
            xs, w = _mask_weights(xs, mask)
            # Masked-out entries get a finite placeholder: 0 ** p is inf for p < 0.
            xs_pow      = torch.pow(torch.where(w > 0, xs, torch.ones_like(xs)), p)
            numerator   = torch.sum(w * xs_pow, dim=dim, keepdim=keepdim)
            denominator = torch.sum(w,          dim=dim, keepdim=keepdim)
            empty       = denominator == 0
            mean_val    = safe_div(numerator, denominator)
            if stable:
                mean_val = pi_0(mean_val, self.eps)
            # An empty mask gives a finite value with finite gradients, also for p < 0.
            return torch.pow(torch.where(empty, torch.ones_like(mean_val), mean_val), 1 / p)
        else:
            mean_val = torch.mean(torch.pow(xs, p), dim=dim, keepdim=keepdim)
            if stable:
                mean_val = pi_0(mean_val, self.eps)
            return torch.pow(mean_val, 1 / p)


@fuzzy_operator
class AggregDual(AggregationOperator):
    """The dual of an aggregator: ``1 - agg_op(1 - xs)``, as ∀ x φ = ¬∃ x ¬φ.

    Its settings are those of ``agg_op``.
    """
    agg_op: AggregationOperator

    @property
    def stable(self):
        """``stable`` of ``agg_op``, where it is stored; assigning it sets it there."""
        return self.agg_op.stable

    @stable.setter
    def stable(self, value):
        self.agg_op.stable = value

    @property
    def eps(self):
        """``eps`` of ``agg_op``, where it is stored; assigning it sets it there."""
        return self.agg_op.eps

    @eps.setter
    def eps(self, value):
        self.agg_op.eps = value

    def __call__(self, xs, dim=None, keepdim=False, mask=None, **kwargs):
        return 1. - self.agg_op(1. - xs, dim=dim, keepdim=keepdim, mask=mask, **kwargs)


class AggregPMeanError(AggregDual):
    """pMeanError fuzzy aggregation operator, the dual of :class:`AggregPMean`:
    ``1 - pMean(1 - xs)``."""
    __slots__ = ()

    def __init__(self, p=2, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(AggregPMean(p=p, stable=stable, eps=eps))

    @property
    def p(self):
        """``p`` of the pMean, where it is stored; assigning it sets it there (e.g. to anneal it)."""
        return self.agg_op.p

    @p.setter
    def p(self, value):
        self.agg_op.p = value

    def __repr__(self):
        return f"AggregPMeanError(p={self.p}, stable={self.stable}, eps={self.eps})"

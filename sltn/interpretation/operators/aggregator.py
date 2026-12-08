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


def _kth(xs, dim, keepdim, mask, k: int, largest: bool):
    """The *k*-th largest (or smallest) value over *dim*: the max (min) for k = 1.

    The value is taken over all the reduced dims jointly. A mask only decides whether
    an entry takes part (weight above 0): soft weights are not used, and the mask
    receives no gradient. With fewer than *k* entries taking part, the result is 0 for
    the largest ("at least k hold" is false) and 1 for the smallest ("fewer than k
    fail" is true).
    """
    k = _check_k(k)

    # Normalise dims; None reduces over every dim, as torch.mean does.
    if dim is None:
        dims = list(range(xs.ndim))
    else:
        dims = [dim] if isinstance(dim, int) else list(dim)
    dims = sorted(d % xs.ndim for d in dims)
    kept = [d for d in range(xs.ndim) if d not in dims]

    # Flatten the reduced dims into one trailing dim, so that the k-th value is taken
    # over all of them jointly, not one dim at a time.
    def flatten(t):
        return t.permute(kept + dims).reshape(*[t.shape[d] for d in kept], -1)

    if mask is not None:
        xs, w = _mask_weights(xs, mask)
    flat = flatten(xs)
    too_few = 0.0 if largest else 1.0
    if k > flat.shape[-1]:
        result = flat.new_full(flat.shape[:-1], too_few)
    else:
        if mask is not None:
            # Entries left out are filled with -inf / +inf, so that they come after every
            # entry taking part; the count of the entries taking part decides the rest.
            valid = flatten(w > 0)
            flat = torch.where(valid, flat, float("-inf") if largest else float("inf"))
        result = torch.topk(flat, k=k, dim=-1, largest=largest, sorted=True).values[..., -1]
        if mask is not None:
            result = torch.where(valid.sum(dim=-1) >= k, result, torch.full_like(result, too_few))

    if keepdim:
        for d in dims:
            result = result.unsqueeze(d)
    return result


@fuzzy_operator
class AggregMin(AggregationOperator):
    """Min fuzzy aggregation, extended to the k-th smallest value: a ∀.

    ``k = 1`` (default) is the minimum. For ``k > 1`` the result is the k-th smallest
    value: on crisp values it is 1 if fewer than ``k`` arguments are 0, so it reads "all
    but at most ``k - 1`` hold". It is the dual of :class:`AggregMax` with the same ``k``:
    ``AggregMin(k)(x) = 1 - AggregMax(k)(1 - x)``. Only the k-th smallest argument
    receives a gradient.

    The value is taken over all the reduced dims jointly. A mask only decides whether an
    entry takes part (weight above 0). With fewer than ``k`` entries taking part, the
    result is 1.

    Parameters
    ----------
    k : int
        Rank of the value returned, at least 1. Default: 1 (the minimum).
    """
    k: int = 1

    def __post_init__(self) -> None:
        _check_k(self.k)

    def __call__(self, xs, dim=None, keepdim=False, mask=None, k=None):
        return _kth(xs, dim, keepdim, mask, self.k if k is None else k, largest=False)


@fuzzy_operator
class AggregMax(AggregationOperator):
    """Max fuzzy aggregation, extended to the k-th largest value: an ∃.

    ``k = 1`` (default) is the maximum. For ``k > 1`` the result is the k-th largest
    value: on crisp values it is 1 if at least ``k`` arguments are 1, so it reads "at
    least ``k`` hold", the Gödel counting quantifier. It is the dual of
    :class:`AggregMin` with the same ``k``. Only the k-th largest argument receives a
    gradient.

    "Exactly k" is ``AggregMax(k) ∧ ¬AggregMax(k + 1)``, which with the minimum for ∧ is
    ``min(x_(k), 1 - x_(k+1))`` (:class:`CountGodel`).

    The value is taken over all the reduced dims jointly. A mask only decides whether an
    entry takes part (weight above 0). With fewer than ``k`` entries taking part, the
    result is 0.

    Parameters
    ----------
    k : int
        Rank of the value returned, at least 1. Default: 1 (the maximum).
    """
    k: int = 1

    def __post_init__(self) -> None:
        _check_k(self.k)

    def __call__(self, xs, dim=None, keepdim=False, mask=None, k=None):
        return _kth(xs, dim, keepdim, mask, self.k if k is None else k, largest=True)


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


@fuzzy_operator
class AggregAczelAlsina(AggregationOperator):
    """Aczél–Alsina fuzzy aggregation, ``exp(-(sum_i (-log x_i) ** p) ** (1 / p))``: the
    Aczél–Alsina t-norm extended to many arguments, a ∀.

    It is the p-norm of the values ``u_i = -log x_i``, which map 1 to 0 and 0 to infinity.
    ``p = 1`` is the product (:class:`AggregProd`) and ``p → ∞`` the minimum, so ``p``
    moves from the one to the other, as in :class:`AggregPMeanError`. Unlike a mean, it
    agrees with classical logic on crisp values (0 as soon as one argument is 0, 1 if all
    are 1) and stays close to it near them: a single argument ``1 - δ`` among ones gives
    ``1 - δ``. Every argument receives a gradient, the smallest ones the largest share.
    With a mask it is ``exp(-(sum_i w_i u_i ** p) ** (1 / p))``: an entry of weight 0 is
    left out, and the empty ∀ is 1.

    Parameters
    ----------
    p : float
        At least 1; ``float("inf")`` gives the minimum.
    stable : bool
        If ``True``, maps inputs to ``[eps, 1]`` with :func:`pi_0`, so that values and
        gradients stay finite at 0. Otherwise an argument 0 gives a value below the
        smallest positive float, and no gradient to that argument.
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    p: float = 2
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, xs, dim=None, keepdim=False, mask=None, p=None, stable=None):
        p = self.p if p is None else p
        stable = self.stable if stable is None else stable
        if not p >= 1:
            raise ValueError(f"p must be at least 1, got {p}.")
        if stable:
            xs = pi_0(xs, self.eps)
        u = -torch.log(xs.clamp_min(torch.finfo(xs.dtype).tiny))
        w = None
        if mask is not None:
            u, w = _mask_weights(u, mask)
            u = torch.where(w > 0, u, torch.zeros_like(u))   # a left-out entry counts as 1
        dims = tuple(range(u.ndim)) if dim is None else (dim,) if isinstance(dim, int) else tuple(dim)
        # The p-norm is computed as m * (sum (u / m) ** p) ** (1 / p), with m the largest u,
        # so that u ** p neither overflows nor underflows for large p.
        m = torch.amax(u, dim=dims, keepdim=True)
        if p == float("inf"):
            norm = m
        else:
            safe_m = torch.where(m > 0, m, torch.ones_like(m))
            r = torch.pow(u / safe_m, p)
            if w is not None:
                r = w * r
            s = r.sum(dim=dims, keepdim=True)
            norm = m * torch.pow(torch.where(m > 0, s, torch.ones_like(s)), 1 / p)
        if not keepdim:
            norm = norm.squeeze(dims) if norm.ndim else norm
        return torch.exp(-norm)


class AggregAczelAlsinaDual(AggregDual):
    """The dual of :class:`AggregAczelAlsina`: ``1 - exp(-(sum_i (-log(1 - x_i)) ** p) ** (1 / p))``,
    the Aczél–Alsina t-conorm, an ∃.

    ``p = 1`` is the probabilistic sum (:class:`AggregProbSum`) and ``p → ∞`` the maximum.
    It is exactly 1 as soon as one argument is 1, whatever the others: ``-log(1 - x)`` maps 1
    to infinity, so the p-norm is infinite. If every argument is below 1, so is the value.
    A single argument ``1 - δ`` among zeros gives ``1 - δ``, whereas a mean lowers it. Many
    small values add up: n arguments ``ε`` give about ``n ** (1 / p) * ε``.
    """
    __slots__ = ()

    def __init__(self, p=2, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(AggregAczelAlsina(p=p, stable=stable, eps=eps))

    @property
    def p(self):
        """``p`` of the Aczél–Alsina ∀, where it is stored; assigning it sets it there."""
        return self.agg_op.p

    @p.setter
    def p(self, value):
        self.agg_op.p = value

    def __repr__(self):
        return f"AggregAczelAlsinaDual(p={self.p}, stable={self.stable}, eps={self.eps})"


class AggregProd(AggregAczelAlsina):
    """Product fuzzy aggregation, ``prod(x_i)``: the product t-norm extended to many
    arguments, a ∀ (e.g. ``G`` over time in the product semantics of LTLf).

    It is :class:`AggregAczelAlsina` with ``p = 1``, which ``p`` keeps. Unlike a mean, every
    argument receives a gradient, and the value decreases with the number of arguments.
    With a mask it is ``prod(x_i ** w_i)``: an entry of weight 0 is left out, and a soft
    weight lowers its influence.

    Parameters
    ----------
    stable : bool
        If ``True``, maps inputs to ``[eps, 1]`` with :func:`pi_0`. Otherwise an argument
        at exactly 0 gives no gradient, since the product is computed from logarithms.
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=1, stable=stable, eps=eps)

    def __setattr__(self, name, value):
        if name == "p" and value != 1:
            raise AttributeError(f"AggregProd has p = 1; use AggregAczelAlsina(p={value}) for another exponent.")
        super().__setattr__(name, value)

    def __call__(self, xs, dim=None, keepdim=False, mask=None, stable=None):
        return super().__call__(xs, dim=dim, keepdim=keepdim, mask=mask, p=1, stable=stable)

    def __repr__(self):
        return f"AggregProd(stable={self.stable}, eps={self.eps})"


class AggregProbSum(AggregAczelAlsinaDual):
    """Probabilistic-sum fuzzy aggregation, the dual of :class:`AggregProd`:
    ``1 - prod(1 - x_i)``, an ∃ (e.g. ``F`` over time in the product semantics of LTLf).
    It is :class:`AggregAczelAlsinaDual` with ``p = 1``."""
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        AggregDual.__init__(self, AggregProd(stable=stable, eps=eps))

    def __repr__(self):
        return f"AggregProbSum(stable={self.stable}, eps={self.eps})"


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

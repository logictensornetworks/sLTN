from __future__ import annotations

import math
from abc import abstractmethod

import torch

from .base import AggregationOperator, fuzzy_operator
from .utils import DEFAULT_EPS, DEFAULT_STABLE, pi_0, safe_div, stable_call


@fuzzy_operator
class AggregMin(AggregationOperator):
    """Min fuzzy aggregation, extended to the k-th smallest value: a ∀.

    ``k = 1`` (default) is the minimum. For ``k > 1`` the result is the k-th smallest
    value: on crisp values it is 1 if fewer than ``k`` arguments are 0, so it reads "all
    but at most ``k - 1`` hold". Only the k-th smallest argument receives a gradient.

    The value is taken over all the reduced dims jointly. A mask gives each entry a weight
    ``w`` in [0, 1], and the entry enters as ``max(1 - w, x)``, the Dubois–Prade weighted
    minimum ``min_i max(1 - w_i, x_i)`` for ``k = 1``: an entry of weight 1 enters as itself,
    an entry of weight 0 as 1, which leaves it out, and the mask receives a gradient where
    ``1 - w > x``. With fewer than ``k`` entries, the result is 1.

    Parameters
    ----------
    k : int
        Rank of the value returned, at least 1. Default: 1 (the minimum).
    """
    k: int = 1

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}.")

    def __call__(self, xs, dim=None, keepdim=False, mask=None):
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}.")
        dims = list(range(xs.ndim)) if dim is None else [dim] if isinstance(dim, int) else list(dim)
        dims = sorted(d % xs.ndim for d in dims)
        kept = [d for d in range(xs.ndim) if d not in dims]

        # The reduced dims are flattened into one trailing dim, so that the k-th value is
        # taken over all of them jointly.
        def flatten(t):
            return t.permute(kept + dims).reshape(*[t.shape[d] for d in kept], -1)

        if mask is not None:
            # Broadcasting lets a mask over some dims weight every entry it spans.
            xs, w = torch.broadcast_tensors(xs, mask.to(xs.dtype))
            xs = torch.maximum(1. - w, xs)
        flat = flatten(xs)
        if self.k > flat.shape[-1]:
            result = flat.new_ones(flat.shape[:-1])
        else:
            result = torch.topk(flat, k=self.k, dim=-1, largest=False, sorted=True).values[..., -1]

        if keepdim:
            for d in dims:
                result = result.unsqueeze(d)
        return result


def _safe_pow(base, exponent):
    """``base ** exponent`` for ``base >= 0`` and ``exponent > 0``. Below 1 the gradient of
    the power is infinite where ``base`` is 0; there it is taken as 0."""
    if exponent >= 1:
        return torch.pow(base, exponent)
    zero = base == 0
    power = torch.pow(torch.where(zero, torch.ones_like(base), base), exponent)
    return torch.where(zero, torch.zeros_like(base), power)


def _power_norm(u, p, dim, keepdim, mask, mean):
    """``(sum_i w_i u_i ** p) ** (1 / p)`` over *dim* for ``u >= 0`` and ``p > 0``, divided
    inside the root by ``sum_i w_i`` (or by the number of entries) if *mean*.

    The powers are taken on ``u_i / m``, with ``m`` the largest ``u_i`` of positive weight,
    and the root is multiplied by ``m``: the value is the same, and ``u ** p`` neither
    underflows nor overflows for a large ``p``. An entry of weight 0 adds nothing. Returns
    the value and, if *mean*, a mask of the results with no weight.
    """
    dims = tuple(range(u.ndim)) if dim is None else (dim,) if isinstance(dim, int) else tuple(dim)
    w = None
    if mask is not None:
        u, w = torch.broadcast_tensors(u, mask.to(u.dtype))
        u = torch.where(w > 0, u, torch.zeros_like(u))
    m = torch.amax(u, dim=dims, keepdim=True).detach()
    m = torch.where(m > 0, m, torch.ones_like(m))   # all u_i are 0: the powers need no rescaling
    r = _safe_pow(u / m, p)
    if w is not None:
        r = w * r
    total = r.sum(dim=dims, keepdim=True)
    empty = None
    if mean:
        n = w.sum(dim=dims, keepdim=True) if w is not None else torch.full_like(total, math.prod(u.shape[d] for d in dims))
        empty = n == 0
        total = safe_div(total, n)
    norm = m * _safe_pow(total, 1 / p)
    if not keepdim:
        norm = norm.squeeze(dims) if norm.ndim else norm
        empty = None if empty is None else (empty.squeeze(dims) if empty.ndim else empty)
    return norm, empty


def _implied_by_guard(op, xs, mask, stable):
    """Each entry ``x`` of guard weight ``w`` replaced by ``¬w ∨ x``, the guard read as the
    antecedent of an implication, with the t-norm ``T`` of the ∀ aggregator *op* and its
    dual t-conorm: ``1 - T(w, 1 - x)``.

    An entry of weight 1 is kept and an entry of weight 0 becomes 1, which leaves it out,
    with exact values; the gradient is that of ``1 - T(w, 1 - x)`` at every weight.
    """
    xs, w = torch.broadcast_tensors(xs, mask.to(xs.dtype))
    # T(0, b) = 0 for every b: an entry of weight 0 passes no gradient to x, whatever the surrogate.
    body = torch.where(w == 0, xs.detach(), xs)
    implied = 1. - op._formula(torch.stack([w, 1. - body], -1), -1, False, None, stable=stable)
    exact = torch.where(w == 1, xs, torch.where(w == 0, torch.ones_like(xs), implied))
    return implied + (exact - implied).detach()


class AggregGenerated(AggregationOperator):
    """Base of the aggregators given by an additive generator ``g``: a continuous, strictly
    decreasing map of ``[0, 1]`` onto ``[0, g(0)]``, with ``g(1) = 0`` and ``g(0)`` finite
    or infinite.

    The aggregator has two forms, chosen with ``mean``:

    - the sum form, ``g⁻¹(min(sum_i g(x_i), g(0)))``, is the t-norm generated by ``g``
      extended to many arguments: a ∀ that agrees with classical logic on crisp values
      and lies below the minimum;
    - the mean form, ``g⁻¹(mean_i g(x_i))``, is the quasi-arithmetic mean of ``g``: it
      lies between the minimum and the maximum, and agrees with classical logic on crisp
      values only if ``g(0)`` is infinite.

    The generator ``-log x`` gives the product and the geometric mean, ``1 - x`` the
    Łukasiewicz t-norm and the arithmetic mean. :class:`AggregDual` gives the t-conorm, or
    the dual mean, for ∃.

    A mask of weights ``w`` enters the two forms differently. In the mean form each
    ``g(x_i)`` is multiplied by ``w_i`` and the sum divided by ``sum_i w_i``: the guard gives
    the weight of each instance in a sub-population, and only the ratios of the weights
    count. In the sum form the guard is read as the antecedent of an implication: each
    entry becomes ``S(1 - w_i, x_i) = 1 - T(w_i, 1 - x_i)``, with the t-norm ``T`` of the
    aggregator and its dual t-conorm ``S``, and the t-norm is taken over these entries. In
    both forms an entry of weight 0 is left out and the empty ∀ is 1.
    """
    __slots__ = ()

    # A family computes with h = a + b * g, b != 0, which gives the same two forms and is
    # chosen for accuracy (x ** p in place of (1 - x ** p) / p). _h and _h_inv apply the
    # stable shifts of the family, which give the gradient only (see stable_call); _h_one
    # and _h_zero are h(1) and h(0).

    @abstractmethod
    def _h(self, xs, stable): ...

    @abstractmethod
    def _h_inv(self, h, stable): ...

    @abstractmethod
    def _h_one(self): ...

    @abstractmethod
    def _h_zero(self): ...

    def _sum_form(self, h_sum, total):
        # The sum form in terms of h, before the inverse: sum_i w_i h(x_i) + h(1) (1 - sum_i w_i),
        # kept between h(1) and h(0).
        h_one, h_zero = self._h_one(), self._h_zero()
        return (h_sum + h_one * (1 - total)).clamp(min(h_one, h_zero), max(h_one, h_zero))

    def __call__(self, xs, dim=None, keepdim=False, mask=None, stable=None):
        return stable_call(self, stable, xs, dim=dim, keepdim=keepdim, mask=mask)

    def _formula(self, xs, dim, keepdim, mask, *, stable):
        if mask is not None and not self.mean:
            xs, mask = _implied_by_guard(self, xs, mask, stable), None
        if mask is None:
            h = self._h(xs, stable)
            if self.mean:
                return self._h_inv(torch.mean(h, dim=dim, keepdim=keepdim), stable)
            h_sum = torch.sum(h, dim=dim, keepdim=keepdim)
            dims = range(h.ndim) if dim is None else [dim] if isinstance(dim, int) else dim
            n = math.prod(h.shape[d] for d in dims)   # entries per result
            return self._h_inv(self._sum_form(h_sum, n), stable)
        xs, w = torch.broadcast_tensors(xs, mask.to(xs.dtype))
        # A left-out entry is replaced by 1, the neutral element, and adds nothing.
        h = self._h(torch.where(w > 0, xs, torch.ones_like(xs)), stable)
        h_sum = torch.sum(w * h, dim=dim, keepdim=keepdim)
        total = torch.sum(w, dim=dim, keepdim=keepdim)
        h_agg = safe_div(h_sum, total)
        # The empty ∀ is 1. There the inverse is taken at an inner point, where its gradient is finite.
        empty = total == 0
        inner = self._h(xs.new_tensor(0.5), stable)
        value = self._h_inv(torch.where(empty, inner, h_agg), stable)
        return torch.where(empty, torch.ones_like(value), value)


@fuzzy_operator
class AggregSchweizerSklar(AggregGenerated):
    """Schweizer–Sklar fuzzy aggregation, with generator ``(1 - x ** p) / p``, and ``-log x``
    for ``p = 0``.

    The sum form, ``max(0, sum_i x_i ** p - (n - 1)) ** (1 / p)``, is the Schweizer–Sklar
    t-norm, a ∀: ``p = 0`` is the product and ``p = 1`` the Łukasiewicz t-norm. For
    ``p > 0`` it is 0 as soon as ``sum_i x_i ** p`` falls to ``n - 1``, and there gives no
    gradient. The mean form is :class:`AggregPMean`, and :class:`AggregGeometricMean` for
    ``p = 0``.

    Parameters
    ----------
    p : float
        At least 0. A negative ``p`` is not supported: its powers overflow float32 near 0.
        :class:`AggregAczelAlsina` leans towards the smallest arguments instead.
    mean : bool
        If ``True``, the mean form; otherwise the sum form.
    stable : bool
        If ``True``, the gradient is taken with the arguments, and the aggregate of their
        powers, mapped to ``[eps, 1]`` by :func:`pi_0`, so that it stays finite at 0; the
        value is exact (see :func:`stable_call`).
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    p: float = 0
    mean: bool = False
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def _h(self, xs, stable):
        if not self.p >= 0:
            raise ValueError(f"p must be at least 0, got {self.p}.")
        if stable:
            xs = pi_0(xs, self.eps)
        if self.p == 0:
            return -torch.log(xs)
        return _safe_pow(xs, self.p)

    def _h_inv(self, h, stable):
        if self.p == 0:
            return torch.exp(-h)
        if stable:
            h = pi_0(h, self.eps)
        return _safe_pow(h, 1 / self.p)

    def _h_one(self):
        return 0. if self.p == 0 else 1.

    def _h_zero(self):
        return float("inf") if self.p == 0 else 0.

    def _formula(self, xs, dim, keepdim, mask, *, stable):
        # The exact p-mean is a p-norm, computed by _power_norm so that a large p does not
        # underflow; the stable formula, which gives the gradient only, is that of the generator.
        if stable or self.p == 0 or not self.mean:
            return AggregGenerated._formula(self, xs, dim, keepdim, mask, stable=stable)
        if not self.p > 0:
            raise ValueError(f"p must be at least 0, got {self.p}.")
        norm, empty = _power_norm(xs, self.p, dim, keepdim, mask, mean=True)
        return torch.where(empty, torch.ones_like(norm), norm)   # the empty ∀ is 1


class AggregPMean(AggregSchweizerSklar):
    """pMean fuzzy aggregation, ``(mean_i x_i ** p) ** (1 / p)``: the mean form of
    :class:`AggregSchweizerSklar`.

    For ``p >= 1`` it lies between the arithmetic mean and the maximum and suits ∃; for
    ``0 <= p < 1`` it lies between the geometric and the arithmetic mean. ``p = 0`` is the
    geometric mean, and ``p`` must be at least 0.
    ``stable`` and ``eps`` are those of :class:`AggregSchweizerSklar`.
    """
    __slots__ = ()

    def __init__(self, p=2, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=p, mean=True, stable=stable, eps=eps)

    def __repr__(self):
        return f"AggregPMean(p={self.p!r}, stable={self.stable!r}, eps={self.eps!r})"


class AggregGeometricMean(AggregSchweizerSklar):
    """Geometric mean fuzzy aggregation, ``exp(mean_i log x_i)``: the mean form of
    :class:`AggregSchweizerSklar` with ``p = 0``, and the limit of :class:`AggregPMean` as
    ``p → 0``. It is the product normalised by the number of arguments, and is 0 as soon as
    one argument is 0. ``stable`` and ``eps`` are those of :class:`AggregSchweizerSklar`.
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=0, mean=True, stable=stable, eps=eps)

    def __repr__(self):
        return f"AggregGeometricMean(stable={self.stable!r}, eps={self.eps!r})"


@fuzzy_operator
class AggregYager(AggregGenerated):
    """Yager fuzzy aggregation, with generator ``(1 - x) ** p``: :class:`AggregSchweizerSklar`
    applied to the errors ``1 - x_i``.

    The sum form, ``1 - min(1, (sum_i (1 - x_i) ** p) ** (1 / p))``, is the Yager t-norm, a
    ∀: ``p = 1`` is the Łukasiewicz t-norm (:class:`AggregLuk`) and ``p → ∞`` the minimum.
    It is 0 as soon as the p-norm of the errors reaches 1, and there gives no gradient. The
    mean form is :class:`AggregPMeanError`.

    Parameters
    ----------
    p : float
        Above 0.
    mean : bool
        If ``True``, the mean form; otherwise the sum form.
    stable : bool
        If ``True``, the gradient is taken with the errors, and the aggregate of their
        powers, mapped to ``[eps, 1]`` by :func:`pi_0`, so that it stays finite where the
        errors are 0; the value is exact (see :func:`stable_call`).
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    p: float = 2
    mean: bool = False
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    # Schweizer–Sklar on the errors 1 - x: its methods are reused, on the same fields.

    def _h(self, xs, stable):
        if not self.p > 0:
            raise ValueError(f"p must be above 0, got {self.p}.")
        return AggregSchweizerSklar._h(self, 1. - xs, stable)

    def _h_inv(self, h, stable):
        return 1. - AggregSchweizerSklar._h_inv(self, h, stable)

    def _h_one(self):
        return AggregSchweizerSklar._h_zero(self)

    def _h_zero(self):
        return AggregSchweizerSklar._h_one(self)

    def _formula(self, xs, dim, keepdim, mask, *, stable):
        # The exact value is 1 minus the p-norm of the errors, computed by _power_norm so that
        # a large p does not underflow; the sum form is 0 once the norm reaches 1. The stable
        # formula, which gives the gradient only, is that of the generator.
        if stable:
            return AggregGenerated._formula(self, xs, dim, keepdim, mask, stable=True)
        if not self.p > 0:
            raise ValueError(f"p must be above 0, got {self.p}.")
        if mask is not None and not self.mean:
            xs, mask = _implied_by_guard(self, xs, mask, stable), None
        norm, _ = _power_norm(1. - xs, self.p, dim, keepdim, mask, mean=self.mean)
        return 1. - (norm if self.mean else norm.clamp(max=1.))


class AggregPMeanError(AggregYager):
    """pMeanError fuzzy aggregation, ``1 - (mean_i (1 - x_i) ** p) ** (1 / p)``: the mean form
    of :class:`AggregYager`, and the dual of :class:`AggregPMean`.

    A soft ∀ that penalises the errors ``1 - x_i`` by their p-norm: ``p = 1`` is the
    arithmetic mean, and a larger ``p`` moves it towards the minimum; ``p`` must be above 0.
    ``stable`` and ``eps`` are those of
    :class:`AggregYager`.
    """
    __slots__ = ()

    def __init__(self, p=2, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=p, mean=True, stable=stable, eps=eps)

    def __repr__(self):
        return f"AggregPMeanError(p={self.p!r}, stable={self.stable!r}, eps={self.eps!r})"


class AggregLuk(AggregYager):
    """Łukasiewicz fuzzy aggregation, with generator ``1 - x``: :class:`AggregYager` with
    ``p = 1``.

    The sum form, ``max(0, 1 - sum_i (1 - x_i))``, is the Łukasiewicz t-norm, a ∀; its dual
    ``min(1, sum_i x_i)`` is the bounded sum, an ∃. It is 0 as soon as the errors add up to
    1, and there gives no gradient. The mean form is the arithmetic mean.
    """
    __slots__ = ()

    def __init__(self, mean=False, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=1, mean=mean, stable=stable, eps=eps)

    def __repr__(self):
        return f"AggregLuk(mean={self.mean!r}, stable={self.stable!r}, eps={self.eps!r})"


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


class AggregMax(AggregDual):
    """Max fuzzy aggregation, extended to the k-th largest value: an ∃, the dual of
    :class:`AggregMin` with the same ``k``.

    ``k = 1`` (default) is the maximum. For ``k > 1`` the result is the k-th largest
    value: on crisp values it is 1 if at least ``k`` arguments are 1, so it reads "at
    least ``k`` hold", the Gödel counting quantifier (:class:`CountGodel`). Only the k-th
    largest argument receives a gradient. With a mask of weights ``w``, an entry enters as
    ``min(w, x)``, the Dubois–Prade weighted maximum ``max_i min(w_i, x_i)`` for ``k = 1``.
    With fewer than ``k`` entries, the result is 0.
    """
    __slots__ = ()

    def __init__(self, k=1):
        super().__init__(AggregMin(k=k))

    @property
    def k(self):
        """``k`` of the dual :class:`AggregMin`, where it is stored; assigning it sets it there."""
        return self.agg_op.k

    @k.setter
    def k(self, value):
        self.agg_op.k = value

    def __repr__(self):
        return f"AggregMax(k={self.k})"


def _product(xs, dim, keepdim):
    """``prod_i x_i`` over *dim*."""
    dims = tuple(range(xs.ndim)) if dim is None else (dim,) if isinstance(dim, int) else tuple(dim)
    dims = tuple(sorted(d % xs.ndim for d in dims)) if xs.ndim else ()
    kept = [xs.shape[d] for d in range(xs.ndim) if d not in dims]
    flat = xs.movedim(dims, tuple(range(xs.ndim - len(dims), xs.ndim))).reshape(*kept, -1)
    out = flat.prod(-1)
    if keepdim:
        out = out.reshape([1 if d in dims else xs.shape[d] for d in range(xs.ndim)])
    return out


@fuzzy_operator
class AggregAczelAlsina(AggregationOperator):
    """Aczél–Alsina fuzzy aggregation, ``exp(-(sum_i (-log x_i) ** p) ** (1 / p))``: the
    Aczél–Alsina t-norm extended to many arguments, a ∀.

    It is ``exp(-‖u‖_p)``, the p-norm of the costs ``u_i = -log x_i``: the t-norm with
    generator ``(-log x) ** p`` (see :class:`AggregGenerated`), computed from the p-norm so
    that a large ``p`` neither overflows nor underflows. ``p = 1`` is the product
    (:class:`AggregProd`) and ``p → ∞`` the minimum. It agrees with classical logic on crisp
    values and stays close to it near them: one argument ``1 - δ`` among ones gives
    ``1 - δ``. Every argument receives a gradient, the smallest ones the largest share. A
    mask of weights ``w`` is read as the antecedent of an implication, as in the sum form of
    :class:`AggregGenerated`: each entry becomes ``1 - T(w_i, 1 - x_i)``, with this t-norm
    ``T``; an entry of weight 0 is left out, and the empty ∀ is 1.

    Parameters
    ----------
    p : float
        At least 1; ``float("inf")`` gives the minimum.
    stable : bool
        If ``True``, the gradient is taken on inputs mapped to ``[eps, 1]`` by
        :func:`pi_0`, so that it stays finite at 0; the value is exact (see
        :func:`stable_call`). Otherwise, for ``p > 1``, an argument 0 receives no gradient.
    eps : float
        Shift used by :func:`pi_0` when *stable* is ``True``.
    """
    p: float = 2
    stable: bool = DEFAULT_STABLE
    eps: float = DEFAULT_EPS

    def __call__(self, xs, dim=None, keepdim=False, mask=None, stable=None):
        if not self.p >= 1:
            raise ValueError(f"p must be at least 1, got {self.p}.")
        return stable_call(self, stable, xs, dim=dim, keepdim=keepdim, mask=mask)

    def _formula(self, xs, dim, keepdim, mask, *, stable):
        p = self.p
        if mask is not None:
            xs, mask = _implied_by_guard(self, xs, mask, stable), None
        if stable:
            xs = pi_0(xs, self.eps)
        if p == 1:
            return _product(xs, dim, keepdim)
        u = -torch.log(xs.clamp_min(torch.finfo(xs.dtype).tiny))
        zero = xs == 0   # -log 0 is infinite: an argument 0 makes the value 0
        dims = tuple(range(u.ndim)) if dim is None else (dim,) if isinstance(dim, int) else tuple(dim)
        # The p-norm is computed as m * (sum (u / m) ** p) ** (1 / p), with m the largest u,
        # so that u ** p neither overflows nor underflows for large p.
        m = torch.amax(u, dim=dims, keepdim=True)
        if p == float("inf"):
            norm = m
        else:
            safe_m = torch.where(m > 0, m, torch.ones_like(m))
            r = torch.pow(u / safe_m, p)
            s = r.sum(dim=dims, keepdim=True)
            norm = m * torch.pow(torch.where(m > 0, s, torch.ones_like(s)), 1 / p)
        if not stable:
            zero = torch.broadcast_to(zero, u.shape).any(dim=dims, keepdim=True)
            norm = torch.where(zero, torch.full_like(norm, float("inf")), norm)
        if not keepdim:
            norm = norm.squeeze(dims) if norm.ndim else norm
        return torch.exp(-norm)


class AggregAczelAlsinaDual(AggregDual):
    """The dual of :class:`AggregAczelAlsina`, the Aczél–Alsina t-conorm, an ∃: ``p = 1`` is
    the probabilistic sum (:class:`AggregProbSum`) and ``p → ∞`` the maximum. It is 1 as
    soon as one argument is 1, and one argument ``1 - δ`` among zeros gives ``1 - δ``.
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
    """Product fuzzy aggregation, ``prod_i x_i``: the product t-norm extended to many
    arguments, a ∀, and :class:`AggregAczelAlsina` with ``p = 1``. Its value decreases with
    the number of arguments. With a mask of weights ``w`` it is
    ``prod_i (1 - w_i + w_i x_i)``: the guard is read as the antecedent of an implication,
    ``¬w ∨ x`` with the probabilistic sum.

    ``stable`` and ``eps`` are those of :class:`AggregAczelAlsina`. The product is computed
    directly, so its gradient is the product of the other arguments everywhere, at 0 and at
    1 included.
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        super().__init__(p=1, stable=stable, eps=eps)

    def __setattr__(self, name, value):
        if name == "p" and value != 1:
            raise AttributeError(f"AggregProd has p = 1; use AggregAczelAlsina(p={value}) for another exponent.")
        super().__setattr__(name, value)

    def __repr__(self):
        return f"AggregProd(stable={self.stable!r}, eps={self.eps!r})"


class AggregProbSum(AggregAczelAlsinaDual):
    """Probabilistic-sum fuzzy aggregation, ``1 - prod_i (1 - x_i)``: the dual of
    :class:`AggregProd`, an ∃, and :class:`AggregAczelAlsinaDual` with ``p = 1``.
    """
    __slots__ = ()

    def __init__(self, stable=DEFAULT_STABLE, eps=DEFAULT_EPS):
        AggregDual.__init__(self, AggregProd(stable=stable, eps=eps))

    def __repr__(self):
        return f"AggregProbSum(stable={self.stable}, eps={self.eps})"

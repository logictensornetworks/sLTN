"""Counting quantifiers: "at least k", "at most k" and "exactly k" of the instances hold.

A counting semantics (:class:`CountingSemantics`) gives the truth degree of "at least
``k``" and of "exactly ``k``" along the reduced dims; "at most ``k``" is the negation of
"at least ``k + 1``". Three semantics are provided:

- :class:`CountGodel`: order statistics. "At least ``k``" is the k-th largest value.
  Exact and cheap; the gradient reaches one or two arguments.
- :class:`CountProbabilistic`: the distribution of the number ``N`` of true instances,
  when every instance holds independently with probability its truth degree. "At least
  ``k``" is ``P(N >= k)``. Exact, linear in ``n * k``; every argument receives a gradient.
- :class:`CountLukasiewicz`: the sum ``S`` of the truth degrees. "At least ``k``" is
  ``min(1, max(0, S - k + 1))``. Linear in ``n``; every argument receives the same
  gradient, or none when the value is 0 or 1.

In all three, the truth degrees agree with classical logic on crisp values, "at least
``k``" decreases as ``k`` grows, and, without a guard or with a crisp one, "at least 1" is
the semantics' existential quantifier (max, probabilistic sum, bounded sum) and "at least
``n``" its universal one (min, product, Łukasiewicz t-norm).

In all three, the truth degrees of "at least ``k``" for ``k = 1, …, n`` add up to the sum
of the truth degrees of the instances. For two instances this is
``T(x, y) + S(x, y) = x + y``, Frank's functional equation, which the three pairs of
t-norm ``T`` and t-conorm ``S`` satisfy: it makes "at least 1" the t-conorm and "at least
``n``" the t-norm of one counting. The Aczél–Alsina pair does not satisfy it.

A guard ``G`` restricts the count to the instances that satisfy it: ``∃≥k x | G: φ``
counts the instances of ``G ∧ φ``, with the conjunction of the semantics (minimum,
product, Łukasiewicz t-norm). The count is absolute, so each instance counts at most as
much as its guard; the guard receives a gradient. This is the classical reading of a guard,
``∃ x | G: φ`` as ``∃ x (G ∧ φ)``. The aggregators of ``∀`` and ``∃`` read a soft guard as a
weight of the instance instead, so with a soft guard "at least 1" and ``∃`` differ; with a
crisp guard they agree.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .aggregator import AggregMax
from .base import fuzzy_operator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_count(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"k must be an integer of at least 0, got {k!r}.")
    return k


def _flatten(xs, dim, mask):
    """Broadcast *xs* and *mask*, and move the reduced dims of both into one trailing dim.

    Returns the flattened values, the flattened weights (or None), and a function that
    restores the reduced dims as size-1 dims for ``keepdim``.
    """
    w = None
    if mask is not None:
        xs, w = torch.broadcast_tensors(xs, mask.to(xs.dtype))
    if dim is None:
        dims = list(range(xs.ndim))
    else:
        dims = [dim] if isinstance(dim, int) else list(dim)
    dims = sorted(d % xs.ndim for d in dims)
    kept = [d for d in range(xs.ndim) if d not in dims]

    def flatten(t):
        return t.permute(kept + dims).reshape(*[t.shape[d] for d in kept], -1)

    def keep(result):
        for d in dims:
            result = result.unsqueeze(d)
        return result

    return flatten(xs), None if w is None else flatten(w), keep


# ---------------------------------------------------------------------------
# Counting semantics
# ---------------------------------------------------------------------------

class CountingSemantics(ABC):
    """A semantics of the counting quantifiers along the reduced dims.

    :meth:`at_least` and :meth:`exactly` are given by each semantics; :meth:`at_most` is
    the negation of "at least ``k + 1``". The arguments are those of an aggregation
    operator, with the count ``k`` (an integer of at least 0) first.
    """
    __slots__ = ()

    @abstractmethod
    def at_least(self, xs, k, dim=None, keepdim=False, mask=None):
        """The truth degree of "at least ``k`` instances hold"."""

    @abstractmethod
    def exactly(self, xs, k, dim=None, keepdim=False, mask=None):
        """The truth degree of "exactly ``k`` instances hold"."""

    def at_most(self, xs, k, dim=None, keepdim=False, mask=None):
        """The truth degree of "at most ``k`` instances hold": not at least ``k + 1``."""
        return 1. - self.at_least(xs, _check_count(k) + 1, dim=dim, keepdim=keepdim, mask=mask)


@fuzzy_operator
class CountGodel(CountingSemantics):
    """Gödel counting: order statistics.

    "At least ``k``" is the k-th largest value, :class:`AggregMax` with the same ``k``, and
    "exactly ``k``" is ``min(x_(k), 1 - x_(k+1))``. The gradient reaches the k-th (and the
    (k+1)-th) largest argument only. With a mask, an entry of weight ``w`` counts with
    ``min(w, x)``: an entry of weight 0 is left out.
    """

    def at_least(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        if mask is not None:
            xs, w = torch.broadcast_tensors(xs, mask.to(xs.dtype))
            xs, mask = torch.minimum(w, xs), None
        if k == 0:
            x, _, keep = _flatten(xs, dim, mask)
            result = x.new_ones(x.shape[:-1])
            return keep(result) if keepdim else result
        return AggregMax(k=k)(xs, dim=dim, keepdim=keepdim, mask=mask)

    def exactly(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        return torch.minimum(self.at_least(xs, k, dim=dim, keepdim=keepdim, mask=mask),
                             self.at_most(xs, k, dim=dim, keepdim=keepdim, mask=mask))


@fuzzy_operator
class CountProbabilistic(CountingSemantics):
    """Probabilistic counting: the distribution of the number ``N`` of true instances.

    Every instance holds independently with probability its truth degree. "At least
    ``k``" is ``P(N >= k)`` and "exactly ``k``" is ``P(N = k)``; ``P(N >= 1)`` is the
    probabilistic sum (:class:`AggregProbSum`) and ``P(N >= n)`` the product. The
    distribution is computed one instance at a time, in time linear in ``n * k``, and
    every argument receives a gradient. On long axes, many small values add up: ``n``
    values ``ε`` give ``P(N >= 1) ≈ 1 - exp(-n ε)``.

    With a mask, an entry of weight ``w`` holds with probability ``w * x``: an entry of
    weight 0 is left out.
    """

    @staticmethod
    def _tail(xs, k, dim, mask):
        """``P(N = j)`` for ``j < k`` (last axis of size ``k``) and ``P(N >= k)``, for ``k >= 1``."""
        x, w, keep = _flatten(xs, dim, mask)
        q = x if w is None else w * x
        # p_j = P(N = j) for j < k, and the tail P(N >= k), updated one instance at a time.
        head = torch.zeros(*q.shape[:-1], k, dtype=q.dtype, device=q.device)
        head[..., 0] = 1.0
        tail = torch.zeros(q.shape[:-1], dtype=q.dtype, device=q.device)
        zero = torch.zeros_like(head[..., :1])
        for i in range(q.shape[-1]):
            qi = q[..., i]
            tail = tail + head[..., -1] * qi                         # k - 1 holding, and instance i holds
            head = head * (1 - qi.unsqueeze(-1)) + torch.cat([zero, head[..., :-1]], -1) * qi.unsqueeze(-1)
        return head, tail, keep

    def at_least(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        if k == 0:
            x, _, keep = _flatten(xs, dim, mask)
            result = x.new_ones(x.shape[:-1])
        else:
            _, result, keep = self._tail(xs, k, dim, mask)
            result = result.clamp(0.0, 1.0)   # the sum of products can round above 1
        return keep(result) if keepdim else result

    def exactly(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        head, _, keep = self._tail(xs, k + 1, dim, mask)
        result = head[..., k].clamp(0.0, 1.0)
        return keep(result) if keepdim else result


@fuzzy_operator
class CountLukasiewicz(CountingSemantics):
    """Łukasiewicz counting: the sum ``S`` of the truth degrees.

    "At least ``k``" is ``min(1, max(0, S - k + 1))``: "at least 1" is ``min(1, S)``, the
    Łukasiewicz t-conorm of all the arguments (:class:`OrLuk`), and "at least ``n``" is
    ``max(0, S - n + 1)``, their Łukasiewicz t-norm (:class:`AndLuk`). "Exactly ``k``" is
    the Łukasiewicz conjunction of "at least ``k``" and "at most ``k``", which is
    ``max(0, 1 - |S - k|)``: 1 when the sum is ``k`` and 0 when it is ``k - 1`` or
    ``k + 1`` away.

    Every argument receives the same gradient, which is 0 where the value is clipped to 0
    or 1: "at least ``k``" gives no gradient when ``S >= k`` or ``S <= k - 1``. Many small
    values add up: ``n`` values ``1 / n`` make "exactly 1" true. With a mask, an entry of
    weight ``w`` adds ``max(0, w + x - 1)`` to the sum: an entry of weight 0 is left out.
    """

    @staticmethod
    def _sum(xs, dim, mask):
        x, w, keep = _flatten(xs, dim, mask)
        return (x if w is None else (w + x - 1).clamp(min=0.0)).sum(-1), keep

    def at_least(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        total, keep = self._sum(xs, dim, mask)
        result = (total - k + 1).clamp(0.0, 1.0)
        return keep(result) if keepdim else result

    def exactly(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        total, keep = self._sum(xs, dim, mask)
        result = (1 - (total - k).abs()).clamp(min=0.0)
        return keep(result) if keepdim else result

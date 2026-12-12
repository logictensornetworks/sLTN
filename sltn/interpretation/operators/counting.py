"""Counting quantifiers: "at least k", "at most k" and "exactly k" of the instances hold.

A counting semantics (:class:`CountingSemantics`) gives the truth degree of "at least
``k``" and of "exactly ``k``" along the reduced dims; "at most ``k``" is the negation of
"at least ``k + 1``". Two semantics are provided, :class:`CountProduct` (the default) and
:class:`CountGodel`. For ``n`` instances of truth degrees ``x_1, …, x_n``, both have these
properties:

1. On crisp truth degrees they give the classical truth values.
2. They do not depend on the order of the instances.
3. "At least ``k``" does not decrease when a truth degree rises, and does not increase
   when ``k`` grows.
4. "At most ``k``" is the negation of "at least ``k + 1``", and "exactly ``k``" is "at
   least ``k``" minus "at least ``k + 1``"; the truth degrees of "exactly ``k``" for
   ``k = 0, …, n`` add up to 1.
5. Without a guard, "at least 1" is the existential quantifier of the t-norm of the
   semantics and "at least ``n``" its universal quantifier: the probabilistic sum and the
   product (:class:`AggregProbSum`, :class:`AggregProd`) for :class:`CountProduct`, the
   maximum and the minimum (:class:`AggregMax`, :class:`AggregMin`) for :class:`CountGodel`.
6. The truth degrees of "at least ``k``" for ``k = 1, …, n`` add up to ``x_1 + … + x_n``.
7. An instance whose guard is 0 is left out of the count.

**Construction.** On crisp truth degrees, a counting quantifier is a function ``f`` of the
set ``B`` of the true instances: ``f(B) = 1`` if ``|B| >= k`` for "at least ``k``", if
``|B| = k`` for "exactly ``k``", and 0 otherwise. Given a t-norm ``T``, both semantics
extend ``f`` to [0, 1] in the same way, as

    f(x) = sum over the sets A of instances of  m(A) * T(x_i for i in A),

with ``T`` of no argument equal to 1. On a crisp input, ``T(x_i for i in A)`` is 1 when
``A`` is a subset of ``B`` and 0 otherwise, so the extension agrees with ``f`` on crisp
inputs exactly when ``f(B)`` is the sum of the ``m(A)`` over the subsets ``A`` of ``B``.
This determines the coefficients: ``m`` is the Möbius transform of ``f`` on the lattice of
the sets of instances, ``m(A) = sum over B ⊆ A of (-1)^(|A| - |B|) f(B)``. For every
t-norm, ``f`` therefore has exactly one extension of this form. The two semantics take
the product and the minimum for ``T``; for both, the extension stays in [0, 1], and the
properties above follow:

- :class:`CountProduct`, ``T`` the product. The extensions of this form are the
  polynomials of degree at most 1 in each argument, and the extension of ``f`` is its
  multilinear extension. Grouped by the set of true instances, it is the sum of ``f(B)``
  times the term ``prod_{i in B} x_i * prod_{j not in B} (1 - x_j)``; "exactly ``k``" is
  the coefficient of ``z^k`` in ``prod_i (1 - x_i + x_i z)``.
- :class:`CountGodel`, ``T`` the minimum. With the arguments sorted,
  ``x_(1) >= … >= x_(n)``, and with ``x_(0) = 1`` and ``x_(n+1) = 0``, it is the sum
  over ``j`` of ``(x_(j) - x_(j+1)) f(top j)``, where ``top j`` is the set of the ``j``
  largest. Only the size of the set counts, so "at least ``k``" is ``x_(k)`` and
  "exactly ``k``" is ``x_(k) - x_(k+1)``.

The t-norm of the ``n`` arguments and the dual t-conorm are of the form above, and they
agree with "at least ``n``" and "at least 1" on crisp inputs, so they are their
extensions. The sum of the "at least ``k``" is the extension of the number of true
instances, which ``x_1 + … + x_n`` also extends.

A guard ``G`` restricts the count to the instances that satisfy it: ``∃≥k x | G: φ``
counts the instances of ``G ∧ φ``, with the t-norm of the semantics, so each instance
counts at most as much as its guard, and the guard receives a gradient. With a guard,
"at least 1" is the guarded ∃ of the t-norm: :class:`AggregProbSum` for the product and
:class:`AggregMax` for the minimum.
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
    """Gödel counting: the construction of the module with the minimum, the Choquet integral.

    "At least ``k``" is the k-th largest value ``x_(k)``, :class:`AggregMax` with the same
    ``k``, and "exactly ``k``" is ``x_(k) - x_(k+1)``. The gradient of "at least ``k``"
    reaches the k-th largest argument, and that of "exactly ``k``" the k-th and the
    (k+1)-th, with opposite signs. With a mask, an entry of weight ``w`` counts with
    ``min(w, x)``: an entry of weight 0 is left out.
    """

    def at_least(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        if k == 0:
            x, _, keep = _flatten(xs, dim, mask)
            result = x.new_ones(x.shape[:-1])
            return keep(result) if keepdim else result
        return AggregMax(k=k)(xs, dim=dim, keepdim=keepdim, mask=mask)

    def exactly(self, xs, k, dim=None, keepdim=False, mask=None):
        k = _check_count(k)
        return (self.at_least(xs, k, dim=dim, keepdim=keepdim, mask=mask)
                - self.at_least(xs, k + 1, dim=dim, keepdim=keepdim, mask=mask))


@fuzzy_operator
class CountProduct(CountingSemantics):
    """Product counting: the construction of the module with the product, the multilinear
    extension.

    "Exactly ``k``" is the sum, over the sets ``A`` of ``k`` instances, of the product of
    the ``x_i`` in ``A`` and of the ``1 - x_j`` outside it; "at least ``k``" is the sum of
    the terms of ``k`` or more instances. "At least 1" is the probabilistic sum
    (:class:`AggregProbSum`) and "at least ``n``" the product. The sums are computed one
    instance at a time, in time linear in ``n * k``, and every argument receives a
    gradient. On long axes, many small values add up: ``n`` values ``ε`` give "at least 1"
    ``≈ 1 - exp(-n ε)``.

    With a mask, an entry of weight ``w`` counts with ``w * x``, the product of the guard
    and the formula: an entry of weight 0 is left out.
    """

    @staticmethod
    def _tail(xs, k, dim, mask):
        """The sums of the terms of exactly ``j`` instances for ``j < k`` (last axis of size
        ``k``), and of ``k`` or more instances, for ``k >= 1``."""
        x, w, keep = _flatten(xs, dim, mask)
        q = x if w is None else w * x
        # head[j]: exactly j of the instances seen so far hold; tail: at least k. Updated one
        # instance at a time.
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

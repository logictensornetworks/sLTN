from __future__ import annotations

import torch

# Default shift of the stable operators: pi_0 maps [0, 1] onto [eps, 1]. The stable operators
# take only their gradient from the shifted inputs (stable_call), so eps bounds the gradient
# and leaves truth values unchanged. A singularity at 1 is shifted as one at 0 of 1 - x. In float16, 1e-12 rounds to 0 and gives no protection.
DEFAULT_EPS: float = 1e-12
# Default for the `stable` flag of every connective and aggregator.
DEFAULT_STABLE: bool = True
# Default threshold used by Logic.classical() to binarise atomic truth values.
DEFAULT_CLASSICAL_THRESHOLD: float = 0.5


def pi_0(x, eps=DEFAULT_EPS):
    """
    Affine map of [0, 1] onto [eps, 1]: ``(1 - eps) * x + eps``.

    Used by stable operators whose gradient is singular at 0 (log, division,
    powers with exponent below 1); see :func:`stable_call`.
    """
    return (1 - eps) * x + eps


def stable_call(op, stable, *args, **kwargs):
    """Apply the formula of the operator *op*: exact value, finite gradient.

    ``op._formula`` takes a keyword ``stable``: with ``False`` it computes the operator exactly,
    with ``True`` on inputs shifted by :func:`pi_0`, whose gradient is
    finite where the exact one is not (a log, a root or a division at 0). 

    This is a straight-through estimator, whose surrogate is the same formula on inputs
    moved by at most ``eps``.
    """

    formula = op._formula
    if stable is None:
        stable = op.stable
    if not stable:
        return formula(*args, stable=False, **kwargs)
    shifted = formula(*args, stable=True, **kwargs)
    if stable == "shifted":
        return shifted
    with torch.no_grad():
        correction = formula(*args, stable=False, **kwargs).sub_(shifted)
    return shifted + correction


def safe_div(numerator, denominator):
    """
    numerator / denominator for weighted means, where both are sums over the same non-negative weights. An empty
    guard (all weights 0) has numerator 0, so dividing it by 1 instead of 0 gives 0 rather than NaN, with no NaN in
    the gradient either. Any positive denominator, however small, is used exactly.
    """
    return torch.div(numerator, torch.where(denominator > 0, denominator, torch.ones_like(denominator)))

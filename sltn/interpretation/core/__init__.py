"""Tensor layer: domain :class:`Type`, :class:`Axis`, and structured :class:`Tensor`."""

from .axis import Axis
from .tensor import Tensor
from .type import (
    Bool,
    Complex,
    Int,
    PositiveReal,
    Real,
    Type,
    product_type,
    simplex_type,
)

__all__ = [
    "Axis",
    "Bool",
    "Complex",
    "Int",
    "PositiveReal",
    "Real",
    "Tensor",
    "Type",
    "product_type",
    "simplex_type",
]

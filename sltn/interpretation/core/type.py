"""
sltn.interpretation.core.type — Types: the shape, constraint and equality of the values of a sort.

The module defines :class:`Type`, the predefined types (``Bool``, ``Int``, ``Real``,
``PositiveReal``, ``Complex``), and the constructors :func:`categorical_type`,
:func:`unit_type` and :func:`product_type`.
"""
from __future__ import annotations

__all__ = ["Bool", "Complex", "Int", "PositiveReal", "Real", "Type", "categorical_type", "product_type", "unit_type"]

import math
from collections.abc import Callable
from functools import partial

import torch

from sltn.interpretation.core.axis import Axis
from sltn.interpretation.operators.aggregator import AggregGeometricMean
from sltn.interpretation.operators.equality import (
    EqualityCosine,
    EqualityCrisp,
    EqualityLaplacian,
    EqualityLukasiewicz,
    EqualityRatio,
    EqualitySimplexCosine,
)

Equality = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class Type:
    """The values of a sort: their shape, the names of their feature axes, an optional
    constraint they must satisfy, and an optional fuzzy equality between them.

    Two types are equal when their name, shape and axis names are; the constraint and the
    equality are not compared.

    Parameters
    ----------
    name : str
        Name of the type.
    shape : tuple of int
        Shape of one value: the sizes of the feature axes.
    constraint : callable, optional
        Takes a tensor of values and returns whether they all satisfy the constraint.
    axis_names : list of str, optional
        Names of the feature axes; ``name.lower()``, with an index when there are several.
    equality : callable, optional
        The truth value of ``a = b`` for two tensors of values, with the feature axes
        flattened into the last one, returned with that axis of size 1; for instance an
        operator of :mod:`sltn.interpretation.operators.equality`.
    """

    def __init__(
        self,
        name: str = "Tensor",
        shape: tuple[int, ...] = (1,),
        constraint: Callable[[torch.Tensor], bool] | None = None,
        axis_names: list[str] | None = None,
        equality: Equality | None = None,
    ) -> None:
        shape = tuple(shape)
        if not shape:
            raise ValueError(f"Type '{name}' needs at least one feature axis; use shape=(1,) for scalar values.")
        if axis_names is None:
            axis_names = [f"{name.lower()}_{i}" for i in range(len(shape))] if len(shape) > 1 else [name.lower()]
        elif len(axis_names) != len(shape):
            raise ValueError(
                f"axis_names length ({len(axis_names)}) must match shape length ({len(shape)}); "
                f"got axis_names={axis_names}, shape={shape}"
            )
        self.name = name
        self.shape = shape
        self.constraint = constraint
        self.equality = equality
        self.axis_names = list(axis_names)
        self.domain_axes = [Axis(name=axis, role="domain") for axis in self.axis_names]

    def __eq__(self, other):
        if not isinstance(other, Type):
            return NotImplemented
        return (self.name, self.shape, self.axis_names) == (other.name, other.shape, other.axis_names)

    def __hash__(self):
        return hash((self.name, self.shape, tuple(self.axis_names)))

    def validate(self, tensor: torch.Tensor) -> None:
        """Raise ``ValueError`` unless *tensor* satisfies the constraint of the type."""
        if self.constraint and not self.constraint(tensor):
            raise ValueError(f"Tensor does not satisfy the constraints of type '{self.name}'.")

    def __repr__(self) -> str:
        return f"Type(name={self.name}, shape={self.shape}, axis_names={self.axis_names})"


# Constraints. Each check that reads the values synchronises once with the device.

def _is_bool_like(x: torch.Tensor) -> bool:
    return bool(((x >= 0) & (x <= 1)).all())   # False for NaN


def _is_int(x: torch.Tensor) -> bool:
    return not x.is_floating_point() and not x.is_complex() and x.dtype != torch.bool


def _is_float(x: torch.Tensor) -> bool:
    return x.is_floating_point()


def _is_positive_float(x: torch.Tensor) -> bool:
    return x.is_floating_point() and bool((x > 0).all())


def _is_complex(x: torch.Tensor) -> bool:
    return torch.is_complex(x)


def _is_on_simplex(x: torch.Tensor) -> bool:
    # A softmax over n classes sums to 1 up to a few units of 1e-7 per class, and a sum of its
    # entries, such as the truth value of a group of classes, can exceed 1 by as much.
    tolerance = 1e-5 * x.shape[-1]
    inside = (x >= 0) & (x <= 1 + tolerance)
    return bool((inside.all(-1) & ((x.sum(-1) - 1).abs() <= tolerance)).all())


def _is_unit(x: torch.Tensor) -> bool:
    tolerance = 1e-5 * x.shape[-1]
    return x.is_floating_point() and bool(((x.pow(2).sum(-1) - 1).abs() <= tolerance).all())


# Predefined types, each with a default equality

Bool = Type("Bool", (1,), _is_bool_like, ["bool"], equality=EqualityLukasiewicz())
Int = Type("Int", (1,), _is_int, ["int"], equality=EqualityCrisp())
Real = Type("Real", (1,), _is_float, ["real"], equality=EqualityLaplacian(alpha=1.))
PositiveReal = Type("PositiveReal", (1,), _is_positive_float, ["positive_real"], equality=EqualityRatio())
Complex = Type("Complex", (1,), _is_complex, ["complex"], equality=EqualityLaplacian(alpha=1.))


# Constructors

def categorical_type(name: str, n: int, axis_name: str | None = None, equality: Equality | None = None) -> Type:
    """A :class:`Type` of degrees of membership in *n* categories, a fuzzy partition: entries
    in ``[0, 1]`` that sum to 1 over the last axis, such as a softmax output or a one-hot
    vector.

    The default equality is :class:`~sltn.interpretation.operators.EqualitySimplexCosine`,
    which is 1 for any value compared with itself. To ask that two values agree on one
    category with confidence, ground a predicate with ``sum_i x_i y_i`` instead.

    The feature axis is named *axis_name*, ``name.lower()`` by default.
    """
    return Type(name, (n,), _is_on_simplex, [axis_name or name.lower()],
                equality=equality if equality is not None else EqualitySimplexCosine())


def unit_type(name: str, n: int, axis_name: str | None = None, equality: Equality | None = None) -> Type:
    """A :class:`Type` of directions: real vectors of *n* entries with Euclidean norm 1 over
    the last axis, such as normalised embeddings.

    The default equality is :class:`~sltn.interpretation.operators.EqualityCosine`,
    ``(1 + cos) / 2``. The feature axis is named *axis_name*, ``name.lower()`` by default.
    """
    return Type(name, (n,), _is_unit, [axis_name or name.lower()],
                equality=equality if equality is not None else EqualityCosine())


def product_type(base_type: Type, shape: tuple[int, ...], axis_names: list[str] | None = None) -> Type:
    """A :class:`Type` of arrays of values of *base_type*, arranged along new leading axes.

    The full shape is ``shape + base_type.shape``. The new axes are named *axis_names*,
    ``axis_0``, ``axis_1``, … by default. The constraint is that of *base_type*. The
    equality, if *base_type* has one, is the geometric mean of the equalities of the
    elements: classical on crisp values, independent of the number of elements, and
    transitive for the product when the equality of *base_type* is; for arrays of reals it
    is ``exp(-mean_i |x_i - y_i|)``.
    An empty *shape* returns *base_type*.
    """
    if not shape:
        return base_type
    shape = tuple(shape)
    full_shape = shape + base_type.shape
    leading = axis_names if axis_names is not None else [f"axis_{i}" for i in range(len(shape))]
    # A partial of a module-level function can be pickled so an interpretation using the type can be saved whole.
    equality = (partial(_geometric_mean_of_elements, base_type.equality, math.prod(base_type.shape))
                if base_type.equality is not None else None)
    return Type(
        name=f"{base_type.name}^{'x'.join(map(str, full_shape))}",
        shape=full_shape,
        constraint=base_type.constraint,
        axis_names=list(leading) + base_type.axis_names,
        equality=equality,
    )


def _geometric_mean_of_elements(base_equality: Equality, size: int, x, y):
    """The equality of a product type: *base_equality* on each element, whose values are the
    last *size* entries, combined by the geometric mean."""
    elements = (*x.shape[:-1], -1, size)
    return AggregGeometricMean()(base_equality(x.reshape(elements), y.reshape(elements)), dim=-2)

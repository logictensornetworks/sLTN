"""
sltn.interpretation.core.type — Type system for tensor domain shapes and constraints.
"""
from __future__ import annotations

__all__ = ["Bool", "Complex", "Int", "PositiveReal", "Real", "Type", "categorical_type", "product_type"]

import math
from collections.abc import Callable

import torch

from sltn.interpretation.core.axis import Axis
from sltn.interpretation.operators.equality import (
    EqualityCrisp,
    EqualityLaplacian,
    EqualityLukasiewicz,
    EqualityRatio,
    EqualitySimplexCosine,
)


class Type:
    """The values of a sort: their shape, the names of their feature axes, an optional
    constraint they must satisfy, and an optional fuzzy equality between them.

    Parameters
    ----------
    name : str
        Name of the type.
    shape : tuple of int
        Shape of one value: the sizes of the feature axes.
    constraint : callable, optional
        Takes a tensor of values and returns whether they all satisfy the constraint.
    axis_names : list of str, optional
        Names of the feature axes.
    equality : callable, optional
        Truth value of "x is equal to y" for two tensors of values, with the feature axes
        flattened into the last one, returned with that axis of size 1; for instance an
        operator of :mod:`sltn.interpretation.operators.equality`. A predicate declared
        with ``equality=True`` on this sort and left without a grounding uses it.
    """

    def __init__(
        self,
        name: str = "Tensor",
        shape: tuple[int, ...] = (1,),
        constraint: Callable[[torch.Tensor], bool] | None = None,
        axis_names: list[str] | None = None,
        equality: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:

        self.name = name
        self.shape = tuple(shape)
        self.constraint = constraint
        self.equality = equality
        if not self.shape:
            raise ValueError(
                f"Type '{name}' needs at least one feature axis; "
                f"use shape=(1,) for scalar values."
            )

        if axis_names is None:
            if len(shape) > 1:
                self.axis_names = [f"{name.lower()}_{i}" for i in range(len(shape))]
            else:
                self.axis_names = [name.lower()]
        else:
            if len(axis_names) != len(shape):
                raise ValueError(
                    f"axis_names length ({len(axis_names)}) must match "
                    f"shape length ({len(shape)}); got axis_names={axis_names}, shape={shape}"
                )
            self.axis_names = list(axis_names)

        self.domain_axes = [Axis(name=name, role='domain') for name in self.axis_names]

    def __eq__(self, other):
        if not isinstance(other, Type):
            return NotImplemented
        return (
            self.name == other.name
            and self.shape == other.shape
            and self.axis_names == other.axis_names
        )

    def __hash__(self):
        return hash((self.name, self.shape, tuple(self.axis_names)))

    def validate(self, tensor: torch.Tensor) -> None:
        if self.constraint and not self.constraint(tensor):
            raise ValueError(f"Tensor does not satisfy the constraints of type '{self.name}'.")

    def __repr__(self) -> str:
        return f"Type(name={self.name}, shape={self.shape}, axis_names={self.axis_names})"


def _is_bool_like(x: torch.Tensor) -> bool:
    return bool(((x >= 0) & (x <= 1)).all())  # one device sync; False for NaN


def _is_int(x: torch.Tensor) -> bool:
    return not x.is_floating_point() and not x.is_complex() and x.dtype != torch.bool


def _is_float(x: torch.Tensor) -> bool:
    return x.is_floating_point()


def _is_positive_float(x: torch.Tensor) -> bool:
    return x.is_floating_point() and (x > 0).all()


def _is_complex(x: torch.Tensor) -> bool:
    return torch.is_complex(x)


# Define some common types, each with a default equality
Bool = Type(name="Bool",
            shape=(1,),
            constraint=_is_bool_like,
            axis_names=["bool"],
            equality=EqualityLukasiewicz())

Int = Type(name="Int",
           shape=(1,),
           constraint=_is_int,
           axis_names=["int"],
           equality=EqualityCrisp())

Real = Type(name="Real",
            shape=(1,),
            constraint=_is_float,
            axis_names=["real"],
            equality=EqualityLaplacian(alpha=1.))

PositiveReal = Type(name="PositiveReal",
                    shape=(1,),
                    constraint=_is_positive_float,
                    axis_names=["positive_real"],
                    equality=EqualityRatio())

Complex = Type(name="Complex",
               shape=(1,),
               constraint=_is_complex,
               axis_names=["complex"],
               equality=EqualityLaplacian(alpha=1.))


def _is_on_simplex(x: torch.Tensor) -> bool:
    # Entries in [0, 1] summing to 1 over the last axis, up to float32 rounding (a softmax
    # over n classes is off by a few units of 1e-7 per class); one device sync.
    tolerance = 1e-5 * x.shape[-1]
    return bool((((x >= 0) & (x <= 1)).all(-1) & ((x.sum(-1) - 1).abs() <= tolerance)).all())


def categorical_type(name: str, n: int, axis_name: str | None = None, equality=None) -> Type:
    """A :class:`Type` of categorical values: the degrees of membership of a value in each
    of *n* categories, forming a fuzzy partition (Ruspini). The entries lie in ``[0, 1]``
    and sum to 1 over the last axis, so the values lie on the simplex; the output of a
    softmax and a one-hot vector are examples.

    Parameters
    ----------
    name : str
        Name of the type.
    n : int
        Number of categories, the size of the feature axis.
    axis_name : str, optional
        Name of the feature axis; ``name.lower()`` by default.
    equality : callable, optional
        Equality of the type (see :class:`Type`);
        :class:`~sltn.interpretation.operators.EqualitySimplexCosine` by default.

    Notes
    -----
    An equality is reflexive: two equal values are fully equal, also when they are
    uncertain. To ask that two values agree on one class with confidence, ground the
    predicate instead with ``sum_i x_i y_i``, which is 1 only for the same one-hot vector.
    """
    return Type(name=name, shape=(n,), constraint=_is_on_simplex,
                axis_names=[axis_name if axis_name is not None else name.lower()],
                equality=equality if equality is not None else EqualitySimplexCosine())


def product_type(
    base_type: Type,
    shape: tuple[int, ...],
    axis_names: list[str] | None = None,
) -> Type:
    """Create a product type: N copies of *base_type* arranged along new prefix axes.

    Parameters
    ----------
    base_type : Type
        The element type.  Its ``shape`` forms the *trailing* axes of the result.
    shape : tuple of int
        Sizes of the new *prefix* (product) axes.  The full shape of the
        returned type is ``shape + base_type.shape``.
    axis_names : list[str] | None
        Names for the prefix axes.
        If *base_type* has ``axis_names`` but ``axis_names`` is not given,
        generic ``"axis_i"`` names are used for the prefix.

    The equality of *base_type*, if any, is applied to each copy and the results are
    combined by the product, which keeps it transitive for any t-norm at most the product.
    """
    if not shape:
        return base_type
    shape = tuple(shape)
    full_shape = shape + base_type.shape
    pnames = axis_names if axis_names is not None else [
        f'axis_{i}' for i in range(len(shape))
    ]
    axis_names = pnames + base_type.axis_names
    shape_str = 'x'.join(map(str, full_shape))
    base_equality = base_type.equality
    return Type(
        name=f"{base_type.name}^{shape_str}",
        shape=full_shape,
        constraint=base_type.constraint,
        axis_names=axis_names,
        equality=_EqualityOfCopies(base_equality, math.prod(base_type.shape))
        if base_equality is not None else None,
    )


class _EqualityOfCopies:
    """The equality of a product type: *equality* on each copy of the base type, whose
    values are the last *size* entries, combined by the product."""

    def __init__(self, equality, size: int) -> None:
        self.equality = equality
        self.size = size

    def __call__(self, x, y):
        copies = (*x.shape[:-1], -1, self.size)
        return self.equality(x.reshape(copies), y.reshape(copies)).prod(-2)

    def __repr__(self) -> str:
        return f"product over copies of {self.equality!r}"

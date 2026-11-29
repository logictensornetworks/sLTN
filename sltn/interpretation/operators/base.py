from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


def fuzzy_operator(cls: type) -> type:
    """Declare *cls* a concrete operator: a dataclass whose fields are its settings.

    The fields are also its only attributes (slots), so assigning any other one, a
    misspelt setting or a setting the operator does not have, raises ``AttributeError``.
    Operators compare by identity, as before.
    """
    return dataclass(cls, slots=True, eq=False)


class ConnectiveOperator(ABC):
    """Abstract base for all fuzzy connective operators (unary and binary).

    Subclass :class:`UnaryConnectiveOperator` or :class:`BinaryConnectiveOperator`
    for concrete operator implementations.  This class exists so that
    ``isinstance(op, ConnectiveOperator)`` and subclassing work correctly.
    """

    __slots__ = ()

    @abstractmethod
    def __repr__(self) -> str: ...


class UnaryConnectiveOperator(ConnectiveOperator):
    """Base class for unary fuzzy connectives (e.g. negation)."""

    __slots__ = ()

    @abstractmethod
    def __call__(self, x, **kwargs): ...


class BinaryConnectiveOperator(ConnectiveOperator):
    """Base class for binary fuzzy connectives (e.g. conjunction, disjunction, implication)."""

    __slots__ = ()

    @abstractmethod
    def __call__(self, x, y, **kwargs): ...


class AggregationOperator(ABC):
    """Base class for fuzzy aggregation operators used by quantifiers."""

    __slots__ = ()

    @abstractmethod
    def __call__(self, *args, **kwargs): ...

    @abstractmethod
    def __repr__(self) -> str: ...

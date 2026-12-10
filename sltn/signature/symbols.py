"""
sltn.signature.symbols — Symbol declarations for first-order logic signatures.

A :class:`Symbol` is a purely syntactic entity — it carries name and type
metadata but no concrete tensor values.  Concrete values are bound at
evaluation time through an :class:`~sltn.interpretation.Interpretation`.

The corresponding AST *term* nodes used inside parsed formulas live in
:mod:`sltn.fol.term` (:class:`~sltn.fol.term.Constant`,
:class:`~sltn.fol.term.Variable`, …).

Vocabulary
----------
- :class:`Symbol`                    — abstract base for all declared entities
- :class:`Sort`                      — a domain type (e.g. 'Animal', 'Image')
- :class:`Dimension`                 — a structural/world axis (e.g. 'time', 'nodes')
- :class:`ConstantSymbol`            — declaration of an individual constant
- :class:`VariableSymbol`            — declaration of a first-order variable
- :class:`FunctionSymbol`            — declaration of a function symbol
- :class:`PredicateSymbol`           — declaration of a predicate symbol
- :class:`StructuralVariableSymbol`  — declaration of an index variable over a Dimension
- :class:`StructuralRelationSymbol` — declaration of a boolean/fuzzy relation over Dimensions
"""
from __future__ import annotations

__all__ = [
    "ConstantSymbol",
    "Definition",
    "Dimension",
    "FunctionSymbol",
    "PredicateSymbol",
    "Sort",
    "StructuralRelationSymbol",
    "StructuralVariableSymbol",
    "Symbol",
    "VariableSymbol",
]

from collections.abc import Sequence
from dataclasses import dataclass, field

# Base symbol

class Symbol:
    """Abstract base for a symbol, which is every declared entity in a Signature."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


def _call_details(sym) -> str:
    """Structural profile and infix flag of a function or predicate, for sig_line."""
    parts = []
    if sym.input_dims:
        parts.append(f"input_dims=[{', '.join(d.name for d in sym.input_dims)}]")
    if sym.output_dims:
        parts.append(f"output_dims=[{', '.join(d.name for d in sym.output_dims)}]")
    if sym.infix:
        parts.append("infix")
    if getattr(sym, "equality", False):
        parts.append("equality")
    return f"  ({', '.join(parts)})" if parts else ""


# Definition

@dataclass
class Definition:
    """Used to define functions and predicates by means of a string formula/term."""
    name: str
    params: list[str]
    body: str
    infix: bool = False
    input_sorts: list[Sort] = field(default_factory=list)
    output_sort: Sort | None = None
    param_axes: list[list[str]] = field(default_factory=list)
    output_axes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str | None:
        """``"term"`` if the output sort is not Bool, ``"formula"`` if it is Bool, ``None`` if undeclared."""
        if self.output_sort is None:
            return None
        return "formula" if self.output_sort.name == "Bool" else "term"

    def head(self) -> str:
        """The head as written in a call: ``D(x[t], y)[d]``."""
        axes = self.param_axes or [[] for _ in self.params]
        params = [f"{p}[{', '.join(a)}]" if a else p for p, a in zip(self.params, axes, strict=True)]
        if self.infix and len(params) == 2:
            head = f"{params[0]} {self.name} {params[1]}"
        else:
            head = f"{self.name}({', '.join(params)})"
        return head + (f"[{', '.join(self.output_axes)}]" if self.output_axes else "")

    def sig_line(self) -> str:
        return f"{self.head()} := {self.body}"


# Sort

class Sort(Symbol):
    """A domain (sort) declaration.

    A ``Sort`` is a pure logical annotation.  The associated tensor type
    (shape of individuals) is assigned via :class:`~sltn.interpretation.Interpretation`
    at evaluation time (e.g. ``interp[S] = Real``).
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def sig_line(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Sort({self.name!r})"


# Dimension

class Dimension(Symbol):
    """A structural/world dimension symbol (e.g. 'time', 'event').

    A ``Dimension`` is a pure logical label; its concrete size and values are
    determined at runtime by the tensors bound through an
    :class:`~sltn.interpretation.Interpretation`.

    The optional *labels* list associates a human-readable label with each
    index along the dimension (e.g. ``["EventA", "EventB"]`` or
    ``[4, 5, 6, ..., 54]`` for time instants). Labels are only used for display.

    Note: the *tensor-level* axis tag is :class:`~sltn.interpretation.core.axis.Axis`.
    """

    def __init__(
        self,
        name: str,
        sort: Sort | None = None,
        labels: list | None = None,
    ) -> None:
        super().__init__(name)
        self.sort = sort
        self.labels: list | None = list(labels) if labels is not None else None

    def sig_line(self) -> str:
        line = self.name if self.sort is None else f"{self.name}: {self.sort.name}"
        if self.labels is not None:
            line += f"  [{', '.join(str(label) for label in self.labels)}]"
        return line

    def __repr__(self) -> str:
        parts = [f"{self.name!r}"]
        if self.sort is not None:
            parts.append(f"sort={self.sort.name!r}")
        if self.labels is not None:
            parts.append(f"labels={self.labels!r}")
        return f"Dimension({', '.join(parts)})"


# ConstantSymbol

class ConstantSymbol(Symbol):
    """An individual constant declaration.

    Parameters
    ----------
    name:   unique identifier in the signature
    sort:   the Sort this constant belongs to
    dims:   structural Dimension symbols used by this constant (can be empty)
    """

    def __init__(
        self,
        name: str,
        sort: Sort,
        dims: Sequence[Dimension] | None = None,
    ) -> None:
        super().__init__(name)
        self.sort = sort
        self.dims: list[Dimension] = list(dims or [])

    def sig_line(self) -> str:
        dims = f" [{', '.join(d.name for d in self.dims)}]" if self.dims else ""
        return f"{self.name}: {self.sort.name}{dims}"

    def __repr__(self) -> str:
        dims_str = (
            (", dims=[" + ", ".join(d.name for d in self.dims) + "]")
            if self.dims else ""
        )
        return f"ConstantSymbol({self.name!r}, sort={self.sort.name!r}{dims_str})"


# VariableSymbol

class VariableSymbol(Symbol):
    """A variable symbol declaration.

    A ``VariableSymbol`` is a *declaration* — it describes what sort and structural
    dimensions a variable ranges over.  Actual tensor data is bound at
    evaluation time via ``interp[name] = tensor``.
    """

    def __init__(
        self,
        name: str,
        sort: Sort,
        dims: Sequence[Dimension] | None = None,
    ) -> None:
        super().__init__(name)
        self.sort = sort
        self.dims: list[Dimension] = list(dims or [])

    def sig_line(self) -> str:
        dims = f" [{', '.join(d.name for d in self.dims)}]" if self.dims else ""
        return f"{self.name}: {self.sort.name}{dims}"

    def __repr__(self) -> str:
        dims_str = (
            (", dims=[" + ", ".join(d.name for d in self.dims) + "]")
            if self.dims else ""
        )
        return f"VariableSymbol({self.name!r}, sort={self.sort.name!r}{dims_str})"


# FunctionSymbol

class FunctionSymbol(Symbol):
    """A function symbol.

    Logical metadata
    ~~~~~~~~~~~~~~~~
    - ``input_sorts``  — ordered list of input Sort symbols
    - ``output_sort``  — output Sort symbol
    - ``input_dims``   — structural Dimension symbols consumed/preserved (d_in(f))
    - ``output_dims``  — structural Dimension symbols produced (d_out(f))

    Computational attributes
    ~~~~~~~~~~~~~~~~~~~~~~~~
    - ``infix``        — format name as ``a name b`` instead of ``name(a, b)``

    Bind a callable via :class:`~sltn.interpretation.Interpretation`:
    ``interp[f] = nn.Module_or_lambda``.
    """

    def __init__(
        self,
        name: str,
        input_sorts: list[Sort] | None = None,
        output_sort: Sort | None = None,
        input_dims: Sequence[Dimension] | None = None,
        output_dims: Sequence[Dimension] | None = None,
        infix: bool = False,
    ) -> None:
        super().__init__(name)
        self.input_sorts:  list[Sort]      = list(input_sorts or [])
        self.output_sort:  Sort | None  = output_sort
        self.input_dims:   list[Dimension] = list(input_dims or [])
        self.output_dims:  list[Dimension] = list(output_dims or [])
        self.infix: bool = infix

    def sig_line(self) -> str:
        lhs = " x ".join(s.name for s in self.input_sorts) or "ε"
        rhs = self.output_sort.name if self.output_sort else "?"
        return f"{self.name}: {lhs} ⟶ {rhs}{_call_details(self)}"

    def __repr__(self) -> str:
        in_sorts = " x ".join(s.name for s in self.input_sorts) or "ε"
        out_sort = self.output_sort.name if self.output_sort else "?"
        return f"FunctionSymbol({self.name!r}: {in_sorts} → {out_sort})"


# PredicateSymbol

class PredicateSymbol(Symbol):
    """A predicate symbol mapping to truth values in [0, 1].

    Logical metadata
    ~~~~~~~~~~~~~~~~
    - ``input_sorts`` — ordered list of input Sort symbols
    - ``input_dims``  — structural Dimension symbols consumed (d_in(p))
    - ``output_dims`` — structural Dimension symbols produced (d_out(p))

    Bind a callable via :class:`~sltn.interpretation.Interpretation`:
    ``interp[P] = nn.Module_or_lambda``.  The callable must return values in ``[0, 1]``.
    A predicate declared with ``equality=True`` takes two arguments of the same sort and,
    left without a grounding, is grounded by the equality of that sort's
    :class:`~sltn.Type`.
    """

    def __init__(
        self,
        name: str,
        input_sorts: list[Sort] | None = None,
        input_dims: Sequence[Dimension] | None = None,
        output_dims: Sequence[Dimension] | None = None,
        infix: bool = False,
        equality: bool = False,
    ) -> None:
        super().__init__(name)
        self.input_sorts: list[Sort]      = list(input_sorts or [])
        self.input_dims:  list[Dimension] = list(input_dims or [])
        self.output_dims: list[Dimension] = list(output_dims or [])
        self.infix: bool = infix
        self.equality: bool = equality

    def sig_line(self) -> str:
        lhs = " x ".join(s.name for s in self.input_sorts) or "ε"
        return f"{self.name}: {lhs} ⟶ Bool{_call_details(self)}"

    def __repr__(self) -> str:
        in_sorts = " x ".join(s.name for s in self.input_sorts) or "ε"
        return f"PredicateSymbol({self.name!r}: {in_sorts} → Bool)"


# StructuralVariableSymbol

class StructuralVariableSymbol(Symbol):
    """A dimensional variable symbol (e.g. τ, α of dimension 'time').

    A ``StructuralVariableSymbol`` ranges over the indices of its associated :class:`Dimension`.
    In formulas ``∀ τ: φ`` quantifies over all time-points via the structural
    aggregation operator; ``∃ τ: φ`` likewise.
    """

    def __init__(self, name: str, dimension: Dimension) -> None:
        super().__init__(name)
        self.dimension = dimension

    def sig_line(self) -> str:
        return f"{self.name}: {self.dimension.name}"

    def __repr__(self) -> str:
        return f"StructuralVariableSymbol({self.name!r}, dimension={self.dimension.name!r})"


# StructuralRelationSymbol

class StructuralRelationSymbol(Symbol):
    """A structural relation symbol (e.g. 'next(time, time)').

    Encodes relations between world-indices such as temporal adjacency or
    causal ordering.  Bound to a concrete ``[0, 1]``-valued tensor via
    ``interp[sp] = tensor`` on an :class:`~sltn.interpretation.Interpretation`.
    """

    def __init__(self, name: str, dimensions: Sequence[Dimension]) -> None:
        super().__init__(name)
        self.dims: list[Dimension] = list(dimensions)

    def sig_line(self) -> str:
        lhs = " x ".join(d.name for d in self.dims) or "ε"
        return f"{self.name}: {lhs} ⟶ Bool"

    def __repr__(self) -> str:
        dims_str = " x ".join(d.name for d in self.dims)
        return f"StructuralRelationSymbol({self.name!r}: {dims_str})"

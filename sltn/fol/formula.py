"""
sltn.fol.formula — Syntactic AST nodes for FOL formulas.

Formulas are pure data structures describing the syntax of a logical statement.
Evaluation is handled exclusively by :class:`~sltn.interpretation.Interpretation`.

Formulas are:
  - :class:`AtomicFormula`   — P(t1, …, tn)
  - :class:`And`, :class:`Or`, :class:`Not`, :class:`Implies`, :class:`Equivalent`
  - :class:`Forall`, :class:`Exists`, :class:`Count`
  - :class:`KB`              — knowledge base (flat set of axioms aggregated via SatAgg)
"""

from __future__ import annotations

__all__ = [
    "KB",
    "And",
    "AtomicFormula",
    "Count",
    "Equivalent",
    "Exists",
    "Forall",
    "Formula",
    "FormulaAxisSelect",
    "FormulaTerm",
    "Implies",
    "Not",
    "Or",
    "StructuralRelation",
    "TermFormula",
    "_CallFormula",
    "as_formula",
    "as_term",
]

from collections.abc import Sequence

from sltn.fol.term import Term, _call_axis_dims
from sltn.signature.symbols import PredicateSymbol, StructuralRelationSymbol


class Formula:
    """Abstract syntax node for a FOL formula."""

    # free variables
    _free_variables: set[str] | None = None

    @property
    def free_variables(self) -> set[str]:
        """The set of free variable names in this formula."""
        if self._free_variables is not None:
            return self._free_variables
        return self._compute_free_variables()

    def _compute_free_variables(self) -> set[str]:
        return set()

    # free structural variables
    _free_structural_variables: set[str] | None = None

    @property
    def free_structural_variables(self) -> set[str]:
        """The set of free structural variables in this formula."""
        if self._free_structural_variables is not None:
            return self._free_structural_variables
        return self._compute_free_structural_variables()

    def _compute_free_structural_variables(self) -> set[str]:
        return set()

    def _axis_dimensions(self) -> dict:
        """Free structural axis names, mapped to their Dimension (``None`` if not tracked)."""
        return dict.fromkeys(self.free_structural_variables)

    def is_clause(self) -> bool:
        """Return True iff the formula has no free variables (normal or structural)."""
        return not self.free_variables and not self.free_structural_variables


# Conversions between terms and formulas
#
# Formula strings never spell a conversion: the parser inserts one wherever the
# position requires it. A term of sort Bool can stand as a formula (``b(x) & P(x)``),
# and a formula can be the argument of a symbol that takes a Bool (``h(P(x))``).
# The parse pipeline checks both sorts.

class TermFormula(Formula):
    """A term of sort Bool in formula position: its value is a truth value."""

    def __init__(self, term: Term) -> None:
        self.term = term

    def _compute_free_variables(self) -> set[str]:
        return self.term.free_variables

    def _compute_free_structural_variables(self) -> set[str]:
        return self.term.free_structural_variables

    def _axis_dimensions(self) -> dict:
        return self.term._axis_dimensions()

    def __repr__(self) -> str:
        return str(self.term)


class FormulaTerm(Term):
    """A formula in term position, as the argument of a symbol that takes a Bool:
    its truth values are passed to the symbol as data."""

    def __init__(self, formula: Formula) -> None:
        self.formula = formula

    def _compute_free_variables(self) -> set[str]:
        return self.formula.free_variables

    def _compute_free_structural_variables(self) -> set[str]:
        return self.formula.free_structural_variables

    def _axis_dimensions(self) -> dict:
        return self.formula._axis_dimensions()

    def __repr__(self) -> str:
        return str(self.formula)


def as_formula(node: Formula | Term) -> Formula:
    """*node* in formula position: a term is converted, a converted formula unwrapped."""
    if isinstance(node, FormulaTerm):
        return node.formula
    return TermFormula(node) if isinstance(node, Term) else node


def as_term(node: Formula | Term) -> Term:
    """*node* in term position: a formula is converted, a converted term unwrapped."""
    if isinstance(node, TermFormula):
        return node.term
    return FormulaTerm(node) if isinstance(node, Formula) else node


class FormulaAxisSelect(Formula):
    """A formula projected onto a single structural index.

    Syntax: ``(formula)[axis=index]``
    """

    def __init__(self, formula: Formula, axis: str, index: int) -> None:
        self.base_formula = formula
        self.axis = axis
        self.index = index

    def _compute_free_variables(self) -> set[str]:
        return self.base_formula.free_variables

    def _compute_free_structural_variables(self) -> set[str]:
        return self.base_formula.free_structural_variables - {self.axis}

    def __repr__(self) -> str:
        return f"({self.base_formula})[{self.axis}={self.index}]"


# Atomic formula

class _CallFormula(Formula):
    """Unresolved call ``P(t₁, …, tₙ)[out_axes]`` in formula position, as parsed.

    Name resolution replaces it with an :class:`AtomicFormula`, a
    :class:`StructuralRelation`, or the :class:`TermFormula` of a function application.
    """

    def __init__(self, symbol: str, args: list, output_axes: list[str] | None = None) -> None:
        self.symbol      = symbol
        self.args        = args
        self.output_axes = output_axes

    def _compute_free_variables(self) -> set[str]:
        return set().union(*(arg.free_variables for arg in self.args))

    def __repr__(self) -> str:
        args_str = ", ".join(map(str, self.args))
        if self.output_axes is not None:
            return f"{self.symbol}({args_str})[{', '.join(self.output_axes)}]"
        return f"{self.symbol}({args_str})"


class AtomicFormula(Formula):
    """P(t1, …, tn) — a predicate applied to a sequence of terms."""

    def __init__(
        self,
        symbol: PredicateSymbol,
        *args: Term,
        structural_axes: Sequence[str] | None = None,
    ) -> None:
        self.symbol          = symbol
        self.args: tuple[Term, ...] = args
        self.structural_axes: list[str] | None = list(structural_axes) if structural_axes is not None else None

    @property
    def pred_name(self) -> str:
        return self.symbol.name

    def _compute_free_variables(self) -> set[str]:
        return set().union(*(arg.free_variables for arg in self.args))

    def _compute_free_structural_variables(self) -> set[str]:
        return set(self._axis_dimensions())

    def _axis_dimensions(self) -> dict:
        return _call_axis_dims(self.symbol, self.args, self.structural_axes)

    def __repr__(self) -> str:
        args_str = ", ".join(map(str, self.args))
        if self.structural_axes is not None:
            output_dims = self.structural_axes
        else:
            output_dims = [d.name for d in self.symbol.output_dims]
        if output_dims:
            return f"{self.pred_name}({args_str})[{', '.join(output_dims)}]"
        return f"{self.pred_name}({args_str})"


# Structural relation

class StructuralRelation(Formula):
    """A structural predicate applied to structural variable names.

    Syntax: ``next(t, t1)`` where ``next`` is a
    :class:`~sltn.signature.StructuralRelationSymbol`.  Produces an
    :class:`~sltn.interpretation.core.tensor.Tensor` with only structural
    axes and a boolean domain value — no regular variable axes.
    """

    def __init__(self, symbol: StructuralRelationSymbol, *var_names: str) -> None:
        self.symbol = symbol
        self.var_names: tuple[str, ...] = var_names

    @property
    def pred_name(self) -> str:
        return self.symbol.name

    def _compute_free_variables(self) -> set[str]:
        return set()  # structural relations have no regular (individual) variable axes

    def _compute_free_structural_variables(self) -> set[str]:
        return set(self.var_names)

    def __repr__(self) -> str:
        return f"{self.pred_name}({', '.join(self.var_names)})"


# Connectives

def _binary_connective(class_name: str, op_attr: str, symbol: str, doc: str = "") -> type:
    """Return a concrete binary Formula class for a given connective."""
    def __init__(self, left: Formula, right: Formula) -> None:
        self.left  = left
        self.right = right

    def _compute_free_variables(self) -> set[str]:
        return self.left.free_variables | self.right.free_variables

    def _compute_free_structural_variables(self) -> set[str]:
        return self.left.free_structural_variables | self.right.free_structural_variables

    def __repr__(self) -> str:
        def _fmt(f):
            return f"({f})" if isinstance(f, _BoundFormula) else str(f)
        return f"({_fmt(self.left)} {symbol} {_fmt(self.right)})"

    cls = type(class_name, (Formula,), {
        "__doc__":                             doc,
        "op_attr":                            op_attr,
        "symbol":                             symbol,
        "__init__":                           __init__,
        "_compute_free_variables":            _compute_free_variables,
        "_compute_free_structural_variables": _compute_free_structural_variables,
        "__repr__":                           __repr__,
    })
    return cls


And = _binary_connective(
    "And", "And", "∧",
    doc="Conjunction (A ∧ B) of two formulas.",
)
Or = _binary_connective(
    "Or", "Or", "∨",
    doc="Disjunction (A ∨ B) of two formulas.",
)
Implies = _binary_connective(
    "Implies", "Implies", "→",
    doc="Implication (A → B) of two formulas.",
)
Equivalent = _binary_connective(
    "Equivalent", "Equiv", "↔",
    doc="Equivalence (A ↔ B) of two formulas.",
)


class Not(Formula):
    symbol = "¬"

    def __init__(self, operand: Formula) -> None:
        self.operand = operand

    def _compute_free_variables(self) -> set[str]:
        return self.operand.free_variables

    def _compute_free_structural_variables(self) -> set[str]:
        return self.operand.free_structural_variables

    def __repr__(self) -> str:
        return f"{self.symbol}{self.operand}"


# Quantifiers

class _BoundFormula(Formula):
    """Base for quantified formulas. Subclasses set ``quantifier`` and ``symbol``."""

    quantifier: str   # "forall" or "exists"
    symbol: str       # "∀" or "∃"

    def __init__(
        self,
        var_groups: list[str | list[str]],
        formula: Formula,
        guard: Formula | None = None,
    ) -> None:
        self._var_groups: list[list[str]] = [
            [g] if isinstance(g, str) else list(g) for g in var_groups
        ]
        self.formula = formula
        self.guard: Formula | None = guard

    @property
    def var_names(self) -> list[str]:
        return [name for group in self._var_groups for name in group]

    def _rebuild(self, var_groups: list[str | list[str]], formula: Formula,
                 guard: Formula | None = None) -> _BoundFormula:
        """A quantifier of the same kind as this one over *var_groups*, *formula* and *guard*."""
        return type(self)(var_groups, formula, guard=guard)

    def _compute_free_variables(self) -> set[str]:
        guard_fvs = self.guard.free_variables if self.guard else set()
        return (self.formula.free_variables | guard_fvs) - set(self.var_names)

    def _compute_free_structural_variables(self) -> set[str]:
        guard_fvs = self.guard.free_structural_variables if self.guard else set()
        return (self.formula.free_structural_variables | guard_fvs) - set(self.var_names)

    def _render_vars(self) -> str:
        return ", ".join(
            group[0] if len(group) == 1 else f"({', '.join(group)})"
            for group in self._var_groups
        )

    def __repr__(self) -> str:
        guard_str = f" | {self.guard}" if self.guard else ""
        return f"{self.symbol} {self._render_vars()}{guard_str}: {self.formula}"


class Forall(_BoundFormula):
    """Universal quantifier ``∀ v1, …, (vi, vj), … | guard: φ`` over individual or structural variables."""
    quantifier = "forall"
    symbol     = "∀"


class Exists(_BoundFormula):
    """Existential quantifier ``∃ v1, …, (vi, vj), … | guard: φ`` over individual or structural variables."""
    quantifier = "exists"
    symbol     = "∃"


#: The relations of a counting quantifier to its count, with their printed symbols.
COUNT_RELATIONS = {"at_least": "≥", "at_most": "≤", "exactly": "="}


class Count(_BoundFormula):
    """Counting quantifier over individual or structural variables.

    ``∃≥k v | guard: φ`` (at least *k* instances satisfy φ), ``∃≤k`` (at most *k*) and
    ``∃=k`` (exactly *k*), with ``∃!`` for ``∃=1``. The variables of the quantifier are
    counted jointly: ``∃=2 x, y: φ`` counts the pairs ``(x, y)``. Its denotation is given
    by the counting semantics of the interpretation's logic, ``logic["#"]``.

    Parameters
    ----------
    var_groups, formula, guard
        As for :class:`Forall`.
    relation : str
        ``"at_least"``, ``"at_most"`` or ``"exactly"``.
    k : int
        The count, at least 0.
    """
    quantifier = "count"

    def __init__(
        self,
        var_groups: list[str | list[str]],
        formula: Formula,
        guard: Formula | None = None,
        *,
        relation: str,
        k: int,
    ) -> None:
        if relation not in COUNT_RELATIONS:
            raise ValueError(f"Unknown counting relation {relation!r}: expected one of {sorted(COUNT_RELATIONS)}.")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"The count of a counting quantifier must be an integer of at least 0, got {k!r}.")
        super().__init__(var_groups, formula, guard)
        self.relation = relation
        self.k = k

    @property
    def symbol(self) -> str:   # type: ignore[override]
        if self.relation == "exactly" and self.k == 1:
            return "∃!"
        return f"∃{COUNT_RELATIONS[self.relation]}{self.k}"

    def _rebuild(self, var_groups: list[str | list[str]], formula: Formula,
                 guard: Formula | None = None) -> Count:
        return Count(var_groups, formula, guard=guard, relation=self.relation, k=self.k)


# Knowledge Base

class KB(Formula):
    """{ φ1, …, φn } — flat set of axiom clauses.

    Every clause must be a closed :class:`Formula` (see :meth:`check_clauses`).
    ``validate=False`` skips the check; the parser uses it because it builds the
    KB before names are resolved, and the parse pipeline validates it afterwards.
    """

    def __init__(self, clauses: Sequence[Formula | KB], *, validate: bool = True) -> None:
        flat: list[Formula] = []
        for c in clauses:
            if isinstance(c, KB):
                flat.extend(c.clauses)
            elif isinstance(c, Formula):
                flat.append(c)
            else:
                raise TypeError(f"KB clauses must be Formula objects, got {type(c).__name__}: {c!r}")
        self.clauses: list[Formula] = flat
        if validate:
            self.check_clauses()

    def check_clauses(self) -> None:
        """Raise ``ValueError`` if a clause is not closed (has free variables).

        An open clause would otherwise be silently averaged over its free axes by SatAgg.
        """
        for clause in self.clauses:
            if not clause.is_clause():
                free = clause.free_variables | clause.free_structural_variables
                raise ValueError(
                    f"KB requires closed formulas (no free variables), "
                    f"but found free {free!r} in: {clause!r}"
                )

    def _compute_free_variables(self) -> set[str]:
        fvs: set[str] = set()
        for clause in self.clauses:
            fvs.update(clause.free_variables)
        return fvs

    def _compute_free_structural_variables(self) -> set[str]:
        fvs: set[str] = set()
        for clause in self.clauses:
            fvs.update(clause.free_structural_variables)
        return fvs

    def __add__(self, other: Formula | KB) -> KB:
        if not isinstance(other, Formula):
            return NotImplemented
        if isinstance(other, KB):
            return KB(self.clauses + other.clauses)
        return KB([*self.clauses, other])

    def __radd__(self, other: Formula | KB) -> KB:
        if not isinstance(other, Formula):
            return NotImplemented
        if isinstance(other, KB):
            return KB(other.clauses + self.clauses)
        return KB([other, *self.clauses])

    def __repr__(self) -> str:
        return "{ " + ", ".join(map(str, self.clauses)) + " }"

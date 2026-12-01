"""sltn.fol.walk — Generic traversal of formula and term ASTs."""
from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from sltn.fol.formula import (
    KB,
    And,
    AtomicFormula,
    Equivalent,
    FormulaAxisSelect,
    FormulaTerm,
    Implies,
    Not,
    Or,
    TermFormula,
    _BoundFormula,
    _CallFormula,
)
from sltn.fol.term import (
    Constant,
    FunctionApplication,
    StructuralVariable,
    TermAxisSelect,
    Variable,
    _CallTerm,
    _NameTerm,
)

# The fields of each node type that hold its children, in order: the one description of
# the tree's shape, used both to walk it and to rebuild it.
_CHILD_FIELDS: list[tuple[type | tuple[type, ...], tuple[str, ...]]] = [
    ((_CallTerm, _CallFormula, FunctionApplication, AtomicFormula), ("args",)),
    (TermAxisSelect, ("base_term",)),
    ((And, Or, Implies, Equivalent), ("left", "right")),
    (Not, ("operand",)),
    (_BoundFormula, ("formula", "guard")),
    (TermFormula, ("term",)),
    (FormulaTerm, ("formula",)),
    (FormulaAxisSelect, ("base_formula",)),
    (KB, ("clauses",)),
]


def _child_fields(n: Any) -> tuple[str, ...]:
    for types, names in _CHILD_FIELDS:
        if isinstance(n, types):
            return names
    return ()


def _child_nodes(n: Any) -> list[Any]:
    """Return the direct AST children of *n*, for generic recursive tree walks."""
    children: list[Any] = []
    for f in _child_fields(n):
        value = getattr(n, f)
        if isinstance(value, (list, tuple)):
            children.extend(value)
        elif value is not None:
            children.append(value)
    return children


def _map_children(n: Any, f: Callable[[Any], Any]) -> Any:
    """A shallow copy of *n* with each child replaced by ``f(child)``.

    For raw trees, before resolution: the copy bypasses the constructor, so data that a
    node caches on itself (free variables and axes, the evaluator's cache keys) would be
    copied stale.
    """
    fields = _child_fields(n)
    if not fields:
        return n
    new = copy.copy(n)
    for name in fields:
        value = getattr(n, name)
        if isinstance(value, (list, tuple)):
            setattr(new, name, type(value)(map(f, value)))
        elif value is not None:
            setattr(new, name, f(value))
    return new


def _walk_ast(node: Any, visit: Callable[[Any], None]) -> None:
    """Recursively invoke *visit* on *node* and every descendant AST node."""
    visit(node)
    for child in _child_nodes(node):
        _walk_ast(child, visit)


def _free_names(node: Any) -> set[str]:
    """The names of the raw tree *node* that no quantifier of *node* binds and no
    selection removes: names, annotations and output annotations."""
    match node:
        case _NameTerm():
            return {node.name, *node.axis_annotations}
        case _CallTerm() | _CallFormula():
            found = set(node.output_axes or ())
        case TermAxisSelect() | FormulaAxisSelect():
            return set().union(*map(_free_names, _child_nodes(node))) - {node.axis}
        case _BoundFormula():
            return set().union(*map(_free_names, _child_nodes(node))) - set(node.var_names)
        case _:
            found = set()
    return found.union(*map(_free_names, _child_nodes(node)))


def _bound_names(node: Any) -> set[str]:
    """The names that a quantifier of the raw tree *node* binds."""
    found: set[str] = set()

    def on_node(n: Any) -> None:
        if isinstance(n, _BoundFormula):
            found.update(n.var_names)

    _walk_ast(node, on_node)
    return found


def _all_names(node: Any) -> set[str]:
    """Every name written in the raw tree *node*, free, bound or selected: a fresh name
    avoids them all."""
    found: set[str] = set()

    def on_node(n: Any) -> None:
        match n:
            case _NameTerm():
                found.update((n.name, *n.axis_annotations))
            case _CallTerm() | _CallFormula():
                found.update(n.output_axes or ())
            case TermAxisSelect() | FormulaAxisSelect():
                found.add(n.axis)
            case _BoundFormula():
                found.update(n.var_names)

    _walk_ast(node, on_node)
    return found


def _names_in(node: Any) -> set[str]:
    """Every symbol name and bound name occurring in *node*."""
    found: set[str] = set()

    def on_node(n: Any) -> None:
        match n:
            case _NameTerm() | Variable() | Constant() | StructuralVariable():
                found.add(n.name)
            case _BoundFormula():
                found.update(n.var_names)

    _walk_ast(node, on_node)
    return found

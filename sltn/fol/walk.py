"""sltn.fol.walk — Generic traversal of formula and term ASTs."""
from __future__ import annotations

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
from sltn.fol.term import FunctionApplication, TermAxisSelect, _CallTerm


def _child_nodes(n: Any) -> list[Any]:
    """Return the direct AST children of *n*, for generic recursive tree walks."""
    match n:
        case _CallTerm() | _CallFormula() | FunctionApplication() | AtomicFormula():
            return list(n.args)
        case TermAxisSelect():
            return [n.base_term]
        case And() | Or() | Implies() | Equivalent():
            return [n.left, n.right]
        case Not():
            return [n.operand]
        case _BoundFormula():
            return [n.formula] if n.guard is None else [n.formula, n.guard]
        case TermFormula():
            return [n.term]
        case FormulaTerm():
            return [n.formula]
        case FormulaAxisSelect():
            return [n.base_formula]
        case KB():
            return list(n.clauses)
        case _:
            return []


def _walk_ast(node: Any, visit: Callable[[Any], None]) -> None:
    """Recursively invoke *visit* on *node* and every descendant AST node."""
    visit(node)
    for child in _child_nodes(node):
        _walk_ast(child, visit)

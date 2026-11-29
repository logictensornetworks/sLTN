"""
sltn.parse.pipeline — Entry points of parsing for :class:`~sltn.signature.Signature`.

:meth:`Signature.parse` and :meth:`Signature.parse_term` parse a string into a raw
AST (:mod:`sltn.parse.parser`) and run, in this order:

1. :func:`~sltn.fol.definitions._expand_definitions`        — expand the definitions
2. :func:`~sltn.parse.resolve._resolve`                     — bind every name to its symbol
3. :func:`~sltn.parse.checks._check_arguments`              — sorts of arguments and of terms used as formulas
4. :func:`~sltn.parse.checks._annotate_free_structural_variables` — free structural axes
5. :func:`~sltn.parse.checks._annotate_free_variables`      — free individual variables
6. :func:`~sltn.parse.checks._validate_quantifiers`         — names bound by each quantifier
7. :func:`~sltn.parse.checks._validate_kb_clauses`          — every clause of a KB is closed
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

from sltn.fol.definitions import _expand_definitions
from sltn.fol.formula import (
    Formula,
    FormulaTerm,
    TermFormula,
    _BoundFormula,
)
from sltn.fol.term import (
    Term,
)
from sltn.fol.walk import _child_nodes
from sltn.parse.parser import Vocabulary, formula_not_term_error, parse_string

if TYPE_CHECKING:
    from sltn.signature.signature import Signature
from sltn.parse.checks import (
    _annotate_free_structural_variables,
    _annotate_free_variables,
    _check_arguments,
    _validate_kb_clauses,
    _validate_quantifiers,
)
from sltn.parse.resolve import _resolve

# Top-level parse / pipeline entry points

def _warn_on_escaped_variables(ast: Formula | Term) -> None:
    """Warn when a quantified name also occurs free: usually a missing pair of parentheses."""
    if not isinstance(ast, Formula):
        return
    bound: set[str] = set()
    stack = [ast]
    while stack:
        n = stack.pop()
        if isinstance(n, _BoundFormula):
            bound.update(n.var_names)
        stack.extend(_child_nodes(n))
    escaped = (ast.free_variables | ast.free_structural_variables) & bound
    if escaped:
        warnings.warn(
            f"{sorted(escaped)} occur both quantified and free in {ast}. Quantifiers bind only "
            f"their immediate subformula; write e.g. 'forall x: (A(x) -> B(x))'.",
            stacklevel=4,
        )


def _run_pipeline(ast, sig: Signature):
    """Expand definitions in the raw *ast*, resolve it and run the checks and annotation passes.

    Symbols auto-registered while resolving names (aliases such as ``x1`` or
    ``t'``) are rolled back if any pass fails, so a failed parse leaves *sig*
    unchanged.
    """
    with sig.rollback_aliases_on_error():
        if sig.definitions:
            ast = _expand_definitions(ast, sig)
        ast = _resolve(ast, sig)
        _check_arguments(ast)
        _annotate_free_structural_variables(ast, sig)
        _annotate_free_variables(ast, sig)
        _validate_quantifiers(ast, sig)
        _validate_kb_clauses(ast)
    return ast


def parse_raw(source: str, sig: Signature, expect: Literal["formula", "term", "any"]) -> Formula | Term:
    """Parse *source* with *sig*'s vocabulary, without resolving names.

    ``"any"`` parses a formula, but returns a bare term (``digit(x)``, ``y``) as a term.
    """
    ast = parse_string(source, Vocabulary.of(sig), "term" if expect == "term" else "formula")
    if expect == "any" and isinstance(ast, TermFormula):
        return ast.term
    return ast


def parse(formula_string: str, sig: Signature) -> Formula | Term:
    """Parse *formula_string* against *sig* and run the full pipeline (``sig.parse``).

    The result is a formula, or a term when the whole string is a term (``digit(x)``).
    """
    ast = _run_pipeline(parse_raw(formula_string, sig, "any"), sig)
    _warn_on_escaped_variables(ast)
    return ast


def parse_term(term_string: str, sig: Signature) -> Term:
    """Parse *term_string* against *sig* and run the resolution pipeline (``sig.parse_term``).

    Raises ``TypeError`` if the string is a formula, e.g. a predicate application
    ``P(x)``; a formula inside the term, as a Bool argument (``h(P(x))``), is valid.
    """
    with sig.rollback_aliases_on_error():
        ast = _run_pipeline(parse_raw(term_string, sig, "term"), sig)
        if isinstance(ast, FormulaTerm):   # a definition whose body is a formula
            raise formula_not_term_error(term_string, ast.formula, {})
    return ast

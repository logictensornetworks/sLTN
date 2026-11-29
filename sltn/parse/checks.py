"""
sltn.parse.checks — Checks and annotations of ASTs.

:func:`check_definition_body` checks the parsed body of a definition when it is
declared. The other passes run, in this order, on every resolved AST:

- :func:`_check_arguments`                    — number and sorts of the arguments, and
                                                Bool sort of the terms used as formulas
- :func:`_annotate_free_structural_variables` — free structural axes of each node, with the
                                                checks of consumed axes and selections
- :func:`_annotate_free_variables`            — free individual variables of each node
- :func:`_validate_quantifiers`               — names bound by each quantifier
- :func:`_validate_kb_clauses`                — every clause of a KB is closed
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from sltn.fol.definitions import _names_in
from sltn.fol.formula import (
    KB,
    And,
    AtomicFormula,
    Equivalent,
    Formula,
    FormulaAxisSelect,
    FormulaTerm,
    Implies,
    Not,
    Or,
    StructuralRelation,
    TermFormula,
    _BoundFormula,
    _CallFormula,
)
from sltn.fol.term import (
    Constant,
    FunctionApplication,
    StructuralVariable,
    Term,
    TermAxisSelect,
    Variable,
    _CallTerm,
)
from sltn.fol.walk import _child_nodes, _walk_ast
from sltn.parse.resolve import _misused_name_error
from sltn.parse.tokenizer import _base_name_of
from sltn.signature.symbols import PredicateSymbol

if TYPE_CHECKING:
    from sltn.signature.signature import Signature


# Axis checks

def _check_selection(axis: str, base: Any) -> None:
    """Raise unless ``base[axis=k]`` selects a structural axis of *base*."""
    available = base._free_structural_variables or set()
    if axis not in available:
        raise ValueError(
            f"Selection '[{axis}=...]' on '{base}': '{axis}' is not a structural axis of it. "
            f"Its structural axes are {sorted(available) or '(none)'}."
        )


def _check_consumed_axes(node: Any) -> None:
    """Raise unless each dimension in ``input_dims`` has between one and as many distinct argument axes as it occurs."""
    from collections import Counter
    expected = Counter(d.name for d in node.symbol.input_dims)
    if not expected:
        return
    found: dict[str, list[str]] = {}
    for arg in node.args:
        for name, dim in arg._axis_dimensions().items():
            if dim is not None and dim.name in expected and name not in found.get(dim.name, []):
                found.setdefault(dim.name, []).append(name)
    for dim, n in expected.items():
        axes = found.get(dim, [])
        if not axes:
            raise ValueError(
                f"'{node}': '{node.symbol.name}' consumes '{dim}' (input_dims), "
                f"but none of its arguments has an axis over '{dim}'."
            )
        if len(axes) > n:
            raise ValueError(
                f"'{node}': '{node.symbol.name}' consumes {n} axis(es) over '{dim}' "
                f"(input_dims), but its arguments have {len(axes)}: {axes}. "
                f"Use the same name for an axis shared by several arguments."
            )


# Argument validation

def _sort_name(arg: Formula | Term) -> str | None:
    """Sort of a resolved argument; ``None`` when it has none (a structural variable
    over a dimension without a sort)."""
    match arg:
        case Variable() | Constant():
            return arg.symbol.sort.name
        case FunctionApplication():
            return arg.symbol.output_sort.name
        case TermAxisSelect():
            return _sort_name(arg.base_term)
        case StructuralVariable():
            sort = arg.symbol.dimension.sort
            return sort.name if sort is not None else None
        case FormulaTerm():
            return "Bool"
        case _:
            return None


def _check_arguments(node: Formula | Term) -> None:
    """Check the number and the sorts of the arguments of every predicate and function,
    and that every term in formula position has sort ``Bool``.

    Sorts are compared by name, so a sort redeclared after a symbol was declared
    still matches. Arguments are checked before the call that uses them, so the
    innermost mistake is reported: ``Near(embed(x, x))`` reports ``embed``'s arity.
    """
    for child in _child_nodes(node):
        _check_arguments(child)
    if isinstance(node, TermFormula):
        got = _sort_name(node.term)
        if got is not None and got != "Bool":
            raise TypeError(
                f"'{node.term}' has sort '{got}' and is used as a formula; only terms "
                f"of sort 'Bool' can be formulas."
            )
    if isinstance(node, (AtomicFormula, FunctionApplication)):
        sym = node.symbol
        kind = "Predicate" if isinstance(sym, PredicateSymbol) else "Function"
        expected = sym.input_sorts
        if len(node.args) != len(expected):
            raise TypeError(
                f"{kind} '{sym.name}' expects {len(expected)} argument(s), got {len(node.args)}, in {node}."
            )
        for i, (arg, sort) in enumerate(zip(node.args, expected, strict=True)):
            got = _sort_name(arg)
            if got is not None and got != sort.name:
                raise TypeError(
                    f"{kind} '{sym.name}': argument {i} has sort '{got}', expected '{sort.name}', in {node}."
                )


# Quantifier validation

def _validate_quantifiers(node: Formula | Term, sig: Signature) -> None:
    """Validate the names bound by every quantifier, also inside arguments.

    - A quantifier must not bind the same name twice (``forall y, y``).
    - A diagonal group ``(t, t1)`` pairs individual variables only, never structural ones.
    - Every bound variable must occur free in the body or the guard (as a free
      variable, or as a free structural axis); otherwise the quantifier is vacuous
      (``forall y: C(x)``).

    Nested shadowing is allowed when the outer variable is used
    (``forall y: (C(y) & forall y: C(y))``). In ``forall y: forall y: C(y)``
    the outer ``y`` is vacuous and is rejected.

    Raises :class:`ValueError` if a violation is found.
    """
    _walk_ast(node, lambda n: _check_quantifier(n, sig))


def _check_quantifier(node: Any, sig: Signature) -> None:
    """Check the names bound by *node*, if it is a quantifier (see :func:`_validate_quantifiers`)."""
    if not isinstance(node, _BoundFormula):
        return
    duplicates = sorted({v for v in node.var_names if list(node.var_names).count(v) > 1})
    if duplicates:
        raise ValueError(
            f"Quantifier binds {', '.join(map(repr, duplicates))} more than once: "
            f"{list(node.var_names)}."
        )
    structural = [v for v in node.var_names if v in sig.structural_variables]
    individual = [v for v in node.var_names if v not in sig.structural_variables]
    if structural and individual:
        q = "forall" if node.quantifier == "forall" else "exists"
        raise ValueError(
            f"Quantifier mixes individual variable(s) {individual} and structural "
            f"variable(s) {structural}. Nest them instead, e.g. "
            f"'{q} {', '.join(individual)}: {q} {', '.join(structural)}: ...'."
        )
    paired = [g for g in node._var_groups if len(g) > 1 and set(g) & set(structural)]
    if paired:
        group = ", ".join(paired[0])
        raise ValueError(
            f"Diagonal quantification '({group})' pairs individual variables by "
            f"position; it is not defined for structural variables. Quantify over "
            f"all pairs ('{group}'), or relate the positions with a structural "
            f"relation in the guard (e.g. '| same({group})')."
        )
    dims = {sig.structural_variables[v].dimension.name for v in structural}
    if len(dims) > 1:
        raise ValueError(
            f"Quantifier binds structural variables {structural} over different "
            f"dimensions {sorted(dims)}. Use one quantifier per dimension."
        )
    free = set(node.formula.free_variables)
    used_axes = set(node.formula.free_structural_variables)
    if node.guard is not None:
        free |= node.guard.free_variables
        used_axes |= node.guard.free_structural_variables
    for vname in node.var_names:
        if vname in sig.variables and vname not in free:
            raise ValueError(
                f"Variable '{vname}' is declared in the quantifier but never used "
                f"in the formula body or guard, so the quantifier has no effect. "
                f"Remove '{vname}' from the quantifier or use it in the body."
            )
        if vname in sig.structural_variables and vname not in used_axes:
            raise ValueError(
                f"Structural variable '{vname}' is declared in the quantifier but names no "
                f"free axis of the formula body or guard, so the quantifier has no effect. "
                f"Free structural axes: {sorted(used_axes) or '(none)'}."
            )


# Structural-variable annotation (dimensional calculus)

def _annotate_free_structural_variables(node: Formula | Term, sig: Signature) -> set[str]:
    """Recursively annotate every AST node with its free structural-variable set.

    Stores the result as ``node._free_structural_variables`` and returns it.
    Called by :meth:`Signature.parse` after symbol resolution.

    Rules (structural axis calculus under explicit structural-variable naming):

    - d(StructuralVariable sv)                      = {sv.symbol.name}
    - d(Variable x[a₁,…,aₙ]) / d(Constant c[a₁,…,aₙ]) = {a₁, …, aₙ}
    - d(FunctionApplication f(t₁,…,tₖ)[o₁,…,oₘ])     = (∪ d(tᵢ) − consumed(f)) ∪ {o₁, …, oₘ}
    - d(AtomicFormula P(t₁,…,tₖ)[o₁,…,oₘ])           = (∪ d(tᵢ) − consumed(P)) ∪ {o₁, …, oₘ}
      (the dimension of each axis comes from the symbols in the tree; see
      :func:`~sltn.fol.term._call_axis_dims`)
    - d(StructuralRelation R(α₁,…,αₖ))              = {α₁, …, αₖ}
    - d(e[α=idx])                                    = d(e) − {α}
    - d(∘(φ, ψ))                                     = d(φ) ∪ d(ψ)
    - d(¬φ)                                          = d(φ)
    - d(Q v₁,…,vₖ | γ : φ)                           = (d(φ) ∪ d(γ)) − {vᵢ | vᵢ ∈ sig.structural_variables}
    - d(KB({φ₁, …, φₖ}))                             = ∪ d(φᵢ)
    """
    dims: set[str]

    match node:
        case StructuralVariable():
            dims = {node.symbol.name}

        case Variable() | Constant():
            dims = set(node._axis_dimensions())

        case TermAxisSelect():
            _annotate_free_structural_variables(node.base_term, sig)
            _check_selection(node.axis, node.base_term)
            base_dims: set[str] = node.base_term._free_structural_variables or set()
            dims = base_dims - {node.axis}

        case FunctionApplication():
            for arg in node.args:
                _annotate_free_structural_variables(arg, sig)
            _check_consumed_axes(node)
            dims = set(node._axis_dimensions())

        case StructuralRelation():
            dims = set(node.var_names)

        case AtomicFormula():
            for arg in node.args:
                _annotate_free_structural_variables(arg, sig)
            _check_consumed_axes(node)
            dims = set(node._axis_dimensions())

        case TermFormula():
            dims = _annotate_free_structural_variables(node.term, sig)

        case FormulaTerm():
            dims = _annotate_free_structural_variables(node.formula, sig)

        case FormulaAxisSelect():
            inner_dims = _annotate_free_structural_variables(node.base_formula, sig)
            _check_selection(node.axis, node.base_formula)
            dims = inner_dims - {node.axis}

        case And() | Or() | Implies() | Equivalent():
            dl = _annotate_free_structural_variables(node.left, sig)
            dr = _annotate_free_structural_variables(node.right, sig)
            dims = dl | dr

        case Not():
            dims = _annotate_free_structural_variables(node.operand, sig)

        case _BoundFormula():
            guard_dims: set[str] = set()
            if node.guard is not None:
                guard_dims = _annotate_free_structural_variables(node.guard, sig)
            inner_dims = _annotate_free_structural_variables(node.formula, sig)
            dims = inner_dims | guard_dims
            for vname in node.var_names:
                if vname in sig.structural_variables:
                    dims -= {vname}

        case KB():
            dims = set()
            for clause in node.clauses:
                dims |= _annotate_free_structural_variables(clause, sig)

        case _:
            dims = set()

    node._free_structural_variables = dims
    return dims


# Free-variable annotation

def _annotate_free_variables(node: Formula | Term, sig: Signature) -> set[str]:
    """Recursively annotate every AST node with its set of free FOL variables.

    Unlike :func:`_annotate_free_structural_variables`, this pass needs no
    signature lookups (no alias resolution) — it just eagerly caches, bottom
    up, the exact same result each node's own ``_compute_free_variables()``
    would produce lazily. Stores the result as ``node._free_variables`` and
    returns it. Called by :meth:`Signature.parse` after symbol resolution.
    """
    for child in _child_nodes(node):
        _annotate_free_variables(child, sig)
    node._free_variables = node._compute_free_variables()
    return node._free_variables


# KB clause validation (post-annotation)

def _validate_kb_clauses(node: Any) -> None:
    """Raise ValueError for any KB in *node* whose clauses are not closed."""
    def check(n: Any) -> None:
        if isinstance(n, KB):
            n.check_clauses()
    _walk_ast(node, check)


# Definition bodies

def check_definition_body(name: str, params: list[str], body: Formula | Term, sig: Signature) -> None:
    """Check the parsed *body* of a definition when it is declared.

    The body may call only declared symbols and earlier definitions, never the
    definition itself: definitions are expanded when formulas are parsed, so a
    recursive one would never terminate. Every other name in the body must be a
    parameter, an alias of one, or a declared symbol. An unused parameter raises
    a warning.
    """
    called: set[str] = set()

    def on_node(n: Any) -> None:
        if isinstance(n, (_CallTerm, _CallFormula)):
            called.add(n.symbol)

    _walk_ast(body, on_node)
    if name in called:
        raise ValueError(
            f"Definition '{name}' is recursive: its body uses '{name}'. Definitions are "
            f"expanded when formulas are parsed, so they cannot refer to themselves."
        )
    names = _names_in(body)
    for n in sorted(names - set(params)):
        misused = _misused_name_error(n, sig) if n in sig.predicates else None
        if misused is not None:
            raise misused
    for n in sorted(called | (names - set(params))):
        # An alias of a parameter (U1 for U) becomes the alias of the argument.
        if n in sig.definitions or _base_name_of(n) in params:
            continue
        try:
            sig.get(n)
        except KeyError:
            if sig.alias(n) is None:
                raise NameError(
                    f"Definition '{name}': its body uses '{n}', which is not declared. "
                    f"Declare it (or define it) before '{name}'."
                ) from None
    unused = [p for p in params if p not in names]
    if unused:
        warnings.warn(
            f"Definition '{name}': parameter(s) {unused} do not occur in the body '{body}'.",
            stacklevel=3,
        )

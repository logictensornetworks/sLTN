"""
sltn.parse.pipeline — Parse-time AST pipeline for :class:`~sltn.signature.Signature`.

These functions are invoked by :meth:`Signature.parse` and :meth:`Signature.parse_term`
after the grammar produces a raw AST.  The pipeline runs in this order:

1. :func:`_expand_definitions`               — expand syntactic abbreviations
2. :func:`_resolve`                          — bind every name to its Symbol
3. :func:`_check_arguments`                  — check the number and sorts of arguments, and
                                               that terms used as formulas have sort Bool
4. :func:`_annotate_free_structural_variables` — compute d(node) for each AST node
5. :func:`_annotate_free_variables`          — compute free FOL variables per node
6. :func:`_validate_quantifiers`            — check bound names are distinct and used
7. :func:`_validate_kb_clauses`             — check every clause of a parsed KB is closed
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

from sltn.fol.definitions import _expand_definitions, _names_in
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
    as_formula,
    as_term,
)
from sltn.fol.term import (
    Constant,
    FunctionApplication,
    StructuralVariable,
    Term,
    TermAxisSelect,
    Variable,
    _CallTerm,
    _NameTerm,
)
from sltn.fol.walk import _child_nodes, _walk_ast
from sltn.parse.parser import Vocabulary, formula_not_term_error, parse_string
from sltn.parse.tokenizer import _base_name_of
from sltn.signature.symbols import (
    ConstantSymbol,
    PredicateSymbol,
    StructuralVariableSymbol,
    VariableSymbol,
)

if TYPE_CHECKING:
    from sltn.signature.signature import Signature


# Symbol resolution

def _dimension_name_error(name: str) -> NameError:
    return NameError(
        f"'{name}' is a dimension name (or an alias of one), which can't name an axis. "
        f"Declare a structural variable over the dimension with "
        f"sig.structural_variable(name, dimension) and use that name instead."
    )


def _check_annotation_dimensions(name: str, dims: list, annotations: list, sig: Signature) -> None:
    """Raise unless ``name[...]`` names every structural axis of the symbol.

    The i-th annotation names the i-th declared dimension, so there must be one
    distinct structural variable (or alias) per dimension.
    """
    written = f"{name}[{', '.join(annotations)}]" if annotations else name
    if len(annotations) != len(dims):
        raise ValueError(
            f"'{written}' names {len(annotations)} structural axis/axes, but '{name}' has "
            f"{len(dims)} dimension(s) {[d.name for d in dims]}. Name each axis with a "
            f"structural variable over its dimension."
            if dims else
            f"'{written}' has axis annotations, but '{name}' has no structural dimensions."
        )
    if len(set(annotations)) != len(annotations):
        raise ValueError(f"'{written}' uses the same axis name more than once.")
    for dim, ann in zip(dims, annotations, strict=True):
        ann_dim = sig.dimension_of(ann)
        if ann_dim is None:
            if sig.is_dimension_name(ann):
                raise _dimension_name_error(ann)
            raise NameError(
                f"Axis annotation '{ann}' in '{written}' is not a structural variable "
                f"or an alias of one."
            )
        if ann_dim.name != dim.name:
            raise ValueError(
                f"Axis annotation '{ann}' in '{written}' ranges over "
                f"dimension '{ann_dim.name}', but the axis it renames has dimension '{dim.name}'."
            )


def _check_output_annotation(sym, output_axes: list | None, sig: Signature) -> None:
    """Raise unless ``f(...)[a1, …]`` names exactly the output axes of *sym*, in order."""
    if not sym.output_dims and output_axes:
        raise ValueError(
            f"'{sym.name}(...)[{', '.join(output_axes)}]': '{sym.name}' declares no output "
            f"dimensions, so its result keeps the argument axes and takes no annotation. "
            f"To rename an argument axis, annotate the argument instead (e.g. x[t1])."
        )
    _check_annotation_dimensions(f"{sym.name}(...)", sym.output_dims, list(output_axes or []), sig)


def _relation_argument_names(sym, args: list, sig: Signature) -> tuple[str, ...]:
    """Return the axis names passed to the structural relation *sym*, checking each one."""
    dims = sym.dims
    if len(args) != len(dims):
        raise ValueError(
            f"Structural relation '{sym.name}' takes {len(dims)} argument(s) "
            f"({[d.name for d in dims]}), got {len(args)}."
        )
    names = []
    for arg, dim in zip(args, dims, strict=True):
        if not isinstance(arg, _NameTerm) or arg.axis_annotations:
            raise ValueError(
                f"Arguments of structural relation '{sym.name}' must be structural variable "
                f"names, got '{arg}'."
            )
        arg_dim = sig.dimension_of(arg.symbol)
        if arg_dim is None:
            if sig.is_dimension_name(arg.symbol):
                raise _dimension_name_error(arg.symbol)
            raise NameError(
                f"Argument '{arg.symbol}' of structural relation '{sym.name}' is not a structural "
                f"variable or an alias of one."
            )
        if arg_dim.name != dim.name:
            raise ValueError(
                f"Argument '{arg.symbol}' of structural relation '{sym.name}' ranges over "
                f"dimension '{arg_dim.name}', but the relation expects '{dim.name}' there."
            )
        names.append(arg.symbol)
    return tuple(names)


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


def check_definition_body(name: str, params: list[str], body: str, output_sort: Any, sig: Signature) -> None:
    """Check a definition body when it is declared.

    The body may call only declared symbols and earlier definitions, never the
    definition itself: definitions are expanded when formulas are parsed, so a
    recursive one would never terminate. Every other name in the body must be a
    parameter, an alias of one, or a declared symbol. An unused parameter raises
    a warning.
    """
    body_ast = parse_raw(body, sig, "any")
    called: set[str] = set()

    def on_node(n: Any) -> None:
        if isinstance(n, (_CallTerm, AtomicFormula)):
            called.add(n.symbol if isinstance(n.symbol, str) else n.symbol.name)

    _walk_ast(body_ast, on_node)
    if name in called:
        raise ValueError(
            f"Definition '{name}' is recursive: its body uses '{name}'. Definitions are "
            f"expanded when formulas are parsed, so they cannot refer to themselves."
        )
    names = _names_in(body_ast)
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
            f"Definition '{name}': parameter(s) {unused} do not occur in the body {body!r}.",
            stacklevel=3,
        )


def _unsorted_structural_variable_error(sym, action: str) -> TypeError:
    dim = sym.dimension.name
    return TypeError(
        f"Structural variable '{sym.name}' cannot be {action}: its dimension '{dim}' "
        f"has no sort. Declare it with sig.dimension('{dim}', sort=...)."
    )


def _misused_name_error(name: str, sig: Signature, annotations: list[str] = ()) -> TypeError | None:
    """The error for a bare *name* that is declared, but not as a term.

    A bare name is always a term (a variable, constant or structural variable); a
    predicate is always applied, ``Rain()`` for a nullary one.
    """
    if name in sig.predicates:
        if sig.predicates[name].input_sorts:
            return TypeError(f"'{name}' is a predicate; apply it to its arguments, e.g. '{name}(...)'.")
        axes = f"[{', '.join(annotations)}]" if annotations else ""
        return TypeError(f"'{name}' is a nullary predicate; write '{name}(){axes}'.")
    if name in sig.functions or name in sig.definitions:
        kind = "function" if name in sig.functions else "definition"
        return TypeError(f"'{name}' is a {kind}; apply it to its arguments, e.g. '{name}(...)'.")
    if name in sig.structural_relations:
        return _relation_as_term_error(name)
    if name in sig.sorts:
        return TypeError(f"'{name}' is a sort, not a term; quantify over a variable of sort '{name}'.")
    return None


def _relation_as_term_error(name: str) -> TypeError:
    return TypeError(
        f"'{name}' is a structural relation; it can be used only as a formula, "
        f"e.g. in a guard: 'forall t, t1 | {name}(t, t1): ...'."
    )


def _resolve_name(node: _NameTerm, sig: Signature) -> Term:
    """The variable, constant or structural variable that the bare name *node* refers to.

    A name that is neither, but is the alias of a declared variable (``t1``, ``x'``),
    registers that alias in *sig*.
    """
    name, annotations = node.symbol, list(node.axis_annotations)
    sym = (sig.structural_variables.get(name) or sig.variables.get(name)
           or sig.constants.get(name) or sig.alias(name))
    match sym:
        case StructuralVariableSymbol():
            if sym.dimension.sort is None:
                raise _unsorted_structural_variable_error(sym, "used as a term")
            return StructuralVariable(sym, annotations)
        case VariableSymbol() | ConstantSymbol():
            _check_annotation_dimensions(name, sym.dims, annotations, sig)
            return (Variable if isinstance(sym, VariableSymbol) else Constant)(sym, annotations)
    misused = _misused_name_error(name, sig, annotations)
    if misused is not None:
        raise misused
    if sig.is_dimension_name(name):
        raise _dimension_name_error(name)
    raise NameError(
        f"Symbol '{name}' is not declared in signature '{sig.name}'. "
        f"Available variables: {list(sig.variables)}, "
        f"constants: {list(sig.constants)}, "
        f"structural_variables: {list(sig.structural_variables)}."
    )


def _check_bound_names(node: _BoundFormula, sig: Signature) -> None:
    """Raise unless every name bound by *node* is a variable, a structural variable or an alias."""
    for name in node.var_names:
        if name in sig.structural_variables or name in sig.variables:
            continue
        if sig.is_dimension_name(name):
            raise _dimension_name_error(name)
        if sig.alias(name) is None:
            raise NameError(
                f"Quantified name '{name}' in signature '{sig.name}' is not declared "
                f"as a variable (sig.variable(...)) or a structural variable "
                f"(sig.structural_variable(...)), and is not a recognized numeric/primed "
                f"alias of one (e.g. 't1' for 't')."
            )


def _resolve(node: Formula | Term, sig: Signature) -> Formula | Term:
    """The resolved copy of the raw AST *node*: every name refers to its symbol in *sig*.

    An application of a function in formula position, or of a predicate in term
    position, can only come from an AST built without the signature's vocabulary;
    it is converted like the parser does.
    """
    def r(n: Any) -> Any:
        return _resolve(n, sig)

    match node:
        case _NameTerm():
            return _resolve_name(node, sig)

        case _CallTerm() if node.symbol in sig.functions:
            fn = sig.functions[node.symbol]
            _check_output_annotation(fn, node.output_axes, sig)
            return FunctionApplication(fn, [r(a) for a in node.args], output_axes=node.output_axes)

        case _CallTerm() if node.symbol in sig.predicates or node.symbol in sig.structural_relations:
            return r(FormulaTerm(AtomicFormula(node.symbol, *node.args, structural_axes=node.output_axes)))

        case _CallTerm():
            raise NameError(
                f"Function '{node.symbol}' is not declared in signature '{sig.name}'. "
                f"Available functions: {list(sig.functions)}."
            )

        case AtomicFormula() if node.pred_name in sig.predicates:
            pred = sig.predicates[node.pred_name]
            _check_output_annotation(pred, node.structural_axes, sig)
            return AtomicFormula(pred, *map(r, node.args), structural_axes=node.structural_axes)

        case AtomicFormula() if node.pred_name in sig.structural_relations:
            rel = sig.structural_relations[node.pred_name]
            return StructuralRelation(rel, *_relation_argument_names(rel, list(node.args), sig))

        case AtomicFormula() if node.pred_name in sig.functions:
            return r(TermFormula(_CallTerm(node.pred_name, list(node.args), node.structural_axes)))

        case AtomicFormula():
            raise NameError(
                f"Predicate or structural relation '{node.pred_name}' is not declared in "
                f"signature '{sig.name}'. Available predicates: {list(sig.predicates)}, "
                f"structural relations: {list(sig.structural_relations)}."
            )

        case TermFormula():
            return as_formula(r(node.term))

        case FormulaTerm():
            formula = r(node.formula)
            if isinstance(formula, StructuralRelation):
                raise _relation_as_term_error(formula.pred_name)
            return as_term(formula)

        case TermAxisSelect():
            return TermAxisSelect(r(node.base_term), axis=node.axis, index=node.index)

        case FormulaAxisSelect():
            return FormulaAxisSelect(r(node.base_formula), axis=node.axis, index=node.index)

        case Not():
            return Not(r(node.operand))

        case And() | Or() | Implies() | Equivalent():
            return type(node)(r(node.left), r(node.right))

        case _BoundFormula():
            _check_bound_names(node, sig)
            guard = r(node.guard) if node.guard is not None else None
            return type(node)(node._var_groups, r(node.formula), guard=guard)

        case KB():
            return KB([r(c) for c in node.clauses], validate=False)

    return node   # already resolved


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

"""
sltn.fol.definitions — Syntactic definition expansion for the parse pipeline.

A :class:`~sltn.signature.Definition` is a named macro declared via
:meth:`Signature.define`.  This module provides :func:`_expand_definitions`,
which walks the raw AST produced by the parser and substitutes every
definition call with the corresponding body, renaming body quantifiers that
would capture an individual variable of the arguments.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from sltn.fol.formula import (
    KB,
    And,
    AtomicFormula,
    Equivalent,
    Exists,
    Forall,
    Formula,
    FormulaAxisSelect,
    Implies,
    Not,
    Or,
    TermFormula,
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
from sltn.parse.tokenizer import _base_name_of

# Definition expansion

def _child_nodes(n: Any) -> list[Any]:
    """Return the direct AST children of *n*, for generic recursive tree walks."""
    match n:
        case _CallTerm() | FunctionApplication():
            return list(n.args)
        case TermAxisSelect():
            return [n.base_term]
        case AtomicFormula():
            return list(n.args)
        case And() | Or() | Implies() | Equivalent():
            return [n.left, n.right]
        case Not():
            return [n.operand]
        case Forall() | Exists():
            children = [n.formula]
            if getattr(n, "guard", None) is not None:
                children.append(n.guard)
            return children
        case TermFormula():
            return [n.term]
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


def _collect_all_structural_axis_strings(node: Any) -> set[str]:
    """Collect every structural axis name string appearing in *node*."""
    found: set[str] = set()

    def on_node(n: Any) -> None:
        match n:
            case _NameTerm() | Variable() | Constant() | StructuralVariable():
                found.update(n.axis_annotations)
            case _CallTerm():
                if n.output_axes is not None:
                    found.update(n.output_axes)
            case TermAxisSelect():
                found.add(n.axis)
            case AtomicFormula():
                if n.structural_axes is not None:
                    found.update(n.structural_axes)
            case FormulaAxisSelect():
                found.add(n.axis)
            case Forall() | Exists():
                for group in n._var_groups:
                    found.update(group)

    _walk_ast(node, on_node)
    return found


def _fresh_structural_axis(base: str, used: set[str]) -> str:
    """A primed alias of *base* (``s1'``) not in *used*: it ranges over the same dimension."""
    cand = base + "'"
    while cand in used:
        cand += "'"
    return cand


def _resolve_dst_clash_with_struct_quantifiers(repl: Any, dst: str) -> None:
    """If *dst* is bound by ``Forall``/``Exists`` in *repl*, rename that binder (capture-avoid).

    Needed when a definition maps ``s → s1`` but *repl* already contains ``∀ s1 | …`` from a
    nested macro expansion: blind global renames would conflate the two roles.
    """
    def visit(n: Any) -> None:
        # Children first: an inner binder of dst must be renamed before its outer one.
        for child in _child_nodes(n):
            visit(child)
        if isinstance(n, (Forall, Exists)) and dst in n.var_names:
            fresh = _fresh_structural_axis(dst, _collect_all_structural_axis_strings(repl))
            n._var_groups = [[fresh if v == dst else v for v in group] for group in n._var_groups]
            _rename_structural_axes_inplace(n.formula, {dst: fresh})
            if n.guard is not None:
                _rename_structural_axes_inplace(n.guard, {dst: fresh})

    visit(repl)


def _rename_structural_axes_inplace(node: Any, mapping: dict[str, str]) -> None:
    """Rename structural axis name strings inside *node* (mutate in place)."""
    if not mapping:
        return

    def m(ax: str) -> str:
        return mapping.get(ax, ax)

    def visit(n: Any) -> None:
        match n:
            case _NameTerm() | Variable() | Constant() | StructuralVariable():
                if n.axis_annotations:
                    n.axis_annotations[:] = [m(a) for a in n.axis_annotations]
            case _CallTerm() if n.output_axes is not None:
                n.output_axes = [m(a) for a in n.output_axes]
            case AtomicFormula() if n.structural_axes is not None:
                n.structural_axes[:] = [m(a) for a in n.structural_axes]
            case TermAxisSelect() | FormulaAxisSelect():
                n.axis = m(n.axis)

    _walk_ast(node, visit)


def _declared_names(sig: Any) -> set[str]:
    """Names declared explicitly in *sig* (auto-registered aliases excluded)."""
    names = {n for n in (*sig.variables, *sig.structural_variables) if sig.alias_base(n) is None}
    return names | set(sig.constants) | set(sig.functions) | set(sig.predicates) \
        | set(sig.dimensions) | set(sig.structural_relations)


def _substitute_axis_name(name: str, subst: dict[str, Any]) -> str:
    """Substitute a structural axis name via the term substitution map.

    If *name* maps to a named symbol term in *subst*, returns that node's
    logical ``name``.  Otherwise returns *name* unchanged.
    """
    if name in subst:
        val = subst[name]
        match val:
            case _NameTerm() | Variable() | Constant() | StructuralVariable():
                return val.name
    return name


def _names_in(node: Any) -> set[str]:
    """Every symbol name and bound name occurring in *node*."""
    found: set[str] = set()

    def on_node(n: Any) -> None:
        match n:
            case _NameTerm() | Variable() | Constant() | StructuralVariable():
                found.add(n.name)
            case Forall() | Exists():
                found.update(n.var_names)

    _walk_ast(node, on_node)
    return found


def _fresh_name(base: str, used: set[str]) -> str:
    cand = base + "'"
    while cand in used:
        cand += "'"
    return cand


def _substitute(
    node: Any,
    subst: dict[str, Any],
    *,
    sig: Any,
    avoid: frozenset[str] = frozenset(),
) -> Any:
    """Syntactically substitute symbol names from *subst* in a formula/term AST.

    Replaces every symbol reference whose logical name is a key in *subst* with a
    copy of ``subst[name]``; structural axis names that are keys (parameters bound
    to structural variables) are substituted too. Used to instantiate a definition
    body with the call-site arguments.

    An annotation in the body names the axes of the argument there: ``a[s]`` with
    ``a`` bound to ``x[t]`` gives ``x[s]``, and with ``a`` bound to ``sm(x[t])[t]``
    gives ``sm(x[s])[s]`` (see :func:`_annotate_argument`). A bare ``a`` keeps the
    argument as written.

    *avoid* holds individual variable names free in the arguments: a quantifier in the
    body binding one of them is renamed (``y`` → ``y'``) so the argument isn't captured.
    """
    def sub(n: Any, s: dict[str, Any] = subst) -> Any:
        return _substitute(n, s, sig=sig, avoid=avoid)

    match node:
        case _NameTerm() | Variable() | Constant() | StructuralVariable():
            if node.name not in subst:
                return node
            repl = copy.deepcopy(subst[node.name])
            if isinstance(node, StructuralVariable) or not node.axis_annotations:
                return repl
            return _annotate_argument(repl, [_substitute_axis_name(a, subst) for a in node.axis_annotations], sig)

        case _CallTerm():
            new_output_axes = (
                [_substitute_axis_name(ax, subst) for ax in node.output_axes]
                if node.output_axes is not None else None
            )
            return _CallTerm(node.symbol, [sub(a) for a in node.args], output_axes=new_output_axes)

        case TermAxisSelect():
            return TermAxisSelect(sub(node.base_term), node.index, _substitute_axis_name(node.axis, subst))

        case AtomicFormula():
            new_structural_axes = (
                [_substitute_axis_name(ax, subst) for ax in node.structural_axes]
                if node.structural_axes is not None else None
            )
            return AtomicFormula(node.symbol, *[sub(a) for a in node.args],
                                 structural_axes=new_structural_axes)

        case TermFormula():
            return TermFormula(sub(node.term))

        case FormulaAxisSelect():
            return FormulaAxisSelect(sub(node.base_formula),
                                     axis=_substitute_axis_name(node.axis, subst), index=node.index)

        case And() | Or() | Implies() | Equivalent():
            return type(node)(sub(node.left), sub(node.right))

        case Not():
            return Not(sub(node.operand))

        case Forall() | Exists():
            rename: dict[str, str] = {}
            for v in node.var_names:
                if v in subst and isinstance(subst[v], (_NameTerm, Variable, Constant, StructuralVariable)):
                    rename[v] = subst[v].name
            non_renamed_bound = {v for v in node.var_names if v not in rename}
            inner = {k: v for k, v in subst.items() if k not in non_renamed_bound}
            captured = non_renamed_bound & avoid
            if captured:
                used = _names_in(node) | set(avoid)
                for v in sorted(captured):
                    fresh = _fresh_name(v, used)
                    used.add(fresh)
                    rename[v] = fresh
                    inner[v] = _NameTerm(fresh)

            new_var_groups = [[rename.get(v, v) for v in group] for group in node._var_groups]
            new_guard = sub(node.guard, inner) if node.guard is not None else None
            return type(node)(new_var_groups, sub(node.formula, inner), guard=new_guard)

        case KB():
            return KB([sub(c) for c in node.clauses],
                      validate=False)   # names are not resolved yet; the pipeline validates the KB

        case _:
            return node


def _apply_call_axes(root: Any, axes: list[str], sym_name: str) -> None:
    """Put the call-site output annotation ``D(…)[axes]`` on the expanded body's root."""
    match root:
        case TermFormula():
            return _apply_call_axes(root.term, axes, sym_name)
        case AtomicFormula():
            current, attr = root.structural_axes, "structural_axes"
        case _CallTerm():
            current, attr = root.output_axes, "output_axes"
        case _:
            raise ValueError(
                f"Definition '{sym_name}' is called with output axes {axes}, but its body "
                f"is a {type(root).__name__}, not a single predicate/function application."
            )
    if current is not None and len(current) != len(axes):
        raise ValueError(
            f"Definition '{sym_name}' is called with output axes {axes}, but its body "
            f"already names {len(current)} output axis/axes {list(current)}."
        )
    setattr(root, attr, axes)
    return None


# Sort and axis inference on the unresolved AST (to validate definition calls)

def _call_target(name: str, sig: Any) -> Any:
    """The function, predicate or definition called *name*, or ``None``."""
    return sig.functions.get(name) or sig.predicates.get(name) or sig.definitions.get(name)


def _sort_name(term: Any, sig: Any) -> str | None:
    """The sort of *term*, or ``None`` if it can't be inferred."""
    match term:
        case TermFormula():
            return _sort_name(term.term, sig)
        case TermAxisSelect():
            return _sort_name(term.base_term, sig)
        case AtomicFormula() | _CallTerm():
            name = term.pred_name if isinstance(term, AtomicFormula) else term.symbol
            if name in sig.predicates:
                return "Bool"
            target = _call_target(name, sig)
            out = target.output_sort if target is not None else None
            return out.name if out is not None else None
        case Constant() | Variable():
            return term.symbol.sort.name
        case StructuralVariable():
            sort = term.symbol.dimension.sort
            return sort.name if sort is not None else None
        case _NameTerm():
            sym = sig.constants.get(term.name) or sig.variables.get(term.name)
            return sym.sort.name if sym is not None else None
    return None


def _axis_names(term: Any, sig: Any) -> set[str]:
    """The structural axis names of *term*."""
    match term:
        case TermAxisSelect():
            return _axis_names(term.base_term, sig) - {term.axis}
        case AtomicFormula() | _CallTerm():
            if isinstance(term, AtomicFormula):
                name, axes = term.pred_name, term.structural_axes
            else:
                name, axes = term.symbol, term.output_axes
            arg_axes = set().union(*(_axis_names(a, sig) for a in term.args))
            target = _call_target(name, sig)
            if target is None:
                return arg_axes | set(axes or ())
            consumed = {d.name for d in target.input_dims}
            kept = {a for a in arg_axes if _axis_dimension_name(a, sig) not in consumed}
            return kept | (set(axes) if axes else {d.name for d in target.output_dims})
        case StructuralVariable():
            return {term.name}
        case Variable() | Constant() | _NameTerm():
            if term.axis_annotations:
                return set(term.axis_annotations)
            sym = term.symbol if isinstance(term, (Variable, Constant)) else (
                sig.variables.get(term.name) or sig.constants.get(term.name))
            return {d.name for d in sym.dims} if sym is not None else set()
    return set().union(*(_axis_names(c, sig) for c in _child_nodes(term)))


def _axis_dimension_name(axis: str, sig: Any) -> str:
    """The dimension of *axis* (a structural variable or alias); *axis* itself if unknown."""
    dim = sig.dimension_of(axis)
    return dim.name if dim is not None else axis


# Definition instantiation

def _validate_definition_call(sym_name: str, defn: Any, args: list[Any], sig: Any) -> None:
    if len(args) != len(defn.params):
        raise TypeError(
            f"Definition '{sym_name}' expects {len(defn.params)} argument(s), got {len(args)}."
        )

    for i, (arg, expected_sort) in enumerate(zip(args, defn.input_sorts, strict=False)):
        actual_sort = _sort_name(arg, sig)
        if actual_sort is None:
            raise TypeError(
                f"Definition '{sym_name}': cannot infer sort of argument {i} "
                f"to validate expected sort '{expected_sort.name}'."
            )
        if actual_sort != expected_sort.name:
            raise TypeError(
                f"Definition '{sym_name}': argument {i} has sort '{actual_sort}', "
                f"expected '{expected_sort.name}'."
            )

    if defn.input_dims:
        present_axis_names = set().union(*(_axis_names(a, sig) for a in args))
        present_dim_names = {_axis_dimension_name(ax, sig) for ax in present_axis_names}
        missing = [d.name for d in defn.input_dims if d.name not in present_dim_names]
        if missing:
            raise ValueError(
                f"Definition '{sym_name}': missing required input structural dim(s) {missing}. "
                f"Present axis names: {sorted(present_axis_names)} "
                f"(resolved to dimensions: {sorted(present_dim_names)})."
            )


def _validate_definition_output(sym_name: str, defn: Any, expanded: Any, sig: Any) -> None:
    if defn.output_sort is None:
        return
    is_formula = isinstance(expanded, Formula) and not isinstance(expanded, TermFormula)
    actual_sort = "Bool" if is_formula else _sort_name(expanded, sig)
    if actual_sort is None:
        raise TypeError(
            f"Definition '{sym_name}': cannot infer output sort to validate expected "
            f"'{defn.output_sort.name}'."
        )
    if actual_sort != defn.output_sort.name:
        raise TypeError(
            f"Definition '{sym_name}': output sort is '{actual_sort}', "
            f"expected '{defn.output_sort.name}'."
        )


def _is_individual(name: str, sig: Any) -> bool:
    if name in sig.structural_variables or name in sig.dimensions:
        return False
    return name in sig.variables or _base_name_of(name) in sig.variables


def _annotate_argument(arg: Any, axes: list[str], sig: Any) -> Any:
    """*arg* with its structural axes named *axes*, as the body's ``a[axes]`` requires.

    A name (``x`` or ``x[t]``) takes the annotation directly. A compound argument has
    each of its free axes renamed to the annotation over the same dimension; a
    dimension with no free axis, or with several, is an error.
    """
    if isinstance(arg, (_NameTerm, Variable, Constant, StructuralVariable)):
        arg.axis_annotations = list(axes)
        return arg
    free = _axis_names(arg, sig)
    mapping: dict[str, str] = {}
    for axis in axes:
        dim = _axis_dimension_name(axis, sig)
        over_dim = sorted(f for f in free if _axis_dimension_name(f, sig) == dim)
        if len(over_dim) != 1 or over_dim[0] in mapping:
            raise ValueError(
                f"Cannot name an axis of '{arg}' '{axis}': it has {len(over_dim)} free "
                f"axis/axes over dimension '{dim}' ({over_dim}), so the annotation is ambiguous."
            )
        mapping[over_dim[0]] = axis
    mapping = {old: new for old, new in mapping.items() if old != new}
    for new in set(mapping.values()):
        _resolve_dst_clash_with_struct_quantifiers(arg, new)
    _rename_structural_axes_inplace(arg, mapping)
    return arg


def _parameter_subst(sym_name: str, defn: Any, args: list[Any], body_ast: Any, sig: Any) -> dict[str, Any]:
    """Map each parameter to its argument, and each alias of a parameter in the body
    (``U1``, ``U'`` for ``U``) to the same alias of a variable argument (``x1``, ``x'``)."""
    subst: dict[str, Any] = dict(zip(defn.params, args, strict=True))
    declared = _declared_names(sig)
    for name in _names_in(body_ast):
        base = _base_name_of(name)
        if name in subst or base not in defn.params or name in declared:
            continue
        arg = subst[base]
        if not isinstance(arg, _NameTerm):
            raise TypeError(
                f"Definition '{sym_name}': its body uses '{name}', an alias of parameter "
                f"'{base}', but the argument '{arg}' is not a variable and has no alias."
            )
        subst[name] = _NameTerm(arg.name + name[len(base):])
    return subst


def _body_is_term(output_sort: Any) -> bool:
    """Whether a definition with *output_sort* has a term body (a sort other than Bool)."""
    return output_sort is not None and output_sort.name != "Bool"


def _instantiate(sym_name: str, defn: Any, args: list[Any], axes: list[str] | None, sig: Any) -> Any:
    """The body of *defn* with *args* substituted for its parameters."""
    from sltn.parse.pipeline import parse_raw
    _validate_definition_call(sym_name, defn, args, sig)
    body_ast = parse_raw(defn.body, sig, "term" if _body_is_term(defn.output_sort) else "any")
    subst = _parameter_subst(sym_name, defn, args, body_ast, sig)
    avoid = frozenset(n for a in args for n in _names_in(a) if _is_individual(n, sig))
    expanded = _substitute(body_ast, subst, sig=sig, avoid=avoid)
    if axes is not None:
        _apply_call_axes(expanded, list(axes), sym_name)
    return expanded


def _expand_definitions(node: Any, sig: Any, _active: tuple[str, ...] = ()) -> Any:
    """Recursively expand the definitions of *sig* (syntactic abbreviations) in a formula/term AST.

    - **Formula level**: an :class:`~sltn.fol.formula.AtomicFormula` whose predicate
      name is a definition is replaced by the instantiated body.
    - **Term level**: a :class:`~sltn.fol.term._CallTerm` whose function name is a
      definition is replaced by the instantiated body.

    Expansion is recursive so definitions may reference other definitions.
    *_active* holds the definitions being expanded, to report a cycle (possible
    after a definition is redeclared) instead of recursing forever.
    """
    definitions = sig.definitions

    def expand(n: Any) -> Any:
        return _expand_definitions(n, sig, _active)

    def expand_body(name: str, body: Any) -> Any:
        if name in _active:
            cycle = " -> ".join((*_active[_active.index(name):], name))
            raise ValueError(f"Definitions are recursive: {cycle}. A definition cannot refer to itself.")
        return _expand_definitions(body, sig, (*_active, name))

    match node:
        case _NameTerm() | Variable() | Constant() | StructuralVariable():
            return node

        case TermAxisSelect():
            node.base_term = expand(node.base_term)
            return node

        case _CallTerm():
            node.args = [expand(a) for a in node.args]
            sym_name = node.symbol
            if sym_name in definitions:
                defn = definitions[sym_name]
                expanded = expand_body(sym_name, _instantiate(sym_name, defn, node.args, node.output_axes, sig))
                _validate_definition_output(sym_name, defn, expanded, sig)
                return expanded
            return node

        case AtomicFormula():
            new_args = [expand(a) for a in node.args]
            sym_name = node.symbol if isinstance(node.symbol, str) else node.symbol.name
            if sym_name in definitions:
                defn = definitions[sym_name]
                expanded = _instantiate(sym_name, defn, new_args, node.structural_axes, sig)
                if isinstance(expanded, Term):
                    expanded = TermFormula(expanded)
                _validate_definition_output(sym_name, defn, expanded, sig)
                return expand_body(sym_name, expanded)
            if new_args != list(node.args):
                node = AtomicFormula(node.symbol, *new_args, structural_axes=node.structural_axes)
            return node

        case TermFormula():
            node.term = expand(node.term)
            return node

        case FormulaAxisSelect():
            node.base_formula = expand(node.base_formula)
            return node

        case And() | Or() | Implies() | Equivalent():
            node.left  = expand(node.left)
            node.right = expand(node.right)
            return node

        case Not():
            node.operand = expand(node.operand)
            return node

        case Forall() | Exists():
            node.formula = expand(node.formula)
            if node.guard is not None:
                node.guard = expand(node.guard)
            return node

        case KB():
            node.clauses = [expand(c) for c in node.clauses]
            return node

        case _:
            return node

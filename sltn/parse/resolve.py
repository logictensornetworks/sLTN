"""
sltn.parse.resolve — Name resolution: the raw AST of the parser becomes a resolved one.

:func:`resolve_names` returns a new tree in which every name refers to its symbol in the
signature. It checks what can be checked from a single node while doing so: axis
annotations, output annotations and the arguments of structural relations.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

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
from sltn.parse.checks import sort_name
from sltn.signature.symbols import (
    ConstantSymbol,
    StructuralVariableSymbol,
    VariableSymbol,
)

if TYPE_CHECKING:
    from sltn.signature.signature import Signature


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


def unsorted_structural_variable_error(sym, action: str) -> TypeError:
    dim = sym.dimension.name
    return TypeError(
        f"Structural variable '{sym.name}' cannot be {action}: its dimension '{dim}' "
        f"has no sort. Declare it with sig.dimension('{dim}', sort=...)."
    )


def misused_name_error(name: str, sig: Signature, annotations: list[str] = ()) -> TypeError | None:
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
        return TypeError(f"'{name}' is a structural relation; apply it to structural variables, e.g. '{name}(t, t1)'.")
    if name in sig.sorts:
        return TypeError(f"'{name}' is a sort, not a term; quantify over a variable of sort '{name}'.")
    return None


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
                raise unsorted_structural_variable_error(sym, "used as a term")
            return StructuralVariable(sym, annotations)
        case VariableSymbol() | ConstantSymbol():
            _check_annotation_dimensions(name, sym.dims, annotations, sig)
            return (Variable if isinstance(sym, VariableSymbol) else Constant)(sym, annotations)
    misused = misused_name_error(name, sig, annotations)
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


def resolve_names(node: Formula | Term, sig: Signature) -> Formula | Term:
    """The resolved copy of the raw AST *node*: every name refers to its symbol in *sig*.

    An application of a function in formula position, or of a predicate in term
    position, can only come from an AST built without the signature's vocabulary;
    it is converted like the parser does.
    """
    def r(n: Any) -> Any:
        return resolve_names(n, sig)

    match node:
        case _NameTerm():
            return _resolve_name(node, sig)

        case _CallTerm() if node.symbol in sig.functions:
            fn = sig.functions[node.symbol]
            _check_output_annotation(fn, node.output_axes, sig)
            return FunctionApplication(fn, [r(a) for a in node.args], output_axes=node.output_axes)

        case _CallTerm() if node.symbol in sig.predicates or node.symbol in sig.structural_relations:
            return r(FormulaTerm(_CallFormula(node.symbol, node.args, node.output_axes)))

        case _CallTerm():
            raise NameError(
                f"Function '{node.symbol}' is not declared in signature '{sig.name}'. "
                f"Available functions: {list(sig.functions)}."
            )

        case _CallFormula() if node.symbol == "=":
            left, right = map(r, node.args)
            sorts = [sort_name(left), sort_name(right)]
            if None in sorts or sorts[0] != sorts[1]:
                raise TypeError(
                    f"'{left} = {right}' compares terms of sorts {sorts}; the equality takes "
                    f"two terms of the same sort."
                )
            return AtomicFormula(sig.equality_predicate(sorts[0]), left, right)

        case _CallFormula() if node.symbol in sig.predicates:
            pred = sig.predicates[node.symbol]
            _check_output_annotation(pred, node.output_axes, sig)
            return AtomicFormula(pred, *map(r, node.args), structural_axes=node.output_axes)

        case _CallFormula() if node.symbol in sig.structural_relations:
            rel = sig.structural_relations[node.symbol]
            return StructuralRelation(rel, *_relation_argument_names(rel, node.args, sig))

        case _CallFormula() if node.symbol in sig.functions:
            return r(TermFormula(_CallTerm(node.symbol, node.args, node.output_axes)))

        case _CallFormula():
            raise NameError(
                f"Predicate or structural relation '{node.symbol}' is not declared in "
                f"signature '{sig.name}'. Available predicates: {list(sig.predicates)}, "
                f"structural relations: {list(sig.structural_relations)}."
            )

        case TermFormula():
            return as_formula(r(node.term))

        case FormulaTerm():
            return as_term(r(node.formula))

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
            return node._rebuild(node._var_groups, r(node.formula), guard=guard)

        case KB():
            return KB([r(c) for c in node.clauses], validate=False)

    return node   # already resolved

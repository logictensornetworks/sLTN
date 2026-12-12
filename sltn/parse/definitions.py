"""
sltn.parse.definitions — Expansion of definitions, the first pass of the parse pipeline.

A :class:`~sltn.signature.Definition` is a named macro declared via
:meth:`Signature.define`. Its body is closed: its free names are the names of its head,
the parameters and their axes (``D(x[t])[d]``). :func:`expand_definitions` replaces each
call with the body, by capture-avoiding substitution:

- each parameter becomes its argument, each head axis the name the call gives it, and
  an alias of a parameter (``x1`` for ``x``) the same alias of the argument (``y1``);
- a name local to the body, bound or consumed by a symbol, keeps its name unless the
  call brings it, and is then primed (``t'``).

Each instance is checked as it is built, so that an error names the call it comes from.
"""
from __future__ import annotations

import copy
import warnings
from typing import Any

from sltn.fol.formula import (
    FormulaAxisSelect,
    FormulaTerm,
    TermFormula,
    _BoundFormula,
    _CallFormula,
    as_formula,
    as_term,
)
from sltn.fol.term import (
    TermAxisSelect,
    _CallTerm,
    _NameTerm,
)
from sltn.fol.walk import (
    _all_names,
    _bound_names,
    _free_names,
    _map_children,
    _names_in,
    _walk_ast,
)
from sltn.parse.checks import (
    annotate_free_structural_variables,
    check_arguments,
    sort_name,
    validate_quantifiers,
)
from sltn.parse.parser import parse_raw
from sltn.parse.resolve import _dimension_name_error, misused_name_error, resolve_names
from sltn.parse.tokenizer import alias_of, base_name_of

# Renaming and substitution in raw trees

def _fresh_name(base: str, used: set[str]) -> str:
    """A primed alias of *base* (``t'``, ``t''``) not in *used*: it has the dimension or
    sort of *base*."""
    cand = base + "'"
    while cand in used:
        cand += "'"
    return cand


def _rewrite(node: Any, env: dict[str, str], params: dict[str, tuple[Any, list[str]]],
             choose: Any) -> Any:
    """A copy of the raw tree *node* with its free names renamed by *env* and each
    parameter in *params* replaced by its argument.

    A quantifier binds the new names ``choose(quantifier)``, which map its variables in
    its scope. An annotation on a parameter names the axes of its argument: the axes that
    the argument gave to the head (*read*) are renamed to it.
    """
    def rw(n: Any, e: dict[str, str] = env) -> Any:
        return _rewrite(n, e, params, choose)

    def name(a: str) -> str:
        return env.get(a, a)

    match node:
        case _NameTerm() if node.name in params:
            arg, read = params[node.name]
            if not node.axis_annotations:
                return copy.deepcopy(arg)
            return _rename_free(arg, dict(zip(read, map(name, node.axis_annotations), strict=True)))
        case _NameTerm():
            return _NameTerm(name(node.name), [name(a) for a in node.axis_annotations])
        case _CallTerm() | _CallFormula():
            outputs = [name(a) for a in node.output_axes] if node.output_axes is not None else None
            return type(node)(node.symbol, [rw(a) for a in node.args], output_axes=outputs)
        case TermAxisSelect():
            return TermAxisSelect(rw(node.base_term), node.index, name(node.axis))
        case FormulaAxisSelect():
            return FormulaAxisSelect(rw(node.base_formula), axis=name(node.axis), index=node.index)
        case _BoundFormula():
            new = choose(node)
            inner = {**env, **new}
            guard = rw(node.guard, inner) if node.guard is not None else None
            return node._rebuild([[new[v] for v in g] for g in node._var_groups],
                                 rw(node.formula, inner), guard=guard)
        case _:   # connectives, conversions and KBs carry no names of their own
            return _map_children(node, rw)


def _rename_free(node: Any, mapping: dict[str, str]) -> Any:
    """A copy of *node* with its free names renamed by *mapping*. A quantifier of *node*
    that binds a new name is renamed apart, so that it captures nothing."""
    targets = set(mapping.values())
    used = _all_names(node) | targets

    def choose(q: Any) -> dict[str, str]:
        new = {}
        for v in q.var_names:
            new[v] = _fresh_name(v, used) if v in targets else v
            used.add(new[v])
        return new

    return _rewrite(node, mapping, {}, choose)


# Sorts and axes of raw subtrees, read from a resolved copy

def _sort_of(raw: Any, sig: Any) -> str | None:
    """The sort of the expanded raw subtree *raw*, from the symbols of a resolved copy."""
    return sort_name(resolve_names(raw, sig))


def _axes_of(raw: Any, sig: Any) -> dict[str, str]:
    """The free structural axes of the expanded raw subtree *raw*, mapped to the names of
    their dimensions, from a resolved copy."""
    return {name: dim.name if dim is not None else _dimension_name(name, sig)
            for name, dim in resolve_names(raw, sig)._axis_dimensions().items()}


def _dimension_name(axis: str, sig: Any) -> str:
    """The dimension of the structural variable (or alias) *axis*; *axis* itself if unknown."""
    dim = sig.dimension_of(axis)
    return dim.name if dim is not None else axis


# The head of a definition, checked at its declaration

def parse_head(name: str, params: list[str], outputs: list[str] | None, sig: Any
               ) -> tuple[list[str], list[list[str]], list[str]]:
    """The names of the parameters of a definition, their axes, and its output axes,
    from its head (``["x[t]", "y"]`` and ``["d"]``).

    A parameter is a name with an optional annotation. Its axes, and the output axes,
    are structural variables (or aliases); the axes of one parameter are distinct, and
    the output axes are distinct and disjoint from the axes of the parameters.
    """
    names: list[str] = []
    axes: list[list[str]] = []
    for param in params:
        try:
            parsed = parse_raw(param, sig, "term")
        except (ValueError, TypeError, NameError):
            parsed = None
        match parsed:
            case _NameTerm():
                node = parsed
            case _:
                raise ValueError(
                    f"Definition '{name}': parameter '{param}' must be a name, optionally "
                    f"with its axes, as 'x' or 'x[t]'."
                )
        if len(set(node.axis_annotations)) != len(node.axis_annotations):
            raise ValueError(f"Definition '{name}': parameter '{param}' names an axis twice.")
        if sig.dimension_of(node.name) is not None:
            raise ValueError(
                f"Definition '{name}': the parameter '{node.name}' is a structural variable. "
                f"Name the axes of a parameter in the head, as 'x[{node.name}]'."
            )
        names.append(node.name)
        axes.append(list(node.axis_annotations))
    outputs = list(outputs or [])
    inputs = [a for param_axes in axes for a in param_axes]
    for v in dict.fromkeys(inputs + outputs):
        if sig.is_dimension_name(v):
            raise _dimension_name_error(v)
        if sig.dimension_of(v) is None:
            raise ValueError(
                f"Definition '{name}': '{v}' is not a structural variable. The axes in the "
                f"head of a definition are named by structural variables (or their aliases), "
                f"which give their dimensions."
            )
    if len(set(outputs)) != len(outputs) or set(inputs) & set(outputs):
        raise ValueError(
            f"Definition '{name}' declares the output axes {outputs}: they must be distinct, "
            f"and distinct from the axes of the parameters {sorted(set(inputs))}."
        )
    return names, axes, outputs


def _parameter_of(name: str, defn: Any, sig: Any) -> tuple[str, str] | None:
    """The parameter of *defn* that *name* refers to, with the alias suffix: the parameter
    itself (``("x1", "")`` when ``x1`` is a parameter), or the one it is an alias of
    (``("x", "1")``); ``None`` otherwise. A parameter is never an alias of another one,
    and a structural name (``a1`` over a dimension) never an alias of a parameter."""
    if name in defn.params:
        return name, ""
    if sig.dimension_of(name) is not None or sig.is_dimension_name(name):
        return None
    return alias_of(name, defn.params)


def check_definition(defn: Any, body: Any, sig: Any) -> None:
    """Check the raw *body* of *defn* when the definition is declared.

    - The body calls only declared symbols and earlier definitions, never *defn* itself:
      definitions are expanded when formulas are parsed, so a recursive one would never
      terminate.
    - Every other name is a parameter, an alias of one (``x1``, ``x'`` for ``x``, even
      when ``x`` is also a declared variable), or a declared symbol; a name that is both
      a declared symbol and an alias of a parameter is ambiguous.
    - The body is closed: its free variables are parameters, and an alias of a parameter
      is bound in it. (A free structural variable that is not in the head must be
      consumed by a symbol of the body; this is checked at each call, when the axes of
      the arguments are known.)
    - Every output axis occurs free in the body, and no quantifier binds a parameter.
    - A parameter (or an alias of one) annotated in the body has its axes in the head,
      and each annotation names an axis over the dimension of the head axis in the same
      position.

    A parameter that does not occur in the body, even through an alias, raises a warning.
    """
    _check_names(defn, body, sig)
    _check_closed(defn, body, sig)
    _walk_ast(body, lambda n: _check_annotation(defn, n, sig))
    used = {(_parameter_of(n, defn, sig) or (n,))[0] for n in _names_in(body)}
    unused = [p for p in defn.params if p not in used]
    if unused:
        warnings.warn(
            f"Definition '{defn.name}': parameter(s) {unused} do not occur in the body '{body}'.",
            stacklevel=3,
        )


def _check_names(defn: Any, body: Any, sig: Any) -> None:
    """The body calls declared symbols and earlier definitions, never *defn* itself; every
    other name is a parameter, an alias of one that is not also a declared symbol, or a
    declared symbol."""
    called: set[str] = set()

    def on_call(n: Any) -> None:
        if isinstance(n, (_CallTerm, _CallFormula)):
            called.add(n.symbol)

    _walk_ast(body, on_call)
    if defn.name in called:
        raise ValueError(
            f"Definition '{defn.name}' is recursive: its body uses '{defn.name}'. Definitions "
            f"are expanded when formulas are parsed, so they cannot refer to themselves."
        )
    for n in sorted(called - set(sig.definitions) - {"="}):   # '=' is built in, resolved per sort
        _check_declared(defn, n, sig)
    for n in sorted(_names_in(body) - set(defn.params)):
        misused = misused_name_error(n, sig) if n in sig.predicates else None
        if misused is not None:
            raise misused
        alias = _parameter_of(n, defn, sig)
        if alias is None:
            _check_declared(defn, n, sig)
        elif _declared_in_own_right(n, sig):
            raise ValueError(
                f"Definition '{defn.name}': '{n}' in its body is both a declared symbol and an "
                f"alias of the parameter '{alias[0]}'. Rename the parameter."
            )


def _check_closed(defn: Any, body: Any, sig: Any) -> None:
    """The body is closed: its free variables are parameters, aliases of parameters are
    bound, its output axes are free, and no quantifier binds a parameter."""
    free = _free_names(body) - set(defn.params)
    for n in sorted(free):
        alias = _parameter_of(n, defn, sig)
        if alias is not None:
            raise ValueError(
                f"Definition '{defn.name}': '{n}', an alias of the parameter '{alias[0]}', "
                f"occurs free in its body '{defn.body}'. Bind it in the body ('exists {n}: "
                f"...'), or make it a parameter of its own."
            )
    loose = sorted(n for n in free if _is_individual(n, sig))
    if loose:
        raise ValueError(
            f"Definition '{defn.name}': the variable(s) {loose} occur free in its body "
            f"'{defn.body}' but are not parameters of its head '{defn.head()}'. Add them "
            f"to the parameters, or bind them in the body."
        )
    missing = [v for v in defn.output_axes if v not in free]
    if missing:
        raise ValueError(
            f"Definition '{defn.name}': the output axis/axes {missing} do not occur free "
            f"in its body '{defn.body}'."
        )
    rebound = sorted(set(defn.params) & _bound_names(body))
    if rebound:
        raise ValueError(
            f"Definition '{defn.name}': its body binds the parameter(s) {rebound}. "
            f"Rename the quantified variable."
        )


def _check_declared(defn: Any, name: str, sig: Any) -> None:
    if name in sig.definitions:
        return
    try:
        sig.get(name)
    except KeyError:
        if sig.alias(name) is None:
            raise NameError(
                f"Definition '{defn.name}': its body uses '{name}', which is not declared. "
                f"Declare it (or define it) before '{defn.name}'."
            ) from None


def _declared_in_own_right(name: str, sig: Any) -> bool:
    """Whether *name* is a declared symbol, not an alias of a variable."""
    try:
        sig.get(name)
    except KeyError:
        return False
    return sig.alias_base(name) is None


def _check_annotation(defn: Any, n: Any, sig: Any) -> None:
    """Check an annotated parameter, or alias of one, *n* of the body against the head."""
    if not (isinstance(n, _NameTerm) and n.axis_annotations):
        return
    param = _parameter_of(n.name, defn, sig)
    if param is None:
        return
    param = param[0]
    axes = defn.param_axes[defn.params.index(param)]
    if not axes:
        raise ValueError(
            f"Definition '{defn.name}': the body writes '{n}', so the head declares the axes "
            f"of '{param}', as '{param}[{', '.join(n.axis_annotations)}]', and a call names them."
        )
    if len(n.axis_annotations) != len(axes) or any(
            _dimension_name(a, sig) != _dimension_name(h, sig)
            for a, h in zip(n.axis_annotations, axes, strict=False)):
        raise ValueError(
            f"Definition '{defn.name}': the body writes '{n}', but the head gives '{param}' "
            f"the axes [{', '.join(axes)}]. Annotate it with as many axes, over the same "
            f"dimensions, in the same order."
        )


# A call of a definition

def _is_individual(name: str, sig: Any) -> bool:
    if sig.dimension_of(name) is not None or sig.is_dimension_name(name):
        return False
    return name in sig.variables or base_name_of(name) in sig.variables


def _validate_definition_call(sym_name: str, defn: Any, args: list[Any], sig: Any) -> None:
    if len(args) != len(defn.params):
        raise TypeError(
            f"Definition '{sym_name}' expects {len(defn.params)} argument(s), got {len(args)}."
        )
    for i, (arg, expected_sort) in enumerate(zip(args, defn.input_sorts, strict=False)):
        actual_sort = _sort_of(arg, sig)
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


def _check_output_sort(sym_name: str, defn: Any, actual_sort: str | None) -> None:
    """Raise unless the instance of *defn* has the declared output sort, if any."""
    if defn.output_sort is None:
        return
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


def _axes_read(sym_name: str, defn: Any, args: list[Any], sig: Any) -> list[list[str]]:
    """For each argument, the names it gives to the axes of its parameter.

    A name argument gives them in its annotation, one per axis. A compound argument
    gives, for each axis, its one free axis over the same dimension, read from a
    resolved copy: ``Embed(x[s])[d]`` gives ``s`` and ``d`` to the axes ``[s, d]``.
    """
    read: list[list[str]] = []
    for param, axes, arg in zip(defn.params, defn.param_axes, args, strict=True):
        head = f"{param}[{', '.join(axes)}]"
        if not axes:
            read.append([])
        elif isinstance(arg, _NameTerm):
            if len(arg.axis_annotations) != len(axes):
                raise ValueError(
                    f"'{sym_name}': '{arg}' names {len(arg.axis_annotations)} axis/axes, but the "
                    f"parameter '{head}' has {len(axes)}: name each axis, as "
                    f"'{arg.name}[{', '.join(axes)}]'."
                )
            read.append(list(arg.axis_annotations))
        else:
            free = _axes_of(arg, sig)
            names = []
            for axis in axes:
                dim = _dimension_name(axis, sig)
                over = sorted(n for n, d in free.items() if d == dim)
                if len(over) != 1:
                    raise ValueError(
                        f"'{sym_name}': the parameter '{head}' takes the axis of '{arg}' over "
                        f"dimension '{dim}', but '{arg}' has {len(over)} free axis/axes over "
                        f"it ({over})."
                    )
                names.append(over[0])
            if len(set(names)) != len(names):
                raise ValueError(
                    f"'{sym_name}': the parameter '{head}' has {len(axes)} axes, but '{arg}' "
                    f"gives them the names {names}, which are not distinct."
                )
            read.append(names)
    return read


def _axis_names(sym_name: str, defn: Any, read: list[list[str]], output_axes: list[str] | None
                ) -> dict[str, str]:
    """The name that the call gives to each head axis: ``D(y[t5])[d2]`` against the head
    ``D(x[t])[d]`` gives ``{t: t5, d: d2}``."""
    names: dict[str, str] = {}

    def bind(axis: str, name: str) -> None:
        if names.get(axis, name) != name:
            raise ValueError(
                f"Definition '{sym_name}': its head uses the axis '{axis}' for several "
                f"arguments, which name it both '{names[axis]}' and '{name}'."
            )
        names[axis] = name

    for axes, given in zip(defn.param_axes, read, strict=True):
        for axis, name in zip(axes, given, strict=True):
            bind(axis, name)
    outputs = defn.output_axes
    if len(output_axes or []) != len(outputs):
        raise ValueError(
            f"'{sym_name}(...)' has the output axis/axes {outputs}: name them, as for a "
            f"symbol with output dimensions, '{sym_name}(...)[{', '.join(outputs)}]'."
            if outputs else
            f"'{sym_name}(...)[{', '.join(output_axes or [])}]': '{sym_name}' has no output "
            f"axes, so it takes no annotation."
        )
    for axis, name in zip(outputs, output_axes or [], strict=True):
        bind(axis, name)
    return names


def _parameter_aliases(sym_name: str, defn: Any, body: Any, args: list[Any], sig: Any
                       ) -> dict[str, str]:
    """The aliases of parameters written in *body*, each mapped to the same alias of the
    argument: ``x1`` with the argument ``y`` of ``x`` gives ``y1``. The argument must be
    a variable, since only a variable has aliases."""
    found: dict[str, str] = {}
    for n in sorted(_all_names(body)):
        alias = _parameter_of(n, defn, sig)
        if alias is None or not alias[1]:   # not an alias, or a parameter itself
            continue
        arg = args[defn.params.index(alias[0])]
        if not (isinstance(arg, _NameTerm) and _is_individual(arg.name, sig)):
            raise ValueError(
                f"'{sym_name}': its body uses '{n}', an alias of the parameter '{alias[0]}', so "
                f"the argument of '{alias[0]}' must be a variable, which has aliases, not '{arg}'."
            )
        found[n] = arg.name + alias[1]
    return found


def _annotate_bare_parameters(body: Any, defn: Any, sig: Any) -> None:
    """Annotate, in place, each bare parameter of *body* that has axes in the head, or alias
    of one, with those axes: ``x`` stands for ``x[t]`` with the head ``D(x[t])``."""
    def on_node(n: Any) -> None:
        if isinstance(n, _NameTerm) and not n.axis_annotations:
            param = _parameter_of(n.name, defn, sig)
            if param is not None:
                n.axis_annotations = list(defn.param_axes[defn.params.index(param[0])])

    _walk_ast(body, on_node)


def _instantiate(call: Any, defn: Any, sig: Any) -> tuple[Any, frozenset[str], dict[str, str]]:
    """The body of *defn* instantiated for *call*, with the names that the call brings and
    the local names of the body that were renamed (new name to name in the body)."""
    sym_name, args = call.symbol, call.args
    _validate_definition_call(sym_name, defn, args, sig)
    body = parse_raw(defn.body, sig, "any")
    _annotate_bare_parameters(body, defn, sig)
    read = _axes_read(sym_name, defn, args, sig)
    axis_names = _axis_names(sym_name, defn, read, call.output_axes)
    aliases = _parameter_aliases(sym_name, defn, body, args, sig)
    body_names = _all_names(body)
    from_call = set(axis_names.values()).union(*map(_free_names, args))
    used = body_names | from_call | set().union(*map(_all_names, args))

    def local(n: str) -> str:
        """The new name of a name local to the body: its own name, or for an alias of a
        parameter the same alias of the argument, unless the call brings that name or the
        body uses it otherwise; it is then primed, so that it captures nothing."""
        new = aliases.get(n, n)
        if new in from_call or (new != n and new in body_names):
            new = _fresh_name(new, used)
        used.add(new)
        return new

    # a free structural name of the body that is not in the head is local too: an axis
    # that a symbol of the body consumes
    heads = {a for axes in defn.param_axes for a in axes} | set(defn.output_axes)
    consumed = sorted(n for n in _free_names(body) - set(defn.params) - heads
                      if sig.dimension_of(n) is not None)
    renamed = {n: local(n) for n in consumed}
    params = {p: (arg, r) for p, arg, r in zip(defn.params, args, read, strict=True)}
    instance = _rewrite(body, axis_names | renamed, params,
                        lambda q: {v: local(v) for v in q.var_names})
    return instance, frozenset(from_call), {new: n for n, new in renamed.items()}


def _check_instance(call: Any, defn: Any, instance: Any, from_call: frozenset[str],
                    origin: dict[str, str], sig: Any) -> None:
    """Check a resolved copy of *instance*, the expansion of *call*, as the pipeline would,
    so that an error is reported with the call it comes from. Then check that the
    instance leaves free only axes named by the call, and has the declared output sort.

    *origin* maps a renamed local name of the instance to its name in the body.
    """
    context = f"In '{call}', which expands to '{instance}'"
    try:
        node = resolve_names(copy.deepcopy(instance), sig)
        check_arguments(node)
        annotate_free_structural_variables(node, sig)
        validate_quantifiers(node, sig)
    except (ValueError, TypeError, NameError) as e:
        raise type(e)(f"{context}: {e}") from e
    leaked = sorted(origin.get(a, a) for a in node._free_structural_variables - from_call)
    if leaked:
        raise ValueError(
            f"{context}: the body of '{defn.name}' leaves the axis/axes {leaked} free, but "
            f"its head '{defn.head()}' does not name them. Add them to the axes of a "
            f"parameter ('x[t]') or to output_axes, or bind them in the body."
        )
    _check_output_sort(call.symbol, defn, sort_name(as_term(node)))


def expand_definitions(node: Any, sig: Any, _active: tuple[str, ...] = ()) -> Any:
    """Recursively expand the definitions of *sig* (syntactic abbreviations) in a formula/term AST.

    A call of a definition, :class:`~sltn.fol.formula._CallFormula` in formula position
    or :class:`~sltn.fol.term._CallTerm` in term position, is replaced by the
    instantiated body, converted to the kind of the position. Each instance is checked
    as it is built (:func:`_check_instance`), so that an error names the innermost call
    it comes from.

    Expansion is recursive so definitions may reference other definitions.
    *_active* holds the definitions being expanded, to report a cycle (possible
    after a definition is redeclared) instead of recursing forever.
    """
    def expand(n: Any) -> Any:
        return expand_definitions(n, sig, _active)

    def expand_body(name: str, body: Any) -> Any:
        if name in _active:
            cycle = " -> ".join((*_active[_active.index(name):], name))
            raise ValueError(f"Definitions are recursive: {cycle}. A definition cannot refer to itself.")
        return expand_definitions(body, sig, (*_active, name))

    node = _map_children(node, expand)   # the arguments of a call first
    match node:
        case _CallTerm() | _CallFormula() if node.symbol in sig.definitions:
            defn = sig.definitions[node.symbol]
            # The expansion takes the kind of the position the definition is called in.
            position = as_term if isinstance(node, _CallTerm) else as_formula
            instance, from_call, origin = _instantiate(node, defn, sig)
            instance = expand_body(node.symbol, instance)
            _check_instance(node, defn, instance, from_call, origin, sig)
            return position(instance)
        case TermFormula():   # an expanded term may be a converted formula: unwrap it
            return as_formula(node.term)
        case FormulaTerm():
            return as_term(node.formula)
        case _:
            return node

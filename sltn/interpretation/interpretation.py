"""
sltn.interpretation — Interpretation context for evaluating formulas.

An :class:`Interpretation` is the authoritative source of all symbol→value
bindings for a :class:`~sltn.signature.Signature`.  It also bundles logic
operators and provides ``interp(formula)`` (:meth:`Interpretation.forward`)
to numerically evaluate any formula or term.
"""
from __future__ import annotations

__all__ = [
    "Interpretation",
]

import copy
import re
from typing import Any

import torch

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
)
from sltn.fol.term import (
    Constant,
    FunctionApplication,
    StructuralVariable,
    Term,
    TermAxisSelect,
    Variable,
    _NameTerm,
)
from sltn.fol.walk import _child_nodes
from sltn.interpretation.apply import (
    apply_connective,
    apply_quantifier,
    apply_sat_agg,
)
from sltn.interpretation.core.tensor import Tensor
from sltn.interpretation.core.type import Bool
from sltn.interpretation.grounding import (
    _apply_axis_renames,
    _ground_constant,
    _ground_structural_relation,
    _resolve_sort_type,
    _SymbolProxy,
    _variable_denotation,
)
from sltn.interpretation.logic import Logic
from sltn.interpretation.operators.aggregator import AggregMax
from sltn.parse.resolve import unsorted_structural_variable_error
from sltn.signature import FunctionSymbol, PredicateSymbol, Signature, Symbol

# Whether a guard keeps any instance along an axis, for nested quantifiers.
_ANY = AggregMax()


def _aggregate(quantifier: str, formula: Tensor, axes_ops: list[tuple[str, Any]], guard: Tensor | None) -> Tensor:
    """Aggregate *formula* over each axis of *axes_ops* with its operator.

    With one operator for all the axes, they are aggregated together. Otherwise the
    quantifier is evaluated as nested quantifiers, the last axis innermost: the guard
    weighs the innermost aggregation, and an outer instance is left out when the guard
    leaves out all its inner instances.
    """
    axes = [axis for axis, _ in axes_ops]
    first = axes_ops[0][1] if axes_ops else None
    if all(op is first for _, op in axes_ops):
        return apply_quantifier(first, formula, axes, mask=guard, quantifier=quantifier)
    for axis, op in reversed(axes_ops):
        formula = apply_quantifier(op, formula, [axis], mask=guard, quantifier=quantifier)
        if guard is not None:
            guard = apply_quantifier(_ANY, guard, [axis], quantifier="exists")
    return formula


def _count(node: Any, formula: Tensor, axes_ops: list[tuple[str, Any]], guard: Tensor | None) -> Tensor:
    """Evaluate the counting quantifier *node* over the axes of *axes_ops*, all counted
    jointly with one counting semantics: ``∃=2 x, y`` counts the pairs ``(x, y)``."""
    if not axes_ops:
        return formula
    semantics = axes_ops[0][1]
    # A counting semantics has no settings: two instances of the same class are the same semantics.
    if any(type(op) is not type(semantics) for _, op in axes_ops):
        raise ValueError(
            f"The variables of {node!r} are counted jointly, but have different counting "
            f"semantics: {[op for _, op in axes_ops]}. Set one for all of them."
        )
    method = getattr(semantics, node.relation)
    k = node.k

    def count(xs: torch.Tensor, dim: Any = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        return method(xs, k, dim=dim, mask=mask)

    # With no instance the count is 0: "at least 0", "at most k" and "exactly 0" hold.
    holds_for_none = node.relation == "at_most" or k == 0
    return apply_quantifier(count, formula, [axis for axis, _ in axes_ops], mask=guard,
                            neutral=1.0 if holds_for_none else 0.0)


# An identifier of the repr of a node, with the primes of an alias (t', t'').
_NAME_TOKEN = re.compile(r"[^\W\d]\w*'*")

# Axis names of variables fixed by enclosing diagonal quantifiers: inside 'forall (x, y)',
# x and y share the axis '(x,y)'. A variable that is not in the assignment keeps its own axis.
Assignment = dict[str, str]

# Nodes that apply connectives: a guard evaluates them with the exact operators.
_CONNECTIVE_NODES = (Not, And, Or, Implies, Equivalent, _BoundFormula, KB)


def _depends_on_guard(node: Any) -> bool:
    """Whether *node* contains a connective, so its value differs inside a guard.

    Atoms and terms without one, such as the networks, have the same value in a
    guard and in a body, and are evaluated once for both. Remembered on the node.
    """
    known = node.__dict__.get("_depends_on_guard")
    if known is None:
        known = isinstance(node, _CONNECTIVE_NODES) or any(map(_depends_on_guard, _child_nodes(node)))
        node.__dict__["_depends_on_guard"] = known
    return known


_REG_PREFIX = "g_"
_REG_PATH = "_grounded." + _REG_PREFIX


def _reg_key(name: str) -> str:
    return _REG_PREFIX + name.replace(".", "·")


def _sym_name(reg: str) -> str:
    return reg[len(_REG_PREFIX):].replace("·", ".")


def _symbol_param_name(qualified: str) -> str:
    """'_grounded.g_P.0.weight' -> 'P.0.weight'."""
    if not qualified.startswith(_REG_PATH):
        return qualified
    reg, _, rest = qualified[len("_grounded."):].partition(".")
    return f"{_sym_name(reg)}.{rest}" if rest else _sym_name(reg)


# Interpretation

_VALIDATION_MODES = ("groundings", "all", "off")
# Nodes whose value comes from a grounding rather than from a logical operator.
_GROUNDING_NODES = (Variable, StructuralVariable, Constant, FunctionApplication,
                    AtomicFormula, StructuralRelation)


class Interpretation(torch.nn.Module):
    """
    A logical interpretation of a Signature.

    Binds concrete values to symbols (constants, variables, functions,
    predicates) and holds a fuzzy logic operator bundle.

    An Interpretation is an ``nn.Module``: ``nn.Module`` / ``nn.Parameter``
    groundings are registered as submodules / parameters and data tensors as
    non-persistent buffers, so ``parameters()``, ``state_dict()`` (models only),
    ``train()`` / ``eval()`` and ``.to()`` cover everything.

    Networks used inside a plain callable (lambda, function) are not registered:
    trainable groundings must be ``nn.Module`` or ``nn.Parameter``.

    Parameters
    ----------
    signature : Signature
        The vocabulary this interpretation is for.
    overrides : dict, optional
        Initial groundings: ``{name_or_symbol: value}``.  Keys can be strings
        or Symbol objects.
    logic : Logic, optional
        Initial logic operator bundle (filled with defaults via
        :meth:`Logic.with_defaults`).
    validate_type_constraint : {"groundings", "all", "off"}, default "groundings"
        Which values are checked against the constraint of their ``Type``
        (e.g. truth values in [0, 1]).  ``"groundings"`` checks what the
        groundings return (variables, constants, functions, predicates,
        structural relations); ``"all"`` also checks every connective and
        quantifier result, which locates the first NaN but is slow on GPU
        (each check waits for the device); ``"off"`` checks nothing.
        Settable later as an attribute; kept by :meth:`copy`,
        :meth:`deepcopy` and :meth:`with_updates`.
    **kwargs
        Short-hand initial grounding entries (name → value).
    """

    def __init__(
        self,
        signature: Signature,
        overrides: dict[str | Symbol, Any] | None = None,
        logic: Logic | None = None,
        *,
        validate_type_constraint: str = "groundings",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.signature = signature
        self._device: torch.device | None = None
        self._overrides: dict[str, Any] = {}   # non-torch groundings
        self._grounded = torch.nn.Module()     # modules, parameters, tensors (buffers)

        self.logic = logic if logic is not None else Logic()

        # Per-call sub-formula cache and variable groundings; set only during forward().
        self._eval_cache: dict | None = None
        self._eval_vars: dict | None = None
        # True while a quantifier's guard is evaluated: connectives then use
        # their exact operators (see apply._exact).
        self._in_guard: bool = False

        # Toggle memoisation on/off (default: on).
        self.use_cache: bool = True
        self.validate_type_constraint = validate_type_constraint

        self._ground_all({**(overrides or {}), **kwargs})

    def _ground_all(self, items: dict[str | Symbol, Any]) -> None:
        """Ground every entry of *items*, sorts first (tensor shape checks need their Type)."""
        def is_sort(k: str | Symbol) -> bool:
            return (k.name if isinstance(k, Symbol) else k) in self.signature.sorts
        for k, v in sorted(items.items(), key=lambda kv: not is_sort(kv[0])):
            self.ground(k, v)

    def _derive(
        self,
        overrides: dict[str | Symbol, Any],
        *,
        logic: Logic | None = None,
    ) -> Interpretation:
        """New interpretation grounded with *overrides*, with logic, device, cache and
        validation settings and train/eval mode copied from self (unless *logic* is given). The Logic is copied, not shared."""
        new = Interpretation(self.signature)
        new.training = self.training
        new._device = self._device
        new.use_cache = self.use_cache
        new.validate_type_constraint = self.validate_type_constraint
        new.logic = self._logic if logic is None else logic
        new._ground_all(overrides)
        return new

    # Logic property
    @property
    def logic(self) -> Logic:
        """The fuzzy operator bundle for this Interpretation.

        Assigning a :class:`Logic` object fills any unset fields with
        sensible defaults; individual operators can also be mutated directly.
        """
        return self._logic

    @logic.setter
    def logic(self, value: Logic) -> None:
        resolved = value.with_defaults()
        resolved._signature = self.signature
        self._logic = resolved

    # Binding interface
    def _has_grounding(self, name: str) -> bool:
        """Return True if *name* (or the base of an alias) is bound."""
        return self._get_grounding(self.signature.alias_base(name) or name) is not None

    def _get_grounding(self, name: str) -> Any:
        """Return the grounding for *name*, or None if not bound."""
        reg = _reg_key(name)
        g = self._grounded
        for store in (g._modules, g._parameters, g._buffers):
            if reg in store:
                return store[reg]
        return self._overrides.get(name)

    def _groundings(self) -> dict[str, Any]:
        """All groundings by symbol name."""
        g = self._grounded
        out = dict(self._overrides)
        for store in (g._modules, g._parameters, g._buffers):
            out.update((_sym_name(reg), v) for reg, v in store.items())
        return out

    def ground(self, sym: str | Symbol, value: Any) -> Interpretation:
        """Bind *value* to *sym* in this Interpretation.

        Parameters
        ----------
        sym : str | Symbol
            Symbol name or object.
        value :
            - ``torch.nn.Module`` or callable for functions and predicates
            - ``torch.Tensor`` for variables, constants, structural variables and
              structural relations (an ``sltn.Tensor`` is a denotation, not a grounding)

        Returns
        -------
        self
            Fluent: allows chaining, e.g. ``interp.ground(P, m).ground(x, t)``.
        """
        key = sym.name if isinstance(sym, Symbol) else sym
        if key in self.signature.definitions:
            raise KeyError(
                f"Cannot ground '{key}': it is a definition (sig.define), replaced by "
                f"its body when formulas are parsed. Ground the symbols in its body instead."
            )
        try:
            self.signature.get(key)
        except KeyError:
            raise KeyError(
                f"Cannot ground '{key}': no symbol with this name is declared in "
                f"signature '{self.signature.name}'."
            ) from None
        base = self.signature.alias_base(key)
        if base is not None:
            raise KeyError(
                f"Cannot ground '{key}': it is an alias of '{base}' and shares its "
                f"grounding. Ground '{base}' instead."
            )
        struct_var = self.signature.structural_variables.get(key)
        if struct_var is not None and struct_var.dimension.sort is None:
            raise unsorted_structural_variable_error(struct_var, "grounded")
        self._check_data_grounding(key, value)
        if self._device is not None:
            if isinstance(value, torch.nn.Parameter):
                value.data = value.data.to(self._device)   # keep the Parameter object
            elif isinstance(value, (torch.nn.Module, torch.Tensor)):
                value = value.to(self._device)
        reg = _reg_key(key)
        if hasattr(self._grounded, reg):
            delattr(self._grounded, reg)
        self._overrides.pop(key, None)
        if isinstance(value, torch.nn.Parameter):
            self._grounded.register_parameter(reg, value)
        elif isinstance(value, torch.nn.Module):
            self._grounded.add_module(reg, value)
        elif isinstance(value, torch.Tensor):
            self._grounded.register_buffer(reg, value, persistent=False)
        else:
            self._overrides[key] = value
        return self

    def _check_data_grounding(self, key: str, value: Any) -> None:
        """Raise unless *value* can ground *key*, if *key* denotes data.

        A variable, constant, structural variable or structural relation is grounded
        with a ``torch.Tensor`` (``TypeError`` otherwise) of the layout
        ``[batch, *dims, *features]`` for a variable, ``[*dims, *features]`` for a
        constant, ``[positions, *features]`` for a structural variable and ``[*dims]``
        for a structural relation (``ValueError`` otherwise). The features are the
        shape of the sort's ``Type``; until the sort is grounded, the layout is not checked.
        """
        sig = self.signature
        if key in sig.structural_relations:
            kind, axes, sort = "structural relation", sig.structural_relations[key].dims, None
        elif key in sig.variables:
            kind, axes, sort = "variable", ["batch", *sig.variables[key].dims], sig.variables[key].sort
        elif key in sig.constants:
            kind, axes, sort = "constant", sig.constants[key].dims, sig.constants[key].sort
        elif key in sig.structural_variables:
            dim = sig.structural_variables[key].dimension
            kind, axes, sort = "structural variable", [dim], dim.sort
        else:
            return
        if not isinstance(value, torch.Tensor):
            hint = (" An sltn.Tensor is a denotation, computed by interp(...); ground the "
                    "symbol with its .value." if isinstance(value, Tensor) else "")
            raise TypeError(f"{kind.capitalize()} '{key}' must be grounded with a torch.Tensor, "
                            f"got {type(value).__name__}.{hint}")
        tensor = value
        features: tuple[int, ...] = ()
        if sort is not None:
            sort_type = _resolve_sort_type(sort, self)
            if sort_type is None:
                return
            features = tuple(sort_type.shape)
        n = len(axes)
        if tensor.ndim != n + len(features) or tuple(tensor.shape[n:]) != features:
            names = [a if isinstance(a, str) else a.name for a in axes]
            parts = ["the batch" if a == "batch" else f"the axis over {a}" for a in names]
            if sort is not None:
                parts.append(f"the shape {features} of sort '{sort.name}'")
            raise ValueError(
                f"Shape mismatch for {kind} '{key}': expected [{', '.join(names + list(map(str, features)))}] "
                f"({', '.join(parts)}), got {tuple(tensor.shape)}."
            )

    def __setitem__(self, sym: str | Symbol, value: Any) -> None:
        """Shorthand for :meth:`ground`: ``interp[P] = Net()``."""
        self.ground(sym, value)

    def __getitem__(self, sym: str | Symbol) -> Any:
        """Return the raw grounding for *sym* (tensor, Module, or callable).

        Raises :class:`KeyError` if the symbol has no grounding yet.
        """
        key = sym.name if isinstance(sym, Symbol) else sym
        val = self._get_grounding(self.signature.alias_base(key) or key)   # an alias reads its base
        if val is None:
            raise KeyError(
                f"Symbol '{key}' has no grounding in this Interpretation. "
                f"Use 'interp[{key}] = value' to ground it."
            )
        return val

    # Central evaluator
    @property
    def validate_type_constraint(self) -> str:
        """Which values are checked against their Type: "groundings", "all" or "off"."""
        return self._validate_type_constraint

    @validate_type_constraint.setter
    def validate_type_constraint(self, value: str) -> None:
        if value not in _VALIDATION_MODES:
            raise ValueError(
                f"validate_type_constraint must be one of {_VALIDATION_MODES}, got {value!r}."
            )
        self._validate_type_constraint = value

    def _eval(self, node: Any, asgn: Assignment) -> Tensor:
        """Evaluate *node* (Term or Formula) under this interpretation.

        Results are cached (keyed on node repr up to the names of its axes, and guard
        mode) when ``self._eval_cache`` is set by :meth:`forward`, and Type constraints
        are checked as set by :attr:`validate_type_constraint`.
        """
        cache = self._eval_cache
        if cache is not None:
            canonical = node.__dict__.get('_cache_canonical')
            if canonical is None or canonical[0] is not self.signature:
                canonical = node.__dict__['_cache_canonical'] = (self.signature, *self._canonical_repr(node))
            _, node_repr, structural, variables = canonical
            in_guard = self._in_guard and _depends_on_guard(node)
            # Nodes of the same type with equal reprs share one result, so a node's repr
            # must show everything that affects its denotation (annotations, selections,
            # output axes). The type separates e.g. g(x) as a formula from g(x) as a term.
            # Two occurrences share one result up to the names of their axes: the structural
            # variables (digit(x[n, t]) and digit(x[n1, t])), and the axes that the assignment
            # gives to the variables (x under 'forall x' and under 'forall (x, y)'). Only which
            # variables share an axis is part of the key. A grounding is then applied once per
            # call, and a stochastic one (dropout) gives one value to all the occurrences.
            axes = tuple(asgn.get(v, v) for v in variables)
            shared = tuple(axes.index(a) for a in axes)
            names = structural + axes
            key = (type(node), node_repr, shared, in_guard)
            hit = cache.get(key)
            if hit is not None:
                out, cached_names = hit
                renames = {a: b for a, b in zip(cached_names, names, strict=True) if a != b}
                return out.rename_axes(renames) if renames else out
        out = self._eval_node(node, asgn)
        mode = self._validate_type_constraint
        if mode == "all" or (mode == "groundings" and isinstance(node, _GROUNDING_NODES)):
            try:
                out.domain_type.validate(out.value)
            except ValueError as exc:
                raise ValueError(f"{exc} Value of {node!r}.") from None
        if cache is not None:
            cache[key] = (out, names)
        return out

    def _canonical_repr(self, node: Any) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        """The repr of *node* with each structural variable replaced by its rank of first
        occurrence, these variables in that order, and the variables of *node*.

        Two nodes with the same canonical repr differ by a one-to-one renaming of their
        structural variables, free or bound, so the value of one is the value of the other
        with its axes renamed. A name that is not a registered structural variable is kept,
        which can only make two equivalent nodes miss each other.
        """
        structural: list[str] = []
        variables: list[str] = []
        rank: dict[str, int] = {}

        def replace(match: re.Match) -> str:
            token = match.group(0)
            if self.signature.is_variable(token):
                if token not in variables:
                    variables.append(token)
                return token
            if not self.signature.is_structural_variable(token):
                return token
            if token not in rank:
                rank[token] = len(structural)
                structural.append(token)
            return f"\x00{rank[token]}"

        return _NAME_TOKEN.sub(replace, repr(node)), tuple(structural), tuple(variables)

    def _variable(self, name: str) -> Tensor:
        """``_variable_value``, grounded once per call so cached sub-formulas are shared."""
        memo = self._eval_vars
        if memo is None:
            return self._variable_value(name)
        if name not in memo:
            memo[name] = self._variable_value(name)
        return memo[name]

    def _assigned(self, name: str, asgn: Assignment) -> Tensor:
        """The grounding of variable *name*, with its axis renamed as the assignment says."""
        val = self._variable(name)
        return val.rename_axes({name: asgn[name]}) if name in asgn else val

    def _eval_node(self, node: Any, asgn: Assignment) -> Tensor:
        """Dispatch evaluation of a single AST node."""
        match node:
            case _NameTerm():
                raise RuntimeError(
                    f"_NameTerm({node.symbol!r}) was not resolved — "
                    "call Signature.parse() before evaluation."
                )
            case Variable() | StructuralVariable():
                return _apply_axis_renames(node.axis_annotations, self._assigned(node.name, asgn))
            case Constant():
                return _apply_axis_renames(node.axis_annotations, self._constant_value(node.name))
            case FunctionApplication():
                evaluated = [self._eval(arg, asgn) for arg in node.args]
                fn = self._symbol_proxy(node.symbol, node.output_axes)
                return fn(*evaluated)
            case TermAxisSelect():
                return self._eval(node.base_term, asgn).select(node.axis, node.index)
            # Classical mode: binarise truth values where they enter the logic.
            case TermFormula():
                return self._apply_threshold(self._eval(node.term, asgn))
            # Truth values passed to a symbol as data.
            case FormulaTerm():
                return self._eval(node.formula, asgn)
            case FormulaAxisSelect():
                return self._eval(node.base_formula, asgn).select(node.axis, node.index)
            case StructuralRelation():
                rel = self._structural_relation(node.pred_name)
                current = [a.name for a in rel.structural_axes]
                renames = {old: new for old, new in zip(current, node.var_names, strict=True) if old != new}
                return self._apply_threshold(rel.rename_axes(renames) if renames else rel)
            case AtomicFormula():
                return self._apply_threshold(self._eval_atomic(node, asgn))
            case Not():
                return apply_connective(self.logic.Not, self._eval(node.operand, asgn),
                                        exact=self._in_guard)
            case And() | Or() | Implies() | Equivalent():
                return apply_connective(
                    getattr(self.logic, node.op_attr),
                    self._eval(node.left, asgn),
                    self._eval(node.right, asgn),
                    exact=self._in_guard,
                )
            case KB():
                results = [self._eval(clause, asgn) for clause in node.clauses]
                return apply_sat_agg(self.logic.SatAgg, *results)
            case _BoundFormula():
                return self._eval_bound(node, asgn)
            case _:
                raise TypeError(
                    f"Interpretation._eval received an unknown node type: {type(node).__name__}"
                )

    def _apply_threshold(self, tensor: Tensor) -> Tensor:
        """Binarise a Bool-typed grounding output when the Logic has a classical threshold.

        Applied in :meth:`_eval_node` where truth values enter the logic: atomic
        formulas, structural relations and Bool terms used as formulas.  Terms
        passed as arguments to functions are data and are left unchanged.
        """
        thr = self._logic._threshold
        if thr is None or tensor.domain_type != Bool:
            return tensor
        return Tensor(
            value=(tensor.value >= thr).float(),
            axes=tensor.axes,
            domain_type=tensor.domain_type,
        )

    def _eval_atomic(self, node: Any, asgn: Assignment) -> Tensor:
        fn = self._symbol_proxy(node.symbol, node.structural_axes)
        evaluated = [self._eval(arg, asgn) for arg in node.args]
        return fn(*evaluated)

    def _eval_guard(self, guard: Formula, asgn: Assignment) -> Tensor:
        """Evaluate a quantifier's guard with the exact connectives.

        The aggregators count every entry whose guard is above 0, so a guard
        must be exactly 0 where it is false. The stable operators never give
        0 (the stable product maps 0 & 1 to about 1e-6), so inside the whole
        guard the connectives run without them. Bodies are unchanged.
        """
        outer, self._in_guard = self._in_guard, True
        try:
            return self._eval(guard, asgn)
        finally:
            self._in_guard = outer

    def _eval_bound(self, node: Any, asgn: Assignment) -> Tensor:
        """Evaluate a Forall/Exists/Count quantifier node."""
        sig = self.signature
        grounded = [v for v in node.var_names if self._has_grounding(v)]
        # A quantifier binds its variables afresh, also inside an outer diagonal group.
        assignment = {k: a for k, a in asgn.items() if k not in node.var_names}

        # A diagonal group shares one axis; Tensor.diag checks the sizes and names it.
        for group in node._var_groups:
            present = [v for v in group if v in grounded]
            if len(present) > 1:
                shared = Tensor.diag(*[self._variable(v) for v in present])[0]
                assignment.update(dict.fromkeys(present, shared.variable_axes[0].name))

        # Individual and structural variables are never mixed in one quantifier
        # (rejected at parse time), and structural ones share one dimension.
        struct_var_names = [v for v in node.var_names if v in sig.structural_variables]
        quantifier = node.quantifier  # "forall", "exists" or "count"

        formula_result = self._eval(node.formula, assignment)
        guard_result   = self._eval_guard(node.guard, assignment) if node.guard else None

        axes_ops = self._quantifier_axes(node, struct_var_names or grounded, assignment)
        if quantifier == "count":
            return _count(node, formula_result, axes_ops, guard_result)
        return _aggregate(quantifier, formula_result, axes_ops, guard_result)

    def _quantifier_axes(self, node: Any, names: list[str], assignment: Assignment) -> list[tuple[str, Any]]:
        """The axes that the quantifier *node* aggregates over its variables *names*, each with
        its operator (:meth:`Logic.quantifier_op`), in the order of the variables.

        The variables of a diagonal group share one axis, so the operators set for them must
        agree; a variable without an entry takes the operator of the others.
        """
        quantifier = node.quantifier
        chosen: dict[str, tuple[str | None, Any]] = {}     # axis -> (variable whose entry it is, operator)
        for v in names:
            axis = assignment.get(v, v)
            entry = self.logic.quantifier_entry(quantifier, v)
            if entry is None:
                chosen.setdefault(axis, (None, self.logic.quantifier_op(quantifier, v)))
                continue
            owner, op = chosen.get(axis, (None, None))
            if owner is not None and op is not entry:
                raise ValueError(
                    f"The variables {owner!r} and {v!r} share one axis in the diagonal "
                    f"quantifier of {node!r}, but have different '{quantifier}' operators."
                )
            chosen[axis] = (v, entry)
        return [(axis, op) for axis, (_, op) in chosen.items()]

    def forward(self, target: Any) -> Tensor | list[Tensor] | Any:
        """Evaluate *target* under this interpretation (called as ``interp(target)``).

        *target* may be a string formula, a :class:`~sltn.fol.formula.Formula`,
        a :class:`~sltn.fol.term.Term`, a :class:`~sltn.signature.symbols.Symbol`
        (returns its grounding), or a :class:`~sltn.interpretation.core.tensor.Tensor`
        (pass-through).

        A list or tuple of formulas, terms or strings returns the list of their
        denotations, computed in one evaluation: a grounding applied to the same
        arguments in several of them runs once (e.g. the clauses of a KB).

        To evaluate at one position of a structural axis, select it in the
        formula (``"(φ)[t=0]"``) or call ``.select("t", 0)`` on the result.
        """
        if isinstance(target, (list, tuple)):
            return self._denotations(list(target))
        if isinstance(target, Tensor):
            return target
        if isinstance(target, Symbol):
            return self[target]
        return self._denotations([target])[0]

    def _denotations(self, targets: list[Any]) -> list[Tensor]:
        """Denotations of formulas, terms or strings, sharing one sub-formula cache."""
        targets = [self.signature.parse(t) if isinstance(t, str) else t for t in targets]
        for target in targets:
            if not isinstance(target, (Term, Formula)):
                raise TypeError(
                    f"interp() expects a Formula, Term, string, Symbol or annotated sltn.Tensor, "
                    f"or a list of formulas, terms or strings; got {type(target).__name__}."
                )
            missing = {v for v in target.free_variables if not self._has_grounding(v)}
            if missing:
                raise ValueError(
                    f"'{target}' has free variables {sorted(missing)} not bound in this "
                    f"Interpretation. Use 'interp[var] = tensor' to ground them."
                )

        if self.use_cache:
            self._eval_cache, self._eval_vars = {}, {}
        try:
            return [self._eval(target, {}) for target in targets]
        finally:
            self._eval_cache = self._eval_vars = None

    # Device placement
    def to(self, *args: Any, **kwargs: Any) -> Interpretation:
        """``nn.Module.to``; the device is also remembered for future
        :meth:`ground` / ``interp[sym] = value`` calls. Returns *self*.
        """
        super().to(*args, **kwargs)
        device = kwargs.get("device")
        for a in args:
            if isinstance(a, torch.Tensor):
                device = a.device
            elif isinstance(a, (str, int, torch.device)):
                device = a
        if device is not None:
            self._device = torch.device(device)
        return self

    @property
    def device(self) -> torch.device | None:
        """The device this interpretation runs on."""
        return self._device

    def _structural_relation(self, name: str) -> Tensor:
        """Return the annotated sltn.Tensor for a **structural relation** by name.

        A *structural relation* is a truth-valued tensor indexed purely by
        structural (index-like) axes and carrying no variable axes.  It
        expresses relationships between structural indices — e.g. ``next(t, t1)``
        maps each time-step ``t`` to a truth value for each candidate successor
        ``t1``.  Structural relations are the grounding of
        :class:`~sltn.signature.StructuralRelationSymbol` symbols, bound the
        same way as any other symbol via ``interp[sp] = tensor``.
        """
        val = self._get_grounding(name)
        if val is None:
            raise KeyError(
                f"Structural relation '{name}' not found. "
                f"Bind via 'interp[{name}] = tensor'."
            )
        return _ground_structural_relation(self.signature.structural_relations[name], val)

    # Function and predicate groundings
    def _symbol_proxy(self, sym: FunctionSymbol | PredicateSymbol, output_axes: list[str] | None) -> _SymbolProxy:
        """The callable that applies the grounding of the function or predicate *sym* in one call.

        *output_axes* name the ``output_dims`` of *sym* in this call (``f(x)[t1]``); a node
        built by hand may leave them ``None``, and the names of the dimensions are used.
        """
        grounding = self._get_grounding(sym.name)
        if grounding is None:
            kind = "Predicate" if isinstance(sym, PredicateSymbol) else "Function"
            raise RuntimeError(
                f"{kind} '{sym.name}' has no grounding in this Interpretation. "
                f"Use 'interp[{sym.name!r}] = callable' to ground it."
            )
        return _SymbolProxy(sym, grounding, self, structural_axes_override=output_axes)

    def _constant_value(self, name: str) -> Tensor:
        """The denotation of the constant *name*."""
        val = self._get_grounding(name)
        if val is None:
            raise RuntimeError(
                f"Constant '{name}' has no grounding in this Interpretation. "
                f"Use 'interp[{name}] = tensor' to ground it."
            )
        sym = self.signature.constants[name]
        return _ground_constant(sym, val, _resolve_sort_type(sym.sort, self))

    def _variable_value(self, name: str) -> Tensor:
        """The denotation of the variable or structural variable *name*.

        An alias (``x1``) cannot be grounded: it reads the grounding of its base.
        """
        base = self.signature.alias_base(name) or name
        val = self._get_grounding(base)
        if val is None:
            alias = f" (alias of '{base}')" if base != name else ""
            raise RuntimeError(
                f"Variable '{name}'{alias} has no grounding in this Interpretation. "
                f"Use 'interp[{base!r}] = tensor' to ground it."
            )
        return _variable_denotation(val, name, self)

    # Binding management
    def with_updates(
        self,
        overrides: dict[str | Symbol, Any] | None = None,
        logic: Logic | None = None,
        **kwargs: Any,
    ) -> Interpretation:
        """Return a shallow copy with additional/overridden groundings and/or a new Logic."""
        return self._derive(
            {**self._groundings(), **(overrides or {}), **kwargs},
            logic=logic,
        )

    def copy(self) -> Interpretation:
        """Return a shallow copy sharing all tensor and module references."""
        return self.with_updates()

    def deepcopy(self) -> Interpretation:
        """Return a deep copy where all tensors and modules are independently cloned.
        A module bound to several symbols stays shared in the copy."""
        memo: dict = {}
        new_overrides: dict[str, Any] = {}
        for k, v in self._groundings().items():
            if isinstance(v, (torch.nn.Module, torch.nn.Parameter)):
                new_overrides[k] = copy.deepcopy(v, memo)
            elif isinstance(v, torch.Tensor):
                new_overrides[k] = v.clone()
            else:
                new_overrides[k] = v
        return self._derive(new_overrides)

    def __copy__(self) -> Interpretation:
        return self.copy()

    def __deepcopy__(self, memo: dict) -> Interpretation:
        result = self.deepcopy()
        memo[id(self)] = result
        return result

    # Trainable parameters
    def named_parameters(self, prefix: str = "", recurse: bool = True,
                         remove_duplicate: bool = True):
        """``nn.Module.named_parameters`` with symbol-based names (``"P.0.weight"``).
        A module bound to several symbols is yielded once."""
        for name, p in super().named_parameters(recurse=recurse,
                                                remove_duplicate=remove_duplicate):
            yield prefix + _symbol_param_name(name), p

    def __repr__(self) -> str:
        sig = self.signature
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        header = [f"signature={sig.name!r}"]
        if self._device is not None:
            header.append(f"device={self._device}")
        header.append(f"{n_trainable:,} trainable parameters")
        lines = [f"Interpretation({', '.join(header)})"]
        missing: list[str] = []

        def _val_label(name: str) -> str:
            val = self._get_grounding(name)
            if val is None:
                missing.append(name)
                return "(not grounded)"
            if isinstance(val, torch.nn.Module):
                n_params = sum(p.numel() for p in val.parameters())
                return f"{val.__class__.__name__} ({n_params:,} params)"
            if isinstance(val, torch.Tensor):
                return f"Tensor{list(val.shape)}"
            if callable(val):
                n = getattr(val, "__name__", None) or val.__class__.__name__
                return f"λ {n}"
            return repr(val)

        def _section(title: str, entries: list[str]) -> None:
            if entries:
                lines.append(f"  {title}:")
                lines.extend(f"    {e}" for e in entries)

        def _bases(store) -> list[str]:
            return [n for n in store if sig.alias_base(n) is None]

        sort_entries = []
        for name, sort in sig.sorts.items():
            typ = _resolve_sort_type(sort, self)
            if typ is None:
                missing.append(name)
            sort_entries.append(f"{name}: {typ if typ is not None else '(not grounded)'}")
        _section("Sorts", sort_entries)
        # Dimensions have no grounding; a structural variable has one only if its
        # dimension has a sort (the values of its indices).
        _section("Structural variables", [
            f"{n}: {_val_label(n)}" for n in _bases(sig.structural_variables)
            if sig.structural_variables[n].dimension.sort is not None
        ])
        _section("Structural relations", [f"{n}: {_val_label(n)}" for n in sig.structural_relations])
        _section("Constants", [f"{n}: {_val_label(n)}" for n in sig.constants])
        _section("Variables", [f"{n}: {_val_label(n)}" for n in _bases(sig.variables)])
        _section("Functions", [f"{n}: {_val_label(n)}" for n in sig.functions])
        _section("Predicates", [f"{n}: {_val_label(n)}" for n in sig.predicates])
        if missing:
            lines.append(f"  Not grounded: {', '.join(missing)}")
        lines.append(f"  {self.logic}")
        return "\n".join(lines)

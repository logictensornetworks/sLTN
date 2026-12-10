"""sltn.signature.signature — Signature registry.

The :class:`Signature` registers all symbols (sorts, dimensions, constants,
variables, functions, predicates) and provides ``sig.parse(str)`` for formula
parsing with symbol-identity resolution.

Symbol class definitions live in :mod:`sltn.signature.symbols`.
"""
from __future__ import annotations

__all__ = [
    "Signature",
]

import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING

from sltn.parse.tokenizer import RESERVED_NAMES as _RESERVED_NAMES
from sltn.parse.tokenizer import base_name_of, is_identifier
from sltn.signature.symbols import (
    ConstantSymbol,
    Definition,
    Dimension,
    FunctionSymbol,
    PredicateSymbol,
    Sort,
    StructuralRelationSymbol,
    StructuralVariableSymbol,
    Symbol,
    VariableSymbol,
)

if TYPE_CHECKING:
    from sltn.fol.formula import Formula
    from sltn.fol.term import Term

_GRAMMAR_CHARS = frozenset("()[]{},:|")


# Signature

class Signature:
    """
    A signature Σ = (S, D, C, X, U, F, P, R) consisting of declared:

      - **S** — sorts (``Sort``)
      - **D** — structural dimensions (``Dimension``)
      - **C** — constants (``ConstantSymbol``)
      - **X** — individual variables (``VariableSymbol``)
      - **U** — structural variables (``StructuralVariableSymbol``)
      - **F** — function symbols (``FunctionSymbol``)
      - **P** — predicate symbols (``PredicateSymbol``)
      - **R** — structural relations (``StructuralRelationSymbol``)

    Syntactic abbreviations (macros) may also be registered via :meth:`define`.

    The Signature defines the *vocabulary* of the logic.  To assign concrete
    values (tensors, nn.Modules), ground them through an
    :class:`~sltn.interpretation.Interpretation` object.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._sorts:       dict[str, Sort]      = {}
        self._dimensions:  dict[str, Dimension] = {}
        self._constants:   dict[str, ConstantSymbol]  = {}
        self._variables:   dict[str, VariableSymbol]  = {}
        self._functions:   dict[str, FunctionSymbol]  = {}
        self._predicates:  dict[str, PredicateSymbol] = {}
        self._structural_variables:  dict[str, StructuralVariableSymbol]  = {}
        self._structural_relations: dict[str, StructuralRelationSymbol] = {}
        self._variables_aliases:        dict[str, str] = {}
        self._structural_variables_aliases: dict[str, str] = {}
        self._definitions: dict[str, Definition] = {}
        self._equalities: dict[str, PredicateSymbol] = {}

        # Pre-declare standard sorts; their tensor-level Type is bound by Interpretation.
        self.sort("Bool")
        self.sort("Real")

    def equality_predicate(self, sort: str | Sort) -> PredicateSymbol:
        """The built-in equality ``a = b`` between two terms of *sort*: an infix predicate
        named ``=``, grounded by the equality of the sort's :class:`~sltn.Type`."""
        sort = self._resolve_sort(sort)
        pred = self._equalities.get(sort.name)
        if pred is None or pred.input_sorts[0] is not sort:
            pred = PredicateSymbol("=", [sort, sort], infix=True)
            self._equalities[sort.name] = pred
        return pred

    # Private name-resolution helpers
    def _resolve_sort(self, sort: str | Sort) -> Sort:
        if isinstance(sort, Sort):
            if self._sorts.get(sort.name) is not sort:
                raise KeyError(f"Sort object '{sort.name}' is not registered in '{self.name}'.")
            return sort
        if sort not in self._sorts:
            raise KeyError(f"Sort '{sort}' not declared in '{self.name}'.")
        return self._sorts[sort]

    def _resolve_sorts(self, sorts: Sequence[str | Sort] | None) -> list[Sort]:
        return [self._resolve_sort(s) for s in sorts] if sorts else []

    def _resolve_dim(self, dim: str | Dimension) -> Dimension:
        if isinstance(dim, Dimension):
            if self._dimensions.get(dim.name) is not dim:
                raise KeyError(f"Dimension object '{dim.name}' is not registered in '{self.name}'.")
            return dim
        if dim not in self._dimensions:
            raise KeyError(f"Dimension '{dim}' not declared in '{self.name}'.")
        return self._dimensions[dim]

    def _resolve_dims(self, dims: Sequence[str | Dimension] | None) -> list[Dimension]:
        return [self._resolve_dim(d) for d in dims] if dims else []

    # Declarations
    def _registries(self) -> dict[str, dict]:
        """Every symbol registry, keyed by the name of its kind as used in messages."""
        return {
            "sort": self._sorts,
            "dimension": self._dimensions,
            "constant": self._constants,
            "variable": self._variables,
            "function": self._functions,
            "predicate": self._predicates,
            "structural variable": self._structural_variables,
            "structural relation": self._structural_relations,
            "definition": self._definitions,
        }

    def _kind_of(self, name: str) -> str | None:
        """The kind of the symbol declared as *name*, or ``None`` if the name is free."""
        for kind, store in self._registries().items():
            if name in store:
                return kind
        return None

    def _check_name(self, name: str, kind: str, infix: bool = False) -> None:
        """Raise if *name* is reserved, can't be written in a formula, or names a symbol of another kind.

        All symbols share one namespace. Redeclaring a name with the same *kind*
        is allowed (it replaces the declaration, with a warning).
        """
        self._check_reserved_and_syntax(name, infix)
        existing = self._kind_of(name)
        if existing is not None and existing != kind:
            base = self.alias_base(name)
            what = f"an alias of the {existing} '{base}'" if base else f"a {existing}"
            raise ValueError(f"'{name}' is already {what}; a {kind} needs a different name.")
        self._check_alias_names(name, kind)

    @staticmethod
    def _check_reserved_and_syntax(name: str, infix: bool = False) -> None:
        """Raise if *name* is reserved or can't be written in a formula."""
        if name in _RESERVED_NAMES:
            raise ValueError(
                f"'{name}' is a reserved name in the sLTN grammar and cannot "
                f"be used as a symbol identifier. Reserved: {sorted(_RESERVED_NAMES)}"
            )
        if not infix and not is_identifier(name):
            raise ValueError(
                f"Symbol name {name!r} is not an identifier (a letter or '_' "
                f"followed by letters, digits, '_' or \"'\")."
            )
        if infix and not is_identifier(name) and (
            not name or name[0].isalnum() or any(c.isspace() or c in _GRAMMAR_CHARS for c in name)
        ):
            raise ValueError(
                f"Infix symbol {name!r} must be an identifier or a run of symbols that "
                f"starts with a symbol and contains no spaces or {''.join(sorted(_GRAMMAR_CHARS))}."
            )

    @staticmethod
    def _check_infix_arity(name: str, n_args: int, infix: bool) -> None:
        """Raise if an infix symbol doesn't take exactly two arguments (``a op b``)."""
        if infix and n_args != 2:
            raise ValueError(f"Infix symbol '{name}' must take exactly 2 arguments, got {n_args}.")

    def _warn_if_redeclared(self, name: str, kind: str) -> None:
        if name in self._registries()[kind]:
            warnings.warn(
                f"{kind.capitalize()} '{name}' is already declared; replacing its declaration.",
                UserWarning, stacklevel=3,
            )

    def _check_alias_names(self, name: str, kind: str) -> None:
        """Raise if declaring the *kind* *name* would clash with the alias convention.

        ``x1``, ``x'`` … are aliases of a declared variable ``x``, so no symbol of any
        kind can be named so, and a variable ``x`` can't be declared once a symbol
        ``x1`` is. A suffixed name whose base is not a variable (``L2``) is free.
        """
        base = base_name_of(name)
        if base != name and self._is_declared_variable(base):
            raise ValueError(
                f"'{name}' is reserved as an alias of the variable '{base}' (aliases such as "
                f"'{base}1' or \"{base}'\" are created on use); a {kind} needs a name of its own."
            )
        if kind not in ("variable", "structural variable"):
            return
        clashes = sorted(
            n for store in self._registries().values() for n in store
            if n != name and self.alias_base(n) is None and base_name_of(n) == name
        )
        if clashes:
            raise ValueError(
                f"Cannot declare '{name}': {clashes} would become its aliases. "
                f"Rename the symbol(s) or choose another name."
            )

    def _is_declared_variable(self, name: str) -> bool:
        """Whether *name* is a declared (not an alias) variable or structural variable."""
        return ((name in self._variables or name in self._structural_variables)
                and self.alias_base(name) is None)

    def _forget_aliases(self, name: str) -> None:
        """Before (re)declaring the variable *name*: it is no longer an alias, and its
        aliases are dropped, to be registered again from the new declaration on use."""
        for store, aliases in ((self._variables, self._variables_aliases),
                               (self._structural_variables, self._structural_variables_aliases)):
            aliases.pop(name, None)
            for alias in [a for a, base in aliases.items() if base == name]:
                del aliases[alias]
                store.pop(alias, None)

    def sort(self, name: str) -> Sort:
        self._check_name(name, "sort")
        self._warn_if_redeclared(name, "sort")
        s = Sort(name=name)
        self._sorts[name] = s
        return s

    def dimension(
        self,
        name: str,
        sort: str | Sort | None = None,
        labels: list | None = None,
    ) -> Dimension:
        self._check_name(name, "dimension")
        self._warn_if_redeclared(name, "dimension")
        resolved_sort = self._resolve_sort(sort) if sort is not None else None
        d = Dimension(name=name, sort=resolved_sort, labels=labels)
        self._dimensions[name] = d
        return d

    def constant(
        self,
        name: str,
        sort: str | Sort,
        dims: Sequence[str | Dimension] | None = None,
    ) -> ConstantSymbol:
        self._check_name(name, "constant")
        self._warn_if_redeclared(name, "constant")
        c = ConstantSymbol(name=name, sort=self._resolve_sort(sort), dims=self._resolve_dims(dims))
        self._constants[name] = c
        return c

    def variable(
        self,
        name: str,
        sort: str | Sort,
        dims: Sequence[str | Dimension] | None = None,
    ) -> VariableSymbol:
        self._check_name(name, "variable")
        self._warn_if_redeclared(name, "variable")
        self._forget_aliases(name)
        v = VariableSymbol(name=name, sort=self._resolve_sort(sort), dims=self._resolve_dims(dims))
        self._variables[name] = v
        return v

    def function(
        self,
        name: str,
        input_sorts: list[str | Sort],
        output_sort: str | Sort,
        input_dims: Sequence[str | Dimension] | None = None,
        output_dims: Sequence[str | Dimension] | None = None,
        **kwargs,
    ) -> FunctionSymbol:
        self._check_name(name, "function", infix=kwargs.get("infix", False))
        self._check_infix_arity(name, len(input_sorts or ()), kwargs.get("infix", False))
        self._warn_if_redeclared(name, "function")
        f = FunctionSymbol(
            name=name,
            input_sorts=self._resolve_sorts(input_sorts),
            output_sort=self._resolve_sort(output_sort),
            input_dims=self._resolve_dims(input_dims),
            output_dims=self._resolve_dims(output_dims),
            **kwargs,
        )
        self._functions[name] = f
        return f

    def predicate(
        self,
        name: str,
        input_sorts: list[str | Sort],
        input_dims: Sequence[str | Dimension] | None = None,
        output_dims: Sequence[str | Dimension] | None = None,
        **kwargs,
    ) -> PredicateSymbol:
        self._check_name(name, "predicate", infix=kwargs.get("infix", False))
        self._check_infix_arity(name, len(input_sorts or ()), kwargs.get("infix", False))
        self._warn_if_redeclared(name, "predicate")
        p = PredicateSymbol(
            name=name,
            input_sorts=self._resolve_sorts(input_sorts),
            input_dims=self._resolve_dims(input_dims),
            output_dims=self._resolve_dims(output_dims),
            **kwargs,
        )
        self._predicates[name] = p
        return p

    def structural_variable(
        self,
        name: str,
        dimension: str | Dimension,
    ) -> StructuralVariableSymbol:
        """Declare a structural variable *name* ranging over *dimension*."""
        if not isinstance(name, str):
            raise TypeError(
                f"structural_variable(name, dimension) expects a name string, got {type(name).__name__}."
            )
        self._check_name(name, "structural variable")
        dim = self._resolve_dim(dimension)
        self._warn_if_redeclared(name, "structural variable")
        self._forget_aliases(name)
        sv = StructuralVariableSymbol(name=name, dimension=dim)
        self._structural_variables[name] = sv
        return sv

    def structural_relation(
        self,
        name: str,
        dimensions: Sequence[str | Dimension],
    ) -> StructuralRelationSymbol:
        self._check_name(name, "structural relation")
        self._warn_if_redeclared(name, "structural relation")
        sp = StructuralRelationSymbol(name=name, dimensions=[self._resolve_dim(d) for d in dimensions])
        self._structural_relations[name] = sp
        return sp

    def define(
        self,
        name: str,
        params: list[str],
        formula_body: str,
        infix: bool = False,
        input_sorts: Sequence[str | Sort] | None = None,
        output_sort: str | Sort | None = None,
        output_axes: Sequence[str] | None = None,
    ) -> None:
        """Register a definition: a function or predicate given by a term or formula.

        When :meth:`parse` encounters ``name(t1, …, tn)``, it replaces it with
        *formula_body*, in which each parameter is replaced by its argument — at parse
        time, before symbol resolution or evaluation.

        A parameter may carry structural axes, ``"x[t]"``, and *output_axes* lists the
        axes that the result adds. A call names each of them, as for a symbol with
        dimensions: ``name(y[t5])[d2]``. The body is closed: its free variables are
        parameters, and its free structural variables are axes of the head. An alias of
        a parameter (``x1`` for ``x``) is bound in the body, and stands for the same
        alias of the argument (``y1`` for ``y``).
        """
        from sltn.parse.definitions import check_definition, parse_head
        self._check_name(name, "definition", infix=infix)
        params, param_axes, outputs = parse_head(name, list(params), list(output_axes or []), self)
        for p in params:
            self._check_reserved_and_syntax(p)
        if len(set(params)) != len(params):
            raise ValueError(f"Definition '{name}' has duplicate parameter names: {params}.")
        self._check_infix_arity(name, len(params), infix)
        self._warn_if_redeclared(name, "definition")
        if input_sorts is not None and len(input_sorts) != len(params):
            raise ValueError(
                f"Definition '{name}' declares {len(input_sorts)} input_sorts "
                f"but has {len(params)} parameter(s)."
            )

        out_sort = self._resolve_sort(output_sort) if output_sort is not None else None
        defn = Definition(
            name=name,
            params=params,
            body=formula_body,
            infix=infix,
            input_sorts=self._resolve_sorts(input_sorts),
            output_sort=out_sort,
            param_axes=param_axes,
            output_axes=outputs,
        )
        from sltn.parse.parser import parse_raw
        with self.rollback_aliases_on_error():
            check_definition(defn, parse_raw(formula_body, self, "any"), self)
        self._definitions[name] = defn

    # Lookup
    def resolve_structural_axis(self, name: str) -> str:
        """Return the canonical ``Dimension`` name for a structural axis identifier.

        *name* can be a dimension name (returned as-is), the name of a
        :class:`StructuralVariableSymbol` or of an alias of one (``t``, ``t1``,
        ``t'``), which is resolved to the name of the ``Dimension`` it ranges over.

        This lets structural-aggregator groundings be declared once per
        dimension and inherited by every variable that ranges over it,
        regardless of the variable's own name. Unknown names are returned
        unchanged.
        """
        if name in self._dimensions:
            return name
        dim = self.dimension_of(name)
        return dim.name if dim is not None else name

    def dimension_of(self, name: str) -> Dimension | None:
        """The dimension of the structural variable *name*, or of the one it's an alias of."""
        sv = self._structural_variables.get(name) or self._structural_variables.get(base_name_of(name))
        return sv.dimension if sv is not None else None

    def is_variable(self, name: str) -> bool:
        """Whether *name* is a declared variable or a registered alias of one."""
        return name in self._variables or name in self._variables_aliases

    def is_structural_variable(self, name: str) -> bool:
        """Whether *name* is a declared structural variable or a registered alias of one."""
        return name in self._structural_variables or name in self._structural_variables_aliases

    def is_dimension_name(self, name: str) -> bool:
        """Whether *name* is a dimension or looks like an alias of one (``T1``)."""
        return name in self._dimensions or base_name_of(name) in self._dimensions

    def alias_base(self, name: str) -> str | None:
        """The base variable of the registered alias *name* (``x1`` → ``x``), or ``None``."""
        return self._variables_aliases.get(name) or self._structural_variables_aliases.get(name)

    def alias(self, name: str) -> VariableSymbol | StructuralVariableSymbol | None:
        """Return the alias *name* (``t1``, ``x'``) of a declared variable, registering it if new.

        Returns ``None`` if *name* is not an alias of a (structural) variable. No symbol
        of another kind can have such a name (see :meth:`_check_alias_names`).
        """
        base = base_name_of(name)
        if base == name:
            return None
        if base in self._structural_variables:
            alias = StructuralVariableSymbol(name=name, dimension=self._structural_variables[base].dimension)
            self._structural_variables[name] = alias
            self._structural_variables_aliases[name] = self._structural_variables_aliases.get(base, base)
            return alias
        if base in self._variables:
            base_var = self._variables[base]
            alias = VariableSymbol(name=name, sort=base_var.sort, dims=base_var.dims or None)
            self._variables[name] = alias
            self._variables_aliases[name] = self._variables_aliases.get(base, base)
            return alias
        return None

    @contextmanager
    def rollback_aliases_on_error(self) -> Generator[None, None, None]:
        """Undo the aliases registered inside the block if it raises."""
        registries = (self._variables, self._variables_aliases,
                      self._structural_variables, self._structural_variables_aliases)
        snapshot = [dict(r) for r in registries]
        try:
            yield
        except BaseException:
            for registry, saved in zip(registries, snapshot, strict=True):
                registry.clear()
                registry.update(saved)
            raise

    # Read-only views of the declared symbols, by name; declare through the methods above.
    sorts                = property(lambda self: MappingProxyType(self._sorts))
    dimensions           = property(lambda self: MappingProxyType(self._dimensions))
    constants            = property(lambda self: MappingProxyType(self._constants))
    variables            = property(lambda self: MappingProxyType(self._variables))
    functions            = property(lambda self: MappingProxyType(self._functions))
    predicates           = property(lambda self: MappingProxyType(self._predicates))
    structural_variables = property(lambda self: MappingProxyType(self._structural_variables))
    structural_relations = property(lambda self: MappingProxyType(self._structural_relations))
    definitions          = property(lambda self: MappingProxyType(self._definitions))

    def get(self, name: str) -> Symbol:
        """Look up a symbol by name across all namespaces (first match wins)."""
        for store in (
            self._sorts, self._dimensions, self._constants,
            self._variables, self._functions, self._predicates,
            self._structural_variables, self._structural_relations,
        ):
            if name in store:
                return store[name]
        raise KeyError(f"Symbol '{name}' not found in signature '{self.name}'.")

    # Parsing
    def parse(self, formula_string: str) -> Formula | Term:
        """Parse *formula_string* as a formula (or as a term, if the whole string is one)."""
        from sltn.parse.pipeline import parse
        return parse(formula_string, self)

    def parse_term(self, term_string: str) -> Term:
        """Parse *term_string* and resolve symbol names against this signature."""
        from sltn.parse.pipeline import parse_term
        return parse_term(term_string, self)

    # Repr
    def _aliases_of(self, base: str) -> list[str]:
        aliases = {**self._variables_aliases, **self._structural_variables_aliases}
        return [a for a, b in aliases.items() if b == base]

    def __repr__(self) -> str:
        lines: list[str] = []

        def _with_aliases(sym) -> str:
            aliases = self._aliases_of(sym.name)
            return sym.sig_line() + (f"  (aliases: {', '.join(aliases)})" if aliases else "")

        def _section(title: str, items, key=lambda x: x.sig_line()):
            items = list(items)
            if items:
                lines.append(f"{title}:")
                lines.extend(f"  {key(item)}" for item in items)

        def _bases(store):
            return [s for n, s in store.items() if self.alias_base(n) is None]

        lines.append(f"Sorts: {', '.join(self._sorts)}")
        _section("Dimensions",            self._dimensions.values())
        _section("Structural variables",  _bases(self._structural_variables), _with_aliases)
        _section("Structural relations",  self._structural_relations.values())
        _section("Constants",             self._constants.values())
        _section("Variables",             _bases(self._variables), _with_aliases)
        _section("Functions",             self._functions.values())
        _section("Predicates",            self._predicates.values())
        _section("Definitions",           self._definitions.values())

        body = "\n  ".join(lines) if lines else "(empty)"
        return f"Signature({self.name!r}):\n  {body}"

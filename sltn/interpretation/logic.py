from __future__ import annotations

__all__ = ["Logic"]

import math
from typing import TYPE_CHECKING

from sltn.fol import formula
from sltn.interpretation.operators import (
    aggregator,
    conjunction,
    counting,
    disjunction,
    implication,
    negation,
)
from sltn.interpretation.operators.base import (
    AggregationOperator,
    BinaryConnectiveOperator,
    UnaryConnectiveOperator,
)
from sltn.interpretation.operators.utils import (
    DEFAULT_CLASSICAL_THRESHOLD,
    DEFAULT_EPS,
    DEFAULT_STABLE,
)
from sltn.parse.tokenizer import BUILTIN_TOKENS, base_name_of

if TYPE_CHECKING:
    from sltn.signature.signature import Signature

# Symbol → Logic field mapping

_LOGIC_OP_FIELDS = ("And", "Or", "Not", "Implies", "Equiv", "Forall", "Exists", "Count", "SatAgg", "StructAgg",
                    "StructForall", "StructExists", "StructCount", "VarAgg")
_QUANTIFIER_FIELDS = {"forall": "Forall", "exists": "Exists", "count": "Count"}

# Printed symbol of each Logic field, taken from the formula classes so that
# print(logic) and printed formulas agree.
_DEFAULT_SYMBOLS_DICT = {
    **{cls.op_attr: cls.symbol for cls in (formula.And, formula.Or, formula.Implies, formula.Equivalent)},
    "Not": formula.Not.symbol,
    "Forall": formula.Forall.symbol,
    "Exists": formula.Exists.symbol,
    "Count": "#",
    "SatAgg": "SatAgg",
}

# Every spelling the parser accepts for a connective or quantifier (e.g. "∧", "&",
# "and") maps to the Logic attribute that interprets it. Derived from the lexer
# table so that Logic keys and formula syntax cannot drift apart.
_TOKEN_KIND_TO_FIELD = {
    "and": "And", "or": "Or", "not": "Not", "implies": "Implies", "iff": "Equiv",
    "forall": "Forall", "exists": "Exists",
}
_SYMBOL_TO_FIELD: dict[str, str] = {
    spelling: _TOKEN_KIND_TO_FIELD[kind]
    for spelling, kind in BUILTIN_TOKENS.items()
    if kind in _TOKEN_KIND_TO_FIELD
}
_SYMBOL_TO_FIELD["SatAgg"] = "SatAgg"
# The counting quantifiers ∃≥k, ∃≤k, ∃=k and ∃! share one counting semantics, read and
# set with the key "#" (or "count"), and "#,x" for the quantifiers over x.
_SYMBOL_TO_FIELD["#"] = "Count"
_SYMBOL_TO_FIELD["count"] = "Count"


def _parse_kind(q_sym: str, key: str) -> str:
    """Map a quantifier spelling (``"∀"``, ``"forall"``, ``"∃"``, ``"#"``, …) to
    ``"forall"``/``"exists"``/``"count"``."""
    field = _SYMBOL_TO_FIELD.get(q_sym.strip())
    if field not in ("Forall", "Exists", "Count"):
        raise KeyError(
            f"Unknown quantifier {q_sym.strip()!r} in logic key {key!r}. "
            f"Use one of 'forall', '∀', 'exists', '∃', 'count', '#'."
        )
    return field.lower()


def _normalize_entries(
    entries: dict[str, dict[str, AggregationOperator]] | None,
    field: str,
) -> dict[str, dict[str, AggregationOperator]] | None:
    """Copy *entries* (``StructAgg`` or ``VarAgg``) two levels deep, with quantifier keys
    spelled ``"forall"``/``"exists"``."""
    if entries is None:
        return None
    result: dict[str, dict[str, AggregationOperator]] = {}
    for axis, ops in entries.items():
        entry: dict[str, AggregationOperator] = {}
        for q_sym, op in ops.items():
            kind = _parse_kind(q_sym, f"{field}[{axis!r}][{q_sym!r}]")
            if kind in entry:
                raise ValueError(f"{field}[{axis!r}] sets '{kind}' twice.")
            entry[kind] = op
        result[axis] = entry
    return result


class Logic:
    """Bundle of fuzzy logic operators for an Interpretation.
    """

    def __init__(
        self,
        And:        BinaryConnectiveOperator | None                      = None,
        Or:         BinaryConnectiveOperator | None                      = None,
        Not:        UnaryConnectiveOperator | None                       = None,
        Implies:    BinaryConnectiveOperator | None                      = None,
        Equiv:      BinaryConnectiveOperator | None                      = None,
        Forall:     AggregationOperator | None                          = None,
        Exists:     AggregationOperator | None                          = None,
        Count:      counting.CountingSemantics | None                   = None,
        SatAgg:     AggregationOperator | None                          = None,
        StructAgg:  dict[str, dict[str, AggregationOperator]] | None    = None,
        StructForall: AggregationOperator | None                        = None,
        StructExists: AggregationOperator | None                        = None,
        StructCount: counting.CountingSemantics | None                  = None,
        VarAgg:     dict[str, dict[str, AggregationOperator]] | None    = None,
        *,
        stable:     bool                                                    = DEFAULT_STABLE,
        eps:        float                                                   = DEFAULT_EPS,
    ) -> None:
        """Create a fuzzy logic operator bundle.

        All parameters are optional; unset fields are filled in with sensible
        defaults by :meth:`with_defaults`.  If both ``And`` and ``Not`` are
        provided, unset ``Or``, ``Implies``, and ``Equiv`` are derived from
        them automatically.

        Parameters
        ----------
        And, Or, Implies, Equiv : BinaryConnectiveOperator, optional
            Binary connective operators.
        Not : UnaryConnectiveOperator, optional
            Unary negation operator.
        Forall, Exists : AggregationOperator, optional
            The quantifiers over every variable without an entry in ``VarAgg``.
        Count : CountingSemantics, optional
            The counting quantifiers ``∃≥k``, ``∃≤k``, ``∃=k`` and ``∃!`` over every variable
            without an entry in ``VarAgg``.
        SatAgg : AggregationOperator, optional
            Aggregation operator for KB-level clause aggregation.  This must
            be a plain :class:`~sltn.interpretation.operators.AggregationOperator` instance
            (e.g. ``AggregPMeanError(p=2)``)
        StructAgg : dict, optional
            Per-dimension operators, keyed as ``{dimension: {"forall": op, "exists": op}}``.
            A key can also be a structural variable, which stands for its dimension.
        StructForall, StructExists : AggregationOperator, optional
            The structural quantifiers of every dimension without a ``StructAgg``
            entry. If ``None``, each such dimension gets its own defaults, the
            p-mean error for ∀ and the Aczél–Alsina t-conorm for ∃ (see :meth:`quantifier_op`).
        StructCount : CountingSemantics, optional
            The counting quantifiers of every dimension without a ``StructAgg`` entry. If
            ``None``, each such dimension gets probabilistic counting (see :meth:`quantifier_op`).
        VarAgg : dict, optional
            Per-variable aggregation operators, keyed as
            ``{variable: {"forall": op, "exists": op, "count": semantics}}``. A quantifier over a
            variable with an entry uses it instead of ``Forall`` / ``Exists``
            (see :meth:`quantifier_op`). An alias (``x1``) uses the entry of its variable.
        stable, eps : optional
            ``stable`` and ``eps`` of the operators that :meth:`with_defaults`
            fills in.  Operators passed explicitly keep their own settings.
        """
        self.And       = And
        self.Or        = Or
        self.Not       = Not
        self.Implies   = Implies
        self.Equiv     = Equiv
        self.Forall    = Forall
        self.Exists    = Exists
        self.Count     = Count
        self.SatAgg    = SatAgg
        self.StructForall = StructForall
        self.StructExists = StructExists
        self.StructCount = StructCount
        self.stable    = stable
        self.eps       = eps
        # Binarisation threshold for atomic truth values; set only by classical().
        self._threshold: float | None = None

        # Optional back-reference to the owning Signature, set by Interpretation.
        # When present, it lets the keys "∀,x" / "∀,t" / "∀,T" resolve a variable to
        # itself and a structural variable to the Dimension it ranges over. Logic remains
        # usable standalone (e.g. Logic.classical(...)) when no signature is attached.
        self._signature: Signature | None = None
        # The entries of StructAgg and VarAgg, in one store (see quantifier_op), and the keys
        # set through VarAgg, which are variables even before a signature is attached.
        self._entries: dict[str, dict[str, AggregationOperator]] = {}
        self._declared_variables: set[str] = set()
        self.StructAgg = StructAgg
        self.VarAgg    = VarAgg
        # The default structural quantifiers, built once per (dimension, kind) by
        # quantifier_op, so that a setting assigned to them (e.g. p) is kept.
        self._struct_defaults: dict[tuple[str, str], AggregationOperator] = {}

    # Quantifier operators of variables and dimensions.
    #
    # The entries set with logic["∀,x"], StructAgg or VarAgg are kept in one store, keyed by
    # the name they were set with, and resolved when they are read: a name stands for a
    # variable and its aliases, or for a dimension and its structural variables. Without a
    # signature, a name cannot be resolved yet, unless it was set through VarAgg.

    @property
    def StructAgg(self) -> dict[str, dict[str, AggregationOperator]] | None:
        """The entries of the dimensions, ``{dim: {"forall": op, "exists": op, "count": semantics}}``.

        Assigning a dict replaces them with a copy whose quantifier keys are normalised,
        so ``"∀"``/``"∃"`` and ``"forall"``/``"exists"`` are interchangeable.
        """
        return self._view(variables=False)

    @StructAgg.setter
    def StructAgg(self, value: dict[str, dict[str, AggregationOperator]] | None) -> None:
        self._replace(value, variables=False)

    @property
    def VarAgg(self) -> dict[str, dict[str, AggregationOperator]] | None:
        """The entries of the variables, ``{variable: {"forall": op, "exists": op}}``.

        Assigning a dict replaces them, as for :attr:`StructAgg`.
        """
        return self._view(variables=True)

    @VarAgg.setter
    def VarAgg(self, value: dict[str, dict[str, AggregationOperator]] | None) -> None:
        self._replace(value, variables=True)

    def _view(self, variables: bool) -> dict[str, dict[str, AggregationOperator]] | None:
        entries = {key: ops for key, ops in self._entries.items()
                   if (self._resolve(key)[0] == "variable") == variables}
        return entries or None

    def _replace(self, value: dict[str, dict[str, AggregationOperator]] | None, variables: bool) -> None:
        for key in [k for k in self._entries if (self._resolve(k)[0] == "variable") == variables]:
            del self._entries[key]
            self._declared_variables.discard(key)
        for key, ops in (_normalize_entries(value, "VarAgg" if variables else "StructAgg") or {}).items():
            self._entries[key] = ops
            if variables:
                self._declared_variables.add(key)

    def _resolve(self, name: str) -> tuple[str, str]:
        """What *name* stands for: ``("variable", x)`` for a variable or one of its aliases,
        ``("dimension", D)`` for a dimension or a structural variable over it, and
        ``("unknown", name)`` without a signature."""
        name = name.strip()
        if name in self._declared_variables or self._is_variable(name):
            return "variable", self._canonical_variable(name)
        if self._signature is None:
            return "unknown", name
        return "dimension", self._signature.resolve_structural_axis(name)

    def _canonical_variable(self, name: str) -> str:
        """The variable that *name* (a variable or one of its aliases) stands for."""
        sig = self._signature
        if sig is None:
            return name
        if sig.is_variable(name):
            return sig.alias_base(name) or name
        stem = base_name_of(name)
        if stem != name and sig.is_variable(stem):
            return sig.alias_base(stem) or stem
        return name

    def _is_variable(self, name: str) -> bool:
        """Whether *name* is a variable of the attached signature, or an alias of one."""
        return self._signature is not None and self._signature.is_variable(self._canonical_variable(name))

    def quantifier_entry(self, kind: str, name: str) -> AggregationOperator | None:
        """The operator set for quantifier *kind* over *name*, or ``None`` if none is set.

        *name* is a variable, a structural variable or a dimension. An entry set for a
        variable applies to its aliases, and an entry set for a dimension, or for one of
        its structural variables, applies to all its structural variables.
        """
        kind = _parse_kind(kind, kind)
        target = self._resolve(name)
        for key, ops in self._entries.items():
            if kind in ops and self._resolve(key) == target:
                return ops[kind]
        return None

    def quantifier_op(self, kind: str, name: str) -> AggregationOperator:
        """The operator of quantifier *kind* over *name*, a variable, a structural variable
        or a dimension.

        *kind* is ``"forall"``, ``"exists"`` or ``"count"`` (or another accepted spelling, such
        as ``"∀"`` or ``"#"``); the operator of ``"count"`` is a
        :class:`~sltn.interpretation.operators.CountingSemantics`. The operator is, in this
        order of precedence:

        1. the entry set for *name*, by ``logic["∀,x"]``, :attr:`VarAgg` or :attr:`StructAgg`
           (see :meth:`quantifier_entry`);
        2. for a variable, ``Forall`` / ``Exists`` / ``Count``;
        3. for a structural axis, ``StructForall`` / ``StructExists`` / ``StructCount`` if set
           (``Logic.classical()`` sets them to min / max / Gödel counting), else the default
           of its dimension: :class:`AggregPMeanError` with ``p = 2`` for ``"forall"``,
           :class:`AggregAczelAlsinaDual` for ``"exists"``, with ``p = max(1, ln n)`` if the
           dimension was declared with ``n`` labels, else ``p = 2``, and
           :class:`CountProbabilistic` for ``"count"``.

        A structural ∀ often ranges over many instances that the networks start far from
        satisfying, and the p-mean error passes a gradient to every instance. A structural ∃
        asks for a witness, and the Aczél–Alsina t-conorm is classical on crisp values and
        near them, so one true instance makes it true and further ones add little. The two
        are therefore not dual, and ``¬∃¬φ`` differs from ``∀φ``. Each default is built once
        per dimension, so a setting assigned to it, e.g. ``logic["∀,T"].p = 4``, is kept.

        Raises
        ------
        KeyError
            If a signature is attached and *name* is neither a variable, a dimension nor a
            structural variable.
        """
        kind = _parse_kind(kind, kind)
        op = self.quantifier_entry(kind, name)
        if op is not None:
            return op
        what, target = self._resolve(name)
        if what == "variable":
            return getattr(self, _QUANTIFIER_FIELDS[kind])
        if what == "dimension" and target not in self._signature.dimensions:
            raise KeyError(
                f"Unknown structural axis {name.strip()!r}: "
                f"expected a dimension or a structural variable of the signature."
            )
        op = getattr(self, "Struct" + _QUANTIFIER_FIELDS[kind])
        return op if op is not None else self._default_struct_op(kind, target)

    def with_defaults(self, stable: bool | None = None, eps: float | None = None) -> Logic:
        """Return a copy with any None field replaced by a sensible default.

        Defaults are built with ``stable`` and ``eps`` if given, else with this
        Logic's own; the copy records the values used.

        When both ``And`` and ``Not`` are set explicitly, any unset connectives
        among ``Or`` and ``Implies`` are derived from them via the classical
        de-Morgan definitions (``OrDual``, ``ImpliesDual``).  Otherwise those
        fields keep their independent defaults.  An unset ``Equiv`` is always
        ``Equiv(And, Implies)``, built from the final ``And`` and ``Implies``.

        The quantifiers over variables default to the operators of the stable
        product configuration of LTN, the p-mean error (``Forall``) and the p-mean
        (``Exists``), both with ``p=2``. The counting quantifiers over variables
        (``Count``) default to :class:`CountProbabilistic`, the distribution of the number of
        true instances: it is classical on crisp truth values, "at least k" decreases with
        ``k``, and the values of "exactly k" for ``k = 0, …, n`` add up to 1. ``∃≥1`` is then
        the probabilistic sum, which differs from the p-mean of ``∃``. ``SatAgg`` defaults to the p-mean error
        with ``p=2``, as in LTN: it combines the clauses into one
        training objective, and a clause that cannot be fully satisfied lowers it
        without dominating it. ``AggregAczelAlsina`` makes it the conjunction of the
        clauses, classical on crisp truth values, for a knowledge base known to be
        consistent.

        The entries of ``StructAgg`` and ``VarAgg``, and ``StructForall`` /
        ``StructExists`` / ``StructCount``, are copied as given: a structural quantifier without an
        entry uses the defaults of :meth:`quantifier_op`.
        """
        stable = self.stable if stable is None else stable
        eps = self.eps if eps is None else eps
        and_op = self.And or conjunction.AndProd(stable, eps)
        not_op = self.Not or negation.NotStandard()
        derive_connectives = self.And is not None and self.Not is not None

        if self.Or is None:
            or_op = (
                disjunction.OrDual(and_op, not_op)
                if derive_connectives
                else disjunction.OrProbSum(stable, eps)
            )
        else:
            or_op = self.Or

        if self.Implies is None:
            implies_op = (
                implication.ImpliesDual(and_op, not_op)
                if derive_connectives
                else implication.ImpliesReichenbach(stable, eps)
            )
        else:
            implies_op = self.Implies

        if self.Equiv is None:
            # Built from the final And and Implies, so a user-set Implies is used by <-> too.
            equiv_op = implication.Equiv(and_op, implies_op)
        else:
            equiv_op = self.Equiv

        result = Logic(
            And=and_op,
            Or=or_op,
            Not=not_op,
            Implies=implies_op,
            Equiv=equiv_op,
            Forall=self.Forall or aggregator.AggregPMeanError(p=2, stable=stable, eps=eps),
            Exists=self.Exists or aggregator.AggregPMean(p=2, stable=stable, eps=eps),
            Count=self.Count or counting.CountProbabilistic(),
            SatAgg=self.SatAgg or aggregator.AggregPMeanError(p=2, stable=stable, eps=eps),
            # The StructAgg and VarAgg setters copy two levels deep, so setting a
            # quantifier operator on the result does not change this Logic.
            StructAgg=self.StructAgg,
            StructForall=self.StructForall,
            StructExists=self.StructExists,
            StructCount=self.StructCount,
            VarAgg=self.VarAgg,
            stable=stable,
            eps=eps,
        )
        result._threshold = self._threshold
        result._signature = self._signature
        # The default structural operators already built, with any setting assigned to them,
        # are kept when they were built with the same stable and eps.
        if (stable, eps) == (self.stable, self.eps):
            result._struct_defaults = dict(self._struct_defaults)
        return result

    @classmethod
    def classical(
        cls,
        *,
        threshold: float | None = DEFAULT_CLASSICAL_THRESHOLD,
    ) -> Logic:
        """Return a classical Boolean logic bundle.

        All operators are closed over ``{0, 1}``: conjunction is min,
        disjunction is max, negation is ``1 - x``, implication is Gödel
        (``1 if x ≤ y else y``), quantifiers and aggregation use min/max
        (structural quantifiers too, through ``StructForall`` / ``StructExists``), and the
        counting quantifiers use :class:`CountGodel`.
        By default, atomic truth values are binarised at ``threshold``
        (``DEFAULT_CLASSICAL_THRESHOLD = 0.5``); pass ``threshold=None`` for
        unthresholded Zadeh/Gödel operators over ``[0, 1]``.

        Parameters
        ----------
        threshold : float or None, optional
            Truth values are binarised where they enter the logic (atomic
            formulas, structural relations and Bool terms used as formulas) via
            ``(x >= threshold).float()`` before connectives and quantifiers are
            applied (default ``0.5``).  Pass ``None`` to skip thresholding.
        """
        logic = cls(
            And=conjunction.AndMin(),
            Or=disjunction.OrMax(),
            Not=negation.NotStandard(),
            Implies=implication.ImpliesGodel(),
            Equiv=implication.Equiv(conjunction.AndMin(), implication.ImpliesGodel()),
            Forall=aggregator.AggregMin(),
            Exists=aggregator.AggregMax(),
            Count=counting.CountGodel(),
            SatAgg=aggregator.AggregMin(),
            StructForall=aggregator.AggregMin(),
            StructExists=aggregator.AggregMax(),
            StructCount=counting.CountGodel(),
        )
        logic._threshold = threshold
        return logic

    def _default_struct_op(self, kind: str, dim: str) -> AggregationOperator:
        """The default quantifier *kind* of dimension *dim*, built on first use."""
        key = (dim, kind)
        if key not in self._struct_defaults:
            if kind == "forall":
                op = aggregator.AggregPMeanError(p=2, stable=self.stable, eps=self.eps)
            elif kind == "count":
                op = counting.CountProbabilistic()
            else:
                p = 2.0
                dimension = self._signature.dimensions.get(dim) if self._signature is not None else None
                if dimension is not None and dimension.labels:
                    p = max(1.0, math.log(len(dimension.labels)))
                op = aggregator.AggregAczelAlsinaDual(p=p, stable=self.stable, eps=self.eps)
            self._struct_defaults[key] = op
        return self._struct_defaults[key]

    def __getitem__(self, key: str):
        """Read a logic operator by symbol or keyword.

        Simple keys (e.g. ``"∧"``, ``"and"``, ``"&"``) return the corresponding
        operator attribute. Composite keys ``"∀,name"`` / ``"∃,name"`` return the
        operator of the quantifiers over *name* (see :meth:`quantifier_op`). *name* is a
        dimension or a structural variable, and with a signature attached ``"T"``,
        ``"t"`` and ``"t1"`` resolve to the same dimension; or *name* is a variable or
        one of its aliases.

        Examples::

            logic["∧"]      # → logic.And
            logic["forall"] # → logic.Forall
            logic["∀,t"]    # → logic.StructAgg["T"]["forall"] if set, else the default of T
            logic["∃,k"]    # → logic.VarAgg["k"]["exists"] if set, else logic.Exists
            logic["#"]      # → logic.Count, the semantics of ∃≥k, ∃≤k, ∃=k and ∃!
            logic["#,k"]    # → the counting semantics of the quantifiers over k
        """
        if "," in key:
            q_sym, axis = key.split(",", 1)
            return self.quantifier_op(_parse_kind(q_sym, key), axis)
        if key not in _SYMBOL_TO_FIELD:
            raise KeyError(f"Unknown logic operator key {key!r}. Valid keys: {sorted(_SYMBOL_TO_FIELD)}")
        return getattr(self, _SYMBOL_TO_FIELD[key])

    def __setitem__(self, key: str, value) -> None:
        """Set a logic operator by symbol or keyword.

        Simple keys assign the corresponding attribute. Composite keys
        ``"∀,name"`` / ``"∃,name"`` set the operator of the quantifiers over *name*:
        over a whole dimension if *name* is a dimension or one of its structural
        variables (listed in ``StructAgg``), or over a variable and its aliases (listed
        in ``VarAgg``). A key set before a signature is attached is resolved when it is
        read.

        Examples::

            logic["∧"] = AndProd(stable=True)
            logic["∀,t"] = AggregPMean(p=2)   # binds dimension T (t ranges over T)
            logic["∃,t"] = AggregPMean(p=1)
            logic["∃,k"] = AggregAczelAlsinaDual()   # the quantifiers over the variable k
            logic["#"] = CountProbabilistic()        # the counting quantifiers ∃≥k, ∃=k, ...
            logic["#,t"] = CountGodel()              # the counting quantifiers over dimension T
        """
        if "," in key:
            q_sym, axis = key.split(",", 1)
            q = _parse_kind(q_sym, key)
            target = self._resolve(axis)
            # An entry already set under another name of the same variable or dimension is updated.
            name = next((k for k in self._entries if self._resolve(k) == target), target[1])
            self._entries.setdefault(name, {})[q] = value
        else:
            if key not in _SYMBOL_TO_FIELD:
                raise KeyError(f"Unknown logic operator key {key!r}. Valid keys: {sorted(_SYMBOL_TO_FIELD)}")
            setattr(self, _SYMBOL_TO_FIELD[key], value)

    def __repr__(self) -> str:
        lines = []
        for f in _LOGIC_OP_FIELDS:
            val = getattr(self, f)
            if val is None:
                continue
            if f == 'StructAgg':
                for ax, ops in val.items():
                    for q, op in ops.items():
                        lines.append(f"    ({_DEFAULT_SYMBOLS_DICT[q.capitalize()]}, {ax}) : {op}")
            elif f == 'VarAgg':
                for var, ops in val.items():
                    for q, op in ops.items():
                        lines.append(f"    ({_DEFAULT_SYMBOLS_DICT[q.capitalize()]} {var}) : {op}")
            elif f in ("StructForall", "StructExists", "StructCount"):
                lines.append(f"    ({_DEFAULT_SYMBOLS_DICT[f[6:]]}, structural): {val}")
            else:
                lines.append(f"    {_DEFAULT_SYMBOLS_DICT[f]}: {val}")
        lines.append(f"    stable={self.stable}, eps={self.eps}")
        if self._threshold is not None:
            lines.append(f"    threshold={self._threshold}")
        return "Logic(\n" + "\n".join(lines) + "\n  )"

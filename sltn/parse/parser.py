"""Parser for sLTN formula and term strings.

Parsing has two steps:

1. A precedence-climbing parser builds an untyped expression tree. It never asks
   whether it is reading a term or a formula, and parentheses only group.
2. A classifier turns the tree into the formula/term AST, knowing for every node
   whether it sits in formula position or in term position.

Binding, loosest first:

  ==================  ======================  ===================================
  quantifier prefix   ``∀ x | guard: body``   body parsed at the ``not`` level; also
                      ``∃≥k``, ``∃≤k``, ``∃=k``, ``∃!``
  ``<->`` iff ↔ ⇔     non-associative         ``a <-> b <-> c`` is an error
  ``->`` implies → ⇒  right
  ``or`` ∨            right
  ``&`` and ∧         right
  ``not`` ~ ¬         prefix
  infix predicates    non-associative         declared with ``infix=True``, and the
                                              built-in equality ``a = b``
  infix functions     left (one level)        declared with ``infix=True``
  postfix             ``f(args)``, annotation ``[t, u]``, selection ``[t=k]``
  ==================  ======================  ===================================

Quantifiers bind only their immediate subformula: ``forall x: A(x) -> B(x)`` is
``(forall x: A(x)) -> B(x)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from sltn.fol.formula import (
    COUNT_RELATIONS,
    KB,
    And,
    Count,
    Equivalent,
    Exists,
    Forall,
    Formula,
    FormulaAxisSelect,
    FormulaTerm,
    Implies,
    Not,
    Or,
    TermFormula,
    _CallFormula,
    as_formula,
    as_term,
)
from sltn.fol.term import Term, TermAxisSelect, _CallTerm, _NameTerm
from sltn.parse.tokenizer import Token, tokenize

InfixTable = dict[str, Literal["pred", "fn"]]


# Untyped expression tree

@dataclass
class _Name:
    name: str
    axes: list[str] | None = None


@dataclass
class _Call:
    name: str
    args: list[Any]
    axes: list[str] | None = None


@dataclass
class _Select:
    base: Any
    axis: str
    index: int


@dataclass
class _Op:
    op: str          # "not", "and", "or", "implies", "iff", or a user infix symbol
    args: list[Any]


@dataclass
class _Quant:
    kind: str        # "forall", "exists" or "count"
    groups: list[list[str]]
    guard: Any
    body: Any
    count: tuple[str, int] | None = None   # (relation, k) of a counting quantifier


@dataclass
class _KB:
    items: list[Any]


_IFF, _IMPLIES, _OR, _AND, _NOT, _PRED, _FN = 10, 20, 30, 40, 50, 60, 70
_CONNECTIVE_BP = {"iff": _IFF, "implies": _IMPLIES, "or": _OR, "and": _AND}
_RIGHT_ASSOC = {_IMPLIES, _OR, _AND}
_NON_ASSOC = {_IFF: "'<->' can't be chained; add parentheses",
              _PRED: "infix predicates can't be chained; add parentheses"}


class _Parser:
    def __init__(self, source: str, infix: InfixTable) -> None:
        self._src = source
        self._infix = infix
        self._toks = tokenize(source, frozenset(infix))
        self._i = 0

    # ── token helpers ────────────────────────────────────────────────────────

    def _peek(self, k: int = 0) -> Token:
        return self._toks[min(self._i + k, len(self._toks) - 1)]

    def _at(self, kind: str, k: int = 0) -> bool:
        return self._peek(k).kind == kind

    def _next(self) -> Token:
        tok = self._peek()
        self._i += tok.kind != "EOF"
        return tok

    def _error(self, msg: str, tok: Token | None = None) -> ValueError:
        tok = tok or self._peek()
        return ValueError(f"{msg} at position {tok.pos} in: {self._src!r}")

    def _expect(self, kind: str) -> Token:
        if not self._at(kind):
            tok = self._peek()
            found = repr(tok.text) if tok.kind != "EOF" else "end of input"
            raise self._error(f"Expected {kind!r} but found {found}")
        return self._next()

    # ── expressions ──────────────────────────────────────────────────────────

    def parse_all(self) -> Any:
        tree = self._expr(0)
        if not self._at("EOF"):
            raise self._error(f"Unexpected token {self._peek().text!r}")
        return tree

    def _bp(self, tok: Token) -> int:
        if tok.kind == "=":   # the built-in equality; a selection [t=k] never reaches here
            return _PRED
        if tok.kind == "OP":
            return _PRED if self._infix[tok.text] == "pred" else _FN
        return _CONNECTIVE_BP.get(tok.kind, 0)

    def _expr(self, min_bp: int) -> Any:
        left = self._prefix()
        while (bp := self._bp(self._peek())) > min_bp:
            tok = self._next()
            right = self._expr(bp - 1 if bp in _RIGHT_ASSOC else bp)
            left = _Op(tok.text if tok.kind in ("OP", "=") else tok.kind, [left, right])
            if bp in _NON_ASSOC and self._bp(self._peek()) == bp:
                raise self._error(_NON_ASSOC[bp])
        return left

    def _prefix(self) -> Any:
        tok = self._peek()
        if tok.kind == "not":
            self._next()
            return _Op("not", [self._expr(_NOT)])
        if tok.kind in ("forall", "exists", "COUNT"):
            return self._quantifier()
        if tok.kind == "(":
            self._next()
            inner = self._expr(0)
            self._expect(")")
            return self._selections(inner)
        if tok.kind == "{":
            self._next()
            items = [self._expr(0)]
            while self._at(","):
                self._next()
                items.append(self._expr(0))
            self._expect("}")
            return _KB(items)
        if tok.kind == "NAME" or (tok.kind == "OP" and self._at("(", 1)):
            return self._name()
        found = repr(tok.text) if tok.kind != "EOF" else "end of input"
        raise self._error(f"Expected a formula or term, found {found}")

    def _quantifier(self) -> _Quant:
        tok = self._next()
        kind, count = tok.kind, None
        if kind == "COUNT":
            symbol, k = tok.text[0], int(tok.text[1:])
            kind, count = "count", (_RELATION_OF_SYMBOL[symbol], k)
        groups = [self._var_group()]
        while self._at(","):
            self._next()
            groups.append(self._var_group())
        guard = None
        if self._at("|"):
            self._next()
            guard = self._expr(0)
        self._expect(":")
        return _Quant(kind, groups, guard, self._expr(_NOT), count)

    def _var_group(self) -> list[str]:
        if not self._at("("):
            return [self._expect("NAME").text]
        self._next()
        names = self._names()
        self._expect(")")
        return names

    def _names(self) -> list[str]:
        names = [self._expect("NAME").text]
        while self._at(","):
            self._next()
            names.append(self._expect("NAME").text)
        return names

    def _name(self) -> Any:
        """``name``, ``name(args)``, then an optional annotation ``[t, u]`` and selections."""
        name = self._next().text
        args = None
        if self._at("("):
            self._next()
            args = []
            if not self._at(")"):
                args.append(self._expr(0))
                while self._at(","):
                    self._next()
                    args.append(self._expr(0))
            self._expect(")")
        axes = None
        if self._at("[") and not self._at("=", 2):
            self._next()
            axes = self._names()
            self._expect("]")
        node = _Name(name, axes) if args is None else _Call(name, args, axes)
        return self._selections(node)

    def _selections(self, node: Any) -> Any:
        while self._at("[") and self._at("=", 2):
            self._next()
            axis = self._expect("NAME").text
            self._next()
            index = int(self._expect("INT").text)
            self._expect("]")
            node = _Select(node, axis, index)
        return node


# Classification: untyped tree -> Formula / Term AST

_RELATION_OF_SYMBOL = {symbol: relation for relation, symbol in COUNT_RELATIONS.items()}

_CONNECTIVES = {"and": And, "or": Or, "implies": Implies, "iff": Equivalent}


class _Classifier:
    """Builds each node in the position it sits in, and converts it where its kind differs.

    *terms* are the names whose application is a term (functions, term-valued
    definitions); *formulas* map the names whose application is a formula to their
    kind (``"predicate"``, ...). An application of any other name takes the kind of
    its position. A bare name is always a term.
    """

    def __init__(self, infix: InfixTable, terms: set[str], formulas: dict[str, str]) -> None:
        self._infix = infix
        self._terms = terms
        self._formulas = formulas

    def formula(self, n: Any) -> Formula:
        match n:
            case _Call() if n.name not in self._terms:
                return _CallFormula(n.name, [self.term(a) for a in n.args], output_axes=n.axes)
            case _Op() if self._infix.get(n.op) == "pred" or n.op == "=":
                return _CallFormula(n.op, [self.term(a) for a in n.args])
            case _Op(op="not"):
                return Not(self.formula(n.args[0]))
            case _Op() if n.op in _CONNECTIVES:
                return _CONNECTIVES[n.op](self.formula(n.args[0]), self.formula(n.args[1]))
            case _Quant():
                guard = self.formula(n.guard) if n.guard is not None else None
                if n.kind == "count":
                    relation, k = n.count
                    return Count(n.groups, self.formula(n.body), guard=guard, relation=relation, k=k)
                cls = Forall if n.kind == "forall" else Exists
                return cls(n.groups, self.formula(n.body), guard=guard)
            case _KB():
                return KB([self.formula(i) for i in n.items], validate=False)
            case _Select():
                return _select(self.formula(n.base), n.axis, n.index)
        return as_formula(self.term(n))

    def term(self, n: Any) -> Term:
        match n:
            case _Name():
                return _NameTerm(n.name, n.axes)
            case _Call() if n.name not in self._formulas:
                return _CallTerm(n.name, [self.term(a) for a in n.args], output_axes=n.axes)
            case _Op() if self._infix.get(n.op) == "fn":
                return _CallTerm(n.op, [self.term(a) for a in n.args])
            case _Select():
                return _select(self.term(n.base), n.axis, n.index)
        return as_term(self.formula(n))


def _select(base: Formula | Term, axis: str, index: int) -> Formula | Term:
    """``base[axis=index]``, of the same kind as *base*; a converted node is selected inside."""
    match base:
        case TermFormula():
            return TermFormula(_select(base.term, axis, index))
        case FormulaTerm():
            return FormulaTerm(_select(base.formula, axis, index))
        case Term():
            return TermAxisSelect(base, axis=axis, index=index)
    return FormulaAxisSelect(base, axis=axis, index=index)


def formula_not_term_error(source: str, formula: Formula, formulas: dict[str, str]) -> TypeError:
    """The error for a formula where a term is expected."""
    name = formula.symbol if isinstance(formula, _CallFormula) else None
    why = f": '{name}' is a {formulas[name]}" if name in formulas else ""
    return TypeError(f"'{source.strip()}' is a formula, not a term{why}. Parse it with sig.parse.")


# Public API

@dataclass(frozen=True)
class Vocabulary:
    """What the parser knows of the names: the infix symbols, the names whose
    application is a term, and the kind of the names whose application is a formula."""
    infix: InfixTable
    terms: frozenset[str] = frozenset()
    formulas: dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, sig: Any) -> Vocabulary:
        """The vocabulary of *sig*. An application of a definition without an output
        sort takes the kind of its position (see :attr:`Definition.kind`)."""
        infix: InfixTable = {n: "pred" for n, s in sig.predicates.items() if s.infix}
        infix |= {n: "fn" for n, s in sig.functions.items() if s.infix}
        terms = set(sig.functions)
        formulas = dict.fromkeys(sig.predicates, "predicate")
        formulas |= dict.fromkeys(sig.structural_relations, "structural relation")
        for name, d in sig.definitions.items():
            if d.kind == "term":
                terms.add(name)
            elif d.kind == "formula":
                formulas[name] = "definition"
            if d.infix:
                infix[name] = "fn" if name in terms else "pred"
        return cls(infix, frozenset(terms), formulas)


def parse_string(
    source: str,
    vocabulary: Vocabulary | None = None,
    expect: Literal["formula", "term"] = "formula",
) -> Formula | Term:
    """Parse *source* as a formula or a term (names are left unresolved).

    A formula where a term is expected raises ``TypeError``.
    """
    vocabulary = vocabulary or Vocabulary({})
    try:
        tree = _Parser(source, vocabulary.infix).parse_all()
    except ValueError as exc:
        raise ValueError(f"Failed to parse {expect}: {source!r}.\n{exc}") from exc
    classifier = _Classifier(vocabulary.infix, vocabulary.terms, vocabulary.formulas)
    if expect == "formula":
        return classifier.formula(tree)
    term = classifier.term(tree)
    if isinstance(term, FormulaTerm):
        raise formula_not_term_error(source, term.formula, vocabulary.formulas)
    return term


def parse_raw(source: str, sig: Any, expect: Literal["formula", "term", "any"]) -> Formula | Term:
    """Parse *source* with *sig*'s vocabulary, without resolving names.

    ``"any"`` parses a formula, but returns a bare term (``digit(x)``, ``y``) as a term.
    """
    ast = parse_string(source, Vocabulary.of(sig), "term" if expect == "term" else "formula")
    if expect == "any" and isinstance(ast, TermFormula):
        return ast.term
    return ast

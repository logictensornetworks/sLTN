"""
sltn — Structural Logic Tensor Networks
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("sltn")   # single source of truth: pyproject.toml
except PackageNotFoundError:        # running from a source tree that is not installed
    __version__ = "0+unknown"

from sltn.fol.formula import (
    KB,
    And,
    AtomicFormula,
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
    StructuralRelation,
    TermFormula,
)
from sltn.fol.term import (
    Constant,
    FunctionApplication,
    StructuralVariable,
    Term,
    TermAxisSelect,
    Variable,
)
from sltn.interpretation import Interpretation, Logic
from sltn.interpretation.core.tensor import Axis, Tensor
from sltn.interpretation.core.type import (
    Bool,
    Complex,
    Int,
    PositiveReal,
    Real,
    Type,
    categorical_type,
    product_type,
    unit_type,
)
from sltn.signature import (
    ConstantSymbol,
    Definition,
    Dimension,
    FunctionSymbol,
    PredicateSymbol,
    Signature,
    Sort,
    StructuralRelationSymbol,
    StructuralVariableSymbol,
    Symbol,
    VariableSymbol,
)
from sltn.tools.optim import kb_backward, kb_describe, kb_eval

__all__ = [  # noqa: RUF022 -- grouped by topic, as in the comments below
    "__version__",
    # Core
    "Tensor",
    "Axis",
    "Type",
    "Real",
    "Bool",
    "Int",
    "PositiveReal",
    "Complex",
    "categorical_type",
    "product_type",
    "unit_type",
    # Signature
    "Symbol",
    "Sort",
    "Dimension",
    "ConstantSymbol",
    "VariableSymbol",
    "FunctionSymbol",
    "PredicateSymbol",
    "StructuralVariableSymbol",
    "StructuralRelationSymbol",
    "Definition",
    "Signature",
    # Interpretation
    "Interpretation",
    "Logic",
    # Formulas
    "Formula",
    "TermFormula",
    "FormulaAxisSelect",
    "FormulaTerm",
    "AtomicFormula",
    "And",
    "Or",
    "Not",
    "Implies",
    "Equivalent",
    "Forall",
    "Exists",
    "Count",
    "KB",
    "StructuralRelation",
    # Terms
    "Term",
    "Variable",
    "Constant",
    "StructuralVariable",
    "FunctionApplication",
    "TermAxisSelect",
    # Training utilities
    "kb_backward",
    "kb_describe",
    "kb_eval",
]

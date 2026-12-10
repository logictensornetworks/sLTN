"""
sltn.interpretation.operators — Fuzzy logic operator library.

Provides base classes and concrete implementations for connectives and
aggregation operators used by :class:`~sltn.interpretation.Logic` and
:class:`~sltn.interpretation.Interpretation`.

Connectives:
  - :mod:`.conjunction`  — And: AndMin, AndProd, AndAczelAlsina, AndPMean, AndCos, AndLuk
  - :mod:`.disjunction`  — Or: OrMax, OrProbSum, OrAczelAlsina, OrLuk, OrDual (¬(¬A ∧ ¬B) from any And/Not),
                           and XOrClassical
  - :mod:`.negation`     — Not: NotStandard, NotGodel
  - :mod:`.implication`  — Implies: ImpliesKleeneDienes, ImpliesGodel, ImpliesReichenbach,
                           ImpliesGoguen, ImpliesLuk, ImpliesDual (¬(A ∧ ¬B) from any And/Not);
                           equivalence: Equiv
  - :mod:`.equality`     — equalities between values of a type: EqualityLaplacian,
                           EqualityGaussian, EqualitySimplexCosine, EqualityCosine,
                           EqualityLukasiewicz, EqualityCrisp, EqualityRatio

Aggregation:
  - :mod:`.aggregator`   — AggregMin, AggregMax, AggregGeometricMean, AggregPMean, AggregPMeanError,
                           AggregProd, AggregProbSum, AggregAczelAlsina, AggregAczelAlsinaDual,
                           AggregDual, AggregGenerated, AggregLuk, AggregYager,
                           AggregSchweizerSklar
  - :mod:`.counting`     — counting quantifiers: CountGodel, CountProbabilistic, CountLukasiewicz
                           (CountingSemantics)
"""
from __future__ import annotations

from .aggregator import (
    AggregAczelAlsina,
    AggregAczelAlsinaDual,
    AggregDual,
    AggregGenerated,
    AggregGeometricMean,
    AggregLuk,
    AggregMax,
    AggregMin,
    AggregPMean,
    AggregPMeanError,
    AggregProbSum,
    AggregProd,
    AggregSchweizerSklar,
    AggregYager,
)
from .base import (
    AggregationOperator,
    BinaryConnectiveOperator,
    ConnectiveOperator,
    UnaryConnectiveOperator,
)
from .conjunction import (
    AndAczelAlsina,
    AndCos,
    AndLuk,
    AndMin,
    AndPMean,
    AndProd,
)
from .counting import (
    CountGodel,
    CountingSemantics,
    CountLukasiewicz,
    CountProbabilistic,
)
from .disjunction import (
    OrAczelAlsina,
    OrDual,
    OrLuk,
    OrMax,
    OrProbSum,
    XOrClassical,
)
from .equality import (
    EqualityCosine,
    EqualityCrisp,
    EqualityGaussian,
    EqualityLaplacian,
    EqualityLukasiewicz,
    EqualityRatio,
    EqualitySimplexCosine,
)
from .implication import (
    Equiv,
    ImpliesDual,
    ImpliesGodel,
    ImpliesGoguen,
    ImpliesKleeneDienes,
    ImpliesLuk,
    ImpliesReichenbach,
)
from .negation import (
    NotGodel,
    NotStandard,
)
from .utils import DEFAULT_CLASSICAL_THRESHOLD, DEFAULT_EPS, DEFAULT_STABLE, pi_0

__all__ = [
    "DEFAULT_CLASSICAL_THRESHOLD",
    "DEFAULT_EPS",
    "DEFAULT_STABLE",
    "AggregAczelAlsina",
    "AggregAczelAlsinaDual",
    "AggregDual",
    "AggregGenerated",
    "AggregGeometricMean",
    "AggregLuk",
    "AggregMax",
    "AggregMin",
    "AggregPMean",
    "AggregPMeanError",
    "AggregProbSum",
    "AggregProd",
    "AggregSchweizerSklar",
    "AggregYager",
    "AggregationOperator",
    "AndAczelAlsina",
    "AndCos",
    "AndLuk",
    "AndMin",
    "AndPMean",
    "AndProd",
    "BinaryConnectiveOperator",
    "ConnectiveOperator",
    "CountGodel",
    "CountLukasiewicz",
    "CountProbabilistic",
    "CountingSemantics",
    "EqualityCosine",
    "EqualityCrisp",
    "EqualityGaussian",
    "EqualityLaplacian",
    "EqualityLukasiewicz",
    "EqualityRatio",
    "EqualitySimplexCosine",
    "Equiv",
    "ImpliesDual",
    "ImpliesGodel",
    "ImpliesGoguen",
    "ImpliesKleeneDienes",
    "ImpliesLuk",
    "ImpliesReichenbach",
    "NotGodel",
    "NotStandard",
    "OrAczelAlsina",
    "OrDual",
    "OrLuk",
    "OrMax",
    "OrProbSum",
    "UnaryConnectiveOperator",
    "XOrClassical",
    "pi_0",
]

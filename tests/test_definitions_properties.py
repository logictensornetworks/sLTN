"""Hygiene of the expansion of definitions, checked on random definitions and calls.

Each case is a random definition and a random call. The body is rendered twice, with
two different sets of names for its local binders, and both versions are parsed and
evaluated. Two properties must hold:

1. No capture: the argument of a parameter used in the body (its name, if the parameter
   has axes in the head, and all its free names otherwise) and the name that the call
   gives to a head axis free in the body stay free in the parsed call.
2. Local names do not matter: both versions have the same free variables and axes, and
   the same denotation.
"""
import random
import warnings

import torch

from sltn import Interpretation, Signature, Type
from sltn.fol.walk import _free_names as _free
from sltn.parse.parser import parse_raw

# Names of local binders: the first set meets names used by the calls (t5, t51, w1). An
# individual variable takes its data from its base (w1 and w7 from w), so the second set
# keeps the bases; structural variables carry no data, so any names over T will do.
_LOCALS = [{"struct": ["t5", "t51", "u", "u1"], "ind": ["w1", "q", "w"]},
           {"struct": ["v", "v1", "v2", "v3"], "ind": ["w7", "q7", "w8"]}]
_CALL_AXES = ["t", "t1", "t5", "t51", "s", "u", "u1"]


def _signature() -> Signature:
    sig = Signature("random")
    sig.sort("S")
    sig.dimension("T")
    for name in ["t", "s", "u", "v"]:
        sig.structural_variable(name, "T")
    sig.variable("x", "S", dims=["T"])
    sig.variable("y", "S", dims=["T"])
    for name in ["z", "w", "q"]:
        sig.variable(name, "S")
    sig.predicate("P", ["S"])
    sig.predicate("R", ["S", "S"])
    sig.structural_relation("nx", ["T", "T"])
    return sig


def _interpretation(sig: Signature) -> Interpretation:
    g = torch.Generator().manual_seed(0)
    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    interp["x"], interp["y"] = torch.rand(2, 3, 1, generator=g), torch.rand(2, 3, 1, generator=g)
    for name in ["z", "w", "q"]:
        interp[name] = torch.rand(2, 1, generator=g)
    interp["P"] = lambda a: torch.sigmoid(3 * a - 1)
    interp["R"] = lambda a, b: torch.sigmoid(3 * (a - b))
    interp["nx"] = torch.diag(torch.ones(2), 1)
    return interp


def _random_case(rng: random.Random):
    """A head, a body with slots ``{0}``, ``{1}``, … for its local binders and their kinds,
    and the arguments of a call."""
    params = {"a": "t"} | {p: ax for p, ax in [("b", "s"), ("phi", ""), ("c", "")]
                           if rng.random() < 0.5}
    kinds: list[str] = []

    def local(kind: str) -> str:
        kinds.append(kind)
        return f"{{{len(kinds) - 1}}}"

    def formula(depth: int, axes: list[str], inds: list[str]) -> str:
        if depth == 0 or rng.random() < 0.3:
            atoms = [f"P(a[{rng.choice(axes)}])"]
            if len(axes) > 1:   # repeated arguments, nx(t, t), are not supported (FUTURE_WORK.md)
                atoms.append("nx({}, {})".format(*rng.sample(axes, 2)))
            atoms += ["phi"] if "phi" in params else []
            atoms += [f"P(b[{rng.choice(axes)}])"] if "b" in params else []
            atoms += [f"R(c, {rng.choice(['c', *inds])})"] if "c" in params else []
            atoms += [f"R({i}, {i})" for i in inds[-1:]]
            return rng.choice(atoms)
        sub = lambda a=axes, i=inds: formula(depth - 1, a, i)
        match rng.choice(["and", "implies", "not", "struct", "ind"]):
            case "and":
                return f"({sub()} & {sub()})"
            case "implies":
                return f"({sub()} -> {sub()})"
            case "not":
                return f"~{sub()}"
            case "struct":
                v = local("struct")
                return f"(exists {v}: {sub([*axes, v])})"
            case _:
                v = local("ind")
                return f"(forall {v}: {sub(axes, [*inds, v])})"

    heads = [h for h in ["t", "s"] if h in params.values()]
    body = formula(3, heads, [])
    head = [f"{p}[{ax}]" if ax else p for p, ax in params.items()]
    args = []
    head_names = rng.sample(_CALL_AXES, 2)   # distinct, so that nx(t, s) stays nx with two axes
    for p, ax in params.items():
        if ax:
            args.append(f"{rng.choice(['x', 'y'])}[{head_names[ax == 's']}]")
        elif p == "phi":
            args.append(f"(P(x[{rng.choice(_CALL_AXES)}]) & R({rng.choice(['z', 'w', 'q'])}, w))")
        else:
            args.append(rng.choice(["z", "w", "w1", "q"]))
    return params, head, body, kinds, args


def _render(body: str, kinds: list[str], names: dict[str, list[str]]) -> str:
    seen = {"struct": 0, "ind": 0}
    slots = []
    for kind in kinds:
        slots.append(names[kind][seen[kind] % len(names[kind])])
        seen[kind] += 1
    return body.format(*slots)


def _must_stay_free(params: dict[str, str], body: str, args: list[str], sig: Signature) -> set[str]:
    """What property 1 requires to stay free, read from the raw body and arguments."""
    body_free = _free(parse_raw(body, sig, "any"))
    must = set()
    for (p, axis), arg in zip(params.items(), args, strict=True):
        if p not in body_free:          # the parameter is not used
            continue
        raw = parse_raw(arg, sig, "any")
        if not axis:
            must |= _free(raw)
            continue
        must.add(raw.name)
        if axis in body_free:
            must.add(raw.axis_annotations[0])
    return must


def test_expansion_is_hygienic_on_random_definitions():
    rng = random.Random(0)
    accepted, failures = 0, []
    for case in range(300):
        params, head, body, kinds, args = _random_case(rng)
        call = f"D({', '.join(args)})"
        results = []
        for names in _LOCALS:
            sig = _signature()
            source = _render(body, kinds, names)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sig.define("D", head, source)
                    phi = sig.parse(call)
            except (ValueError, TypeError, NameError):
                break
            results.append((source, phi, _interpretation(sig)(phi)))
        if len(results) < 2:
            continue
        accepted += 1
        (src, phi, val), (_, phi2, val2) = results
        free = phi.free_variables | phi.free_structural_variables
        lost = _must_stay_free(params, src, args, sig) - free
        if lost:
            failures.append(f"case {case}: D({head}) := {src}, {call} captures {lost}: {phi}")
        if (free != phi2.free_variables | phi2.free_structural_variables
                or val.axis_names != val2.axis_names
                or not torch.allclose(val.value, val2.value)):
            failures.append(f"case {case}: the names of the local binders change {call}: {phi} / {phi2}")
    assert not failures, "\n".join(failures[:5])
    assert accepted >= 100, f"only {accepted} random cases passed the checks"

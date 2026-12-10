"""Tests for Interpretation: grounding, evaluation, logic, copy, device."""
import pytest
import torch
from torch import nn

import sltn.interpretation.operators as fuzzy_ops
from sltn import Bool, Interpretation, Real, Signature, Tensor, Type
from sltn.interpretation import Logic

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_sig():
    sig = Signature("demo")
    S = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S", "S"])
    sig.variable("x", S)
    sig.variable("y", S)
    sig.constant("c", S)
    return sig


@pytest.fixture
def simple_interp(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    interp[sig.sorts["S"]] = Real
    interp[sig.variables["x"]] = torch.rand(5, 1)
    interp[sig.variables["y"]] = torch.rand(4, 1)
    interp[sig.constants["c"]] = torch.rand(1)
    interp[sig.predicates["P"]] = lambda v: torch.sigmoid(v)
    interp[sig.predicates["Q"]] = lambda a, b: torch.sigmoid(a * b)
    return interp


# ---------------------------------------------------------------------------
# Binding
# ---------------------------------------------------------------------------

def test_ground_and_getitem(simple_sig, simple_interp):
    sig = simple_sig
    val = simple_interp[sig.predicates["P"]]
    assert callable(val)


def test_setitem_shorthand(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    fn = lambda v: torch.sigmoid(v)
    interp[sig.predicates["P"]] = fn
    assert interp[sig.predicates["P"]] is fn


def test_getitem_missing_raises(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    with pytest.raises(KeyError):
        _ = interp[sig.predicates["P"]]


def test_ground_returns_self(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    result = interp.ground(sig.predicates["P"], lambda v: v)
    assert result is interp


# ---------------------------------------------------------------------------
# Formula evaluation
# ---------------------------------------------------------------------------

def test_eval_atomic(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("P(x)")
    result = simple_interp(phi)
    assert isinstance(result, Tensor)
    assert result.value.shape[0] == 5  # batch dim matches x


def test_eval_forall(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("forall x: P(x)")
    result = simple_interp(phi)
    assert result.value.shape == torch.Size([1])


def test_eval_exists(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("exists x: P(x)")
    result = simple_interp(phi)
    assert result.value.shape == torch.Size([1])


def test_eval_and(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("P(x) & P(x)")
    result = simple_interp(phi)
    assert result.value.shape[0] == 5


def test_eval_implies(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("P(x) -> P(x)")
    result = simple_interp(phi)
    # the default implication is Reichenbach: a -> a = 1 - a + a*a, not 1
    a = simple_interp("P(x)").value
    assert torch.allclose(result.value, 1 - a + a * a, atol=1e-5)


def test_eval_not(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("not P(x)")
    result = simple_interp(phi)
    assert result.value.shape[0] == 5


def test_eval_string_formula(simple_sig, simple_interp):
    result = simple_interp("forall x: P(x)")
    assert isinstance(result, Tensor)


def test_eval_missing_variable_raises(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    # P is not bound
    phi = sig.parse("P(x)")
    with pytest.raises((RuntimeError, ValueError)):
        interp(phi)


# ---------------------------------------------------------------------------
# Logic
# ---------------------------------------------------------------------------

def test_logic_default_operators(simple_interp):
    logic = simple_interp.logic
    assert logic.And is not None
    assert logic.Forall is not None
    assert logic.SatAgg is not None


def test_logic_setter_fills_defaults():
    sig = Signature("s")
    interp = Interpretation(sig)
    interp.logic = Logic(And=fuzzy_ops.AndMin())
    assert isinstance(interp.logic.And, fuzzy_ops.AndMin)
    assert interp.logic.Forall is not None  # defaults filled in


def test_logic_derives_connectives_from_and_not():
    """When And and Not are both set, Or/Implies/Equiv are derived classically."""
    and_op = fuzzy_ops.AndProd(stable=True, eps=1e-10)
    not_op = fuzzy_ops.NotStandard()
    logic = Logic(And=and_op, Not=not_op).with_defaults()

    assert isinstance(logic.Or, fuzzy_ops.OrDual)
    assert logic.Or.and_op is and_op
    assert logic.Or.neg_op is not_op

    assert isinstance(logic.Implies, fuzzy_ops.ImpliesDual)
    assert logic.Implies.and_op is and_op
    assert logic.Implies.neg_op is not_op

    assert isinstance(logic.Equiv, fuzzy_ops.Equiv)
    assert logic.Equiv.and_op is and_op
    assert logic.Equiv.implies_op is logic.Implies


def test_logic_field_mutation(simple_interp):
    simple_interp.logic.Forall = fuzzy_ops.AggregPMean(p=4)
    assert isinstance(simple_interp.logic.Forall, fuzzy_ops.AggregPMean)


@pytest.mark.parametrize("key, field", [
    ("∧", "And"), ("&", "And"), ("and", "And"), ("~", "Not"), ("=>", "Implies"),
    ("<->", "Equiv"), ("∀", "Forall"), ("exists", "Exists"), ("SatAgg", "SatAgg"),
])
def test_logic_simple_keys(key, field):
    logic = Logic().with_defaults()
    assert logic[key] is getattr(logic, field)


def test_logic_struct_keys_without_signature():
    logic = Logic()
    op = fuzzy_ops.AggregMin()
    logic["∀, t"] = op
    assert logic["forall,t"] is op
    assert logic.StructAgg == {"t": {"forall": op}}
    # Without an entry, the default of the dimension: Aczél–Alsina, p = 2 without a signature.
    assert isinstance(logic["∃,t"], fuzzy_ops.AggregAczelAlsinaDual) and logic["∃,t"].p == 2
    with pytest.raises(KeyError, match="Unknown quantifier"):
        logic["some,t"]
    with pytest.raises(KeyError, match="Unknown logic operator"):
        logic["xor"]


@pytest.mark.parametrize("args, kwargs", [
    (("cpu",), {}), ((torch.device("cpu"),), {}), ((), {"device": "cpu"}),
    ((torch.zeros(1),), {}), (("cpu", torch.float64), {}),
])
def test_to_remembers_device(simple_sig, args, kwargs):
    interp = Interpretation(simple_sig)
    assert interp.to(*args, **kwargs) is interp
    assert interp.device == torch.device("cpu")


def test_to_dtype_only_keeps_device(simple_sig):
    interp = Interpretation(simple_sig)
    interp.to(torch.float64)
    assert interp.device is None


# ---------------------------------------------------------------------------
# Copy
# ---------------------------------------------------------------------------

def test_copy_shares_tensors(simple_interp, simple_sig):
    copy = simple_interp.copy()
    sig = simple_sig
    orig_x = simple_interp[sig.variables["x"]]
    copy_x = copy[sig.variables["x"]]
    assert isinstance(orig_x, torch.Tensor) and isinstance(copy_x, torch.Tensor)
    # A shallow copy() must share the underlying tensor storage (same identity).
    assert orig_x.data_ptr() == copy_x.data_ptr()


def test_deepcopy_clones_tensors(simple_interp, simple_sig):
    deep = simple_interp.deepcopy()
    sig = simple_sig
    orig = simple_interp[sig.variables["x"]]
    copy = deep[sig.variables["x"]]
    assert isinstance(orig, torch.Tensor) and isinstance(copy, torch.Tensor)
    # A deepcopy() must clone the underlying tensor storage (different identity).
    assert orig.data_ptr() != copy.data_ptr()


def test_copies_keep_the_settings_of_default_structural_quantifiers(simple_sig, simple_interp):
    simple_sig.dimension("T")
    simple_interp.logic["∀,T"].p = 4
    assert simple_interp.copy().logic["∀,T"].p == 4
    assert simple_interp.with_updates().logic["∀,T"].p == 4
    assert simple_interp.deepcopy().logic["∀,T"].p == 4


def test_deepcopy_clones_the_logic_operators(simple_interp):
    deep = simple_interp.deepcopy()
    assert deep.logic.Forall is not simple_interp.logic.Forall
    assert deep.logic._signature is simple_interp.signature
    deep.logic.Forall.p = 7
    assert simple_interp.logic.Forall.p == 2
    assert torch.equal(deep("forall x: P(x)").value.detach(),
                       simple_interp.with_updates(logic=Logic(Forall=fuzzy_ops.AggregPMeanError(p=7)))(
                           "forall x: P(x)").value.detach())


def test_classical_threshold_keeps_the_dtype(simple_sig, simple_interp):
    interp = simple_interp.with_updates(logic=Logic.classical())
    interp[simple_sig.variables["x"]] = torch.rand(5, 1, dtype=torch.float64)
    assert interp("P(x)").value.dtype == torch.float64


def test_sum_form_quantifier_over_an_empty_batch(simple_sig, simple_interp):
    interp = simple_interp.with_updates(logic=Logic(Forall=fuzzy_ops.AggregLuk()))
    interp[simple_sig.variables["x"]] = torch.rand(0, 1)
    assert interp("forall y: (P(x) & P(y))").value.shape == (0, 1)


# ---------------------------------------------------------------------------
# with_updates
# ---------------------------------------------------------------------------

def test_with_updates_overrides_grounding(simple_sig, simple_interp):
    sig = simple_sig
    new_x = torch.rand(3, 1)
    updated = simple_interp.with_updates(**{sig.variables["x"].name: new_x})
    # The updated interpretation has the new x
    val = updated[sig.variables["x"]]
    assert isinstance(val, torch.Tensor) and val.shape[0] == 3


def test_with_updates_accepts_overrides_dict_and_logic(simple_sig, simple_interp):
    from sltn.interpretation import Logic
    sig = simple_sig
    simple_interp[sig.predicates["P"]] = lambda v: torch.full((v.shape[0], 1), 0.6)
    new_x = torch.ones(3, 1)

    crisp = simple_interp.with_updates({sig.variables["x"]: new_x}, logic=Logic.classical())
    assert crisp.logic._threshold == fuzzy_ops.DEFAULT_CLASSICAL_THRESHOLD
    assert crisp("forall x: P(x)").value.item() == 1.0

    strict_crisp = simple_interp.with_updates(logic=Logic.classical(threshold=0.75))
    assert strict_crisp("forall x: P(x)").value.item() == 0.0

    fuzzy_godel = simple_interp.with_updates(logic=Logic.classical(threshold=None))
    assert fuzzy_godel("forall x: P(x)").value.item() == pytest.approx(0.6)

    # Original interpretation is unchanged.
    assert simple_interp.logic._threshold is None
    assert not hasattr(simple_interp, "classical")
    assert not hasattr(simple_interp, "classical_threshold")


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------

def test_parameters_yields_module_params(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    net = nn.Linear(1, 1)
    interp[sig.predicates["P"]] = net
    params = list(interp.parameters())
    assert len(params) == 2  # weight + bias


def test_parameters_empty_when_no_modules(simple_sig):
    sig = simple_sig
    interp = Interpretation(sig)
    interp[sig.predicates["P"]] = lambda v: torch.sigmoid(v)
    params = list(interp.parameters())
    assert params == []


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def test_cache_produces_same_result(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("forall x: P(x)")
    r1 = simple_interp(phi)
    r2 = simple_interp(phi)
    assert torch.allclose(r1.value, r2.value)


def test_cache_toggle(simple_sig, simple_interp):
    sig = simple_sig
    phi = sig.parse("P(x)")
    simple_interp.use_cache = False
    r1 = simple_interp(phi)
    simple_interp.use_cache = True
    r2 = simple_interp(phi)
    assert torch.allclose(r1.value, r2.value)


def test_function_call_uses_bool_sort_fallback_type():
    sig = Signature("demo_fn")
    image = sig.sort("Image")
    if "Bool" not in sig._sorts:
        sig.sort("Bool")
    digit = sig.dimension("Digit")
    sig.structural_variable("d", digit)
    sig.variable("w", image)
    sig.function("mnist", ["Image"], "Bool", output_dims=[digit])

    interp = Interpretation(sig)
    interp["Image"] = Real
    interp["w"] = torch.rand(4, 1)
    interp["mnist"] = nn.Sequential(nn.Linear(1, 10), nn.Sigmoid())

    result = interp("mnist(w)[d]")
    assert isinstance(result, Tensor)
    assert result.domain_type == Bool
    assert "d" in result.axis_names


def test_function_call_without_output_type_raises_clear_error():
    sig = Signature("demo_fn_missing_type")
    image = sig.sort("Image")
    score = sig.sort("Score")
    sig.variable("w", image)
    sig.function("f", ["Image"], "Score")

    interp = Interpretation(sig)
    interp["Image"] = Real
    interp["w"] = torch.rand(3, 1)
    interp["f"] = nn.Linear(1, 1)

    with pytest.raises(ValueError, match="has no output type"):
        interp("f(w)")


def test_formula_axis_select_matches_tensor_select():
    sig = Signature("demo_axis_select")
    S = sig.sort("S")
    T = sig.dimension("T")
    sig.structural_variable("t", T)
    sig.predicate("P", ["S"], input_dims=[T], output_dims=[T])
    sig.variable("x", S, dims=[T])

    interp = Interpretation(sig)
    interp["S"] = Type("S", shape=(1,), axis_names=["feat"])
    interp["x"] = torch.rand(5, 3, 1)
    interp["P"] = lambda v: v

    selected_inline = interp("(P(x[t])[t] & P(x[t])[t])[t=0]")
    selected_after = interp("P(x[t])[t] & P(x[t])[t]").select("t", 0)

    assert torch.allclose(selected_inline.value, selected_after.value)


def test_cache_skips_redundant_evaluations():
    """Cache must evaluate a shared sub-formula exactly once per interp() call.
    Formula:  (P(x) & P(x)) or (P(x) & P(x))
    P(x) appears four times in the AST, but all four nodes have the same
    repr and the same assignment.  With caching, P(x) should be evaluated
    once; without caching, four times.
    """
    sig = Signature("cache_test")
    S   = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.variable("x", S)
    call_count = [0]
    def counting_P(v):
        call_count[0] += 1
        return torch.sigmoid(v)
    interp = Interpretation(sig)
    interp["S"]   = Real
    interp["x"]   = torch.rand(5, 1)
    interp["P"]   = counting_P
    phi = sig.parse("(P(x) & P(x)) or (P(x) & P(x))")
    # With cache
    call_count[0] = 0
    interp.use_cache = True
    interp(phi)
    calls_with_cache = call_count[0]
    # Without cache
    call_count[0] = 0
    interp.use_cache = False
    interp(phi)
    calls_without_cache = call_count[0]
    assert calls_with_cache < calls_without_cache, (
        f"Cache did not reduce evaluations: {calls_with_cache} vs {calls_without_cache}"
    )


def _counting_interp():
    sig = Signature("cache_kb")
    S = sig.sort("S")
    sig.predicate("P", ["S"])
    sig.predicate("R", ["S", "S"])
    sig.variable("x", S)
    sig.variable("y", S)
    calls = [0]
    def counting_P(v):
        calls[0] += 1
        return torch.sigmoid(v)
    interp = Interpretation(sig)
    interp["S"] = Real
    interp["x"] = torch.rand(4, 1)
    interp["y"] = torch.rand(4, 1)
    interp["P"] = counting_P
    interp["R"] = lambda a, b: torch.sigmoid(a - 2 * b)
    return sig, interp, calls


def test_cache_shares_subformulas_across_quantifiers():
    sig, interp, calls = _counting_interp()
    kb = sig.parse("{forall x: P(x), exists x: P(x), forall x: (P(x) -> P(x))}")
    interp.use_cache = False
    expected = interp(kb).value
    assert calls[0] == 4
    calls[0] = 0
    interp.use_cache = True
    assert torch.allclose(interp(kb).value, expected)
    assert calls[0] == 1


def test_cache_distinguishes_diagonal_from_product():
    sig, interp, _ = _counting_interp()
    phi = sig.parse("(forall (x, y): R(x, y)) & (forall x, y: R(x, y)) & (forall (x, y): R(x, y))")
    interp.use_cache = False
    expected = interp(phi).value
    interp.use_cache = True
    assert torch.allclose(interp(phi).value, expected)

def test_float64_data_through_a_real_sorted_function():
    # Real-sorted functions preserve float64 tensor dtypes.
    sig = Signature("f64")
    sig.sort("Img"); sig.sort("Scalar")
    sig.variable("x", "Img")
    sig.function("f", ["Img"], "Scalar")
    sig.predicate("P", ["Scalar"])
    interp = Interpretation(sig)
    interp["Img"] = Type("Img", shape=(2,), axis_names=["feat"])
    interp["Scalar"] = Real
    interp["x"] = torch.rand(4, 2, dtype=torch.float64)
    interp["f"] = lambda a: a.sum(-1, keepdim=True)
    interp["P"] = lambda a: torch.sigmoid(a)
    out = interp("P(f(x))")
    assert out.value.dtype == torch.float64
    assert out.value.shape == (4, 1)


def test_logic_reused_across_interpretations_does_not_share_struct_agg():
    # Each Interpretation receives an independent copy of StructAgg.
    sig = Signature("shared_logic")
    sig.dimension("T")
    sig.structural_variable("t", "T")
    L = Logic(StructAgg={"T": {"forall": fuzzy_ops.AggregPMeanError(p=2)}})
    i1 = Interpretation(sig, logic=L)
    i2 = Interpretation(sig)
    i2.logic = L
    i1.logic["forall,t"] = fuzzy_ops.AggregMin()
    assert isinstance(i1.logic["forall,T"], fuzzy_ops.AggregMin)
    assert isinstance(i2.logic["forall,T"], fuzzy_ops.AggregPMeanError)
    assert isinstance(L.StructAgg["T"]["forall"], fuzzy_ops.AggregPMeanError)
    # an operator changed on one interpretation does not affect the other or L
    i1.logic["exists,T"] = fuzzy_ops.AggregMax()
    assert isinstance(i2.logic["exists,T"], fuzzy_ops.AggregAczelAlsinaDual)
    assert "exists" not in L.StructAgg["T"]


def test_logic_repr_prints_symbol_struct_agg_keys_correctly():
    # Logic.__repr__ renders both Unicode and keyword quantifier keys accurately.
    L = Logic(StructAgg={"T": {"∀": fuzzy_ops.AggregMin(), "exists": fuzzy_ops.AggregMax()}})
    r = repr(L)
    assert "(∀, T) : AggregMin" in r
    assert "(∃, T) : AggregMax" in r


def test_logic_keys_accept_every_parser_spelling():
    L = Logic().with_defaults()
    assert L["⇒"] is L["->"] is L.Implies
    assert L["⇔"] is L["iff"] is L.Equiv
    L2 = Logic(StructAgg={"T": {"∀": fuzzy_ops.AggregMin()}})
    assert L2.StructAgg == {"T": {"forall": L2["forall,T"]}}
    with pytest.raises(ValueError, match="twice"):
        Logic(StructAgg={"T": {"∀": fuzzy_ops.AggregMin(), "forall": fuzzy_ops.AggregMax()}})


def test_equiv_default_uses_user_set_implies():
    # Default Equiv derives its implication from a user-supplied Logic.Implies.
    L = Logic(Implies=fuzzy_ops.ImpliesReichenbach()).with_defaults()
    assert isinstance(L.Equiv.implies_op, fuzzy_ops.ImpliesReichenbach)
    a, b = torch.tensor([0.9, 0.2, 0.6]), torch.tensor([0.3, 0.8, 0.6])
    expected = L.And(L.Implies(a, b), L.Implies(b, a))
    assert torch.allclose(L.Equiv(a, b), expected)
    assert torch.allclose(L.Equiv(a, b), torch.tensor([0.359, 0.346, 0.578]), atol=1e-3)
    # with nothing set, <-> still uses the default implication (Reichenbach)
    assert isinstance(Logic().with_defaults().Equiv.implies_op, fuzzy_ops.ImpliesReichenbach)


def test_default_implication_is_reichenbach():
    # The default implication is Reichenbach (1 - a + a*b), which provides
    # non-zero gradients in `a` even when the consequent `b` is 0.
    L = Logic().with_defaults()
    assert isinstance(L.Implies, fuzzy_ops.ImpliesReichenbach)
    assert L.Implies.stable

    a = torch.tensor([0.9, 0.2, 0.6, 0.3], requires_grad=True)
    b = torch.tensor([0.3, 0.8, 0.6, 0.0])
    assert torch.allclose(L.Implies(a, b), 1 - a + a * b, atol=1e-5)
    # a -> 0 = 1 - a, with a gradient in a
    L.Implies(a, b)[3].backward()
    assert a.grad[3] < 0

    # <-> with a crisp 0: (a -> 0) & (0 -> a) = 1 - a
    x = torch.tensor([0.2, 0.7])
    assert torch.allclose(L.Equiv(x, torch.zeros(2)), 1 - x, atol=1e-5)

    # the same default through an Interpretation
    sig = Signature("t")
    sig.sort("S")
    sig.variable("x", "S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    interp["x"] = torch.tensor([[0.9], [0.2]])
    interp["P"] = lambda v: v
    interp["Q"] = lambda v: torch.full_like(v, 0.5)
    expected = torch.tensor([[1 - 0.9 + 0.9 * 0.5], [1 - 0.2 + 0.2 * 0.5]])
    assert torch.allclose(interp("P(x) -> Q(x)").value, expected, atol=1e-5)


def test_logic_stable_and_eps_drive_defaults_and_survive_setter():
    import sltn
    from sltn.interpretation import Logic
    interp = sltn.Interpretation(sltn.Signature("s"))
    interp.logic = Logic(And=fuzzy_ops.AndMin(), stable=False, eps=1e-3)
    lg = interp.logic
    assert (lg.stable, lg.eps) == (False, 1e-3)
    assert lg.Implies.stable is False and lg.Implies.eps == 1e-3
    assert lg.Forall.stable is False and lg.SatAgg.stable is False
    assert isinstance(lg.And, fuzzy_ops.AndMin)
    assert interp.copy().logic.stable is False


def test_logic_with_defaults_overrides_take_precedence():
    from sltn.interpretation import Logic
    lg = Logic(stable=True).with_defaults(stable=False)
    assert lg.stable is False and lg.Or.stable is False
    assert Logic().stable is fuzzy_ops.DEFAULT_STABLE


# ---------------------------------------------------------------------------
# Guards built with connectives
#
# The aggregators count every entry with a weight above 0 as inside the guard.
# The stable operators keep truth values exact, so a guard written as
# `A(d) & B(d)` is 0 where it is false and leaves those entries out, and a
# guard false everywhere gives the empty quantifier.
# ---------------------------------------------------------------------------

def _guard_sig():
    """A dimension D with two disjoint relations A, B (A & B is never true) and their product AB."""
    sig = Signature("guards")
    sig.sort("R")
    sig.dimension("D")
    sig.structural_variable("d", "D")
    sig.constant("c", "R", dims=["D"])
    sig.predicate("P", ["R"])
    for name in ("A", "B", "AB"):
        sig.structural_relation(name, ["D"])
    return sig


def _guard_interp(sig, logic, forall, exists):
    interp = Interpretation(sig, logic=logic)
    interp.logic["∀,D"] = forall
    interp.logic["∃,D"] = exists
    interp["R"] = Type("r", shape=(1,))
    interp["P"] = lambda v: v
    interp["c"] = torch.tensor([[1.0], [0.0], [0.0], [0.0]])  # P true on d = 0 only
    interp["A"] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    interp["B"] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    interp["AB"] = torch.zeros(4)
    return interp


@pytest.mark.parametrize("logic", [
    lambda: Logic().with_defaults(),
    lambda: Logic(And=fuzzy_ops.AndLuk()).with_defaults(),
], ids=["product", "lukasiewicz"])
@pytest.mark.parametrize("forall, exists", [
    (fuzzy_ops.AggregPMeanError(p=4), fuzzy_ops.AggregPMean(p=4)),
    (fuzzy_ops.AggregMin(), fuzzy_ops.AggregMax()),
], ids=["pmeans", "min-max"])
def test_empty_compound_guard_is_empty(logic, forall, exists):
    # `A(d) & B(d)` is false everywhere: as for the precomputed relation AB,
    # forall is vacuously true and exists is false.
    sig = _guard_sig()
    interp = _guard_interp(sig, logic(), forall, exists)
    for q, expected in (("∀", 1.0), ("∃", 0.0)):
        compound = interp(sig.parse(f"{q} d | (A(d) & B(d)): P(c[d])")).value.item()
        precomputed = interp(sig.parse(f"{q} d | AB(d): P(c[d])")).value.item()
        assert compound == pytest.approx(expected, abs=1e-5)
        assert compound == pytest.approx(precomputed, abs=1e-6)


def test_compound_guard_excludes_entries_for_max():
    # "Are there two different red objects?" in two scenes of 3 objects, all
    # present: scene 0 has one red object, scene 1 two. The guard
    # `Pr(x[o]) & Pr(x[o1]) & neq(o, o1)` must exclude an object paired with
    # itself, so scene 0 gives about 0, not 1.
    sig = Signature("scenes")
    sig.sort("V")
    sig.dimension("O")
    sig.structural_variable("o", "O")
    sig.structural_relation("neq", ["O", "O"])
    sig.variable("x", "V", dims=["O"])
    sig.predicate("Red", ["V"])
    sig.predicate("Pr", ["V"])
    interp = Interpretation(sig, logic=Logic().with_defaults())
    interp.logic["∃,O"] = fuzzy_ops.AggregMax()
    interp["V"] = Type("v", shape=(2,))
    interp["Red"] = lambda v: v[..., :1]
    interp["Pr"] = lambda v: v[..., 1:]
    interp["neq"] = 1 - torch.eye(3)
    interp["x"] = torch.tensor([[[1., 1.], [0., 1.], [0., 1.]],
                                [[1., 1.], [1., 1.], [0., 1.]]])
    phi = sig.parse("∃ o, o1 | Pr(x[o]) & Pr(x[o1]) & neq(o, o1): (Red(x[o]) & Red(x[o1]))")
    got = interp(phi).value.flatten()
    assert got[0].item() < 1e-5
    assert got[1].item() == pytest.approx(1.0, abs=1e-5)


def test_empty_compound_guard_with_first_order_quantifier():
    sig = Signature("fo")
    sig.sort("S")
    sig.variable("x", "S")
    for name in ("A", "B", "P"):
        sig.predicate(name, ["S"])
    interp = Interpretation(sig, logic=Logic().with_defaults())
    interp["S"] = Type("s", shape=(3,))
    interp["x"] = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    interp["A"] = lambda v: v[..., :1]
    interp["B"] = lambda v: v[..., 1:2]
    interp["P"] = lambda v: v[..., 2:]
    assert interp("forall x | A(x) & B(x): P(x)").value.item() == pytest.approx(1.0, abs=1e-5)
    assert interp("exists x | A(x) & B(x): P(x)").value.item() == pytest.approx(0.0, abs=1e-5)


def test_soft_compound_guard_is_a_weighted_mean():
    # A soft guard still weights the entries by the product of its atoms.
    sig = _guard_sig()
    interp = _guard_interp(sig, Logic().with_defaults(),
                           fuzzy_ops.AggregPMeanError(p=2), fuzzy_ops.AggregPMean(p=2))
    a = torch.tensor([0.9, 0.3, 0.6, 0.2])
    b = torch.tensor([0.8, 0.5, 0.1, 0.7])
    body = torch.tensor([0.9, 0.2, 0.6, 0.4])
    interp["A"], interp["B"], interp["c"] = a, b, body[:, None]
    w = a * b
    expected = 1 - torch.sqrt((w * (1 - body) ** 2).sum() / w.sum())
    got = interp(sig.parse("∀ d | (A(d) & B(d)): P(c[d])")).value
    assert got.item() == pytest.approx(expected.item(), abs=1e-5)


def test_guard_and_body_sharing_a_subformula():
    # A sub-formula has one value, in a guard and outside it: the stable operators keep
    # exact truth values, so the false conjunction is 0 in a body as in a guard.
    sig = _guard_sig()
    interp = _guard_interp(sig, Logic().with_defaults(),
                           fuzzy_ops.AggregPMeanError(p=4), fuzzy_ops.AggregPMean(p=4))
    assert interp("A(d) & B(d)").value.max().item() == 0.0
    phi = sig.parse("∀ d | (A(d) & B(d)): (P(c[d]) & (A(d) & B(d)))")
    assert interp(phi).value.item() == 1.0
    psi = sig.parse("(∀ d | (A(d) & B(d)): P(c[d])) & (∃ d: (A(d) & B(d)))")
    assert interp(psi).value.item() == 0.0


def test_atom_in_guard_and_body_is_called_once():
    sig = _guard_sig()
    interp = _guard_interp(sig, Logic().with_defaults(),
                           fuzzy_ops.AggregPMeanError(p=2), fuzzy_ops.AggregPMean(p=2))
    calls = []
    interp["P"] = lambda v: (calls.append(1), v)[1]
    interp(sig.parse("∀ d | (A(d) & P(c[d])): (B(d) & P(c[d]))"))
    assert len(calls) == 1


def test_custom_connective_in_guard_is_used_as_is():
    # An operator with no `stable` setting is used unchanged in a guard.
    class AndTimesHalf(fuzzy_ops.base.BinaryConnectiveOperator):
        def __repr__(self):
            return "AndTimesHalf()"

        def __call__(self, x, y):
            return 0.5 * x * y

    sig = _guard_sig()
    interp = _guard_interp(sig, Logic(And=AndTimesHalf()).with_defaults(),
                           fuzzy_ops.AggregPMeanError(p=1), fuzzy_ops.AggregPMean(p=1))
    interp["A"] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    interp["B"] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    # weights 0.5, 0.5, 0, 0: the mean of P over d = 0, 1
    got = interp(sig.parse("∀ d | (A(d) & B(d)): P(c[d])")).value.item()
    assert got == pytest.approx(0.5, abs=1e-5)


def test_validate_type_constraint_modes():
    sig = Signature("v")
    sig.sort("R")
    sig.variable("x", "R")
    sig.predicate("P", ["R"])
    sig.predicate("Q", ["R"])
    f = sig.parse("forall x: (P(x) & Q(x))")
    good = lambda v: torch.full((v.shape[0], 1), 0.6)
    interp = Interpretation(sig, R=Type("R", shape=(1,)), x=torch.rand(3, 1), P=good, Q=good)

    # Default: a grounding returning values outside [0, 1] is rejected.
    interp["Q"] = lambda v: torch.full((v.shape[0], 1), 2.0)
    with pytest.raises(ValueError, match=r"constraints of type 'Bool'.*Q\(x\)"):
        interp(f)
    interp.validate_type_constraint = "off"
    interp(f)

    # "groundings" does not check operator results; "all" does.
    interp["Q"] = good
    interp.logic = Logic(And=lambda a, b: a + b)
    interp.validate_type_constraint = "groundings"
    interp(f)
    interp.validate_type_constraint = "all"
    with pytest.raises(ValueError, match="constraints of type 'Bool'"):
        interp(f)
    assert interp.copy().validate_type_constraint == "all"
    with pytest.raises(ValueError, match="must be one of"):
        interp.validate_type_constraint = "none"


def test_list_of_expressions_is_evaluated_once_with_shared_groundings():
    """interp([...]) returns one denotation per expression and applies a shared grounding once."""
    sig = Signature("list_eval")
    sig.sort("S")
    sig.variable("x", "S")
    sig.predicate("P", ["S"])
    calls = []

    def p(a):
        calls.append(1)
        return torch.sigmoid(a)

    interp = Interpretation(sig, S=Type("R1", shape=(1,)), x=torch.rand(4, 1), P=p)
    forall, exists, atom = interp(["forall x: P(x)", sig.parse("exists x: P(x)"), "P(x)"])

    assert len(calls) == 1
    assert torch.allclose(forall.value, interp("forall x: P(x)").value)
    assert torch.allclose(exists.value, interp("exists x: P(x)").value)
    assert atom.axis_names == ["x", "bool"]


def test_quantifier_rebinds_a_variable_of_an_outer_diagonal_group():
    """In 'forall (x, y): (... & forall x: R(x, y))' the inner x ranges over every individual."""
    torch.manual_seed(0)
    sig = Signature("rebind")
    sig.sort("S")
    sig.variable("x", "S")
    sig.variable("y", "S")
    sig.predicate("R", ["S", "S"])
    r = lambda a, b: torch.sigmoid(3 * (a - b))
    interp = Interpretation(sig, S=Type("R1", shape=(1,)), x=torch.randn(4, 1), y=torch.randn(4, 1), R=r)

    value = interp("forall (x, y): (R(x, y) & forall x: R(x, y))").value
    logic, xs, ys = interp.logic, interp["x"], interp["y"]
    inner = torch.stack([logic.Forall(r(xs, ys[k]).squeeze(-1), dim=0) for k in range(4)])
    expected = logic.Forall(logic.And(r(xs, ys).squeeze(-1), inner), dim=0)
    assert torch.allclose(value, expected.reshape(1), atol=1e-5)


def test_term_and_formula_with_the_same_repr_do_not_share_a_cache_entry():
    """g(x) as a formula is thresholded in classical mode, g(x) as an argument is not."""
    sig = Signature("term_vs_formula")
    sig.sort("S")
    sig.variable("x", "S")
    sig.function("g", ["S"], "Bool")
    sig.predicate("P", ["Bool"])
    interp = Interpretation(sig, S=Type("R1", shape=(1,)), x=torch.tensor([[0.3], [0.8]]),
                            g=lambda a: a, P=lambda b: (b > 0.25).float())
    crisp = interp.with_updates(logic=Logic.classical())

    value = crisp("g(x) or P(g(x))").value.flatten()
    assert torch.equal(value, torch.tensor([1.0, 1.0]))


# ---------------------------------------------------------------------------
# Cache consistency: the sub-formula cache must never change a denotation,
# whether a formula is evaluated alone or together with others in one call.
# ---------------------------------------------------------------------------

_CACHE_FORMULAS = [
    "g(x[d]) or B(g(x[d]))",
    "P(x[d]) & forall x: P(x[d])",
    "R(x[d], y[e])",
    "forall (x, y): R(x[d], y[d])",
    "forall x, y: R(x[d], y[d])",
    "forall (x, y): (R(x[d], y[d]) & forall x: R(x[d], y[d]))",
    "forall x | P(x[d]): Q(x[d])",
    "exists x | R(x[d], y[d]): P(x[d])",
    "forall e | nx(d, e): P(x[e])",
    "forall e | (nx(d, e) & P(x[e])): Q(x[e])",
    "forall d, e | nx(d, e): (P(x[d]) -> P(x[e]))",
    "Rise(x[d])[e] & P(x[d])",
    "(P(x[d]) & Q(x[e]))[d=-1]",
    "Next(x[e])[d] & P(x[d])",
    "forall u: (P(u) <-> Q(u))",
]


@pytest.fixture(scope="module")
def cache_interp():
    torch.manual_seed(0)
    sig = Signature("cache")
    sig.sort("S")
    sig.dimension("T")
    for name in ["d", "e"]:
        sig.structural_variable(name, "T")
    for name in ["x", "y"]:
        sig.variable(name, "S", dims=["T"])
    sig.variable("u", "S")
    sig.predicate("P", ["S"])
    sig.predicate("Q", ["S"])
    sig.predicate("R", ["S", "S"])
    sig.predicate("B", ["Bool"])
    sig.function("g", ["S"], "Bool")
    sig.predicate("Rise", ["S"], input_dims=["T"], output_dims=["T"])
    sig.structural_relation("nx", ["T", "T"])
    sig.define("Next", ["a[e]"], "forall e | nx(d, e): P(a[e])", output_axes=["d"])

    interp = Interpretation(sig)
    interp["S"] = Type("R1", shape=(1,))
    interp["x"], interp["y"], interp["u"] = torch.rand(3, 5, 1), torch.rand(3, 5, 1), torch.rand(3, 1)
    interp["P"] = lambda a: torch.sigmoid(3 * a - 1)
    interp["Q"] = lambda a: torch.sigmoid(1 - 2 * a)
    interp["R"] = lambda a, b: torch.sigmoid(3 * (a - b))
    interp["B"] = lambda b: (b > 0.3).float()
    interp["g"] = lambda a: a.clamp(0, 1)
    interp["Rise"] = lambda a: torch.sigmoid(a - a.roll(1, 1))
    days = torch.arange(5)
    interp["nx"] = (days.unsqueeze(1) + 1 == days.unsqueeze(0)).float()
    return sig, interp


def test_cache_separates_formula_arguments_in_guard_and_body():
    # A guard is evaluated with the exact connectives, so 'Pb(A(x) & B(x))' differs in
    # the guard and in the body. The cache shared the atom between them, because only
    # connective nodes were keyed on the guard mode, not the atoms containing them.
    sig = Signature("guard_cache")
    sig.sort("S")
    sig.variable("x", "S")
    for name in ("A", "B"):
        sig.predicate(name, ["S"])
    sig.predicate("Pb", ["Bool"])
    interp = Interpretation(sig)
    interp["S"] = Type("S", shape=(1,))
    interp["x"] = torch.tensor([[0.0], [1.0], [0.0]])
    interp["A"] = lambda v: v
    interp["B"] = lambda v: 1 - v
    interp["Pb"] = lambda b: (b > 1e-7).float()   # 1 unless the conjunction is exactly 0
    phi = sig.parse("forall x | Pb(A(x) & B(x)): Pb(A(x) & B(x))")
    interp.use_cache = False
    expected = interp(phi).value
    interp.use_cache = True
    assert torch.equal(interp(phi).value, expected)
    assert expected.item() == 1.0       # the guard is empty


@pytest.mark.filterwarnings("ignore:.*occur both quantified and free")  # P(x) bound and free on purpose
@pytest.mark.parametrize("logic", [None, Logic.classical()], ids=["default", "classical"])
def test_cache_does_not_change_denotations(cache_interp, logic):
    """Each formula, alone or with all the others in one call and in either order, matches the uncached value."""
    sig, base = cache_interp
    interp = base if logic is None else base.with_updates(logic=logic)
    formulas = [sig.parse(s) for s in _CACHE_FORMULAS]

    interp.use_cache = False
    expected = [interp(f) for f in formulas]
    interp.use_cache = True
    try:
        for order in (formulas, formulas[::-1]):
            results = dict(zip(map(repr, order), interp(order)))
            for f, ref in zip(formulas, expected):
                for got in (interp(f), results[repr(f)]):
                    assert got.axis_names == ref.axis_names, f
                    assert torch.allclose(got.value, ref.value, atol=1e-6), f
    finally:
        base.use_cache = True

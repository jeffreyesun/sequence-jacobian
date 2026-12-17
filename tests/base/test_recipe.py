"""The Python mirror of HouseholdStages: recipes, sources, the inputs a chain reports, and the block built from them."""

import functools
import importlib.util
import os

import numpy as np
import pytest

# Checked without importing: importing juliacall starts Julia, which must wait until the
# runtime has registered the Julia package.
if importlib.util.find_spec("juliacall") is None:
    pytest.skip("juliacall is not installed", allow_module_level=True)

from sequence_jacobian.blocks.sun_stage_block import SunStageBlock
from sequence_jacobian.blocks.support.sun_stage_block import recipe as mirror, julia_runtime
from sequence_jacobian.blocks.support.sun_stage_block.recipe import (
    Discrete, GriddedContinuous, GriddedLayout, at_end, at_start, build_chain, build_stage,
    CRRA, calibrated, chain, integrand, julia_closure, moment_spec, policy, python_closure,
    source,
)
from sequence_jacobian.examples import household_stages as tutorial

from .household_twins import INCOME_KERNEL, T, agrees, aiyagari_recipe

MODEL = os.path.join(os.path.dirname(__file__), '..', 'julia_models', 'aiyagari.jl')
NW, WMAX = 30, 12.0

# The prices the committed fixtures' budget map reads, at which a chain is solved for its moments.
ENV = {'r': 0.02, 'w': 1.0}

# The prices beside the statically declared scaling of `declared_household`.
DECLARED_ENV = {**ENV, 'scale': 1.0}


def priced_budget():
    """Cash on hand after interest and wages, the two prices named beside the layout's axes."""
    return source(lambda wealth, income, r, w: (1 + r) * wealth + w * income)


@pytest.fixture(scope='module')
def jl():
    return julia_runtime.julia()


@pytest.fixture(scope='module')
def space():
    return GriddedLayout(wealth=GriddedContinuous(0.0, WMAX, NW), income=Discrete([0.5, 1.5]))


def spec_string(stage):
    """The Julia type of a built stage's spec, as the string a coercion leak would show up in."""
    jl = julia_runtime.julia()
    return str(jl.string(jl.typeof(stage.spec)))


def priced_stages(space):
    """The three nodes of the committed fixtures' Aiyagari chain, over `priced_budget`."""
    return (mirror.MarkovStage(space, axis="income", transition_matrix=INCOME_KERNEL),
            mirror.WealthChangeStage(space, axis="wealth", wealth_post=priced_budget()),
            mirror.ConsumptionSavingsStage(space, axis="wealth", utility=CRRA(1),
                                          **{'β': 0.96}))


def solved_moments(stage, env):
    """The scalar moments a built chain reports at `env`."""
    return dict(getattr(julia_runtime.adapter(), 'steady_state!')(stage, env)['moments'])


# The mirror and its coercions #

def literal_nodes(space):
    """One node per stage type of the tested subset, every keyword a literal or a named form."""
    flat = np.full((NW, 2), 1.0)
    exiting = GriddedLayout(wealth=GriddedContinuous(0.0, WMAX, NW), income=Discrete([0.5, 1.5]),
                            exiting=Discrete([1]))
    return {
        'MarkovStage': mirror.MarkovStage(space, axis="income", transition_matrix=INCOME_KERNEL),
        'WealthChangeStage': mirror.WealthChangeStage(space, axis="wealth", wealth_post=flat),
        'ConsumptionSavingsStage': mirror.ConsumptionSavingsStage(space, axis="wealth", β=0.96,
                                                                 utility=CRRA(1)),
        'ContinuousArgmaxStage': mirror.ContinuousArgmaxStage(space, axis="wealth",
                                                              reward=np.zeros((NW, NW)),
                                                              skip_monotonicity_check=True),
        'PointwiseScaleStage': mirror.PointwiseScaleStage(space, backward=0.97),
        'UtilityStage': mirror.UtilityStage(space, utility=np.zeros((NW, 2))),
        'LogitChoiceStage': mirror.LogitChoiceStage(space, axis="income",
                                                    cost_matrix=np.zeros((2, 2)), ε=1.0),
        'IdentityStage': mirror.IdentityStage(space),
        'DeterministicContinuousStage': mirror.DeterministicContinuousStage(space, axis="wealth",
                                                                           destination=flat),
        'MigrationStage': mirror.MigrationStage(space, axis="income",
                                                migration_cost=np.zeros((2, 2)), ε=1.0),
        'ForgetfulSumStage': mirror.ForgetfulSumStage(space, axis="income"),
        'EntryStage': mirror.EntryStage(space, entry=0.0),
        'ExogenousExit': mirror.ExogenousExit(exiting, survival=0.9, bequest=0.0,
                                              exiting="exiting"),
    }


def test_every_type_of_the_subset_builds_from_literals(jl, space):
    for name, node in literal_nodes(space).items():
        stage = build_stage(node)
        assert jl.isa(stage, jl.HouseholdStages.AbstractStage), name


def test_no_literal_keyword_leaves_a_python_object_in_a_spec(space):
    # A numpy array stored as a `PyArray` or a list as a `PyList{Any}` builds and its lifetime is
    # Python's, so a leak has to be visible in the spec's own type.
    for name, node in literal_nodes(space).items():
        written = spec_string(build_stage(node))
        assert 'Py' not in written, f"{name}: {written}"


def test_a_crossed_matrix_keeps_its_orientation(jl):
    # An asymmetric matrix, because a transition read `M[after, before]` the wrong way round is a
    # number rather than an error, and the committed fixtures' own income kernel is symmetric.
    crossed = mirror._crossed(np.array([[0.9, 0.2], [0.1, 0.8]]))
    assert float(jl.getindex(crossed, 1, 2)) == 0.2
    assert float(jl.getindex(crossed, 2, 1)) == 0.1


def test_a_signature_picks_the_shape_the_seating_and_the_fields_reported(jl, space):
    # A field `reads=` lists that the callable neither declares nor can read through `env` adds nothing.
    sources = julia_runtime.python_sources()
    for f, seated, reported in ((lambda wealth, env: wealth, 'Source{:scalar', ['r', 'w']),
                                (lambda wealth, r: wealth, 'Source{:scalar', ['r']),
                                (lambda wealth: wealth, 'Matrix{Float64}', []),
                                (lambda before, after, env: before, 'Source{:matrix', ['r', 'w']),
                                (lambda before, after: before, 'Matrix{Float64}', []),
                                (lambda wealth, cell, r: wealth, 'RuntimePayload', ['r'])):
        value = sources.python_source(f, space._layout(), axis=jl.Symbol('wealth'), reads=('r', 'w'))
        assert seated in str(jl.string(jl.typeof(value)))
        assert [str(k) for k in jl.HouseholdStages.env_keys(value)] == reported


def test_a_field_named_beside_the_axes_is_seated_as_a_source(space):
    # A name the layout has no axis of is an env field, so the callable reaches Julia declaring `env`
    # and takes the source route: the constant route would fill it once and leave the Jacobian zero in
    # both price channels with nothing raised.
    stage = build_stage(priced_stages(space)[1])
    assert "Source{:scalar, (), true, Main.SSJPythonSources.PySource{:scalar, 2}}" in spec_string(stage)
    assert list(julia_runtime.adapter().env_names(stage)) == ['r', 'w']


# The policy functions #

def test_an_egm_chain_reports_a_nondecreasing_savings_policy_in_the_internals(space):
    """The endogenous-grid solve's declared savings policy is in `ss.internals`, shaped like `D` and nondecreasing in wealth."""
    shock = mirror.MarkovStage(space, axis='income', transition_matrix=INCOME_KERNEL)
    saves = mirror.ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0), method='egm',
                                           **{'β': 0.96}).with_moments(savings=policy('wealth_next'))
    root = chain(shock, mirror.WealthChangeStage(space, axis='wealth', wealth_post=priced_budget()),
                 saves).with_moments(K_supplied=at_end('wealth'))
    ss = SunStageBlock.from_chain(root, name='egm_hh').steady_state(ENV)
    savings = ss.internals['egm_hh']['savings']
    assert savings.shape == ss.internals['egm_hh']['D'].shape
    assert np.all(np.isfinite(savings))
    assert (np.diff(savings, axis=0) >= -1e-9).all()


def test_declared_integrands_and_policies_are_read_off_the_block_by_name(space):
    """
    A policy and an integrand on the savings leaf and a moment keeping both axes, read through the
    block: what the leaf's consumption moment pairs, cash on hand less savings against the mass there.
    """
    shock, receipt, saves = priced_stages(space)
    saves.with_moments(C=at_start(mirror.consumption()), savings=policy('wealth_next'),
                       cash=integrand('wealth'), saved_in_python=policy(source(lambda cell: cell['destinations'])),
                       mass=at_start(1.0, by=('wealth', 'income')))
    block = SunStageBlock.from_chain(chain(shock, receipt, saves), name='declared')
    assert list(block.outputs) == ['C']
    assert list(block.internals) == ['V', 'D', 'mass', 'savings', 'cash', 'saved_in_python']
    ss = block.steady_state(ENV)
    read = ss.internals['declared']
    assert np.allclose(read['cash'], np.broadcast_to(np.linspace(0.0, WMAX, NW)[:, None], (NW, 2)))
    assert np.array_equal(read['saved_in_python'], read['savings'])
    assert abs(ss['C'] - np.sum(read['mass'] * (read['cash'] - read['savings']))) < 1e-12
    assert abs(read['mass'].sum() - 1.0) < 1e-10


def test_an_integrand_on_a_chains_last_stage_is_read_over_that_stages_layout():
    """`stage='last'` seats a Python integrand on the last component's start layout, here the shifted grid."""
    jl = julia_runtime.julia()
    hs = jl.HouseholdStages
    shifted = GriddedLayout(wealth=GriddedContinuous(2.0, WMAX + 2.0, NW), income=Discrete([0.5, 1.5]))
    root = chain(regridding_node(), mirror.IdentityStage(shifted)).with_moments(
        first=integrand(source(lambda wealth: wealth)), last=integrand(source(lambda wealth: wealth), stage='last'))
    stage = build_chain(root)
    getattr(hs, 'compute_moments!')(stage, np.full((NW, 2), 1 / (2 * NW)))
    tabulated = hs.integrands(stage)
    assert np.allclose(np.asarray(tabulated.last)[:, 0], np.linspace(2.0, WMAX + 2.0, NW))
    assert np.allclose(np.asarray(tabulated.first)[:, 0], np.linspace(0.0, WMAX, NW))


def test_an_array_named_as_the_blocks_own_is_refused(space):
    """A policy named `D` would replace the distribution the block seats its Jacobians from."""
    shock, receipt, saves = priced_stages(space)
    saves.with_moments(D=policy('wealth_next'))
    with pytest.raises(ValueError, match=r"named \['D'\] would replace the block's own"):
        SunStageBlock.from_chain(chain(shock, receipt, saves), name='shadowing')


# The moment surface #

def consumption():
    """Cash on hand less the savings the choice persists, read through `cell`."""
    return source(lambda wealth, cell: wealth - cell['destinations'])


def test_a_python_cell_integrand_is_the_twins_interior_moment(space):
    # Consumption on the savings leaf, declared where it is measured. The twin is `consumption_household`.
    shock, receipt, saves = priced_stages(space)
    saves.with_moments(C=at_start(consumption()))
    household = chain(shock, receipt, saves).with_moments(K_supplied=at_end("wealth"))
    native = julia_runtime.module(MODEL).consumption_household(nw=NW, wmax=WMAX)
    built = build_chain(household)
    hs = julia_runtime.julia().HouseholdStages
    assert list(hs.moment_names(built)) == list(hs.moment_names(native))
    assert solved_moments(built, ENV) == solved_moments(native, ENV)


def next_consumption(wealth, wealth_next):
    """Consumption in the named spelling: cash on hand less next period's wealth."""
    return wealth - wealth_next


def tutorial_household(consumption_integrand):
    """The tutorial's first household with its consumption integrand handed in."""
    space = GriddedLayout(wealth=GriddedContinuous(tutorial.a_grid), income=Discrete(tutorial.e_grid))
    shock = mirror.MarkovStage(space, axis='income', transition_matrix=tutorial.Pi.T)
    receipt = mirror.WealthChangeStage(space, axis='wealth', wealth_post=source(
        lambda wealth, income, r, w: (1 + r) * wealth + w * income))
    saves = mirror.ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0),
                                           **{'β': calibrated('beta')})
    saves.with_moments(C=at_start(consumption_integrand))
    return chain(shock, receipt, saves).with_moments(K_supplied=at_end('wealth'),
                                                     N_supplied=at_end('income'))


def test_the_next_spelling_is_the_cell_spelling_on_the_tutorial_household():
    """`consumption(wealth, wealth_next)` and consumption read off `cell` are one household."""
    point = {'beta': 0.96, 'r': 0.02, 'w': 1.0}
    cell = SunStageBlock.from_chain(tutorial_household(consumption()), name='cell_spelling')
    named = SunStageBlock.from_chain(tutorial_household(source(next_consumption)),
                                     name='named_spelling')
    assert list(named.inputs) == list(cell.inputs)
    ss_cell, ss_named = cell.steady_state(point), named.steady_state(point)
    for moment in ('C', 'K_supplied', 'N_supplied'):
        assert abs(ss_named[moment] - ss_cell[moment]) < 1e-12
    J_cell = cell.jacobian(ss_cell, ['r', 'w'], ['C'], T)
    J_named = named.jacobian(ss_named, ['r', 'w'], ['C'], T)
    for field in ('r', 'w'):
        assert np.abs(J_named['C', field] - J_cell['C', field]).max() < 1e-12


def regridding_node():
    """A node regridding wealth to equal-size layouts that differ in bounds, so the wrong one is silent."""
    wide = GriddedLayout(wealth=GriddedContinuous(0.0, WMAX, NW), income=Discrete([0.5, 1.5]))
    shifted = GriddedLayout(wealth=GriddedContinuous(2.0, WMAX + 2.0, NW), income=Discrete([0.5, 1.5]))
    return mirror.DeterministicContinuousStage(wide, shifted, axis="wealth",
                                               destination=source(lambda wealth: wealth + 2.0))


def seated_integrand(declared, node, stage):
    """The values a declared moment's integrand carries once seated against the node's built stage."""
    return np.asarray(moment_spec(declared, node, stage).integrand.payload).ravel()


def axis_grid(stage, side, axis):
    """One axis's grid on the layout at `side` (start or end) of a built stage."""
    jl = julia_runtime.julia()
    boundary = getattr(jl.HouseholdStages, f"{side}_layout")(stage)
    return np.asarray(jl.HouseholdStages.axis_grid(boundary, jl.Symbol(axis)))


def test_a_closing_moment_is_read_over_the_end_layout():
    node = regridding_node()
    stage = build_stage(node)
    seated = seated_integrand(at_end(source(lambda wealth: wealth)), node, stage)
    assert seated == pytest.approx(axis_grid(stage, 'end', 'wealth'))
    assert not np.allclose(seated, axis_grid(stage, 'start', 'wealth'))


def test_an_opening_moment_is_read_over_the_start_layout():
    node = regridding_node()
    stage = build_stage(node)
    seated = seated_integrand(at_start(source(lambda wealth: wealth)), node, stage)
    assert seated == pytest.approx(axis_grid(stage, 'start', 'wealth'))
    assert not np.allclose(seated, axis_grid(stage, 'end', 'wealth'))


# The inputs a chain reports #

def declared_twin(space, budget=None):
    """A Python twin of `declared_household`: `r`, `w` from the budget map, `scale` from a `FromEnv` marker."""
    jl = julia_runtime.julia()
    shock, receipt, saves = priced_stages(space)
    scaling = mirror.PointwiseScaleStage(space, backward=jl.HouseholdStages.FromEnv(jl.Symbol("scale")))
    return chain(shock, budget or receipt, saves, scaling).with_moments(K_supplied=at_end("wealth"),
                                                                       Y=at_end("income"))


def test_the_inputs_a_solve_asks_for_are_the_blocks_inputs(space):
    """A solve at exactly the block's inputs succeeds, and holding back any one of them fails on it."""
    root = declared_twin(space)
    built = build_chain(root)
    derived = SunStageBlock.from_chain(root, name='declared').inputs
    reported = solved_moments(built, {field: DECLARED_ENV[field] for field in derived})
    assert list(reported) == ['Y', 'K_supplied']
    for field in derived:
        held_back = {name: value for name, value in DECLARED_ENV.items() if name != field}
        with pytest.raises(Exception, match=f"[`']{field}[`']"):
            solved_moments(build_chain(root), held_back)


def test_a_source_taking_env_whole_reports_what_its_reads_names(space):
    """A source reading `env` whole reports its `reads=` beside the `FromEnv` field, and a solve at those succeeds."""
    whole = mirror.WealthChangeStage(space, axis="wealth", wealth_post=source(
        lambda wealth, income, env: (1 + env['r']) * wealth + env['w'] * income, reads=('r', 'w')))
    root = declared_twin(space, budget=whole)
    built = build_chain(root)
    derived = list(SunStageBlock.from_chain(root, name='whole').inputs)
    assert derived == ['r', 'scale', 'w']
    reported = solved_moments(built, {field: DECLARED_ENV[field] for field in derived})
    assert list(reported) == ['Y', 'K_supplied']


# The block built from a recipe #

def test_a_block_from_a_recipe_is_the_committed_fixtures_block():
    """A chain written in Python, through the block's methods, against its Julia-native fixture."""
    py = SunStageBlock.from_chain(aiyagari_recipe(NW, WMAX), name='recipe_hh')
    native = SunStageBlock(MODEL, 'aiyagari_household', name='fixture_hh', inputs=['r', 'w'],
                           builder_kwargs={'nw': NW, 'wmax': WMAX})
    assert list(py.inputs) == ['r', 'w'] and list(py.outputs) == ['K_supplied']

    gap = agrees(py, native, ['K_supplied'], inputs=['r', 'w'], calibration=ENV)

    # and the nonlinear impulse agrees path for path
    shock = 1e-3 * 0.9 ** np.arange(T)
    ss_py, ss_native = gap['ss']
    assert np.max(np.abs(py.impulse_nonlinear(ss_py, {'r': shock})['K_supplied'] -
                         native.impulse_nonlinear(ss_native, {'r': shock})['K_supplied'])) < 1e-13


def grouped_factor(P):
    """One factor of `grouped_households` written in Python: the Aiyagari chain carrying `group` at size 1."""
    space = GriddedLayout(wealth=GriddedContinuous(0.0, 6.0, 12), income=Discrete([0.5, 1.5]),
                          group=Discrete([1]))
    return chain(mirror.MarkovStage(space, axis="income", transition_matrix=np.array(P).T),
                 mirror.WealthChangeStage(space, axis="wealth", wealth_post=priced_budget()),
                 mirror.ConsumptionSavingsStage(space, axis="wealth", utility=CRRA(1), **{'β': 0.96}))


def test_a_product_written_in_python_is_the_julia_product():
    """Two factors joined by the package's `product`, through the block, against `grouped_households`."""
    root = mirror.product(grouped_factor([[0.7, 0.3], [0.3, 0.7]]), grouped_factor([[0.9, 0.1], [0.1, 0.9]]),
                          axis="group").with_moments(K_supplied=at_end("wealth"))
    py = SunStageBlock.from_chain(root, name='py_grouped')
    native = SunStageBlock(MODEL, 'grouped_households', name='grouped', inputs=['r', 'w'])
    gap = agrees(py, native, ['K_supplied'], calibration={'r': 0.03, 'w': 1.0})
    assert gap['ss'][0].internals['py_grouped']['D'].shape == (12, 2, 2)


def test_a_dual_jacobian_through_julia_closures_is_the_fd_jacobian(space):
    """A recipe whose callables are Julia closures differentiates in dual numbers, as finite differences do."""
    budget = julia_closure(julia_runtime.julia().seval(
        "(; wealth, income, env) -> (1 + env.r) .* wealth .+ env.w .* income"), reads=('r', 'w'))
    block = SunStageBlock.from_chain(scaled_budget(space, budget), name='dual_hh')
    ss = block.steady_state(ENV)
    J_fd = block.jacobian(ss, ['r', 'w'], ['K_supplied'], T)
    J_dual = block.jacobian(ss, ['r', 'w'], ['K_supplied'], T, mode='dual')
    for i in ('r', 'w'):
        assert np.abs(J_dual['K_supplied', i] - J_fd['K_supplied', i]).max() < 1e-6 * np.abs(J_fd['K_supplied', i]).max()


def test_dual_numbers_through_a_python_source_are_refused_before_julia():
    """A Python source takes no dual number, so 'dual' and 'envelope' are refused by name; 'fd' still runs."""
    block = SunStageBlock.from_chain(aiyagari_recipe(NW, WMAX), name='py_hh')
    ss = block.steady_state(ENV)
    refusal = r"py_hh: mode='dual' and method='envelope' cannot differentiate through the Python callables"
    with pytest.raises(ValueError, match=refusal):
        block.jacobian(ss, ['r'], ['K_supplied'], T, mode='dual')
    with pytest.raises(ValueError, match=refusal):
        block.jacobian(ss, ['r'], ['K_supplied'], T, method='envelope')
    with pytest.raises(ValueError, match=refusal):
        block.fake_news_matrix(ss, ['r'], ['K_supplied'], T, mode='dual')
    assert np.abs(block.jacobian(ss, ['r'], ['K_supplied'], T)['K_supplied', 'r']).max() > 1e-3


def test_a_steady_state_from_another_grid_is_refused_naming_both_shapes():
    """A steady state solved on a 20-point wealth grid does not seat on a 30-point one."""
    import juliacall
    coarse = SunStageBlock.from_chain(aiyagari_recipe(20, WMAX), name='hh')
    fine = SunStageBlock.from_chain(aiyagari_recipe(NW, WMAX), name='hh')
    ss = coarse.steady_state(ENV)
    assert ss.internals['hh']['D'].shape == (20, 2)
    with pytest.raises(juliacall.JuliaError,
                       match=r"seat!: V has shape \(20, 2\).*buffer has shape \(30, 2\)"):
        fine.jacobian(ss, ['r'], ['K_supplied'], T)


# The calibration slot #

def test_a_calibrated_beta_is_a_live_jacobian_channel(space):
    """The Jacobian in a calibrated discount factor against central differences of the nonlinear impulse."""
    shock, receipt, _ = priced_stages(space)
    saves = mirror.ConsumptionSavingsStage(space, axis="wealth", utility=CRRA(1),
                                           **{'β': calibrated("beta")})
    block = SunStageBlock.from_chain(chain(shock, receipt, saves).with_moments(
        K_supplied=at_end("wealth")), name='calibrated_hh')
    assert list(block.inputs) == ['beta', 'r', 'w'] and list(block.outputs) == ['K_supplied']
    ss = block.steady_state({**ENV, 'beta': 0.96})
    J = block.jacobian(ss, ['beta'], ['K_supplied'], T)['K_supplied', 'beta']
    assert np.abs(J).max() > 1e-3
    assert np.max(np.abs(block.impulse_nonlinear(ss, {'beta': np.zeros(T)})['K_supplied'])) < 1e-8

    delta = 1e-5
    for s in (0, 3):
        shock = np.zeros(T)
        shock[s] = delta
        up = block.impulse_nonlinear(ss, {'beta': shock})['K_supplied']
        down = block.impulse_nonlinear(ss, {'beta': -shock})['K_supplied']
        assert np.max(np.abs((up - down) / (2 * delta) - J[:, s])) < 1e-7 * np.abs(J).max()


def test_a_calibrated_matrix_keyword_is_met_at_the_first_fill(space):
    """A calibration entry in a matrix keyword builds, and the first fill refuses its shape."""
    recipe = chain(mirror.MarkovStage(space, axis="income", transition_matrix=calibrated("kernel")))
    block = SunStageBlock.from_chain(recipe.with_moments(W=at_end("wealth")), name='hh')
    with pytest.raises(Exception, match=r"does not fit the field's \(2, 2\) storage"):
        block.steady_state({'kernel': 0.5})


# A closure written in Julia #

def scaled_budget(space, budget):
    """The committed fixtures' chain with `budget` as its budget map."""
    shock, _, saves = priced_stages(space)
    receipt = mirror.WealthChangeStage(space, axis="wealth", wealth_post=budget)
    return chain(shock, receipt, saves).with_moments(K_supplied=at_end("wealth"))


def test_a_julia_closures_declared_field_is_an_input_and_a_live_channel(space):
    """A marked Julia closure's `reads=` puts a field among the inputs, agreeing with its Python twin."""
    budget = julia_closure(julia_runtime.julia().seval(
        "(; wealth, income, env) -> (1 + env.r) .* wealth .+ env.w .* env.scale .* income"),
        reads=('r', 'w', 'scale'))
    twin = source(lambda wealth, income, r, w, scale: (1 + r) * wealth + w * scale * income)
    written = SunStageBlock.from_chain(scaled_budget(space, budget), name='scaled_in_julia')
    native = SunStageBlock.from_chain(scaled_budget(space, twin), name='scaled_in_python')
    assert list(written.inputs) == ['r', 'scale', 'w']
    ss_written, ss_native = written.steady_state(DECLARED_ENV), native.steady_state(DECLARED_ENV)
    assert ss_written['K_supplied'] == ss_native['K_supplied']
    J = written.jacobian(ss_written, ['scale'], ['K_supplied'], T)['K_supplied', 'scale']
    assert np.abs(J).max() > 1e-3
    assert np.abs(J - native.jacobian(ss_native, ['scale'], ['K_supplied'], T)[
        'K_supplied', 'scale']).max() == 0.0



# The refusals the mirror keeps #

def test_a_moment_name_declared_twice_on_a_node_is_refused(space):
    """A second declaration of one name would replace the first without a word."""
    node = mirror.IdentityStage(space).with_moments(W=at_end("wealth")).with_moments(W=at_end("income"))
    with pytest.raises(Exception, match=r"\(:W,\) already attached"):
        build_chain(node)


def test_a_partial_binding_a_declared_name_by_keyword_is_refused(space):
    """The call supplies every declared name, so a keyword the partial binds to one would be discarded."""
    def budget(wealth, income, env):
        return (1 + env['r']) * wealth + env['w'] * income
    with pytest.raises(TypeError, match=r"binds \['income'\] by keyword"):
        source(functools.partial(budget, income=np.zeros((1, 2))), reads=('r', 'w'))


def test_a_pairwise_block_declaring_an_axis_is_refused_seated_whole():
    """Seated whole, the axis's grid would broadcast into the one block; on two axes of one size, silently."""
    square = GriddedLayout(income=Discrete([0.5, 1.5]), z=Discrete([0.0, 1.0]))
    def per_z(before, after, z, p):
        return np.where(before == after, 1 - p * (1 + z), p * (1 + z))
    whole = mirror.MarkovStage(square, axis='income', transition_matrix=source(per_z))
    with pytest.raises(Exception, match=r"declares \[\"z\"\] beside `before` and `after`"):
        build_stage(whole)
    build_stage(mirror.MarkovStage(square, axis='income', transition_matrix=python_closure(per_z)))


def test_a_name_the_library_does_not_export_is_no_stage():
    with pytest.raises(AttributeError, match=r"exports no `NoSuchStage`"):
        mirror.NoSuchStage

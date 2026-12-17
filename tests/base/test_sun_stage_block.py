"""SunStageBlock against the Julia engine: the block's methods, its symbol, and a DAG around it."""

import os
import importlib.util
import numpy as np
import pytest

# Checked without importing: importing juliacall starts Julia, which must wait until the
# runtime has registered the Julia package.
if importlib.util.find_spec("juliacall") is None:
    pytest.skip("juliacall is not installed", allow_module_level=True)

from sequence_jacobian import simple, create_model
from sequence_jacobian.blocks.sun_stage_block import SunStageBlock
from sequence_jacobian.blocks.support.sun_stage_block import julia_runtime
from sequence_jacobian.classes import JacobianDict
from sequence_jacobian.determinacy import laurent_from_matrix, evaluate_laurent

from .household_twins import T, agrees, aiyagari_recipe

MODEL = os.path.join(os.path.dirname(__file__), '..', 'julia_models', 'aiyagari.jl')


def scaled(J, c):
    return JacobianDict({o: {i: c * J[o, i] for i in J.inputs} for o in J.outputs}, J.outputs, J.inputs)


@simple
def firm(K, Z, alpha, delta):
    r = alpha * Z * K(-1) ** (alpha - 1) - delta
    w = (1 - alpha) * Z * K(-1) ** alpha
    return r, w


@simple
def mkt_clearing(K, K_supplied):
    asset_mkt = K_supplied - K
    return asset_mkt


@pytest.fixture(scope='module')
def hh():
    return SunStageBlock(MODEL, 'aiyagari_household', name='hh', inputs=['r', 'w'])


@pytest.fixture(scope='module')
def ss(hh):
    return hh.steady_state({'r': 0.03, 'w': 1.0})


def test_construction(hh):
    assert list(hh.inputs) == ['r', 'w']
    assert list(hh.outputs) == ['K_supplied']

    small = SunStageBlock(MODEL, 'aiyagari_household', name='small', inputs=['r', 'w'], builder_kwargs={'nw': 20})
    assert small.steady_state({'r': 0.03, 'w': 1.0}).internals['small']['D'].shape == (20, 2)


def test_declared_inputs():
    # a chain reading one field through a FromEnv marker declares that field and nothing else
    partial = SunStageBlock(MODEL, 'declared_household', name='dh')
    assert list(partial.inputs) == ['scale']
    assert list(partial.outputs) == ['K_supplied', 'Y']
    # the fields it reads through closures are missing, and the first solve fails on one
    with pytest.raises(Exception, match=r"no field `r`"):
        partial.steady_state({'scale': 1.0})

    full = SunStageBlock(MODEL, 'declared_household', name='dh', inputs=['r', 'w', 'scale'])
    ss = full.steady_state({'r': 0.03, 'w': 1.0, 'scale': 1.0})
    assert abs(ss['Y'] - 1.0) < 1e-10      # mean income under the symmetric chain
    J = full.jacobian(ss, ['r', 'w'], ['K_supplied', 'Y'], T)
    assert np.abs(J['Y', 'r']).max() < 1e-8            # income is exogenous
    assert np.abs(J['K_supplied', 'w']).max() > 1e-3


def test_steady_state(hh, ss):
    assert ss['K_supplied'] > 1.0
    assert ss['r'] == 0.03
    D = ss.internals['hh']['D']
    assert D.shape == (30, 2)
    assert abs(D.sum() - 1.0) < 1e-10
    # calling again at another point gives another point, from the same block
    ss2 = hh.steady_state({'r': 0.02, 'w': 1.0})
    assert ss2['K_supplied'] < ss['K_supplied']


def test_jacobian_against_nonlinear_impulse(hh, ss):
    J = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T)
    Jr = J['K_supplied', 'r']
    assert Jr.shape == (T, T)
    # assets chosen at date 0 rise with the date-0 return: the toolkit's asset timing
    assert Jr[0, 0] > 0
    # anticipation: a future shock moves date-0 savings
    assert abs(Jr[0, 3]) > 0.01 * np.abs(Jr).max()

    # the base point is coherent: a zero shock is a flat path
    flat = hh.impulse_nonlinear(ss, {'r': np.zeros(T)})
    assert np.max(np.abs(flat['K_supplied'])) < 1e-9

    # central differences of the nonlinear impulse reproduce the Jacobian's columns
    delta = 1e-5
    for s in (0, 3):
        shock = np.zeros(T)
        shock[s] = delta
        up = hh.impulse_nonlinear(ss, {'r': shock})['K_supplied']
        down = hh.impulse_nonlinear(ss, {'r': -shock})['K_supplied']
        fd = (up - down) / (2 * delta)
        assert np.max(np.abs(fd - Jr[:, s])) < 1e-7 * np.abs(Jr).max()

    # the linear impulse is the Jacobian applied
    shock = 1e-3 * 0.9 ** np.arange(T)
    lin = hh.impulse_linear(ss, {'r': shock})
    assert np.allclose(lin['K_supplied'], Jr @ shock)

def test_linear_impulse_reuses_saved_jacobian(hh, ss):
    J = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T)
    shock = 1e-3 * 0.9 ** np.arange(T)
    doubled = hh.impulse_linear(ss, {'r': shock}, Js={'hh': scaled(J, 2)})
    assert np.allclose(doubled['K_supplied'], 2 * J['K_supplied', 'r'] @ shock)


def test_internals_and_initial_state(hh, ss):
    flat = hh.impulse_nonlinear(ss, {'r': np.zeros(T)}, internals=['hh'])
    V, D = flat.internals['hh']['V'], flat.internals['hh']['D']
    assert V.shape == (T, 30, 2) and D.shape == (T, 30, 2)
    assert np.max(np.abs(D - ss.internals['hh']['D'])) < 1e-9
    assert np.max(np.abs(V - ss.internals['hh']['V'])) < 1e-9

    # from another steady state's distribution, assets converge to this one's
    ss2 = hh.steady_state({'r': 0.02, 'w': 1.0})
    long = hh.impulse_nonlinear(ss, {'r': np.zeros(60)}, ss_initial=ss2)['K_supplied']
    assert long[0] < 0 and abs(long[-1]) < 0.05 * abs(long[0])


def test_jacobian_modes(hh, ss):
    J_fd = hh.jacobian(ss, ['r'], ['K_supplied'], T)
    J_dual = hh.jacobian(ss, ['r'], ['K_supplied'], T, mode='dual')
    J_opt = hh.jacobian(ss, ['r'], ['K_supplied'], T, options={'hh': {'mode': 'dual'}})
    assert np.max(np.abs(J_fd['K_supplied', 'r'] - J_dual['K_supplied', 'r'])) < 1e-6 * np.abs(J_fd['K_supplied', 'r']).max()
    assert np.array_equal(J_dual['K_supplied', 'r'], J_opt['K_supplied', 'r'])


def test_fake_news_and_symbol(hh, ss):
    F = hh.fake_news_matrix(ss, ['r'], ['K_supplied'], T)['K_supplied']['r']
    J = hh.jacobian(ss, ['r'], ['K_supplied'], T)['K_supplied', 'r']
    assert np.allclose(F[0, :], J[0, :])
    assert np.allclose(F[1:, 1:], J[1:, 1:] - J[:-1, :-1])
    s = hh._symbol(ss, ['r'], ['K_supplied'], T, 64)['K_supplied']['r']
    assert s.shape == (64,) and np.isfinite(s).all()
    # at z = 1 the symbol is the sum of the fake-news matrix, and it agrees with the Jacobian's own Laurent series
    assert np.isclose(s[0], F.sum())
    assert np.allclose(s, evaluate_laurent(laurent_from_matrix(J), 64))


def test_a_driver_the_call_cannot_take_is_refused(hh, ss):
    """A misspelt method, and a fake-news matrix asked of the envelope driver, are refused, not reinterpreted."""
    import juliacall
    with pytest.raises(juliacall.JuliaError, match=r"the methods are"):
        hh.jacobian(ss, ['r'], ['K_supplied'], T, method='swep')
    with pytest.raises(ValueError, match=r"needs method='sweep'"):
        hh.fake_news_matrix(ss, ['r'], ['K_supplied'], T, method='envelope')


def test_envelope_method_against_the_sweep(hh, ss):
    """The envelope driver's pass-through: its tangent generator is the sweep's Jacobian, its keywords reach it."""
    J = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T, mode='dual')
    J_env = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T, method='envelope')
    for i in ('r', 'w'):
        assert np.max(np.abs(J['K_supplied', i] - J_env['K_supplied', i])) < 1e-8 * np.abs(J['K_supplied', i]).max()
    J_opt = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T, options={'hh': {'method': 'envelope'}})
    assert np.array_equal(J_opt['K_supplied', 'r'], J_env['K_supplied', 'r'])

    # the identity fails at relative residual 0.218 on this grid, where the driver default
    # `envelope_tol` is 1e-6, so the closed-form generator refuses this chain by class ...
    import juliacall
    with pytest.raises(juliacall.JuliaError, match=r"not in the envelope class"):
        hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T, method='envelope', generator='envelope')
    # ... and completing at a tolerance above its residual, it is a different Jacobian: pinned as
    # completing, not as right — the route is exact only inside the envelope class
    raised = hh.jacobian(ss, ['r', 'w'], ['K_supplied'], T, method='envelope',
                         generator='envelope', envelope_tol=1.0)
    for i in ('r', 'w'):
        gap = np.max(np.abs(J['K_supplied', i] - raised['K_supplied', i])) / np.abs(J['K_supplied', i]).max()
        assert gap > 1e-6


def test_remap_and_rename(hh, ss):
    hh2 = hh.remap({'r': 'rr'}).rename('hh2')
    ss2 = hh2.steady_state({'rr': 0.03, 'w': 1.0})
    assert np.isclose(ss2['K_supplied'], ss['K_supplied'])
    J2 = hh2.jacobian(ss2, ['rr'], ['K_supplied'], T)
    J = hh.jacobian(ss, ['r'], ['K_supplied'], T)
    assert np.allclose(J2['K_supplied', 'rr'], J['K_supplied', 'r'])
    # a saved Jacobian reaches the remapped block under the DAG's names
    shock = 1e-3 * 0.9 ** np.arange(T)
    lin = hh2.impulse_linear(ss2, {'rr': shock}, Js={'hh2': scaled(J2, 2)})
    assert np.allclose(lin['K_supplied'], 2 * J['K_supplied', 'r'] @ shock)
    # a block built from a recipe copies the same way, sharing the chain
    py = SunStageBlock.from_chain(aiyagari_recipe(), name='py_hh')
    py2 = py.remap({'r': 'rr'}).rename('py_hh2')
    assert py2._chain is py._chain
    ss_py, ss_py2 = py.steady_state({'r': 0.03, 'w': 1.0}), py2.steady_state({'rr': 0.03, 'w': 1.0})
    assert np.isclose(ss_py2['K_supplied'], ss_py['K_supplied'])
    J_py2 = py2.jacobian(ss_py2, ['rr'], ['K_supplied'], T)
    J_py = py.jacobian(ss_py, ['r'], ['K_supplied'], T)
    assert np.allclose(J_py2['K_supplied', 'rr'], J_py['K_supplied', 'r'])


def test_krusell_smith_dag(hh):
    ks = create_model([hh, firm, mkt_clearing], name='ks')
    calibration = {'Z': 1.0, 'alpha': 0.36, 'delta': 0.08}
    ss = ks.solve_steady_state(calibration, {'K': (5.0, 7.0)}, {'asset_mkt': 0.0}, solver='brentq')
    assert abs(ss['asset_mkt']) < 1e-8
    assert abs(ss['K_supplied'] - ss['K']) < 1e-8

    G = ks.solve_jacobian(ss, unknowns=['K'], targets=['asset_mkt'], inputs=['Z'], outputs=['K', 'r'], T=T)
    assert G['K', 'Z'].shape == (T, T)
    assert G['K', 'Z'][0, 0] > 0          # a productivity shock raises savings on impact

    dZ = 1e-4 * 0.8 ** np.arange(T)
    td = ks.solve_impulse_nonlinear(ss, unknowns=['K'], targets=['asset_mkt'], inputs={'Z': dZ}, outputs=['K'], verbose=False)
    lin = ks.solve_impulse_linear(ss, unknowns=['K'], targets=['asset_mkt'], inputs={'Z': dZ}, outputs=['K'])
    assert np.max(np.abs(td['K'] - lin['K'])) < 1e-2 * np.abs(lin['K']).max()

    wind = ks.winding_number(ss, unknowns=['K'], targets=['asset_mkt'], T=30)
    assert int(wind) == 0


def test_bare_leaf_through_the_block():
    """A single stage as a block, against the closed-form Jacobian `0.5 ** (t - s)` of its own map."""
    leaf = SunStageBlock(MODEL, 'contracting_leaf', name='leaf', inputs=['r'])
    assert list(leaf.inputs) == ['r'] and list(leaf.outputs) == ['x_mean']
    ss_l = leaf.steady_state({'r': 1.0})
    assert abs(ss_l['x_mean'] - 2.0) < 1e-8                        # the map's fixed point, `2 env.r`
    assert ss_l.internals['leaf']['D'].shape == (25,)

    Jr = leaf.jacobian(ss_l, ['r'], ['x_mean'], T)['x_mean', 'r']
    closed = np.tril([[0.5 ** (t - s) for s in range(T)] for t in range(T)])
    assert np.max(np.abs(Jr - closed)) < 1e-10

    F = leaf.fake_news_matrix(ss_l, ['r'], ['x_mean'], T)['x_mean']['r']
    assert np.max(np.abs(F[:, 1:])) < 1e-9                         # the news is all in the first column
    # the map is affine in `r`, so the nonlinear path is the Jacobian applied
    shock = 1e-4 * 0.8 ** np.arange(T)
    nonlin = leaf.impulse_nonlinear(ss_l, {'r': shock})['x_mean']
    lin = leaf.impulse_linear(ss_l, {'r': shock})['x_mean']
    assert np.allclose(lin, Jr @ shock)
    assert np.max(np.abs(nonlin - lin)) < 1e-9 * np.abs(lin).max()


def test_array_valued_moment_is_not_a_dag_output(ss):
    """A moment whose value keeps an axis, and a policy: the chain solves, both are internals, and only its scalar moments are outputs."""
    block = SunStageBlock(MODEL, 'by_income_household', name='by_income', inputs=['r', 'w'])
    assert list(block.outputs) == ['K_supplied']
    assert list(block.internals) == ['V', 'D', 'C_by_income', 'savings']
    ss_b = block.steady_state({'r': 0.03, 'w': 1.0})
    assert 'C_by_income' not in ss_b
    read = ss_b.internals['by_income']
    assert read['C_by_income'].shape == (2,) and (read['C_by_income'] > 0).all()
    assert read['savings'].shape == (30, 2) and 0.0 <= read['savings'].min() <= read['savings'].max() <= 12.0
    assert abs(ss_b['K_supplied'] - ss['K_supplied']) < 1e-10 * abs(ss['K_supplied'])
    J = block.jacobian(ss_b, ['r'], ['K_supplied'], T)
    assert J['K_supplied', 'r'].shape == (T, T)
    flat = block.impulse_nonlinear(ss_b, {'r': np.zeros(T)})
    assert np.max(np.abs(flat['K_supplied'])) < 1e-9

    # asked for on a method, it is dropped: `Block.process_outputs` intersects the request with the outputs
    assert list(block.jacobian(ss_b, ['r'], ['C_by_income'], T).outputs) == []
    assert block.fake_news_matrix(ss_b, ['r'], ['C_by_income'], T) == {}
    assert list(block.jacobian(ss_b, ['r'], ['K_supplied', 'C_by_income'], T).outputs) == ['K_supplied']


def test_product_through_the_block():
    """A `⊕` product as a block: two groups on one axis, reporting one population-wide aggregate."""
    grouped = SunStageBlock(MODEL, 'grouped_households', name='grouped', inputs=['r', 'w'])
    assert list(grouped.inputs) == ['r', 'w'] and list(grouped.outputs) == ['K_supplied']
    ss_p = grouped.steady_state({'r': 0.03, 'w': 1.0})
    D = ss_p.internals['grouped']['D']
    assert D.shape == (12, 2, 2)                              # wealth × income × the two groups
    assert abs(D.sum() - 1.0) < 1e-10
    assert abs(ss_p['K_supplied'] - 1.343245408454362) < 1e-10

    J = grouped.jacobian(ss_p, ['r', 'w'], ['K_supplied'], T)
    Jr = J['K_supplied', 'r']
    assert Jr.shape == (T, T) and np.abs(Jr).max() > 1e-3
    assert abs(Jr[0, 3]) > 0.01 * np.abs(Jr).max()                 # the product anticipates, as a chain does

    flat = grouped.impulse_nonlinear(ss_p, {'r': np.zeros(T)})
    assert np.max(np.abs(flat['K_supplied'])) < 1e-9
    delta = 1e-5
    shock = np.zeros(T)
    shock[2] = delta
    up = grouped.impulse_nonlinear(ss_p, {'r': shock})['K_supplied']
    down = grouped.impulse_nonlinear(ss_p, {'r': -shock})['K_supplied']
    fd = (up - down) / (2 * delta)
    assert np.max(np.abs(fd - Jr[:, 2])) < 1e-7 * np.abs(Jr).max()
    lin = grouped.impulse_linear(ss_p, {'r': shock})
    assert np.allclose(lin['K_supplied'], Jr @ shock)


def test_seating_round_trip_and_inertness_before_transition(ss):
    """Seated arrays land element for element; and `transition!` reads only the arrays it is passed."""
    jl, hs = julia_runtime.julia(), julia_runtime.julia().HouseholdStages
    block = SunStageBlock(MODEL, 'aiyagari_household', name='seated', inputs=['r', 'w'])
    adapter, chain = julia_runtime.adapter(), block._chain

    V = np.arange(60, dtype=float).reshape(30, 2)
    D = np.arange(60, dtype=float).reshape(30, 2) / 1770.0
    getattr(adapter, 'seat!')(chain, V, D)
    assert np.array_equal(np.array(hs.V_start_buffer(chain)), V)
    assert np.array_equal(np.array(getattr(hs, 'Λ_end_buffer')(chain)), D)

    V_ss, D_ss = ss.internals['hh']['V'], ss.internals['hh']['D']
    env_path = {k: np.full(T, ss[k], dtype=float) for k in ('r', 'w')}
    def K_path():
        return np.array(getattr(adapter, 'transition!')(chain, env_path, D_ss, V_ss)['moments']['K_supplied'])

    from_junk = K_path()                                       # buffers still hold the arrays above
    getattr(adapter, 'seat!')(chain, V_ss, D_ss)
    assert np.array_equal(K_path(), from_junk)
    assert np.max(np.abs(from_junk - ss['K_supplied'])) < 1e-9  # and the path is the steady state


# A parameter written in Python, in a Julia model file #
#
# Each Python-backed builder is checked against a Julia-native twin from `aiyagari_python.jl`, whose
# income transition reads `env.p` so that a matrix source has a field of its own.

MODEL_PY = os.path.join(os.path.dirname(__file__), '..', 'julia_models', 'aiyagari_python.jl')
PY_CALIBRATION = {'r': 0.03, 'w': 1.0, 'p': 0.2}
PY_INPUTS = ['r', 'w', 'p']


def py_budget(wealth, income, env):
    """A budget map: cash on hand after interest and wages, over the whole layout at once."""
    return (1 + env['r']) * wealth + env['w'] * income


def py_transition(before, after, env):
    """`K[to, from]`: the chance of leaving an income level rises in the level, `env['p']` the scale."""
    return np.where(before == after, 1 - env['p'] * before, env['p'] * before)


def py_consumption(wealth, cell):
    """Consumption: cash on hand less the savings the choice persists."""
    return wealth - cell['destinations']


def twin_blocks(builder, f, name, native='native_twin'):
    """The Python-backed block and its Julia-native twin, built from the same model file."""
    py = SunStageBlock(MODEL_PY, builder, name=name, inputs=PY_INPUTS, builder_args=(f,))
    jl = SunStageBlock(MODEL_PY, native, name=name + '_native', inputs=PY_INPUTS)
    return py, jl


def test_a_python_source_against_its_julia_twin():
    """A budget map written in Python, seated whole and refilled whenever `env` moves."""
    py, jl = twin_blocks('python_budget_twin', py_budget, 'py_budget')

    gap = agrees(py, jl, ['K_supplied'], inputs=PY_INPUTS, calibration=PY_CALIBRATION)
    # the chain is live, not a constant seated once: the moment moves with every input
    ss_py = gap['ss'][0]
    for shocked in PY_INPUTS:
        moved = py.steady_state({**PY_CALIBRATION, shocked: PY_CALIBRATION[shocked] * 1.05})
        assert abs(moved['K_supplied'] - ss_py['K_supplied']) > 1e-4

    # a nonlinear impulse crosses once per date and agrees with the twin's, path for path
    shock = 1e-3 * 0.9 ** np.arange(T)
    path_py = py.impulse_nonlinear(ss_py, {'r': shock})['K_supplied']
    path_jl = jl.impulse_nonlinear(gap['ss'][1], {'r': shock})['K_supplied']
    assert np.max(np.abs(path_py - path_jl)) < 1e-13


def test_a_python_matrix_block_against_its_julia_twin():
    """A transition matrix written in Python, seated as one `M[after, before]` block per fill."""
    py, jl = twin_blocks('python_transition_twin', py_transition, 'py_transition')

    gap = agrees(py, jl, ['K_supplied'], inputs=PY_INPUTS, calibration=PY_CALIBRATION)
    # the transition is the channel `p` moves through, so that column of the Jacobian is not zero
    J = py.jacobian(gap['ss'][0], ['p'], ['K_supplied'], T)
    assert np.abs(J['K_supplied', 'p']).max() > 1e-3
    # mass is conserved, which a block seated transposed would not do
    assert abs(gap['ss'][0].internals['py_transition']['D'].sum() - 1.0) < 1e-10


def test_a_python_cell_integrand_against_its_julia_twin():
    """A moment integrand reading `cell`, called once per cell on the arrays the last pass wrote."""
    py, jl = twin_blocks('python_cell_twin', py_consumption, 'py_cell', native='native_cell_twin')
    assert list(py.outputs) == ['C', 'K_supplied']

    gap = agrees(py, jl, ['C', 'K_supplied'], inputs=PY_INPUTS, calibration=PY_CALIBRATION)

    # in aggregate, labour income (mean 0.75 at p = 0.2) plus the return on wealth, to grid accuracy
    ss_py = gap['ss'][0]
    assert abs(ss_py['C'] - (0.75 + 0.03 * ss_py['K_supplied'])) < 1e-4
    J = py.jacobian(ss_py, ['r'], ['C'], T)
    assert np.abs(J['C', 'r']).max() > 0.1
    assert abs(J['C', 'r'][0, 3]) > 0.01 * np.abs(J['C', 'r']).max()


def test_python_source_shape_refusal():
    """A returned array that cannot seat on the layout is refused by name, at the first fill."""
    import juliacall

    def wrong_rank(wealth, income, env):
        return np.zeros(7)
    block = SunStageBlock(MODEL_PY, 'python_budget_twin', name='py_bad_rank', inputs=PY_INPUTS,
                          builder_args=(wrong_rank,))
    with pytest.raises(juliacall.JuliaError, match=r"wrong_rank.*array of size \(7,\).*size \(30, 2\)"):
        block.steady_state(PY_CALIBRATION)


def test_a_name_no_seating_serves_is_refused():
    """A misspelt axis with a default would otherwise keep its default silently."""
    import juliacall

    def misspelt(income, env, walth=1.0):
        return (1 + env['r']) * walth + env['w'] * income
    with pytest.raises(juliacall.JuliaError, match=r'misspelt.*declares \["walth"\]'):
        SunStageBlock(MODEL_PY, 'python_budget_twin', name='py_misspelt', builder_args=(misspelt,))

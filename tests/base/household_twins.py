"""The two halves of a twin measurement: a household written in Python, and its distance from Julia's.

Nothing here imports juliacall or starts Julia; the importing test module decides whether it is available.
"""

import numpy as np

from sequence_jacobian.blocks.support.sun_stage_block import recipe as mirror
from sequence_jacobian.blocks.support.sun_stage_block.recipe import (
    CRRA, Discrete, GriddedContinuous, GriddedLayout, at_end, chain, source,
)

# The horizon a twin's Jacobian is compared over.
T = 8

# The point a twin is solved at, and the inputs its blocks read.
CALIBRATION = {'r': 0.03, 'w': 1.0}
INPUTS = ['r', 'w']

# The income kernel of the committed fixtures, column-stochastic as the library takes it: `K[to, from]`.
INCOME_KERNEL = np.array([[0.7, 0.3], [0.3, 0.7]]).T


def largest_gap(gaps):
    """The largest of `gaps` in magnitude, a non-finite one reported rather than passed over by `max`."""
    magnitudes = [abs(float(gap)) for gap in gaps]
    unmeasurable = [gap for gap in magnitudes if not np.isfinite(gap)]
    return unmeasurable[0] if unmeasurable else max(magnitudes)


def twin_disagreement(py, jl, outputs, inputs=INPUTS, horizon=T, mode='fd', calibration=None):
    """Largest absolute gap between a Python-backed block and its twin: steady state, then Jacobian."""
    calibration = CALIBRATION if calibration is None else calibration
    ss_py, ss_jl = py.steady_state(calibration), jl.steady_state(calibration)
    moments = largest_gap(ss_py[o] - ss_jl[o] for o in outputs)
    state = largest_gap(np.max(np.abs(ss_py.internals[py.name][k] - ss_jl.internals[jl.name][k]))
                        for k in ss_jl.internals[jl.name])
    J_py = py.jacobian(ss_py, inputs, outputs, horizon, mode=mode)
    J_jl = jl.jacobian(ss_jl, inputs, outputs, horizon)
    jacobian = largest_gap(np.max(np.abs(J_py[o, i] - J_jl[o, i])) for o in outputs for i in inputs)
    scale = largest_gap(np.abs(J_jl[o, i]).max() for o in outputs for i in inputs)
    return {'moments': moments, 'internals': state, 'jacobian': jacobian,
            'jacobian_scale': scale, 'ss': (ss_py, ss_jl)}


def agrees(py, jl, outputs, **comparison):
    """The twin disagreement of `py` from `jl`, asserted within a twin claim's tolerances, and returned."""
    gap = twin_disagreement(py, jl, outputs, **comparison)
    assert gap['moments'] < 1e-13
    assert gap['internals'] < 1e-12
    assert gap['jacobian'] < 1e-10 * gap['jacobian_scale']
    return gap


def aiyagari_recipe(nw=30, wmax=12.0):
    """The Aiyagari household of `tests/julia_models/aiyagari.jl` written in Python."""
    space = GriddedLayout(wealth=GriddedContinuous(0.0, wmax, nw), income=Discrete([0.5, 1.5]))
    shock = mirror.MarkovStage(space, axis="income", transition_matrix=INCOME_KERNEL)
    receipt = mirror.WealthChangeStage(space, axis="wealth", wealth_post=source(
        lambda wealth, income, r, w: (1 + r) * wealth + w * income))
    saves = mirror.ConsumptionSavingsStage(space, axis="wealth", utility=CRRA(1), **{'β': 0.96})
    return chain(shock, receipt, saves).with_moments(K_supplied=at_end("wealth"))

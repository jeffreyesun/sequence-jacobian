"""The tutorial's models: each general equilibrium inside a band, and determinate."""

import importlib.util
import os
from collections import namedtuple

import numpy as np
import pytest

# Checked without importing: importing juliacall starts Julia, which must wait until the
# runtime has registered the Julia package.
if importlib.util.find_spec("juliacall") is None:
    pytest.skip("juliacall is not installed", allow_module_level=True)
if not os.environ.get("HOUSEHOLDSTAGES_PATH"):
    pytest.skip("HOUSEHOLDSTAGES_PATH not set; the Julia package is not available", allow_module_level=True)

from sequence_jacobian.examples import household_stages as tutorial

Model = namedtuple('Model', 'dag band')

# The interval each reported quantity must land in: a converged steady state can still be nonsense.
# `r` and `K/Y` are pinned by `firm_ss`, which reads the firm backwards from the calibration.
SHARED_BAND = {
    'r': (0.0099, 0.0101),                 # the rate the calibration targets
    'beta': (0.90, 1.0),                   # patience, which the calibration solves for
    'impatience less the rate': (1e-4, 0.05),   # positive: precautionary saving holds r below 1/β − 1
    'K/Y': (2.0, 4.5),
    'top wealth mass': (0.0, 1e-8),        # nothing against the top of the grid
    'total mass': (1 - 1e-10, 1 + 1e-10),
    'w': (0.5, 2.0),
}

TUTORIAL_MODELS = {
    'aiyagari': Model(tutorial.aiyagari_dag, {
        **SHARED_BAND,
        'N_supplied': (1 - 1e-9, 1 + 1e-9),    # labor supply is inelastic here
        'goods market': (-1e-8, 1e-8),         # aggregate consumption read off the savings policy
    }),
    'participation': Model(tutorial.participation_dag, {
        **SHARED_BAND,
        'N_supplied': (0.5, 1.2),
        'participation': (0.5, 0.99),          # a choice that is neither everybody nor nobody
    }),
    'life cycle': Model(tutorial.life_cycle_dag, {
        **SHARED_BAND,
        'N_supplied': (1 - 1e-9, 1 + 1e-9),    # the earnings profile is scaled to one unit
        'goods market': (-1e-8, 1e-8),         # the annuity is what closes the resource constraint
        'mass at the floor': (0.0, 0.25),      # the household accumulates: newborns, and little else
        'mean age': (9.0, 12.0),
        'retired share': (0.30, 0.45),
        'age marginal gap': (0.0, 1e-10),      # against the survival products, written out
    }),
    'two asset': Model(tutorial.two_asset_dag, {
        **SHARED_BAND,
        'N_supplied': (1 - 1e-9, 1 + 1e-9),    # labor supply is inelastic here too
        'spread': (0.0049, 0.0051),            # r > r_b > 0, which the target rate and the peg set
        'mass at the bottom of the liquid grid': (0.05, 0.40),
        'mass at the illiquid cap': (0.0, 0.15),
        'liquid share': (0.2, 0.7),
    }),
    'spatial': Model(tutorial.spatial_dag, {
        **SHARED_BAND,
        'N_supplied': (1 - 1e-8, 1 + 1e-8),    # the income process's own mean, over both locations
        'pop_0': (0.5 - 1e-6, 0.5 + 1e-6),     # the symmetric point the two locations share
        'wage gap': (-1e-9, 1e-9),             # symmetric prices, which is what makes it symmetric
        'location asymmetry': (0.0, 1e-9),     # the household's own symmetry, in what it supplies
        'untargeted local asset market': (0.0, 1e-8),   # the condition the steady state does not target
    }),
}


def reported(ss, dag):
    """
    Every quantity a band is stated on, read off the steady state `dag` solved to. The distribution's
    own mass and the mass at the edges of its first axis, wealth in every layout, are read off `D`.
    """
    internals = ss.internals['hh']
    D = np.asarray(internals['D'])
    read = {'r': ss['r'], 'beta': ss['beta'],
            'impatience less the rate': 1 / ss['beta'] - 1 - ss['r'],
            'mass at the floor': float(D[0].sum()),
            'top wealth mass': float(D[-1].sum()),
            'total mass': float(D.sum())}
    if 'K' in ss:
        read['w'] = ss['w']
        read['K/Y'] = ss['K'] / ss['Y']
        read['N_supplied'] = ss['N_supplied']
    if 'C' in ss:
        read['goods market'] = ss['Y'] - ss['C'] - ss['delta'] * ss['K']
    if 'L' in ss:
        read['participation'] = ss['L']
    if dag is tutorial.life_cycle_dag:
        # The age marginal against the demographics written out: the one place the distribution can be
        # held to a closed form.
        by_age = internals['mass_by_age']
        read['mean age'] = float(by_age @ tutorial.ages)
        read['retired share'] = float(by_age[int(tutorial.retire) - 1:].sum())
        read['age marginal gap'] = float(np.abs(by_age - tutorial.age_dist).max())
    if 'B_supplied' in ss:
        # The bottom of the liquid grid and the illiquid cap, off the mass at each pair of positions.
        by_assets = internals['mass_by_assets']
        read.pop('mass at the floor')
        read['mass at the bottom of the liquid grid'] = float(by_assets[0].sum())
        read['mass at the illiquid cap'] = float(by_assets[:, -1].sum())
        read['liquid share'] = ss['B_supplied'] / (ss['B_supplied'] + ss['K'])
        read['spread'] = ss['r'] - ss['r_b']
    if 'pop_0' in ss:
        # Two locations: the wage and the capital-output ratio the shared band names are location 0's
        # wage and the pair's own ratio, and what the two locations share is asserted beside them.
        read['w'] = ss['w_0']
        read['K/Y'] = (ss['K_0'] + ss['K_1']) / (ss['Y_0'] + ss['Y_1'])
        read['N_supplied'] = ss['N_s0'] + ss['N_s1']
        read['pop_0'] = ss['pop_0']
        read['wage gap'] = ss['w_0'] - ss['w_1']
        read['location asymmetry'] = max(abs(ss['K_s0'] - ss['K_s1']),
                                         abs(ss['N_s0'] - ss['N_s1']))
        read['untargeted local asset market'] = abs(ss['asset_mkt_0'])
    return read


@pytest.mark.parametrize('model', TUTORIAL_MODELS.values(), ids=list(TUTORIAL_MODELS))
def test_every_tutorial_model_lands_in_its_band_and_is_determinate(model):
    """Each tutorial DAG solves to an equilibrium inside its band, with winding number zero."""
    _, ss, dynamic, unknowns, targets, _ = model.dag()
    read = reported(ss, model.dag)
    for name, (lo, hi) in model.band.items():
        assert lo <= read[name] <= hi, f"{name} = {read[name]!r}, band ({lo}, {hi})"

    assert int(dynamic.winding_number(ss, unknowns, targets, T=200, n_sample=512)) == 0

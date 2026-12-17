"""The households of sections 1 to 5 of the HouseholdStages tutorial, and the DAGs that close them.

One builder per household, handing back the recipe of stage nodes that
`blocks/support/sun_stage_block/recipe.py` composes, and one `dag()` per model, returning what
`examples/krusell_smith.py`'s own `dag()` returns: the steady-state model, its solution, the dynamic
model, the unknowns, the targets and the shocks. The notebook `notebooks/household_stages.ipynb`
teaches these models cell by cell, and this module states them as the notebook does, without the prose.

Importing this module starts Julia, `recipe` reaching juliacall at import. No `__init__.py`
imports it, so `import sequence_jacobian` does not: the package's own import stays clear of the
integration, and the notebook and the tests name this module themselves.

The households of sections 1 to 4 close against the same three `@simple` blocks — a Cobb-Douglas firm,
its steady-state inverse, and clearing for capital and labor. What differs between sections is the
household, and each section calibrates its own discount factor against a target real rate; section 4
adds one pegged rate to the calibration, for the second asset no market clears. Section 5 has two
locations, so it carries a closure of its own built in the same three parts, with one firm and one pair
of markets per location.
"""

import numpy as np

from .. import grids, create_model, simple
from ..blocks.sun_stage_block import SunStageBlock
from ..blocks.support.sun_stage_block.recipe import (
    GriddedLayout, GriddedContinuous, Discrete,
    MarkovStage, WealthChangeStage, ConsumptionSavingsStage,
    LogitChoiceStage, ContinuousArgmaxStage, EntryStage, ForgetfulSumStage, MigrationStage,
    chain, source, python_closure, calibrated, CRRA, consumption, at_start, at_end)

'''Part 1: the closure the sequence shares'''


@simple
def firm(K, N, Z, alpha, delta):
    """
    Cobb-Douglas production: the rental rate net of depreciation, the wage, and output.
    """
    r = alpha * Z * (K(-1) / N) ** (alpha - 1) - delta
    w = (1 - alpha) * Z * (K(-1) / N) ** alpha
    Y = Z * K(-1) ** alpha * N ** (1 - alpha)
    return r, w, Y


@simple
def firm_ss(r, Y, N, alpha, delta):
    """
    The firm read backwards: `(K, Z, w)` from targets for `(Y, r)` and the labor the household supplies.
    """
    K = alpha * Y / (r + delta)
    Z = Y / K ** alpha / N ** (1 - alpha)
    w = (1 - alpha) * Z * (K / N) ** alpha
    return K, Z, w


@simple
def mkt_clearing(K, K_supplied, N, N_supplied):
    """
    Capital and labor market clearing, both against aggregates the household block reports.
    """
    asset_mkt = K_supplied - K
    labor_mkt = N_supplied - N
    return asset_mkt, labor_mkt


@simple
def local_firms(K_0, K_1, N_0, N_1, A_0, A_1, alpha, delta):
    """
    A Cobb-Douglas firm in each of two locations: the rental rate net of depreciation, the wage and
    output, all read at that location's own capital, labor and productivity.
    """
    r_0 = alpha * A_0 * (K_0(-1) / N_0) ** (alpha - 1) - delta
    r_1 = alpha * A_1 * (K_1(-1) / N_1) ** (alpha - 1) - delta
    w_0 = (1 - alpha) * A_0 * (K_0(-1) / N_0) ** alpha
    w_1 = (1 - alpha) * A_1 * (K_1(-1) / N_1) ** alpha
    Y_0 = A_0 * K_0(-1) ** alpha * N_0 ** (1 - alpha)
    Y_1 = A_1 * K_1(-1) ** alpha * N_1 ** (1 - alpha)
    return r_0, r_1, w_0, w_1, Y_0, Y_1


@simple
def local_firms_ss(r, Y_0, Y_1, N_0, N_1, alpha, delta):
    """
    Both firms read backwards: each location's capital, productivity and wage from targets for its
    output and for the rate, which is common to the two.
    """
    K_0 = alpha * Y_0 / (r + delta)
    K_1 = alpha * Y_1 / (r + delta)
    A_0 = Y_0 / K_0 ** alpha / N_0 ** (1 - alpha)
    A_1 = Y_1 / K_1 ** alpha / N_1 ** (1 - alpha)
    w_0 = (1 - alpha) * A_0 * (K_0 / N_0) ** alpha
    w_1 = (1 - alpha) * A_1 * (K_1 / N_1) ** alpha
    r_0 = r
    r_1 = r
    return K_0, K_1, A_0, A_1, w_0, w_1, r_0, r_1


@simple
def spatial_clearing(K_0, K_1, K_s0, K_s1, N_0, N_1, N_s0, N_s1):
    """
    Each location's capital and labor market, and the two capital markets summed.

    The sum is what the steady state targets, the two locations' own capital markets clearing
    separately by the symmetry of the point; the dynamic model targets all four.
    """
    asset_mkt_0 = K_s0 - K_0
    asset_mkt_1 = K_s1 - K_1
    labor_mkt_0 = N_s0 - N_0
    labor_mkt_1 = N_s1 - N_1
    asset_mkt = asset_mkt_0 + asset_mkt_1
    return asset_mkt_0, asset_mkt_1, labor_mkt_0, labor_mkt_1, asset_mkt


'''Part 2: the households'''

# The income process every household draws from, and the wealth grid of sections 1, 2 and 5.
e_grid, pi_e, Pi = grids.markov_rouwenhorst(rho=0.95, sigma=0.5, N=3)
a_grid = np.geomspace(1, 61, 30) - 1    # 30 points on [0, 60], denser near 0


def aiyagari_household():
    """
    Section 1: an income draw, receipt of interest and wages, and a consumption-savings choice.
    """
    space = GriddedLayout(wealth=GriddedContinuous(a_grid), income=Discrete(e_grid))

    def cash_on_hand(wealth, income, r, w):
        """interest and wages on top of last period's assets."""
        return (1 + r) * wealth + w * income

    shock = MarkovStage(space, axis='income', transition_matrix=Pi.T)
    earn = WealthChangeStage(space, axis='wealth', wealth_post=source(cash_on_hand))
    save = ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0), β=calibrated('beta'))
    save.with_moments(C=at_start(consumption()))
    return chain(shock, earn, save).with_moments(K_supplied=at_end('wealth'), N_supplied=at_end('income'))


def participation_household():
    """
    Section 2: section 1's household with a logit participation choice before the budget. Working costs
    0.55 in utility, and a non-worker lives on the benefit `b`. The workers and the mass at each level of
    wealth and income are read where the household has just chosen.
    """
    space = GriddedLayout(wealth=GriddedContinuous(a_grid), income=Discrete(e_grid),
                          work=Discrete([0., 1.]))
    work_cost = np.array([[0., 0.],
                          [0.55, 0.55]])

    def cash_on_hand(wealth, income, work, r, w, b):
        """interest, and wages for a worker or the benefit for a non-worker."""
        return (1 + r) * wealth + w * income * work + b * (1 - work)

    def labor_supply(income, work):
        """efficiency units supplied, zero for a non-worker."""
        return income * work

    shock = MarkovStage(space, axis='income', transition_matrix=Pi.T)
    participate = LogitChoiceStage(space, axis='work', cost_matrix=work_cost, ε=0.2)
    participate.with_moments(work_by_wealth=at_end('work', by=('wealth', 'income')),
                             mass_by_wealth=at_end(1.0, by=('wealth', 'income')))
    earn = WealthChangeStage(space, axis='wealth', wealth_post=source(cash_on_hand))
    save = ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0), β=calibrated('beta'))
    return chain(shock, participate, earn, save).with_moments(
        K_supplied=at_end('wealth'), N_supplied=at_end(source(labor_supply)), L=at_end('work'))


# The demographics of section 3: 22 ages, the first 12 working, survival flat through working life and
# tapering through retirement, and the stationary age distribution it implies.
ages = np.arange(1.0, 23.0)                                     # 1, ..., 22
survival = np.concatenate([[1.0], np.full(11, 0.995), np.linspace(0.995, 0.85, 10)])    # probability of surviving to each age
age_dist = np.cumprod(survival) / np.cumprod(survival).sum()    # stationary age distribution
retire, pension = 13.0, 0.05                                    # first retired age, pension in efficiency units


def survival_rate(age):
    """the probability of surviving to `age`."""
    return np.interp(age, ages, survival)


def age_earnings(age):
    """efficiency units by age, scaled so that the stationary population supplies one per head."""
    eta = np.where(age < retire, 0.4 + 0.1235 * age - 0.0095 * age ** 2, pension)
    return eta / (age_dist @ np.where(ages < retire, 0.4 + 0.1235 * ages - 0.0095 * ages ** 2, pension))


def life_cycle_household():
    """
    Section 3: section 1's household with an age axis. Survivors age by one, newborns enter with zero
    assets, and the assets of the dying are paid to survivors as an annuity. Assets and mass are also
    reported by age.
    """
    a_grid_lc = np.geomspace(1, 21, 24) - 1
    space = GriddedLayout(wealth=GriddedContinuous(a_grid_lc), income=Discrete(e_grid),
                          age=Discrete(ages))
    Pi_age = np.diag(survival[1:], -1)    # survivors move up by one age
    newborns = np.zeros((len(a_grid_lc), len(e_grid), len(ages)))
    newborns[0, :, 0] = age_dist[0] * pi_e    # newborns start at age 1 with zero assets

    def cash_on_hand(wealth, income, age, r, w):
        """the annuity return on last period's assets, and age-specific wages."""
        return (1 + r) / survival_rate(age) * wealth + w * income * age_earnings(age)

    def labor_supply(income, age):
        """efficiency units supplied at each age."""
        return income * age_earnings(age)

    aging = MarkovStage(space, axis='age', transition_matrix=Pi_age)
    entry = EntryStage(space, entry=newborns)
    shock = MarkovStage(space, axis='income', transition_matrix=Pi.T)
    earn = WealthChangeStage(space, axis='wealth', wealth_post=source(cash_on_hand))
    save = ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0), β=calibrated('beta'))
    save.with_moments(C=at_start(consumption()))
    return chain(aging, entry, shock, earn, save).with_moments(
        K_supplied=at_end('wealth'), N_supplied=at_end(source(labor_supply)),
        assets_by_age=at_end('wealth', by='age'), mass_by_age=at_end(1.0, by='age'))


def two_asset_household():
    """
    Section 4: a liquid asset and an illiquid one. The household chooses its illiquid position on an
    auxiliary `choice` axis, pays the deposit and an adjustment cost out of liquid assets, updates the
    illiquid position, sums the `choice` axis out, and then saves in the liquid asset. The mass at each
    pair of asset positions is also reported.
    """
    b_grid = np.geomspace(1, 17, 16) - 1      # liquid
    a_grid_2a = np.geomspace(1, 15, 12) - 1   # illiquid
    axes = dict(liquid=GriddedContinuous(b_grid), illiquid=GriddedContinuous(a_grid_2a),
                income=Discrete(e_grid))
    small = GriddedLayout(**axes, choice=GriddedContinuous(np.array([0.0])))
    full = GriddedLayout(**axes, choice=GriddedContinuous(a_grid_2a))
    kappa, a_bar, penalty = 0.08, 1.0, 1e4

    def cash_on_hand(liquid, income, r_b, w):
        """interest on liquid assets and wages."""
        return (1 + r_b) * liquid + w * income

    def deposit_cost(illiquid, choice, r):
        """the deposit into the illiquid asset and its adjustment cost."""
        d = choice - (1 + r) * illiquid
        return d + kappa * d ** 2 / (illiquid + a_bar)

    def affordable(after, before, liquid, illiquid, r):
        """zero for a deposit the household can pay for, a steep penalty otherwise."""
        shortfall = np.minimum(liquid - deposit_cost(illiquid, after, r), 0.0)
        return -penalty * shortfall ** 2

    def after_deposit(liquid, illiquid, choice, r):
        """liquid assets after the deposit and its cost, floored for choices the penalty rules out."""
        return np.maximum(liquid - deposit_cost(illiquid, choice, r), 1e-6)

    def new_illiquid(choice):
        """the illiquid position chosen."""
        return choice

    shock = MarkovStage(small, axis='income', transition_matrix=Pi.T)
    earn = WealthChangeStage(small, axis='liquid', wealth_post=source(cash_on_hand))
    choose = ContinuousArgmaxStage(small, full, axis='choice', reward=python_closure(affordable))
    pay = WealthChangeStage(full, axis='liquid', wealth_post=source(after_deposit))
    deposit = WealthChangeStage(full, axis='illiquid', wealth_post=source(new_illiquid))
    forget = ForgetfulSumStage(full, axis='choice')
    save = ConsumptionSavingsStage(small, axis='liquid', utility=CRRA(2.0), β=calibrated('beta'))
    return chain(shock, earn, choose, pay, deposit, forget, save).with_moments(
        K_supplied=at_end('illiquid'), B_supplied=at_end('liquid'), N_supplied=at_end('income'),
        mass_by_assets=at_end(1.0, by=('liquid', 'illiquid')))


def spatial_household():
    """
    Section 5: section 1's household on two locations, with a logit migration choice before the budget,
    which reads the prices of the location just chosen. Moments are reported one per location.
    """
    space = GriddedLayout(wealth=GriddedContinuous(a_grid), income=Discrete(e_grid),
                          location=Discrete([0., 1.]))
    moving_cost = np.array([[0., 0.4],
                            [0.4, 0.]])

    def cash_on_hand(wealth, income, location, r_0, r_1, w_0, w_1):
        """interest and wages at the prices of the household's location."""
        r = np.where(location == 0, r_0, r_1)
        w = np.where(location == 0, w_0, w_1)
        return (1 + r) * wealth + w * income

    shock = MarkovStage(space, axis='income', transition_matrix=Pi.T)
    move = MigrationStage(space, axis='location', migration_cost=moving_cost, ε=0.3)
    earn = WealthChangeStage(space, axis='wealth', wealth_post=source(cash_on_hand))
    save = ConsumptionSavingsStage(space, axis='wealth', utility=CRRA(2.0), β=calibrated('beta'))
    return chain(shock, move, earn, save).with_moments(
        K_s0=at_end(source(lambda wealth, location: wealth * (location == 0))),
        K_s1=at_end(source(lambda wealth, location: wealth * (location == 1))),
        N_s0=at_end(source(lambda income, location: income * (location == 0))),
        N_s1=at_end(source(lambda income, location: income * (location == 1))),
        pop_0=at_end(source(lambda location: 1. * (location == 0))))


'''Part 3: the DAGs'''

calibration = {'r': 0.01, 'Y': 1.0, 'alpha': 0.11, 'delta': 0.025}


def aiyagari_dag():
    """
    Section 1 in general equilibrium: the discount factor and labor that clear both markets at the target
    real rate, and the dynamic model around that point.
    """
    return _dag(aiyagari_household(), calibration, {'beta': 0.98, 'N': 1.0}, name='Krusell-Smith')


def participation_dag():
    """
    Section 2 in general equilibrium, with the benefit `b` in the calibration.
    """
    return _dag(participation_household(), {**calibration, 'b': 0.2},
                {'beta': 0.97, 'N': 0.85}, name='Participation')


def life_cycle_dag():
    """
    Section 3 in general equilibrium.
    """
    return _dag(life_cycle_household(), calibration, {'beta': 0.97, 'N': 1.0}, name='Life cycle')


def two_asset_dag():
    """
    Section 4 in general equilibrium: the illiquid asset is capital, and the liquid asset pays the fixed
    rate `r_b` with no market clearing it.
    """
    return _dag(two_asset_household(), {**calibration, 'r_b': 0.005},
                {'beta': 0.97, 'N': 1.0}, name='Two-Asset')


def spatial_dag():
    """
    Section 5 in general equilibrium, shocked by one location's productivity. The steady state is
    symmetric, so it targets the two asset markets summed and each location's labor market; the
    dynamic model targets all four. The solver is asked for `1e-9` because the distribution the moments
    are read off carries a mass error near `1e-11`.
    """
    hh = SunStageBlock.from_chain(spatial_household(), name='hh')
    model_ss = create_model([hh, local_firms_ss, spatial_clearing], name='Two-Location SS')
    model = create_model([hh, local_firms, spatial_clearing], name='Two-Location')
    calibration_loc = {'r': 0.01, 'Y_0': 0.5, 'Y_1': 0.5, 'alpha': 0.11, 'delta': 0.025}
    unknowns_loc_ss = {'beta': 0.971, 'N_0': 0.5, 'N_1': 0.5}
    targets_loc_ss = {'asset_mkt': 0., 'labor_mkt_0': 0., 'labor_mkt_1': 0.}
    ss = model_ss.solve_steady_state(calibration_loc, unknowns_loc_ss, targets_loc_ss,
                                     solver='hybr', ttol=1e-9)
    return (model_ss, ss, model, ['K_0', 'K_1', 'N_0', 'N_1'],
            ['asset_mkt_0', 'asset_mkt_1', 'labor_mkt_0', 'labor_mkt_1'], ['A_0'])


def _dag(household, calibration, unknowns_ss, name):
    """
    One model of sections 1 to 4 around a household recipe: the steady-state DAG solved for the
    discount factor and labor, and the dynamic DAG in the same three blocks.

    The steady-state DAG reads the firm backwards, so the real rate and output are targets and the
    capital stock follows; the dynamic DAG reads it forwards at the `Z` the calibration implied, so
    the unknowns become quantities.
    """
    hh = SunStageBlock.from_chain(household, name='hh')
    model_ss = create_model([hh, firm_ss, mkt_clearing], name=f'{name} SS')
    model = create_model([hh, firm, mkt_clearing], name=name)
    targets_ss = {'asset_mkt': 0., 'labor_mkt': 0.}
    ss = model_ss.solve_steady_state(calibration, unknowns_ss, targets_ss, solver='hybr')
    return model_ss, ss, model, ['K', 'N'], ['asset_mkt', 'labor_mkt'], ['Z']

import copy

import pytest

from optimizer.app import app
from optimizer.optimizer import BatteryConfig, GridConfig, OptimizationStrategy, Optimizer, TimeSeriesData

ETA = 0.95
T = 8
GOAL_SLOT = 6
GOAL = 30000.
C_MAX = 11000.
# what the last hour before the goal stores at full power
WINDOW = C_MAX * ETA
CAP = GOAL - WINDOW

# cheap early, expensive late: without a cap the vehicle charges at the start
REQUEST = {
    'batteries': [{
        'charge_from_grid': True, 'discharge_to_grid': False,
        's_min': 0, 's_max': 40000, 's_initial': 10000,
        'c_min': 0, 'c_max': C_MAX, 'd_max': 0, 'p_a': 0.1e-3,
        's_goal': [GOAL if t == GOAL_SLOT else 0 for t in range(T)],
    }],
    'eta_c': ETA, 'eta_d': ETA,
    'grid': {},
    'strategy': {'charging_strategy': 'none', 'discharging_strategy': 'none'},
    'time_series': {
        'dt': [3600] * T, 'gt': [500] * T, 'ft': [0] * T,
        'p_N': [0.1e-3] * 4 + [0.3e-3] * 4, 'p_E': [0.05e-3] * T,
    },
}


def capped(cap=CAP, **battery):
    request = copy.deepcopy(REQUEST)
    request['batteries'][0].update(battery, s_cap=[cap if t == GOAL_SLOT - 1 else 0 for t in range(T)])
    return request


def solve(request):
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result['status'] == 'Optimal'
    bat = result['batteries'][0]
    return bat['charging_power'], bat['state_of_charge']


def test_without_cap_charges_early():
    charge, soc = solve(REQUEST)
    assert charge[GOAL_SLOT] == pytest.approx(0, abs=1)
    assert soc[GOAL_SLOT] >= GOAL - 1


def test_cap_holds_the_window_back():
    charge, soc = solve(capped())
    assert soc[GOAL_SLOT - 1] == pytest.approx(CAP, abs=1)
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)
    assert soc[GOAL_SLOT] == pytest.approx(GOAL, abs=1)


def test_cap_ends_with_its_step():
    # s_max stays the limit after the cap: a later goal above it is charged
    request = capped()
    request['batteries'][0]['s_goal'][T - 1] = 38000.
    _, soc = solve(request)
    assert soc[GOAL_SLOT - 1] == pytest.approx(CAP, abs=1)
    assert soc[T - 1] == pytest.approx(38000., abs=1)


def test_cap_holds_against_negative_prices():
    request = capped()
    request['time_series']['p_N'][:4] = [-0.2e-3] * 4
    charge, soc = solve(request)
    assert soc[GOAL_SLOT - 1] == pytest.approx(CAP, abs=1)
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)


def test_cap_holds_against_the_export_limit():
    # solar beyond the export limit is lost rather than charged into the held back room
    request = capped()
    request['grid'] = {'p_max_exp': 1000}
    request['time_series']['ft'][:4] = [20000] * 4
    charge, soc = solve(request)
    assert soc[GOAL_SLOT - 1] == pytest.approx(CAP, abs=1)
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)
    assert soc[GOAL_SLOT] == pytest.approx(GOAL, abs=1)


def test_window_too_short_solves_and_misses_the_goal():
    # the cap leaves 18 kWh for an hour that stores 10.45 kWh
    charge, soc = solve(capped(12000.))
    assert soc[GOAL_SLOT - 1] == pytest.approx(12000., abs=1)
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)
    assert soc[GOAL_SLOT] == pytest.approx(12000. + WINDOW, abs=1)


def test_cap_below_the_initial_state_solves():
    charge, soc = solve(capped(5000.))
    assert soc[GOAL_SLOT - 1] == pytest.approx(10000., abs=1)
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)


def test_cap_with_minimum_charge_power():
    charge, soc = solve(capped(c_min=4140))
    assert soc[GOAL_SLOT - 1] <= CAP + 1
    assert charge[GOAL_SLOT] == pytest.approx(C_MAX, abs=1)
    assert soc[GOAL_SLOT] == pytest.approx(GOAL, abs=1)


def test_cap_length_is_validated():
    request = capped()
    request['batteries'][0]['s_cap'] = [0.] * (T - 1)
    assert app.test_client().post('/optimize/charge-schedule', json=request).status_code == 400


def build(request):
    series = request['time_series']
    optimizer = Optimizer(
        strategy=OptimizationStrategy(charging_strategy='none', discharging_strategy='none'),
        grid=GridConfig(p_max_imp=None, p_max_exp=None, prc_p_exc_imp=None),
        batteries=[BatteryConfig(
            charge_from_grid=bat['charge_from_grid'], discharge_to_grid=bat['discharge_to_grid'],
            s_capacity=bat['s_max'], s_min=bat['s_min'], s_max=bat['s_max'], s_initial=bat['s_initial'],
            s_goal=bat.get('s_goal'), s_cap=bat.get('s_cap'),
            c_min=bat['c_min'], c_max=bat['c_max'], d_max=bat['d_max'], p_a=bat['p_a']) for bat in request['batteries']],
        time_series=TimeSeriesData(dt=series['dt'], gt=series['gt'], ft=series['ft'], p_N=series['p_N'], p_E=series['p_E']),
        eta_c=ETA, eta_d=ETA, M=1e6)
    optimizer.create_model()
    return optimizer.problem


def test_cap_adds_no_variables_or_rows():
    with_cap = build(capped(c_min=4140))
    without_cap = build({**REQUEST, 'batteries': [{**REQUEST['batteries'][0], 'c_min': 4140}]})
    assert len(with_cap.variables()) == len(without_cap.variables())
    assert len(with_cap.constraints()) == len(without_cap.constraints())

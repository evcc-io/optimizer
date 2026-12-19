import copy

import pytest

from optimizer.app import app

T = 4
C_MAX = 10000.
C_MAX_IMP = 3000.

# cheap import early, expensive late: the battery grid charges in the cheap steps
REQUEST = {
    'batteries': [{
        'charge_from_grid': True, 'discharge_to_grid': False,
        's_min': 0, 's_max': 40000, 's_initial': 0,
        'c_min': 0, 'c_max': C_MAX, 'd_max': 10000, 'p_a': 0.3e-3,
    }],
    'eta_c': 0.95, 'eta_d': 0.95,
    'grid': {},
    'strategy': {'charging_strategy': 'none', 'discharging_strategy': 'none'},
    'time_series': {
        'dt': [3600] * T, 'gt': [500] * T, 'ft': [0] * T,
        'p_N': [0.1e-3] * 2 + [0.5e-3] * 2, 'p_E': [0.05e-3] * T,
    },
}


def solve(request):
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result['status'] == 'Optimal'
    return result['batteries'][0]['charging_power']


def with_c_max_imp(request=REQUEST, c_max_imp=C_MAX_IMP):
    request = copy.deepcopy(request)
    request['batteries'][0]['c_max_imp'] = c_max_imp
    return request


def test_without_c_max_imp_charges_at_c_max():
    charge = solve(REQUEST)
    assert charge[0] == pytest.approx(C_MAX, abs=1)


def test_c_max_imp_caps_grid_charging():
    charge = solve(with_c_max_imp())
    assert max(charge) == pytest.approx(C_MAX_IMP, abs=1)


def test_c_max_imp_keeps_c_max_for_surplus():
    # surplus covers full power charging and still exports
    request = copy.deepcopy(REQUEST)
    request['time_series']['ft'] = [12000.] + [0] * (T - 1)
    charge = solve(with_c_max_imp(request))
    assert charge[0] == pytest.approx(C_MAX, abs=1)
    assert max(charge[1:]) <= C_MAX_IMP + 1


def test_c_max_imp_above_c_max_is_ignored():
    charge = solve(with_c_max_imp(c_max_imp=2 * C_MAX))
    assert charge[0] == pytest.approx(C_MAX, abs=1)

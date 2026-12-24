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


@pytest.mark.parametrize('grid', [{'p_max_imp': 0}, {'p_max_imp': 0, 'prc_p_exc_imp': 1e-6}])
def test_c_max_imp_holds_when_import_exceeds_its_limit(grid):
    request = with_c_max_imp()
    request['grid'] = grid
    charge = solve(request)
    assert max(charge) <= C_MAX_IMP + 1


def test_charge_demand_of_a_capped_battery_pulls_the_surplus():
    # exporting pays more than storing, only the demand makes the battery charge
    request = with_c_max_imp()
    request['batteries'][0].update({'p_a': 0, 'p_demand': [C_MAX] + [0] * (T - 1)})
    request['time_series'].update({'ft': [12000.] + [0] * (T - 1), 'p_N': [0.5e-3] * T, 'p_E': [0.4e-3] * T})
    charge = solve(request)
    assert charge[0] == pytest.approx(C_MAX, abs=1)


def test_c_max_imp_above_c_max_is_ignored():
    charge = solve(with_c_max_imp(c_max_imp=2 * C_MAX))
    assert charge[0] == pytest.approx(C_MAX, abs=1)


def test_c_max_imp_keeps_c_max_for_surplus_with_uncertainty():
    request = copy.deepcopy(REQUEST)
    request['time_series']['ft'] = [12000.] + [0] * (T - 1)
    request['uncertainty'] = {'ft_dev': 0.3, 'gt_dev': 0.2, 'budget': 2}
    charge = solve(with_c_max_imp(request))
    assert charge[0] == pytest.approx(C_MAX, abs=1)


def test_c_max_imp_adds_surplus_to_grid_share():
    # 2 kW surplus after the load charges on top of the capped grid share while the step imports
    request = copy.deepcopy(REQUEST)
    request['time_series']['ft'] = [2500.] + [0] * (T - 1)
    charge = solve(with_c_max_imp(request))
    assert charge[0] == pytest.approx(C_MAX_IMP + 2000, abs=1)
    assert max(charge[1:]) <= C_MAX_IMP + 1


def test_c_max_imp_batteries_share_surplus():
    request = copy.deepcopy(REQUEST)
    request['time_series']['ft'] = [2500.] + [0] * (T - 1)
    request = with_c_max_imp(request)
    request['batteries'].append(copy.deepcopy(request['batteries'][0]))
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    first, second = (b['charging_power'] for b in response.get_json()['batteries'])
    assert first[0] + second[0] == pytest.approx(2 * C_MAX_IMP + 2000, abs=1)


def test_c_max_imp_only_caps_its_own_battery():
    request = with_c_max_imp()
    request['batteries'].append(copy.deepcopy(REQUEST['batteries'][0]))
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    capped, free = (b['charging_power'] for b in response.get_json()['batteries'])
    assert max(capped) <= C_MAX_IMP + 1
    assert max(free) == pytest.approx(C_MAX, abs=1)


def test_c_max_imp_ignored_without_charge_from_grid():
    request = with_c_max_imp()
    request['batteries'][0]['charge_from_grid'] = False
    request['time_series']['ft'] = [12000.] + [0] * (T - 1)
    charge = solve(request)
    assert charge[0] == pytest.approx(C_MAX, abs=1)


def test_c_min_above_c_max_imp_is_rejected():
    request = with_c_max_imp()
    request['batteries'][0]['c_min'] = 4000
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 400
    assert 'batteries.0.c_min' in str(response.get_json())

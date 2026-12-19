import copy

import pytest

from optimizer.app import app

T = 4

# cheap import, nothing to serve but the battery: any charging has to come from the grid
IMPORT_REQUEST = {
    'batteries': [{
        'charge_from_grid': False, 'discharge_to_grid': False,
        's_min': 0, 's_max': 40000, 's_initial': 0,
        'c_min': 0, 'c_max': 10000, 'd_max': 10000, 'p_a': 0.3e-3,
    }],
    'eta_c': 0.95, 'eta_d': 0.95,
    'grid': {},
    'strategy': {'charging_strategy': 'none', 'discharging_strategy': 'none'},
    'time_series': {
        'dt': [3600] * T, 'gt': [500] * T, 'ft': [0] * T,
        'p_N': [0.1e-3] * T, 'p_E': [0.05e-3] * T,
    },
}

# full battery, expensive export: any export has to come from the battery
EXPORT_REQUEST = copy.deepcopy(IMPORT_REQUEST)
EXPORT_REQUEST['batteries'][0].update(s_initial=30000, p_a=0.01e-3)
EXPORT_REQUEST['time_series'].update(p_N=[0.3e-3] * T, p_E=[0.3e-3] * T)


def solve(request, grid):
    request = copy.deepcopy(request)
    request['grid'] = grid
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


@pytest.mark.parametrize('grid', [
    {'p_max_imp': 0, 'prc_p_exc_imp': 1e-6},
    {'p_max_imp': 0},
    {'p_max_imp': 100, 'prc_p_exc_imp': 1e-6},
    {'p_max_imp': 100},
])
def test_import_excess_does_not_bypass_charge_from_grid(grid):
    result = solve(IMPORT_REQUEST, grid)
    assert max(result['batteries'][0]['charging_power']) == pytest.approx(0, abs=1)


@pytest.mark.parametrize('grid', [{'p_max_exp': 0}, {'p_max_exp': 100}])
def test_export_excess_does_not_bypass_discharge_to_grid(grid):
    result = solve(EXPORT_REQUEST, grid)
    assert max(result['batteries'][0]['discharging_power']) <= 500 + 1

import copy
import json

import pytest

from optimizer.app import app

T = 8
C_MAX = 6000.

# cheap night, expensive day. The import limit leaves 2.5 kW beside the load in the second half of the night
REQUEST = {
    'batteries': [{
        'charge_from_grid': True, 'discharge_to_grid': False,
        's_min': 0, 's_max': 9000, 's_initial': 0,
        'c_min': 0, 'c_max': C_MAX, 'd_max': 6000, 'p_a': 0, 'c_imp_fixed': True,
    }],
    'eta_c': 1, 'eta_d': 1,
    'grid': {'p_max_imp': 7000},
    'strategy': {'charging_strategy': 'charge_before_export', 'discharging_strategy': 'discharge_before_import'},
    'time_series': {
        'dt': [900] * T, 'gt': [250, 250, 1125, 1125, 1500, 1500, 1500, 1500], 'ft': [0] * T,
        'p_N': [0.1e-3] * 4 + [0.5e-3] * 4, 'p_E': [0.05e-3] * T,
    },
}


def solve(request):
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result['status'] == 'Optimal'
    # W
    return [4 * c for c in result['batteries'][0]['charging_power']]


def test_grid_charging_is_on_or_off():
    request = copy.deepcopy(REQUEST)
    request['batteries'][0]['c_imp_fixed'] = False
    assert any(1 < c < C_MAX - 1 for c in solve(request))

    assert solve(REQUEST) == pytest.approx([C_MAX, C_MAX] + [0] * 6, abs=1)


def test_last_step_fills_the_battery():
    request = copy.deepcopy(REQUEST)
    # lossless cycling would tie with charging once
    request['batteries'][0].update(s_max=2000, eta_c=0.95, eta_d=0.95)
    # 1500 Wh in a full step, the rest up to 2000 Wh stored in another
    assert sorted(solve(request))[-2:] == pytest.approx([4 * (2000 / 0.95 - 1500), C_MAX], abs=1)


def test_last_step_fills_up_to_the_cap():
    request = copy.deepcopy(REQUEST)
    request['batteries'][0].update(s_cap=[1700] * T, eta_c=0.95, eta_d=0.95)
    # like s_max: 1500 Wh in a full step, the rest up to the cap of 1700 Wh stored in another
    assert sorted(solve(request))[-2:] == pytest.approx([4 * (1700 / 0.95 - 1500), C_MAX], abs=1)


def test_surplus_charges_at_any_power():
    request = copy.deepcopy(REQUEST)
    request['time_series']['ft'] = [0, 0, 1625, 0, 0, 0, 0, 0]
    request['time_series']['p_N'] = [0.5e-3] * T
    assert solve(request) == pytest.approx([0, 0, 2000, 0, 0, 0, 0, 0], abs=1)


def test_grid_charge_power_is_c_max_imp():
    request = copy.deepcopy(REQUEST)
    request['batteries'][0]['c_max_imp'] = 2000
    assert solve(request)[:4] == pytest.approx([2000] * 4, abs=1)


def test_later_steps_keep_continuous_grid_charging():
    request = copy.deepcopy(REQUEST)
    ts = request['time_series']
    # twelve hours at the high price first
    for key, value in (('dt', 900), ('gt', 0), ('ft', 0), ('p_N', 0.5e-3), ('p_E', 0.05e-3)):
        ts[key] = [value] * 48 + ts[key]
    assert any(1 < c < C_MAX - 1 for c in solve(request))


def test_own_efficiency():
    request = copy.deepcopy(REQUEST)
    request['batteries'][0].update(eta_c=0.9, eta_d=0.9)
    request['uncertainty'] = {'budget': 4, 'ft_dev': 0.1, 'gt_dev': 0.4}
    assert solve(request)[:4] == pytest.approx([C_MAX, C_MAX, 0, 0], abs=1)


@pytest.mark.parametrize('battery, expected', [
    ({}, True),
    ({'c_imp_fixed': False}, False),
    ({'charge_from_grid': False}, False),
])
def test_solve_line_tells_whether_the_flag_applies(battery, expected, capsys):
    request = copy.deepcopy(REQUEST)
    request['batteries'][0].update(battery)
    # the line is printed once the response is closed
    app.test_client().post('/optimize/charge-schedule', json=request).close()
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith('{"solve"'))
    assert json.loads(line)['solve']['c_imp_fixed'] is expected

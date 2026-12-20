import copy

import pytest

from optimizer.app import app

GOAL = 2000.

# a vehicle that cannot discharge has to reach a goal in the last of two steps
REQUEST = {
    'batteries': [{
        'charge_from_grid': True, 'discharge_to_grid': False,
        's_min': 0, 's_max': 10000, 's_initial': 0, 's_goal': [0, GOAL],
        'c_min': 0, 'c_max': 11000, 'd_max': 0, 'p_a': 0,
    }],
    'eta_c': 0.9, 'eta_d': 0.9,
    'grid': {},
    'strategy': {'charging_strategy': 'none', 'discharging_strategy': 'none'},
    'time_series': {'dt': [3600] * 2, 'gt': [0] * 2, 'ft': [0] * 2, 'p_N': [0.3e-3] * 2, 'p_E': [0] * 2},
}


def charged(**battery):
    request = copy.deepcopy(REQUEST)
    request['batteries'][0].update(battery)
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 200, response.get_json()
    return sum(response.get_json()['batteries'][0]['charging_power'])


def test_battery_without_eta_uses_request_eta():
    assert charged() == pytest.approx(GOAL / 0.9, abs=1)


def test_battery_eta_overrides_request_eta():
    assert charged(eta_c=1) == pytest.approx(GOAL, abs=1)


@pytest.mark.parametrize('field', ['eta_c', 'eta_d'])
@pytest.mark.parametrize('value', [0, 1.1])
def test_battery_eta_out_of_range_is_rejected(field, value):
    request = copy.deepcopy(REQUEST)
    request['batteries'][0][field] = value
    response = app.test_client().post('/optimize/charge-schedule', json=request)
    assert response.status_code == 400
    assert list(response.json['details']) == [f'batteries.0.{field}']

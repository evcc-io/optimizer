import pytest

from optimizer.optimizer import BatteryConfig, GridConfig, OptimizationStrategy, Optimizer, TimeSeriesData


def test_free_surplus_is_not_cycled_through_the_home_battery():
    # with worthless export a cycle costs nothing, only the tie breaks keep the battery from
    # discharging into the house just to be charged early again
    steps, load, solar = 60, 125, 1500
    vehicle = BatteryConfig(charge_from_grid=True, discharge_to_grid=False, s_capacity=60000, s_min=0, s_max=40000, s_initial=28000,
                            c_min=4140, c_max=11000, d_max=0, p_a=0.0002)
    home = BatteryConfig(charge_from_grid=True, discharge_to_grid=False, s_capacity=10000, s_min=0, s_max=10000, s_initial=5000,
                         c_min=0, c_max=4000, d_max=4000, p_a=0.00015)
    model = Optimizer(
        strategy=OptimizationStrategy('charge_before_export', 'discharge_before_import'),
        grid=GridConfig(p_max_imp=None, p_max_exp=None, prc_p_exc_imp=None),
        batteries=[vehicle, home],
        time_series=TimeSeriesData(dt=[900] * steps, gt=[load] * steps, ft=[0.] * 20 + [solar] * 20 + [0.] * 20,
                                   p_N=[0.0003] * steps, p_E=[0.] * steps),
    )

    result = model.solve()

    # 40 steps without sun are all the house needs from the battery
    assert result['status'] == 'Optimal'
    assert sum(result['batteries'][1]['discharging_power']) == pytest.approx(40 * load, abs=1)

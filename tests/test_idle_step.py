"""A grid direction with no nonzero coefficients must not invalidate a schedule."""
import pulp
import pytest

from optimizer.optimizer import BatteryConfig, GridConfig, OptimizationStrategy, Optimizer, TimeSeriesData
from optimizer.settings import OptimizerSettings


def optimizer(solver, gt, *, has_battery=True, grid=None, **battery):
    bat = dict(charge_from_grid=True, discharge_to_grid=False, s_capacity=10000., s_min=0., s_max=10000.,
               s_initial=5000., c_min=0., c_max=0., d_max=0., p_a=0.1e-3)
    bat.update(battery)
    return Optimizer(strategy=OptimizationStrategy(charging_strategy='none', discharging_strategy='none'),
                     grid=grid if grid is not None else GridConfig(p_max_imp=None, p_max_exp=None, prc_p_exc_imp=None),
                     batteries=[BatteryConfig(**bat)] if has_battery else [],
                     time_series=TimeSeriesData(dt=[3600] * len(gt), gt=gt, ft=[0.] * len(gt),
                                                p_N=[0.3e-3] * len(gt), p_E=[0.05e-3] * len(gt)),
                     optimizer_settings=OptimizerSettings(time_limit=10, solver=solver, probe_seconds=10))


@pytest.mark.parametrize('solver', ['cbc', 'highs', 'hybrid'])
@pytest.mark.parametrize('has_battery', [True, False])
def test_idle_step_solves(solver, has_battery):
    opt = optimizer(solver, [0., 500.], has_battery=has_battery)
    plan = opt.solve()

    assert plan['status'] == 'Optimal'
    assert plan['grid_import'] == pytest.approx([0., 500.], abs=1e-6)
    assert plan['grid_export'] == pytest.approx([0., 0.], abs=1e-6)
    assert plan['flow_direction'] == [0, 0]
    assert opt.solve_path == 'joint'


@pytest.mark.parametrize('battery', [
    dict(charge_from_grid=False, c_max=3000.),
    dict(discharge_to_grid=False, d_max=3000.),
    dict(charge_from_grid=True, c_max=3000.),
    dict(discharge_to_grid=True, d_max=3000.),
])
def test_battery_gate_or_grid_cap_keeps_direction_binary(battery):
    opt = optimizer('cbc', [0., 500.], **battery)
    opt.create_model()
    assert isinstance(opt.variables['y'][0], pulp.LpVariable) and opt.variables['y'][0].isBinary()


@pytest.mark.parametrize('grid', [GridConfig(0., None, None), GridConfig(None, 0., None)])
def test_grid_limit_keeps_direction_binary(grid):
    opt = optimizer('cbc', [0., 500.], grid=grid)
    opt.create_model()
    assert isinstance(opt.variables['y'][0], pulp.LpVariable) and opt.variables['y'][0].isBinary()


def test_negative_cap_keeps_direction_binary():
    # A negative input can still give the direction a nonzero coefficient.
    opt = optimizer('cbc', [-100., 500.])
    opt.create_model()
    assert isinstance(opt.variables['y'][0], pulp.LpVariable) and opt.variables['y'][0].isBinary()


def test_only_idle_step_drops_direction_binary():
    opt = optimizer('cbc', [0., 500.])
    opt.create_model()
    assert isinstance(opt.variables['y'][0], int)
    assert opt.variables['y'][0] == 0
    assert isinstance(opt.variables['y'][1], pulp.LpVariable) and opt.variables['y'][1].isBinary()

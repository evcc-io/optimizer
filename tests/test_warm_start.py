"""The MIP start handover: every stage after the probe starts from the schedule the stage before it reached."""
import pytest
from test_objective_split import build

from optimizer.optimizer import Optimizer
from optimizer.settings import OptimizerSettings

CASE = '023-c_min-limit-kept-with-p_demand-set'
SOLVER = Optimizer._solver
SOLVERS = ['hybrid', 'cbc']


def split(monkeypatch, solver, cold=False):
    """The split, with the start handed on or stripped; returns the result and the (stage, start) calls."""
    starts = []

    def record(self, tmpdir, **options):
        starts.append((self._stage, options.get('warmStart', False)))
        if cold:
            options.pop('warmStart', None)
        return SOLVER(self, tmpdir, **options)

    monkeypatch.setattr(Optimizer, '_solver', record)
    optimizer = build(CASE)
    # the tie break gets a tenth of the limit; 10 s left it 1 s, which a loaded CI runner overran
    optimizer.settings = OptimizerSettings(solver=solver, time_limit=60, probe_seconds=0, gap_abs=None, gap_share=0)
    return optimizer.solve(), starts


@pytest.mark.parametrize('solver', SOLVERS)
def test_tie_break_starts_from_the_cost_stage(monkeypatch, solver):
    result, starts = split(monkeypatch, solver)

    assert result['status'] == 'Optimal'
    assert ('tie_break', True) in starts


@pytest.mark.parametrize('solver', SOLVERS)
def test_started_split_matches_the_cold_one(monkeypatch, solver):
    warm, _ = split(monkeypatch, solver)
    cold, _ = split(monkeypatch, solver, cold=True)

    assert warm['status'] == cold['status'] == 'Optimal'
    assert warm['objective_value'] == pytest.approx(cold['objective_value'], abs=1e-4, rel=1e-5)

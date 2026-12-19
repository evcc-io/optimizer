
import dataclasses
import json
import pathlib

import jwt
import numpy
import pulp
import pytest

import optimizer.app as app_module
from optimizer.app import app, settings
from optimizer.optimizer import Optimizer


@pytest.mark.parametrize('test_case', pathlib.Path('test_cases').glob('*.json'))
def test_optimizer(test_case: pathlib.Path, monkeypatch):
    # stored objectives are proven optima, so compare with the gap closed. Any open gap lets each
    # CBC build stop on an incumbent of its own: at one cent 020 lands 0.6 ct short on CBC 2.10.13
    # and on the optimum with 2.10.10. Closed, the suite runs no slower
    monkeypatch.setenv("OPTIMIZER_GAP_ABS", "0")
    client = app.test_client()

    test_data = json.loads(test_case.read_text())

    request = test_data["request"]
    expected_response = test_data.get("expected_response")

    response = client.post("/optimize/charge-schedule", json=request)

    assert response.status_code == 200, f"request returned with status {response.status_code}"

    if expected_response is not None:
        # check optimizer status
        actual_status = response.json["status"]
        expected_status = expected_response.get("status", {})
        assert actual_status == expected_status, \
            f"optimizer status: {actual_status}, expected was: {expected_status}"
        # check objective value
        actual_objective_value = response.json["objective_value"]
        expected_objective_value = expected_response.get("objective_value", {})
        # atol is a hundredth of a cent. The tie break stage gives away that much of the cost
        # optimum to stay feasible against the solver's own rounding, see COST_BOUND_SLACK and
        # COST_BOUND_TOLERANCE, and a case whose value is small in currency, 023 reports 0.58,
        # would otherwise flap on a difference three orders below anything economically meaningful.
        assert numpy.isclose(actual_objective_value,
                             expected_objective_value,
                             rtol=1e-05, atol=1e-04, equal_nan=False), \
            f"objective value: {actual_objective_value}, expected was: {expected_objective_value}"
    # cases marked strict also compare the schedule itself. needed where the feature under
    # test only picks between cost neutral alternatives, which the objective value hides
    if test_data.get("strict"):
        for key in ("grid_import", "grid_export"):
            assert numpy.allclose(response.json[key], expected_response[key], atol=1), \
                f"{key}: {response.json[key]}, expected was: {expected_response[key]}"
        for i, battery in enumerate(expected_response["batteries"]):
            for key in ("charging_power", "discharging_power"):
                actual = response.json["batteries"][i][key]
                assert numpy.allclose(actual, battery[key], atol=1), \
                    f"battery {i} {key}: {actual}, expected was: {battery[key]}"

    # independent invariant, not a comparison against stored output: with c_min set every step
    # charges either nothing or at least c_min, except when the battery is essentially full and
    # only a sub-c_min top-off remains. guards against regressions like #19, where p_demand let
    # charging slip below c_min far from s_max.
    if response.json["status"] == "Optimal":
        dt = request["time_series"]["dt"]
        for i, battery in enumerate(request["batteries"]):
            c_min = battery.get("c_min", 0)
            if not c_min:
                continue
            charging = response.json["batteries"][i]["charging_power"]
            soc = response.json["batteries"][i]["state_of_charge"]
            for t, charge in enumerate(charging):
                step = c_min * dt[t] / 3600
                room = battery["s_max"] - soc[t]
                assert charge <= 1 or charge >= step - 1 or room <= step + 1, \
                    f"battery {i} t={t}: charges {charge} below c_min step {step} with {room} Wh room to s_max"


def test_subject_logging_is_configurable(capsys, monkeypatch):
    monkeypatch.setenv("JWT_TOKEN_SECRET", "test-secret")
    token = jwt.encode({"sub": "someone"}, "test-secret", algorithm="HS256")
    client = app.test_client()
    headers = {"Authorization": f"Bearer {token}"}

    monkeypatch.setattr(settings, "log_subject", False)
    client.post("/optimize/charge-schedule", json={}, headers=headers)
    assert "subject:" not in capsys.readouterr().out

    monkeypatch.setattr(settings, "log_subject", True)
    client.post("/optimize/charge-schedule", json={}, headers=headers)
    assert "subject: someone" in capsys.readouterr().out


def test_unproved_solutions_report_feasible(monkeypatch):
    # A solve cut off by the clock still returns a full schedule, but it is not the proved optimum
    # and must not claim to be: on one captured request a 2 s and a 30 s run both came back with a
    # schedule, with objective values of -682466848 and 59714881.
    #
    # The truncation is simulated rather than provoked with a small time limit, because CBC's -sec
    # is not a wall clock -- it is only tested between branch and bound nodes, so every stored case
    # finishes and proves itself no matter how low the limit goes. 020 takes 0.98 s at a limit of
    # 0.01. What is under test here is the mapping and that the payload survives it, not CBC.
    original = pulp.LpProblem.solve

    def stopped_on_time(self, *args, **kwargs):
        return dataclasses.replace(original(self, *args, **kwargs), status=pulp.LpSolveStatus.TimeLimit)

    request = json.loads(pathlib.Path('test_cases/012-early-charging-not-perfect.json').read_text())["request"]
    client = app.test_client()

    assert client.post("/optimize/charge-schedule", json=request).json["status"] == "Optimal"

    monkeypatch.setattr(pulp.LpProblem, "solve", stopped_on_time)
    body = client.post("/optimize/charge-schedule", json=request).json

    assert body["status"] == "Feasible", f'reported {body["status"]}'
    # and the caller still gets a usable answer, not an empty one
    assert body["objective_value"] is not None
    assert len(body["batteries"][0]["charging_power"]) == len(request["time_series"]["dt"])
    assert len(body["grid_import"]) == len(request["time_series"]["dt"])


def test_slow_requests_are_dumped(tmp_path, monkeypatch):
    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    dump = tmp_path / "nested" / "slow.jsonl"
    client = app.test_client()
    # a limit of zero makes every solve count as exhausting it
    monkeypatch.setattr(settings, "time_limit", 0)

    monkeypatch.setattr(settings, "dump_slow_requests", None)
    client.post("/optimize/charge-schedule", json=request)
    assert not dump.exists()

    monkeypatch.setattr(settings, "dump_slow_requests", str(dump))
    client.post("/optimize/charge-schedule", json=request)
    client.post("/optimize/charge-schedule", json=request)
    lines = dump.read_text().splitlines()
    assert len(lines) == 2, "every slow request appends one line"
    assert json.loads(lines[0])["request"] == request
    assert json.loads(lines[1])["elapsed"] > 0


def test_requests_with_an_open_gap_are_dumped(tmp_path, monkeypatch):
    request = json.loads(pathlib.Path('test_cases/026-attenuate-grid-peaks.json').read_text())["request"]
    dump = tmp_path / "gap.jsonl"
    client = app.test_client()
    monkeypatch.setattr(settings, "dump_slow_requests", str(dump))
    # the solver reads its own settings from the environment, so force the split there
    monkeypatch.setenv("OPTIMIZER_PROBE_SECONDS", "0")

    # a proven cost stage has no gap to replay for
    client.post("/optimize/charge-schedule", json=request)
    assert not dump.exists()

    monkeypatch.setattr(app_module, "DUMP_GAP", -1.0)
    client.post("/optimize/charge-schedule", json=request)
    line = json.loads(dump.read_text())
    assert line["gap"] == 0
    assert line["request"] == request


def test_infeasible_requests_are_dumped_with_their_subject(tmp_path, monkeypatch):
    # production sees a few installations send a contradictory model every 15 minutes; the dump
    # names the account and the evcc release so the input can be fixed where it comes from. The
    # known contradictions are rejected with a 400 before solving, so the status is simulated
    original = pulp.LpProblem.solve

    def infeasible(self, *args, **kwargs):
        return dataclasses.replace(original(self, *args, **kwargs), status=pulp.LpSolveStatus.Infeasible, has_solution=False)

    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    dump = tmp_path / "infeasible.jsonl"
    monkeypatch.setattr(settings, "dump_slow_requests", str(dump))
    monkeypatch.setattr(pulp.LpProblem, "solve", infeasible)
    monkeypatch.setenv("JWT_TOKEN_SECRET", "test-secret")
    token = jwt.encode({"sub": "someone"}, "test-secret", algorithm="HS256")
    client = app.test_client()

    body = client.post("/optimize/charge-schedule", json=request,
                       headers={"Authorization": f"Bearer {token}", "User-Agent": "evcc/0.317.0"}).json
    assert body["status"] == "Infeasible"

    line = json.loads(dump.read_text())
    assert line["status"] == "Infeasible"
    assert line["subject"] == "someone"
    assert line["client"] == "evcc/0.317.0"
    assert line["request"] == request


def replay_with_an_infeasible_probe(monkeypatch, solver, infeasible_solvers):
    """Status and stages of a stored request whose solves on the named pulp solvers come back Infeasible."""
    original = pulp.LpProblem.solve

    def infeasible(self, solver=None, **kwargs):
        stats = original(self, solver, **kwargs)
        if isinstance(solver, infeasible_solvers):
            return dataclasses.replace(stats, status=pulp.LpSolveStatus.Infeasible, has_solution=False)
        return stats

    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    stages = []
    solve = Optimizer._solve

    def record(self, solver):
        stages.append(self._stage)
        return solve(self, solver)

    # the optimizer reads its own settings from the environment, not the app's
    monkeypatch.setenv("OPTIMIZER_SOLVER", solver)
    monkeypatch.setattr(pulp.LpProblem, "solve", infeasible)
    monkeypatch.setattr(Optimizer, "_solve", record)
    body = app.test_client().post("/optimize/charge-schedule", json=request).json

    return body["status"], stages


def test_an_infeasible_probe_is_reported_without_the_split(monkeypatch):
    # with one solver the split would only solve the same contradictory model again, see #321.
    # The production case, 1e36 Wh of demand, is now a 400, so the infeasibility is simulated
    status, stages = replay_with_an_infeasible_probe(monkeypatch, "cbc", (pulp.COIN_CMD,))

    assert status == "Infeasible"
    assert stages == ["probe"]


def test_highs_overrules_a_probe_cbc_wrongly_proves_infeasible(monkeypatch):
    # production: CBC cut every schedule off at the root on 22 requests of one site, which HiGHS
    # solves in 0.07 s (coin-or/Cbc#828). On hybrid the split is the second opinion
    status, stages = replay_with_an_infeasible_probe(monkeypatch, "hybrid", (pulp.COIN_CMD,))

    assert status == "Optimal"
    assert stages[:2] == ["probe", "cost"]


def test_an_infeasible_probe_highs_confirms_stays_infeasible(monkeypatch):
    status, stages = replay_with_an_infeasible_probe(monkeypatch, "hybrid", (pulp.COIN_CMD, pulp.HiGHS))

    assert status == "Infeasible"
    assert stages == ["probe", "cost"]


def test_unsolved_requests_are_dumped(tmp_path, monkeypatch):
    # a Not Solved burns the probe and cost stage caps and returns nothing, well short of the time
    # limit; the dump is the only record of what was asked. The status is simulated rather than
    # provoked, see test_unproved_solutions_report_feasible for why
    original = pulp.LpProblem.solve

    def stopped_without_incumbent(self, *args, **kwargs):
        return dataclasses.replace(original(self, *args, **kwargs), status=pulp.LpSolveStatus.TimeLimit, has_solution=False)

    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    dump = tmp_path / "unsolved.jsonl"
    monkeypatch.setattr(settings, "dump_slow_requests", str(dump))
    monkeypatch.setattr(pulp.LpProblem, "solve", stopped_without_incumbent)
    client = app.test_client()

    body = client.post("/optimize/charge-schedule", json=request).json
    assert body["status"] == "Not Solved"

    line = json.loads(dump.read_text())
    assert line["status"] == "Not Solved"
    assert line["request"] == request


def test_failed_requests_are_dumped(tmp_path, monkeypatch):
    # a solve that raises fails the same way on every retry of the same input, and the 500 carries
    # only the message: the dump is the only record of what was asked
    def fails(self, *args, **kwargs):
        raise RuntimeError("solver failed")

    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    dump = tmp_path / "failed.jsonl"
    monkeypatch.setattr(settings, "dump_slow_requests", str(dump))
    monkeypatch.setattr(pulp.LpProblem, "solve", fails)
    client = app.test_client()

    response = client.post("/optimize/charge-schedule", json=request, headers={"User-Agent": "evcc/0.318.2"})
    assert response.status_code == 500

    line = json.loads(dump.read_text())
    assert line["status"] == "RuntimeError"
    assert line["client"] == "evcc/0.318.2"
    assert line["request"] == request


def test_blocked_clients_are_refused_before_solving(capsys, monkeypatch):
    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    client = app.test_client()

    response = client.post("/optimize/charge-schedule", json=request, headers={"User-Agent": "evcc/0.304.1"})
    # 400 carries the message into evcc's log, which decodes the Error body for 400 and 500 only
    assert response.status_code == 400
    assert response.json["message"] == "evcc/0.304.1 is no longer served, please upgrade evcc"
    assert '{"solve"' not in capsys.readouterr().out, "a refused request must not reach the solver"

    monkeypatch.setattr(settings, "blocked_clients", "")
    assert client.post("/optimize/charge-schedule", json=request, headers={"User-Agent": "evcc/0.304.1"}).status_code == 200


def test_every_request_logs_a_solve_line(capsys):
    # the key names are the Log Analytics contract: the dashboard's KQL queries parse this line,
    # so renaming one breaks production attribution silently
    request = json.loads(pathlib.Path('test_cases/009-discharge-before-import.json').read_text())["request"]
    client = app.test_client()
    # the line is printed once the response is closed, so it can time sending it (#193)
    client.post("/optimize/charge-schedule", json=request, headers={"User-Agent": "evcc/0.311.1"}).close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()
             if line.startswith('{"solve"')]
    assert len(lines) == 1, "every request logs exactly one solve line"
    solve = lines[0]["solve"]
    assert {"client", "elapsed", "stages", "path", "preferences", "continuity", "status", "steps"} <= set(solve)
    assert solve["client"] == "evcc/0.311.1"
    assert solve["elapsed"] > 0
    assert solve["stages"] and set(solve["stages"]) <= {"build", "probe", "cost", "tie_break", "continuity"}
    assert solve["steps"] == len(request["time_series"]["dt"])
    # receiving, validating, solving and responding, to tell a slow client from a slow solve (#193).
    # Parsing the payload and building the model fall between validate and the solve, so the
    # phases account for no more than the total, which lines up with the access log
    phases = ("read", "validate", "elapsed", "respond")
    assert all(solve[phase] >= 0 for phase in phases)
    assert sum(solve[phase] for phase in phases) <= solve["total"] + 0.002


def test_abort_returns_json_message():
    # message-only api.abort(400, ...) must return a JSON body, not an empty response
    client = app.test_client()
    request = {
        "batteries": [{
            "s_min": 0, "s_max": 10000, "s_initial": 5000,
            "c_min": 0, "c_max": 5000, "d_max": 5000, "p_a": 0.1,
        }],
        "time_series": {
            "dt": [3600, 3600],
            "gt": [1000, 1000],
            "ft": [0, 0],
            "p_N": [0.3, 0.3],
            "p_E": [0.1],  # length mismatch triggers api.abort(400, message)
        },
    }
    response = client.post("/optimize/charge-schedule", json=request)
    assert response.status_code == 400
    assert response.json is not None
    assert "message" in response.json


def swagger_example(schema, definitions):
    """The request body the Swagger UI on / prefills: example or default, the first enum value, a type placeholder."""
    ref = schema.get("$ref") or schema.get("allOf", [{}])[0].get("$ref")
    if ref:
        return swagger_example(definitions[ref.split("/")[-1]], definitions)
    for key in ("example", "default"):
        if key in schema:
            return schema[key]
    if "enum" in schema:
        return schema["enum"][0]
    if schema.get("type", "object") == "object":
        return {name: swagger_example(prop, definitions) for name, prop in schema.get("properties", {}).items()}
    if schema["type"] == "array":
        return [swagger_example(schema.get("items", {}), definitions)]
    return {"string": "string", "number": 0, "integer": 0, "boolean": True}[schema["type"]]


def test_swagger_example_is_solved():
    # whoever tries the API on / sends this first. It came back as a 500 for its zero length
    # step, then as Not Solved for its battery that can neither charge nor discharge
    client = app.test_client()
    definitions = client.get("/swagger.json").json["definitions"]
    request = swagger_example({"$ref": "#/definitions/OptimizationInput"}, definitions)

    response = client.post("/optimize/charge-schedule", json=request)

    assert response.status_code == 200
    assert response.json["status"] == "Optimal"


def test_battery_without_power_is_solved():
    # evcc sends c_max and d_max 0 for a battery whose power limits read 0. Its charge
    # discharge gate was left in no row, came back without a value and failed the feasibility check
    request = {
        "batteries": [
            {"s_min": 0, "s_max": 10000, "s_initial": 5000, "c_min": 0, "c_max": 0, "d_max": 0, "p_a": 0.0001},
            {"s_min": 0, "s_max": 50000, "s_initial": 0, "c_min": 0, "c_max": 11000, "d_max": 0, "p_a": 0.0003},
        ],
        "time_series": {
            "dt": [3600, 3600], "gt": [1000, 1000], "ft": [0, 2000],
            "p_N": [0.0003, 0.0003], "p_E": [0.0001, 0.0001],
        },
    }

    response = app.test_client().post("/optimize/charge-schedule", json=request)

    assert response.json["status"] == "Optimal"
    assert response.json["batteries"][0]["state_of_charge"] == [5000, 5000]

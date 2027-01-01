import fcntl
import json
import os
import pathlib
import time
from datetime import datetime, timezone

import jwt
from flask import Flask, after_this_request, g, jsonify, request
from flask_restx import Api, Resource, fields
from werkzeug.exceptions import BadRequest

from . import explain, feedback
from .optimizer import (
    CHARGING_STRATEGIES,
    DISCHARGING_STRATEGIES,
    BatteryConfig,
    CircuitConfig,
    GridConfig,
    OptimizationStrategy,
    Optimizer,
    TimeSeriesData,
    UncertaintyConfig,
)
from .settings import OptimizerSettings

app = Flask(__name__)
settings = OptimizerSettings()


@app.before_request
def before_request_func():
    secret_key = os.environ.get('JWT_TOKEN_SECRET')
    if secret_key:
        auth_header = request.headers.get('Authorization')
        if not auth_header:
            return jsonify({"message": "Missing authorization header"}), 401

        try:
            token_type, token = auth_header.split(' ')
            if token_type.lower() != 'bearer':
                return jsonify({"message": "Invalid token type"}), 401

            payload = jwt.decode(token, secret_key, algorithms=["HS256"])
            # kept for the request dump, which names the account behind a request worth a look
            g.subject = payload.get('sub')
            if settings.log_subject:
                print("subject:", g.subject)
        except jwt.ExpiredSignatureError:
            return jsonify({"message": "Token has expired"}), 401
        except jwt.InvalidTokenError:
            return jsonify({"message": "Invalid token"}), 401
        except Exception as e:
            return jsonify({"message": str(e)}), 401


@app.before_request
def refuse_blocked_clients():
    """Turn away releases known to send requests the solver cannot serve, before the body is read
    or a model is built. Registered after the auth check so an unauthenticated caller learns
    nothing about the list.

    Answered as 400 with the API's Error object rather than 426: evcc decodes the body for 400 and
    500 only and logs the message, any other status reaches its log as a bare 'invalid status'.
    """
    blocked = [c.strip() for c in settings.blocked_clients.split(',') if c.strip()]
    client = request.headers.get('User-Agent', '')
    if client in blocked:
        return jsonify({"message": f"{client} is no longer served, please upgrade evcc"}), 400


@app.before_request
def read_body():
    """Receive the body up front, timed, so the request log can tell a slow client from a slow
    solve (#193). The sync worker reads it from the socket itself, and the ingress streams it
    rather than buffering, so a client trickling its upload holds the replica's only worker.
    Registered after the auth check, which ends the request first when it fails.
    """
    g.started = time.perf_counter()
    request.get_data(cache=True)
    g.read = time.perf_counter() - g.started


def money(value):
    """Currency for the request log, or None where a stage did not run."""
    return None if value is None else round(value, 4)


# money the capped cost stage may leave unproven between its schedule and CBC's bound before
# the request is dumped for replay. The cap keeps requests short of the time limit, so the gap
# is what marks the ones worth replaying at a longer clock.
DUMP_GAP = 1.0


def dump_slow_request(payload, elapsed, gap, status=None, subject=None, client=None):
    """Persist requests worth replaying: those that exhausted the solver time limit, those the
    cost stage left more than DUMP_GAP of money unproven on, and those that came back without a
    schedule: infeasible, not solved within the stage caps, or failed with an exception, whose
    class name is the status.

    The elapsed time covers model building as well as solving, so a request that only exceeds
    the limit while building is caught too. That one is equally worth looking at.

    An infeasible model is contradictory input, not a slow solve: both stages refuse it within
    a few tenths of a second, and in production it is a handful of installations sending the same
    request every 15 minutes. A Not Solved ran the probe and the cost stage to their caps, about
    5 s, and still had no incumbent; nine of ten in production came from one installation sending
    400 to 480 step horizons. Neither reaches the time limit, so neither was caught as slow. The
    dump carries the token subject so the account can be told, and the client's User-Agent,
    evcc/<version>, so a bad request can be tied to the release that built it.
    """
    path, limit = settings.dump_slow_requests, settings.time_limit
    slow = limit is not None and elapsed >= limit
    unproven = gap is not None and gap > DUMP_GAP
    unsolved = status not in (None, 'Optimal', 'Feasible')
    if not path or not (slow or unproven or unsolved):
        return

    # one line per request, carrying the same "request" key as test_cases/*.json so a line
    # can be replayed by the existing harness
    line = json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "elapsed": round(elapsed, 3), "gap": money(gap), "status": status,
                       "subject": subject, "client": client, "request": payload}) + "\n"
    try:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            # every gunicorn worker appends to the same file, and a request is far larger than
            # the buffer size that would make the append atomic on its own
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line)
    except OSError as e:
        # a full or read only disk must never turn a solved request into an error
        print("could not dump slow request:", e)


api = Api(app, version='1.0', title='EV Charging Optimization API',
          description='Mixed Integer Linear Programming model for EV charging optimization',
          validate=True)


@api.errorhandler(BadRequest)
def handle_validation_error(error):
    """Return JSON and log the cause without logging rejected request values."""
    data = getattr(error, 'data', None)
    reason = data.get('message', error.description).partition(':')[0] if data else 'Invalid request body'
    error.data = data or {'message': error.description}
    if 'errors' in error.data:
        error.data['details'] = error.data.pop('errors')

    logged = {
        'path': request.path,
        # evcc stamps its version on every request as evcc/<version>. A rejected request is
        # usually a client bug, and the version is what says which release carries it.
        'client': request.headers.get('User-Agent'),
        'reason': reason,
        'fields': sorted(error.data.get('details', {})),
        'validator': getattr(error.__context__, 'validator', None),
    }
    # series lengths are shape, not content: they say which series the client cut short, which
    # is what a length mismatch needs traced to. Production logs a steady eight to twelve of
    # them an hour with no way to tell gt from p_N.
    if 'lengths' in error.data:
        logged['lengths'] = error.data['lengths']
    print(json.dumps({'bad_request': logged}), flush=True)
    return error.data, 400


# Namespace for the API
ns = api.namespace('optimize', description='EV Charging Optimization Operations')

# Input models for API documentation
strategy_model = api.model('OptimizationStrategy', {
    'charging_strategy': fields.String(required=False, enum=list(CHARGING_STRATEGIES),
                                       description='Sets a strategy for charging in situations where choices are cost neutral.'),
    'discharging_strategy': fields.String(required=False, enum=list(DISCHARGING_STRATEGIES),
                                          description='Sets a strategy for discharging in situations where choices are cost neutral.')
})

grid_model = api.model('GridConfig', {
    'p_max_imp': fields.Float(required=False, description='Maximum grid import power in W'),
    'p_max_exp': fields.Float(required=False, description='Maximum grid export power in W'),
    'prc_p_exc_imp': fields.Float(required=False, description='price per W to consider in case the import limit is exceeded. ')
})

battery_config_model = api.model('BatteryConfig', {
    'charge_from_grid': fields.Boolean(required=False, description='Controls whether the battery can be charged from the grid.'),
    'discharge_to_grid': fields.Boolean(required=False, description='Controls whether the battery can discharge to grid.'),
    's_capacity': fields.Float(required=False, min=0, description='Capacity at 100% state of charge (Wh)'),
    's_min': fields.Float(required=True, min=0, description='Minimum state of charge (Wh)'),
    's_max': fields.Float(required=True, min=0, description='Maximum state of charge (Wh)'),
    's_initial': fields.Float(required=True, min=0, description='Initial state of charge (Wh)'),
    'p_demand': fields.List(fields.Float, required=False, description='Minimum charge demand per time step (Wh)'),
    's_goal': fields.List(fields.Float, required=False, description='Goal state of charge at each time step (Wh)'),
    's_cap': fields.List(fields.Float, required=False, description='Maximum state of charge at each time step where below s_max (Wh), 0 for none'),
    'c_min': fields.Float(required=True, min=0, description='Minimum charge power (W)'),
    'c_max': fields.Float(required=True, min=0, description='Maximum charge power (W)'),
    'c_max_imp': fields.Float(required=False, min=0, description='Maximum charge power (W) from the grid, surplus charges on top, defaults to c_max'),
    'c_imp_fixed': fields.Boolean(required=False, description='Whether grid charging is on/off at c_max_imp instead of any power up to it'),
    'c_active': fields.Boolean(required=False, description='Whether the device is charging at the start of the time horizon.'),
    'd_max': fields.Float(required=True, min=0, description='Maximum discharge power (W)'),
    'p_a': fields.Float(required=True, description='Monetary value per Wh at end of the optimization horizon'),
    'c_priority': fields.Integer(required=False, description='Charging and discharging priority compared to other batteries. 2 = highest priority.'),
    'eta_c': fields.Float(required=False, exclusiveMin=0, max=1, example=0.95, description='Charging efficiency, defaults to the request eta_c'),
    'eta_d': fields.Float(required=False, exclusiveMin=0, max=1, example=0.95, description='Discharging efficiency, defaults to the request eta_d'),
})

# 100 MWh per step, far above any site evcc serves
MAX_STEP_ENERGY = 1e8

circuit_model = api.model('CircuitConfig', {
    'p_max': fields.Float(required=True, exclusiveMin=0, example=11000, description='Maximum charge power sum of the listed batteries (W)'),
    'batteries': fields.List(fields.Integer(min=0), required=True, min_items=1, unique=True,
                             description='Indices into batteries of the batteries on this circuit'),
})

time_series_model = api.model('TimeSeries', {
    # the example is what the Swagger UI on / prefills, one step like its other series. A zero length step divides by zero
    'dt': fields.List(fields.Float(exclusiveMin=0), required=True, example=[3600],
                      description='duration in seconds for each time step (s)'),
    # a broken household profile sent 1e9 to 1e16 Wh per step: HiGHS returns no solution for such
    # coefficients and the request ended Not Solved instead of naming the bad step
    'gt': fields.List(fields.Float(max=MAX_STEP_ENERGY), required=True,
                      description='Required energy for home consumption at each time step (Wh)'),
    'ft': fields.List(fields.Float(max=MAX_STEP_ENERGY), required=True,
                      description='Forecasted solar generation at each time step (Wh)'),
    'p_N': fields.List(fields.Float, required=True, description='Price per Wh taken from grid at each time step'),
    'p_E': fields.List(fields.Float, required=True, description='Remuneration per Wh fed into grid at each time step'),
    'ft_min': fields.List(fields.Float(min=0, max=MAX_STEP_ENERGY), required=False,
                          description='Lowest solar generation curtailment can reach at each time step (Wh). Omit if solar cannot be curtailed'),
})

uncertainty_model = api.model('Uncertainty', {
    'ft_dev': fields.Float(required=False, min=0, max=1, description='Share of the solar forecast each step may fall short of, 0 to 1'),
    'gt_dev': fields.Float(required=False, min=0, max=1, description='Share of the demand forecast each step may exceed, 0 to 1'),
    'budget': fields.Float(required=False, min=0, description='Steps that deviate adversely within a day. 0 disables the hedge'),
})

optimization_input_model = api.model('OptimizationInput', {
    'strategy': fields.Nested(strategy_model, required=False, description='Optimization strategy'),
    'grid': fields.Nested(grid_model, required=False, description='Grid import and export configuration'),
    'batteries': fields.List(fields.Nested(battery_config_model), required=True, description='Battery configurations'),
    'time_series': fields.Nested(time_series_model, required=True, description='Time series data'),
    'uncertainty': fields.Nested(uncertainty_model, required=False,
                                 description='Forecast uncertainty the schedule hedges against, see README'),
    'circuits': fields.List(fields.Nested(circuit_model), required=False,
                            description='Circuits limiting the charge power sum of their batteries. Discharging is not counted.'),
    'eta_c': fields.Float(required=False, default=0.95, description='Charging efficiency'),
    'eta_d': fields.Float(required=False, default=0.95, description='Discharging efficiency'),
})

# Output models
battery_result_model = api.model('BatteryResult', {
    'charging_power': fields.List(fields.Float, description='Optimal charging energy at each time step (Wh)'),
    'discharging_power': fields.List(fields.Float, description='Optimal discharging energy at each time step (Wh)'),
    'state_of_charge': fields.List(fields.Float, description='State of charge at each time step (Wh)')
})

limit_violation_result_model = api.model('LimitViolationResult', {
    'grid_import_limit_exceeded': fields.Boolean(description='The energy demand could only be satisfied by violating the grid import limit.'),
    'grid_export_limit_hit': fields.Boolean(description='The solar yield was reduced due to the limitation of grid export power.')
})

optimization_result_model = api.model('OptimizationResult', {
    'status': fields.String(description='Optimization status'),
    'objective_value': fields.Float(description='Optimal objective function value'),
    'limit_violations': fields.Nested(limit_violation_result_model, description='Collection of flags signalling the violation of defined limits'),
    'batteries': fields.List(fields.Nested(battery_result_model), description='Battery optimization results'),
    'grid_import': fields.List(fields.Float, description='Energy imported from grid at each time step (Wh)'),
    'grid_export': fields.List(fields.Float, description='Energy exported to grid at each time step (Wh)'),
    'flow_direction': fields.List(fields.Integer, description='Binary flow direction (1=export, 0=import)'),
    'grid_import_overshoot': fields.List(fields.Float, description='Energy above the power limit imported from grid at each time step (Wh)'),
    'grid_export_overshoot': fields.List(fields.Float, description='Energy not exported due to hitting the grid export power limit at each time step (Wh)'),
    'solar_curtailed': fields.List(fields.Float, description='Solar generation curtailed at each time step (Wh), empty without ft_min')
})


@ns.route('/charge-schedule')
class OptimizeCharging(Resource):
    @api.expect(optimization_input_model, validate=True)
    @api.marshal_with(optimization_result_model)
    def post(self):  # noqa: PLR0915
        """
        Optimize EV charging schedule using MILP

        This endpoint solves a Mixed Integer Linear Programming problem to optimize
        EV charging schedules considering battery constraints, grid prices, and energy demands.
        """
        # schema validation ran before this handler, between the body read and here
        validated = time.perf_counter()
        try:
            data = api.payload

            # Parse strategy items with default values
            strat_data = data.get('strategy', {})
            strategy = OptimizationStrategy(
                charging_strategy=strat_data.get('charging_strategy', 'none'),
                discharging_strategy=strat_data.get('discharging_strategy', 'none')
            )

            # parse grid configuration
            grid_data = data.get('grid', {})
            grid = GridConfig(
                p_max_imp=grid_data.get('p_max_imp', None),
                p_max_exp=grid_data.get('p_max_exp', None),
                prc_p_exc_imp=grid_data.get('prc_p_exc_imp', None)
            )

            # Parse battery configurations
            batteries = []
            for bat_data in data['batteries']:
                batteries.append(BatteryConfig(
                    charge_from_grid=bat_data.get('charge_from_grid', False),
                    discharge_to_grid=bat_data.get('discharge_to_grid', False),
                    s_capacity=bat_data.get('s_capacity', bat_data['s_max']),
                    s_min=bat_data['s_min'],
                    s_max=bat_data['s_max'],
                    s_initial=bat_data['s_initial'],
                    p_demand=bat_data.get('p_demand'),
                    s_goal=bat_data.get('s_goal'),
                    s_cap=bat_data.get('s_cap'),
                    c_min=bat_data['c_min'],
                    c_max=bat_data['c_max'],
                    c_max_imp=bat_data.get('c_max_imp'),
                    c_imp_fixed=bat_data.get('c_imp_fixed', False),
                    c_active=bat_data.get('c_active', False),
                    d_max=bat_data['d_max'],
                    p_a=bat_data['p_a'],
                    c_priority=bat_data.get('c_priority', 0),
                    eta_c=bat_data.get('eta_c'),
                    eta_d=bat_data.get('eta_d'),
                ))

            circuits = [CircuitConfig(p_max=c['p_max'], batteries=c['batteries']) for c in data.get('circuits', [])]
            if any(i >= len(batteries) for c in circuits for i in c.batteries):
                api.abort(400, "Circuit battery index out of range")

            # Parse time series data
            time_series = TimeSeriesData(
                dt=data['time_series']['dt'],
                gt=data['time_series']['gt'],
                ft=data['time_series']['ft'],
                p_N=data['time_series']['p_N'],
                p_E=data['time_series']['p_E'],
                ft_min=data['time_series'].get('ft_min'),
            )

            uncertainty_data = data.get('uncertainty') or {}
            uncertainty = UncertaintyConfig(
                ft_dev=uncertainty_data.get('ft_dev', 0.),
                gt_dev=uncertainty_data.get('gt_dev', 0.),
                budget=uncertainty_data.get('budget', 0.),
            )
            for key, limit in (('ft_dev', 1), ('gt_dev', 1), ('budget', None)):
                value = getattr(uncertainty, key)
                if value < 0 or (limit is not None and value > limit):
                    api.abort(400, "Uncertainty must be a share between 0 and 1 and a budget of steps",
                              details={f'uncertainty.{key}': value})

            # Validate time series lengths. dt included: the model indexes every series by it,
            # so a short dt was an IndexError and a 500 rather than a 400 naming the series.
            lengths = {
                'dt': len(time_series.dt), 'gt': len(time_series.gt), 'ft': len(time_series.ft),
                'p_N': len(time_series.p_N), 'p_E': len(time_series.p_E),
                'p_demand': [len(bat.p_demand) for bat in batteries if bat.p_demand is not None],
                's_goal': [len(bat.s_goal) for bat in batteries if bat.s_goal is not None],
                's_cap': [len(bat.s_cap) for bat in batteries if bat.s_cap is not None],
                **({'ft_min': len(time_series.ft_min)} if time_series.ft_min is not None else {}),
            }

            if len({*[v for k, v in lengths.items() if k not in ('p_demand', 's_goal', 's_cap')],
                    *lengths['p_demand'], *lengths['s_goal'], *lengths['s_cap']}) > 1:
                api.abort(400, "All time series must have the same length", lengths=lengths)

            if lengths['dt'] == 0:
                api.abort(400, "Time series must not be empty")

            # contradictory limits came back as a bare Infeasible with nothing naming the battery:
            # c_min above c_max can never charge, s_initial above s_capacity has no state to start from
            for i, bat in enumerate(batteries):
                if bat.c_min > bat.c_max:
                    api.abort(400, "Minimum charge power must not exceed maximum charge power",
                              details={f'batteries.{i}.c_min': f'{bat.c_min} exceeds c_max {bat.c_max}'})
                if bat.charge_from_grid and bat.c_max_imp is not None and bat.c_min > bat.c_max_imp:
                    api.abort(400, "Minimum charge power must not exceed maximum charge power while importing",
                              details={f'batteries.{i}.c_min': f'{bat.c_min} exceeds c_max_imp {bat.c_max_imp}'})
                if bat.s_initial > bat.s_capacity:
                    api.abort(400, "Initial state of charge must not exceed capacity",
                              details={f'batteries.{i}.s_initial': f'{bat.s_initial} exceeds s_capacity {bat.s_capacity}'})

        except BadRequest:
            raise
        except Exception as e:
            api.abort(400, f"Invalid data format: {str(e)}")

        try:
            # Create and solve optimizer
            optimizer = Optimizer(
                strategy=strategy,
                grid=grid,
                batteries=batteries,
                time_series=time_series,
                eta_c=data.get('eta_c', 0.95),
                eta_d=data.get('eta_d', 0.95),
                M=1e6,
                uncertainty=uncertainty,
                circuits=circuits,
            )

            started = time.perf_counter()
            result = optimizer.solve()
            elapsed = time.perf_counter() - started

            # one JSON line per request, so Log Analytics can attribute the response time to the
            # solve stages. The access log only carries the total.
            # evcc stamps its version on every request as evcc/<version>, so a change in the
            # solve mix can be read against the release that sent it
            line = {
                "client": request.headers.get('User-Agent'),
                "read": round(g.read, 3),
                "validate": round(validated - g.started - g.read, 3),
                "elapsed": round(elapsed, 3),
                "stages": optimizer.stage_seconds,
                "path": optimizer.solve_path,
                "preferences": optimizer.preference_stage,
                "continuity": optimizer.continuity_stage,
                "cost_stage_value": money(optimizer.cost_stage_value),
                "cost_stage_gap": money(optimizer.cost_stage_gap),
                "status": result.get('status'),
                "steps": optimizer.T,
                "c_imp_fixed": any(bat.grid_on_off for bat in batteries),
            }
            started, solved = g.started, time.perf_counter()

            # printed once the response is written, so respond covers marshalling and sending it,
            # and total lines up with the access log's %(D)s (#193). The request context, and g
            # with it, is gone by then.
            @after_this_request
            def log_on_close(response):
                def log():
                    now = time.perf_counter()
                    line.update(respond=round(now - solved, 3), total=round(now - started, 3))
                    print(json.dumps({"solve": line}), flush=True)
                response.call_on_close(log)
                return response

            dump_slow_request(data, elapsed, optimizer.cost_stage_gap, result.get('status'), g.get('subject'),
                              request.headers.get('User-Agent'))
            return result

        except Exception as e:
            # a failing solve is deterministic per request, so the dump is what makes it reproducible
            dump_slow_request(data, time.perf_counter() - g.started, None, type(e).__name__, g.get('subject'),
                              request.headers.get('User-Agent'))
            api.abort(500, f"Optimization failed: {str(e)}")


explain_input_model = api.model('ExplainInput', {
    'req': fields.Nested(optimization_input_model, required=True, description='The request the plan was computed from'),
    'res': fields.Nested(optimization_result_model, required=True, description='The plan returned for it'),
    'details': fields.Raw(required=False, description='Request details as evcc publishes them: timestamp per step, '
                                                      'batteryDetails with title, type and capacity per battery'),
    'currency': fields.String(required=False, description='Currency of the prices, EUR by default'),
    'language': fields.String(required=False, description='Language of the explanation as an IETF tag such as de, en by default'),
})

explain_result_model = api.model('ExplainResult', {
    'explanation': fields.String(description='Explanation of the plan, markdown'),
})

explain_feedback_model = api.inherit('ExplainFeedback', explain_input_model, {
    'explanation': fields.String(required=True, description='The explanation as returned by /optimize/explain'),
    'vote': fields.String(required=True, enum=['up', 'down'], description='Whether the explanation helped'),
    'comment': fields.String(required=False, description='What was wrong or missing, optional'),
})


def plan_payload():
    """The validated payload; the result model documents its fields but requires none of them."""
    data = api.payload
    for key in ('status', 'batteries'):
        if key not in data['res']:
            api.abort(400, f"res.{key} is a required property")
    return data


@ns.route('/explain')
class ExplainPlan(Resource):
    @api.expect(explain_input_model, validate=True)
    @api.marshal_with(explain_result_model)
    def post(self):
        """
        Explain an optimizer plan in plain language

        Renders the plan as text and asks a chat model why it looks the way it does.
        """
        if not settings.azure_openai_endpoint or not settings.azure_openai_key:
            api.abort(503, "Plan explanations are not configured")

        data = plan_payload()

        started = time.perf_counter()
        try:
            text, usage = explain.explain(data, settings)
        except explain.ExplainError as e:
            api.abort(502, str(e))

        # one JSON line per request, so the model cost can be read against the client that caused it
        print(json.dumps({"explain": {
            "client": request.headers.get('User-Agent'),
            "elapsed": round(time.perf_counter() - started, 3),
            "steps": len(data['req']['time_series']['dt']),
            "tokens": usage.get('total_tokens'),
        }}), flush=True)

        return {'explanation': text}


@ns.route('/explain/feedback')
class ExplainFeedback(Resource):
    @api.expect(explain_feedback_model, validate=True)
    def post(self):
        """
        Vote on an explanation

        Stores the plan, the explanation it got and the thumbs up or down with an optional comment.
        Nothing is stored until a user votes.
        """
        if not feedback.configured(settings):
            api.abort(503, "Explanation feedback is not configured")

        data = plan_payload()
        try:
            feedback.store(settings, data, explain.digest(data), explain.SYSTEM_PROMPT, g.get('subject'))
        except Exception as e:
            api.abort(502, f"feedback not stored: {str(e)[:200]}")

        return {}


@ns.route('/health')
class Health(Resource):
    def get(self):
        """Health check endpoint"""
        return {'status': 'healthy', 'message': 'EV Charging MILP API is running'}


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=7050)

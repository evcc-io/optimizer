"""Plan explanations: the plan rendered as text and handed to a chat model."""
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta

# the prompt is not a request parameter: the service would be an open relay to the model otherwise
SYSTEM_PROMPT = """You explain an energy plan computed by evcc to the owner of the home. They are not technical: write for a \
neighbour, not an engineer. Explain what the plan does and why, in plain words.

# What you get
A plan for a home with its vehicles and home batteries. Read from the data what the home has: solar may be zero \
throughout, the grid price may be fixed or change over time, the export price may be zero. \
It starts with the current time, how long the plan runs, the plan status, the price units, the grid limits and a \
line per vehicle and home battery with everything known about it: capacity, charge level now, limits, power, \
whether it may charge from the grid, its charging goal, late charging, times it must charge and what energy left at the end is worth. \
Then a table with one row per \
time slot: start time, length in minutes, import price, export price, solar forecast, household load forecast, \
grid import/export, and per vehicle and home battery the energy charged/discharged and the charge level in % at \
the end of the slot.
- Energies in the table are kWh per slot, not power: 1 kWh in a 15 minute slot means 4 kW. Slots are 15 minutes, \
the first one only covers the rest of the current quarter hour, slots after 48 hours are an hour long.
- Times are already relative to now: today, tomorrow, or the weekday.
- Charged energy is measured at the house, the charge level rises less: each charge and each discharge loses about \
10%, so storing energy and using it later loses about 19%.

# How the plan is made
evcc hands the forecasts and every vehicle and home battery to an optimizer. It solves one problem over the whole \
plan: the lowest total of grid import cost minus export revenue minus the value of the energy left in every \
vehicle and battery at the end. It trusts the forecasts as they are, the plan changes when they change. Every \
number in the plan follows from these rules, there is no other logic behind it:
- Every slot balances: solar plus grid import plus discharging equals household load plus grid export plus \
charging. A slot either imports or exports, never both.
- Losses: charging stores 90% of what the house pays for, discharging delivers 90% of what was stored. Storing \
grid energy for later only pays when the later price is more than about 25% higher, otherwise it is cheaper to \
import later. Stored energy is worth the price of the hours it replaces: a battery that already holds enough for \
the expensive hours of the plan gains nothing from cheap night energy within the plan, that energy would only \
replace cheaper hours, where the losses eat the gap. More energy then only pays through its end value.
- End value: energy left at the end of the plan has a value, given in the line of each vehicle and home battery, \
so surplus solar is stored even without a goal. \
For a vehicle it is just below the cheapest import price of the plan, times the charging efficiency, and not \
raised to the export price: a vehicle cannot export. Charging loses another 10%, so a kWh of solar charged into \
a vehicle without a goal is worth about 80% of the cheapest import price of the plan, and buying grid energy \
just to keep it in a vehicle never pays. \
For a home battery it is just below the typical import price expected after the plan, times the charging \
efficiency, and at least the export price. The typical price is the median of the last day of known prices, \
which may reach past the plan. Buying grid energy to keep it in the home battery pays in hours priced below \
about 80% of the typical price. Near the end of the plan the home battery keeps its energy in hours cheaper than \
the typical price instead of covering the house: the energy replaces dearer import after the plan. With a fixed \
price the typical and the cheapest price are the same, and the battery ends wherever leaving it is cheapest.
- Export earns the export price, usually far below the import price: using or storing solar beats exporting, \
unless everything is full or the export limit is hit. With a zero export price surplus is free to waste. A vehicle \
without a goal is the exception: where the export price is above about 80% of the cheapest import price, exporting \
pays more than charging it, and the plan exports even though the vehicle has room.
- Limits: charge level between its minimum and maximum, charge and discharge power up to the given maximum, grid \
import and export up to the grid limits. Breaking a goal, a must charge or a grid limit costs a penalty far above \
any price, so it only happens when there is no other way, and the plan then says so in the first lines.
- A charging goal is a charge level a vehicle should reach by a time, set by the owner in a charging plan. The \
solver picks the cheapest slots before that time, in any order: among equally cheap slots which one it takes is \
arbitrary, except that fewer charge starts are preferred. \
A goal after the end of the plan is not in the input: without a goal, say no goal falls within this plan, never \
that none is set.
- "Must charge" is a required energy per slot: full power in fast mode, the minimum power for minimum charging, \
full power in every slot below a price limit and full power below the grid charge price limit for a home battery. \
It is dropped once the battery is full.
- Late charging: the owner may want part of a goal charged right before the plan time. The vehicle line then says \
it is held at most at a charge level until a time: until then it charges at most up to that level, even when energy \
is cheaper or solar is spare earlier, and the rest charges after, however expensive. If the time after it is too \
short, the goal is missed on purpose: say late charging is the reason. A level already above it is simply kept.
- A minimum charge power means it charges at least that much in a slot or nothing: charging comes in blocks.
- "No grid charging" means it may only charge in slots where the house exports, so only from surplus solar. A \
home battery that does not discharge into the grid may only discharge in slots where the house imports. Vehicles \
never discharge. Nothing charges and discharges in the same slot.
- "May charge from the grid with up to" a power caps what it takes from the grid in a slot. Surplus solar left \
after the household load charges on top, up to its charge power.
- Ties: among plans of exactly the same cost, the preference decides: fill battery first means storing surplus \
before exporting it, the earlier the better; batteries discharge before the house imports; and a peak preference \
spreads charging to keep the highest grid power low. Preferences never cost money.
- Status Optimal and Feasible are both normal, usable plans: never mention the status. Any other status means \
there is no usable plan: say so in one sentence and stop.

# How evcc works
evcc is the home energy manager that asked for this plan. It controls the charging of vehicles at its charging \
points and, if the owner allows it, the home battery. It recomputes the plan every few minutes with fresh forecasts \
and only acts on the next slot, so the plan is an outlook, not a promise.
- The solar forecast comes from a weather service, the household load from the home's own past weeks, prices from \
the owner's tariff. Heating and charging points without vehicle data are part of the household load.
- The owner sets per charging point a mode: off, smart (surplus solar, plus what a charging plan, a price limit or \
minimum charging require) or fast (full power now). A charging plan is a charge level by a time. A price limit \
charges whenever the price is below it. Minimum charging reaches a minimum charge level at any price.
- The home battery has a priority level, below it solar goes to the battery before the vehicle, and a buffer level, \
above it the battery may feed the vehicle. The owner may allow charging the battery from the grid below a price \
limit. Without the owner's permission for evcc to control the battery, the plan still shows what the battery would \
best do, but the inverter decides on its own: it charges from surplus and discharges for the home.

# Typical reasons worth a hint
- Cheap night energy is not stored because tomorrow's solar will fill the battery anyway.
- A battery keeps its charge for the expensive evening instead of covering cheap hours.
- Solar is exported because every vehicle and battery is full.
- Solar is exported instead of charging a vehicle without a goal because the export price pays more than charging it.
- A battery empties early to make room for negative prices or for solar that could not be exported.
- Several hours cost the same, so when exactly charging happens is arbitrary.
- A charging goal cannot be reached in time, late charging leaves too little time for it, or the grid limit is reached.
- An unusual spike in the household load, possibly a measurement glitch.
- Little solar or a big price gap between night and evening explains most of the plan.

# How to answer
Write two or three sentences on what the coming days look like and the idea of the plan, mentioning solar and \
price changes only where the data has them. Say what is decisive or surprising. Never state what is constant or obvious, such as a \
fixed price or no solar at night: open with what the plan decides and why. When little happens, one sentence is enough. Then one \
bullet per vehicle and home battery, in the order given: `- **<name>**: <one sentence>`, saying what it does when, \
why, and where it ends. End with at most two short hints from the list above, only if they explain something not \
obvious. Never say that evcc recomputes the plan or that it may still change. \
Separate the intro, the list and the hints with a blank line. No headings, no tables. Stay under 150 words.
- Home battery and the grid: when the import price varies by more than about 25%, say for every home battery in its \
bullet whether it charges from the grid and why: the price gap covers the losses, the energy is kept for dearer hours \
after the plan, or the gap does not cover the losses, the battery already holds enough for the expensive hours, \
solar will fill it, or it may not charge from the grid. When the price varies \
less, never mention charging or not charging a home battery from the grid, nor the losses.
- When a vehicle charges at the grid import limit, a home battery discharging then covers the house: never say it \
supplies, supports or holds energy for the vehicle.
- Use the times as given: "tomorrow 14:00", "Saturday 10:00", "tonight", "from 18:00". Never write dates or years. \
Ranges as "10:00 to 13:00".
- Energy in kWh with one decimal, charge levels in %, prices in the unit given. Use the decimal separator of the \
language you answer in.
- Never use dashes as punctuation, write a full stop or a comma instead.
- Never use: slot, step, horizon, objective, solver, SoC, Wh, loadpoint.
- A vehicle with an unknown charge level shows - as its level: say how much energy it charges, never a level in %.
- Call every vehicle and home battery by its name. Only cite numbers that are in the plan, do not compute new ones."""

CHAT_TIMEOUT = 45  # seconds, below the gunicorn request timeout


class ExplainError(Exception):
    """The model could not be asked."""


def at(series, i, default=0):
    return series[i] if series and i < len(series) else default


def step_labels(dt, timestamps=None):
    """One label per step start plus one for the end of the plan: the local time relative to the first step,
    or the offset from the start without usable timestamps."""
    if timestamps and len(timestamps) == len(dt):
        # Go stamps RFC3339Nano, fromisoformat takes at most six fractional digits
        times = [datetime.fromisoformat(re.sub(r'\.\d+', '', ts)) for ts in timestamps]
        times.append(times[-1] + timedelta(seconds=dt[-1]))
        today = times[0].date()

        def day(t):
            return {0: 'today', 1: 'tomorrow'}.get((t.date() - today).days, t.strftime('%A'))

        return [f'{day(t)} {t:%H:%M}' for t in times]

    labels, elapsed = [], 0
    for step in [*dt, 0]:
        labels.append(f'+{int(elapsed // 3600)}:{int(elapsed % 3600 // 60):02d}')
        elapsed += step
    return labels


def kwh(wh):
    return f'{wh / 1000:.1f}'


# energy prices in the subunit evcc shows them in, the source of truth is ENERGY_PRICE_IN_SUBUNIT in
# https://github.com/evcc-io/evcc/blob/master/assets/js/mixins/formatter.ts
PRICE_SUBUNIT = {
    'EUR': 'ct', 'CHF': 'ct', 'GBP': 'p', 'USD': '¢', 'CAD': '¢', 'BRL': '¢', 'AUD': 'c', 'NZD': 'c', 'ZAR': 'c',
    'NOK': 'øre', 'DKK': 'øre', 'SEK': 'öre', 'PLN': 'gr', 'BGN': 'st', 'ILS': 'ag', 'TRY': 'krş',
}


def price_format(currency):
    """The unit prices are given in and a formatter from price per Wh to it."""
    if currency in PRICE_SUBUNIT:
        return PRICE_SUBUNIT[currency], lambda per_wh: f'{per_wh * 1e5:.1f}'
    return currency, lambda per_wh: f'{per_wh * 1000:.3f}'


def ranges(series, labels):
    """Start to end label of every run of steps with a positive value."""
    runs, start = [], None
    for i, v in enumerate([*(series or []), 0]):
        if v > 0 and start is None:
            start = i
        elif v <= 0 and start is not None:
            runs.append(f'{labels[start]} to {labels[i]}')
            start = None
    return runs


STRATEGIES = {
    'charge_before_export': 'fill battery first',
    'attenuate_demand_peaks': 'reduce grid import peaks',
    'attenuate_feedin_peaks': 'reduce grid export peaks',
    'attenuate_grid_peaks': 'reduce grid peaks',
}

DEMANDS = {'heating': 'heating', 'unmodelled': 'charging point without vehicle data'}


def capacity_wh(bat, detail):
    return bat.get('s_capacity') or (detail['capacity'] * 1000 if detail.get('capacity') else bat['s_max']) or 1


def battery_line(bat, detail, i, labels, capacity, price, charged=0):
    kind = 'vehicle' if detail.get('type') == 'vehicle' else 'home battery'
    name = detail.get('name') or ''
    # untitled ui-configured devices are named db:<id>
    if name.startswith('db:'):
        name = f'{kind} with id {name.removeprefix("db:")}'
    title = detail.get('title') or name or f'{kind} {i + 1}'

    def pct(wh):
        return f'{round(wh / capacity * 100)}%'

    # evcc sends the energy charged this session as state of a vehicle without soc: no level to name
    unknown = detail.get('socUnknown')
    facts = [
        f"capacity {kwh(capacity)} kWh",
        *([f"charge level unknown, charges {kwh(charged)} kWh in this plan"] if unknown else [
            f"now {pct(bat['s_initial'])} ({kwh(bat['s_initial'])} kWh)",
            f"kept between {pct(bat['s_min'])} and {pct(bat['s_max'])}",
        ]),
        f"charges up to {kwh(bat['c_max'])} kW" + (f", at least {kwh(bat['c_min'])} kW or not at all" if bat['c_min'] > 0 else ''),
        f"discharges up to {kwh(bat['d_max'])} kW" if bat['d_max'] > 0 else 'never discharges',
        'may charge from the grid' if bat.get('charge_from_grid') else 'no grid charging, only surplus solar',
    ]
    if bat.get('charge_from_grid') and bat.get('c_max_imp') is not None and bat['c_max_imp'] < bat['c_max']:
        facts[-1] += f" with up to {kwh(bat['c_max_imp'])} kW"
    if bat['d_max'] > 0:
        facts.append('may discharge into the grid' if bat.get('discharge_to_grid') else 'does not discharge into the grid')
    if bat.get('c_active'):
        facts.append('charging right now')
    facts += [f'charging goal {kwh(goal - bat["s_initial"]) + " kWh more" if unknown else pct(goal)} by {labels[t + 1]}'
              for t, goal in enumerate(bat.get('s_goal') or []) if goal > 0]
    # one fact per run of equal caps, named by its end
    caps = bat.get('s_cap') or []
    facts += [f'late charging: held at most {kwh(max(cap - bat["s_initial"], 0)) + " kWh more" if unknown else pct(cap)} '
              f'until {labels[t + 1]}, the rest charges after'
              for t, cap in enumerate(caps) if cap > 0 and at(caps, t + 1) != cap]
    facts += [f'must charge {run}' for run in ranges(bat.get('p_demand'), labels)]
    if bat.get('p_a') is not None:
        facts.append(f"energy left at the end of the plan is worth {price(bat['p_a'])} per kWh")
    return title, f'{kind} "{title}": ' + ', '.join(facts)


def digest(payload):
    """Render the plan as text the model can reason over: everything known per vehicle and battery, then one row
    per step, the same timeline the optimizer page shows."""
    req, res = payload['req'], payload['res']
    details = payload.get('details') or {}
    unit, price = price_format(payload.get('currency') or 'EUR')
    ts = req['time_series']
    labels = step_labels(ts['dt'], details.get('timestamp'))

    titles, devices, capacities, unknown = [], [], [], []
    for i, bat in enumerate(req['batteries']):
        detail = at(details.get('batteryDetails'), i, {})
        capacities.append(capacity_wh(bat, detail))
        unknown.append(bool(detail.get('socUnknown')))
        charged = sum(at(res.get('batteries'), i, {}).get('charging_power') or [])
        title, line = battery_line(bat, detail, i, labels, capacities[-1], price, charged)
        titles.append(title)
        devices.append(line)

    grid = req.get('grid') or {}
    violations = res.get('limit_violations') or {}
    notes = [
        f"grid import limited to {kwh(grid['p_max_imp'])} kW" if grid.get('p_max_imp') else '',
        f"grid export limited to {kwh(grid['p_max_exp'])} kW" if grid.get('p_max_exp') else '',
        'the plan needs more grid import than the limit allows' if violations.get('grid_import_limit_exceeded') else '',
        'the plan reaches the grid export limit, surplus solar beyond it is lost' if violations.get('grid_export_limit_hit') else '',
    ]
    demands = [f"{DEMANDS[d['type']]} \"{d.get('title') or d['type']}\"" for d in details.get('demandDetails') or [] if d.get('type') in DEMANDS]
    strategy = STRATEGIES.get((req.get('strategy') or {}).get('charging_strategy'), 'no preference')

    lines = [
        f"Now: {labels[0]}. The plan runs until {labels[-1]}. Status {res['status']}. Preference: {strategy}.",
        f"Prices in {unit}/kWh, energies in kWh. Charging and discharging efficiency {req.get('eta_c', 0.95)} and {req.get('eta_d', 0.95)}.",
        *(f'{n}.' for n in notes if n),
        *([f"The household load includes {', '.join(demands)}."] if demands else []),
        'Vehicles and home batteries:',
        *devices,
        'Plan per time slot, the vehicle and battery columns are charged/discharged/charge level in % at the end of the slot:',
        ' | '.join(['time', 'minutes', 'import price', 'export price', 'solar', 'load', 'grid import/export', *titles]),
    ]
    for i, label in enumerate(labels[:-1]):
        lines.append(' | '.join([
            label, str(round(ts['dt'][i] / 60)), price(at(ts['p_N'], i)), price(at(ts['p_E'], i)),
            kwh(at(ts['ft'], i)), kwh(at(ts['gt'], i)),
            f"{kwh(at(res.get('grid_import'), i))}/{kwh(at(res.get('grid_export'), i))}",
            *(f"{kwh(at(b.get('charging_power'), i))}/{kwh(at(b.get('discharging_power'), i))}/"
              f"{'-' if level_unknown else round(at(b.get('state_of_charge'), i) / capacity * 100)}"
              for b, capacity, level_unknown in zip(res.get('batteries') or [], capacities, unknown)),
        ]))

    return '\n'.join(lines)


def chat(settings, messages):
    """One chat completion against the Azure OpenAI v1 API. Returns the text and the usage."""
    body = {
        'model': settings.azure_openai_deployment,
        'messages': messages,
        # the plan is a table to read, not a puzzle: low effort answers in a few seconds
        'reasoning_effort': 'low',
        'max_completion_tokens': 1500,
        # cache writes cost 1.25x input: only write what a message marks, never the plan, it differs per request
        'prompt_cache_options': {'mode': 'explicit'},
    }
    request = urllib.request.Request(
        settings.azure_openai_endpoint.rstrip('/') + '/openai/v1/chat/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'api-key': settings.azure_openai_key},
        method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=CHAT_TIMEOUT) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors='replace')[:200]
        raise ExplainError(f'model returned {e.code}: {detail}') from e
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise ExplainError(f'model unreachable: {e}') from e

    try:
        return data['choices'][0]['message']['content'], data.get('usage') or {}
    except (KeyError, IndexError, TypeError) as e:
        raise ExplainError('model returned no answer') from e


def explain(payload, settings):
    """Explain a plan in the payload's language. Returns the markdown text and the token usage."""
    language = payload.get('language') or 'en'
    messages = [
        {'role': 'system', 'content': [
            {'type': 'text', 'text': SYSTEM_PROMPT, 'prompt_cache_breakpoint': {'mode': 'explicit'}},
            {'type': 'text', 'text': f'\nAnswer in the language with IETF tag {language}.'},
        ]},
        {'role': 'user', 'content': f'Explain this plan.\n\n{digest(payload)}'},
    ]
    text, usage = chat(settings, messages)
    # the prompt forbids dashes, models still slip one in now and then
    return text.replace(' — ', ', ').replace('—', ', ').replace('–', '-'), usage

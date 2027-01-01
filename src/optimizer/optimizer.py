import heapq
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from math import ceil, floor, isfinite
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional

import highspy
import numpy as np
import pulp

from .settings import OptimizerSettings


@dataclass
class OptimizationStrategy:
    charging_strategy: str
    discharging_strategy: str


# charging strategies that level grid peaks, mapped to the metered sides they level.
# 'imp' is the demand side (grid import), 'exp' the feed-in side (grid export).
PEAK_STRATEGY_SIDES = {
    'attenuate_demand_peaks': ('imp',),
    'attenuate_feedin_peaks': ('exp',),
    'attenuate_grid_peaks': ('imp', 'exp'),
}

# every strategy the optimizer acts on. An unknown name reaches no branch below and the request is
# then solved without a strategy at all, which is indistinguishable from success in the response:
# the schedule is cost optimal, the status says Optimal, and only the shape of the profile gives it
# away. Listed here next to the code that reads them so the API can reject the rest up front.
CHARGING_STRATEGIES = ('none', 'charge_before_export', *PEAK_STRATEGY_SIDES)
DISCHARGING_STRATEGIES = ('none', 'discharge_before_import')

# magnitude the largest objective coefficient is placed at before the model goes to the solver.
# CBC judges improvements against absolute tolerances (~1e-7), and with prices given per Wh the
# raw coefficients land close to that bound, so real improvements get pruned as numerical noise.
# Scaling does not change the argmax, it only moves the window. The reported objective value is
# recalculated from the solution and stays in its original unit.
OBJECTIVE_TARGET = 1e6

# fixed factor to use instead of deriving one from the coefficients. None derives it, which is the
# production setting; the tests pin it to compare two scalings of the same model.
OBJECTIVE_SCALE = None


def coefficients_of(expression) -> list[float]:
    """Coefficients of an objective part, which is still the plain 0 it started from when no term
    was added to it."""
    if isinstance(expression, (int, float)):
        return []
    if isinstance(expression, pulp.LpVariable):
        return [1.0]
    return list(expression.values())


def objective_scale(objective) -> float:
    """
    Factor that puts the largest objective coefficient at OBJECTIVE_TARGET.

    Derived from the coefficients rather than fixed, because their magnitude is set by the request:
    prices per Wh, a demand rate per W, the penalty base they scale from. Across the stored cases
    the largest coefficient moves by three orders, from 1.6e-1 where market prices go negative to
    3e2 on the peak levelling ones, so a single constant lands the same model anywhere in that
    range and a fixed 1e6 pushes six of nineteen past 1e6 in the model handed to the solver.

    Anchored on the largest coefficient and not on the smallest: the smallest is a strategy tie
    breaker, deliberately tiny, and aiming that one at a floor drags the whole objective down with
    it. Measured, that costs 3 requests of 335 their solution and runs others three times past the
    time limit, because the objective ends up orders below a constraint matrix that carries a big M
    of 1e6. The span within a model is up to 1e8 and no single factor can fix that, only the model.
    """
    if OBJECTIVE_SCALE is not None:
        return OBJECTIVE_SCALE
    coefficients = [abs(c) for c in coefficients_of(objective) if c]
    if not coefficients:
        return 1.0
    return OBJECTIVE_TARGET / max(coefficients)


def _complete_solution(problem: pulp.LpProblem) -> bool:
    return all(var.name == '__dummy' or (var.varValue is not None and isfinite(var.varValue)) for var in problem.variables())


# name of the constraint the second stage adds to keep the money the first stage found
COST_BOUND = 'cost_bound'
# name of the slack variable on that row, see _solve_preferences
COST_SLACK = 'cost_slack'

# slack on that constraint, so a preference budget of zero stays feasible against the solver's
# own rounding rather than turning into an infeasible model. Whatever is granted here is spent:
# the second stage is indifferent to money and drops straight to the bound, so this is a direct
# loss on every request and belongs as low as CBC allows. A hundredth of a cent, absolute and not
# relative to the objective: penalties push the objective into the hundred thousands on a case
# like 018-high-soc-initial, where a relative slack of 1e-7 would hand over 1.6 cents of real
# money. Below 1e-5 the golden cases start coming back infeasible over a bound their own first
# stage solution satisfies, 3 of 19 at 1e-7 and 13 of 19 at 1e-9. That costs the tie break for
# those requests but no money, see the fallback in _solve_preferences.
COST_BOUND_SLACK = 1e-5

# ceiling for the slack ladder in _solve_preferences. CBC declares the pinned tie break LP
# infeasible on some production splits over a bound its own incumbent satisfies: the model's
# big M rows put CBC's solve-time perturbation orders above any hundredth-of-a-cent slack, and
# no algorithm switch helps (primal, dual, barrier and perturbation-off all agree). Measured on
# two captured requests, feasibility returns at 3e-4 and 1e-3. Each retry multiplies the slack
# by ten, so the ceiling is reached in three; it is half the default gap_abs, money the cost
# stage may already have left on the table, and the alternative is no tie break at all.
COST_BOUND_SLACK_CEILING = 1e-2

# how far below the bound the check in _solve_preferences still accepts a solution. CBC treats
# that row like any other, so it may miss it by its feasibility tolerance: measured at 1.2e-5 on
# 024-attenuate-demand-peaks, where rejecting over it threw away a tie break worth four times the
# peak. A hundredth of a cent, three orders below the gap the cost stage may already leave.
COST_BOUND_TOLERANCE = 1e-4

# how far off 0 or 1 a binary may land and still count as integral. CBC's own integer tolerance
# defaults to 1e-6 and it rounds within that before reporting, so anything above this came back
# from a relaxation rather than from a rounding difference.
INTEGRALITY_TOLERANCE = 1e-5

# how far a row or bound may be missed and the schedule still count as honouring the model. CBC
# writes its solution with 8 significant digits, so a balance row over a 40 kWh SOC comes back off
# by up to 1e-3 Wh, while a schedule that breaks the model misses by whole charging steps.
FEASIBILITY_TOLERANCE = 1e-2

# share of OPTIMIZER_TIME_LIMIT the probe gets before the solve falls back to the split. Kept well
# under half: the probe is pure loss on a request that ends up splitting anyway, so it should be
# long enough to catch the ordinary ones and no longer. Measured over the captured slow requests,
# p95 on a joint solve lands near 1.5 s, so a fifth of a 10 s limit clears the ordinary traffic.
PROBE_SHARE = 0.2

# share of OPTIMIZER_TIME_LIMIT reserved for the tie break stage, and the cap on what it spends.
# The cost stage is held to the rest, so a request that is hard on money still gets the money right
# and only loses part of the tie break.
#
# Reserved, not granted from what is left over. The cost stage is anytime branch and bound: on a
# request it cannot close it consumes every second it is offered, which is exactly the shape of
# request the tie break matters on. That left the tie break with 'no time' and the strategy silently
# doing nothing, visible only as a 'Feasible' status. Measured over the stored cases at three time
# limits, holding this back costs no money and no latency.
#
# Sized to seat the stage and no more: a reserve too small to seat it is worse than none, idle
# time the cost stage could have used, and a reserve larger than the stage can spend is the same
# idle time on the other side. The MILP tie break is capped at MILP_PREFERENCE_TIME_SHARE; 0.25 of
# the production 10 s limit seated that cap at 2.5 s with the LP floors in the margin, and what
# the lower cap leaves of the slice returns as response time. This was
# 0.4 before the cap existed, and production paid for it: the revision that introduced the reserve
# alone moved p95 from 0.99 s to 1.41 s with the share of solves at the 10 s limit unchanged.
PREFERENCE_TIME_SHARE = 0.25

# CBC closes a solve at its gap tolerance as "Optimal (within gap tolerance)", which pulp 4 reports
# as GapLimit. Its default gap is numerical noise and the cost stage asks for one deliberately, so
# both count as proven, the way pulp 3 read them.
PROVEN = (pulp.LpSolveStatus.Optimal, pulp.LpSolveStatus.GapLimit)

# wall clock past a HiGHS solve's time limit after which it is interrupted. The continuity
# candidate ran 5 to 13 times over a 1 s limit on CBC in production (#194); HiGHS checks its
# time limit itself, the interrupt is the backstop. A run that ends normally finishes within a
# few tenths of its limit.
CUTOFF_MARGIN = 0.5

# reported status per pulp status when the solver returned no schedule. Every limit the solver
# stopped on without a schedule is a Not Solved, the reason is not part of the API.
STATUS_LABELS = {
    'Infeasible': 'Infeasible',
    'Unbounded': 'Unbounded',
    'Undefined': 'Undefined',
}

# The stage clocks below are shares of OPTIMIZER_TIME_LIMIT, measured as seconds on the production
# limit of REFERENCE_TIME_LIMIT. A slower host raises the limit and every stage scales with it.
# Stages that cap themselves without a time limit take their share of the reference.
REFERENCE_TIME_LIMIT = 10.0

# share the tie break MILP may spend. Distinct from PREFERENCE_TIME_SHARE, which is what the
# cost stage may not eat: the reserve seats the stage, this caps its spend. Measured over 16
# captured production splits on CBC, the MILP found everything it would find within 2.5 s. On
# HiGHS the stage is the one that hits its cap: 44 of 53 benchmark splits ran the full 2.5 s and
# ended 'TimeLimit unused', and production logged the cap on 0.66 percent of hybrid requests
# against 0.03 percent on CBC. Capping at 1 s cut the mixed benchmark's sum by 13 percent and
# p95 from 8.7 to 7.2 s with the preference value unchanged beyond seed noise (1 worse, 1 better
# of 170). Requests without a time limit stay uncapped, they asked to be solved out.
MILP_PREFERENCE_TIME_SHARE = 0.1

# share the cost stage may spend on a split. Fixed rather than what the reserve leaves of the
# limit: the stage is anytime branch and bound and consumes whatever it is offered, so on the
# production 10 s limit every split ran 5.4 s of it and 17 percent of them ended past the limit.
# The split is 3 percent of the traffic and 38 percent of the CPU. Whether the seconds past 3 buy
# money is what cost_stage_gap is logged to answer. Requests without a time limit stay uncapped.
COST_TIME_SHARE = 0.3

# clock the pinned LP tie break may use. It is a linear program over a schedule that is already
# feasible, worst measured 0.165 s over the stored cases, so this is a guard against a pathological
# model rather than a budget. It runs even once the deadline is gone: without it a request that
# spent its whole clock on the money gets no strategy at all.
LP_PREFERENCE_TIME_LIMIT = 1.0

# share of solve time above which the continuity stage is not tried at all, and the clock the
# candidate gets on the joint path, see _continuity_clock. The joint path is 97 % of the traffic
# and a tenth of a second there is replicas: one cap for every path at 2.5 s lifted its mean solve
# from 0.57 to 0.67 s within minutes, for a split improvement rate of 6.4 instead of 4.9 %.
CONTINUITY_TIME_SHARE = 0.1
# share the candidate gets on a split. That request has paid for a probe that proved nothing and
# ends around 5 to 6 s of the 10 s limit, so 2.5 s fits inside what is left, and 1 s was too short:
# every split that ran the stage at 1 s ended at the cap, where the stored #170 request needs 1.1 s.
# Both bounded by the request deadline.
CONTINUITY_SPLIT_TIME_SHARE = 0.25
CONTINUITY_TOLERANCE = 1e-5

# grid energy variable and limit exceedance variable per leveled side
PEAK_SIDE_VARIABLES = {
    'imp': ('n', 'e_imp_lim_exc'),
    'exp': ('e', 'e_exp_lim_exc'),
}


# Seconds of the horizon in which c_imp_fixed applies. Later steps are replanned before they run, and 24 h
# cost 31 of 118 captured requests their optimality proof
GRID_ON_OFF_WINDOW = 12 * 3600


@dataclass
class GridConfig:
    p_max_imp: float
    p_max_exp: float
    prc_p_exc_imp: float


@dataclass
class BatteryConfig:
    charge_from_grid: bool
    discharge_to_grid: bool
    s_capacity: float
    s_min: float
    s_max: float
    s_initial: float
    c_min: float
    c_max: float
    d_max: float
    p_a: float
    p_demand: Optional[List[float]] = None  # Minimum charge demand (Wh)
    s_goal: Optional[List[float]] = None  # Goal state of charge (Wh)
    s_cap: Optional[List[float]] = None  # State of charge held below s_max at a step (Wh), 0 for none
    c_priority: int = 0
    c_active: bool = False  # Whether the device is charging at the start of the horizon
    c_max_imp: Optional[float] = None  # Maximum charge power taken from the grid (W)
    eta_c: Optional[float] = None  # Charging efficiency, defaults to the request's
    eta_d: Optional[float] = None  # Discharging efficiency, defaults to the request's
    c_imp_fixed: bool = False  # Grid charging is on/off at c_max_grid instead of any power up to it

    @property
    def c_max_grid(self) -> float:
        return self.c_max if self.c_max_imp is None else min(self.c_max, self.c_max_imp)

    @property
    def grid_on_off(self) -> bool:
        return self.c_imp_fixed and self.charge_from_grid and self.c_max_grid > 0

    def s_limit(self, t: int) -> float:
        """Maximum state of charge at a step (Wh): a cap lowers s_max."""
        return min(self.s_max, self.s_cap[t]) if self.s_cap is not None and self.s_cap[t] > 0 else self.s_max


@dataclass
class CircuitConfig:
    p_max: float  # Maximum charge power sum of the listed batteries [W]
    batteries: List[int]  # Indices into the batteries list


@dataclass
class TimeSeriesData:
    dt: List[int]  # time step length [s]
    gt: List[float]  # Required total energy [Wh]
    ft: List[float]  # Forecasted production [Wh]
    p_N: List[float]  # Import prices [currency unit/Wh]
    p_E: List[float]  # Export prices [currency unit/Wh]
    ft_min: Optional[List[float]] = None  # Lowest production curtailment can reach [Wh], None if solar cannot be curtailed


@dataclass
class UncertaintyConfig:
    """Forecast uncertainty the schedule hedges against, see _add_uncertainty_constraints."""
    ft_dev: float = 0.  # share of the solar forecast that may fall short per step
    gt_dev: float = 0.  # share of the demand forecast that may be exceeded per step
    budget: float = 0.  # steps that deviate adversely at once, 0 disables the hedge

    def active(self) -> bool:
        return self.budget > 0 and (self.ft_dev > 0 or self.gt_dev > 0)


# share the hedge prices protection below its worth, so a schedule that only ties the worst case
# keeps the plan the forecast prefers
HEDGE_TIE_DISCOUNT = 1e-3

# seconds the worst case looks back. The schedule is replanned long before a day has passed, so an
# older forecast error is behind it, and counting from the horizon start grows the reserve day by day
HEDGE_WINDOW = 86400


@cache
def cbc_takes_mip_start(path: str) -> bool:
    """Whether the CBC binary at path handles a MIP start on a maximization model.

    Before 2.10.13 CBC set the cutoff of a MIP start with the sign of a minimization (Cbc bc74ac62).
    On this model that returned a worse schedule as proven optimal, or declared it infeasible over a
    cost bound the start satisfies. The image ships 2.10.13 on amd64 and Debian's 2.10.12 on arm64.
    """
    banner = subprocess.run([path], input='', capture_output=True, text=True, timeout=10, check=False).stdout
    version = re.search(r'Version: (\d+)\.(\d+)\.(\d+)', banner)
    return version is not None and tuple(map(int, version.groups())) >= (2, 10, 13)


class Optimizer:
    """
    Optimizer class building the MILP model from the input data, and provides
    solve() function to run optimization and return the results
    """

    def __init__(self, strategy: OptimizationStrategy, grid: GridConfig, batteries: List[BatteryConfig], time_series: TimeSeriesData,
                 eta_c: float = 0.95, eta_d: float = 0.95, M: float = 1e6, optimizer_settings: OptimizerSettings | None = None,
                 uncertainty: UncertaintyConfig | None = None,
                 circuits: List[CircuitConfig] | None = None):
        """
        Optimizer Constructor
        """

        self.settings = optimizer_settings or OptimizerSettings()

        self.strategy = strategy
        self.grid = grid
        self.batteries = [replace(bat, eta_c=eta_c if bat.eta_c is None else bat.eta_c,
                                  eta_d=eta_d if bat.eta_d is None else bat.eta_d) for bat in batteries]
        self.time_series = time_series
        self.uncertainty = uncertainty or UncertaintyConfig()
        self.circuits = circuits or []
        self.M = M
        # number of time steps
        self.T = len(time_series.gt)
        # time step range
        self.time_steps = range(self.T)
        # the optimization problem
        self.problem = None
        # factor the objective went to the solver with, set by _setup_target_function
        self.objective_scale = None
        # objective split, filled by _setup_target_function: real money and preferences
        self.cost_objective = 0
        self.preference_objective = 0
        # how the preference stage of the last solve() ended, and the money the cost stage had
        # found before it ran. Everything below that value was given away deciding the tie.
        self.preference_stage = None
        self.cost_stage_value = None
        # money the cost stage could not rule out above its schedule, in currency. Zero when it
        # proved the value, None when it did not run.
        self.cost_stage_gap = None
        # whether the money of the reported schedule is proven. The tie break proves only its own
        # objective under the cost stage's bound, never that bound itself.
        self.cost_stage_proven = True
        # 'joint' when the probe proved the whole objective, 'split' when it fell back
        self.solve_path = None
        # how the solve whose schedule sits in the variables ended. A stage that discards what it
        # got restores the stats of the schedule it falls back to along with the values.
        self.stats: pulp.LpSolveStats | None = None
        # (deadline, event) while _hard_limit runs a HiGHS solve, read by its interrupt callback
        self._cutoff = None
        # the stage _timed is running, what _stage_solver picks the solver by
        self._stage = None
        # wall clock per stage of the last solve(), keyed build/probe/cost/tie_break. What the
        # response time was spent on, where the access log only carries the total.
        self.stage_seconds = {}
        # dictionary of optimizer variables
        self.variables = {}

        # with a demand rate given, the grid import limit is the threshold beyond which the rate
        # applies. Needed by the penalty scaling below as well as by the constraints and objective.
        self.is_grid_demand_rate_active = (self.grid.p_max_imp is not None
                                           and self.grid.prc_p_exc_imp is not None)

        # Compute scaling for strategy control parameters
        self.min_import_price = np.min(self.time_series.p_N)
        self.max_import_price = np.max(self.time_series.p_N)
        self.max_export_price = np.max(self.time_series.p_E)

        # scaling base for penalty parameters, derived from the largest real currency/Wh rate
        # any economic term in the model can command, so that the avoidance penalties below
        # (which are all multiples of penalty_base applied to Wh-denominated violations) stay
        # above real cost trade-offs regardless of the price data. Make sure it's always positive.
        real_prices_per_wh = [
            self.max_import_price,
            self.max_export_price,
            *(bat.p_a for bat in self.batteries),
        ]
        if self.is_grid_demand_rate_active:
            # prc_p_exc_imp is currency/W and the charge is set by the single worst time step, so
            # 1 Wh kept out of the binding step is worth 3600/dt[t] W of it. Converting over the
            # shortest step keeps the penalties above that incentive everywhere, converting over the
            # horizon does not: a violation confined to one short step would outweigh them.
            real_prices_per_wh.append(self.grid.prc_p_exc_imp * 3600. / min(self.time_series.dt))
        self.penalty_base = np.max(real_prices_per_wh + [0.1e-3])

        # scaling for penalty parameters
        self.prc_e_goal_pen = self.penalty_base * 10e1
        self.prc_p_goal_pen = self.penalty_base * 10e1
        self.prc_soc_exc_pen = self.penalty_base * 10e2

        # penalty for exceeding grid import limit. Result shall not become infeasible but report the violation
        # with helpful information
        self.prc_e_grid_imp_pen = self.penalty_base * 10e1
        # penalty for exceeding the grid export limit. Result shall not become infeasible but report the 'lost'
        # solar power
        self.prc_e_grid_exp_pen = self.penalty_base * 10e1

        # weight of the grid peak leveling strategies. A step to step ramp term at penalty_base·1e-5
        # sat next to it until this change. It priced the transitions only, so it could not tell a
        # straight climb from a plateau, and the second absolute value system over the same grid
        # power cost around a fifth of the solve time of a leveling case. See the blind spot noted
        # in _add_energy_balance_constraints for what its removal gives up.
        self.prc_p_peak = self.penalty_base * 1e-3

        # grid sides leveled by the active peak attenuation strategy, empty for all other strategies
        self.peak_sides = PEAK_STRATEGY_SIDES.get(strategy.charging_strategy, ())

    def create_model(self):
        """
        Create and initialize the MILP model
        """

        # Create problem
        self.problem = pulp.LpProblem("EV_Charging_Optimization", pulp.LpMaximize)

        self._setup_variables()
        self._setup_solar()
        self._setup_target_function()
        self._add_energy_balance_constraints()
        self._add_battery_constraints()
        self._add_uncertainty_constraints()
        self._add_circuit_constraints()

    def _setup_variables(self):
        """
        Set up the variables of the MILP optimizer
        """

        # Charging power variables [Wh]
        self.variables['c'] = {}
        for i, bat in enumerate(self.batteries):
            self.variables['c'][i] = [
                self.problem.add_variable(f"c_{i}_{t}", lowBound=0, upBound=bat.c_max * self.time_series.dt[t] / 3600.)
                for t in self.time_steps
            ]

        # Discharging power variables [Wh]
        self.variables['d'] = {}
        for i, bat in enumerate(self.batteries):
            self.variables['d'][i] = [
                self.problem.add_variable(f"d_{i}_{t}", lowBound=0, upBound=bat.d_max * self.time_series.dt[t] / 3600.)
                for t in self.time_steps
            ]

        # State of charge variables [Wh]
        self.variables['s'] = {}
        for i, bat in enumerate(self.batteries):
            self.variables['s'][i] = [
                self.problem.add_variable(f"s_{i}_{t}", lowBound=0, upBound=bat.s_capacity)
                for t in self.time_steps
            ]

        # penalty variable for not reaching given charge goals
        # variables are kept in a matrix Batteries X time steps, only those elements will have an
        # entry != None that have a SOC goal > 0 defined in the input data
        self.variables['s_goal_pen'] = [[None for t in self.time_steps] for i in range(len(self.batteries))]
        for i, bat in enumerate(self.batteries):
            if self.batteries[i].s_goal is not None:
                for t in self.time_steps:
                    if self.batteries[i].s_goal[t] > 0:
                        self.variables['s_goal_pen'][i][t] = self.problem.add_variable(f"s_goal_pen_{i}_{t}", lowBound=0)

        # penalty variable for not being able to charge with the required power
        self.variables['p_demand_pen'] = [[None for t in self.time_steps] for i in range(len(self.batteries))]
        # binary variable to allow one out of two alternative constraints
        self.variables['z_p_demand'] = [[None for t in self.time_steps] for i in range(len(self.batteries))]
        # binary variable to capture when s_max is reached
        self.variables['z_s_max_reached'] = [[None for t in self.time_steps] for i in range(len(self.batteries))]
        for i, bat in enumerate(self.batteries):
            if bat.p_demand is not None:
                for t in self.time_steps:
                    self.variables['p_demand_pen'][i][t] = self.problem.add_variable(f"p_demand_pen_{i}_{t}", lowBound=0)
                    self.variables['z_p_demand'][i][t] = self.problem.add_variable(f"z_p_demand_{i}_{t}", cat='Binary')
                    # only the steps with a demand constrain it, and a variable no row uses comes back
                    # from the solver without a value, which problem.valid() counts as a miss
                    if bat.p_demand[t] > 0:
                        self.variables['z_s_max_reached'][i][t] = self.problem.add_variable(f"z_s_max_reached_{i}_{t}", cat='Binary')

        # penalty variable for staying above max SOC and below min SOC
        self.variables['s_max_pen'] = [[self.problem.add_variable(f"s_max_pen_{i}_{t}", lowBound=0)
                                        for t in self.time_steps] for i in range(len(self.batteries))]
        self.variables['s_min_pen'] = [[self.problem.add_variable(f"s_min_pen_{i}_{t}", lowBound=0)
                                        for t in self.time_steps] for i in range(len(self.batteries))]

        # Grid import/export variables [Wh]
        self.variables['n'] = [self.problem.add_variable(f"n_{t}", lowBound=0) for t in self.time_steps]
        self.variables['e'] = [self.problem.add_variable(f"e_{t}", lowBound=0) for t in self.time_steps]

        # penalty variables for exceeding grid power limits (W)
        # for grid import
        if self.grid.p_max_imp is not None:
            self.variables['e_imp_lim_exc'] = [self.problem.add_variable(f"p_imp_pen_{t}", lowBound=0) for t in self.time_steps]
            # binary variable to allow limit exceeding only if the regular import actually hits the limit
            # this is required to avoid that limit exceeds are shifted to other time steps
            self.variables['z_imp_lim'] = [self.problem.add_variable(f"z_imp_lim_{t}", cat='Binary') for t in self.time_steps]

        # for grid export
        if self.grid.p_max_exp is not None:
            self.variables['e_exp_lim_exc'] = [self.problem.add_variable(f"e_exp_lim_exc_{t}", lowBound=0) for t in self.time_steps]
            # binary variable to allow limit exceeding only if the regular export actually hits the limit
            self.variables['z_exp_lim'] = [self.problem.add_variable(f"z_exp_lim_{t}", cat='Binary') for t in self.time_steps]

        # for demand rate calculation, we need to track the actual maximum import power
        # within the time horizon (W)
        if self.is_grid_demand_rate_active:
            self.variables['p_max_imp_exc'] = self.problem.add_variable("p_max_imp_exc", lowBound=0)

        # highest grid power over the whole horizon (W) per side, used by the peak attenuation
        # strategies
        for side in self.peak_sides:
            self.variables[f'p_{side}_peak'] = self.problem.add_variable(f"p_{side}_peak", lowBound=0)

        self._setup_grid_direction()
        self._setup_grid_on_off()

        # Charge energy above c_max_imp that a grid charging battery takes from surplus [Wh]
        self.variables['c_sur'] = {}
        for i, bat in enumerate(self.batteries):
            if bat.charge_from_grid and (bat.c_max_grid < bat.c_max or bat.grid_on_off):
                # an on/off battery that is off takes up to c_max from surplus
                c_sur_max = bat.c_max if bat.grid_on_off else bat.c_max - bat.c_max_grid
                self.variables['c_sur'][i] = [
                    self.problem.add_variable(f"c_sur_{i}_{t}", lowBound=0,
                                              upBound=c_sur_max * self.time_series.dt[t] / 3600.)
                    for t in self.time_steps
                ]

        # Binary variable for charging activation
        self.variables['z_c'] = {}
        for i, bat in enumerate(self.batteries):
            if bat.c_min > 0:
                self.variables['z_c'][i] = [
                    self.problem.add_variable(f"z_c_{i}_{t}", cat='Binary')
                    for t in self.time_steps
                ]
            else:
                self.variables['z_c'][i] = None

        # Binary variable to lock charging against discharging. A battery that can do neither has
        # nothing to lock, and a gate left in no row comes back from the solver without a value
        self.variables['z_cd'] = {}
        for i, bat in enumerate(self.batteries):
            self.variables['z_cd'][i] = [
                self.problem.add_variable(f"z_cd_{i}_{t}", cat='Binary')
                for t in self.time_steps
            ] if bat.c_max > 0 or bat.d_max > 0 else [0] * self.T

        # worst case recourse cost of the forecast error, see _add_uncertainty_constraints
        if self._hedged():
            self.variables['u_imp'] = [self.problem.add_variable(f"u_imp_{t}", lowBound=0) for t in self.time_steps]
            self.variables['u_imp_sum'] = [self.problem.add_variable(f"u_imp_sum_{t}", lowBound=0) for t in self.time_steps]
            self.variables['u_chg'] = [self.problem.add_variable(f"u_chg_{t}", lowBound=0) for t in self.time_steps]
            self.variables['u_res'] = [self.problem.add_variable(f"u_res_{t}", lowBound=0) for t in self.time_steps]

    def _setup_solar(self):
        """Solar production after curtailment [Wh]. Without ft_min production is fixed at the forecast."""
        if self.time_series.ft_min is not None:
            self.variables['f'] = [self.problem.add_variable(f"f_{t}", lowBound=min(self.time_series.ft_min[t], self.time_series.ft[t]),
                                                             upBound=self.time_series.ft[t]) for t in self.time_steps]

    def _setup_grid_on_off(self):
        """Binaries of on/off grid charging: z_g is 1 while grid charging, z_full only in steps that end at s_max or the cap below it."""
        self.variables['z_g'] = {}
        self.variables['z_full'] = {}
        start = np.cumsum([0] + list(self.time_series.dt))
        steps = [t for t in self.time_steps if start[t] < GRID_ON_OFF_WINDOW]
        for i, bat in enumerate(self.batteries):
            if bat.grid_on_off:
                self.variables['z_g'][i] = {t: self.problem.add_variable(f"z_g_{i}_{t}", cat='Binary') for t in steps}
                self.variables['z_full'][i] = {t: self.problem.add_variable(f"z_full_{i}_{t}", cat='Binary') for t in steps}

    def _setup_grid_direction(self):
        """Keep import and export mutually exclusive and enforce battery grid permissions."""
        # Export and import have natural per-step caps. Export is limited by solar
        # plus discharge-to-grid capacity, import by demand plus grid-charge
        # capacity. These tighten the LP relaxation compared to
        # the global big-M without excluding any integer point. When a grid
        # limit is active, the opposite side's unbounded excess variable enters
        # the energy balance, so only then fall back to the global big-M.
        cap_d_exp = sum(b.d_max for b in self.batteries if b.discharge_to_grid)
        cap_c_imp = sum(b.c_max_grid for b in self.batteries if b.charge_from_grid)
        self._grid_caps = []
        self.variables['y'] = []
        for t in self.time_steps:
            dt = self.time_series.dt[t]
            dth = dt / 3600.
            m_exp = self.time_series.ft[t] + cap_d_exp * dth if self.grid.p_max_imp is None else self.M
            m_imp = self.time_series.gt[t] + cap_c_imp * dth if self.grid.p_max_exp is None else self.M
            self._grid_caps.append((m_exp, m_imp))

            # PuLP omits unused columns from the solver input but still validates their values.
            # Even with both grid caps zero, a battery restriction may still need the direction.
            used = (m_exp != 0 or m_imp != 0
                    or any(not b.charge_from_grid and b.c_max * dt / 3600. != 0 for b in self.batteries)
                    or any((b.c_max - b.c_max_grid) * dt / 3600. != 0 for b in self.batteries)
                    or any(not b.discharge_to_grid and b.d_max * dt / 3600. != 0 for b in self.batteries))
            self.variables['y'].append(self.problem.add_variable(f"y_{t}", cat='Binary') if used else 0)

    def _setup_target_function(self):
        """
        Gather all target function contributions and instantiate the objective
        """

        # Objective function (1): Maximize economic benefit
        objective = 0

        ############################################################################
        # actual cost & benefit elements

        # Grid import cost (negative because we want to minimize cost) [currency unit]
        for t in self.time_steps:
            # if a demand rate beyond p_max_imp is applied, both portions have to be considered
            # for energy cost. If only an import limit is given, there should never be power
            # import beyond p_max_imp, however, if the limit gets violated, we account for
            # the energy cost as well to stay consistent.
            if self.grid.p_max_imp is not None:
                objective -= (
                    # grid import up to the demand rate threshold
                    self.variables['n'][t]
                    # import beyond the threshold
                    + self.variables['e_imp_lim_exc'][t]
                ) * self.time_series.p_N[t]
            else:
                # standard case
                objective -= self.variables['n'][t] * self.time_series.p_N[t]

        # Grid export revenue [currency unit]
        for t in self.time_steps:
            objective += self.variables['e'][t] * self.time_series.p_E[t]

        # Final state of charge value [currency unit]
        for i, bat in enumerate(self.batteries):
            objective += self.variables['s'][i][-1] * bat.p_a

        # charge for import power demand rate. The demand rate is applied to the maximum
        # power draw beyond the threshold within the time horizon.
        if self.is_grid_demand_rate_active:
            objective += - self.grid.prc_p_exc_imp * self.variables['p_max_imp_exc']

        ############################################################################
        # Penalties for exceeding battery SOC limits at start
        for i, bat in enumerate(self.batteries):
            for t in self.time_steps:
                objective += - self.prc_soc_exc_pen * (self.variables['s_max_pen'][i][t] + self.variables['s_min_pen'][i][t])

        ############################################################################
        # Penalties for goals that cannot be met
        for i, bat in enumerate(self.batteries):
            # unmet battery charging goals
            if self.batteries[i].s_goal is not None:
                for t in self.time_steps:
                    if self.batteries[i].s_goal[t] > 0:
                        # negative target function contribution in a maximizing optimization
                        objective += - self.prc_e_goal_pen * self.variables['s_goal_pen'][i][t]
            # unmet charging demand due to battery reaching maximum SOC with incentive to do charging early
            if bat.p_demand is not None:
                for t in self.time_steps:
                    objective += - self.prc_p_goal_pen \
                        * self.variables['p_demand_pen'][i][t] \
                        * (1 + (self.T - t)/self.T)

        # penalties for grid power limits that cannot be met.
        for t in self.time_steps:

            # penalty for exceeding the given import limit
            if self.grid.p_max_imp is not None and not self.is_grid_demand_rate_active:
                # negative target function contribution in a maximizing optimization
                objective += - self.prc_e_grid_imp_pen * self.variables['e_imp_lim_exc'][t]

            # penalty for exceeding the grid export limit
            if self.grid.p_max_exp is not None:
                # negative target function contribution in a maximizing optimization
                # decrease penalty slightly over time to push limit exceeding to late times
                objective += - self.prc_e_grid_exp_pen * (1.0 - t * 1e-5) * self.variables['e_exp_lim_exc'][t]

        # cost of the budgeted forecast error, see _add_uncertainty_constraints: the extra import it
        # forces at the import price of the step it is drawn in, and the reserve it consumes at what
        # the plan values it. A negative price would reward drawing more, so it is floored at zero. A load
        # Wh refilled through the batteries costs the round trip.
        if self._hedged():
            # shortcut: a refill is priced at the best round trip, exact while the refilling batteries share their efficiencies
            round_trip = max((bat.eta_c * bat.eta_d for bat in self.batteries if bat.d_max > 0 and bat.charge_from_grid), default=1)
            for t in self.time_steps:
                price = max(self.time_series.p_N[t], 0) * (1 - HEDGE_TIE_DISCOUNT)
                objective -= self.variables['u_imp'][t] * price
                objective -= self.variables['u_chg'][t] * price / round_trip
            # stored Wh the plan keeps are credited at p_a, in load Wh at the discharge efficiency
            stored = max((bat.p_a / bat.eta_d for bat in self.batteries if bat.d_max > 0), default=0)
            reserve_price = max(np.max(self.time_series.p_E), stored, np.min(self.time_series.p_N), 0) * (1 - HEDGE_TIE_DISCOUNT)
            objective -= pulp.lpSum(self.variables['u_res']) * reserve_price

        # everything above is real money. It is kept separate from the preference terms below
        # because solve() optimizes the two in sequence, see _solve_preferences().
        self.cost_objective = objective

        #############################################################################
        # Secondary strategies to implement preferences without impact to actual cost
        preference = 0

        # prefer charging first, then grid export
        if self.strategy.charging_strategy == 'charge_before_export':
            for i, bat in enumerate(self.batteries):
                for t in self.time_steps:
                    preference += - self.variables['e'][t] * self.min_import_price * 2e-5 * (self.T - t)

        # level the grid profile to unload the public grid from peaks. attenuate_demand_peaks levels
        # grid import, attenuate_feedin_peaks levels grid export, attenuate_grid_peaks levels both.
        # the penalty sits on the horizon maximum instead of on charge power, so the optimizer
        # spreads charging at partial power over several time steps rather than running one step at
        # full power.
        # penalty_base is used instead of min_import_price because negative market prices would turn
        # this penalty into a reward for peaks.
        for side in self.peak_sides:
            preference += - self.variables[f'p_{side}_peak'] * self.prc_p_peak

        # prefer discharging batteries completely before importing from grid
        if self.strategy.discharging_strategy == 'discharge_before_import':
            for i, bat in enumerate(self.batteries):
                for t in self.time_steps:
                    preference += - self.variables['n'][t] * self.min_import_price * 5e-6 * (self.T - t)

        # curtailment is money neutral where export pays nothing, keep the solar then
        if 'f' in self.variables:
            preference += pulp.lpSum(self.variables['f']) * self.penalty_base * 1e-6

        # charging and discharging priorities
        for i, bat in enumerate(self.batteries):
            for t in self.time_steps:
                preference += self.variables['c'][i][t] * self.min_import_price * 5e-5 * (self.T - t) * bat.c_priority
                preference += self.variables['d'][i][t] * self.min_import_price * 5e-5 * (self.T - t) * bat.c_priority

        self.preference_objective = preference

        # the objective a single solve would work on. solve() replaces it per stage and puts it
        # back afterwards, so pulp.value(problem.objective) always reads the total worth of the
        # solution no matter how it was reached. The scale is derived from this combined objective
        # and reused by both stages, so the two stay comparable and the absolute gap keeps its
        # meaning across them.
        self.objective_scale = objective_scale(objective + preference)
        self.problem += (objective + preference) * self.objective_scale

    def _add_energy_balance_constraints(self):
        """
        Add constraints related to the energy balance to the model.
        """

        # Constraint (2): Power balance for each time step:
        # - solar yield
        # - household consumption
        # - net charge and discharge of each battery
        # - grid import
        # - grid export
        for t in self.time_steps:
            # battery charge + discharge balance
            battery_net_discharge = 0
            for i, bat in enumerate(self.batteries):
                battery_net_discharge += (- self.variables['c'][i][t]
                                          + self.variables['d'][i][t])

            # grid import: if there is an import power limit, the power exceeding the limit
            # is going to the penalty variable. If a demand rate is active, it is applied
            # to power drawn beyond the p_max_imp threshold.
            e_grid_imp = self.variables['n'][t]
            if self.grid.p_max_imp is not None:
                if self.is_grid_demand_rate_active:
                    # demand rate calculation
                    e_grid_imp = self.variables['n'][t]+self.variables['e_imp_lim_exc'][t]
                else:
                    # grid import power limit
                    e_grid_imp = self.variables['n'][t]+self.variables['e_imp_lim_exc'][t]

            # grid export: if there is a limit, the power exceeding the limit
            # is going to the penalty variable
            e_grid_exp = self.variables['e'][t]
            if self.grid.p_max_exp is not None:
                e_grid_exp = self.variables['e'][t]+self.variables['e_exp_lim_exc'][t]

            self.problem += (battery_net_discharge
                             + self.solar(t)
                             + e_grid_imp
                             == e_grid_exp
                             + self.time_series.gt[t])

        # Constraints (4)-(5): Grid flow direction. The limit excess
        # variables follow the same direction, otherwise they let the solver
        # import while y claims export (or the reverse) and bypass every
        # constraint keyed on y.
        for t, (m_exp, m_imp) in enumerate(self._grid_caps):
            # Export constraint
            self.problem += self.variables['e'][t] <= m_exp * self.variables['y'][t]
            # Import constraint
            self.problem += self.variables['n'][t] <= m_imp * (1 - self.variables['y'][t])
            if self.grid.p_max_exp is not None:
                self.problem += self.variables['e_exp_lim_exc'][t] <= self.M * self.variables['y'][t]
            if self.grid.p_max_imp is not None:
                self.problem += self.variables['e_imp_lim_exc'][t] <= self.M * (1 - self.variables['y'][t])

        # limit regular grid import power
        if self.grid.p_max_imp is not None:
            if self.is_grid_demand_rate_active:
                # limit the demand rate free portion of the power
                for t in self.time_steps:
                    self.problem += self.variables['n'][t] <= self.grid.p_max_imp * self.time_series.dt[t] / 3600
                    self.problem += (self.grid.p_max_imp * self.time_series.dt[t] / 3600 - self.variables['n'][t]
                                     <= self.grid.p_max_imp * self.time_series.dt[t] / 3600
                                     * self.variables['z_imp_lim'][t])
                    self.problem += (self.variables['e_imp_lim_exc'][t]
                                     <= self.M * (1 - self.variables['z_imp_lim'][t]))
            else:
                # limit the actual import power
                for t in self.time_steps:
                    self.problem += self.variables['n'][t] <= self.grid.p_max_imp * self.time_series.dt[t] / 3600
                    self.problem += (self.grid.p_max_imp * self.time_series.dt[t] / 3600 - self.variables['n'][t]
                                     <= self.grid.p_max_imp * self.time_series.dt[t] / 3600
                                     * self.variables['z_imp_lim'][t])
                    self.problem += (self.variables['e_imp_lim_exc'][t]
                                     <= self.M * (1 - self.variables['z_imp_lim'][t]))

        # limit regular grid export power
        if self.grid.p_max_exp is not None:
            for t in self.time_steps:
                self.problem += self.variables['e'][t] <= self.grid.p_max_exp * self.time_series.dt[t] / 3600
                self.problem += (self.grid.p_max_exp * self.time_series.dt[t] / 3600 - self.variables['e'][t]
                                 <= self.grid.p_max_exp * self.time_series.dt[t] / 3600
                                 * self.variables['z_exp_lim'][t])
                self.problem += (self.variables['e_exp_lim_exc'][t]
                                 <= self.M * (1 - self.variables['z_exp_lim'][t]))

        # track the horizon maximum of the total grid power for every side the strategy levels. It
        # includes the portion beyond p_max_imp / p_max_exp, so it stays correct in demand rate mode
        # and when a limit is violated.
        #
        # Known blind spot: the maximum is a single value out of the horizon, so once it is pinned by
        # a load the schedule cannot touch, nothing orders the steps below it any more - a plateau, a
        # jagged profile and a single spike of the same energy all score alike. A step to step ramp
        # term used to order them, and test_peak_leveling pins what dropping it costs.
        for side in self.peak_sides:
            grid_var, lim_exc_var = PEAK_SIDE_VARIABLES[side]
            # total grid power of this side per time step (W)
            p_grid = []
            for t in self.time_steps:
                e_grid = self.variables[grid_var][t]
                if lim_exc_var in self.variables:
                    e_grid = e_grid + self.variables[lim_exc_var][t]
                p_grid.append(e_grid * 3600 / self.time_series.dt[t])

            for t in self.time_steps:
                self.problem += p_grid[t] <= self.variables[f'p_{side}_peak']

        # if demand rate is applied, the maximum grid import power value
        # of all time steps drives the demand rate charge
        if self.is_grid_demand_rate_active:
            for t in self.time_steps:
                self.problem += self.variables['e_imp_lim_exc'][t] \
                    <= self.variables['p_max_imp_exc'] * self.time_series.dt[t] / 3600

    def _c_max_grid_bound(self, i, t):
        """Charge energy bound of a grid charging battery: c_max_imp from the grid plus its surplus share"""
        c_sur = self.variables['c_sur'][i][t] if i in self.variables['c_sur'] else 0
        return self.batteries[i].c_max_grid * self.time_series.dt[t] / 3600. + c_sur

    def _add_battery_constraints(self):
        """
        Add constraints related to battery behavior to the model.
        """
        # c_max_imp caps the grid share of charging only. Importing steps share the surplus left
        # after the household load between the capped batteries, exporting steps charge up to c_max.
        if self.variables['c_sur']:
            for t in self.time_steps:
                self.problem += (pulp.lpSum(c_sur[t] for c_sur in self.variables['c_sur'].values())
                                 <= max(self.time_series.ft[t] - self.time_series.gt[t], 0)
                                 + sum(c_sur[t].upBound for c_sur in self.variables['c_sur'].values()) * self.variables['y'][t])

        # constraint for the max and min SOC. If the battery starts with an initial SOC
        # greater than the maximum SOC or lesser than min SOC, maximum discharging is forced until the max.
        # SOC is reached or max. charing will be forced until min SOC is reached.
        for i, bat in enumerate(self.batteries):
            for t in range(0, self.T):
                # a cap lowers s_max for its step. It shares the penalty, so it outranks goals and
                # grid limits like s_max does and a state already above it stays solvable
                self.problem += (self.variables['s_max_pen'][i][t] >= self.variables['s'][i][t] - bat.s_limit(t))
                self.problem += (self.variables['s_min_pen'][i][t] >= bat.s_min - self.variables['s'][i][t])

        # Constraint (3): Battery dynamics
        for i, bat in enumerate(self.batteries):
            # Initial state of charge
            if len(self.time_steps) > 0:
                self.problem += (self.variables['s'][i][0]
                                 == bat.s_initial
                                 + bat.eta_c * self.variables['c'][i][0]
                                 - (1 / bat.eta_d) * self.variables['d'][i][0])

            # State of charge evolution
            for t in range(1, self.T):
                self.problem += (self.variables['s'][i][t]
                                 == self.variables['s'][i][t - 1]
                                 + bat.eta_c * self.variables['c'][i][t]
                                 - (1 / bat.eta_d) * self.variables['d'][i][t])

            # Constraint (6): Battery SOC goal constraints (for t > 0)
            if bat.s_goal is not None:
                for t in range(1, self.T):
                    if bat.s_goal[t] > 0:
                        self.problem += (self.variables['s'][i][t]
                                         + self.variables['s_goal_pen'][i][t] >= bat.s_goal[t])

            # without discharge the room only shrinks, so a rest below c_min fills in one slot.
            # The charger stops once the battery is full, that slot may charge less than c_min.
            # A larger rest splits into slots of c_min to c_max each, so the constant bound suffices.
            can_discharge = bat.d_max > 0
            rest_to_fill = float('inf') if can_discharge else max(bat.s_max - bat.s_initial, 0.) / bat.eta_c

            # Constraint: Minimum battery charge demand (for t > 0)
            if bat.p_demand is not None:
                for t in self.time_steps:
                    if bat.p_demand[t] > 0:
                        # clip requested charging power to max charging power if needed
                        # a battery with c_max_imp is asked for its grid share plus the surplus of the step
                        c_max = bat.c_max * self.time_series.dt[t] / 3600.
                        if i in self.variables['c_sur']:
                            c_max = min(c_max, bat.c_max_grid * self.time_series.dt[t] / 3600.
                                        + max(self.time_series.ft[t] - self.time_series.gt[t], 0))
                        p_demand = min(c_max, bat.p_demand[t])

                        # introduce z_p_demand to become only 1 if s_max is almost reached and the
                        # charging with c_min would stop before the end of the time slot
                        # s is bounded below by 0, so s_max is the largest the left side can get
                        self.problem += ((bat.s_max - self.variables['s'][i][t])
                                         <= (1 - self.variables['z_p_demand'][i][t]) * bat.s_max
                                         + bat.c_min * self.time_series.dt[t] / 3600.)

                        # introduce z_s_max_reached to become only 1 if s_max is fully reached
                        self.problem += ((bat.s_max - self.variables['s'][i][t])
                                         <= (1 - self.variables['z_s_max_reached'][i][t]) * bat.s_max)

                        # set a "soft" constraint to reach the requested charging rate if possible.
                        # deactivate it if s_max is already reached
                        self.problem += (self.variables['c'][i][t] + self.variables['p_demand_pen'][i][t]
                                         >= (1 - self.variables['z_s_max_reached'][i][t]) * p_demand)
                    else:
                        # if there is no p_demand set, make sure z_p_demand is 0 to keep the below c_min constraint effective
                        self.problem += (self.variables['z_p_demand'][i][t] <= 0)

                    if bat.c_min > 0:
                        # set constraints to exclude charging between 0 and c_min if z_p_demand is not 1.
                        c_lower = min(bat.c_min * self.time_series.dt[t] / 3600., rest_to_fill)
                        self.problem += (self.variables['c'][i][t] + c_lower * self.variables['z_p_demand'][i][t]
                                         >= c_lower * self.variables['z_c'][i][t])
                        self.problem += (self.variables['c'][i][t] <= bat.c_max * self.time_series.dt[t] / 3600.
                                         * self.variables['z_c'][i][t])

            # Constraint (7): Minimum charge power limits if there is no charge demand
            elif bat.c_min > 0:
                for t in self.time_steps:
                    # Lower bound: either 0 or at least c_min
                    c_lower = min(bat.c_min * self.time_series.dt[t] / 3600., rest_to_fill)
                    self.problem += (self.variables['c'][i][t] >= c_lower * self.variables['z_c'][i][t])
                    self.problem += (self.variables['c'][i][t] <= bat.c_max * self.time_series.dt[t] / 3600.
                                     * self.variables['z_c'][i][t])

            # control battery charging from grid
            if not bat.charge_from_grid:
                for t in self.time_steps:
                    self.problem += (self.variables['c'][i][t] <= bat.c_max * self.time_series.dt[t] / 3600.
                                     * self.variables['y'][t])
            elif i in self.variables['c_sur']:
                for t in self.time_steps:
                    self.problem += self.variables['c'][i][t] <= self._c_max_grid_bound(i, t)
                    if t in self.variables['z_g'].get(i, {}):
                        c_grid = bat.c_max_grid * self.time_series.dt[t] / 3600.
                        z_g, z_full = self.variables['z_g'][i][t], self.variables['z_full'][i][t]
                        # off: surplus only. on: full grid charge power, less only if the battery fills up to its cap
                        self.problem += self.variables['c'][i][t] <= c_grid * z_g + self.variables['c_sur'][i][t]
                        self.problem += self.variables['c'][i][t] >= c_grid * (z_g - z_full)
                        self.problem += bat.s_limit(t) - self.variables['s'][i][t] <= (1 - z_full) * bat.s_limit(t)
                    # the surplus share is charged, otherwise it inflates the reserve refill headroom
                    self.problem += self.variables['c_sur'][i][t] <= self.variables['c'][i][t]

            # control battery discharging to grid
            if not bat.discharge_to_grid:
                for t in self.time_steps:
                    self.problem += (self.variables['d'][i][t] <= bat.d_max * self.time_series.dt[t] / 3600.
                                     * (1 - self.variables['y'][t]))

            # lock charging against discharging
            for t in self.time_steps:
                # Discharge constraint
                self.problem += (self.variables['d'][i][t] <= bat.d_max * self.time_series.dt[t] / 3600.
                                 * self.variables['z_cd'][i][t])
                # Charge constraint
                self.problem += (self.variables['c'][i][t] <= bat.c_max * self.time_series.dt[t] / 3600.
                                 * (1 - self.variables['z_cd'][i][t]))

    def _add_circuit_constraints(self):
        """Limit the charge power sum of the batteries sharing a circuit. Discharging is not counted."""
        for circuit in self.circuits:
            for t in self.time_steps:
                self.problem += (pulp.lpSum(self.variables['c'][i][t] for i in circuit.batteries)
                                 <= circuit.p_max * self.time_series.dt[t] / 3600.)

    def _hedged(self) -> bool:
        """Whether the model carries the hedge: a budget, and a step whose forecast can deviate."""
        return self.uncertainty.active() and any(self._deviation(t) > 0 for t in self.time_steps)

    def _deviation(self, t: int) -> float:
        """Adverse forecast deviation of step t in Wh, less solar and more demand at once, beyond what the step spills anyway.

        Surplus above what all batteries can take in the step is exported or curtailed whatever the
        schedule, so a shortfall up to it only reduces that and never reaches the batteries.
        """
        ts = self.time_series
        deviation = self.uncertainty.ft_dev * ts.ft[t] + self.uncertainty.gt_dev * ts.gt[t]
        spill = ts.ft[t] - ts.gt[t] - sum(bat.c_max for bat in self.batteries) * ts.dt[t] / 3600.
        return max(deviation - max(spill, 0), 0)

    def _worst_deviation(self) -> np.ndarray:
        """Budgeted worst case deviation per step: the largest `budget` deviations of the day up to it, Wh."""
        # a fractional budget counts its last step in part, as in Bertsimas and Sim
        budget = min(self.uncertainty.budget, self.T)
        size, part = ceil(budget), budget - floor(budget)
        end = np.cumsum(self.time_series.dt)
        deviation = [self._deviation(t) for t in self.time_steps]
        worst = np.zeros(self.T)
        for t in self.time_steps:
            first = int(np.searchsorted(end, end[t] - HEDGE_WINDOW, side='right'))
            largest = heapq.nlargest(size, deviation[first:t + 1])
            worst[t] = sum(largest) - ((1 - part) * largest[-1] if part and len(largest) == size else 0)
        return worst

    def _add_uncertainty_constraints(self):
        """
        Hedge the schedule against forecast errors with an uncertainty budget (Bertsimas and Sim).

        Every step may deliver ft_dev less solar and gt_dev more demand than forecast, but no more
        than `budget` steps do so within a day. The deviation is taken from the forecast alone, so
        the worst case up to each step, the sum of the day's largest deviations within the budget,
        is known before the solve and needs no dual: three variables and a handful of rows per step.

        A shortfall up to step t drains the batteries below the plan. The reserve they hold above
        s_min at t, in load Wh, covers it, and what is left has been imported by then: u_imp_sum
        is the worst case import up to t, u_imp what step t adds at its own import price. Every
        step is priced, so a step no reserve can cover does not leave the others free to drain.

        Extra import is bounded by what the schedule discharges at that step plus the worst case
        arriving in it: it replaces a discharge the shortfall has made impossible, or covers the
        shortfall as it arrives, and cannot be booked ahead at a cheaper price.

        What a cheap step can do is refill: u_chg is the deficit the replan charges back from the
        grid with the charge power the schedule leaves unused, at the round trip. Without it the
        schedule discharges into a cheap step only to book the import there, and charges it back.

        The worst case looks back one day, see HEDGE_WINDOW, so it also falls, and u_imp_sum with
        it: what was booked against deviations that have left the window is released.

        The reserve the worst case consumes instead, u_res, is priced at what the plan values that
        energy at: the export price or the value of stored energy, p_a, whichever is higher, and no less
        than the cheapest import, so on a flat tariff it ties with importing and the preferences decide. Free,
        the hedge would buy a reserve from the grid on a flat tariff, where a shortfall costs the
        same whenever it is imported. Below p_a, it would stop a discharge to keep a reserve whose
        use costs the plan the credit it took for holding it. Every step prices what it adds, so a
        large reserve later in the horizon does not make an earlier one free.

        Export the schedule only chooses is not known before the solve, so a deviation it would
        absorb still counts.
        """
        if not self._hedged():
            return

        reserve_batteries = [i for i, bat in enumerate(self.batteries) if bat.d_max > 0]
        worst = self._worst_deviation()

        for t in self.time_steps:
            running = self.variables['u_imp_sum'][t]
            u_imp, u_chg = self.variables['u_imp'][t], self.variables['u_chg'][t]
            self.problem += running <= (self.variables['u_imp_sum'][t - 1] if t > 0 else 0) + u_imp + u_chg
            # extra import replaces a discharge the shortfall made impossible or covers the shortfall
            # as it arrives, it cannot be booked ahead at a cheaper step
            discharge = pulp.lpSum(self.variables['d'][i][t] for i in reserve_batteries)
            self.problem += u_imp <= discharge + max(worst[t] - (worst[t - 1] if t > 0 else 0), 0)
            # shortcut: the refill ignores a grid import limit, as u_imp does. Cap both by the import
            # headroom once a limited request shows a reserve the limit cannot deliver
            self.problem += u_chg <= pulp.lpSum(
                self.batteries[i].eta_c * self.batteries[i].eta_d * (self._c_max_grid_bound(i, t) - self.variables['c'][i][t])
                for i in reserve_batteries if self.batteries[i].charge_from_grid)
            # the surplus share of an on/off battery reaches c_max, the refill must not exceed it
            if any(self.batteries[i].grid_on_off for i in reserve_batteries):
                self.problem += u_chg <= pulp.lpSum(
                    self.batteries[i].eta_c * self.batteries[i].eta_d
                    * (self.batteries[i].c_max * self.time_series.dt[t] / 3600. - self.variables['c'][i][t])
                    for i in reserve_batteries if self.batteries[i].charge_from_grid)
            # stored Wh reach the load at the discharge efficiency
            reserve = pulp.lpSum(self.batteries[i].eta_d * (self.variables['s'][i][t] - self.batteries[i].s_min
                                                            + self.variables['s_min_pen'][i][t]) for i in reserve_batteries)
            self.problem += running >= worst[t] - reserve
            self.problem += running <= worst[t]
            # the reserve the worst case consumes instead of importing, what step t adds to it
            used_before = (worst[t - 1] - self.variables['u_imp_sum'][t - 1]) if t > 0 else 0
            self.problem += self.variables['u_res'][t] >= (worst[t] - running) - used_before

    def _stage_solver(self) -> str:
        """The solver of the stage being timed: hybrid proves the joint probe on CBC and runs the rest on HiGHS.

        Of 54 captured requests CBC proves joint in 1 to 5 s, HiGHS needs 2.5 to 5 times longer on 8 and
        overruns the 2 s probe into a 6 to 8 s split: production p99 went from 6.4 to 8.5 s on HiGHS alone.
        On the split stages HiGHS is the better solver, 11 CBC Not Solved on the slow captures become 9
        Optimal and 2 Feasible, so each stage gets the solver that wins it. Nothing is handed between
        the stages but variable values, so switching loses no warm start. The CBC probe is left to its
        -sec: it ran past the 2 s on 55 % of the split requests, by up to 1.9 s, max 3.9 s, not the 5 to
        13 times of the continuity candidate (#194).
        """
        if self.settings.solver == 'hybrid':
            return 'cbc' if self._stage == 'probe' else 'highs'
        return self.settings.solver

    def _solver(self, tmpdir, **options):
        """The solver of the current stage with the shared settings. CBC writes its scratch files to tmpdir."""
        if self._stage_solver() == 'highs':
            # HiGHS reports its bound in the stats, no log to parse, see _stage_gap
            options.pop('logPath', None)
            # HiGHS also stops at a relative gap of 1e-4 by default, CBC only on the absolute one
            options.setdefault('gapRel', 0)
            # trees here are a handful of nodes, so node cuts and the feasibility jump cost more than they
            # win: 60 captured requests solve 5 to 6 percent faster without them, optima unchanged, see #320
            options.setdefault('mip_allow_cut_separation_at_nodes', False)
            options.setdefault('mip_heuristic_run_feasibility_jump', False)
            if self._cutoff is not None:
                types = highspy.cb.HighsCallbackType
                options.update(callbackTuple=(self._interrupt, None),
                               callbacksToActivate=[types.kCallbackMipInterrupt, types.kCallbackSimplexInterrupt,
                                                    types.kCallbackIpmInterrupt])
            return pulp.HiGHS(msg=False, threads=self.settings.num_threads, **options)

        # pulp resolves the binary unless one is configured: a cbc on PATH, the 2.10 release build
        # the image installs. The cbcbox wheel of the pulp cbc extra is deliberately not used, its
        # devel build solves the captured requests 1.5 to 3 times slower.
        solver = pulp.COIN_CMD(path=self.settings.cbc_path, msg=0, threads=self.settings.num_threads, **options)
        solver.tmpDir = tmpdir
        if options.get('warmStart') and not cbc_takes_mip_start(solver.path):
            del solver.optionsDict['warmStart']
        return solver

    def _solve(self, solver) -> pulp.LpSolveStats:
        """Solve the problem, a HiGHS run that returns an incomplete solution counting as none.

        pulp's HiGHS interface indexes the row solution by constraint id without checking its length,
        and raises IndexError when HiGHS hands back fewer rows than the model has. In production this
        turned up to 0.06 % of the requests into a 500, in the cost stage.
        """
        try:
            return self.problem.solve(solver)
        except IndexError as err:
            print(f"{solver.name} returned an incomplete solution, treating it as none: {err!r}")
            return pulp.LpSolveStats(solver=solver.name)

    def _interrupt(self, callback_type, message, data_out, data_in, user_data):
        """HiGHS interrupt callback: stop the solve once the _hard_limit deadline has passed.

        HiGHS returns its incumbent with status Interrupted, has_solution saying whether it had one.
        """
        deadline, interrupted = self._cutoff
        if time.monotonic() >= deadline:
            data_in.user_interrupt = True
            interrupted.set()

    @contextmanager
    def _hard_limit(self, seconds: float):
        """Interrupt the enclosed HiGHS solve once it is still running after `seconds`, by wall clock.

        Yields an event that is set if it was interrupted. HiGHS keeps its incumbent. CBC runs as a
        separate process PuLP waits on without a timeout, so it is left to its own -sec limit.
        """
        cut = threading.Event()
        if self._stage_solver() != 'highs':
            yield cut
            return
        self._cutoff = (time.monotonic() + seconds, cut)
        try:
            yield cut
        finally:
            self._cutoff = None

    @staticmethod
    def _stage_gap(stats, scale) -> float | None:
        """Distance between the cost stage's schedule and the solver's bound, in currency.

        HiGHS reports its bound natively, CBC's is parsed from the log pulp is handed as logPath.
        A proven solve has nothing left open, the way CBC's log prints no bound for one.
        """
        if not stats.has_solution:
            return None
        if stats.status in PROVEN:
            return 0.
        if stats.best_bound is None:
            return None
        return abs(stats.best_bound - stats.objective) / scale

    @contextmanager
    def _timed(self, stage):
        """Add the wall clock of the enclosed block to stage_seconds.

        Accumulating rather than assigning, because the tie break is two solves under one name. The
        stage stays set after the block, _stage_gap reads the cost stage's solver once it has ended.
        """
        self._stage = stage
        started = time.monotonic()
        try:
            yield
        finally:
            self.stage_seconds[stage] = round(
                self.stage_seconds.get(stage, 0.) + time.monotonic() - started, 4)

    def _pin_integers(self):
        """Freeze every integer variable on the value it currently holds, undo data returned.

        Lets the tie break ask a much cheaper question than the model it was handed: keep the
        on/off pattern the cost stage settled on and move only the continuous variables. That is
        a linear program once presolve has fixed them, and it is the only form of this stage that
        reliably fits the clock. Bounds only: a variable's category is fixed at creation.
        """
        pinned = []
        for var in self.problem.variables():
            if var.cat == pulp.LpInteger and var.varValue is not None:
                pinned.append((var, var.lowBound, var.upBound))
                var.lowBound = var.upBound = round(var.varValue)
        return pinned

    @staticmethod
    def _unpin_integers(pinned):
        """Put back what _pin_integers changed, whatever the solve in between did."""
        for var, low, up in pinned:
            var.lowBound, var.upBound = low, up

    def _solve_preferences(self, tmpdir, deadline) -> None:
        """
        Second stage: maximize the preferences over the schedules the first stage left equally
        priced. The first stage solution stays as it is if this cannot improve on it.

        Two solves, cheapest first. The LP pins the binaries the cost stage chose and moves only
        the continuous variables, which costs milliseconds and therefore always runs. The MILP then
        gets to beat that on the reserved slice. Whichever is ahead is what the caller gets, so a
        request too big to decide the tie properly still gets the part of it that comes for free.
        Measured on a 245 step levelling request: the cost stage alone leaves 1417 W import and
        3609 W export, the LP reaches 1286 W and 1606 W, the MILP 200 W and 1606 W.
        """

        # no preference terms means no strategy is configured, so there is nothing to decide and
        # the first stage solution is already the answer
        if not any(coefficients_of(self.preference_objective)):
            self.preference_stage = 'none'
            return

        # what the first stage found, to fall back to and to bound the money by. Every solve below
        # that is kept replaces it, so this always holds the best schedule seen so far, with the
        # stats of the solve that produced it.
        best = {var: var.varValue for var in self.problem.variables()}
        best_stats = self.stats
        cost = pulp.value(self.cost_objective)
        undecided = pulp.value(self.preference_objective)

        # the preferences may spend preference_budget of real money and no more, plus the slack
        # the solver needs to consider its own first stage solution feasible. Stated in currency
        # rather than scaled: the row then carries the raw price coefficients instead of prices
        # lifted by a million. A row cannot change once it is in the model, so the slack sits on
        # it as a bounded variable and widening it is a bound change; solve() rebuilds the model
        # before it runs a second time.
        slack = COST_BOUND_SLACK
        budget = self.settings.preference_budget + slack
        slack_var = self.problem.add_variable(COST_SLACK, lowBound=0, upBound=slack)
        self.problem += (self.cost_objective + slack_var >= cost - self.settings.preference_budget, COST_BOUND)

        # scaled in its own right: the preference terms are orders below the cost terms the factor
        # in _setup_target_function was derived from, so reusing that one would hand the solver an
        # objective sitting at the bottom of its tolerance band
        self.problem.setObjective(self.preference_objective * objective_scale(self.preference_objective))

        def keep(stats):
            """Adopt what the solver just returned, if it improves without spending money.

            Read off the variables rather than the status, so a solver that reports the wrong one
            can neither spend money nor hand back a schedule the model does not allow. A solve that
            ran out of clock before finding an integer solution comes back without a solution and
            has_solution refuses it; _is_feasible refuses whatever else came back off the model
            (#159).
            """
            nonlocal undecided, best_stats
            if not (stats.has_solution
                    and self._is_feasible()
                    and pulp.value(self.preference_objective) > undecided
                    and pulp.value(self.cost_objective) >= cost - budget - COST_BOUND_TOLERANCE):
                return False
            best.update({var: var.varValue for var in self.problem.variables()})
            best_stats = stats
            undecided = pulp.value(self.preference_objective)
            return True

        stages = []

        # the floor. Same binaries, continuous variables free, so it runs regardless of what the
        # clock says and the strategies get something even when the search below never starts.
        pinned = self._pin_integers()
        try:
            with self._timed('tie_break'):
                stats = self._solve(self._solver(tmpdir, timeLimit=LP_PREFERENCE_TIME_LIMIT))
                # CBC declares this LP infeasible on ~6% of production splits, over a bound the
                # incumbent it just returned satisfies, see COST_BOUND_SLACK_CEILING. Walk the
                # slack up until CBC can hold the row; keep() follows via budget.
                while (stats.status == pulp.LpSolveStatus.Infeasible
                       and slack < COST_BOUND_SLACK_CEILING):
                    slack *= 10
                    budget = self.settings.preference_budget + slack
                    slack_var.upBound = slack
                    stats = self._solve(self._solver(tmpdir, timeLimit=LP_PREFERENCE_TIME_LIMIT))
            label = 'LP' if slack == COST_BOUND_SLACK else f'LP (slack {slack:g})'
            stages.append(label + ' ' + stats.status_str + ('' if keep(stats) else ' unused'))
        finally:
            self._unpin_integers(pinned)

        # the tie break proper, on the slice _probe_then_split held back for it. Deciding the tie
        # to proven optimality is its own hard problem, as expensive as the cost optimum on the
        # very requests this is meant to help. What it does not finish is still an improvement.
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            stages.append('no time')
        else:
            if remaining is not None:
                remaining = min(remaining, self._clock(MILP_PREFERENCE_TIME_SHARE))
            # the best schedule so far is a feasible start for the MILP, handed on as a MIP start
            for var, value in best.items():
                var.varValue = value
            with self._timed('tie_break'):
                stats = self._solve(self._solver(tmpdir, timeLimit=remaining, warmStart=True))
            stages.append('MILP ' + stats.status_str + ('' if keep(stats) else ' unused'))

        self.preference_stage = ', '.join(stages)
        if all(stage.endswith('unused') or stage == 'no time' for stage in stages):
            self.preference_stage += ', kept the first stage'
        for var, value in best.items():
            var.varValue = value
        self.stats = best_stats

    def _solve_continuity(self, tmpdir: str, deadline: float | None) -> None:
        """Prefer fewer charge starts without trading away economics or existing preferences.

        A device reported as charging enters the horizon switched on, so keeping it on is free and
        interrupting it costs a start.

        Leaves continuity_stage behind, the way the tie break leaves preference_stage: what the
        stage did, or why it did nothing, one string per solve for the request log.
        """
        if (self.stats is None or not self.stats.has_solution
                or not _complete_solution(self.problem) or not self._is_integral()):
            return

        eligible = [i for i, active in self.variables['z_c'].items() if active is not None]

        def count_starts() -> list[int]:
            counts = []
            for i in eligible:
                active = np.array([pulp.value(v) for v in self.variables['c'][i]]) > CONTINUITY_TOLERANCE
                counts.append(int(np.count_nonzero(active & ~np.r_[self.batteries[i].c_active, active[:-1]])))
            return counts

        before = count_starts()
        # a device that is charging already can reach zero starts, one that is idle needs one
        if all(count <= 1 - self.batteries[i].c_active for i, count in zip(eligible, before)):
            return
        remaining = self._continuity_clock(deadline)
        if remaining is None:
            return

        solution = {var: var.varValue for var in self.problem.variables()}
        cost = pulp.value(self.cost_objective)
        # Normalize tiny preference coefficients so CBC's row tolerance cannot erase their bound.
        # No terms means no strategy, and then there is no preference to hold.
        preference_coefficients = coefficients_of(self.preference_objective)
        scale = 1 / max((abs(value) for value in preference_coefficients if value), default=1)
        preferred = pulp.value(self.preference_objective) * scale if preference_coefficients else None

        peak_values = {side: pulp.value(self.variables[f'p_{side}_peak']) for side in self.peak_sides}
        candidate, mirror = self._continuity_candidate(eligible, cost, preferred, scale, peak_values)

        improved = False
        try:
            if deadline is not None:
                remaining = min(remaining, deadline - time.monotonic())
                if remaining <= 0:
                    self.continuity_stage = 'no time'
                    return
            # the schedule in the variables is a feasible start; a start variable at 1 holds its row
            by_name = {var.name: value for var, value in solution.items()}
            for var in candidate.variables():
                var.varValue = by_name.get(var.name, 1.)
            with self._timed('continuity'), self._hard_limit(remaining + CUTOFF_MARGIN):
                stats = candidate.solve(self._solver(tmpdir, timeLimit=remaining, warmStart=True))
            self.continuity_stage = 'MILP ' + stats.status_str + ' unused'
            if not stats.has_solution or not _complete_solution(candidate):
                return
            # the copy solved, the model answers: take the candidate's schedule over by name
            for var in self.problem.variables():
                var.varValue = mirror[var.name].varValue
            # CBC can report Optimal with a schedule that breaks the rows (#159); the final check
            # would then drop the whole schedule, so keep the incumbent instead
            if not self._is_integral() or not self._is_feasible():
                if self._is_integral():
                    self.continuity_stage = 'MILP ' + stats.status_str + ' off rows'
                return
            after = count_starts()
            improved = (pulp.value(self.cost_objective) >= cost - 2 * CONTINUITY_TOLERANCE
                        and (preferred is None
                             or pulp.value(self.preference_objective) * scale >= preferred - 2 * CONTINUITY_TOLERANCE)
                        and all(pulp.value(self.variables[f'p_{side}_peak']) <= peak_values[side] + 2 * CONTINUITY_TOLERANCE
                                for side in self.peak_sides)
                        and sum(after) < sum(before))
            if improved:
                self.continuity_stage = f'improved {sum(before)} to {sum(after)}'
        except pulp.PulpSolverError:
            self.continuity_stage = 'solver error'
        finally:
            if not improved:
                for var, value in solution.items():
                    var.varValue = value

    def _continuity_candidate(self, eligible, cost, preferred, scale, peak_values):
        """The model plus a start per step, bounded by what the schedule in the variables reached.

        A copy is a model of its own, so every row added here is written over the copy's
        variables, found by name, and the reusable model keeps its constraints. Returns the copy
        and that name map.
        """
        candidate = self.problem.copy()
        mirror = candidate.variablesDict()

        def mirrored(expression):
            if isinstance(expression, pulp.LpVariable):
                return pulp.LpAffineExpression.from_variable(mirror[expression.name])
            return pulp.LpAffineExpression.from_list(
                [(mirror[var.name], coefficient) for var, coefficient in expression.items()],
                constant=expression.constant)

        candidate += mirrored(self.cost_objective) >= cost - CONTINUITY_TOLERANCE
        if preferred is not None:
            candidate += mirrored(self.preference_objective) * scale >= preferred - CONTINUITY_TOLERANCE
        for side, peak in peak_values.items():
            candidate += mirror[self.variables[f'p_{side}_peak'].name] <= peak + CONTINUITY_TOLERANCE
        starts = []
        for i in eligible:
            active = [mirror[var.name] for var in self.variables['z_c'][i]]
            for t in self.time_steps:
                start = candidate.add_variable(f'charge_start_{i}_{t}', lowBound=0, upBound=1)
                candidate += start >= active[t] - (active[t - 1] if t else int(self.batteries[i].c_active))
                starts.append(start)
        candidate.setObjective(-pulp.lpSum(starts))
        return candidate, mirror

    def _continuity_clock(self, deadline: float | None) -> float | None:
        """Seconds the continuity candidate may spend, or None with continuity_stage saying why not.

        The candidate is this model plus a start per step, under a bound on the cost it just
        optimized, so it is the harder problem: it does not finish inside the cap where the
        incumbent took longer than that. Measured over five days of production, 14 % of joint
        solves ran this stage and half of those sat on the cap with nothing to show (#146). The
        incumbent's own clock says which ones they are before the cap is spent: the probe on the
        joint path, the cost stage on the split path. Not the probe there: it spent its clock on
        the joint objective and failed, and alone it is PROBE_SHARE of the time limit, so counting
        it skipped the stage on every split request (#170).
        """
        spent = self.stage_seconds.get('cost', self.stage_seconds.get('probe', 0.))
        gate = self._clock(CONTINUITY_TIME_SHARE)
        if spent > gate:
            self.continuity_stage = f'skipped, solve took {spent:.1f} s'
            return None
        cap = gate if self.solve_path == 'joint' else self._clock(CONTINUITY_SPLIT_TIME_SHARE)
        remaining = cap if deadline is None else min(cap, deadline - time.monotonic())
        if remaining <= 0:
            self.continuity_stage = 'no time'
            return None
        return remaining

    def _clock(self, share: float) -> float:
        """Seconds a stage gets as its share of the time limit, see REFERENCE_TIME_LIMIT."""
        limit = REFERENCE_TIME_LIMIT if self.settings.time_limit is None else self.settings.time_limit
        return share * limit

    def _gap_abs(self) -> float | None:
        """Absolute MIP gap for this request in currency units: gap_abs, raised to gap_share of the
        goal energy its batteries still need, valued at the mean import price.

        A fixed cent sits below the slack the c_min gate leaves in the LP relaxation whenever a
        vehicle's minimum power is a sizeable share of a slot. The relaxation charges below c_min
        on a fractional z, the integer schedule cannot, and CBC has to enumerate to prove the
        difference: 9 ct and no proof in 110 minutes on the request of #186, where 2.5 ct proves
        the same schedule in 1.5 s. Scaled with what the request moves, the gap clears that slack
        on the goal requests and stays at the cent on everything else.
        """
        gap = self.settings.gap_abs
        if gap is None or not self.settings.gap_share:
            return gap
        need = sum(max(max(bat.s_goal) - bat.s_initial, 0.) / bat.eta_c for bat in self.batteries if bat.s_goal)
        return max(gap, self.settings.gap_share * need * float(np.mean(self.time_series.p_N)))

    def _probe_then_split(self, tmpdir, deadline) -> None:
        """
        Solve the whole objective if it can be proved quickly, otherwise fall back to the split.

        Splitting the solve only pays on a degenerate plateau, and a request that proves the joint
        objective never had one: it decided its own tie, in one solve, within the absolute gap and
        with no preference budget to give anything away. That is a better answer than the split
        can produce, and most requests reach it, so the split is reserved for the ones that would
        otherwise run into the time limit.
        """
        probe = self.settings.probe_seconds
        if probe is None and self.settings.time_limit is not None:
            probe = self.settings.time_limit * PROBE_SHARE
        # the gap is in currency units and carries the model's own scale factor, otherwise a cent
        # would reach the solver in whatever unit the scaling happened to land on
        gap_abs = self._gap_abs()
        scale = self.objective_scale
        scaled_gap = None if gap_abs is None else gap_abs * scale
        probe_failed = False
        if probe != 0:
            try:
                with self._timed('probe'):
                    self.stats = self._solve(self._solver(tmpdir, timeLimit=probe, gapAbs=scaled_gap))
            except pulp.PulpSolverError as err:
                # the probe is a shortcut, not the answer. A solver that fails on it (a non-zero
                # exit once the clock stopped it has been reported) must not take the request down
                # with it: the split still has the rest of the clock.
                print(f"probe failed, leaving the answer to the split: {err}")
                probe_failed = True
                probe = 0

        # CBC's root cuts have proven feasible models infeasible, so its verdict only stands where the
        # split has no other solver to ask. HiGHS confirms a real one in 0.01 s.
        infeasible = (self.stats if probe != 0 and self.stats.status == pulp.LpSolveStatus.Infeasible
                      and not self.stats.has_solution else None)
        if infeasible and self.settings.solver != 'hybrid':
            self.solve_path = 'joint'
            self.preference_stage = 'not needed'
            return

        # a run stopped by the clock reports TimeLimit and carries whatever it found in has_solution.
        # Proven is what the probe is asking.
        if probe != 0 and self.stats.status in PROVEN and self._is_feasible():
            self.solve_path = 'joint'
            self.cost_stage_value = pulp.value(self.cost_objective)
            self.preference_stage = 'not needed'
            return

        # one of the hard ones. Money first with the absolute gap, which is what stops the plateau
        # walk, then the tie break over the schedules money left equal.
        self.solve_path = 'split, probe failed' if probe_failed else 'split'
        # whatever the probe reached is a feasible schedule. Keep it: the split now has less clock
        # than it would have had alone, and on the hardest captured request that was the difference
        # between a schedule and no answer at all.
        fallback = ((self.stats, {var: var.varValue for var in self.problem.variables()})
                    if probe != 0 and self.stats.has_solution and self._is_feasible() else None)

        self.problem.setObjective(self.cost_objective * scale)
        # the tie break's slice comes off here rather than being whatever the cost stage did not
        # use, see PREFERENCE_TIME_SHARE
        reserve = (0. if self.settings.time_limit is None
                   else self.settings.time_limit * PREFERENCE_TIME_SHARE)
        remaining = None if deadline is None else max(min(self._clock(COST_TIME_SHARE), deadline - reserve - time.monotonic()), 0.1)
        # the probe's schedule is the first incumbent, a bound under the search from the start
        with self._timed('cost'):
            self.stats = self._solve(self._solver(tmpdir, timeLimit=remaining, gapAbs=scaled_gap,
                                                  logPath=os.path.join(tmpdir, 'cost.log'), warmStart=fallback is not None))
        self.cost_stage_gap = self._stage_gap(self.stats, scale)
        self.cost_stage_proven = self.stats.status in PROVEN

        if self.stats.has_solution and self._is_feasible():
            # the cost stage is allowed to stop on its gap, so proven is not required of it, only
            # that it produced something to break ties over
            self.cost_stage_value = pulp.value(self.cost_objective)
            self._solve_preferences(tmpdir, deadline)
        elif fallback:
            self.solve_path = 'split, kept the probe'
            self.stats, values = fallback
            for var, value in values.items():
                var.varValue = value
        elif infeasible:
            # HiGHS answers some infeasible models Not Solved, so the probe's status is the one reported
            self.stats = infeasible
        elif self.stats.has_solution:
            # a status with no schedule behind it, see _is_feasible
            self.stats = replace(self.stats, has_solution=False)

    def _is_feasible(self) -> bool:
        """Whether the current values hold every bound and row of the model.

        CBC's solution file is not always the schedule its log describes. Stopped by the clock
        inside the root heuristics it reports Optimal, within gap tolerance, with the best objective
        it found, and writes a column vector that breaks the balance rows by whole charging steps,
        flagged ** in the file. pulp drops the flags and reads it like any other solution, so
        the status cannot tell it from a real one. Costs two milliseconds.
        """
        return self.problem.valid(FEASIBILITY_TOLERANCE)

    def _is_integral(self) -> bool:
        """Whether every integer variable of the current solution came back on a whole number.

        pulp stores a binary as an integer bounded to 0 and 1, so LpBinary never appears on a
        variable and every gate in this model is covered by the integer category alone.
        """
        return all(abs(var.varValue - round(var.varValue)) <= INTEGRALITY_TOLERANCE
                   for var in self.problem.variables()
                   if var.cat == pulp.LpInteger and var.varValue is not None)

    def solve(self) -> Dict:
        """
        Creates the MILP model if none exists and solves the optimization problem.
        Returns a dictionary with the optimization results
        """

        self.stage_seconds = {}
        self.continuity_stage = 'not needed'
        # the cost bound the split adds cannot be updated in place, so a model that carries one
        # from an earlier solve is built again
        if self.problem is None or self.problem.get_constraint_by_name(COST_BOUND) is not None:
            with self._timed('build'):
                self.create_model()

        # both stages share one wall clock, so a second solve cannot double the response time
        deadline = None if self.settings.time_limit is None else time.monotonic() + self.settings.time_limit

        with TemporaryDirectory() as tmpdir:
            self._probe_then_split(tmpdir, deadline)
            self._solve_continuity(tmpdir, deadline)

        # back to the total worth of the solution, neither stage objective on its own
        self.problem.setObjective((self.cost_objective + self.preference_objective) * self.objective_scale)

        # Extract results.
        #
        # Optimal means proven. A schedule the solver stopped on at the time limit is returned like
        # an optimal one but reported as Feasible: callers already branch on this field, and
        # 'Optimal' claiming more than it can back is the bug. The wording is the API contract and
        # predates pulp 4, which spells NotSolved without the space.
        if self.stats and self.stats.has_solution:
            status = 'Optimal' if self.stats.status in PROVEN and self.cost_stage_proven else 'Feasible'
        else:
            status = STATUS_LABELS.get(self.stats.status_str if self.stats else '', 'Not Solved')

        # last line of defence. Every stage above decides for itself whether to keep what came
        # back, so nothing should reach this point off the integers or off the rows, but a schedule
        # that breaks the model is worse than no schedule: it looks like an answer, and the caller
        # charges a battery by it. One pass over the model against a solve measured in seconds.
        if status in ('Optimal', 'Feasible') and not (self._is_integral() and self._is_feasible()):
            print("solver returned a schedule that breaks the model, reporting no schedule")
            status = 'Not Solved'

        # grid import and export if no demand rate is active
        # if a limit is set and exceeded, this is the part that is actually imported / exported.
        # the exceeding portion is captured in 'e_imp_lim_exc' and / or 'e_exp_lim_exc'
        e_grid_import = [pulp.value(var) for var in self.variables['n']]
        e_grid_export = [pulp.value(var) for var in self.variables['e']]
        # if a demand rate is active, the actual import power is both parts, 'n' and 'e_imp_lim_exc'
        if self.is_grid_demand_rate_active:
            for t in self.time_steps:
                e_grid_import[t] += pulp.value(self.variables['e_imp_lim_exc'][t])

        # get limit violations
        # grid import limit
        grid_imp_limit_violated = False
        e_grid_imp_overshoot = []
        if self.grid.p_max_imp is not None:
            grid_imp_limit_violated = (np.max([pulp.value(var) for var in self.variables['e_imp_lim_exc']]) > 0)
            e_grid_imp_overshoot = [pulp.value(var) for var in self.variables['e_imp_lim_exc']]
        # grid export limit
        grid_exp_limit_hit = False
        e_grid_exp_overshoot = []
        if self.grid.p_max_exp is not None:
            grid_exp_limit_hit = (np.max([pulp.value(var) for var in self.variables['e_exp_lim_exc']]) > 0)
            e_grid_exp_overshoot = [pulp.value(var) for var in self.variables['e_exp_lim_exc']]

        # a Feasible solve carries a full schedule, it just is not proved, so it is returned like
        # an optimal one. Only the label changes.
        if status in ('Optimal', 'Feasible'):
            result = {
                'status': status,
                'objective_value': self.get_clean_objective_value(),
                'limit_violations': {
                    'grid_import_limit_exceeded': grid_imp_limit_violated,
                    'grid_export_limit_hit': grid_exp_limit_hit
                },
                'batteries': [],
                'grid_import': e_grid_import,
                'grid_export': e_grid_export,
                'flow_direction': [],
                'grid_import_overshoot': e_grid_imp_overshoot,
                'grid_export_overshoot': e_grid_exp_overshoot,
                'solar_curtailed': [max(self.time_series.ft[t] - pulp.value(self.variables['f'][t]), 0.)
                                    for t in self.time_steps] if 'f' in self.variables else []
            }

            # Extract battery results
            for i, bat in enumerate(self.batteries):
                battery_result = {
                    'charging_power': [pulp.value(var) for var in self.variables['c'][i]],
                    'discharging_power': [pulp.value(var) for var in self.variables['d'][i]],
                    'state_of_charge': [pulp.value(var) for var in self.variables['s'][i]]
                }
                result['batteries'].append(battery_result)

            # Extract flow direction
            for y_var in self.variables['y']:
                if y_var is not None:
                    result['flow_direction'].append(int(pulp.value(y_var)))
                else:
                    result['flow_direction'].append(0)  # Default to import when constraint not active

            return result
        else:
            return {
                'status': status,
                'objective_value': None,
                'limit_violations': {
                    'grid_import_limit_exceeded': False,
                    'grid_export_limit_hit': False
                },
                'batteries': [],
                'grid_import': [],
                'grid_export': [],
                'flow_direction': [],
                'grid_import_overshoot': [],
                'grid_export_overshoot': [],
                'solar_curtailed': []
            }

    def solar(self, t: int):
        """Solar production of step t [Wh], the curtailment variable where solar can be curtailed."""
        return self.variables['f'][t] if 'f' in self.variables else self.time_series.ft[t]

    def get_clean_objective_value(self):
        '''
        recalculate the objective value without penalties, strategy incentives and the hedge
        against forecast errors, which is money only an adverse forecast error would cost
        '''
        clean_objective = 0
        # Grid import cost (negative because we want to minimize cost) [currency unit]
        for t in self.time_steps:
            if self.grid.p_max_imp is not None:
                clean_objective -= (
                    # grid import up to the demand rate threshold
                    pulp.value(self.variables['n'][t])
                    # import beyond the threshold
                    + pulp.value(self.variables['e_imp_lim_exc'][t])
                ) * self.time_series.p_N[t]
            else:
                # standard case
                clean_objective -= pulp.value(self.variables['n'][t]) * self.time_series.p_N[t]

        # Grid export revenue [currency unit]
        for t in self.time_steps:
            clean_objective += pulp.value(self.variables['e'][t]) * self.time_series.p_E[t]

        # Value of the energy the horizon added to the batteries [currency unit]. The reference is
        # bat.s_initial and not s[0]: s[0] is the state after the first time step and already
        # carries that step's charging, so subtracting it dropped the first step from the result.
        for i, bat in enumerate(self.batteries):
            clean_objective += (pulp.value(self.variables['s'][i][self.T-1])
                                - bat.s_initial) * bat.p_a

        # charge for import power demand rate. The demand rate is applied to the maximum
        # power draw beyond the threshold within the time horizon.
        if self.is_grid_demand_rate_active:
            clean_objective += - self.grid.prc_p_exc_imp \
                * pulp.value(self.variables['p_max_imp_exc'])

        return clean_objective

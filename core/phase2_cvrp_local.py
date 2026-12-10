"""同じ初期計画、全候補DP、壁時計予算を使う古典局所探索。"""
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from random import Random
from time import perf_counter

from .phase2_cvrp import CvrpProblem, FixedOrderResult, SearchBudgetExpired, check_search_budget, optimize_launch_sites
from .phase2_cvrp_deadline import (
    DeadlineSearchResult,
    PlanStages,
    SearchSettings,
    VerifiedPlan,
    _plan_key,
    _plan_value,
    _solve_cvrp,
    verify_cvrp_routes,
)
from .phase2_cvrp_model import TIME_TOLERANCE


def solve_local_cvrp(problem: CvrpProblem, *, settings=None, seed=0) -> DeadlineSearchResult:
    """全候補DPで近傍を比較し、停滞時はシード付きの摂動で探索を再開する。"""
    return _solve_cvrp(problem, settings or SearchSettings(), runner=partial(_local_search, seed=seed))


def _insert(order, position, sensor):
    return order[:position] + (sensor,) + order[position:]


def _moves(problem, bases, orders, allocation, *, vehicles=None, include_internal=True):
    fleet = problem.vehicles if vehicles is None else vehicles
    for vehicle in fleet if include_internal else ():
        vehicle_id = vehicle.vehicle_id
        order = orders[vehicle_id]
        for i, sensor in enumerate(order):
            rest = order[:i] + order[i + 1:]
            for j in range(len(order)):
                if i != j:
                    yield {vehicle_id: _insert(rest, j, sensor)}
        for i, j in combinations(range(len(order)), 2):
            yield {vehicle_id: order[:i] + order[i:j + 1][::-1] + order[j + 1:]}

    for v, w in combinations(fleet, 2):
        v_id, w_id = v.vehicle_id, w.vehicle_id
        left, right = orders[v_id], orders[w_id]
        v_eligible, w_eligible = bases[v.base_id].candidates, bases[w.base_id].candidates
        for i, sensor in enumerate(left):
            if sensor not in w_eligible:
                continue
            if len(right) < allocation.capacities[w.idx]:
                for j in range(len(right) + 1):
                    yield {v_id: left[:i] + left[i + 1:], w_id: _insert(right, j, sensor)}
            for j, other in enumerate(right):
                if other in v_eligible:
                    yield {v_id: left[:i] + (other,) + left[i + 1:],
                           w_id: right[:j] + (sensor,) + right[j + 1:]}
        if len(left) < allocation.capacities[v.idx]:
            for j, sensor in enumerate(right):
                if sensor in v_eligible:
                    for i in range(len(left) + 1):
                        yield {v_id: _insert(left, i, sensor), w_id: right[:j] + right[j + 1:]}


@dataclass
class _Walk:
    routes: dict[str, FixedOrderResult]

    @property
    def recovery_min(self):
        return max((route.last_recovery_min for route in self.routes.values()), default=0.0)


def _candidate(problem, current, changes, vehicle_bases, cache, timings, end_at):
    started = perf_counter()
    routes = current.routes.copy()
    try:
        for vehicle_id, order in changes.items():
            routes[vehicle_id] = optimize_launch_sites(problem, vehicle_bases[vehicle_id], order,
                                                       cache=cache, end_at=end_at)
            if not routes[vehicle_id].feasible:
                return None
    finally:
        timings["dp"] += perf_counter() - started
    return _Walk(routes)


def _verify_improvement(problem, routes, allocation, count, timings, end_at):
    started = perf_counter()
    try:
        check_search_budget(end_at)
        violations, result = verify_cvrp_routes(problem, routes, allocation.spares, count, end_at=end_at)
    finally:
        timings["verification"] += perf_counter() - started
    if violations:
        return None
    plan = VerifiedPlan(routes, allocation.spares, result["makespan_recovery"], result["makespan_return"], count)
    return PlanStages(None, plan)


def _local_search(problem, bases, allocations, count, lower, initial, settings, solver, timings,
                  cache, session, end_at, *, seed=0, rng=None, on_best=None, resume=False, service=None):
    best = initial
    rng = Random(seed) if rng is None else rng
    vehicle_bases = {v.vehicle_id: v.base_id for v in problem.vehicles}
    active = []
    for allocation in allocations:
        if allocation.flow_upper < count or allocation.initial.refined.recovered < count:
            allocation.stop_reason = ("BELOW_RECOVERY_TARGET" if allocation.flow_upper < count
                                      else "INITIAL_WITNESS_MISSING")
            continue
        for metric in ("neighbors", "duplicates", "pruned_by_unchanged_routes", "evaluated",
                       "infeasible", "improvements", "perturbations"):
            allocation.local_stats.setdefault(metric, 0)
        start = allocation.best_searched if resume and allocation.best_searched else allocation.initial
        active.append((allocation, _Walk(start.refined.routes)))

    stop = "NEIGHBORHOODS_EXHAUSTED"
    try:
        while active:
            next_round = []
            for allocation, current in active:
                check_search_budget(end_at)
                if service is not None:
                    feedback = service(allocation)
                    if feedback is not None:
                        current = _Walk(feedback.refined.routes)
                        allocation.best_searched = feedback
                        best = feedback
                if best.refined.recovered == count and best.refined.recovery_min <= lower + TIME_TOLERANCE:
                    return best, ("CLASSICAL_INITIAL" if best is initial else "LOCAL_REFINED"), None, "PROVEN_BOUND_MET"

                stats = allocation.local_stats
                orders = {v: route.sensor_order for v, route in current.routes.items()}
                original_key = _plan_key(problem, orders, allocation.capacities, allocation.spares)
                seen = {original_key}
                perturbations = []
                improved = None
                time_limit = current.recovery_min - TIME_TOLERANCE
                slow = {v for v, route in current.routes.items() if route.last_recovery_min >= time_limit}
                for changes in _moves(problem, bases, orders, allocation):
                    check_search_budget(end_at)
                    if service is not None:
                        service()
                    stats["neighbors"] += 1
                    key = _plan_key(problem, orders | changes, allocation.capacities, allocation.spares)
                    if key in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(key)
                    perturbations.append(changes)
                    # 未変更の車両の時刻だけで、現巡回より短くできないことが確定する。
                    if not slow.issubset(changes):
                        stats["pruned_by_unchanged_routes"] += 1
                        continue
                    stats["evaluated"] += 1
                    candidate = _candidate(problem, current, changes, vehicle_bases, cache, timings, end_at)
                    if candidate is None:
                        stats["infeasible"] += 1
                        continue
                    if candidate.recovery_min < time_limit:
                        improved = _verify_improvement(problem, candidate.routes, allocation, count, timings, end_at)
                        if improved is not None:
                            break
                if improved is not None:
                    if on_best is not None:
                        check_search_budget(end_at)
                    stats["improvements"] += 1
                    if _plan_value(improved) > _plan_value(allocation.best_searched or allocation.initial):
                        allocation.best_searched = improved
                    if _plan_value(improved) > _plan_value(best):
                        best = improved
                        if on_best is not None:
                            on_best(best)
                    next_round.append((allocation, _Walk(improved.refined.routes)))
                    continue

                # 摂動は作業中の巡回だけに反映し、検証済みの最良計画は別に保持する。
                rng.shuffle(perturbations)
                for changes in perturbations:
                    check_search_budget(end_at)
                    if service is not None:
                        service()
                    stats["evaluated"] += 1
                    candidate = _candidate(problem, current, changes, vehicle_bases, cache, timings, end_at)
                    if candidate is not None:
                        stats["perturbations"] += 1
                        next_round.append((allocation, candidate))
                        break
                    stats["infeasible"] += 1
            active = next_round
    except SearchBudgetExpired:
        stop = "WALL_TIME_LIMIT"
    return best, ("CLASSICAL_INITIAL" if best is initial else "LOCAL_REFINED"), None, stop

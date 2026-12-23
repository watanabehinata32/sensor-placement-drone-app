"""固定した全体計画上で、少数の車両の訪問枠だけを再最適化する。"""
from dataclasses import dataclass
from itertools import chain, combinations
from math import fsum, inf, isfinite
from time import perf_counter

import numpy as np

from .phase2_cvrp import SearchBudgetExpired, check_search_budget
from .phase2_cvrp_deadline import _call_backend, _plan_key
from .phase2_cvrp_local import _Walk, _candidate, _insert, _moves, _verify_improvement
from .phase2_cvrp_model import TIME_TOLERANCE, VisitScope, build_deadline_model, representative_recovery


@dataclass(frozen=True)
class Subproblem:
    scope: VisitScope
    orders: dict[str, tuple[str, ...]]
    count: int
    deadline_min: float
    partner_gain_min: float


class RepresentativeScorer:
    def __init__(self, bases, vehicles):
        self.data = {v.vehicle_id: bases[v.base_id] for v in vehicles}
        self.index = {v: {s: i for i, s in enumerate(data.times.sensor_ids)}
                      for v, data in self.data.items()}

    def end(self, vehicle, order):
        try:
            return representative_recovery(self.data[vehicle], order, self.index[vehicle])
        except KeyError:
            return inf

    def score(self, orders, deadline):
        ends = tuple(self.end(v, order) for v, order in orders.items())
        worst = max(ends, default=0.0)
        if not isfinite(worst) or worst > deadline + TIME_TOLERANCE:
            return None
        return fsum(ends), worst, tuple(sorted(orders.items()))


def select_subproblems(problem, bases, plan, allocation, group_size, scorer, end_at, *, include_unserved=False):
    """最遅車を含む組合せを、代表地点で可能な車両間交換・挿入の効果順にする。"""
    fleet = problem.vehicles
    orders = {v: route.sensor_order for v, route in plan.routes.items()}
    slow = {v for v, route in plan.routes.items()
            if route.last_recovery_min >= plan.recovery_min - TIME_TOLERANCE}
    ends = {v: scorer.end(v, order) for v, order in orders.items()}
    eligible = [v for v in fleet if isfinite(ends[v.vehicle_id])]
    assigned = {sensor for order in orders.values() for sensor in order}
    unserved = set(problem.representatives) - assigned if include_unserved else set()
    paired_ends = {}
    for pair in combinations(eligible, 2):
        ids = tuple(v.vehicle_id for v in pair)
        options = set()
        for changes in _moves(problem, bases, orders, allocation, vehicles=pair, include_internal=False):
            check_search_budget(end_at)
            times = tuple(scorer.end(v, changes[v]) for v in ids)
            if all(map(isfinite, times)):
                options.add(times)
        paired_ends[ids] = options

    ranked = []
    for group in combinations(eligible, group_size):
        check_search_budget(end_at)
        ids = tuple(v.vehicle_id for v in group)
        if slow.isdisjoint(ids):
            continue
        original = {v: orders[v] for v in ids}
        served = {s for order in original.values() for s in order}
        if not served:
            continue
        deadline = max(ends[v] for v in ids)
        original_sum = fsum(ends[v] for v in ids)
        best_score = (deadline, original_sum)
        for pair in combinations(ids, 2):
            other_ends = [ends[v] for v in ids if v not in pair]
            for pair_times in paired_ends[pair]:
                times = (*pair_times, *other_ends)
                if max(times) <= deadline + TIME_TOLERANCE:
                    best_score = min(best_score, (max(times), fsum(times)))
        added = {s for s in unserved if any(s in bases[v.base_id].candidates for v in group)}
        scope = VisitScope(ids, tuple(sorted(served | added)))
        part = Subproblem(scope, original, len(served), deadline, deadline - best_score[0])
        ranked.append((best_score[0] - deadline, best_score[1] - original_sum, ids, part))
    return tuple(entry[-1] for entry in sorted(ranked, key=lambda entry: entry[:3]))


def _verify_seed(model, part):
    bits = {}
    for vehicle in model.vehicles:
        row = np.zeros(vehicle.x.shape, dtype=int)
        indices = {s: j for j, s in enumerate(vehicle.data.times.sensor_ids)}
        for i, sensor in enumerate(part.orders[vehicle.vehicle_id]):
            row[i, indices[sensor]] = 1
        bits[vehicle.vehicle_id] = row
    if model.decode_bits(bits) != part.orders:
        raise ValueError("現在計画が部分問題の訪問枠と一致しません")


def _strict_vector(candidate, incumbent):
    """同じ最大回復時刻の停滞を、2番目以降の回復時刻の短縮で進める。"""
    times = lambda plan: sorted((route.last_recovery_min for route in plan.routes.values()), reverse=True)
    for new, old in zip(times(candidate), times(incumbent), strict=True):
        if abs(new - old) > TIME_TOLERANCE:
            return new < old
    return False


def evaluate_partial(problem, part, current, orders, allocation, count, scorer, cache, timings, end_at):
    """対象車両分だけDPし、固定ルートを結合した全体計画を独立検証する。"""
    if orders.keys() != part.orders.keys():
        return None, "VEHICLE_SCOPE"
    sensors = [s for order in orders.values() for s in order]
    if len(sensors) != part.count or len(set(sensors)) != part.count or not set(sensors).issubset(part.scope.sensor_ids):
        return None, "SENSOR_SCOPE_OR_COUNT"
    vehicles = {v.vehicle_id: v for v in problem.vehicles}
    if any(len(order) > allocation.capacities[vehicles[v].idx] for v, order in orders.items()):
        return None, "CAPACITY"
    if scorer.score(orders, part.deadline_min) is None:
        return None, "REPRESENTATIVE_DEADLINE_OR_REACHABILITY"
    if orders == part.orders:
        return current, None
    candidate = _candidate(problem, _Walk(current.refined.routes), orders,
                           {v: vehicle.base_id for v, vehicle in vehicles.items()}, cache, timings, end_at)
    if candidate is None:
        return None, "DP_INFEASIBLE"
    stages = _verify_improvement(problem, candidate.routes, allocation, count, timings, end_at)
    return (stages, None) if stages is not None else (None, "GLOBAL_VERIFICATION")


def _replacement_moves(bases, fleet, orders, sensor_ids):
    unserved = sorted(set(sensor_ids) - {s for order in orders.values() for s in order})
    for vehicle in fleet:
        v = vehicle.vehicle_id
        for i in range(len(orders[v])):
            rest = orders[v][:i] + orders[v][i + 1:]
            for sensor in unserved:
                if sensor in bases[vehicle.base_id].candidates:
                    for j in range(len(orders[v])):
                        yield {v: _insert(rest, j, sensor)}


def _classical_orders(problem, bases, part, allocation, scorer, rng, end_at):
    """同じ代表締切と sum 目的で近傍を整列し、停滞時に実行可能な摂動を試す。"""
    fleet = tuple(v for v in problem.vehicles if v.vehicle_id in part.orders)
    current = part.orders
    seen = {tuple(sorted(current.items()))}
    while True:
        check_search_budget(end_at)
        ranked = []
        changes_iter = chain(_moves(problem, bases, current, allocation, vehicles=fleet),
                             _replacement_moves(bases, fleet, current, part.scope.sensor_ids))
        for changes in changes_iter:
            check_search_budget(end_at)
            orders = current | changes
            key = tuple(sorted(orders.items()))
            if key in seen:
                continue
            seen.add(key)
            score = scorer.score(orders, part.deadline_min)
            if score is not None:
                ranked.append((score, orders))
        if not ranked:
            return
        ranked.sort(key=lambda entry: entry[0])
        for _, orders in ranked[:8]:
            yield orders
        if ranked[0][0][0] < scorer.score(current, part.deadline_min)[0] - TIME_TOLERANCE:
            current = ranked[0][1]
        else:
            current = rng.choice(ranked)[1]
            yield current


def _route_changes(before, after, ids):
    return {v: dict(before=before.refined.routes[v].sensor_order, after=after.refined.routes[v].sensor_order)
            for v in ids if before.refined.routes[v].sensor_order != after.refined.routes[v].sensor_order}


def solve_subproblem(problem, bases, part, allocation, current, count, scorer, settings, solver,
                     session, cache, timings, log, end_at, *, rng, classical_slice_seconds):
    model_started = perf_counter()
    model = build_deadline_model(problem, bases, allocation.capacities, part.count, part.deadline_min,
                                 objective=settings.objective, scope=part.scope,
                                 square_delta_min=settings.square_delta_min)
    _verify_seed(model, part)
    size = model.size()
    model_seconds = perf_counter() - model_started
    timings["model"] += model_seconds
    original_local = max(current.refined.routes[v].last_recovery_min for v in part.scope.vehicle_ids)
    log.update(size=size, model_seconds=model_seconds, seed_verified=True, before_local_min=original_local)

    deadline = end_at
    if solver is None:
        deadline = min(end_at, perf_counter() + classical_slice_seconds)
        proposals = _classical_orders(problem, bases, part, allocation, scorer, rng, deadline)
    else:
        response = _call_backend(solver, session, model, allocation, settings, timings, log, end_at, scope=part.scope)
        if response is None:
            return current
        log.update(returned=response.returned, rejected=response.rejected, execution_seconds=response.execution_seconds,
                   queue_seconds=response.queue_seconds, response_seconds=response.response_seconds,
                   engine_version=response.engine_version,
                   exact_duplicates=max(0, response.returned - response.rejected - len(response.orders)))
        scored = [(scorer.score(orders, part.deadline_min), orders) for orders in response.orders]
        ranked = sorted(((score, orders) for score, orders in scored if score is not None),
                        key=lambda entry: (entry[0][1], entry[0][0], entry[0][2]))
        log["precheck_rejected"] = len(scored) - len(ranked)
        proposals = (orders for _, orders in ranked)

    best = current
    valid = duplicates = processed = 0
    rejected = {}
    details = []
    seen = set()
    incumb_orders = {v: route.sensor_order for v, route in current.refined.routes.items()}
    try:
        for orders in proposals:
            check_search_budget(deadline)
            key = _plan_key(problem, incumb_orders | orders, allocation.capacities, allocation.spares)
            if key in seen:
                duplicates += 1
                processed += 1
                continue
            seen.add(key)
            stages, reason = evaluate_partial(problem, part, current, orders, allocation, count, scorer,
                                              cache, timings, deadline)
            check_search_budget(deadline)
            processed += 1
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            valid += 1
            if solver is not None:
                rep_sum, rep_max, _ = scorer.score(orders, part.deadline_min)
                local_refined = max(stages.refined.routes[v].last_recovery_min for v in part.scope.vehicle_ids)
                details.append(dict(representative_max_min=rep_max, representative_sum_min=rep_sum,
                                    local_refined_max_min=local_refined,
                                    local_strict_improved=local_refined < original_local - TIME_TOLERANCE,
                                    global_refined_min=stages.refined.recovery_min,
                                    global_strict_improved=(stages.refined.recovery_min
                                                            < current.refined.recovery_min - TIME_TOLERANCE)))
            if _strict_vector(stages.refined, best.refined):
                best = stages
    except SearchBudgetExpired:
        pass
    improved = best.refined.recovery_min < current.refined.recovery_min - TIME_TOLERANCE
    log.update(status="IMPROVED" if improved else ("TIE_IMPROVED" if best is not current else "NO_IMPROVEMENT"),
               verified=valid, equivalent_duplicates=duplicates, candidate_rejections=rejected,
               after_min=best.refined.recovery_min, improvement_min=max(0.0, current.refined.recovery_min - best.refined.recovery_min),
               improved=improved, changed_orders=_route_changes(current, best, part.scope.vehicle_ids))
    if solver is not None:
        log.update(unprocessed=len(ranked) - processed, evaluated_candidates=details)
    else:
        log["evaluated"] = processed
    return best

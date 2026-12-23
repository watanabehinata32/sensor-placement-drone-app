"""最大フロー、締切探索、全候補DPと独立検証をつなぐ。"""
from concurrent.futures import Future
from dataclasses import dataclass, field
from math import dist, fsum, inf, isfinite
from threading import Thread
from time import perf_counter

from networkx.algorithms.flow import edmonds_karp

from .phase2_bounds import slot_flow_lower_bound
from .phase2_cvrp import (
    CvrpProblem,
    FixedOrderResult,
    SearchBudgetExpired,
    check_search_budget,
    evaluate_base_representative_route,
    optimize_launch_sites,
    verification_instance,
)
from .phase2_cvrp_ae import AmplifyDeadlineSolver, IsolatedAmplifySession
from .phase2_cvrp_cache import CvrpDPCache, MIB
from .phase2_cvrp_model import BaseRepresentatives, TIME_TOLERANCE, build_base_representatives, build_deadline_model
from .phase2_initial import bottleneck_assignment
from .phase2_maxflow import max_flow_assignment
from .preprocess import EPS
from .phase2_verify import vehicle_timeline, verify_plan


@dataclass(frozen=True)
class SearchSettings:
    objective: str = "feasibility"
    max_deadlines: int = 16
    retries: int = 1
    search_seconds: float = 60.0
    solver_ms: int = 3000
    resolution_min: float = 1.0
    drive_cache_bytes: int = 64 * MIB
    route_cache_bytes: int = 4 * MIB
    square_delta_min: float = 1.0  # objective="sqsum" の τ[v] の量子化幅（分）

    def __post_init__(self):
        if self.objective not in {"feasibility", "sum", "sqsum"}:
            raise ValueError("objective は feasibility・sum・sqsum のいずれかを指定してください")
        if not isfinite(self.square_delta_min) or self.square_delta_min <= 0:
            raise ValueError("2乗和の量子化幅が不正です")
        if self.max_deadlines < 0 or self.retries < 0 or not 1 <= self.solver_ms <= 10_000:
            raise ValueError("探索回数・再試行回数・ソルバー時間が不正です")
        if not isfinite(self.search_seconds) or self.search_seconds < 0:
            raise ValueError("探索時間が不正です")
        if not isfinite(self.resolution_min) or self.resolution_min < TIME_TOLERANCE:
            raise ValueError("探索の打ち切り幅が不正です")


@dataclass(frozen=True)
class VerifiedPlan:
    routes: dict[str, FixedOrderResult]
    spares: frozenset[int]
    recovery_min: float
    return_min: float
    recovered: int


@dataclass(frozen=True)
class PlanStages:
    representative: VerifiedPlan | None
    refined: VerifiedPlan
    solver_time_min: float | None = None


@dataclass
class SpareAllocation:
    spares: frozenset[int]
    capacities: dict[int, int]
    flow_upper: int
    initial: PlanStages
    initial_representative_upper: VerifiedPlan | None
    representative_upper_min: float | None
    representative_search_floor_min: float | None = None
    stop_reason: str | None = None
    calls: list[dict] = field(default_factory=list)
    best_searched: PlanStages | None = None
    local_stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DeadlineSearchResult:
    best: PlanStages
    initial_best: PlanStages
    best_source: str
    best_annealed: PlanStages | None
    recovery_upper_bound: int
    max_recovery_proven: bool
    proven_lower_min: float
    capacity_lower_min: float
    slot_flow_lower_min: float | None
    allocations: tuple[SpareAllocation, ...]
    stop_reason: str
    seconds: dict[str, float]
    cache_stats: dict[str, dict[str, int]]

    @property
    def full_time_proven(self):
        return (self.max_recovery_proven
                and self.best.refined.recovery_min <= self.proven_lower_min + TIME_TOLERANCE)


def _spare_sets(problem):
    fleet = problem.cfg.fleet
    if not 0 <= fleet.spare_total <= 1:
        raise ValueError("この方式が扱う予備バッテリーの総数は0または1です")
    yield frozenset()
    if fleet.spare_total and fleet.flights_per_spare > 0:
        # 同一拠点の車は同一条件。車両番号の入れ替えで同じ計画が構成できる。
        for base in problem.representative_times.base_ids:
            vehicle = next(v for v in problem.vehicles if v.base_id == base)
            yield frozenset({vehicle.idx})


def _greedy_order(sensors, base):
    """最大フローの固定担当に、代表地点での回復が早い順に次の1基を足す。"""
    times = base.times
    rank = {s: i for i, s in enumerate(times.sensor_ids)}
    remaining = set(sensors)
    order = []
    while remaining:
        weights = base.recovery_gap_min[rank[order[-1]]] if order else (
            times.first_launch_min[0] + times.recovery_offset_min
        )
        sensor = min(remaining, key=lambda s: (weights[rank[s]], s))
        order.append(sensor)
        remaining.remove(sensor)
    return tuple(order)


def verify_cvrp_routes(problem, routes, spares, expected_count, *, end_at=None):
    """既存の時刻・容量検証に、候補の所属、実距離と滞空時間、回復数を加える。"""
    if routes.keys() != {v.vehicle_id for v in problem.vehicles}:
        return ["車両IDが一致しません"], None
    if any(not route.feasible for route in routes.values()):
        return ["時刻表または帰着不能な巡回があります"], None
    inst, by_index = verification_instance(problem, routes, end_at=end_at)
    check_search_budget(end_at)
    result = verify_plan(inst, by_index, spares)
    violations = result["violations"]
    if len(result["recovered"]) != expected_count:
        violations.append("指定した回復数を維持していません")
    drone = problem.cfg.drone
    speed = drone.speed_kmh * 1000 / 60
    for vehicle in problem.vehicles:
        route = routes[vehicle.vehicle_id]
        if tuple(stop.candidate.sensor_id for stop in route.stops) != route.sensor_order:
            violations.append(f"{vehicle.vehicle_id}: 巡回順序が変わりました")
        timeline = vehicle_timeline(inst, vehicle.idx, by_index[vehicle.idx])
        if (abs(timeline["end_return"] - route.return_min) > TIME_TOLERANCE
                or abs(timeline["end_recovery"] - route.last_recovery_min) > TIME_TOLERANCE):
            violations.append(f"{vehicle.vehicle_id}: 回復または帰着時刻が一致しません")
        for i, stop in enumerate(route.stops):
            p = stop.candidate
            if p not in problem.candidates.get(p.sensor_id, ()) or vehicle.base_id not in p.returnable_to_bases:
                violations.append(f"{vehicle.vehicle_id}: 使用できない離陸候補です")
                continue
            one_way = dist(problem.sensor_xy[p.sensor_id], (p.x, p.y))
            if one_way > problem.max_round_trip_m / 2 + EPS:
                violations.append(f"{p.sensor_id}: 往復距離の上限を超えています")
            if (abs(p.flight_distance_m - one_way) > TIME_TOLERANCE
                    or abs(p.flight_min - (2 * one_way / speed + drone.hover_min)) > TIME_TOLERANCE
                    or abs(p.recovery_offset_min - (one_way / speed + drone.hover_min)) > TIME_TOLERANCE):
                violations.append(f"{p.sensor_id}: 飛行距離・飛行時間・滞空時間が一致しません")
            if (abs(stop.launch_min - timeline["launches"][i]) > TIME_TOLERANCE
                    or abs(stop.landing_min - timeline["landings"][i]) > TIME_TOLERANCE
                    or abs(stop.recovery_min - result["recovered"][p.sensor_id]) > TIME_TOLERANCE):
                violations.append(f"{p.sensor_id}: 離陸・着陸・回復時刻が一致しません")
    return violations, result


def _plan(problem, bases, orders, spares, timings, *, representative=False, deadline=None,
          cache=None, end_at=None):
    started = perf_counter()
    routes = {}
    try:
        for v in problem.vehicles:
            check_search_budget(end_at)
            order = orders[v.vehicle_id]
            if representative:
                routes[v.vehicle_id] = evaluate_base_representative_route(
                    problem, v.base_id, order, bases[v.base_id].candidates, end_at=end_at
                )
            else:
                routes[v.vehicle_id] = optimize_launch_sites(problem, v.base_id, order,
                                                              cache=cache, end_at=end_at)
    finally:
        timings["representative_schedule" if representative else "dp"] += perf_counter() - started
    if any(not route.feasible for route in routes.values()):
        return None
    if deadline is not None and any(r.last_recovery_min > deadline + TIME_TOLERANCE for r in routes.values()):
        return None
    check_search_budget(end_at)
    started = perf_counter()
    count = sum(len(order) for order in orders.values())
    try:
        violations, result = verify_cvrp_routes(problem, routes, spares, count, end_at=end_at)
    finally:
        timings["verification"] += perf_counter() - started
    if violations:
        return None
    return VerifiedPlan(routes, spares, result["makespan_recovery"], result["makespan_return"], count)

def _initial_plan(problem, bases, assignment, spares, timings, cache):
    orders = {v.vehicle_id: _greedy_order(assignment.get(v.idx, ()), bases[v.base_id])
              for v in problem.vehicles}
    refined = _plan(problem, bases, orders, spares, timings, cache=cache)
    if refined is None:
        # 一般条件でフローが上界に留まるときも、検証済みの回復数を保持する。
        retained = {}
        for v in problem.vehicles:
            order = ()
            for s in orders[v.vehicle_id]:
                proposed = order + (s,)
                t0 = perf_counter()
                feasible = optimize_launch_sites(problem, v.base_id, proposed, cache=cache).feasible
                timings["dp"] += perf_counter() - t0
                if feasible:
                    order = proposed
            retained[v.vehicle_id] = order
        orders = retained
        refined = _plan(problem, bases, orders, spares, timings, cache=cache)
        if refined is None:
            orders = {v.vehicle_id: () for v in problem.vehicles}
            refined = _plan(problem, bases, orders, spares, timings, cache=cache)
        if refined is None:
            raise RuntimeError("空の初期計画を検証できません")
    representative = _plan(problem, bases, orders, spares, timings, representative=True)
    return PlanStages(representative, refined)


def _lower_bounds(problem, eligible, count):
    """全候補から作る飛行回数下界と、既存の枠割当最大フローによる時刻下界。"""
    if not count:
        return 0.0, 0.0
    fleet = problem.cfg.fleet
    capacities = [fleet.flights_builtin] * len(problem.vehicles)
    capacities[0] += fleet.spare_total * fleet.flights_per_spare
    forced_visits = next(k for k in range(1, max(capacities) + 1) if sum(min(c, k) for c in capacities) >= count)
    hover = problem.cfg.drone.hover_min
    capacity_bound = fleet.launch_setup_min + forced_visits * hover + (forced_visits - 1) * fleet.charge_min

    base_ids = problem.representative_times.base_ids
    earliest, first_launch = {}, {v.idx: inf for v in problem.vehicles}
    recover_offset = {}
    min_flight = inf
    for s, candidates in problem.candidates.items():
        if not candidates:
            continue
        recover_offset[s] = min(p.recovery_offset_min for p in candidates)
        min_flight = min(min_flight, min(p.flight_min for p in candidates))
        for v in eligible[s]:
            base = problem.vehicles[v].base_id
            base_idx = base_ids.index(base)
            reachable = [(problem.from_base_min[base_idx, p.vertex] + fleet.launch_setup_min, p.recovery_offset_min)
                         for p in candidates if base in p.reachable_from_bases and base in p.returnable_to_bases]
            earliest[s, v] = min(start + offset for start, offset in reachable)
            first_launch[v] = min(first_launch[v], min(start for start, _ in reachable))
    slot_bound = slot_flow_lower_bound(
        eligible, earliest, first_launch, {v.idx: 1 for v in problem.vehicles}, count=count,
        min_flight_min=min_flight, charge_min=fleet.charge_min, setup_min=fleet.launch_setup_min,
        recover_offset_min=recover_offset, flights_builtin=fleet.flights_builtin,
        flights_per_spare=fleet.flights_per_spare, spare_total=fleet.spare_total,
    )
    return capacity_bound, float(slot_bound) if slot_bound is not None else None


def _bounded_call(solver, model, solver_ms, remaining):
    """通信待ちで探索期限を越えたら呼び出し元は初期解を返せるようにする。"""
    end_at = perf_counter() + remaining
    future = Future()

    def run():
        try:
            future.set_result(solver(model, solver_ms))
        except Exception as exc:
            future.set_exception(exc)

    Thread(target=run, daemon=True).start()
    return future.result(timeout=max(0, end_at - perf_counter()))


def _plan_key(problem, orders, capacities, spares):
    # Vehicleに固有の性能はなく、拠点・容量・予備の状態が一致する場合だけ交換できる。
    return tuple(sorted((v.base_id, capacities[v.idx], v.idx in spares, tuple(orders[v.vehicle_id]))
                        for v in problem.vehicles))


def _rank_candidates(problem, model, orders_list, allocation, count, end_at):
    vehicle_ids = {v.vehicle_id for v in problem.vehicles}
    ranked = {}
    duplicates = rejected = 0
    for orders in orders_list:
        if perf_counter() >= end_at:
            break
        if orders.keys() != vehicle_ids:
            rejected += 1
            continue
        sensors = [sensor for order in orders.values() for sensor in order]
        if len(sensors) != count or len(set(sensors)) != count:
            rejected += 1
            continue
        try:
            ends = [model.representative_recovery(v, orders[v.vehicle_id]) for v in model.vehicles]
        except KeyError:
            rejected += 1
            continue
        worst = max(ends, default=0.0)
        if not isfinite(worst) or worst > model.deadline_min + TIME_TOLERANCE:
            rejected += 1
            continue
        key = _plan_key(problem, orders, allocation.capacities, allocation.spares)
        tie = tuple(tuple(orders[v.vehicle_id]) for v in problem.vehicles)
        score = worst, fsum(sorted(ends)), key, tie
        if key in ranked:
            duplicates += 1
            if ranked[key][0] <= score:
                continue
        ranked[key] = score, orders
    return sorted(ranked.values(), key=lambda item: item[0]), duplicates, rejected


def _plan_value(stages):
    return stages.refined.recovered, -stages.refined.recovery_min


def _call_backend(solver, session, model, allocation, settings, timings, log, end_at, *, direct_bounds=None, scope=None):
    started = perf_counter()
    remaining = end_at - started
    try:
        if remaining < 0.001:
            log.update(status="WALL_TIME_LIMIT", remote_job_status="NOT_DISPATCHED")
            return None
        ms = min(settings.solver_ms, int(remaining * 1000))
        log["solver_limit_ms"] = ms
        if session is None:
            return _bounded_call(solver, model, ms, remaining)
        answer, error_type, worker_model, actual_ms, error_category = session.solve(
            allocation.capacities, model.recovery_count, model.deadline_min, settings.objective,
            ms, end_at, direct_bounds=direct_bounds, scope=scope, square_delta_min=settings.square_delta_min,
        )
        log.update(worker_model_seconds=worker_model, solver_limit_ms=actual_ms)
        if error_type is not None:
            log.update(status="BACKEND_ERROR", error_type=error_type, error_category=error_category)
            return None
        if answer is None:
            raise TimeoutError
        return answer
    except TimeoutError:
        log.update(status="WALL_TIME_LIMIT", remote_job_status=(
            "UNKNOWN" if session is None or session.request_in_flight else "NOT_DISPATCHED"
        ))
    except Exception as exc:
        log.update(status="BACKEND_ERROR", error_type=type(exc).__name__)
    finally:
        log["wall_seconds"] = perf_counter() - started
        timings["api"] += log["wall_seconds"]
    return None


def _evaluate_answer(problem, bases, model, allocation, answer, timings, cache, seen, log, end_at):
    log.update(returned=answer.returned, rejected=answer.rejected, execution_seconds=answer.execution_seconds,
               queue_seconds=answer.queue_seconds, response_seconds=answer.response_seconds,
               engine_version=answer.engine_version)
    timings_start = perf_counter()
    time_by_plan = {}
    candidate_times = []
    orders_list = answer.orders
    if model.time_grid is not None:
        time_by_plan = {id(orders): value for orders, value in zip(answer.orders, answer.solver_times_min)
                        if isfinite(value) and 0 <= value <= model.deadline_min + TIME_TOLERANCE}
        orders_list = tuple(orders for orders in answer.orders if id(orders) in time_by_plan)
        log.update(solver_times_min=answer.solver_times_min, candidate_times=candidate_times)
    ranked, duplicates, rejected = _rank_candidates(problem, model, orders_list, allocation,
                                                     model.recovery_count, end_at)
    rejected += len(answer.orders) - len(orders_list)
    timings["candidate_ranking"] += perf_counter() - timings_start
    best = None
    best_times = None
    found_rep = inf
    verified = reused = attempted = invalid_rep = invalid_dp = visited = 0
    for score, orders in ranked:
        if perf_counter() >= end_at:
            break
        visited += 1
        key = score[2]
        solver_time = time_by_plan.get(id(orders))
        limit = model.deadline_min if solver_time is None else solver_time
        if key in seen:
            rep_min, refined_min = seen[key]
            if rep_min <= limit + TIME_TOLERANCE:
                reused += 1
                found_rep = min(found_rep, rep_min)
                if best_times is None or refined_min < best_times[1]:
                    best_times = rep_min, refined_min, solver_time
                if solver_time is not None:
                    candidate_times.append(dict(solver_time_min=solver_time, representative_min=rep_min,
                                                refined_min=refined_min, reused=True))
            else:
                invalid_rep += 1
            continue

        attempted += 1
        try:
            rep = _plan(problem, bases, orders, allocation.spares, timings,
                        representative=True, deadline=limit, end_at=end_at)
            if rep is None:
                invalid_rep += 1
                continue
            refined = _plan(problem, bases, orders, allocation.spares, timings, cache=cache, end_at=end_at)
        except SearchBudgetExpired:
            visited -= 1
            break
        if refined is None:
            invalid_dp += 1
            continue
        if refined.recovery_min > rep.recovery_min + TIME_TOLERANCE:
            raise RuntimeError("全離陸候補DPで時刻が悪化しました")
        verified += 1
        found_rep = min(found_rep, rep.recovery_min)
        seen[key] = rep.recovery_min, refined.recovery_min
        stages = PlanStages(rep, refined, solver_time)
        if best is None or _plan_value(stages) > _plan_value(best):
            best = stages
        if best_times is None or refined.recovery_min < best_times[1]:
            best_times = rep.recovery_min, refined.recovery_min, solver_time
        if solver_time is not None:
            candidate_times.append(dict(solver_time_min=solver_time, representative_min=rep.recovery_min,
                                        refined_min=refined.recovery_min, reused=False))
    expired = perf_counter() >= end_at or visited < len(ranked)
    log.update(status="FOUND" if verified or reused else ("WALL_TIME_LIMIT" if expired else "NOT_FOUND"),
               verified=verified, reused_verified=reused, evaluation_attempts=attempted,
               exact_duplicates=max(0, answer.returned - answer.rejected - len(answer.orders)),
               equivalent_duplicates=duplicates, precheck_rejected=rejected,
               representative_rejected=invalid_rep, refined_rejected=invalid_dp,
               unprocessed=len(answer.orders) - duplicates - rejected - visited,
               representative_min=best_times[0] if best_times else None,
               refined_min=best_times[1] if best_times else None,
               representative_ub_min=found_rep if isfinite(found_rep) else None)
    if model.time_grid is not None:
        log["solver_time_min"] = best_times[2] if best_times else None
    return best, found_rep, expired


def _search(problem, bases, allocations, count, lower, initial, settings, solver, timings, cache, *, runner=None):
    started = perf_counter()
    session = IsolatedAmplifySession(solver, problem, bases) if type(solver) is AmplifyDeadlineSolver else None
    try:
        runner = runner or _search_until
        return runner(problem, bases, allocations, count, lower, initial, settings, solver,
                             timings, cache, session, started + settings.search_seconds)
    finally:
        if session is not None:
            session.close()
        timings["search_wall"] = perf_counter() - started
        timings["search_overrun"] = max(0.0, timings["search_wall"] - settings.search_seconds)


def _search_until(problem, bases, allocations, count, lower, initial, settings, solver, timings,
                  cache, session, end_at):
    best = initial
    source = "CLASSICAL_INITIAL"
    best_annealed = None
    seen = {}
    distinct_deadlines = 0
    active = []
    for allocation in allocations:
        if allocation.flow_upper < count:
            allocation.stop_reason = "BELOW_RECOVERY_TARGET"
        elif allocation.representative_upper_min is None:
            allocation.stop_reason = "REPRESENTATIVE_UPPER_UNVERIFIED"
        else:
            allocation.representative_search_floor_min = lower
            active.append(allocation)
    stop = None
    while stop is None:
        requested = False
        for allocation in active:
            if allocation.stop_reason:
                continue
            if best.refined.recovered == count and best.refined.recovery_min <= lower + TIME_TOLERANCE:
                stop = "PROVEN_BOUND_MET"
                break
            low = allocation.representative_search_floor_min
            high = allocation.representative_upper_min
            if high - low <= settings.resolution_min:
                allocation.stop_reason = "REPRESENTATIVE_RESOLUTION"
                continue
            if distinct_deadlines >= settings.max_deadlines or perf_counter() >= end_at:
                stop = "DEADLINE_LIMIT" if distinct_deadlines >= settings.max_deadlines else "WALL_TIME_LIMIT"
                break
            deadline = (low + high) / 2
            distinct_deadlines += 1
            requested = True
            t0 = perf_counter()
            model = build_deadline_model(problem, bases, allocation.capacities, count, deadline,
                                         objective=settings.objective, square_delta_min=settings.square_delta_min)
            size = model.size()
            model_seconds = perf_counter() - t0
            timings["model"] += model_seconds
            found_rep = inf
            for attempt in range(settings.retries + 1):
                if end_at - perf_counter() < 0.001:
                    stop = "WALL_TIME_LIMIT"
                    break
                log = dict(deadline_min=deadline, attempt=attempt + 1, size=size,
                           model_seconds=model_seconds if attempt == 0 else 0.0)
                allocation.calls.append(log)
                answer = _call_backend(solver, session, model, allocation, settings, timings, log, end_at)
                if answer is None:
                    stop = log["status"]
                    break
                stages, rep_upper, expired = _evaluate_answer(
                    problem, bases, model, allocation, answer, timings, cache, seen, log, end_at
                )
                found_rep = min(found_rep, rep_upper)
                if stages is not None:
                    if best_annealed is None or stages.refined.recovery_min < best_annealed.refined.recovery_min:
                        best_annealed = stages
                    if _plan_value(stages) > _plan_value(best):
                        best, source = stages, "AMPLIFY_REFINED"
                if expired:
                    stop = "WALL_TIME_LIMIT"
                if isfinite(found_rep) or stop:
                    break
            if isfinite(found_rep):
                allocation.representative_upper_min = min(high, found_rep)
            elif stop is None:
                # 未発見は探索上の境界だけを動かす。
                allocation.representative_search_floor_min = deadline
            if stop:
                break
        if not requested and stop is None:
            stop = "REPRESENTATIVE_SEARCH_EXHAUSTED"
    return best, source, best_annealed, stop


def solve_deadline_cvrp(problem: CvrpProblem, *, solver=None, settings=None) -> DeadlineSearchResult:
    """指定配分のフロー上界を検証し、任意で Amplify Constraint による締切探索を行う。"""
    return _solve_cvrp(problem, settings or SearchSettings(), solver=solver)


@dataclass
class PreparedCvrp:
    bases: dict[str, BaseRepresentatives]
    allocations: list[SpareAllocation]
    initial: PlanStages
    count: int
    lower: float
    capacity_bound: float
    slot_bound: float | None
    timings: dict[str, float]
    cache: CvrpDPCache


def prepare_cvrp(problem, settings):
    """全方式に共通する代表地点、最大フロー、検証済み初期計画、下界。"""
    if len(problem.candidates) > 44:
        raise ValueError("評価仕様 v1.1 の通信断数は44基までです")
    started = perf_counter()
    timings = dict.fromkeys(("base_representatives", "max_flow", "initial", "lower_bound", "model",
                             "api", "candidate_ranking", "representative_schedule", "dp", "verification",
                             "search_wall", "search_overrun"), 0.0)
    cache = CvrpDPCache(problem, drive_bytes=settings.drive_cache_bytes, route_bytes=settings.route_cache_bytes)
    bases = build_base_representatives(problem)
    timings["base_representatives"] = perf_counter() - started
    eligible = {s: tuple(v.idx for v in problem.vehicles if s in bases[v.base_id].candidates)
                for s in problem.candidates}
    fleet = problem.cfg.fleet
    proxy_earliest = {}
    for v in problem.vehicles:
        times = bases[v.base_id].times
        for i, sensor in enumerate(times.sensor_ids):
            proxy_earliest[sensor, v.idx] = times.first_launch_min[0, i] + times.recovery_offset_min[i]
    step = {v.idx: problem.cfg.drone.hover_min + max(fleet.charge_min, fleet.launch_setup_min)
            for v in problem.vehicles}
    allocations = []
    for spares in _spare_sets(problem):
        capacities = {v.idx: fleet.flights_builtin + (fleet.flights_per_spare if v.idx in spares else 0)
                      for v in problem.vehicles}
        t0 = perf_counter()
        # BFS は入力順に隣接辺をたどる。同点の担当もハッシュ順に依存させない。
        assignment = max_flow_assignment(eligible, capacities, flow_func=edmonds_karp)
        upper = sum(map(len, assignment.values()))
        timings["max_flow"] += perf_counter() - t0
        t0 = perf_counter()
        seeds = [_initial_plan(problem, bases, assignment, spares, timings, cache)]
        if upper:
            balanced = bottleneck_assignment(eligible, proxy_earliest, capacities, step, upper,
                                             flow_func=edmonds_karp)
            if balanced is not None and balanced != assignment:
                seeds.append(_initial_plan(problem, bases, balanced, spares, timings, cache))
        timings["initial"] += perf_counter() - t0
        initial = max(seeds, key=lambda p: (p.refined.recovered, -p.refined.recovery_min))
        representative_seed = min((s.representative for s in seeds
                                   if s.representative and s.representative.recovered == upper),
                                  key=lambda p: p.recovery_min, default=None)
        representative_upper = representative_seed.recovery_min if representative_seed else None
        allocations.append(SpareAllocation(spares, capacities, upper, initial,
                                           representative_seed, representative_upper))

    count = max(a.flow_upper for a in allocations)
    initial = max((a.initial for a in allocations), key=lambda p: (p.refined.recovered, -p.refined.recovery_min))
    t0 = perf_counter()
    capacity_bound, slot_bound = _lower_bounds(problem, eligible, count)
    lower = max(capacity_bound, slot_bound or 0.0)
    timings["lower_bound"] = perf_counter() - t0
    timings["dp_initial"] = timings["dp"]
    return PreparedCvrp(bases, allocations, initial, count, lower, capacity_bound, slot_bound, timings, cache)


def _solve_cvrp(problem, settings, *, solver=None, runner=None):
    started = perf_counter()
    prepared = prepare_cvrp(problem, settings)
    bases, allocations = prepared.bases, prepared.allocations
    initial, count, lower = prepared.initial, prepared.count, prepared.lower
    timings, cache = prepared.timings, prepared.cache
    best, source, best_annealed = initial, "CLASSICAL_INITIAL", None
    if count == 0 or (best.refined.recovered == count and best.refined.recovery_min <= lower + TIME_TOLERANCE):
        reason = "PROVEN_BOUND_MET"
    elif solver is None and runner is None:
        reason = "CLASSICAL_ONLY" if initial.refined.recovered == count else "FLOW_UPPER_UNVERIFIED"
    else:
        best, source, best_annealed, reason = _search(problem, bases, allocations, count, lower, initial,
                                                       settings, solver, timings, cache, runner=runner)
    timings["dp_search"] = timings["dp"] - timings["dp_initial"]
    for allocation in allocations:
        if allocation.stop_reason is None:
            allocation.stop_reason = "BELOW_RECOVERY_TARGET" if allocation.flow_upper < count else reason
    timings["total"] = perf_counter() - started
    return DeadlineSearchResult(best, initial, source, best_annealed, count, best.refined.recovered == count,
                                lower, prepared.capacity_bound, prepared.slot_bound, tuple(allocations),
                                reason, timings, cache.stats())

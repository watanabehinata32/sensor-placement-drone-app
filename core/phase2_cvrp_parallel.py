"""全体の古典探索を続けながら、同時に1件の部分問題型AEを進める。"""
from concurrent.futures import Future
from dataclasses import dataclass, replace
from math import isfinite
from random import Random
from threading import Thread
from time import perf_counter, sleep
from types import MappingProxyType
from uuid import uuid4

from .phase2_cvrp import SearchBudgetExpired, check_search_budget
from .phase2_cvrp_ae import AmplifyDeadlineSolver, IsolatedAmplifySession, WorkerResponse, _error_category
from .phase2_cvrp_deadline import PlanStages, _plan_key
from .phase2_cvrp_hybrid import HybridCheckpoint, HybridResult, Progress, subproblem_objective
from .phase2_cvrp_local import _local_search
from .phase2_cvrp_model import TIME_TOLERANCE, build_deadline_model
from .phase2_cvrp_subproblem import RepresentativeScorer, Subproblem, _verify_seed, evaluate_partial, select_subproblems


def _better(candidate, incumbent):
    a, b = candidate.refined, incumbent.refined
    return a.recovered > b.recovered or (
        a.recovered == b.recovered and a.recovery_min < b.recovery_min - TIME_TOLERANCE
    )


@dataclass(frozen=True)
class DispatchSnapshot:
    instance_id: str
    version: int
    plan: PlanStages
    part: Subproblem
    capacities: tuple[tuple[int, int], ...]
    representative_times: tuple[tuple[str, float | None], ...]

    @classmethod
    def capture(cls, instance_id, version, stages, part, allocation, scorer):
        # 巡回・飛行は既に不変。可変の辞書は投入時に独立した読み取り専用コピーへ変換する。
        routes = MappingProxyType(stages.refined.routes.copy())
        plan = replace(stages, refined=replace(stages.refined, routes=routes), representative=None)
        part = replace(part, orders=MappingProxyType(part.orders.copy()))
        raw_times = ((v, scorer.end(v, route.sensor_order)) for v, route in routes.items())
        times = tuple((v, value if isfinite(value) else None) for v, value in raw_times)
        return cls(instance_id, version, plan, part, tuple(sorted(allocation.capacities.items())), times)

    def log(self):
        return dict(instance_id=self.instance_id, version=self.version,
                    spares=sorted(self.plan.refined.spares), capacities=self.capacities,
                    representative_vehicle_min=dict(self.representative_times),
                    plan={v: dict(order=route.sensor_order, recovery_min=route.last_recovery_min,
                                  return_min=route.return_min, schedule=[
                                      (stop.candidate.launch_id, stop.launch_min, stop.recovery_min, stop.landing_min)
                                      for stop in route.stops
                                  ]) for v, route in self.plan.refined.routes.items()})


def _merge_part(snapshot, instance_id, latest, allocation, problem, count):
    """対象車両の担当センサーの和集合が一致する場合だけ、最新計画向けに作り直す。"""
    if snapshot.instance_id != instance_id:
        return None, "INSTANCE_CHANGED"
    route_map = latest.refined.routes
    if not set(snapshot.part.scope.vehicle_ids).issubset(route_map):
        return None, "VEHICLES_CHANGED"
    if latest.refined.spares != snapshot.plan.refined.spares or latest.refined.spares != allocation.spares:
        return None, "SPARE_CHANGED"
    capacities = dict(snapshot.capacities)
    targets = set(snapshot.part.scope.vehicle_ids)
    if any(capacities.get(v.idx) != allocation.capacities.get(v.idx)
           for v in problem.vehicles if v.vehicle_id in targets):
        return None, "CAPACITY_CHANGED"
    if latest.refined.recovered != count:
        return None, "RECOVERY_COUNT_CHANGED"
    current = {v: route_map[v].sensor_order for v in snapshot.part.orders}
    sensors = {s for order in current.values() for s in order}
    original = {s for order in snapshot.part.orders.values() for s in order}
    if sensors != original or sum(map(len, current.values())) != snapshot.part.count:
        return None, "TARGET_SENSORS_CHANGED"
    return replace(snapshot.part, orders=current), None


def evaluate_reply(problem, snapshot, instance_id, latest, latest_version, allocations, count,
                   response, scorer, cache, timings, log, end_at):
    """同じ応答を投入時計画と、統合条件を満たす最新計画の両方で独立検証する。"""
    if snapshot.instance_id != instance_id:
        log.update(status="INSTANCE_CHANGED", direct_eligible=False, direct_block_reason="INSTANCE_CHANGED",
                   returned=response.returned, rejected=response.rejected, verified=0)
        return latest, None
    allocation = replace(allocations[snapshot.plan.refined.spares], capacities=dict(snapshot.capacities))
    latest_allocation = allocations[latest.refined.spares]
    part = snapshot.part
    merge, merge_reason = _merge_part(snapshot, instance_id, latest, latest_allocation, problem, count)
    outside = {s for v, route in latest.refined.routes.items() if v not in part.orders for s in route.sensor_order}
    log.update(latest_version=latest_version, stale=latest_version != snapshot.version,
               latest_before_min=latest.refined.recovery_min, direct_eligible=merge is not None,
               direct_block_reason=merge_reason, returned=response.returned, rejected=response.rejected,
               execution_seconds=response.execution_seconds, queue_seconds=response.queue_seconds,
               response_seconds=response.response_seconds, engine_version=response.engine_version,
               exact_duplicates=max(0, response.returned - response.rejected - len(response.orders)))

    scored = []
    for orders in response.orders:
        score = scorer.score(orders, part.deadline_min)
        if score is not None:
            scored.append(((score[1], score[0], score[2]), orders))
    scored.sort(key=lambda entry: entry[0])
    incumbent_orders = {v: r.sensor_order for v, r in snapshot.plan.refined.routes.items()}
    best, method = latest, None
    log["precheck_rejected"] = len(response.orders) - len(scored)
    details = []
    verified = direct_verified = duplicates = 0
    seen = set()
    improved_at_dispatch = False
    try:
        for _, orders in scored:
            check_search_budget(end_at)
            key = _plan_key(problem, incumbent_orders | orders, allocation.capacities, allocation.spares)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            standalone, standalone_error = evaluate_partial(
                problem, part, snapshot.plan, orders, allocation, count, scorer, cache, timings, end_at,
            )
            check_search_budget(end_at)
            direct, direct_error = None, merge_reason
            if standalone is not None and _better(standalone, snapshot.plan):
                improved_at_dispatch = True
            prior_best = best
            if standalone is not None and _better(standalone, best):
                best, method = standalone, "STANDALONE"
            try:
                if merge is not None:
                    if not outside.isdisjoint(s for order in orders.values() for s in order):
                        direct_error = "OUTSIDE_OVERLAP"
                    elif snapshot.version == latest_version:
                        direct, direct_error = standalone, standalone_error
                    else:
                        direct, direct_error = evaluate_partial(
                            problem, merge, latest, orders, latest_allocation, count, scorer, cache, timings, end_at,
                        )
                        check_search_budget(end_at)
                if direct is not None and (_better(direct, best) or (
                    best is standalone and best is not prior_best
                    and abs(best.refined.recovery_min - direct.refined.recovery_min) <= TIME_TOLERANCE
                )):
                    best, method = direct, "DIRECT"
            except SearchBudgetExpired:
                direct, direct_error = None, "WALL_TIME_LIMIT"
                raise
            finally:
                verified += standalone is not None or direct is not None
                direct_verified += direct is not None
                details.append(dict(orders=orders, standalone_error=standalone_error, direct_error=direct_error,
                                    standalone_min=standalone.refined.recovery_min if standalone else None,
                                    direct_min=direct.refined.recovery_min if direct else None))
    except SearchBudgetExpired:
        pass
    log.update(status="IMPROVED" if method else "NO_IMPROVEMENT", verified=verified, direct_verified=direct_verified,
               equivalent_duplicates=duplicates, unprocessed=len(scored) - len(details) - duplicates,
               candidates=details, dispatch_improved=improved_at_dispatch, improved=method is not None,
               accepted_method=method, after_min=best.refined.recovery_min,
               improvement_min=latest.refined.recovery_min - best.refined.recovery_min)
    return best, method


class _CallableSession:
    """モック等の注入求解器を、実SDK用ワーカーと同じ非同期境界で扱う。"""

    def __init__(self, solver):
        self.solver = solver
        self.future = None
        self.api_started_at = None
        self.ipc_seconds = self.lifecycle_seconds = 0.0

    def submit(self, model, ms):
        future = Future()
        self.future = future
        self.api_started_at = perf_counter()

        def run():
            try:
                reply = WorkerResponse(self.solver(model, ms), None, None, ms, None, perf_counter())
            except Exception as exc:
                reply = WorkerResponse(None, type(exc).__name__, None, ms, _error_category(exc), perf_counter())
            future.set_result(reply)

        Thread(target=run, daemon=True).start()

    def poll_response(self):
        if self.future.done():
            return self.future.result()
        return None

    def close(self):
        pass


class _ParallelSearch:
    def __init__(self, checkpoint, allocations, cache, timings, solver, started, end_at):
        self.checkpoint = checkpoint
        self.problem = checkpoint.problem
        self.prepared = checkpoint.prepared
        self.allocations = {a.spares: a for a in allocations}
        self.cache, self.timings = cache, timings
        self.started, self.end_at = started, end_at
        self.session = (IsolatedAmplifySession(solver, self.problem, self.prepared.bases)
                        if type(solver) is AmplifyDeadlineSolver else _CallableSession(solver))
        self.scorer = RepresentativeScorer(self.prepared.bases, self.problem.vehicles)
        self.instance_id = uuid4().hex
        self.best = checkpoint.best
        self.version = 0
        self.trace = list(checkpoint.progress)
        self.calls = []
        self.feedback = None
        self.feedback_versions = {}
        self.feedback_count = 0
        self.after_feedback_gain = 0.0
        self.attempts = {}
        self.groups_version = -1
        self.groups = ()
        self.pending = None
        self.next_poll = 0.0
        self.classical_intervals = []
        self.api_intervals = []
        self.classical_started = None
        self.ae_disabled = False
        self.consecutive_errors = 0

    def _relative(self, at):
        return self.checkpoint.charged_seconds + at - self.started

    def _publish(self, plan, source):
        if not _better(plan, self.best):
            return False
        gain = self.best.refined.recovery_min - plan.refined.recovery_min
        self.best = plan
        self.version += 1
        self.trace.append(Progress(self._relative(perf_counter()), plan.refined.recovery_min,
                                   plan.refined.recovered, source, self.version))
        if source == "CLASSICAL_AFTER_FEEDBACK":
            self.after_feedback_gain += gain
        return True

    def classical_update(self, plan):
        source = "CLASSICAL_AFTER_FEEDBACK" if plan.refined.spares in self.feedback_versions else "CLASSICAL"
        self._publish(plan, source)

    def start_classical(self):
        self.classical_started = perf_counter()

    def stop_classical(self):
        if self.classical_started is not None:
            self.classical_intervals.append((self.classical_started, min(perf_counter(), self.end_at)))
            self.classical_started = None

    def service(self, allocation=None):
        now = perf_counter()
        if now >= self.next_poll and now < self.end_at:
            was_classical = self.classical_started is not None
            self.stop_classical()
            try:
                self._poll()
                if self.pending is None and not self.ae_disabled and self.best.refined.recovery_min > (
                    self.prepared.lower + TIME_TOLERANCE
                ):
                    self._dispatch()
            finally:
                self.next_poll = perf_counter() + 0.015
                if was_classical:
                    self.start_classical()
        if allocation is not None and self.feedback is not None and perf_counter() < self.end_at:
            version, plan, log = self.feedback
            if version != self.version:
                log["feedback"] = "SUPERSEDED"
                self.feedback = None
            elif allocation.spares == plan.refined.spares:
                log.update(feedback="USED", feedback_at_seconds=self._relative(perf_counter()))
                self.feedback_versions[allocation.spares] = version
                self.feedback_count += 1
                self.feedback = None
                return plan
        return None

    def _dispatch(self):
        allocation = self.allocations[self.best.refined.spares]
        if self.groups_version != self.version:
            start = perf_counter()
            self.groups = select_subproblems(self.problem, self.prepared.bases, self.best.refined, allocation,
                                           3, self.scorer, self.end_at,
                                           include_unserved=self.checkpoint.settings.include_unserved)
            self.timings["subproblem_selection"] += perf_counter() - start
            self.groups_version = self.version
        if not self.groups:
            return
        part = min(self.groups, key=lambda item: self.attempts.get(item.scope.vehicle_ids, 0))
        ids = part.scope.vehicle_ids
        self.attempts[ids] = self.attempts.get(ids, 0) + 1
        snapshot = DispatchSnapshot.capture(self.instance_id, self.version, self.best, part, allocation, self.scorer)
        start = perf_counter()
        search = self.checkpoint.settings.search
        objective = subproblem_objective(search)
        model = build_deadline_model(self.problem, self.prepared.bases, allocation.capacities, part.count,
                                     part.deadline_min, objective=objective, scope=part.scope,
                                     square_delta_min=search.square_delta_min)
        _verify_seed(model, part)
        size = model.size()
        self.timings["model"] += perf_counter() - start
        remaining = int((self.end_at - perf_counter()) * 1000)
        if remaining < 1:
            return
        ms = min(self.checkpoint.settings.search.solver_ms, remaining)
        issued = perf_counter()
        log = dict(vehicle_ids=ids, sensor_ids=part.scope.sensor_ids, local_recovery_count=part.count,
                   deadline_min=part.deadline_min, snapshot=snapshot.log(), size=size,
                   before_min=snapshot.plan.refined.recovery_min, solver_limit_ms=ms,
                   started_at_seconds=self._relative(issued), improved=False, improvement_min=0.0)
        self.calls.append(log)
        try:
            if isinstance(self.session, IsolatedAmplifySession):
                self.session.submit(dict(snapshot.capacities), part.count, part.deadline_min, objective,
                                    ms, self.end_at, scope=part.scope, square_delta_min=search.square_delta_min)
            else:
                self.session.submit(model, ms)
        except TimeoutError:
            log.update(status="WALL_TIME_LIMIT", remote_job_status="NOT_DISPATCHED")
        except (OSError, RuntimeError) as exc:
            log.update(status="BACKEND_ERROR", error_type=type(exc).__name__)
            self.ae_disabled = True
        else:
            self.pending = snapshot, log, issued

    def _poll(self, *, finishing=False):
        if self.pending is None:
            return
        snapshot, log, issued = self.pending
        try:
            reply = self.session.poll_response()
        except (EOFError, OSError) as exc:
            reply = WorkerResponse(None, type(exc).__name__, None, None, "WORKER_CONNECTION")
            self.ae_disabled = True
        if reply is None and not finishing:
            return
        received = perf_counter()
        self.pending = None
        api_start = self.session.api_started_at
        api_end = reply.api_finished_at if reply else None
        log["wall_seconds"] = max(0, (api_end if api_end is not None else min(received, self.end_at)) - issued)
        self.timings["api"] += log["wall_seconds"]
        if api_start is not None:
            until = min(self.end_at, api_end if api_end is not None else received)
            if until > api_start:
                self.api_intervals.append((api_start, until))
            log.update(api_started_at_seconds=self._relative(api_start),
                       api_finished_at_seconds=self._relative(api_end) if api_end is not None else None)
        if reply is None:
            log.update(status="WALL_TIME_LIMIT", remote_job_status="UNKNOWN")
            return
        log.update(worker_model_seconds=reply.model_seconds,
                   response_received_at_seconds=self._relative(received))
        if reply.solver_ms is not None:
            log["solver_limit_ms"] = reply.solver_ms
        if reply.error_type is not None:
            log.update(status="BACKEND_ERROR", error_type=reply.error_type, error_category=reply.error_category)
            self.consecutive_errors += 1
            if (reply.error_category in {"AUTHENTICATION", "RATE_OR_QUOTA"}
                    or self.consecutive_errors >= max(1, len(self.groups))):
                self.ae_disabled = True
            return
        if reply.answer is None:
            log.update(status="WALL_TIME_LIMIT", remote_job_status="NOT_DISPATCHED")
            return
        self.consecutive_errors = 0
        if finishing or received >= self.end_at:
            log.update(status="REPLY_AT_LIMIT", returned=reply.answer.returned, rejected=reply.answer.rejected,
                       verified=0, execution_seconds=reply.answer.execution_seconds,
                       queue_seconds=reply.answer.queue_seconds, response_seconds=reply.answer.response_seconds)
            return
        dp_start = self.timings["dp"]
        candidate, method = evaluate_reply(
            self.problem, snapshot, self.instance_id, self.best, self.version, self.allocations,
            self.prepared.count, reply.answer, self.scorer, self.cache, self.timings, log, self.end_at,
        )
        log["dp_seconds"] = self.timings["dp"] - dp_start
        if method and self._publish(candidate, "AE_" + method):
            if self.feedback is not None:
                self.feedback[2]["feedback"] = "SUPERSEDED"
            log.update(accepted_version=self.version, feedback="PENDING")
            self.feedback = self.version, candidate, log

    def finish(self):
        self.stop_classical()
        try:
            self._poll(finishing=True)
        finally:
            self.session.close()
        if self.feedback is not None:
            self.feedback[2]["feedback"] = "NOT_USED_BEFORE_STOP"
        self.timings["ipc"] = self.session.ipc_seconds
        self.timings["ae_worker_lifecycle"] = self.session.lifecycle_seconds

    def overlap_seconds(self):
        return sum(max(0, min(end, right) - max(start, left))
                   for start, end in self.api_intervals for left, right in self.classical_intervals)


def continue_parallel_cvrp(checkpoint: HybridCheckpoint, *, solver) -> HybridResult:
    """10秒の共通計画を起点に、全予備配分の古典探索と単一AEジョブを並行する。"""
    if solver is None:
        raise ValueError("並行実験にはAE求解器が必要です")
    started = perf_counter()
    prepared, problem = checkpoint.prepared, checkpoint.problem
    settings = checkpoint.settings.search
    end_at = started + max(0, settings.search_seconds - checkpoint.charged_seconds)
    allocations = [replace(a, local_stats=a.local_stats.copy()) for a in prepared.allocations]
    cache = prepared.cache.fork()
    timings = dict(prepared.timings, subproblem_selection=0.0)
    search = _ParallelSearch(checkpoint, allocations, cache, timings, solver, started, end_at)
    rng = Random()
    rng.setstate(checkpoint.rng_state)
    try:
        if checkpoint.best.refined.recovered != prepared.count:
            stop = "FLOW_UPPER_UNVERIFIED"
        elif checkpoint.best.refined.recovery_min <= prepared.lower + TIME_TOLERANCE:
            stop = "PROVEN_BOUND_MET"
        else:
            search.start_classical()
            _, _, _, stop = _local_search(
                problem, prepared.bases, allocations, prepared.count, prepared.lower, checkpoint.best,
                settings, None, timings, cache, None, end_at, rng=rng, on_best=search.classical_update,
                resume=True, service=search.service,
            )
            search.stop_classical()
            if stop != "PROVEN_BOUND_MET":
                # 近傍を使い切った場合も求解を受け付け、改善解が届けば古典探索を再開する。
                while perf_counter() < end_at and not (search.ae_disabled and search.pending is None):
                    search.service()
                    if search.feedback is not None:
                        search.start_classical()
                        _, _, _, stop = _local_search(
                            problem, prepared.bases, allocations, prepared.count, prepared.lower, search.best,
                            settings, None, timings, cache, None, end_at, rng=rng, on_best=search.classical_update,
                            resume=True, service=search.service,
                        )
                        search.stop_classical()
                    if search.best.refined.recovery_min <= prepared.lower + TIME_TOLERANCE:
                        stop = "PROVEN_BOUND_MET"
                        break
                    if search.pending is None and not search.groups:
                        break
                    sleep(min(0.015, max(0, end_at - perf_counter())))
                if perf_counter() >= end_at:
                    stop = "WALL_TIME_LIMIT"
    except SearchBudgetExpired:
        stop = "WALL_TIME_LIMIT"
    finally:
        search.finish()
    for allocation in allocations:
        if allocation.spares == search.best.refined.spares:
            allocation.best_searched = search.best
    continuation = perf_counter() - started
    search_wall = checkpoint.warmup_wall_seconds + continuation
    active = sum(max(0.0, end - start) for start, end in search.classical_intervals)
    timings.update(warmup_wall=checkpoint.warmup_wall_seconds, continuation_wall=continuation,
                   charged_warmup=checkpoint.charged_seconds, search_wall=search_wall,
                   search_overrun=max(0, search_wall - settings.search_seconds),
                   initial_setup=checkpoint.setup_wall_seconds, total=checkpoint.setup_wall_seconds + search_wall,
                   dp_search=timings["dp"] - timings["dp_initial"],
                   dp_after_warmup=timings["dp"] - prepared.timings["dp"],
                   classical_after_warmup=active, classical_active=checkpoint.warmup_wall_seconds + active,
                   ae_classical_overlap=search.overlap_seconds(), feedback_count=search.feedback_count,
                   classical_after_feedback_gain_min=search.after_feedback_gain)
    return HybridResult(search.best, tuple(search.trace), tuple(search.calls), stop, timings, cache.stats(),
                        {a.spares: a.best_searched or a.initial for a in allocations})

"""共通の古典局所探索から、全体探索または部分問題探索を続ける。"""
from dataclasses import dataclass, replace
from math import isfinite
from random import Random
from time import perf_counter

from .phase2_cvrp import CvrpProblem, SearchBudgetExpired
from .phase2_cvrp_ae import AmplifyDeadlineSolver, IsolatedAmplifySession
from .phase2_cvrp_deadline import PlanStages, PreparedCvrp, SearchSettings, prepare_cvrp
from .phase2_cvrp_local import _local_search
from .phase2_cvrp_model import TIME_TOLERANCE
from .phase2_cvrp_subproblem import RepresentativeScorer, select_subproblems, solve_subproblem


def subproblem_objective(search):
    """部分問題 AE の目的。sqsum を指定したときだけ 2 乗和、それ以外は従来どおり 1 乗和（sum）。"""
    return "sqsum" if search.objective == "sqsum" else "sum"


@dataclass(frozen=True)
class HybridSettings:
    search: SearchSettings = SearchSettings()
    warmup_seconds: float = 10.0
    classical_slice_seconds: float = 0.75
    include_unserved: bool = False

    def __post_init__(self):
        if not isfinite(self.warmup_seconds) or not 0 <= self.warmup_seconds <= self.search.search_seconds:
            raise ValueError("古典局所探索の初回予算が不正です")
        if not isfinite(self.classical_slice_seconds) or self.classical_slice_seconds <= 0:
            raise ValueError("古典部分探索の区切り時間が不正です")


@dataclass(frozen=True)
class Progress:
    at_seconds: float
    recovery_min: float
    recovered: int
    source: str = "CLASSICAL"
    version: int | None = None


@dataclass(frozen=True)
class HybridCheckpoint:
    problem: CvrpProblem
    prepared: PreparedCvrp
    settings: HybridSettings
    best: PlanStages
    seed: int
    rng_state: tuple
    progress: tuple[Progress, ...]
    setup_wall_seconds: float
    warmup_wall_seconds: float

    @property
    def charged_seconds(self):
        return max(self.settings.warmup_seconds, self.warmup_wall_seconds)


@dataclass(frozen=True)
class HybridResult:
    best: PlanStages
    progress: tuple[Progress, ...]
    calls: tuple[dict, ...]
    stop_reason: str
    seconds: dict[str, float]
    cache_stats: dict[str, dict[str, int]]
    allocation_plans: dict[frozenset[int], PlanStages]


def prepare_hybrid_checkpoint(problem: CvrpProblem, *, settings=None, seed=0) -> HybridCheckpoint:
    """1回の準備と古典局所探索で、全比較方式の共通の検証済み計画を確定する。"""
    settings = settings or HybridSettings()
    before = perf_counter()
    prepared = prepare_cvrp(problem, settings.search)
    start = perf_counter()
    rng = Random(seed)
    trace = [Progress(0, prepared.initial.refined.recovery_min, prepared.initial.refined.recovered, "INITIAL")]

    def record(stages):
        trace.append(Progress(perf_counter() - start, stages.refined.recovery_min, stages.refined.recovered))

    best, _, _, _ = _local_search(
        problem, prepared.bases, prepared.allocations, prepared.count, prepared.lower, prepared.initial,
        settings.search, None, prepared.timings, prepared.cache, None, start + settings.warmup_seconds,
        rng=rng, on_best=record,
    )
    return HybridCheckpoint(problem, prepared, settings, best, seed, rng.getstate(),
                            tuple(trace), start - before, perf_counter() - start)


def continue_hybrid_cvrp(checkpoint: HybridCheckpoint, *, group_size=None, solver=None,
                         solver_ms=None) -> HybridResult:
    """同じチェックポイントから全体古典探索、部分古典探索、部分AEを実行する。"""
    if group_size not in (None, 2, 3) or (group_size is None and solver is not None):
        raise ValueError("部分問題の車両数は2または3です")
    started = perf_counter()
    settings = checkpoint.settings
    search = replace(settings.search, objective=subproblem_objective(settings.search),
                     solver_ms=settings.search.solver_ms if solver_ms is None else solver_ms)
    end_at = started + max(0, search.search_seconds - checkpoint.charged_seconds)
    prepared = checkpoint.prepared
    problem = checkpoint.problem
    cache = prepared.cache.fork()
    timings = prepared.timings.copy()
    allocations = [replace(a, local_stats=a.local_stats.copy()) for a in prepared.allocations]
    trace = list(checkpoint.progress)
    calls = []
    rng = Random()
    rng.setstate(checkpoint.rng_state)

    def record(stages):
        source = "AE" if solver is not None else "CLASSICAL"
        trace.append(Progress(checkpoint.charged_seconds + perf_counter() - started,
                              stages.refined.recovery_min, stages.refined.recovered, source))

    best = checkpoint.best
    if best.refined.recovered < prepared.count:
        stop = "FLOW_UPPER_UNVERIFIED"
    elif best.refined.recovery_min <= prepared.lower + TIME_TOLERANCE:
        stop = "PROVEN_BOUND_MET"
    elif group_size is None:
        best, _, _, stop = _local_search(
            problem, prepared.bases, allocations, prepared.count, prepared.lower, best,
            search, None, timings, cache, None, end_at, rng=rng, on_best=record, resume=True,
        )
    else:
        allocation = next(a for a in allocations if a.spares == best.refined.spares)
        session = (IsolatedAmplifySession(solver, problem, prepared.bases)
                   if type(solver) is AmplifyDeadlineSolver else None)
        try:
            best, stop = _search_subproblems(
                checkpoint, group_size, search, allocation, best, solver, session, cache,
                timings, calls, rng, started, end_at, record,
            )
        finally:
            if session is not None:
                session.close()
                timings["ipc"] = session.ipc_seconds
                timings["ae_worker_lifecycle"] = session.lifecycle_seconds
        allocation.best_searched = best

    continuation_wall = perf_counter() - started
    search_wall = checkpoint.warmup_wall_seconds + continuation_wall
    timings.update(warmup_wall=checkpoint.warmup_wall_seconds, continuation_wall=continuation_wall,
                   charged_warmup=checkpoint.charged_seconds, search_wall=search_wall,
                   search_overrun=max(0.0, search_wall - search.search_seconds),
                   initial_setup=checkpoint.setup_wall_seconds, total=checkpoint.setup_wall_seconds + search_wall,
                   dp_search=timings["dp"] - timings["dp_initial"],
                   dp_after_warmup=timings["dp"] - prepared.timings["dp"])
    return HybridResult(best, tuple(trace), tuple(calls), stop, timings, cache.stats(),
                        {a.spares: a.best_searched or a.initial for a in allocations})


def _search_subproblems(checkpoint, group_size, settings, allocation, best, solver, session, cache,
                        timings, calls, rng, started, end_at, record):
    problem, prepared = checkpoint.problem, checkpoint.prepared
    scorer = RepresentativeScorer(prepared.bases, problem.vehicles)
    selection_seconds = 0.0
    groups = ()
    attempts_by_group = {}
    backend_errors = 0
    stop = "WALL_TIME_LIMIT"
    try:
        while perf_counter() < end_at:
            if best.refined.recovery_min <= prepared.lower + TIME_TOLERANCE:
                stop = "PROVEN_BOUND_MET"
                break
            if not groups:
                start = perf_counter()
                groups = select_subproblems(problem, prepared.bases, best.refined, allocation, group_size, scorer,
                                           end_at, include_unserved=checkpoint.settings.include_unserved)
                selection_seconds += perf_counter() - start
                if not groups:
                    stop = "NO_REPRESENTATIVE_SUBPROBLEM"
                    break
            part = min(groups, key=lambda group: attempts_by_group.get(group.scope.vehicle_ids, 0))
            ids = part.scope.vehicle_ids
            attempts_by_group[ids] = attempts_by_group.get(ids, 0) + 1
            log = dict(vehicle_ids=part.scope.vehicle_ids, sensor_ids=part.scope.sensor_ids,
                       local_recovery_count=part.count, deadline_min=part.deadline_min,
                       partner_gain_min=part.partner_gain_min, before_min=best.refined.recovery_min, after_min=best.refined.recovery_min,
                       improved=False, improvement_min=0.0, changed_orders={},
                       started_at_seconds=checkpoint.charged_seconds + perf_counter() - started)
            calls.append(log)
            previous_dp = timings["dp"]
            new = solve_subproblem(problem, prepared.bases, part, allocation, best, prepared.count,
                                   scorer, settings, solver, session, cache, timings, log, end_at, rng=rng,
                                   classical_slice_seconds=checkpoint.settings.classical_slice_seconds)
            log.update(dp_seconds=timings["dp"] - previous_dp,
                       ended_at_seconds=checkpoint.charged_seconds + perf_counter() - started)
            if log["status"] == "WALL_TIME_LIMIT":
                break
            backend_errors = backend_errors + 1 if log["status"] == "BACKEND_ERROR" else 0
            if backend_errors >= len(groups):
                stop = "BACKEND_ERROR"
                break
            if new is not best:
                if log["improved"]:
                    attempts_by_group.clear()
                best = new
                record(best)
                groups = ()
    except SearchBudgetExpired:
        pass
    finally:
        timings["subproblem_selection"] = selection_seconds
    return best, stop

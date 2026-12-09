"""代表地点で最大回復時刻を直接最小化するハイブリッドCVRP。"""
from functools import partial
from math import isfinite
from time import perf_counter

from .phase2_cvrp import CvrpProblem
from .phase2_cvrp_deadline import (
    DeadlineSearchResult,
    SearchSettings,
    _call_backend,
    _evaluate_answer,
    _plan_value,
    _solve_cvrp,
)
from .phase2_cvrp_model import TIME_TOLERANCE, build_direct_model


def solve_direct_cvrp(problem: CvrpProblem, *, solver=None, settings=None, delta=1.0) -> DeadlineSearchResult:
    """最大回復数と全候補DPを共通化し、時刻刻み delta（分）で直接求解する。"""
    if not isfinite(delta) or delta <= 0:
        raise ValueError("量子化幅は正の有限値を指定してください")
    runner = partial(_direct_search, delta=delta) if solver is not None else None
    return _solve_cvrp(problem, settings or SearchSettings(), solver=solver, runner=runner)


def _direct_search(problem, bases, allocations, count, lower, initial, settings, solver, timings,
                   cache, session, end_at, *, delta):
    best = initial
    best_annealed = None
    seen = {}
    active = []
    for allocation in allocations:
        if allocation.flow_upper < count:
            allocation.stop_reason = "BELOW_RECOVERY_TARGET"
        elif allocation.representative_upper_min is None:
            allocation.stop_reason = "REPRESENTATIVE_UPPER_UNVERIFIED"
        else:
            active.append(allocation)

    def priority(allocation):
        stages = allocation.best_searched or allocation.initial
        return stages.refined.recovery_min, tuple(sorted(allocation.spares))

    stop = "REPRESENTATIVE_SEARCH_EXHAUSTED"
    round_number = 0
    while active:
        round_number += 1
        answered = False
        for allocation in sorted(active, key=priority):
            if best.refined.recovered == count and best.refined.recovery_min <= lower + TIME_TOLERANCE:
                stop = "PROVEN_BOUND_MET"
                break
            if end_at - perf_counter() < 0.001:
                stop = "WALL_TIME_LIMIT"
                break
            upper = allocation.representative_upper_min
            started = perf_counter()
            model = build_direct_model(problem, bases, allocation.capacities, count, lower, upper, delta=delta)
            size = model.size()
            model_seconds = perf_counter() - started
            timings["model"] += model_seconds
            grid = model.time_grid
            log = dict(round=round_number, size=size, model_seconds=model_seconds,
                       representative_input_ub_min=upper, delta_min=delta,
                       lower_tick=grid.lower_tick, upper_tick=grid.upper_tick, time_bits=grid.bit_count)
            allocation.calls.append(log)
            answer = _call_backend(solver, session, model, allocation, settings, timings, log, end_at,
                                   direct_bounds=(lower, upper, delta))
            if answer is None:
                if log["status"] == "WALL_TIME_LIMIT":
                    stop = "WALL_TIME_LIMIT"
                    break
                # 1配分でSDKエラーが起きても、残りの配分は同じ予算内で試す。
                continue
            answered = True
            stages, rep_upper, expired = _evaluate_answer(
                problem, bases, model, allocation, answer, timings, cache, seen, log, end_at
            )
            allocation.representative_upper_min = min(upper, rep_upper)
            if stages is not None:
                incumbent = allocation.best_searched or allocation.initial
                if _plan_value(stages) > _plan_value(incumbent):
                    allocation.best_searched = stages
                if best_annealed is None or _plan_value(stages) > _plan_value(best_annealed):
                    best_annealed = stages
                if _plan_value(stages) > _plan_value(best):
                    best = stages
            if expired:
                stop = "WALL_TIME_LIMIT"
                break
        else:
            # 応答を1件も受け取れないラウンドの後は、同じ障害での反復を避ける。
            if not answered:
                stop = "BACKEND_ERROR"
                break
            continue
        break
    source = "CLASSICAL_INITIAL" if best is initial else "AMPLIFY_REFINED"
    return best, source, best_annealed, stop

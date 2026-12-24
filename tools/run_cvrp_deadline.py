"""EVALUATION.md v1.1のハイブリッドCVRPを測り、JSONで記録する。"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import amplify

from check_cvrp_v01 import INPUTS, ROOT, SAMPLE_UNREACHABLE, TERRITORY_FILE, load_problem
from core.phase2_cvrp_ae import AmplifyDeadlineSolver, check_constraint_account, check_constraint_sdk
from core.phase2_cvrp_deadline import SearchSettings, _bounded_call, solve_deadline_cvrp
from core.phase2_cvrp_direct import solve_direct_cvrp
from core.phase2_cvrp_local import solve_local_cvrp
from core.phase2_cvrp_model import build_base_representatives, build_deadline_model, build_direct_model
from core.territory import load_territory_file
from server.settings import amplify_token

CASES = ("sample", "8", "16", "24", "32", "40", "44")


def _plan_summary(plan, problem):
    if plan is None:
        return None
    return dict(
        recovered=plan.recovered, recovery_min=plan.recovery_min, return_min=plan.return_min,
        spare_vehicle_ids=[v.vehicle_id for v in problem.vehicles if v.idx in plan.spares],
        violations=[],
        orders={vehicle_id: list(route.sensor_order) for vehicle_id, route in plan.routes.items()},
        schedule={
            vehicle_id: [{
                "sensor": s.candidate.sensor_id, "launch_id": s.candidate.launch_id,
                "launch_min": s.launch_min, "recovery_min": s.recovery_min, "landing_min": s.landing_min,
            } for s in route.stops]
            for vehicle_id, route in plan.routes.items()
        },
    )


def _stage_summary(stages, problem):
    if stages is None:
        return None
    return dict(representative=_plan_summary(stages.representative, problem),
                refined=_plan_summary(stages.refined, problem), solver_time_min=stages.solver_time_min)


def _available_total(calls, key):
    values = [call[key] for call in calls if call.get(key) is not None]
    return sum(values) if values else None


def _trial(case, trial, settings, solver, *, direct_delta=None, local_seed=None, territory=None):
    started = perf_counter()
    problem = load_problem(case, territory)
    pre_seconds = perf_counter() - started
    expected_unreachable = SAMPLE_UNREACHABLE if case == "sample" else set()
    if set(problem.unreachable_sensor_ids) != expected_unreachable:
        raise RuntimeError(f"{case}: 評価仕様と到達可能性が一致しません")
    if local_seed is not None:
        outcome = solve_local_cvrp(problem, settings=settings, seed=local_seed)
    elif direct_delta is not None:
        outcome = solve_direct_cvrp(problem, settings=settings, solver=solver, delta=direct_delta)
    else:
        outcome = solve_deadline_cvrp(problem, settings=settings, solver=solver)
    wall = perf_counter() - started

    # オフラインでも同じ定式化の規模を計測する。求解壁時計とは別に記録する。
    started_profile = perf_counter()
    bases = build_base_representatives(problem)
    counts = {b: len(data.candidates) for b, data in bases.items()}
    profiles = []
    if outcome.recovery_upper_bound and local_seed is None:
        for a in outcome.allocations:
            if a.flow_upper != outcome.recovery_upper_bound or a.representative_upper_min is None:
                continue
            t0 = perf_counter()
            if direct_delta is None:
                model = build_deadline_model(problem, bases, a.capacities, a.flow_upper,
                                             a.representative_upper_min, objective=settings.objective,
                                             square_delta_min=settings.square_delta_min)
            else:
                model = build_direct_model(problem, bases, a.capacities, a.flow_upper, outcome.proven_lower_min,
                                           a.representative_upper_min, delta=direct_delta)
            size = model.size()
            profiles.append(dict(spares=sorted(a.spares), seconds=perf_counter() - t0, **size))
    profile_seconds = perf_counter() - started_profile
    calls = [call for a in outcome.allocations for call in a.calls]
    after = outcome.best.refined.recovery_min
    initial = outcome.initial_best.refined.recovery_min
    annealed = outcome.best_annealed
    dp_cache = outcome.cache_stats
    for stats in dp_cache.values():
        lookups = stats["hits"] + stats["misses"]
        stats["hit_rate"] = stats["hits"] / lookups if lookups else None
    candidate_metrics = {key: sum(call.get(key, 0) for call in calls) for key in (
        "returned", "rejected", "exact_duplicates", "equivalent_duplicates", "reused_verified",
        "verified", "precheck_rejected", "representative_rejected", "refined_rejected", "unprocessed",
    )}
    rss_unit = 1 if sys.platform == "darwin" else 1024
    peak_rss = dict(parent=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_unit,
                    children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * rss_unit)
    return dict(
        case=case, trial=trial, local_seed=local_seed,
        comm_down=len(problem.candidates), reachable=len(problem.representatives),
        candidate_pairs=sum(len(pool) for pool in problem.candidates.values()),
        representatives_by_base=counts, offline_model_profiles=profiles, profile_seconds=profile_seconds,
        recovery_upper=outcome.recovery_upper_bound, max_recovery_proven=outcome.max_recovery_proven,
        full_time_proven=outcome.full_time_proven,
        representative_time_proven=outcome.recovery_upper_bound == 0,
        lower_min=outcome.proven_lower_min, capacity_lower_min=outcome.capacity_lower_min,
        slot_flow_lower_min=outcome.slot_flow_lower_min,
        full_candidate_gap_min=after - outcome.proven_lower_min if outcome.max_recovery_proven else None,
        best=_stage_summary(outcome.best, problem), best_source=outcome.best_source,
        initial=_stage_summary(outcome.initial_best, problem),
        best_annealed=_stage_summary(annealed, problem),
        annealing_then_dp_improvement_min=initial - annealed.refined.recovery_min if annealed else None,
        annealed_dp_improvement_min=(annealed.representative.recovery_min - annealed.refined.recovery_min
                                     if annealed else None),
        allocations=[dict(
            spare_vehicle_ids=[v.vehicle_id for v in problem.vehicles if v.idx in a.spares],
            flow_upper=a.flow_upper, initial=_stage_summary(a.initial, problem),
            initial_representative_ub=_plan_summary(a.initial_representative_upper, problem),
            representative_ub_min=a.representative_upper_min, search_floor_min=a.representative_search_floor_min,
            stop_reason=a.stop_reason, calls=a.calls, best_searched=_stage_summary(a.best_searched, problem),
            local_stats=a.local_stats,
        ) for a in outcome.allocations],
        solve_calls=len(calls), verified_calls=sum(c["status"] == "FOUND" for c in calls),
        feasible_call_rate=(sum(c["status"] == "FOUND" for c in calls) / len(calls) if calls else None),
        stop_reason=outcome.stop_reason, dp_cache=dp_cache, candidates=candidate_metrics,
        process_peak_rss_bytes=peak_rss,
        seconds=dict(preprocessing=pre_seconds, wall=wall, **outcome.seconds,
                     engine=_available_total(calls, "execution_seconds"),
                     queue=_available_total(calls, "queue_seconds"),
                     response=_available_total(calls, "response_seconds")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--backend", choices=("classical", "local", "amplify"), default="classical")
    parser.add_argument("--objective", choices=("feasibility", "sum", "sqsum", "direct"), default="feasibility")
    parser.add_argument("--territory", action="store_true", help="拠点ごとの担当範囲（data/territories.json）で限定する")
    parser.add_argument("--square-delta-min", type=float, default=1.0, help="sqsum の τ[v] の量子化幅（分）")
    parser.add_argument("--delta-min", type=float, default=1.0)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-deadlines", type=int, default=16)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--search-seconds", type=float, default=60)
    parser.add_argument("--solver-ms", type=int, default=3000)
    parser.add_argument("--resolution-min", type=float, default=1.0)
    parser.add_argument("--out")
    args = parser.parse_args()
    direct_delta = args.delta_min if args.objective == "direct" else None
    territory = load_territory_file(TERRITORY_FILE) if args.territory else None
    deadline_objective = "feasibility" if direct_delta is not None else args.objective
    settings = SearchSettings(deadline_objective, args.max_deadlines, args.retries, args.search_seconds,
                              args.solver_ms, args.resolution_min, square_delta_min=args.square_delta_min)
    trials = args.trials if args.trials is not None else (5 if args.backend in ("amplify", "local") else 1)
    if trials < 1:
        parser.error("--trials は1以上を指定してください")

    account = "NOT_REQUESTED"
    solver = None
    if args.backend == "amplify":
        token = amplify_token()
        if not token:
            account = "TOKEN_MISSING"
        else:
            try:
                account = _bounded_call(lambda _, ms: check_constraint_account(token, ms), None, 1000, 30)
            except Exception as exc:
                # サービス側のメッセージに資格情報が含まれる場合がある。型だけを記録する。
                account = f"PROBE_FAILED:{type(exc).__name__}"
            if account == "SUCCESS":
                solver = AmplifyDeadlineSolver(token)
        if solver is None:
            print(f"Amplify AE未実施 ({account})。古典初期解とモデル規模を記録します。", file=sys.stderr)
    cases = CASES if args.case == "all" else (args.case,)
    effective_backend = "amplify" if solver else ("local" if args.backend == "local" else "classical")
    result = dict(
        evaluation_version="v1.1", backend_requested=args.backend,
        backend_effective=effective_backend, account_check=account,
        sdk=amplify.__version__, sdk_constraint_check=check_constraint_sdk(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        environment=platform.platform(), python=platform.python_version(),
        seed=args.seed if args.backend == "local" else None,
        settings={**asdict(settings), "objective": args.objective, "delta_min": direct_delta}, input_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest()
                                              for name in INPUTS},
        territory=territory,
        trials=[_trial(case, trial + 1, settings, solver, direct_delta=direct_delta, territory=territory,
                       local_seed=args.seed + trial if args.backend == "local" else None)
                for case in cases for trial in range(trials if effective_backend != "classical" else 1)],
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()

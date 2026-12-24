"""同一の10秒チェックポイントからCVRP v0.4の5条件を計測する。"""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import mean, median, stdev
import subprocess
import sys
from time import perf_counter

import amplify

from check_cvrp_v01 import INPUTS, ROOT, SAMPLE_UNREACHABLE, TERRITORY_FILE, load_problem
from core.phase2_cvrp_ae import AmplifyDeadlineSolver, check_constraint_account
from core.phase2_cvrp_deadline import SearchSettings, _bounded_call, verify_cvrp_routes
from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
from core.phase2_cvrp_model import TIME_TOLERANCE
from run_cvrp_deadline import CASES, _plan_summary
from core.territory import load_territory_file
from server.settings import amplify_token

MODES = {"A": (None, False), "B": (2, True), "C": (3, True), "D2": (2, False), "D3": (3, False)}
CHECKPOINT_SECONDS = (5, 10, 20, 30, 60)



TERRITORY = None  # --territory のとき担当範囲の定義（core.territory.load_territory_file の辞書）

def _write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _verified(plan, problem, count):
    violations, _ = verify_cvrp_routes(problem, plan.routes, plan.spares, count)
    return _plan_summary(plan, problem) | {"violations": violations}


def _write_checkpoint(out, case, seed, checkpoint, preprocessing):
    problem, prepared = checkpoint.problem, checkpoint.prepared
    packet = {
        "case": case, "seed": seed, "recovery_upper": prepared.count, "proven_lower_min": prepared.lower,
        "preprocessing_seconds": preprocessing, "initial_setup_seconds": checkpoint.setup_wall_seconds,
        "warmup_wall_seconds": checkpoint.warmup_wall_seconds, "charged_warmup_seconds": checkpoint.charged_seconds,
        "initial": _verified(prepared.initial.refined, problem, prepared.count),
        "common": _verified(checkpoint.best.refined, problem, prepared.count),
        "progress": [asdict(event) for event in checkpoint.progress],
        "allocation_plans": [{
            "spares": sorted(a.spares), "capacities": a.capacities, "flow_upper": a.flow_upper,
            "initial": _verified(a.initial.refined, problem, a.initial.refined.recovered),
            "warmup": _verified((a.best_searched or a.initial).refined, problem,
                                (a.best_searched or a.initial).refined.recovered),
        } for a in prepared.allocations],
        "cache": prepared.cache.stats(),
    }
    if packet["initial"]["violations"] or packet["common"]["violations"]:
        raise RuntimeError("共通の初期計画が独立検証を満たしません")
    path = out / f"{case}-{seed}-checkpoint.json"
    _write_json(path, packet)
    return sha256(path.read_bytes()).hexdigest()


def _measure(out, case, seed, mode, checkpoint, checkpoint_sha, preprocessing, solver, *, solver_ms=None):
    group, anneal = MODES[mode]
    result = continue_hybrid_cvrp(checkpoint, group_size=group, solver=solver if anneal else None,
                                  solver_ms=solver_ms)
    label = f"{mode}-10s" if solver_ms == 10000 else mode
    packet = _pack_result(case, seed, label, checkpoint, checkpoint_sha, preprocessing, result,
                          group=group, anneal=anneal)
    _write_json(out / f"{case}-{seed}-{label}.json", packet)
    print(case, seed, label, round(packet["final_min"], 4), packet["ae_calls"],
          packet["subproblem_improvements"], packet["stop_reason"], flush=True)
    return packet



def _pack_result(case, seed, label, checkpoint, checkpoint_sha, preprocessing, result, *, group, anneal):
    problem, prepared = checkpoint.problem, checkpoint.prepared
    final = _verified(result.best.refined, problem, prepared.count)
    if final["violations"]:
        raise RuntimeError("最終計画が独立検証を満たしません")
    initial_min = prepared.initial.refined.recovery_min
    checkpoint_min = checkpoint.best.refined.recovery_min
    times = checkpoint.best.refined.routes
    changes = {v: dict(before=times[v].sensor_order, after=r.sensor_order)
               for v, r in result.best.refined.routes.items() if times[v].sensor_order != r.sensor_order}
    wall = result.seconds | {"preprocessing": preprocessing, "total_including_preprocessing": (
        result.seconds["total"] + preprocessing
    )}
    budget = checkpoint.settings.search.search_seconds
    milestones = {str(sec): next((asdict(p) for p in reversed(result.progress) if p.at_seconds <= sec), None)
                  for sec in CHECKPOINT_SECONDS if sec <= budget}
    calls = result.calls
    return dict(
        case=case, seed=seed, method=label, group_size=group, checkpoint_sha256=checkpoint_sha,
        comm_down=len(problem.candidates), recovery_upper=prepared.count, recovered=final["recovered"],
        initial_min=initial_min, checkpoint_min=checkpoint_min, final_min=final["recovery_min"],
        after_warmup_gain_min=checkpoint_min - final["recovery_min"], final_plan=final, changed_orders=changes,
        stop_reason=result.stop_reason, violations=final["violations"],
        milestones=milestones, progress=[asdict(event) for event in result.progress], seconds=wall,
        cache=result.cache_stats, subproblems=calls,
        allocation_plans=[dict(spares=sorted(spares), plan=_plan_summary(stages.refined, problem))
                          for spares, stages in result.allocation_plans.items()],
        ae_calls=sum(c.get("remote_job_status") != "NOT_DISPATCHED" and "solver_limit_ms" in c for c in calls)
        if anneal else 0,
        ae_replies=sum("returned" in c for c in calls) if anneal else 0,
        ae_valid_replies=sum(c.get("verified", 0) > 0 for c in calls) if anneal else 0,
        subproblem_improvements=sum(c["improved"] for c in calls),
        ae_returned=sum(c.get("returned", 0) for c in calls) if anneal else 0,
        ae_valid=sum(c.get("verified", 0) for c in calls) if anneal else 0,
        ae_execution_seconds=sum(c.get("execution_seconds") or 0 for c in calls),
        ae_queue_seconds=sum(c.get("queue_seconds") or 0 for c in calls),
        max_variables=max((c["size"]["variables"] for c in calls), default=0),
        max_constraints=max((c["size"]["constraints"] for c in calls), default=0),
    )

def _distribution(values):
    return dict(mean=mean(values), median=median(values), best=min(values), worst=max(values),
                stdev=stdev(values) if len(values) > 1 else None)


def _records(rows):
    return [{
        "case": r["case"], "seed": r["seed"], "method": r["method"], "checkpoint_sha256": r["checkpoint_sha256"],
        "max_recovery": r["recovery_upper"], "recovered": r["recovered"],
        "initial_min": r["initial_min"], "checkpoint_min": r["checkpoint_min"], "final_min": r["final_min"],
        "after_warmup_gain_min": r["after_warmup_gain_min"], "ae_calls": r["ae_calls"], "ae_replies": r["ae_replies"],
        "ae_valid_replies": r["ae_valid_replies"], "ae_returned": r["ae_returned"], "ae_valid": r["ae_valid"], "subproblem_improvements": r["subproblem_improvements"],
        "max_variables": r["max_variables"], "max_constraints": r["max_constraints"],
        "api_seconds": r["seconds"]["api"], "ae_execution_seconds": r["ae_execution_seconds"],
        "ae_queue_seconds": r["ae_queue_seconds"], "dp_seconds": r["seconds"]["dp"],
        "dp_after_warmup_seconds": r["seconds"]["dp_after_warmup"],
        "search_seconds": r["seconds"]["search_wall"], "search_overrun_seconds": r["seconds"]["search_overrun"],
        "total_wall_seconds": r["seconds"]["total_including_preprocessing"],
        **{f"best_{sec}s_min": (r["milestones"].get(str(sec)) or {}).get("recovery_min")
           for sec in CHECKPOINT_SECONDS},
        "constraint_violations": len(r["violations"]), "stop_reason": r["stop_reason"],
    } for r in rows]


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(out, rows):
    flat = _records(rows)
    _write_csv(out / "trials.csv", flat)
    groups = {}
    for row in flat:
        groups.setdefault((row["case"], row["method"]), []).append(row)
    summary = []
    metrics = ("final_min", "after_warmup_gain_min", "ae_calls", "ae_replies", "api_seconds", "ae_execution_seconds",
               "ae_queue_seconds", "dp_after_warmup_seconds", "total_wall_seconds", "max_variables", "max_constraints")
    for (case, method), trials in groups.items():
        aggregate = {metric: _distribution([r[metric] for r in trials]) for metric in metrics}
        improved = sum(r["subproblem_improvements"] for r in trials)
        calls = sum(r["ae_calls"] for r in trials)
        returned = sum(r["ae_returned"] for r in trials)
        valid = sum(r["ae_valid"] for r in trials)
        replies = sum(r["ae_replies"] for r in trials)
        valid_replies = sum(r["ae_valid_replies"] for r in trials)
        entry = dict(case=case, method=method, trials=len(trials), max_recovery=trials[0]["max_recovery"],
                     successful_trials=sum(r["recovered"] == r["max_recovery"] and not r["constraint_violations"]
                                           for r in trials),
                     subproblem_improvements=improved,
                     ae_calls_total=calls, ae_replies_total=replies, ae_valid_replies=valid_replies,
                     ae_returned=returned, ae_valid=valid,
                     ae_valid_reply_fraction=(valid_replies / replies if replies else None),
                     ae_valid_fraction=(valid / returned if returned else None),
                     ae_strict_improvement_fraction=(improved / calls if calls else None),
                     gain_min_per_ae_call=(sum(r["after_warmup_gain_min"] for r in trials) / calls if calls else None))
        summary.append(entry | aggregate)
    _write_json(out / "summary.json", summary)
    _write_csv(out / "summary.csv", [{
        **{k: v for k, v in item.items() if k not in metrics},
        **{f"{metric}_{stat}": value for metric in metrics for stat, value in item[metric].items()},
    } for item in summary])


def _promising(rows, mode):
    """44基で1シードでも、AEが対応する古典部分探索と全体古典を両方上回れば追加比較する。"""
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {})[r["method"]] = r
    control = "D2" if mode == "B" else "D3"
    for methods in by_seed.values():
        if not {"A", mode, control}.issubset(methods):
            continue
        comparison = min(methods["A"]["final_min"], methods[control]["final_min"])
        if methods[mode]["final_min"] < comparison - TIME_TOLERANCE:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=("24", "44"))
    parser.add_argument("--methods", nargs="+", choices=tuple(MODES), default=tuple(MODES))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--search-seconds", type=float, default=60)
    parser.add_argument("--warmup-seconds", type=float, default=10)
    parser.add_argument("--solver-ms", type=int, default=3000)
    parser.add_argument("--classical-slice-seconds", type=float, default=0.75)
    parser.add_argument("--include-unserved", action="store_true")
    parser.add_argument("--no-auto-10s", action="store_true")
    parser.add_argument("--objective", choices=("sum", "sqsum"), default="sum", help="部分問題 AE の目的（既定は従来の1乗和）")
    parser.add_argument("--territory", action="store_true", help="拠点ごとの担当範囲（data/territories.json）で限定する")
    parser.add_argument("--square-delta-min", type=float, default=1.0)
    args = parser.parse_args()
    global TERRITORY
    TERRITORY = load_territory_file(TERRITORY_FILE) if args.territory else None
    if args.trials < 1 or len(set(args.methods)) != len(args.methods) or len(set(args.cases)) != len(args.cases):
        parser.error("試行数は正で、方式とケースの指定は重複できません")
    settings = HybridSettings(SearchSettings(objective=args.objective, search_seconds=args.search_seconds,
                                             solver_ms=args.solver_ms, square_delta_min=args.square_delta_min),
                              args.warmup_seconds, args.classical_slice_seconds, args.include_unserved)
    solver = None
    if any(MODES[mode][1] for mode in args.methods):
        token = amplify_token()
        if not token:
            parser.error("AE方式には AMPLIFY_TOKEN が必要です")
        try:
            account = _bounded_call(lambda _, ms: check_constraint_account(token, ms), None, 1000, 30)
        except Exception as exc:
            parser.error(f"Amplifyの疎通確認に失敗しました ({type(exc).__name__})")
        if account != "SUCCESS":
            parser.error(f"Amplifyの疎通確認に失敗しました ({account})")
        solver = AmplifyDeadlineSolver(token)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out は新しい空のディレクトリを指定してください")
    manifest = dict(evaluation_version="v1.1", version="v0.4",
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
                    platform=platform.platform(), python=platform.python_version(), amplify_sdk=amplify.__version__,
                    amplify_account_verified=solver is not None, cases=args.cases, methods=args.methods,
                    partial_objective=args.objective, territory=TERRITORY, deadline_policy="current scoped representative makespan",
                    settings=asdict(settings), trials=args.trials, start_seed=args.start_seed,
                    input_sha256={file: sha256((ROOT / file).read_bytes()).hexdigest() for file in INPUTS})
    _write_json(args.out / "manifest.json", manifest)
    rows = []
    for case in args.cases:
        possible_extensions = []
        auto_10s = (not args.no_auto_10s and case == "44" and args.solver_ms == 3000
                    and "A" in args.methods and any({mode, control}.issubset(args.methods)
                                                    for mode, control in (("B", "D2"), ("C", "D3"))))
        for seed in range(args.start_seed, args.start_seed + args.trials):
            started = perf_counter()
            problem = load_problem(case, TERRITORY)
            preprocessing = perf_counter() - started
            unreachable = SAMPLE_UNREACHABLE if case == "sample" else set()
            if set(problem.unreachable_sensor_ids) != unreachable:
                raise RuntimeError(f"{case}: 評価仕様と到達可能性が一致しません")
            checkpoint = prepare_hybrid_checkpoint(problem, settings=settings, seed=seed)
            checkpoint_sha = _write_checkpoint(args.out, case, seed, checkpoint, preprocessing)
            for mode in args.methods:
                rows.append(_measure(args.out, case, seed, mode, checkpoint, checkpoint_sha,
                                     preprocessing, solver))
                _summarize(args.out, rows)
            if auto_10s:
                possible_extensions.append((seed, checkpoint, checkpoint_sha, preprocessing))
        if auto_10s:
            case_rows = [r for r in rows if r["case"] == case]
            promising = [mode for mode in ("B", "C") if _promising(case_rows, mode)]
            _write_json(args.out / "44-extension.json", dict(promising=promising, solver_ms=10000,
                        rule="at least one paired seed beats both A and the matching classical subproblem"))
            for seed, checkpoint, checkpoint_sha, preprocessing in possible_extensions:
                for mode in promising:
                    rows.append(_measure(args.out, case, seed, mode, checkpoint, checkpoint_sha,
                                         preprocessing, solver, solver_ms=10000))
                    _summarize(args.out, rows)


if __name__ == "__main__":
    main()

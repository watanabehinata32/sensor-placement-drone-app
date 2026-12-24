"""同じチェックポイントから古典・逐次AE・並行AEを60秒で比較する。"""
import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

# どの比較方式でも古典計算のライブラリスレッドを1本に制限する。
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS")
for key in THREAD_LIMITS:
    os.environ[key] = "1"

import amplify

from check_cvrp_v01 import INPUTS, ROOT, TERRITORY_FILE, load_problem
from core.phase2_cvrp_ae import AmplifyDeadlineSolver, check_constraint_account
from core.phase2_cvrp_deadline import SearchSettings, _bounded_call
from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
from core.phase2_cvrp_model import TIME_TOLERANCE
from core.phase2_cvrp_parallel import continue_parallel_cvrp
from run_cvrp_subproblem import _distribution, _pack_result, _write_checkpoint, _write_csv, _write_json
from core.territory import load_territory_file
from server.settings import amplify_token

METHODS = ("A", "B", "C")
METRICS = (
    "initial_min", "checkpoint_min", "final_min", "gap_to_proven_lb_min", "after_warmup_gain_min",
    "ae_calls", "ae_replies", "ae_valid_replies", "ae_valid_reply_rate", "ae_returned", "ae_valid",
    "improved_vs_dispatch", "improved_vs_latest", "stale_replies", "direct_eligible_replies",
    "direct_valid_replies", "direct_adopted", "standalone_adopted", "feedback_count",
    "ae_gain_min", "classical_after_feedback_gain_min", "total_wall_seconds", "classical_active_seconds",
    "classical_after_warmup_seconds", "parent_cpu_seconds", "child_cpu_seconds", "ae_engine_seconds",
    "ae_queue_seconds", "api_including_engine_seconds", "ae_classical_overlap_seconds", "dp_seconds",
    "verification_seconds", "ipc_seconds", "worker_lifecycle_seconds", "search_overrun_seconds",
    "parent_peak_rss_bytes", "child_peak_rss_bytes", "family_peak_rss_bytes", "peak_over_baseline_bytes",
)



TERRITORY = None  # --territory のとき担当範囲の定義（core.territory.load_territory_file の辞書）

def _cpu(who):
    usage = resource.getrusage(who)
    return usage.ru_utime + usage.ru_stime


class _RssSampler:
    """一定間隔で親と子のRSSを採取し、同一サンプルの合計ピークを求める。"""

    def __init__(self):
        self.stop = Event()
        self.rows = []
        self.thread = Thread(target=self._run, daemon=True)

    def _sample(self):
        try:
            table = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid=,rss=,comm="],
                                            text=True, stderr=subprocess.DEVNULL, timeout=0.5)
            self_pid = os.getpid()
            parent = None
            children = 0
            for line in table.splitlines():
                pid, ppid, rss, command = line.split(maxsplit=3)
                if int(pid) == self_pid:
                    parent = int(rss) * 1024
                elif int(ppid) == self_pid and Path(command).name != "ps":
                    children += int(rss) * 1024
            if parent is not None:
                self.rows.append((parent, children))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    def _run(self):
        while not self.stop.wait(0.5):
            self._sample()

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._sample()

    def metrics(self):
        return dict(parent_peak_rss_bytes=max((p for p, _ in self.rows), default=None),
                    child_peak_rss_bytes=max((c for _, c in self.rows), default=None),
                    family_peak_rss_bytes=max((p + c for p, c in self.rows), default=None),
                    peak_over_baseline_bytes=(max(p + c for p, c in self.rows) - sum(self.rows[0])
                                              if self.rows else None),
                    rss_samples=len(self.rows))


def _measure(out, case, seed, mode, checkpoint, digest, preprocessing, solver):
    with _RssSampler() as memory:
        parent_cpu = _cpu(resource.RUSAGE_SELF)
        child_cpu = _cpu(resource.RUSAGE_CHILDREN)
        if mode == "C":
            result = continue_parallel_cvrp(checkpoint, solver=solver)
        elif mode == "B":
            result = continue_hybrid_cvrp(checkpoint, group_size=3, solver=solver)
        else:
            result = continue_hybrid_cvrp(checkpoint)
        parent_cpu = _cpu(resource.RUSAGE_SELF) - parent_cpu
        child_cpu = _cpu(resource.RUSAGE_CHILDREN) - child_cpu
    row = _pack_result(case, seed, mode, checkpoint, digest, preprocessing, result,
                       group=3 if mode != "A" else None, anneal=mode != "A")
    calls = row["subproblems"]
    seconds = row["seconds"]
    sequential_classical = seconds["continuation_wall"] if mode == "A" else 0
    row.update(
        proven_lower_min=checkpoint.prepared.lower,
        gap_to_proven_lb_min=row["final_min"] - checkpoint.prepared.lower,
        improved_vs_dispatch=(sum(c.get("dispatch_improved", c.get("improved", False)) for c in calls)
                              if mode != "A" else None),
        improved_vs_latest=(row["subproblem_improvements"] if mode != "A" else None),
        stale_replies=(sum(bool(c.get("stale")) for c in calls) if mode == "C" else None),
        direct_eligible_replies=(sum(bool(c.get("direct_eligible")) for c in calls) if mode == "C" else None),
        direct_valid_replies=(sum(c.get("direct_verified", 0) > 0 for c in calls) if mode == "C" else None),
        direct_adopted=(sum(c.get("accepted_method") == "DIRECT" for c in calls) if mode == "C" else None),
        standalone_adopted=(sum(c.get("accepted_method") == "STANDALONE" for c in calls) if mode == "C" else None),
        feedback_count=seconds.get("feedback_count"),
        ae_gain_min=(sum(c.get("improvement_min", 0.0) for c in calls) if mode != "A" else None),
        classical_after_feedback_gain_min=seconds.get("classical_after_feedback_gain_min"),
        classical_active_seconds=seconds.get("classical_active", seconds["warmup_wall"] + sequential_classical),
        classical_after_warmup_seconds=seconds.get("classical_after_warmup", sequential_classical),
        ae_classical_overlap_seconds=seconds.get("ae_classical_overlap", 0.0),
        parent_cpu_seconds=parent_cpu, child_cpu_seconds=child_cpu,
        ae_engine_seconds=row["ae_execution_seconds"], ae_queue_seconds=row["ae_queue_seconds"],
        api_including_engine_seconds=seconds["api"],
        total_wall_seconds=seconds["total_including_preprocessing"],
        dp_seconds=seconds["dp"], verification_seconds=seconds["verification"],
        ipc_seconds=seconds.get("ipc", 0.0), worker_lifecycle_seconds=seconds.get("ae_worker_lifecycle", 0.0),
        search_overrun_seconds=seconds["search_overrun"],
        ae_valid_reply_rate=row["ae_valid_replies"] / row["ae_replies"] if row["ae_replies"] else None,
        **memory.metrics(),
    )
    _write_json(out / f"{case}-{seed}-{mode}.json", row)
    print(case, seed, mode, round(row["final_min"], 4), row["ae_calls"],
          row["improved_vs_latest"], round(row["ae_classical_overlap_seconds"], 3), row["stop_reason"], flush=True)
    return row


def _paired(rows, case, method, control):
    first = {r["seed"]: r["final_min"] for r in rows if r["case"] == case and r["method"] == method}
    second = {r["seed"]: r["final_min"] for r in rows if r["case"] == case and r["method"] == control}
    gains = {seed: second[seed] - first[seed] for seed in sorted(first.keys() & second.keys())}
    return dict(n=len(gains), wins=sum(d > TIME_TOLERANCE for d in gains.values()),
                ties=sum(abs(d) <= TIME_TOLERANCE for d in gains.values()),
                losses=sum(d < -TIME_TOLERANCE for d in gains.values()),
                paired_median_gain_min=median(gains.values()) if gains else None, gain_min_by_seed=gains)


def _aggregate(out, rows, cases):
    fields = ("case", "seed", "method", "checkpoint_sha256", "recovery_upper", "recovered", "stop_reason",
              "max_variables", "max_constraints", *METRICS)
    _write_csv(out / "trials.csv", [
        {k: row[k] for k in fields} | {
            "violations": len(row["violations"]),
            **{f"best_{sec}s_min": (row["milestones"].get(str(sec)) or {}).get("recovery_min")
               for sec in (5, 10, 20, 30, 60)},
        } for row in rows
    ])
    conditions = []
    for case in cases:
        for mode in METHODS:
            group = [r for r in rows if r["case"] == case and r["method"] == mode]
            if not group:
                continue
            stats = {metric: _distribution(values) if (values := [r[metric] for r in group if r[metric] is not None])
                     else None for metric in METRICS}
            totals = {key: sum(r[key] or 0 for r in group) for key in (
                "ae_calls", "ae_replies", "ae_valid_replies", "ae_returned", "ae_valid", "improved_vs_dispatch",
                "improved_vs_latest", "stale_replies", "direct_eligible_replies", "direct_valid_replies",
                "direct_adopted", "standalone_adopted", "feedback_count",
            )}
            conditions.append(dict(case=case, method=mode, n=len(group), maximum_recovered=group[0]["recovery_upper"],
                                   violations=sum(len(r["violations"]) for r in group), totals=totals, stats=stats))
    comparisons = {case: {f"{m}_vs_{b}": _paired(rows, case, m, b)
                          for m, b in (("B", "A"), ("C", "A"), ("C", "B"))} for case in cases}
    _write_json(out / "summary.json", dict(conditions=conditions, comparisons=comparisons))
    _write_csv(out / "summary.csv", [
        {k: r[k] for k in ("case", "method", "n", "maximum_recovered", "violations")}
        | {f"total_{k}": v for k, v in r["totals"].items()}
        | {f"{key}_{stat}": data.get(stat) if data else None
           for key, data in r["stats"].items() for stat in ("mean", "median", "best", "worst", "stdev")}
        for r in conditions
    ])


def _run_seed(out, case, seed, settings, methods, solver, rows, cases):
    start = perf_counter()
    problem = load_problem(case, TERRITORY)
    preprocessing = perf_counter() - start
    if problem.unreachable_sensor_ids:
        raise RuntimeError("共通評価仕様で到達可能なケースを指定してください")
    checkpoint = prepare_hybrid_checkpoint(problem, settings=settings, seed=seed)
    digest = _write_checkpoint(out, case, seed, checkpoint, preprocessing)
    # 連続するAE計測を避け、各シードで逐次型と並行型の先行順を交代する。
    order = ("B", "A", "C") if seed % 2 == 0 else ("C", "A", "B")
    for mode in order:
        if mode in methods:
            rows.append(_measure(out, case, seed, mode, checkpoint, digest, preprocessing, solver))
            _aggregate(out, rows, cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=("24", "44"), default=("24", "44"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--search-seconds", type=float, default=60)
    parser.add_argument("--warmup-seconds", type=float, default=10)
    parser.add_argument("--no-auto-repeat", action="store_true")
    parser.add_argument("--objective", choices=("sum", "sqsum"), default="sum", help="部分問題 AE の目的（既定は従来の1乗和）")
    parser.add_argument("--territory", action="store_true", help="拠点ごとの担当範囲（data/territories.json）で限定する")
    parser.add_argument("--square-delta-min", type=float, default=1.0)
    args = parser.parse_args()
    global TERRITORY
    TERRITORY = load_territory_file(TERRITORY_FILE) if args.territory else None
    if args.trials < 1 or len(set(args.cases)) != len(args.cases) or len(set(args.methods)) != len(args.methods):
        parser.error("試行数は正で、ケースと方式の指定は重複できません")
    settings = HybridSettings(SearchSettings(objective=args.objective, search_seconds=args.search_seconds,
                                             square_delta_min=args.square_delta_min),
                              warmup_seconds=args.warmup_seconds)
    solver = None
    if any(mode != "A" for mode in args.methods):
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
    _write_json(args.out / "manifest.json", dict(
        version="v0.5", evaluation_version="v1.1", settings=asdict(settings), territory=TERRITORY,
        cases=args.cases, methods=args.methods, initial_trials=args.trials, start_seed=args.start_seed,
        amplify_sdk=amplify.__version__, python=platform.python_version(), platform=platform.platform(),
        threads={k: os.environ[k] for k in THREAD_LIMITS}, amplify_account_verified=solver is not None,
        solver_mode="Constraint", AE_job_concurrency=1,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        input_sha256={file: sha256((ROOT / file).read_bytes()).hexdigest() for file in INPUTS},
    ))
    rows = []
    for case in args.cases:
        for seed in range(args.start_seed, args.start_seed + args.trials):
            _run_seed(args.out, case, seed, settings, args.methods, solver, rows, args.cases)
    extension = {}
    if not args.no_auto_repeat and set(METHODS).issubset(args.methods):
        for case in args.cases:
            med = {m: median(r["final_min"] for r in rows if r["case"] == case and r["method"] == m)
                   for m in METHODS}
            controls = []
            for control in ("A", "B"):
                paired = _paired(rows, case, "C", control)
                if paired["wins"] > paired["n"] / 2 and med["C"] < med[control] - TIME_TOLERANCE:
                    controls.append(control)
            if controls:
                extension[case] = controls
    _write_json(args.out / "extension.json", dict(
        cases=list(extension), controls=extension, extra_trials_per_condition=5,
        rule="C beats A or B by group median and majority of matched seeds",
    ))
    if extension:
        for name in ("summary.csv", "summary.json"):
            (args.out / f"initial-{name}").write_bytes((args.out / name).read_bytes())
    for case in extension:
        for seed in range(args.start_seed + args.trials, args.start_seed + args.trials + 5):
            _run_seed(args.out, case, seed, settings, args.methods, solver, rows, args.cases)


if __name__ == "__main__":
    main()

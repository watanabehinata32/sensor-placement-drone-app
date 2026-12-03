"""ハイブリッド方式を企業提供データ（data/roads_company/scenario.json）で解き、性能ベースラインを保存する（v0.3）.

使い方（リポジトリのフォルダで）:
    python3 tools/run_hybrid_baseline.py --runs 3 --out docs/baseline
トークンは環境変数 AMPLIFY_TOKEN か .env から読む（server/settings.py と同じ）。値はどこにも書き出さない。
トークンが無いときは計算せず、「未実施」の記録だけを残す（数値を作らない）。

画面の「二段階目から（厳密解の配置）」と同じ条件で解く：
  ・通信断 ＝ シナリオの通信断のうち、厳密解の配置で設置されているセンサー
  ・充電 30 分・内蔵 5 回・予備は scenario.json の個数と回数・Amplify 1 回 3000 ミリ秒・全体 60 秒
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.config import Config, FleetSpec  # noqa: E402
from core.data_io import load_roads, load_scenario, load_sensors  # noqa: E402
from core.phase2_hybrid import solve_hybrid  # noqa: E402
from core.preprocess import RoadNetwork  # noqa: E402
from core.routing import build_instance  # noqa: E402
from core.solvers import make_amplify_client  # noqa: E402
from server.settings import amplify_token  # noqa: E402

ROADS = os.path.join(ROOT, 'data', 'roads_company')


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    import amplify
    import networkx
    import numpy
    import scipy
    return dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine(),
                amplify=amplify.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
                networkx=networkx.__version__, git_commit=git_commit())


def load_problem(end_mode):
    """画面と同じ条件の前処理結果と Instance を作り、前処理の時間も測る."""
    t0 = time.monotonic()
    segments, nodes = load_roads(os.path.join(ROADS, 'road_segments.geojson'), os.path.join(ROADS, 'road_nodes.geojson'),
                                 config=os.path.join(ROADS, 'loader_config.json'))
    sensors = load_sensors(os.path.join(ROOT, 'data', 'data_transformed.json'))
    scenario = load_scenario(os.path.join(ROADS, 'scenario.json'))
    with open(os.path.join(ROOT, 'data', 'phase1_exact_placement.json'), encoding='utf-8') as f:
        placed = {p['id'] for p in json.load(f)['placed']}
    t1 = time.monotonic()
    network = RoadNetwork(segments, nodes, sensors, Config())
    t2 = time.monotonic()
    down = [s for s in scenario['comm_down'] if s in placed]
    pre = network.run(scenario['closed_segments'], down, scenario['bases'])
    t3 = time.monotonic()
    raw = scenario['raw']
    cfg = Config()
    cfg.fleet = FleetSpec(charge_min=30.0, flights_builtin=5)
    cfg.fleet.spare_total = int(raw.get('fleet', {}).get('total_spare_batteries', 0))
    cfg.fleet.flights_per_spare = int(raw.get('dock', {}).get('charges_per_spare_battery', 0))
    inst = build_instance(pre, cfg, end_mode=end_mode, cand_per_base=None)
    t4 = time.monotonic()
    timing = dict(load_data_seconds=t1 - t0, road_network_build_seconds=t2 - t1, preprocess_run_seconds=t3 - t2,
                  build_instance_seconds=t4 - t3)
    info = dict(scenario_id=scenario['scenario_id'], comm_down_in_scenario=len(scenario['comm_down']),
                comm_down_placed=len(down), targets=len(inst.targets), unreachable=len(inst.unreachable),
                unreachable_ids=list(inst.unreachable), flights=len(inst.flights),
                launch_points=pre['summary']['launch_points_used'],
                flights_by_size=pre['summary']['flights_by_size'],
                vehicles=len(inst.vehicles), spare_total=cfg.fleet.spare_total,
                flights_builtin=cfg.fleet.flights_builtin, flights_per_spare=cfg.fleet.flights_per_spare,
                oneway_segments=sum(1 for s in segments if s.get('oneway')))
    return inst, info, timing


def summarize(out, info, timing, wall_seconds, settings):
    hybrid = out['steps']['hybrid']
    log = hybrid['iteration_log']
    qubo_rows = [r['qubo'] for r in log if 'qubo' in r]
    totals = hybrid['totals']
    detail = hybrid['optimality_detail']
    ev = out['eval']
    return dict(
        **info,
        recovered=ev['recovered'],
        max_flow_upper_bound=hybrid['max_recovered_by_flow'],
        max_recovered_proven=hybrid['max_recovered_proven'],
        recovery_count_status=detail['recovery_count'],
        time_optimality=hybrid['time_optimality'],
        optimality=hybrid['optimality'],
        makespan_recovery_min=ev['makespan_recovery'],
        makespan_return_min=ev['makespan_return'],
        violations=len(out['violations']),
        violation_list=out['violations'],
        verified=hybrid['verified'],
        lower_bound_proven_min=detail['lower_bound_proven'],
        lower_bound_search_min=detail['lower_bound_search'],
        optimality_gap_min=hybrid['optimality_gap_min'],
        optimality_tolerance_min=hybrid['optimality_tolerance_min'],
        stop_reason=hybrid['stop_reason'],
        spares=hybrid['spares'],
        total_seconds=wall_seconds,
        solve_hybrid_seconds=out['seconds'],
        preprocess_seconds=timing['preprocess_run_seconds'],
        road_network_build_seconds=timing['road_network_build_seconds'],
        load_data_seconds=timing['load_data_seconds'],
        max_flow_seconds=totals['max_flow_seconds'],
        qubo_build_seconds=totals['qubo_build_seconds'],
        anneal_seconds=totals['anneal_seconds'],
        dp_seconds=totals['dp_seconds'],
        anneal_calls=totals['anneal_calls'],
        dp_calls=totals['dp_calls'],
        qubo_variables_max=max((q['variables'] for q in qubo_rows), default=None),
        qubo_spare_variables_max=max((q['spare_variables'] for q in qubo_rows), default=None),
        qubo_auxiliary_max=max((q['auxiliary'] for q in qubo_rows), default=None),
        qubo_quadratic_max=max((q['quadratic'] for q in qubo_rows), default=None),
        dp_states=totals['dp_states'],
        dp_transitions=totals['dp_transitions'],
        cuts=totals['cuts'],
        stage1_makespan_min=log[0].get('best_end') if log else None,      # 段1の計画の終了時刻（v0.4 は古典改善の後）
        stage1_flow_makespan_min=(totals.get('initial_improvement') or {}).get('flow_makespan',
                                                                              log[0].get('best_end') if log else None),
        initial_improvement_seconds=(totals.get('initial_improvement') or {}).get('seconds'),
        dp_cache_hits=totals.get('dp_cache_hits'), dp_cache_misses=totals.get('dp_cache_misses'),
        dp_cache_hit_rate=totals.get('dp_cache_hit_rate'), dp_cache_saved_seconds=totals.get('dp_cache_saved_seconds'),
        amplify_execution_seconds=totals.get('amplify_execution_seconds'),
        amplify_queue_seconds=totals.get('amplify_queue_seconds'),
        amplify_queue_seconds_per_call=[r.get('amplify_queue_seconds') for r in log if 'anneal_seconds' in r],
        anneal_seconds_per_call=[r['anneal_seconds'] for r in log if 'anneal_seconds' in r],
        deadline_steps=len(hybrid['deadline_history']),
        deadline_history=hybrid['deadline_history'],
        bound_errors=detail['bound_errors'],
        drive_table_triangle_inequality=detail['drive_table_triangle_inequality'],
        settings=settings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--anneal-ms', type=int, default=3000)
    parser.add_argument('--time-limit-s', type=float, default=60)
    parser.add_argument('--deadline-step-min', type=float, default=1.0)
    parser.add_argument('--end-mode', default='recovery', choices=['recovery', 'return'])
    parser.add_argument('--out', default=os.path.join(ROOT, 'docs', 'baseline'))
    parser.add_argument('--label', default='v0.4')
    parser.add_argument('--no-initial', action='store_true', help='段1の初めの計画の古典改善を切る（効果を分けて測る）')
    parser.add_argument('--no-cache', action='store_true', help='DP キャッシュを切る')
    parser.add_argument('--strategy', default='bisect', choices=['bisect', 'descend'], help='v0.5：締切の決め方')
    parser.add_argument('--no-pair-proxy', action='store_true', help='v0.5：2 次の代理費用を切る（v0.4 と同じ QUBO）')
    parser.add_argument('--no-slot-bound', action='store_true', help='v0.5：新しい下界を切る')
    parser.add_argument('--classical-only', action='store_true', help='v0.5：アニーリングを使わず、時間いっぱい古典の局所探索')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    settings = dict(anneal_ms=args.anneal_ms, time_limit_s=args.time_limit_s, deadline_step_min=args.deadline_step_min,
                    end_mode=args.end_mode, max_iterations=12, max_states=50000,
                    improve_initial=not args.no_initial, use_dp_cache=not args.no_cache,
                    deadline_strategy=args.strategy, use_pair_proxy=not args.no_pair_proxy,
                    use_slot_bound=not args.no_slot_bound, classical_only=args.classical_only)
    record = dict(created=stamp, environment=environment(), settings=settings, runs=[])

    token = amplify_token()
    if not token and not args.classical_only:
        inst, info, timing = load_problem(args.end_mode)
        record.update(status='NOT_RUN', reason='AMPLIFY_TOKEN が無いため、Amplify を使う計算は実施していない',
                      problem=info, preprocess_timing=timing)
    else:
        record['status'] = 'DONE'
        for run in range(args.runs):
            started = time.monotonic()
            inst, info, timing = load_problem(args.end_mode)

            def client_factory(iteration, remaining):
                return make_amplify_client(token, max(1, min(args.anneal_ms, int(remaining * 1000))))

            out = solve_hybrid(inst, client_factory, time_limit_s=args.time_limit_s,
                               deadline_step_min=args.deadline_step_min,
                               improve_initial=not args.no_initial, use_dp_cache=not args.no_cache,
                               deadline_strategy=args.strategy, use_pair_proxy=not args.no_pair_proxy,
                               use_slot_bound=not args.no_slot_bound, classical_only=args.classical_only)
            wall = time.monotonic() - started
            row = summarize(out, info, timing, wall, settings)
            row['run'] = run + 1
            record['runs'].append(row)
            print(f"run {run + 1}: 回復 {row['recovered']}/{row['targets']}・最後の回復 {row['makespan_recovery_min']} 分・"
                  f"{row['optimality']}・ギャップ {row['optimality_gap_min']} 分・{row['stop_reason']}・"
                  f"{row['total_seconds']:.1f} 秒")
    path = os.path.join(args.out, f'hybrid_{args.label}_{stamp}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=float)
    if record['runs']:
        skip = {'violation_list', 'deadline_history', 'settings', 'unreachable_ids', 'flights_by_size', 'spares',
                'bound_errors', 'anneal_seconds_per_call', 'amplify_queue_seconds_per_call'}
        columns = [k for k in record['runs'][0] if k not in skip]
        with open(os.path.join(args.out, f'hybrid_{args.label}_{stamp}.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(record['runs'])
    print('保存:', path)


if __name__ == '__main__':
    main()

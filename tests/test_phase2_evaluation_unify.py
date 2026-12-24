"""評価条件の統一（phase2-evaluation-unify）のテスト（AE は使わない）.

  2. 物理条件の共通化：総数え上げ型の前処理（common-v1）の候補・飛行時間・走行時間が CVRP 型と一致する。
     一方通行を守る。従来の前処理（physical の記録がない古い記録・担当割当型）は従来どおり
  3. 最大回復数：共通の上界・下界が CVRP 型の prepare_cvrp と一致する。証明の規則
  4. 共通時間制限・計測：評価時点ごとの最良解（制限時間の後の解は使わない）、結果の種別、制限時間の残りでの頭打ち
  5. 複数試行の評価基盤：試行の一覧・集計（中央値・最良値・ばらつき・成功率）・CSV、古典局所探索での実行
"""
import csv
import io
import math
import tempfile
import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.phase2_common_bounds import common_bounds
from core.phase2_cvrp import CvrpRoadNetwork, build_cvrp_problem
from core.phase2_cvrp_deadline import SearchSettings, prepare_cvrp
from core.physical import COMMON_PHYSICAL_ID, LEGACY_PHYSICAL_ID
from core.preprocess import RoadNetwork
from server import data, evaluation, methods
from server.eval_cases import build_cases, git_version, input_fingerprint
from server.jobs import JobManager, checkpoint_table, condition_key, export_csv, max_recovery_proven
from test_phase2_cvrp import road

CASES = {c['id']: c for c in build_cases()}


def conditions_for(case_id, physical=True, territory=False):
    cond = evaluation.case_conditions(CASES[case_id], territory)
    if physical:
        data.attach_physical(cond, methods.METHOD_BY_ID['enumeration'])
    return cond


class CommonPhysicalTest(unittest.TestCase):
    def check_same_as_cvrp(self, case_id, territory=False):
        cond = conditions_for(case_id, territory=territory)
        pre, inst = data.app_instance(cond)
        problem = data.cvrp_problem(cond)
        self.assertEqual(pre['time_precision'], 'float64')
        self.assertEqual(pre['graph'], 'directed')
        self.assertEqual(sorted(inst.unreachable), sorted(problem.unreachable_sensor_ids))
        # 間引き前の候補（センサー, 離陸点）の組は CVRP 型の候補と同じ数
        self.assertEqual(pre['summary']['sensor_launch_pairs'], sum(len(c) for c in problem.candidates.values()))
        self.assertLess(pre['summary']['flights'], pre['summary']['flights_before_pruning'])   # 総数え上げ型の削減
        candidate = {(s, p.launch_id): p for s, ps in problem.candidates.items() for p in ps}
        base_index = {b: i for i, b in enumerate(problem.representative_times.base_ids)}
        for f in inst.flights:
            self.assertEqual(len(f.sensors), 1)                        # 1 飛行 1 基
            p = candidate[(f.sensors[0], f.launch_id)]                 # 間引き後の飛行はどれも CVRP 型の候補
            self.assertAlmostEqual(f.flight_min, p.flight_min, places=9)
            self.assertAlmostEqual(f.recover_off[0], p.recovery_offset_min, places=9)
            for base, i in base_index.items():
                drive = inst.drive[inst.point_of_base[base], inst.point_of_flight[f.idx]]
                expected = problem.from_base_min[i, p.vertex]
                self.assertTrue((math.isinf(drive) and math.isinf(expected)) or abs(drive - expected) < 1e-9)
        return pre, inst, problem

    def test_sample_candidates_and_times_match_cvrp(self):
        self.check_same_as_cvrp('sample')

    def test_scale_case_with_territory_matches_cvrp(self):
        self.check_same_as_cvrp('8', territory=True)

    def test_legacy_conditions_keep_the_old_preprocessing(self):
        old = conditions_for('sample', physical=False)       # このブランチより前の記録（physical の記録がない）
        self.assertFalse(data.uses_common_physical(old))
        pre, _ = data.app_instance(old)
        self.assertEqual(pre['time_precision'], 'round3')
        self.assertEqual(pre['graph'], 'undirected')
        self.assertIs(data.instance_network(old), data.app_network())

    def test_physical_is_recorded_but_not_part_of_the_condition_key(self):
        plain = conditions_for('8', physical=False)
        recorded = conditions_for('8')
        self.assertEqual(condition_key(plain), condition_key(recorded))
        self.assertEqual(recorded['physical']['id'], COMMON_PHYSICAL_ID)
        self.assertEqual(recorded['physical']['max_sensors_per_flight'], 1)
        self.assertEqual(recorded['physical']['launch_merge_m'], 0.0)
        self.assertEqual(recorded['physical']['launchable_highways'], ['primary', 'secondary', 'trunk'])
        hybrid = data.attach_physical(conditions_for('8', physical=False), methods.METHOD_BY_ID['hybrid'])
        self.assertEqual(hybrid['physical']['id'], LEGACY_PHYSICAL_ID)
        for method in methods.METHODS:
            expected = LEGACY_PHYSICAL_ID if method['id'] == 'hybrid' else COMMON_PHYSICAL_ID
            self.assertEqual(method['physical'], expected, method['id'])

    def test_one_way_road_is_respected_in_the_common_preprocessing(self):
        nodes = {"home": (0, 0), "a": (1000, 0), "other": (11_000, 0), "b": (12_000, 0)}
        segments = [road("left", "home", "a", nodes, 3), road("right", "other", "b", nodes, 3),
                    road("one_way", "a", "other", nodes, 20, highway="motorway", oneway=True)]
        sensors = {"L": (500, 0, "M"), "R": (11500, 0, "M")}
        bases = [{"base_id": "B1", "node_id": "home", "vehicles": 1}]
        common = CvrpRoadNetwork(segments, nodes, sensors)
        pre = common.run((), ["L", "R"], bases)
        self.assertEqual(pre['unreachable'], ["R"])           # 行けても戻れない
        self.assertEqual(build_cvrp_problem(common, (), ["L", "R"], bases).unreachable_sensor_ids, ("R",))
        legacy = RoadNetwork(segments, nodes, sensors).run((), ["L", "R"], bases)
        self.assertEqual(legacy['unreachable'], [])           # 従来の前処理は向きなし（比較のため保持）


class CommonBoundsTest(unittest.TestCase):
    def test_common_bounds_equal_prepare_cvrp(self):
        for case_id, territory in (('sample', False), ('16', True)):
            problem = data.cvrp_problem(conditions_for(case_id, territory=territory))
            bounds = common_bounds(problem)
            prepared = prepare_cvrp(problem, SearchSettings())
            self.assertEqual(bounds.max_recoverable, prepared.count)
            self.assertAlmostEqual(bounds.lower_bound_min, prepared.lower, places=9)
            self.assertEqual(bounds.reachable, sum(1 for c in problem.candidates.values() if c))

    def test_proof_requires_a_verified_plan_that_reaches_the_upper_bound(self):
        self.assertTrue(max_recovery_proven(14, 14, []))
        self.assertFalse(max_recovery_proven(14, 13, []))
        self.assertFalse(max_recovery_proven(14, 14, ['違反']))
        self.assertFalse(max_recovery_proven(None, 14, []))
        self.assertFalse(max_recovery_proven({'na': 'x'}, 14, []))


class CheckpointTest(unittest.TestCase):
    EVENTS = [dict(t=5, recovered=7, recovery_min=100.0), dict(t=25, recovered=8, recovery_min=120.0),
              dict(t=50, recovered=8, recovery_min=110.0), dict(t=200, recovered=8, recovery_min=90.0)]

    def test_best_verified_solution_up_to_each_checkpoint(self):
        table = {row['t']: row for row in checkpoint_table(self.EVENTS, max_recoverable=8, lower_bound=100.0)}
        self.assertEqual((table[10]['recovered'], table[10]['max_recovery_proven']), (7, False))
        self.assertIsNone(table[10]['gap_to_lower_min'])          # 回復数が最大でなければ下界と比べない
        self.assertEqual((table[30]['recovery_min'], table[30]['gap_to_lower_min']), (120.0, 20.0))
        self.assertEqual(table[60]['recovery_min'], 110.0)
        self.assertEqual(table[180]['recovery_min'], 110.0)       # 200 秒の解は 180 秒の値に使わない
        self.assertEqual(table[180]['found_at'], 50)

    def test_reaching_the_lower_bound_proves_optimality(self):
        events = [dict(t=3, recovered=8, recovery_min=100.0 + 1e-9)]
        row = checkpoint_table(events, max_recoverable=8, lower_bound=100.0)[0]
        self.assertTrue(row['optimal_proven'])
        row = checkpoint_table(events, max_recoverable=9, lower_bound=100.0)[0]
        self.assertFalse(row['optimal_proven'])          # 回復数が最大でなければ最適とは言わない

    def test_checkpoints_after_the_time_limit_are_not_evaluated_and_empty_runs_say_so(self):
        table = {row['t']: row for row in checkpoint_table(self.EVENTS[:1], time_limit=30)}
        self.assertEqual(table[60]['status'], 'not_evaluated')
        self.assertEqual(table[10]['status'], 'solution')
        empty = checkpoint_table([], time_limit=180)
        self.assertTrue(all(row['status'] == 'no_solution' for row in empty))


class FakeConn:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)


class WorkerLimitTest(unittest.TestCase):
    def make_job(self, **extra):
        cond = conditions_for('sample')
        params = methods.resolve_params('enumeration', {})
        return dict(method='enumeration', params=params, conditions=cond, extras={}, **extra)

    def run_enumeration(self, job):
        from server import worker
        mon = worker.Monitor(FakeConn(), perf_counter())
        with patch.object(worker, '_token', return_value='dummy'), \
                patch('core.solvers.make_amplify_client', return_value=object()):
            try:
                return worker.run_enumeration(job, mon), mon
            finally:
                for owner, name, original in reversed(mon.patches):
                    setattr(owner, name, original)

    def test_enumeration_timeout_is_explicit_and_has_no_plan(self):
        result, mon = self.run_enumeration(self.make_job(time_limit=1e-6))
        self.assertEqual(result['outcome']['code'], 'TIMEOUT_ENUMERATION')
        self.assertIsNone(result['plan'])
        self.assertEqual(result['bounds']['max_recoverable'], 14)     # 共通の最大回復数は先に計算して送っている
        self.assertTrue(any(m[0] == 'bounds' for m in mon.conn.messages))
        self.assertEqual(result['details']['candidates']['sensor_launch_pairs'], 619)

    def test_variable_limit_is_explicit(self):
        import core.phase2 as enumeration

        def too_big(*args, **kwargs):
            raise enumeration.VariableLimitExceeded(20000)
        with patch.object(enumeration, 'solve_phase2', too_big):
            result, _ = self.run_enumeration(self.make_job())
        self.assertEqual(result['outcome']['code'], 'VARIABLE_LIMIT')
        self.assertEqual(result['outcome']['variables'], 20000)
        self.assertIsNone(result['plan'])

    def test_search_time_is_capped_by_the_remaining_common_limit(self):
        from server import worker
        mon = worker.Monitor(FakeConn(), perf_counter() - 170)
        self.assertLessEqual(worker.remaining_seconds(dict(time_limit=180), mon, 60), 10.01)
        self.assertEqual(worker.remaining_seconds(dict(), mon, 60), 60)
        self.assertEqual(worker.remaining_seconds(dict(time_limit=100), mon, 60), 1.0)   # 過ぎていても 1 秒


class EvaluationHarnessTest(unittest.TestCase):
    def test_trial_plan_and_seeds(self):
        specs = evaluation.plan_trials(['cvrp_local', 'enumeration'], ['sample', '8'], [False, True], 5, seed_base=10)
        self.assertEqual(len(specs), 2 * 2 * 2 * 5)
        self.assertEqual(sorted({s['seed'] for s in specs}), list(range(10, 15)))
        params = evaluation.trial_params('cvrp_local', 30, 12)
        self.assertEqual((params['search_seconds'], params['seed']), (30.0, 12))
        self.assertEqual(evaluation.trial_params('cvrp_sqsum', 180, 0)['time_power'], 2)
        self.assertEqual(evaluation.trial_params('enumeration', 180, 0)['search_seconds'], 180.0)
        with self.assertRaises(ValueError):
            evaluation.plan_trials(['nope'], ['8'], [False])
        for name, preset in evaluation.COMPARISONS.items():
            self.assertTrue(set(preset['variants']) <= set(evaluation.VARIANTS), name)

    def test_summary_statistics_and_success_rate(self):
        def record(variant, trial, at_180, proven=True):
            return dict(run_id=f'r{trial}', trial=dict(variant=variant, case='8', territory=False, trial=trial),
                        outcome=dict(code='COMPLETED'), summary=dict(max_recoverable=8, lower_bound_min=80.0),
                        evaluation=dict(checkpoints=[dict(t=180, status='solution' if at_180 else 'no_solution',
                                                          recovered=8 if at_180 else None, recovery_min=at_180,
                                                          max_recovery_proven=proven and at_180 is not None,
                                                          gap_to_lower_min=None if at_180 is None else at_180 - 80)]))
        records = [record('cvrp_local', 0, 100.0), record('cvrp_local', 1, 110.0), record('cvrp_local', 2, 90.0),
                   record('cvrp_local', 3, None), record('cvrp_local', 4, 95.0, proven=False)]
        rows = evaluation.summarize(records, checkpoints=(180,))
        self.assertEqual(len(rows), 1)
        c = rows[0]['checkpoints'][180]
        self.assertEqual((c['success'], c['success_rate']), (3, 0.6))
        self.assertEqual(c['recovery_min']['median'], 100.0)
        self.assertEqual(c['recovery_min']['best'], 90.0)
        self.assertEqual(c['recovery_min']['worst'], 110.0)
        self.assertAlmostEqual(c['recovery_min']['stdev'], 10.0)
        self.assertEqual(c['gap_to_lower_min']['median'], 20.0)
        text = evaluation.export_summary_csv(rows, checkpoints=(180,))
        table = list(csv.DictReader(io.StringIO(text.lstrip('\ufeff'))))
        self.assertEqual(table[0]['success_rate_at_180s'], '0.6')
        self.assertEqual(table[0]['recovery_min_median_at_180s'], '100.0')

    def test_classical_local_search_trial_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = JobManager(git_version(), input_fingerprint(), runs_dir=folder)
            spec = dict(variant='cvrp_local', case='8', territory=True, trial=0, seed=3)
            record = evaluation.run_trial(manager, spec, time_limit=10, grace=10, cases=CASES)
            self.assertEqual(record['status'], 'done', record.get('summary'))
            self.assertIn(record['outcome']['code'], ('COMPLETED', 'TIME_LIMIT'))
            self.assertEqual(record['physical'], COMMON_PHYSICAL_ID)
            self.assertEqual(record['params']['seed'], 3)
            self.assertEqual(record['trial']['seed'], 3)
            self.assertTrue(record['conditions']['territory'])
            self.assertTrue(record['summary']['max_recoverable_proven'])
            self.assertEqual(record['summary']['violations'], 0)
            self.assertTrue(record['events'])
            self.assertTrue(all(e['t'] >= e['worker_t'] for e in record['events']))
            table = {row['t']: row for row in record['evaluation']['checkpoints']}
            self.assertEqual(table[10]['status'], 'solution')
            self.assertEqual(table[30]['status'], 'not_evaluated')
            self.assertGreater(record['perf']['total_wall_with_verification'], record['perf']['total_wall'])
            self.assertEqual(record['details']['candidates']['representatives_by_base'], {'B1': 6, 'B2': 3, 'B3': 3})
            csv_text = export_csv([record])
            row = next(csv.DictReader(io.StringIO(csv_text.lstrip('\ufeff'))))
            self.assertEqual(row['recovered_at_10s'], '8')
            self.assertEqual(row['physical'], COMMON_PHYSICAL_ID)
            self.assertEqual(row['seed'], '3')
            self.assertEqual(row['time_limit_seconds'], '10')
            rows = evaluation.write_outputs(folder, [record], dict(test=True))
            self.assertEqual(rows[0]['checkpoints'][10]['success'], 1)

    def test_unsupported_condition_is_recorded_without_running(self):
        evaluation.VARIANTS['hybrid_test'] = dict(method='hybrid', params={}, label='test')
        try:
            record = evaluation.run_trial(None, dict(variant='hybrid_test', case='8', territory=True, trial=0, seed=0),
                                          cases=CASES)
        finally:
            del evaluation.VARIANTS['hybrid_test']
        self.assertEqual(record['outcome']['code'], 'UNSUPPORTED')


if __name__ == '__main__':
    unittest.main()

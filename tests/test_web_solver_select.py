"""Web 統合（解法選択）のテスト. Amplify を使わない（AE 方式は受付の検査だけ）.

- 評価ケースが EVALUATION.md v1.1 の §4・§5 と一致すること
- 解法の一覧とパラメータの検査（関係のない項目を拒否、範囲外を拒否、既定値）
- 計算用プロセスで古典局所探索を実行し、計画が本体の独立検証を通ること・中断で検証済み最良解を保持すること
"""
import json
import os
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import server.main as main
from server import methods
from server.eval_cases import EXPECTED_BLOB_SHA, SCALE_ORDER, build_cases, input_fingerprint


class EvalCaseTest(unittest.TestCase):
    def test_cases_match_evaluation_v11(self):
        cases = {c['id']: c for c in build_cases()}
        self.assertEqual(list(cases), ['sample', '8', '16', '24', '32', '40', '44'])
        sample = cases['sample']
        self.assertEqual(len(sample['down']), 18)
        self.assertEqual(len(sample['closed']), 34)
        self.assertEqual(set(sample['down']), {'P02_1', 'P02_7', 'P06_2', 'P06_5', 'P06_8', 'P06_9',
                                               *(f'P07_{i}' for i in range(1, 13))})
        for n in (8, 16, 24, 32, 40, 44):
            case = cases[str(n)]
            self.assertEqual(case['closed'], [])
            self.assertEqual(case['down'], list(SCALE_ORDER[:n]))
            self.assertEqual(case['maximum_recoverable'], n)
        self.assertEqual(cases['44']['down'][40:], ['P01_6', 'P02_7', 'P03_9', 'P04_7'])
        self.assertNotIn('P02_6', cases['44']['down'])
        for case in cases.values():
            self.assertEqual(len(case['placement_ids']), 80)
            self.assertEqual(case['placement_total_cost'], 6240)
            self.assertEqual({b['base_id']: b['vehicles'] for b in case['bases']}, {'B1': 4, 'B2': 2, 'B3': 2})
            self.assertEqual(case['fleet'], dict(charge_min=30.0, flights_builtin=5, spare_total=1,
                                                 flights_per_spare=4, launch_setup_min=10.0))

    def test_scale_order_matches_tool(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
        from check_cvrp_v01 import SCALE_ORDER as tool_order
        self.assertEqual(SCALE_ORDER, tool_order)

    def test_input_blob_sha_matches_spec(self):
        fingerprint = input_fingerprint()
        self.assertEqual(set(fingerprint['blob_sha_matches_spec']), set(EXPECTED_BLOB_SHA))
        self.assertTrue(fingerprint['all_match'])

    def test_sample_unreachable_in_cvrp(self):
        from server import data
        case = {c['id']: c for c in build_cases()}['sample']
        conditions = dict(closed=case['closed'], down=case['down'], bases=case['bases'],
                          fleet={k: case['fleet'][k] for k in ('charge_min', 'flights_builtin', 'spare_total',
                                                               'flights_per_spare')}, end_mode='recovery')
        problem = data.cvrp_problem(conditions)
        self.assertEqual(set(problem.unreachable_sensor_ids), {'P07_1', 'P07_5', 'P07_7', 'P07_9'})


class MethodRegistryTest(unittest.TestCase):
    def test_all_required_methods(self):
        self.assertEqual([m['label'] for m in methods.METHODS], [
            '総数え上げ型', '担当割当型ハイブリッド', 'CVRP型・feasibility', 'CVRP型・sum', 'CVRP型・直接最小化',
            'CVRP型・部分問題型AE', 'CVRP型・並行探索型AE', '古典局所探索'])
        from server.worker import RUNNERS
        for m in methods.METHODS:
            self.assertIn(m['id'], RUNNERS)
            self.assertEqual(set(m['defaults']), set(m['params']))
            for name in m['params']:
                self.assertIn(name, methods.PARAMS)

    def test_resolve_params(self):
        self.assertEqual(methods.resolve_params('cvrp_subproblem_ae', {}),
                         dict(search_seconds=60, solver_ms=3000, group_size=3, warmup_seconds=10, seed=0,
                          time_power=1, square_delta_min=1.0))
        self.assertEqual(methods.resolve_params('cvrp_subproblem_ae', {'group_size': 2})['group_size'], 2)
        with self.assertRaises(ValueError):
            methods.resolve_params('cvrp_subproblem_ae', {'group_size': 4})
        with self.assertRaises(ValueError):       # 関係のない項目
            methods.resolve_params('cvrp_local', {'solver_ms': 3000})
        with self.assertRaises(ValueError):       # 範囲外
            methods.resolve_params('cvrp_sum', {'solver_ms': 20000})
        with self.assertRaises(ValueError):
            methods.resolve_params('cvrp_local', {'search_seconds': 5, 'warmup_seconds': 10})


class WebApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)
        cls.runs_dir = main.JOBS and __import__('server.jobs', fromlist=['RUNS_DIR']).RUNS_DIR

    def wait(self, job_id, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            state = self.client.get(f'/api/phase2/jobs/{job_id}').json()
            if state['status'] != 'running':
                return state
            time.sleep(0.5)
        self.fail('求解が終わりませんでした')

    def tearDown(self):
        for job in list(main.JOBS.jobs.values()):
            if job.status == 'running':
                main.JOBS.cancel(job.id)
            if job.record and job.record.get('run_id'):
                main.JOBS.delete_run(job.record['run_id'])

    def test_methods_and_cases_endpoints(self):
        body = self.client.get('/api/phase2/methods').json()
        self.assertEqual(len(body['methods']), 8)
        self.assertNotIn('token', json.dumps(body).lower().replace('amplify_token', ''))
        cases = self.client.get('/api/eval/cases').json()
        self.assertEqual(cases['evaluation_version'], 'v1.1')

    def test_rejects_unsupported_conditions(self):
        r = self.client.post('/api/phase2/solve', json=dict(closed=[], down=[], bases=[], method='cvrp_local',
                                                             case_id='24', end_mode='return'))
        self.assertEqual(r.status_code, 400)
        with open(main.PATHS['exact'], encoding='utf-8') as f:
            down = [p['id'] for p in json.load(f)['placed']][:45]
        bases = main.SCENARIO['bases']
        r = self.client.post('/api/phase2/solve', json=dict(closed=[], down=down, bases=bases, method='cvrp_local'))
        self.assertEqual(r.status_code, 400)
        self.assertIn('44', r.json()['detail'])
        r = self.client.post('/api/phase2/solve', json=dict(closed=[], down=['P01_1'], bases=[], method='cvrp_local',
                                                             case_id='24'))
        self.assertEqual(r.status_code, 400)      # 画面の被害と評価ケースの食い違い
        with mock.patch('server.main.amplify_token', return_value=''):
            r = self.client.post('/api/phase2/solve', json=dict(closed=[], down=[], bases=[], method='cvrp_sum',
                                                                 case_id='8'))
            self.assertEqual(r.status_code, 400)

    def test_classical_local_search_end_to_end(self):
        r = self.client.post('/api/phase2/solve', json=dict(
            closed=[], down=[], bases=[], method='cvrp_local', case_id='8',
            params=dict(search_seconds=4, warmup_seconds=1, seed=0)))
        self.assertEqual(r.status_code, 200, r.text)
        state = self.wait(r.json()['job_id'])
        self.assertEqual(state['status'], 'done', state['error'])
        record = state['record']
        summary = record['summary']
        self.assertEqual(summary['recovered'], 8)
        self.assertEqual(summary['max_recoverable'], 8)
        self.assertTrue(summary['max_recoverable_proven'])
        self.assertEqual(summary['violations'], 0)
        self.assertTrue(summary['worker_check']['consistent'])
        self.assertFalse(summary['source']['annealing'])
        self.assertEqual(record['case']['id'], '8')
        self.assertEqual(record['perf']['anneal_calls'], 0)
        self.assertEqual(record['perf']['variables'], {'na': '計測対象外'})
        self.assertEqual(record['implementation']['integration'], 'phase2-web-solver-select v1')
        view = state['result']
        self.assertEqual(len(view['recover_time']), 8)
        self.assertEqual(sum(len(v['flights']) for v in view['vehicles']), 8)
        # 比較表と出力
        runs = self.client.get('/api/phase2/runs').json()['runs']
        self.assertIn(record['run_id'], [x['run_id'] for x in runs])
        csv_text = self.client.get(f'/api/phase2/runs/export?format=csv&ids={record["run_id"]}').text
        self.assertIn('cvrp_local', csv_text)
        exported = self.client.get(f'/api/phase2/runs/export?format=json&ids={record["run_id"]}').json()
        self.assertEqual(exported['runs'][0]['params'], dict(search_seconds=4.0, warmup_seconds=1.0, seed=0))

    def test_cancel_before_max_is_not_called_proven(self):
        r = self.client.post('/api/phase2/solve', json=dict(
            closed=[], down=[], bases=[], method='cvrp_local', case_id='44',
            params=dict(search_seconds=120, warmup_seconds=60)))
        job_id = r.json()['job_id']
        end = time.time() + 60
        while time.time() < end and not self.client.get(f'/api/phase2/jobs/{job_id}').json()['best']:
            time.sleep(0.05)
        summary = self.client.post(f'/api/phase2/jobs/{job_id}/cancel').json()['record']['summary']
        self.assertEqual(summary['violations'], 0)
        self.assertEqual(summary['max_recoverable_proven'], summary['recovered'] == 44)
        if summary['recovered'] < 44:
            self.assertIn('算出対象外', summary['gap_note'])

    def test_cancel_keeps_verified_best(self):
        r = self.client.post('/api/phase2/solve', json=dict(
            closed=[], down=[], bases=[], method='cvrp_local', case_id='44',
            params=dict(search_seconds=120, warmup_seconds=60)))
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()['job_id']
        # 2 つ目は同時に実行しない
        again = self.client.post('/api/phase2/solve', json=dict(closed=[], down=[], bases=[], method='cvrp_local',
                                                                 case_id='8'))
        self.assertEqual(again.status_code, 409)
        # 予備なし配分の初期計画（40 基）が先に届くことがある。44 基の検証済み計画が届いてから中断する
        end = time.time() + 60
        while time.time() < end:
            state = self.client.get(f'/api/phase2/jobs/{job_id}').json()
            if (state['best'] or {}).get('recovered') == 44 and state['bounds']:
                break
            time.sleep(0.2)
        state = self.client.post(f'/api/phase2/jobs/{job_id}/cancel').json()
        self.assertEqual(state['status'], 'cancelled')
        summary = state['record']['summary']
        self.assertEqual(summary['recovered'], 44)
        self.assertEqual(summary['violations'], 0)
        self.assertEqual(summary['source']['code'], 'RETAINED')
        self.assertIn('取消を送っていません', summary['cancel']['remote_job'])
        self.assertTrue(summary['max_recoverable_proven'])
        process = main.JOBS.jobs[job_id].process
        self.assertFalse(process.is_alive())


if __name__ == '__main__':
    unittest.main()

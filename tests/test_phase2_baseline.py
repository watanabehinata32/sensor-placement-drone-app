"""ベースライン計測の評価基盤（phase2-evaluation-unify v2）のテスト.

- 制限時間より後の解を最終結果に採用しない（猶予は終了・保存のためだけ）
- AE の求解時間を 3,000 ms に固定する
- 求解成功（制限時間までに最大回復数を達成した検証済み計画）と制限時間到達を区別する
- 探索の打ち切り（近似）を集計に残す
- AE の求解時間と通信・待機時間を分けて記録する。通信エラーも除外しない
- 途中から再開でき、既存の結果を上書きしない
"""
import csv
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from server import evaluation
from server.eval_cases import build_cases, git_version, input_fingerprint
from server.jobs import Job, JobManager, ae_timing, export_csv

CASES = {c['id']: c for c in build_cases()}


def _row(record):
    return next(csv.DictReader(io.StringIO(export_csv([record]).lstrip('\ufeff'))))


class TimeLimitAdoptionTest(unittest.TestCase):
    """実際の計画（古典局所探索・8 基）を使って、制限時間より後の解の扱いを確かめる."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.manager = JobManager(git_version(), input_fingerprint(), runs_dir=cls.folder.name)
        spec = dict(variant='cvrp_local', case='8', territory=False, trial=0, seed=0)
        cls.record = evaluation.run_trial(cls.manager, spec, time_limit=10, grace=10, cases=CASES)
        cls.job = next(iter(cls.manager.jobs.values()))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def _finish_with(self, best, within):
        job = Job('x' * 12, self.job.method, self.job.params, self.job.conditions, self.job.case, {},
                  dict(self.job.environment), time_limit=10)
        job.best, job.best_within_limit = best, within
        job.trace = [dict(t=e['t_job'], worker_t=e['t_job'], recovered=e['recovered'], recovery_min=e['recovery_min'])
                     for e in (within, best) if e]
        job.cancel_reason = 'time_limit'
        job.finished_elapsed = 24.0
        self.manager._finish(job, 'cancelled', None, cancel=dict(at_seconds=24.0))
        return job.record

    def test_solution_found_during_grace_is_not_adopted(self):
        plan = self.job.best['plan']
        rec, minute = self.record['summary']['recovered'], self.record['summary']['recovery_min']
        within = dict(plan=plan, t_job=4.0, recovered=rec, recovery_min=minute)
        late = dict(plan=plan, t_job=18.0, recovered=rec, recovery_min=minute - 5.0)
        record = self._finish_with(late, within)
        self.assertEqual(record['outcome']['code'], 'TIME_LIMIT')
        self.assertEqual(record['summary']['recovery_min'], minute)          # 制限時間までの解
        self.assertEqual(record['summary']['after_limit']['recovery_min'], minute - 5.0)
        self.assertEqual(record['summary']['after_limit']['t'], 18.0)
        table = {c['t']: c for c in record['evaluation']['checkpoints']}
        self.assertEqual(table[10]['recovery_min'], minute)
        row = _row(record)
        self.assertEqual(float(row['after_limit_recovery_min']), minute - 5.0)
        self.assertEqual(float(row['last_recovery_min']), minute)

    def test_no_solution_before_the_limit_means_timeout_even_if_one_came_later(self):
        late = dict(plan=self.job.best['plan'], t_job=18.0, recovered=8, recovery_min=90.0)
        record = self._finish_with(late, None)
        self.assertEqual(record['outcome']['code'], 'TIMEOUT_NO_SOLUTION')
        self.assertIsNone(record['summary']['recovered'])
        self.assertFalse(record['has_plan'])
        self.assertEqual(_row(record)['success_at_limit'], 'False')

    def test_success_at_limit_and_new_columns_for_a_normal_trial(self):
        row = _row(self.record)
        self.assertEqual(row['success_at_limit'], 'True')
        self.assertEqual(row['ae_dispatched'], '0')         # 古典局所探索は AE を呼ばない
        self.assertEqual(row['variant'], 'cvrp_local')
        self.assertEqual(row['after_limit_recovery_min'], '')


class SolverSettingTest(unittest.TestCase):
    def test_solver_ms_is_fixed_by_the_harness_for_ae_methods(self):
        for variant in ('enumeration', 'cvrp_sum', 'cvrp_sqsum', 'cvrp_parallel', 'cvrp_parallel_sqsum'):
            self.assertEqual(evaluation.trial_params(variant, 180, 0)['solver_ms'], 3000, variant)
        self.assertEqual(evaluation.trial_params('cvrp_sum', 180, 0, solver_ms=1500)['solver_ms'], 1500)
        self.assertNotIn('solver_ms', evaluation.trial_params('cvrp_local', 180, 0))
        from server import methods
        with patch.dict(methods.METHOD_BY_ID['cvrp_sum']['defaults'], solver_ms=9000):
            self.assertEqual(evaluation.trial_params('cvrp_sum', 180, 0)['solver_ms'], 3000)

    def test_baseline_preset(self):
        preset = evaluation.COMPARISONS['baseline']
        specs = evaluation.plan_trials(preset['variants'], list(CASES), preset['territories'], 5, 0, preset['order'])
        self.assertEqual(len(specs), 6 * 7 * 2 * 5)
        self.assertEqual({s['trial'] for s in specs[:84]}, {0})          # 全条件の 1 回目が先に終わる
        self.assertEqual(len({evaluation.trial_key(s) for s in specs}), len(specs))


class AeTimingTest(unittest.TestCase):
    def test_execution_and_communication_are_separated_and_errors_are_counted(self):
        record = dict(details=dict(
            amplify_calls=[dict(wall_seconds=4.0, execution_seconds=3.0, queue_seconds=0.2, engine_version='v1'),
                           dict(wall_seconds=0.5, error=True, status='BACKEND_ERROR', error_category='CONNECTION')],
            allocations=[dict(calls=[dict(solver_limit_ms=3000, wall_seconds=3.5, execution_seconds=2.9),
                                     dict(solver_limit_ms=3000, remote_job_status='NOT_DISPATCHED',
                                          status='WALL_TIME_LIMIT'),
                                     dict(solver_limit_ms=3000, wall_seconds=1.0, status='WALL_TIME_LIMIT',
                                          remote_job_status='UNKNOWN')])]))
        t = ae_timing(record)
        self.assertEqual(t['calls'], 4)
        self.assertAlmostEqual(t['execution'], 5.9)
        self.assertAlmostEqual(t['wall'], 9.0)
        self.assertAlmostEqual(t['comm_wait'], 1.6)          # (4.0−3.0)+(3.5−2.9)
        self.assertEqual((t['errors'], t['timeouts']), (1, 1))
        self.assertEqual(t['error_categories'], ['CONNECTION'])
        self.assertEqual(t['engine_versions'], ['v1'])

    def test_enumeration_wrapper_records_error_category(self):
        from server import worker

        class Mon:
            def ae_submit(self, ms): pass
            def ae_reply(self, error=False): pass
        log = worker.AmplifyCallLog()

        def failing(model, client, *a, **k):
            raise RuntimeError('connection reset by peer')
        wrapped = worker.solve_wrapper_factory(Mon(), log)(failing)
        with self.assertRaises(RuntimeError):
            wrapped(object(), object())
        self.assertEqual(log.calls[0]['error_category'], 'CONNECTION')
        self.assertEqual(log.calls[0]['status'], 'BACKEND_ERROR')


class AeGuardTest(unittest.TestCase):
    def _record(self, calls, categories=('CONNECTION',), errors=None):
        entries = [dict(wall_seconds=1.0, execution_seconds=0.5) for _ in range(calls - (errors or 0))]
        entries += [dict(wall_seconds=0.1, error=True, status='BACKEND_ERROR', error_category=c)
                    for c in (categories * (errors or 0))[:errors or 0]]
        return dict(run_id='r', uses_ae=True, outcome=dict(code='TIME_LIMIT'), details=dict(amplify_calls=entries))

    def test_quota_error_stops_at_once(self):
        guard = evaluation.AeGuard(3)
        self.assertIn('RATE_OR_QUOTA', guard.check(self._record(10, ('RATE_OR_QUOTA',), errors=1)))

    def test_continuing_connection_failures_stop_after_the_streak(self):
        guard = evaluation.AeGuard(3)
        self.assertIsNone(guard.check(self._record(10, errors=6)))
        self.assertIsNone(guard.check(self._record(10, errors=6)))
        self.assertIsNone(guard.check(self._record(10, errors=1)))     # 散発的な失敗は続けて数えない
        self.assertIsNone(guard.check(self._record(10, errors=5)))
        self.assertIsNone(guard.check(self._record(10, errors=5)))
        self.assertIn('3 回', guard.check(self._record(4, errors=4)))
        self.assertIsNone(evaluation.AeGuard(1).check(dict(run_id='r', uses_ae=False)))

    def test_run_experiment_pauses(self):
        specs = evaluation.plan_trials(['cvrp_sum'], ['8'], [False], 3, 0, 'round')
        git = dict(commit='abc', dirty=False)
        with tempfile.TemporaryDirectory() as folder:
            store = evaluation.ExperimentStore(os.path.join(folder, 'exp'))
            manifest = store.create(dict(settings={}, implementation=git, inputs={}))
            bad = dict(self._record(5, ('AUTHENTICATION',), errors=5), status='done', summary={},
                       evaluation=dict(checkpoints=[]))
            calls = []

            def run_trial(manager, spec, **kwargs):
                calls.append(spec['trial'])
                return dict(bad, trial=dict(spec))
            with patch.object(evaluation, 'run_trial', run_trial):
                evaluation.run_experiment(store, type('M', (), dict(git_version=git))(), specs, manifest,
                                          time_limit=10, grace=15, solver_ms=3000, cases=CASES,
                                          guard=evaluation.AeGuard(3))
            self.assertEqual(calls, [0])
            self.assertIn('AUTHENTICATION', store.load_manifest()['sessions'][-1]['paused'])
            self.assertEqual(len(store.done_keys()), 1)


class SummaryTest(unittest.TestCase):
    def test_truncated_trials_are_counted(self):
        def record(trial, truncated):
            return dict(run_id=f'r{trial}', trial=dict(variant='enumeration', case='8', territory=False, trial=trial),
                        outcome=dict(code='COMPLETED'), summary=dict(max_recoverable=8),
                        details=dict(limits=dict(truncated=truncated)), evaluation=dict(checkpoints=[]))
        rows = evaluation.summarize([record(0, True), record(1, True), record(2, False)], checkpoints=(10,))
        self.assertEqual(rows[0]['search_truncated'], 2)
        table = next(csv.DictReader(io.StringIO(evaluation.export_summary_csv(rows, checkpoints=(10,)).lstrip('\ufeff'))))
        self.assertEqual(table['search_truncated'], '2')


class ResumeTest(unittest.TestCase):
    SETTINGS = dict(variants=['cvrp_local'], cases=['8'], territories=[False], trials=3, seed_base=0,
                    time_limit=10.0, grace=15.0, solver_ms=3000, order='round')

    def _fake_trial(self, calls, fail_on=None):
        def run_trial(manager, spec, **kwargs):
            calls.append(evaluation.trial_key(spec))
            if fail_on == spec['trial']:
                raise RuntimeError('boom')
            return dict(run_id=f'run-{spec["trial"]}', status='done', trial=dict(spec, key=evaluation.trial_key(spec)),
                        outcome=dict(code='COMPLETED'), summary=dict(recovered=8, max_recoverable=8),
                        evaluation=dict(checkpoints=[]), conditions=dict(closed=[], territory=None), params={},
                        perf={}, implementation={}, inputs={}, method_id='cvrp_local', method_label='x',
                        method_version='x', evaluation_version='x', condition_key='k', created_at='now')
        return run_trial

    def test_resume_skips_done_trials_and_never_overwrites(self):
        specs = evaluation.plan_trials(['cvrp_local'], ['8'], [False], 3, 0, 'round')
        git = dict(commit='abc', branch='b', dirty=False)
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, 'exp')
            store = evaluation.ExperimentStore(out)
            manifest = store.create(dict(settings=self.SETTINGS, implementation=git, inputs={}))
            manager = type('M', (), dict(git_version=git))()
            calls = []
            with patch.object(evaluation, 'run_trial', self._fake_trial(calls, fail_on=1)):
                evaluation.run_experiment(store, manager, specs, manifest, time_limit=10, grace=15, solver_ms=3000,
                                          cases=CASES, max_trials=2)
            self.assertEqual(len(calls), 2)
            first = json.load(open(os.path.join(out, 'results', evaluation.trial_key(specs[0]) + '.json')))
            failed = json.load(open(os.path.join(out, 'results', evaluation.trial_key(specs[1]) + '.json')))
            self.assertEqual(failed['outcome']['code'], 'HARNESS_ERROR')      # 失敗も除外せず記録する
            # 再開：同じ条件・同じコミットなら続きの 1 件だけ実行する
            store2 = evaluation.ExperimentStore(out)
            manifest2 = store2.load_manifest()
            self.assertEqual(store2.check_resume(manifest2, self.SETTINGS, git), [])
            calls2 = []
            with patch.object(evaluation, 'run_trial', self._fake_trial(calls2)):
                evaluation.run_experiment(store2, manager, specs, manifest2, time_limit=10, grace=15, solver_ms=3000,
                                          cases=CASES)
            self.assertEqual(calls2, [evaluation.trial_key(specs[2])])
            self.assertEqual(json.load(open(os.path.join(out, 'results', evaluation.trial_key(specs[0]) + '.json'))),
                             first)
            self.assertEqual(len(store2.load_manifest()['sessions']), 2)
            with self.assertRaises(FileExistsError):
                store2.save_result(evaluation.trial_key(specs[0]), dict(run_id='other'))
            with self.assertRaises(FileExistsError):
                evaluation.ExperimentStore(out).create(dict(settings=self.SETTINGS))
            changed = dict(self.SETTINGS, solver_ms=1000)
            self.assertTrue(store2.check_resume(manifest2, changed, git))
            self.assertTrue(store2.check_resume(manifest2, self.SETTINGS, dict(git, commit='def')))
            self.assertFalse(store2.check_resume(manifest2, self.SETTINGS, dict(git, commit='def'),
                                                 allow_commit_change=True))
            with open(os.path.join(out, 'trials.csv'), encoding='utf-8') as f:
                self.assertEqual(len(list(csv.DictReader(io.StringIO(f.read().lstrip('\ufeff'))))), 3)

    def test_preflight_reports_dirty_tree_and_estimate(self):
        specs = evaluation.plan_trials(['cvrp_local', 'cvrp_sum'], ['8'], [False], 2, 0)
        with patch.object(evaluation, 'solver_environment', return_value=dict(sdk='x', engine_version='e')):
            report = evaluation.preflight(specs, time_limit=180, grace=15, cases=CASES, token='t',
                                          git=dict(commit='abc', dirty=True))
        self.assertEqual(report['estimate']['runnable'], 4)
        self.assertEqual(report['estimate']['ae_trials'], 2)
        self.assertAlmostEqual(report['estimate']['upper_seconds'], 4 * 200)
        self.assertTrue(any('未コミット' in p for p in report['problems']))
        with patch.object(evaluation, 'solver_environment', return_value=dict(sdk='x', engine_version=None,
                                                                            engine_error='down')):
            report = evaluation.preflight(specs, time_limit=180, grace=15, cases=CASES, token='t',
                                          git=dict(commit='abc', dirty=False))
        self.assertTrue(any('AE に接続できません' in p for p in report['problems']))

    def test_manifest_records_versions_plan_and_parameters(self):
        manifest = evaluation.manifest_for(dict(self.SETTINGS, variants=['cvrp_sum', 'cvrp_local']),
                                           dict(commit='abc'), evaluation.data_fingerprint(),
                                           solver=dict(sdk='1.7.3', engine_version='e'), amplify_plan='free')
        self.assertEqual(manifest['amplify_plan'], 'free')
        self.assertEqual(manifest['variants']['cvrp_sum']['resolved_params_seed0']['solver_ms'], 3000)
        self.assertIn('data/territories.json', manifest['inputs']['extra_sha256'])
        self.assertTrue(manifest['inputs']['cases_sha256'])
        self.assertIn('amplify', manifest['environment']['packages'])


if __name__ == '__main__':
    unittest.main()

"""実際の Amplify AE を使う統合テスト（v0.3）. ふだんの単体テストでは飛ばす.

実行するときだけ、トークンを環境変数か .env に置き、次のように明示する（ネットワークと Amplify の利用時間を使う）:
    RUN_AMPLIFY_INTEGRATION=1 python3 -m unittest discover -s tests -p "test_integration_amplify.py" -v
トークンの値はテストの出力にもログにも出さない。

アニーリングは経験的な探索なので、厳密解と同じになることは合格条件にしない。
「決まりの違反がない」「厳密解より良いと言わない」「証明済みと言ったものは正しい」だけを確かめる。
"""
import math
import os
import unittest

import numpy as np

from core.phase2_hybrid import solve_hybrid
from core.solvers import make_amplify_client
from oracle import lexicographic, plan_value, solve_exact
from server.settings import amplify_token
from test_phase2_v03_exact import build, floyd

ENABLED = os.environ.get('RUN_AMPLIFY_INTEGRATION') == '1' and bool(amplify_token())


@unittest.skipUnless(ENABLED, 'RUN_AMPLIFY_INTEGRATION=1 とトークンがあるときだけ実行する')
class AmplifyHybridIntegrationTest(unittest.TestCase):
    def solve(self, inst, **kwargs):
        token = amplify_token()
        return solve_hybrid(inst, lambda i, remaining: make_amplify_client(token, max(1, min(1000, int(remaining * 1000)))),
                            time_limit_s=30, **kwargs)

    def check(self, inst, out):
        hybrid = out['steps']['hybrid']
        exact = solve_exact(inst)
        truth = lexicographic(exact)
        self.assertTrue(hybrid['has_solution'])
        self.assertEqual(out['violations'], [])
        count, end = plan_value(inst, out['routes'])
        self.assertLessEqual(count, truth[0])
        self.assertGreaterEqual(end, exact[count] - 1e-6)
        if hybrid['max_recovered_proven']:
            self.assertEqual(count, truth[0])
        if hybrid['optimality'] == 'PROVEN':
            self.assertEqual(count, truth[0])
            self.assertLessEqual(abs(end - truth[1]), 1e-6)
        if hybrid['optimality'] == 'PROVEN_WITHIN_TOLERANCE':
            self.assertLessEqual(end, truth[1] + hybrid['optimality_tolerance_min'] + 1e-6)
        return hybrid

    def test_two_bases_with_spare(self):
        size = 2 + 4
        drive = np.full((size, size), 20.0)
        np.fill_diagonal(drive, 0)
        for base, launches in ((0, (2, 3)), (1, (4, 5))):
            for lp in launches:
                drive[base, lp] = drive[lp, base] = 3
        drive = floyd(drive)
        flights = [(['a'], 0, 6, [3]), (['b'], 1, 6, [3]), (['c'], 2, 6, [3]), (['d'], 3, 6, [3]),
                   (['a', 'b'], 0, 12, [3, 9])]
        inst = build(drive, flights, bases=('B1', 'B2'), charge=5, setup=2, builtin=1, spare_total=1, per_spare=1)
        hybrid = self.check(inst, self.solve(inst, deadline_step_min=0.5))
        self.assertGreater(hybrid['totals']['anneal_calls'], 0)       # 本当に Amplify を呼んでいる

    def test_all_required(self):
        drive = floyd([[0, 2, 2, 9], [2, 0, 2, 9], [2, 2, 0, 9], [9, 9, 9, 0]])
        inst = build(drive, [(['a'], 0, 4, [2]), (['b'], 1, 4, [2]), (['c'], 2, 4, [2])], bases=('B1',), builtin=3)
        out = self.solve(inst, allow_unserved=False, deadline_step_min=0.5)
        self.check(inst, out)
        self.assertEqual(out['missing'], [])
        self.assertTrue(math.isfinite(out['eval']['makespan_recovery']))


if __name__ == '__main__':
    unittest.main()

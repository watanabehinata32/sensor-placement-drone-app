"""v0.4：DP キャッシュと初めの計画の改善のテスト（正しさは test_phase2_v03_exact の乱数テストでも確認している）."""
import math
import random
import unittest
from unittest.mock import patch

from core.phase2_dp import solve_vehicle
from core.phase2_hybrid import solve_hybrid
from oracle import lexicographic, plan_value, solve_exact
from test_phase2_v03_exact import random_case


class DPCacheTest(unittest.TestCase):
    def test_cached_answer_equals_direct_dp_at_every_deadline(self):
        """締切 D を足した DP の答え ＝ 利用者の締切だけの DP から導いた答え（状態と最短の終了時刻）."""
        rng = random.Random(404)
        compared = 0
        for case in range(300):
            inst, options = random_case(rng)
            vehicle = rng.randrange(len(inst.vehicles))
            sensors = tuple(sorted(rng.sample(inst.targets, rng.randint(1, len(inst.targets)))))
            user = {s: d for s, d in options.get("deadlines", {}).items() if s in sensors}
            back = options.get("return_deadlines", {}).get(vehicle)
            base = solve_vehicle(inst, vehicle, sensors, deadlines=user, return_deadline=back)
            if base.status == "FEASIBLE":
                from core.phase2_verify import vehicle_timeline
                t = vehicle_timeline(inst, vehicle, base.route)
                base_end = t["end_return"] if inst.end_mode == "return" else t["end_recovery"]
            for d in (rng.uniform(0, 80) for _ in range(5)):
                if inst.end_mode == "return":
                    limits, ret = user, min(math.inf if back is None else back, d)
                else:
                    limits, ret = {s: min(user.get(s, math.inf), d) for s in sensors}, back
                direct = solve_vehicle(inst, vehicle, sensors, deadlines=limits, return_deadline=ret)
                derived = "FEASIBLE" if base.status == "FEASIBLE" and base_end <= d + 1e-9 else "PROVEN_INFEASIBLE"
                with self.subTest(case=case, d=d):
                    self.assertEqual(direct.status, derived)
                    if derived == "FEASIBLE":
                        compared += 1
                        from core.phase2_verify import vehicle_timeline
                        t = vehicle_timeline(inst, vehicle, direct.route)
                        direct_end = t["end_return"] if inst.end_mode == "return" else t["end_recovery"]
                        self.assertAlmostEqual(direct_end, base_end, places=9)
        self.assertGreater(compared, 100)

    def test_cache_on_and_off_give_the_same_answer(self):
        rng = random.Random(405)
        for case in range(25):
            inst, options = random_case(rng)
            with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
                on = solve_hybrid(inst, lambda i, r: None, deadline_step_min=0.5, **options)
                off = solve_hybrid(inst, lambda i, r: None, deadline_step_min=0.5, use_dp_cache=False, **options)
            with self.subTest(case=case):
                self.assertEqual(on["eval"]["recovered"], off["eval"]["recovered"])
                self.assertEqual(on["eval"]["makespan"], off["eval"]["makespan"])
                self.assertEqual(on["steps"]["hybrid"]["optimality"], off["steps"]["hybrid"]["optimality"])
                self.assertEqual(off["steps"]["hybrid"]["totals"]["dp_cache_hits"], 0)

    def test_unknown_is_not_cached(self):
        inst, options = random_case(random.Random(3))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            out = solve_hybrid(inst, lambda i, r: None, max_states=0)
        totals = out["steps"]["hybrid"]["totals"]
        self.assertEqual(totals["dp_cache_hits"], 0)          # UNKNOWN を保存していれば 2 回目以降が当たる
        self.assertEqual(out["steps"]["hybrid"]["cuts"], 0)


class InitialImprovementTest(unittest.TestCase):
    def test_keeps_recovery_count_and_never_beats_the_exact_optimum(self):
        rng = random.Random(406)
        improved = 0
        for case in range(60):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
                base = solve_hybrid(inst, lambda i, r: None, improve_initial=False, **options)
                new = solve_hybrid(inst, lambda i, r: None, **options)
            b, n = base["steps"]["hybrid"], new["steps"]["hybrid"]
            with self.subTest(case=case):
                self.assertEqual(new["violations"], [])
                self.assertGreaterEqual(n["max_recovered"], b["max_recovered"])     # 回復数は減らない
                if b["max_recovered_proven"]:
                    self.assertTrue(n["max_recovered_proven"])
                if n["has_solution"]:
                    count, end = plan_value(inst, new["routes"])
                    self.assertGreaterEqual(end, exact[count] - 1e-6)
                if n["max_recovered"] == b["max_recovered"] and b["has_solution"]:
                    self.assertLessEqual(new["eval"]["makespan"], base["eval"]["makespan"] + 1e-9)
                    improved += new["eval"]["makespan"] < base["eval"]["makespan"] - 1e-9
        self.assertGreater(improved, 0)


if __name__ == "__main__":
    unittest.main()

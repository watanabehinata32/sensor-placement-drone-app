"""v0.5：新しい下界・締切の決め方・古典のみ方式のテスト（必要最小限）.

下界が厳密解を超えないことは test_phase2_v03_exact の乱数テストでも確かめている（新しい下界は既定で有効）。
"""
import random
import unittest
from unittest.mock import patch

from core.phase2_hybrid import solve_hybrid
from oracle import lexicographic, plan_value, solve_exact
from test_phase2_v03_exact import HybridAgainstExactTest, make_weak, random_case, run


class SlotBoundTest(unittest.TestCase):
    def test_never_weaker_than_the_simple_bound_and_never_above_the_optimum(self):
        rng = random.Random(505)
        stronger = 0
        for case in range(80):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
                new = solve_hybrid(inst, lambda i, r: None, deadline_step_min=0.5, **options)["steps"]["hybrid"]
                old = solve_hybrid(inst, lambda i, r: None, deadline_step_min=0.5, use_slot_bound=False,
                                   **options)["steps"]["hybrid"]
            if not new["has_solution"] or new["lower_bound_proven"] is None:
                continue
            with self.subTest(case=case):
                count = new["max_recovered"]
                self.assertGreaterEqual(new["lower_bound_proven"], old["lower_bound_proven"] - 1e-9)
                for c, best in exact.items():
                    if c >= count:
                        self.assertLessEqual(new["lower_bound_proven"], best + 1e-6)
                stronger += new["lower_bound_proven"] > old["lower_bound_proven"] + 1e-9
        self.assertGreater(stronger, 5)


class DescendStrategyTest(HybridAgainstExactTest):
    """締切を上から下げる方式でも、違反なし・過大な主張なし・カットが正しい."""

    def test_perfect_annealer_reaches_the_exact_optimum(self):
        pass   # 親クラスの同名テストは二分探索で実行済み

    def test_weak_and_failing_annealers_never_overclaim(self):
        rng = random.Random(77)
        for case in range(40):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            out = run(inst, options, make_weak(case), deadline_step_min=0.5, max_iterations=6,
                      deadline_strategy="descend")
            with self.subTest(case=case):
                self.check_safety(inst, options, out, exact)


class ClassicalOnlyTest(unittest.TestCase):
    def test_keeps_count_and_never_beats_the_exact_optimum(self):
        rng = random.Random(506)
        for case in range(30):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            truth = lexicographic(exact)
            with patch("core.phase2_hybrid.solve_assignment", side_effect=AssertionError("呼ばれてはいけない")):
                out = solve_hybrid(inst, lambda i, r: None, classical_only=True, time_limit_s=0.3, **options)
            hybrid = out["steps"]["hybrid"]
            with self.subTest(case=case):
                if not hybrid["has_solution"]:
                    continue
                self.assertEqual(out["violations"], [])
                count, end = plan_value(inst, out["routes"])
                self.assertLessEqual(count, truth[0])
                self.assertGreaterEqual(end, exact[count] - 1e-6)


if __name__ == "__main__":
    unittest.main()

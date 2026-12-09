import unittest

from core.phase2_cvrp_deadline import SearchSettings, solve_deadline_cvrp, verify_cvrp_routes
from core.phase2_cvrp_local import solve_local_cvrp

from test_phase2_cvrp import line_problem
from test_phase2_cvrp_deadline import clustered_problem


class LocalSearchTest(unittest.TestCase):
    def test_same_initial_and_verified_improvement_without_backend(self):
        sensors = {"0": (2600, 200), "1": (2000, 700), "2": (2000, 1900), "3": (5200, 2200)}
        problem = line_problem(sensors, length=6000, driving_minutes=30, spacing=2000)
        initial = solve_deadline_cvrp(problem).initial_best
        result = solve_local_cvrp(problem, settings=SearchSettings(search_seconds=0.1), seed=42)
        self.assertEqual(result.initial_best, initial)
        self.assertEqual(result.best_source, "LOCAL_REFINED")
        self.assertLess(result.best.refined.recovery_min, initial.refined.recovery_min)
        self.assertEqual(result.best.refined.recovered, 4)
        self.assertEqual(verify_cvrp_routes(problem, result.best.refined.routes, result.best.refined.spares, 4)[0], [])
        self.assertIsNone(result.best_annealed)
        self.assertEqual(result.seconds["api"], 0)
        self.assertTrue(all(not a.calls for a in result.allocations))

    def test_zero_budget_keeps_seed_and_filters_insufficient_spare_allocations(self):
        problem = clustered_problem((11, 0), (2, 2))
        result = solve_local_cvrp(problem, settings=SearchSettings(search_seconds=0))
        self.assertEqual(result.best, result.initial_best)
        self.assertEqual(result.best.refined.recovered, 11)
        self.assertEqual([a.stop_reason for a in result.allocations],
                         ["BELOW_RECOVERY_TARGET", "PROVEN_BOUND_MET", "BELOW_RECOVERY_TARGET"])

        problem = line_problem({"s": (100, 200), "t": (5000, 200), "u": (4200, 400)}, spacing=2000)
        result = solve_local_cvrp(problem, settings=SearchSettings(search_seconds=0))
        self.assertEqual(result.best, result.initial_best)
        self.assertEqual(result.stop_reason, "WALL_TIME_LIMIT")
        self.assertEqual(result.best.refined.recovered, 3)

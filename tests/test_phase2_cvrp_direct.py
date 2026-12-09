from itertools import product
from math import ceil, inf
import unittest

from amplify import AmplifyAEClient
import numpy as np

from core.phase2_cvrp import evaluate_base_representative_route
from core.phase2_cvrp_ae import AnnealingResult
from core.phase2_cvrp_deadline import SearchSettings, verify_cvrp_routes
from core.phase2_cvrp_direct import solve_direct_cvrp
from core.phase2_cvrp_model import RecoveryTimeGrid, build_base_representatives, build_direct_model

from test_phase2_cvrp import line_problem
from test_phase2_cvrp_deadline import clustered_problem, polynomial_value


class DirectModelTest(unittest.TestCase):
    def test_minimum_bits_fixed_time_and_decimal_boundary(self):
        grid = RecoveryTimeGrid.from_bounds(2.1, 2.1, 0.3)
        self.assertEqual((grid.lower_tick, grid.upper_tick, grid.bit_count), (7, 7, 0))
        self.assertEqual(grid.decode(None), 2.1)
        grid = RecoveryTimeGrid.from_bounds(10.01, 16, 1)
        self.assertEqual((grid.lower_tick, grid.upper_tick, grid.bit_count), (11, 16, 3))
        self.assertEqual(grid.decode((1, 0, 1)), 16)
        for bits in ((1, 1, 1), (0, 0), (0, 0, 0.2)):
            with self.assertRaises(ValueError):
                grid.decode(bits)
        for bounds in ((10, 11, 0), (10, 11, inf), (12, 11, 1)):
            with self.assertRaises(ValueError):
                RecoveryTimeGrid.from_bounds(*bounds)

    def test_polynomial_matches_exhaustive_binary_decoding_and_exact_objective(self):
        problem = line_problem({"s": (100, 200), "t": (750, 300)}, length=1000, driving_minutes=5)
        bases = build_base_representatives(problem)
        model = build_direct_model(problem, bases, {0: 2, 1: 1}, 2, 10.01, 60, delta=5)
        time_ids = [bit.as_variable().id for bit in model.time_bits]
        slot_ids = {v.vehicle_id: [v.x[i, j].as_variable().id for i, j in np.ndindex(v.x.shape)]
                    for v in model.vehicles}
        expressions = [c.conditional for c in model.model.constraints]
        count = model.size()["variables"]
        self.assertEqual(count, 10)
        self.assertEqual(model.model.objective.degree(), 1)
        self.assertEqual({v.id for v in model.model.objective.variables}, set(time_ids))
        best = inf
        independent_best = inf
        for assignment in product((0, 1), repeat=count):
            values = dict(enumerate(assignment))
            bits = {v.vehicle_id: np.array([values[i] for i in slot_ids[v.vehicle_id]]).reshape(v.x.shape)
                    for v in model.vehicles}
            legal = all(abs(polynomial_value(poly, values) - rhs) <= 1e-6 if str(op) == "EQ"
                        else polynomial_value(poly, values) <= rhs + 1e-6 for poly, op, rhs in expressions)
            if not legal:
                with self.assertRaises(ValueError):
                    model.decode_bits(bits, time_bits=[values[i] for i in time_ids])
                continue
            selected_time = [values[i] for i in time_ids]
            orders = model.decode_bits(bits, time_bits=selected_time)
            time_min = model.time_grid.decode(selected_time)
            self.assertEqual(polynomial_value(model.model.objective, values), time_min)
            rep = max(evaluate_base_representative_route(problem, v.base_id, orders[v.vehicle_id],
                                                         v.data.candidates).last_recovery_min
                      for v in model.vehicles)
            self.assertLessEqual(rep, time_min)
            best = min(best, time_min)
            independent_best = min(independent_best, max(ceil(rep / 5), model.time_grid.lower_tick) * 5)
        self.assertTrue(np.isfinite(best))
        self.assertEqual(best, independent_best)
        converted, _ = model.model.to_intermediate_model(AmplifyAEClient().acceptable_degrees)
        self.assertEqual(len(converted.variables), count)

    def test_fixed_grid_has_no_time_variables_and_keeps_seed_feasible(self):
        problem = line_problem({"s": (0, 0)}, length=1000, driving_minutes=10)
        bases = build_base_representatives(problem)
        model = build_direct_model(problem, bases, {0: 1, 1: 1}, 1, 12.9, 13, delta=1)
        self.assertIsNone(model.time_bits)
        self.assertEqual(model.size()["variables"], 2)
        values = {"B-1": [[1]], "B-2": [[0]]}
        self.assertEqual(model.decode_bits(values), {"B-1": ("s",), "B-2": ()})
        self.assertEqual(model.time_grid.decode(None), 13)


class DirectSearchTest(unittest.TestCase):
    def test_every_eligible_allocation_is_called_before_retry_and_misses_do_not_exclude_it(self):
        problem = clustered_problem((6, 2), (2, 2))
        capacities = []

        def backend(model, _):
            capacities.append(tuple(v.x.shape[0] for v in model.vehicles))
            if len(capacities) == 5:
                raise TimeoutError("finish the scripted test")
            return AnnealingResult()

        result = solve_direct_cvrp(problem, solver=backend, settings=SearchSettings(search_seconds=5))
        ordered = sorted(result.allocations,
                         key=lambda a: (a.initial.refined.recovery_min, tuple(sorted(a.spares))))
        expected = [tuple(min(a.capacities[v.idx], result.recovery_upper_bound) for v in problem.vehicles)
                    for a in ordered]
        self.assertEqual(capacities, expected + expected[:2])
        self.assertEqual(result.best, result.initial_best)
        self.assertEqual(result.stop_reason, "WALL_TIME_LIMIT")
        self.assertEqual(sum(c["round"] == 1 for a in result.allocations for c in a.calls), 3)

    def test_backend_failure_on_one_allocation_still_attempts_the_rest(self):
        problem = clustered_problem((6, 2), (2, 2))
        calls = []

        def backend(model, _):
            calls.append(model)
            if len(calls) == 2:
                return AnnealingResult()
            raise RuntimeError("backend error")

        result = solve_direct_cvrp(problem, solver=backend, settings=SearchSettings(search_seconds=5))
        self.assertEqual(len(calls), 6)
        self.assertEqual(result.stop_reason, "BACKEND_ERROR")
        self.assertEqual(result.best, result.initial_best)
        self.assertTrue(all([log["round"] for log in a.calls] == [1, 2] for a in result.allocations))

    def test_refined_incumbent_is_verified_and_reported_separately_from_time_bound(self):
        sensors = {"0": (2600, 200), "1": (2000, 700), "2": (2000, 1900), "3": (5200, 2200)}
        problem = line_problem(sensors, length=6000, driving_minutes=30, spacing=2000)
        calls = []

        def backend(model, _):
            calls.append(model)
            if len(calls) > 1:
                raise TimeoutError("finish the scripted test")
            left, right = model.vehicles
            orders = {left.vehicle_id: ("1", "3"), right.vehicle_id: ("2", "0")}
            return AnnealingResult((orders,), 1, solver_times_min=(63,))

        result = solve_direct_cvrp(problem, solver=backend, settings=SearchSettings(search_seconds=5))
        self.assertEqual(result.best_source, "AMPLIFY_REFINED")
        self.assertEqual(result.best.solver_time_min, 63)
        self.assertAlmostEqual(result.best.representative.recovery_min, 62)
        self.assertLess(result.best.refined.recovery_min, 62)
        self.assertEqual(calls[1].time_grid.upper_tick, 62)
        log = result.allocations[0].calls[0]
        self.assertEqual(log["candidate_times"], [dict(solver_time_min=63, representative_min=62,
                                                      refined_min=result.best.refined.recovery_min, reused=False)])
        self.assertEqual(verify_cvrp_routes(problem, result.best.refined.routes, result.best.refined.spares, 4)[0], [])

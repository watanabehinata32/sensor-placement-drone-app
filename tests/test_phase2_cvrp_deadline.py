from dataclasses import replace
from itertools import permutations, product
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
import unittest
from unittest.mock import patch

import numpy as np

from core.config import Config
from core.phase2_cvrp import (
    CvrpRoadNetwork,
    FixedOrderResult,
    build_cvrp_problem,
    evaluate_base_representative_route,
    optimize_launch_sites,
)
from core.phase2_cvrp_ae import AnnealingResult, check_constraint_account, check_constraint_sdk
from core.phase2_cvrp_deadline import SearchSettings, solve_deadline_cvrp, verify_cvrp_routes
from core.phase2_cvrp_model import build_base_representatives, build_deadline_model

from test_phase2_cvrp import line_problem, road


def clustered_problem(counts, vehicles_per_base, unreachable=0):
    """各拠点は別々の連結成分。センサーは各拠点の数百m以内に配置する。"""
    nodes, roads, sensors, bases = {}, [], {}, []
    for i, (count, vehicles) in enumerate(zip(counts, vehicles_per_base, strict=True)):
        home, edge = f"h{i}", f"e{i}"
        nodes[home], nodes[edge] = (15_000 * i, 0), (15_000 * i + 1000, 0)
        roads.append(road(f"r{i}", home, edge, nodes, 2))
        bases.append(dict(base_id=f"B{i+1}", node_id=home, vehicles=vehicles))
        for j in range(count):
            sensors[f"s{i}-{j:02}"] = (15_000 * i + (j % 9) * 100, 50)
    for i in range(unreachable):
        sensors[f"far-{i}"] = (-10_000, i)
    cfg = Config()
    cfg.fleet.spare_total = 1
    return build_cvrp_problem(CvrpRoadNetwork(roads, nodes, sensors, cfg), (), sensors, bases)


def polynomial_value(poly, bits):
    return sum(coefficient for terms, coefficient in poly.as_dict().items() if all(bits.get(i, 0) for i in terms))


class RepresentativeModelTest(unittest.TestCase):
    def test_representatives_can_differ_by_base(self):
        nodes = {"A0": (0, 0), "A1": (1000, 0), "B0": (0, 300), "B1": (1000, 300)}
        roads = [road("A", "A0", "A1", nodes, 2), road("B", "B0", "B1", nodes, 2)]
        sensors = {"s": (250, 250), "t": (750, 250)}
        bases = [{"base_id": b, "node_id": b + "0"} for b in ("A", "B")]
        problem = build_cvrp_problem(CvrpRoadNetwork(roads, nodes, sensors), (), sensors, bases)
        table = build_base_representatives(problem)
        self.assertAlmostEqual(table["A"].candidates["s"].flight_distance_m, 250)
        self.assertAlmostEqual(table["B"].candidates["s"].flight_distance_m, 50)
        self.assertNotEqual(table["A"].candidates["s"].launch_id, table["B"].candidates["s"].launch_id)
        for b, data in table.items():
            plan = evaluate_base_representative_route(problem, b, ("s", "t"), data.candidates)
            np.testing.assert_allclose(
                data.recovery_gap_min, data.times.transition_min
                - data.times.recovery_offset_min[:, None] + data.times.recovery_offset_min[None, :],
            )
            self.assertAlmostEqual(data.recovery_gap_min[0, 1], plan.stops[1].recovery_min - plan.stops[0].recovery_min)

    def test_algebra_equals_exhaustive_decoding_and_time_table(self):
        problem = line_problem({"s": (100, 200), "t": (1000, 300), "u": (2500, 500)}, spacing=2000)
        bases = build_base_representatives(problem)
        for objective in ("feasibility", "sum"):
            model = build_deadline_model(problem, bases, {0: 2, 1: 1}, 2, 62, objective=objective)
            constraints = [c.conditional for c in model.model.constraints]
            self.assertEqual(len(model.model.variables), 9)
            feasible, unused = 0, 0
            for assignment in product((0, 1), repeat=9):
                bits = dict(enumerate(assignment))
                values = {}
                for v in model.vehicles:
                    values[v.vehicle_id] = np.array([
                        bits[v.x[i, j].as_variable().id] for i, j in np.ndindex(v.x.shape)
                    ], dtype=np.uint8).reshape(v.x.shape)

                legal = all(
                    abs(polynomial_value(poly, bits) - rhs) < 1e-6 if str(op) == "EQ" else
                    polynomial_value(poly, bits) <= rhs + 1e-6
                    for poly, op, rhs in constraints
                )
                if not legal:
                    with self.assertRaises(ValueError):
                        model.decode_bits(values)
                    continue
                orders = model.decode_bits(values)
                feasible += 1
                unused += any(not order for order in orders.values())
                time_sum = 0
                for v in model.vehicles:
                    schedule = evaluate_base_representative_route(problem, v.base_id,
                                                                   orders[v.vehicle_id], v.data.candidates)
                    self.assertAlmostEqual(polynomial_value(v.end_min, bits), schedule.last_recovery_min)
                    time_sum += schedule.last_recovery_min
                self.assertAlmostEqual(polynomial_value(model.model.objective, bits),
                                       time_sum if objective == "sum" else 0)
            self.assertGreater(feasible, 0)
            self.assertGreater(unused, 0)

    def test_rejects_empty_middle_slot_duplicates_bad_deadline_and_missing_transition(self):
        problem = line_problem({"s": (100, 0), "t": (200, 0)}, length=1000, driving_minutes=5)
        bases = build_base_representatives(problem)
        model = build_deadline_model(problem, bases, {0: 2, 1: 2}, 2, 100)
        zero = np.zeros((2, 2), dtype=int)
        order = np.eye(2, dtype=int)
        self.assertEqual(model.decode_bits({"B-1": order, "B-2": zero})["B-1"], ("s", "t"))
        for invalid in ({"B-1": zero, "B-2": [[0, 0], [0, 1]]},
                        {"B-1": [[1, 0], [0, 0]], "B-2": [[1, 0], [0, 0]]}):
            with self.assertRaises(ValueError):
                model.decode_bits(invalid)
        short = build_deadline_model(problem, bases, {0: 2, 1: 2}, 2, 30)
        with self.assertRaises(ValueError):
            short.decode_bits({"B-1": order, "B-2": zero})
        gaps = bases["B"].recovery_gap_min.copy()
        gaps[0, 1] = np.inf
        blocked = build_deadline_model(problem, {"B": replace(bases["B"], recovery_gap_min=gaps)},
                                       {0: 2, 1: 2}, 2, 100)
        with self.assertRaises(ValueError):
            blocked.decode_bits({"B-1": order, "B-2": zero})
        bits = {blocked.vehicles[0].x[0, 0].as_variable().id: 1, blocked.vehicles[0].x[1, 1].as_variable().id: 1}
        banned = [c for c in blocked.model.constraints
                  if str(c.conditional[1]) == "EQ" and c.conditional[0].degree() == 2]
        self.assertTrue(any(polynomial_value(c.conditional[0], bits) > 0 for c in banned))

    def test_sdk_keeps_quadratic_inequality_and_needs_real_account_for_smoke(self):
        self.assertEqual(check_constraint_sdk(), dict(variables=3, constraints=2, quadratic_inequalities=1))
        self.assertEqual(check_constraint_account(""), "TOKEN_MISSING")


class FlowAndSearchTest(unittest.TestCase):
    def test_required_scales_and_full_capacity(self):
        for n in (0, 1, 5, 6, 9, 40, 41, 44):
            with self.subTest(n=n):
                counts = (min(n, 20), max(0, min(n - 20, 10)), max(0, n - 30))
                problem = clustered_problem(counts, (4, 2, 2))
                result = solve_deadline_cvrp(problem)
                self.assertEqual(result.recovery_upper_bound, n)
                self.assertTrue(result.max_recovery_proven)
                self.assertEqual(result.best.refined.recovered, n)
                self.assertEqual(verify_cvrp_routes(problem, result.best.refined.routes, result.best.refined.spares, n)[0], [])
                self.assertLessEqual(result.proven_lower_min, result.best.refined.recovery_min + 1e-6)
                if n == 44:
                    self.assertAlmostEqual(result.capacity_lower_min, 277)
                    self.assertEqual(sorted(len(r.stops) for r in result.best.refined.routes.values()), [5] * 7 + [9])
        connected = clustered_problem((44,), (8,))
        table = build_base_representatives(connected)
        sizes = dict.fromkeys(range(8), 5)
        sizes[0] = 9
        model = build_deadline_model(connected, table, sizes, 44, 500)
        self.assertEqual(model.size()["variables"], 1936)

    def test_spare_allocation_changes_maximum_and_unreachable_is_preserved(self):
        problem = clustered_problem((9, 2), (1, 1), unreachable=1)
        result = solve_deadline_cvrp(problem, solver=lambda *_: AnnealingResult(),
                                     settings=SearchSettings(max_deadlines=2, retries=0))
        self.assertEqual(problem.unreachable_sensor_ids, ("far-0",))
        self.assertEqual([a.flow_upper for a in result.allocations], [7, 11, 7])
        self.assertEqual(result.best.refined.spares, frozenset({0}))
        self.assertEqual(result.best.refined.recovered, 11)
        self.assertTrue(result.max_recovery_proven)
        for i in (0, 2):
            self.assertEqual(result.allocations[i].stop_reason, "BELOW_RECOVERY_TARGET")
            self.assertFalse(result.allocations[i].calls)

    def test_annealing_miss_does_not_change_proven_bound_or_drop_initial(self):
        problem = line_problem({"s": (100, 200), "t": (5000, 200), "u": (4200, 400)}, spacing=2000)
        result = solve_deadline_cvrp(problem, solver=lambda *_: AnnealingResult(),
                                     settings=SearchSettings(max_deadlines=3, retries=1, resolution_min=0.01))
        allocation = result.allocations[0]
        self.assertTrue(all(c["status"] == "NOT_FOUND" for c in allocation.calls))
        self.assertGreater(len(allocation.calls), 0)
        self.assertGreater(allocation.representative_search_floor_min, result.proven_lower_min)
        self.assertEqual(result.best, result.initial_best)
        self.assertTrue(result.max_recovery_proven)
        for i in range(0, len(allocation.calls), 2):
            first, second = allocation.calls[i:i + 2]
            self.assertEqual(first["deadline_min"], second["deadline_min"])
            self.assertEqual((first["attempt"], second["attempt"]), (1, 2))

    def test_exact_test_backend_can_improve_dp_ub_while_representative_ub_stays_separate(self):
        sensors = {"0": (4800, 1300), "1": (3600, 300), "2": (1400, 800), "3": (4400, 200)}
        problem = line_problem(sensors, length=6000, driving_minutes=30, spacing=2000)

        def exhaustive(model, _):
            choices = []
            for order in permutations(sensors):
                for split in range(len(order) + 1):
                    routes = (order[:split], order[split:])
                    end = max(model.representative_recovery(v, seq)
                              for v, seq in zip(model.vehicles, routes, strict=True))
                    if end <= model.deadline_min:
                        choices.append((end, {v.vehicle_id: seq for v, seq in zip(model.vehicles, routes, strict=True)}))
            return AnnealingResult((min(choices, key=lambda c: c[0])[1],), 1) if choices else AnnealingResult()

        result = solve_deadline_cvrp(problem, solver=exhaustive,
                                     settings=SearchSettings(max_deadlines=6, retries=0, resolution_min=0.1))
        self.assertEqual(result.best_source, "AMPLIFY_REFINED")
        self.assertLess(result.best.refined.recovery_min, result.initial_best.refined.recovery_min)
        self.assertLess(result.best.refined.recovery_min, result.best.representative.recovery_min)
        self.assertGreater(result.allocations[0].representative_upper_min, result.best.refined.recovery_min)
        self.assertTrue(isclose(result.best.refined.recovery_min, result.best_annealed.refined.recovery_min))
        for v, plan in result.best.refined.routes.items():
            self.assertEqual(plan.sensor_order, result.best.representative.routes[v].sensor_order)
        self.assertEqual(result.best.refined.recovered, 4)

        # 求解器とは独立に、全担当・全順序・全候補の組を小問題で照合する。
        bases = build_base_representatives(problem)
        def oracle(order, representative):
            pools = [(bases["B"].candidates[s],) if representative else problem.candidates[s] for s in order]
            best = float("inf")
            for choices in product(*pools):
                x = landed = recovery = 0.0
                for i, p in enumerate(choices):
                    arrive_ready = abs(x - p.x) * 30 / 6000 + 10
                    launch = arrive_ready if i == 0 else landed + max(30, arrive_ready)
                    recovery = launch + p.recovery_offset_min
                    landed, x = launch + p.flight_min, p.x
                best = min(best, recovery)
            return best

        all_orders = [(order[:split], order[split:]) for order in permutations(sensors) for split in range(5)]
        opt_rep = min(max(oracle(seq, True) for seq in orders) for orders in all_orders)
        opt_full = min(max(oracle(seq, False) for seq in orders) for orders in all_orders)
        self.assertAlmostEqual(result.allocations[0].representative_upper_min, opt_rep)
        self.assertLess(opt_full, opt_rep)
        self.assertLessEqual(result.proven_lower_min, opt_full)
        self.assertLessEqual(opt_full, result.best.refined.recovery_min + 1e-6)

    def test_flow_upper_is_not_proven_without_a_feasible_witness(self):
        problem = line_problem({"s": (400, 200)}, length=1000)

        def constrained(problem, base, sensors, **kwargs):
            if sensors:
                return FixedOrderResult(base, sensors, (), float("inf"), float("inf"))
            return optimize_launch_sites(problem, base, sensors, **kwargs)

        with patch("core.phase2_cvrp_deadline.optimize_launch_sites", constrained):
            result = solve_deadline_cvrp(problem)
        self.assertEqual(result.recovery_upper_bound, 1)
        self.assertEqual(result.best.refined.recovered, 0)
        self.assertFalse(result.max_recovery_proven)
        self.assertFalse(result.full_time_proven)
        self.assertEqual(result.stop_reason, "FLOW_UPPER_UNVERIFIED")

    def test_backend_error_keeps_initial_and_omits_error_message(self):
        problem = line_problem({"s": (100, 200), "t": (5000, 200), "u": (4200, 400)}, spacing=2000)

        def unavailable(*_):
            raise RuntimeError("このメッセージはログに含まれてはいけない")

        result = solve_deadline_cvrp(problem, solver=unavailable,
                                     settings=SearchSettings(resolution_min=0.01))
        self.assertEqual(result.stop_reason, "BACKEND_ERROR")
        self.assertEqual(result.best, result.initial_best)
        call = result.allocations[0].calls[0]
        self.assertEqual(call["error_type"], "RuntimeError")
        self.assertNotIn("ログに", str(call))

    def test_classical_seed_is_reproducible_across_process_hash_seeds(self):
        code = """import json
from core.phase2_cvrp import build_cvrp_problem
from core.phase2_cvrp_deadline import solve_deadline_cvrp
from tools.check_cvrp_v01 import load_case

result = solve_deadline_cvrp(build_cvrp_problem(*load_case("16")))
print(json.dumps([
    [allocation.initial.refined.recovery_min,
     {vehicle: route.sensor_order for vehicle, route in allocation.initial.refined.routes.items()}]
    for allocation in result.allocations
], sort_keys=True))
"""
        root = Path(__file__).resolve().parents[1]
        outcomes = [
            subprocess.check_output([sys.executable, "-B", "-c", code], cwd=root,
                                    env={**os.environ, "PYTHONHASHSEED": seed}, text=True)
            for seed in ("101", "202")
        ]
        self.assertEqual(*outcomes)

    def test_api_timeout_keeps_initial_plan(self):
        problem = line_problem({"s": (100, 200), "t": (5000, 200), "u": (4200, 400)}, spacing=2000)

        def slow(*_):
            sleep(0.25)
            return AnnealingResult()

        result = solve_deadline_cvrp(problem, solver=slow,
                                     settings=SearchSettings(search_seconds=0.05, resolution_min=0.01))
        self.assertEqual(result.stop_reason, "WALL_TIME_LIMIT")
        self.assertEqual(result.best, result.initial_best)
        self.assertTrue(result.max_recovery_proven)


if __name__ == "__main__":
    unittest.main()

from itertools import product
from math import inf
import unittest
from unittest.mock import patch

import numpy as np

from core.config import Config
from core.phase2_cvrp import (
    CvrpRoadNetwork, build_cvrp_problem, evaluate_base_representative_route, optimize_launch_sites,
)
from core.phase2_cvrp_ae import AnnealingResult
from core.phase2_cvrp_deadline import PlanStages, SearchSettings, _plan, prepare_cvrp, verify_cvrp_routes
from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
from core.phase2_cvrp_model import VisitScope, build_base_representatives, build_deadline_model
from core.phase2_cvrp_subproblem import (
    RepresentativeScorer, Subproblem, _strict_vector, _verify_seed, evaluate_partial, select_subproblems,
)
from test_phase2_cvrp import road
from test_phase2_cvrp_deadline import clustered_problem, polynomial_value


def line_fleet(sensors, vehicles=3):
    cfg = Config()
    cfg.road.launch_spacing_m = 500
    nodes = {"home": (0, 0), "end": (12_000, 0)}
    net = CvrpRoadNetwork([road("R", "home", "end", nodes, 100)], nodes, sensors, cfg)
    return build_cvrp_problem(net, (), sensors, [{"base_id": "B", "node_id": "home", "vehicles": vehicles}])


class SubproblemModelTest(unittest.TestCase):
    def test_44_maximal_variable_counts(self):
        problem = clustered_problem((44,), (8,))
        bases = build_base_representatives(problem)
        capacities = {v.idx: (9 if v.idx == 0 else 5) for v in problem.vehicles}
        for targets, count, expected in (((1, 2), 10, 100), ((0, 1), 14, 196),
                                          ((1, 2, 3), 15, 225), ((0, 1, 2), 19, 361)):
            with self.subTest(targets=targets):
                ids = tuple(problem.vehicles[i].vehicle_id for i in targets)
                scope = VisitScope(ids, tuple(problem.candidates)[:count])
                model = build_deadline_model(problem, bases, capacities, count, 999, objective="sum", scope=scope)
                self.assertEqual(model.size()["variables"], expected)
                self.assertEqual(tuple(v.vehicle_id for v in model.vehicles), ids)

    def test_all_binary_assignments_match_scoped_constraints_and_representative_sum(self):
        problem = line_fleet({"a": (400, 200), "b": (2500, 100), "ignored": (4000, 200)})
        bases = build_base_representatives(problem)
        ids = tuple(v.vehicle_id for v in problem.vehicles[:2])
        scope = VisitScope(ids, ("a", "b"))
        model = build_deadline_model(problem, bases, {0: 2, 1: 1, 2: 5}, 2, 55, objective="sum", scope=scope)
        feasible_times = []
        for assignment in product((0, 1), repeat=model.size()["variables"]):
            actual = dict(enumerate(assignment))
            arrays = {v.vehicle_id: np.array([actual[v.x[i, j].as_variable().id]
                                              for i, j in np.ndindex(v.x.shape)]).reshape(v.x.shape)
                      for v in model.vehicles}
            allowed = all(abs(polynomial_value(poly, actual) - rhs) <= 1e-6 if str(op) == "EQ"
                          else polynomial_value(poly, actual) <= rhs + 1e-6
                          for poly, op, rhs in (cons.conditional for cons in model.model.constraints))
            if not allowed:
                with self.assertRaises(ValueError):
                    model.decode_bits(arrays)
                continue
            orders = model.decode_bits(arrays)
            rep_sum = sum(evaluate_base_representative_route(problem, v.base_id, orders[v.vehicle_id],
                                                             bases[v.base_id].candidates).last_recovery_min
                          for v in model.vehicles)
            self.assertAlmostEqual(polynomial_value(model.model.objective, actual), rep_sum)
            feasible_times.append(rep_sum)
        self.assertGreater(len(feasible_times), 0)

    def test_scope_forbids_unreachable_cross_base_assignments(self):
        problem = clustered_problem((1, 1), (1, 1))
        bases = build_base_representatives(problem)
        scope = VisitScope(tuple(v.vehicle_id for v in problem.vehicles), tuple(problem.candidates))
        model = build_deadline_model(problem, bases, {0: 2, 1: 1}, 2, 200, objective="sum", scope=scope)
        self.assertEqual(model.vehicles[0].data.times.sensor_ids, ("s0-00",))
        self.assertEqual(model.vehicles[1].data.times.sensor_ids, ("s1-00",))
        self.assertEqual(model.decode_bits({"B1-1": [[1], [0]], "B2-1": [[1]]}),
                         {"B1-1": ("s0-00",), "B2-1": ("s1-00",)})
        with self.assertRaises(ValueError):
            model.decode_bits({"B1-1": [[0], [0]], "B2-1": [[1]]})


class SubproblemSearchTest(unittest.TestCase):
    def test_merge_only_touches_selected_vehicles_and_flags_local_only_improvement(self):
        problem = line_fleet({"a": (5000, 90), "b": (1000, 60), "c": (2500, 100),
                              "d": (7000, 100), "e": (8500, 200), "f": (10300, 100)})
        prep = prepare_cvrp(problem, SearchSettings())
        a, b, fixed = (v.vehicle_id for v in problem.vehicles)
        original = {a: ("a", "b"), b: ("c",), fixed: ("d", "e", "f")}
        allocation = prep.allocations[0]
        start = _plan(problem, prep.bases, original, allocation.spares, prep.timings, cache=prep.cache)
        current = PlanStages(None, start)
        part = Subproblem(VisitScope((a, b), ("a", "b", "c")), {a: original[a], b: original[b]}, 3, 1000, 0)
        scorer = RepresentativeScorer(prep.bases, problem.vehicles)
        observed = []

        def tracked(problem, base, order, **kwargs):
            observed.append(order)
            return optimize_launch_sites(problem, base, order, **kwargs)

        with patch("core.phase2_cvrp_local.optimize_launch_sites", side_effect=tracked):
            improved, error = evaluate_partial(problem, part, current, {a: ("b", "a"), b: ("c",)}, allocation,
                                               6, scorer, prep.cache, prep.timings, inf)
        self.assertIsNone(error)
        self.assertEqual(observed, [("b", "a"), ("c",)])
        self.assertIs(improved.refined.routes[fixed], start.routes[fixed])
        self.assertEqual(improved.refined.recovery_min, start.recovery_min)
        self.assertTrue(_strict_vector(improved.refined, start))
        self.assertEqual(verify_cvrp_routes(problem, improved.refined.routes, allocation.spares, 6)[0], [])
        self.assertEqual(evaluate_partial(problem, part, current, {a: ("a", "b", "d"), b: ()}, allocation,
                                          6, scorer, prep.cache, prep.timings, inf)[1], "SENSOR_SCOPE_OR_COUNT")
        allocation.capacities[0] = 1
        self.assertEqual(evaluate_partial(problem, part, current, {a: ("a", "b"), b: ("c",)}, allocation,
                                          6, scorer, prep.cache, prep.timings, inf)[1], "CAPACITY")

    def test_scope_includes_optional_unserved_and_keeps_nstar_and_spare_limits(self):
        problem = clustered_problem((13,), (2,))
        prep = prepare_cvrp(problem, SearchSettings())
        allocation = next(a for a in prep.allocations if a.spares)
        current = allocation.initial
        scorer = RepresentativeScorer(prep.bases, problem.vehicles)
        self.assertEqual(prep.count, 13)
        orders = {v: route.sensor_order for v, route in current.refined.routes.items()}
        self.assertEqual(sorted(map(len, orders.values())), [5, 8])
        original = select_subproblems(problem, prep.bases, current.refined, allocation, 2, scorer, inf)[0]
        model = build_deadline_model(problem, prep.bases, allocation.capacities, original.count,
                                     original.deadline_min, objective="sum", scope=original.scope)
        _verify_seed(model, original)
        self.assertEqual([v.x.shape[0] for v in model.vehicles], [9, 5])

        more = clustered_problem((15,), (2,))
        prep = prepare_cvrp(more, SearchSettings())
        allocation = next(a for a in prep.allocations if a.spares)
        plan = allocation.initial.refined
        scorer = RepresentativeScorer(prep.bases, more.vehicles)
        part = select_subproblems(more, prep.bases, plan, allocation, 2, scorer, inf, include_unserved=True)[0]
        self.assertEqual(part.count, 14)
        self.assertEqual(len(part.scope.sensor_ids), 15)

    def test_tied_bottlenecks_each_appear_in_the_ranked_groups(self):
        problem = line_fleet({"a": (200, 50), "b": (300, 50), "c": (200, 50), "d": (300, 50),
                              "e": (100, 50)}, 4)
        prep = prepare_cvrp(problem, SearchSettings())
        allocation = prep.allocations[0]
        order = {"B-1": ("a", "b"), "B-2": ("c", "d"), "B-3": ("e",), "B-4": ()}
        plan = _plan(problem, prep.bases, order, allocation.spares, prep.timings, cache=prep.cache)
        self.assertEqual(plan.routes["B-1"].last_recovery_min, plan.routes["B-2"].last_recovery_min)
        scorer = RepresentativeScorer(prep.bases, problem.vehicles)
        groups = select_subproblems(problem, prep.bases, plan, allocation, 2, scorer, inf)
        ids = {group.scope.vehicle_ids for group in groups}
        self.assertIn(("B-1", "B-3"), ids)
        self.assertIn(("B-2", "B-3"), ids)
        self.assertNotIn(("B-3", "B-4"), ids)
        self.assertEqual(groups, select_subproblems(problem, prep.bases, plan, allocation, 2, scorer, inf))

    def test_same_checkpoint_retained_after_backend_failure_and_other_groups_tried(self):
        problem = line_fleet({str(i): (1100 * i, 400 + (i % 3) * 200) for i in range(1, 7)}, 4)
        checkpoint = prepare_hybrid_checkpoint(
            problem, settings=HybridSettings(SearchSettings(search_seconds=0.4), warmup_seconds=0),
        )
        calls = []

        def fail(model, _):
            calls.append(tuple(v.vehicle_id for v in model.vehicles))
            raise RuntimeError("simulated")

        result = continue_hybrid_cvrp(checkpoint, group_size=2, solver=fail)
        self.assertEqual(result.best, checkpoint.best)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(result.stop_reason, "BACKEND_ERROR")
        self.assertGreaterEqual(len(checkpoint.best.refined.routes), 3)
        triple = continue_hybrid_cvrp(checkpoint, group_size=3, solver=lambda *_: AnnealingResult())
        self.assertTrue(triple.calls)
        self.assertTrue(all(len(c["vehicle_ids"]) == 3 for c in triple.calls))

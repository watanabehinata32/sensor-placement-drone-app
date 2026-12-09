from dataclasses import replace
from itertools import permutations
from math import fsum, inf
from time import perf_counter
import unittest
from unittest.mock import patch

from core.phase2_cvrp import (
    CvrpRoadNetwork,
    SearchBudgetExpired,
    _drive_minutes,
    build_cvrp_problem,
    optimize_launch_sites,
)
from core.phase2_cvrp_ae import AnnealingResult
from core.phase2_cvrp_cache import CvrpDPCache
from core.phase2_cvrp_deadline import (
    SearchSettings,
    SpareAllocation,
    _plan,
    _plan_key,
    _rank_candidates,
    solve_deadline_cvrp,
    verify_cvrp_routes,
)
from core.phase2_cvrp_model import build_base_representatives, build_deadline_model

from test_phase2_cvrp import line_problem, road


def directed_problem(closed=()):
    nodes = {"A": (0, 0), "B": (3000, 0), "C": (1500, 1000)}
    segments = [
        road("AB", "A", "B", nodes, 100, oneway=True),
        road("BC", "B", "C", nodes, 20, oneway=True),
        road("CA", "C", "A", nodes, 30, oneway=True),
    ]
    sensors = {"s": (0, 50), "t": (3000, 30), "u": (1500, 1100)}
    network = CvrpRoadNetwork(segments, nodes, sensors)
    return build_cvrp_problem(network, closed, sensors, [{"base_id": "B", "node_id": "A", "vehicles": 2}])


class DPCacheTest(unittest.TestCase):
    def test_directed_cached_results_equal_reference_and_reuse_routes_and_legs(self):
        problem = directed_problem()
        problem.candidates.update({s: (p,) for s, p in problem.representatives.items()})
        cache = CvrpDPCache(problem)
        with patch("core.phase2_cvrp._drive_minutes", wraps=_drive_minutes) as drive:
            expected = optimize_launch_sites(problem, "B", ("s", "t"))
            reverse = optimize_launch_sites(problem, "B", ("t", "s"))
            self.assertNotEqual(expected.last_recovery_min, reverse.last_recovery_min)
            self.assertEqual(optimize_launch_sites(problem, "B", ("s", "t"), cache=cache), expected)
            self.assertEqual(optimize_launch_sites(problem, "B", ("t", "s"), cache=cache), reverse)
            self.assertEqual(drive.call_count, 4)
            self.assertEqual(optimize_launch_sites(problem, "B", ("s", "t"), cache=cache), expected)
            self.assertEqual(drive.call_count, 4)
            longer = optimize_launch_sites(problem, "B", ("s", "t", "u"), cache=cache)
            self.assertEqual(drive.call_count, 5)
            self.assertEqual(longer, optimize_launch_sites(problem, "B", ("s", "t", "u")))
        self.assertEqual(cache.routes.stats()["hits"], 1)
        self.assertEqual(cache.drive.stats()["hits"], 1)

    def test_problem_timing_and_pool_changes_are_isolated(self):
        problem = directed_problem()
        cache = CvrpDPCache(problem)
        initial = optimize_launch_sites(problem, "B", ("s", "t"), cache=cache)
        closed = directed_problem(("AB",))
        with self.assertRaises(ValueError):
            optimize_launch_sites(closed, "B", ("s", "t"), cache=cache)
        self.assertEqual(optimize_launch_sites(closed, "B", ("s", "t"), cache=CvrpDPCache(closed)),
                         optimize_launch_sites(closed, "B", ("s", "t")))
        problem.cfg.fleet.charge_min = 200
        updated = optimize_launch_sites(problem, "B", ("s", "t"), cache=cache)
        self.assertNotEqual(initial, updated)
        self.assertEqual(updated, optimize_launch_sites(problem, "B", ("s", "t")))
        problem.cfg.drone.hover_min += 1
        problem.candidates["t"] = tuple(
            replace(p, flight_min=p.flight_min + 1, recovery_offset_min=p.recovery_offset_min + 1)
            for p in problem.candidates["t"]
        )
        with_changed_flight = optimize_launch_sites(problem, "B", ("s", "t"), cache=cache)
        self.assertNotEqual(updated, with_changed_flight)
        self.assertEqual(with_changed_flight, optimize_launch_sites(problem, "B", ("s", "t")))
        self.assertEqual(cache.routes.stats()["hits"], 0)
        self.assertEqual(cache.drive.stats()["hits"], 2)

    def test_cache_can_be_disabled_and_respects_byte_limit(self):
        problem = directed_problem()
        cache = CvrpDPCache(problem, drive_bytes=100, route_bytes=400)
        orders = [(), ("s",), ("t",), ("s", "t")]
        for order in orders:
            self.assertEqual(optimize_launch_sites(problem, "B", order, cache=cache),
                             optimize_launch_sites(problem, "B", order))
        self.assertEqual(cache.drive.stats()["entries"], 0)
        self.assertLessEqual(cache.routes.stats()["peak_bytes"], 400)
        disabled = CvrpDPCache(problem, drive_bytes=0, route_bytes=0)
        for _ in range(2):
            optimize_launch_sites(problem, "B", ("s", "t"), cache=disabled)
        self.assertEqual(disabled.drive.stats()["hits"], 0)
        self.assertEqual(disabled.routes.stats()["hits"], 0)


class CandidateEvaluationTest(unittest.TestCase):
    def test_symmetry_keeps_spares_capacity_and_sensor_order_distinct(self):
        problem = directed_problem()
        a, b = (v.vehicle_id for v in problem.vehicles)
        original = {a: ("s", "t"), b: ("u",)}
        swapped = {a: original[b], b: original[a]}
        reversed_order = {**original, a: ("t", "s")}
        equal = {0: 5, 1: 5}
        unequal = {0: 5, 1: 9}
        key = lambda orders, capacities=equal, spares=frozenset(): _plan_key(problem, orders, capacities, spares)
        self.assertEqual(key(original), key(swapped))
        self.assertNotEqual(key(original), key(reversed_order))
        self.assertNotEqual(key(original, unequal), key(swapped, unequal))
        self.assertNotEqual(key(original, equal, {1}), key(swapped, equal, {1}))
        moved = replace(problem, vehicles=(problem.vehicles[0], replace(problem.vehicles[1], base_id="another")))
        self.assertNotEqual(_plan_key(moved, original, equal, ()), _plan_key(moved, swapped, equal, ()))

    def test_ranking_uses_makespan_then_sum_and_is_deterministic(self):
        problem = directed_problem()
        bases = build_base_representatives(problem)
        capacities = {0: 5, 1: 5}
        allocation = SpareAllocation(frozenset(), capacities, 3, None, None, None)
        model = build_deadline_model(problem, bases, capacities, 3, 300)
        a, b = (v.vehicle_id for v in problem.vehicles)
        orders = tuple({a: seq[:split], b: seq[split:]}
                       for seq in permutations(("s", "t", "u")) for split in (1, 2))
        ranked, duplicates, rejected = _rank_candidates(problem, model, orders, allocation, 3, inf)
        self.assertEqual((len(ranked), duplicates, rejected), (6, 6, 0))
        self.assertEqual(ranked, _rank_candidates(problem, model, orders[::-1], allocation, 3, inf)[0])
        two_scores = []
        for score, plan in ranked:
            ends = [model.representative_recovery(v, plan[v.vehicle_id]) for v in model.vehicles]
            self.assertEqual(score[:2], (max(ends), fsum(ends)))
            two_scores.append(score[:2])
        self.assertEqual(two_scores, sorted(two_scores))

    def test_keeps_verified_annealed_incumbent_when_later_dp_is_interrupted(self):
        sensors = {"0": (2600, 200), "1": (2000, 700), "2": (2000, 1900), "3": (5200, 2200)}
        problem = line_problem(sensors, length=6000, driving_minutes=30, spacing=2000)

        def candidates(model, _):
            choices = []
            a, b = model.vehicles
            for seq in permutations(sensors):
                for split in range(1, len(sensors)):
                    left, right = seq[:split], seq[split:]
                    if left > right:
                        continue
                    end = max(model.representative_recovery(a, left), model.representative_recovery(b, right))
                    if end <= model.deadline_min:
                        choices.append({a.vehicle_id: left, b.vehicle_id: right})
            return AnnealingResult(tuple(choices[::-1]), len(choices))

        completed = []

        def partial(*args, **kwargs):
            if kwargs.get("end_at") is None or kwargs.get("representative"):
                return _plan(*args, **kwargs)
            if completed:
                raise SearchBudgetExpired
            value = _plan(*args, **kwargs)
            completed.append(value)
            return value

        with patch("core.phase2_cvrp_deadline._plan", side_effect=partial):
            result = solve_deadline_cvrp(problem, solver=candidates,
                                         settings=SearchSettings(max_deadlines=8, retries=0, resolution_min=0.01))
        self.assertEqual(result.stop_reason, "WALL_TIME_LIMIT")
        self.assertEqual(result.best_source, "AMPLIFY_REFINED")
        self.assertEqual(result.best.refined, completed[0])
        self.assertEqual(result.best.refined.recovered, 4)
        self.assertEqual(verify_cvrp_routes(problem, result.best.refined.routes, result.best.refined.spares, 4)[0], [])
        calls = [call for allocation in result.allocations for call in allocation.calls]
        self.assertEqual(calls[-1]["verified"], 1)
        self.assertGreater(calls[-1]["unprocessed"], 0)

    def test_expired_dp_does_not_store_partial_result(self):
        problem = directed_problem()
        cache = CvrpDPCache(problem)
        with self.assertRaises(SearchBudgetExpired):
            optimize_launch_sites(problem, "B", ("s", "t"), cache=cache, end_at=perf_counter() - 1)
        self.assertEqual(cache.routes.stats()["entries"], 0)

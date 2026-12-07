import itertools
import math
import unittest

import numpy as np

from core.config import Config
from core.phase2_cvrp import (
    CvrpRoadNetwork,
    build_cvrp_problem,
    evaluate_representative_route,
    optimize_launch_sites,
    verification_instance,
)
from core.phase2_verify import verify_plan


def road(segment_id, u, v, nodes, minutes, *, highway="trunk", oneway=False, launch_ok=True):
    return dict(segment_id=segment_id, from_node=u, to_node=v, coords=[nodes[u], nodes[v]],
                travel_time_s=minutes * 60, highway=highway, oneway=oneway, launch_ok=launch_ok)


def line_problem(positions, *, length=20_000, driving_minutes=100, spacing=250, max_round_trip_km=20.0):
    nodes = {"home": (0, 0), "end": (length, 0)}
    cfg = Config()
    cfg.road.launch_spacing_m = spacing
    segments = [road("road", "home", "end", nodes, driving_minutes)]
    network = CvrpRoadNetwork(segments, nodes, positions, cfg, max_round_trip_km=max_round_trip_km)
    return build_cvrp_problem(network, (), positions, [{"base_id": "B", "node_id": "home", "vehicles": 2}])


class CandidateTest(unittest.TestCase):
    def test_grid_endpoints_and_distinct_projections_are_retained(self):
        sensors = {"s": (250.4, 50), "near": (250.8, 50)}
        problem = line_problem(sensors, length=1000, driving_minutes=5)
        representative = problem.representatives["s"]
        self.assertAlmostEqual(representative.x, 250.4)
        self.assertAlmostEqual(representative.flight_distance_m, 50)
        self.assertEqual(representative.road_segment_ids, ("road",))
        self.assertEqual(representative.reachable_from_bases, ("B",))
        self.assertEqual(representative.returnable_to_bases, ("B",))
        self.assertEqual(
            [round(p.x, 1) for p in sorted(problem.candidates["s"], key=lambda p: p.x)],
            [0.0, 250.0, 250.4, 250.8, 500.0, 750.0, 1000.0],
        )
        again = line_problem(sensors, length=1000, driving_minutes=5)
        self.assertEqual(problem.candidates, again.candidates)
        self.assertEqual(problem.representatives, again.representatives)
        np.testing.assert_array_equal(problem.representative_times.transition_min,
                                      again.representative_times.transition_min)

    def test_excludes_closed_disconnected_and_non_launchable_roads_and_breaks_ties(self):
        nodes = {
            "home": (0, 200), "junction": (0, -200), "north": (1000, 200),
            "south": (1000, -200), "closed_at": (1000, 0),
            "disconnected": (0, 0), "disconnected_end": (800, 0),
            "nonlaunch": (0, 50), "nonlaunch_end": (1000, 50),
        }
        sensors = {"s": (500, 0)}
        segments = [
            road("north", "home", "north", nodes, 2),
            road("south", "junction", "south", nodes, 2),
            road("closed", "home", "closed_at", nodes, 2),
            road("island", "disconnected", "disconnected_end", nodes, 2),
            road("bridge", "home", "junction", nodes, 1, highway="motorway"),
            road("ramp", "home", "nonlaunch", nodes, 1, highway="motorway_link"),
            road("third", "nonlaunch", "nonlaunch_end", nodes, 2, highway="tertiary"),
            road("no_stop", "nonlaunch", "nonlaunch_end", nodes, 2, launch_ok=False),
        ]
        network = CvrpRoadNetwork(segments, nodes, sensors)
        bases = [{"base_id": "B", "node_id": "home"}]
        problem = build_cvrp_problem(network, ("closed",), ("s",), bases)
        options = problem.candidates["s"]
        self.assertEqual({seg for p in options for seg in p.road_segment_ids}, {"north", "south"})
        nearest = [candidate for candidate in options if math.isclose(candidate.flight_distance_m, 200)]
        self.assertEqual(len(nearest), 2)
        self.assertEqual(problem.representatives["s"], min(nearest, key=lambda p: p.launch_id))

    def test_endpoint_lists_only_open_launch_segments_and_parallel_drive_uses_minimum(self):
        nodes = {"home": (0, 0), "point": (1000, 0), "east": (2000, 0), "south": (1000, -1000)}
        segments = [
            road("slow", "home", "point", nodes, 9, highway="motorway"),
            road("quick", "home", "point", nodes, 2, highway="motorway"),
            road("open", "point", "east", nodes, 2),
            road("closed", "point", "south", nodes, 2),
        ]
        network = CvrpRoadNetwork(segments, nodes, {"s": (1000, 0)})
        problem = build_cvrp_problem(network, ("closed",), ("s",), [{"base_id": "B", "node_id": "home"}])
        self.assertEqual(problem.representatives["s"].road_segment_ids, ("open",))
        self.assertAlmostEqual(problem.representative_times.drive_from_base_min[0, 0], 2)

    def test_round_trip_limit_and_empty_candidate_sets(self):
        problem = line_problem({"near": (100, 500), "far": (100, 501)}, max_round_trip_km=1.0)
        self.assertIn("near", problem.representatives)
        self.assertEqual(problem.candidates["far"], ())
        self.assertEqual(problem.unreachable_sensor_ids, ("far",))

        no_roads = CvrpRoadNetwork([], {"home": (0, 0)}, {"s": (0, 0)})
        problem = build_cvrp_problem(no_roads, (), ("s",), [{"base_id": "B", "node_id": "home"}])
        self.assertEqual(problem.candidates["s"], ())
        self.assertEqual(problem.representative_times.transition_min.shape, (0, 0))
        self.assertFalse(optimize_launch_sites(problem, "B", ("s",)).feasible)
        problem = build_cvrp_problem(no_roads, (), ("s",), [{"base_id": "B", "node_id": "home", "vehicles": 0}])
        self.assertEqual(problem.representative_times.base_ids, ())
        self.assertEqual(problem.unreachable_sensor_ids, ("s",))


class TimeMatrixTest(unittest.TestCase):
    def test_flight_drive_charge_and_return_times(self):
        problem = line_problem({"A": (100, 300), "B": (2100, 300), "C": (18100, 300)})
        rep = problem.representative_times
        self.assertEqual(rep.sensor_ids, ("A", "B", "C"))
        self.assertEqual(rep.base_ids, ("B",))
        np.testing.assert_allclose(rep.drive_from_base_min, [[0.5, 10.5, 90.5]])
        np.testing.assert_allclose(rep.first_launch_min, [[10.5, 20.5, 100.5]])
        np.testing.assert_allclose(rep.flight_min, [3.9, 3.9, 3.9])
        np.testing.assert_allclose(rep.recovery_offset_min, [3.45, 3.45, 3.45])
        self.assertAlmostEqual(rep.drive_between_min[0, 1], 10)
        self.assertAlmostEqual(rep.drive_between_min[1, 2], 80)
        self.assertAlmostEqual(rep.transition_min[0, 1], 33.9)
        self.assertAlmostEqual(rep.transition_min[1, 2], 93.9)
        self.assertAlmostEqual(rep.drive_to_base_min[2, 0], 90.5)
        self.assertAlmostEqual(rep.launch_to_return_min[2, 0], 94.4)
        route = evaluate_representative_route(problem, "B", ("A", "B", "C"))
        self.assertAlmostEqual(route.stops[-1].launch_min, 138.3)
        self.assertAlmostEqual(route.last_recovery_min, 141.75)
        self.assertAlmostEqual(route.stops[-1].landing_min, 142.2)
        self.assertAlmostEqual(route.return_min, 232.7)

    def test_one_way_graph_has_unavailable_transitions_and_cannot_strand_vehicle(self):
        nodes = {"home": (0, 0), "a": (1000, 0), "other": (11_000, 0), "b": (12_000, 0)}
        segments = [
            road("left", "home", "a", nodes, 3),
            road("right", "other", "b", nodes, 3),
            road("one_way", "a", "other", nodes, 20, highway="motorway", oneway=True),
        ]
        sensors = {"L": (500, 0), "R": (11500, 0)}
        network = CvrpRoadNetwork(segments, nodes, sensors)
        bases = [{"base_id": "B1", "node_id": "home"}, {"base_id": "B2", "node_id": "other"}]
        problem = build_cvrp_problem(network, (), sensors, bases)
        rep = problem.representative_times
        self.assertTrue(math.isinf(rep.first_launch_min[1, 0]))
        self.assertTrue(math.isinf(rep.transition_min[1, 0]))
        self.assertTrue(math.isfinite(rep.transition_min[0, 1]))
        self.assertTrue(math.isinf(rep.launch_to_return_min[1, 0]))
        self.assertEqual(problem.representatives["R"].returnable_to_bases, ("B2",))
        self.assertFalse(optimize_launch_sites(problem, "B1", ("L", "R")).feasible)
        self.assertFalse(optimize_launch_sites(problem, "B2", ("R", "L")).feasible)
        self.assertTrue(optimize_launch_sites(problem, "B2", ("R",)).feasible)

        only_left = build_cvrp_problem(network, (), sensors, bases[:1])
        self.assertEqual(only_left.candidates["R"], ())
        closed = build_cvrp_problem(network, ("one_way",), sensors, bases)
        self.assertTrue(np.isinf(closed.representative_times.transition_min[0, 1]))


class FixedOrderTest(unittest.TestCase):
    def test_exhaustive_combinations_same_order_and_independent_verification(self):
        sensors = {"s1": (2700, 800), "s2": (5700, 1100), "s3": (4100, 500)}
        problem = line_problem(sensors, length=6000, driving_minutes=60, spacing=2000)
        order = ("s2", "s1", "s3")
        representative = evaluate_representative_route(problem, "B", order)
        result = optimize_launch_sites(problem, "B", order)
        best = best_return = math.inf
        for choices in itertools.product(*(problem.candidates[s] for s in order)):
            # 一本道上の走行は座標差×0.01分。飛行時間もセンサー座標から数え直す。
            x, landing = 0, 0
            for i, (sensor_id, candidate) in enumerate(zip(order, choices, strict=True)):
                ready = abs(x - candidate.x) * 0.01 + 10
                launch = ready if i == 0 else landing + max(ready, 30)
                outbound = math.dist(sensors[sensor_id], (candidate.x, candidate.y)) / (40_000 / 60)
                recovery = launch + outbound + 3
                landing = recovery + outbound
                x = candidate.x
            best = min(best, recovery)
            best_return = min(best_return, landing + x * 0.01)
        self.assertTrue(result.feasible)
        self.assertEqual(result.sensor_order, order)
        self.assertEqual(tuple(stop.candidate.sensor_id for stop in result.stops), order)
        self.assertAlmostEqual(result.last_recovery_min, best)
        self.assertGreater(result.return_min, best_return)
        self.assertLess(result.last_recovery_min, representative.last_recovery_min)
        inst, routes = verification_instance(problem, {"B-2": result})
        self.assertEqual(tuple(routes), (1,))
        self.assertEqual(tuple(inst.flights[i].sensors[0] for i in routes[1]), order)
        verification = verify_plan(inst, routes, allow_unserved=False)
        self.assertEqual(verification["violations"], [])
        self.assertAlmostEqual(verification["makespan_recovery"], result.last_recovery_min)
        self.assertAlmostEqual(verification["makespan_return"], result.return_min)

    def test_empty_and_invalid_orders(self):
        problem = line_problem({"s": (100, 200)})
        empty = optimize_launch_sites(problem, "B", ())
        self.assertTrue(empty.feasible)
        self.assertEqual((empty.stops, empty.last_recovery_min, empty.return_min), ((), 0.0, 0.0))
        with self.assertRaises(ValueError):
            optimize_launch_sites(problem, "B", ("s", "s"))
        with self.assertRaises(ValueError):
            optimize_launch_sites(problem, "other", ("s",))
        with self.assertRaises(KeyError):
            optimize_launch_sites(problem, "B", ("unknown",))


if __name__ == "__main__":
    unittest.main()

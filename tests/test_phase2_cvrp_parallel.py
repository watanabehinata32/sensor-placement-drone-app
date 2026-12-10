from dataclasses import replace
from math import inf
from threading import Event
from time import perf_counter, sleep
import unittest
from unittest.mock import patch

from core.phase2_cvrp import SearchBudgetExpired
from core.phase2_cvrp_ae import AnnealingResult
from core.phase2_cvrp_deadline import PlanStages, SearchSettings, _plan, prepare_cvrp, verify_cvrp_routes
from core.phase2_cvrp_hybrid import HybridSettings, prepare_hybrid_checkpoint
from core.phase2_cvrp_model import VisitScope
from core.phase2_cvrp_parallel import (
    DispatchSnapshot, _ParallelSearch, _merge_part, continue_parallel_cvrp, evaluate_reply,
)
from core.phase2_cvrp_subproblem import RepresentativeScorer, Subproblem
from test_phase2_cvrp_subproblem import line_fleet


class ResponseIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.problem = line_fleet({"a": (5000, 90), "b": (1000, 60), "c": (2500, 100), "d": (1500, 100),
                                  "e": (250, 120), "f": (650, 100)}, 4)
        self.problem.cfg.fleet.spare_total = 1
        self.prep = prepare_cvrp(self.problem, SearchSettings())
        self.allocation = self.prep.allocations[0]
        self.scorer = RepresentativeScorer(self.prep.bases, self.problem.vehicles)
        self.orders = {"B-1": ("a", "b"), "B-2": ("c",), "B-3": ("d",), "B-4": ("e", "f")}
        self.old = self._plan(self.orders, self.allocation)
        target = {v: order for v, order in self.orders.items() if v != "B-4"}
        deadline = max(self.scorer.end(v, order) for v, order in target.items())
        part = Subproblem(VisitScope(tuple(target), ("a", "b", "c", "d")), target, 4, deadline, 0)
        self.snapshot = DispatchSnapshot.capture("case", 1, self.old, part, self.allocation, self.scorer)
        self.response = AnnealingResult((target | {"B-1": ("b", "a")},), 1)
        self.allocation_map = {self.allocation.spares: self.allocation}

    def _plan(self, orders, allocation):
        plan = _plan(self.problem, self.prep.bases, orders, allocation.spares, self.prep.timings,
                     cache=self.prep.cache)
        self.assertIsNotNone(plan)
        return PlanStages(None, plan)

    def _reply(self, latest, *, end_at=inf, instance_id="case"):
        log = {}
        plan, method = evaluate_reply(
            self.problem, self.snapshot, instance_id, latest, 2, self.allocation_map, 6,
            self.response, self.scorer, self.prep.cache, self.prep.timings, log, end_at,
        )
        return plan, method, log

    def test_snapshot_is_immutable_and_latest_outside_route_is_preserved(self):
        latest = self._plan(self.orders | {"B-4": ("f", "e")}, self.allocation)
        with self.assertRaises(TypeError):
            self.snapshot.part.orders["B-1"] = ("a",)
        with self.assertRaises(TypeError):
            self.snapshot.plan.refined.routes["B-4"] = latest.refined.routes["B-4"]
        self.old.refined.routes["B-4"] = latest.refined.routes["B-4"]
        self.assertEqual(self.snapshot.plan.refined.routes["B-4"].sensor_order, ("e", "f"))

        best, method, log = self._reply(latest)
        self.assertTrue(log["stale"])
        self.assertEqual(method, "DIRECT")
        self.assertEqual(log["direct_verified"], 1)
        self.assertIs(best.refined.routes["B-4"], latest.refined.routes["B-4"])
        self.assertLess(best.refined.recovery_min, latest.refined.recovery_min)
        self.assertEqual(verify_cvrp_routes(self.problem, best.refined.routes, best.refined.spares, 6)[0], [])

    def test_stale_changed_sensors_are_only_considered_as_a_standalone_plan(self):
        latest = self._plan(self.orders | {"B-3": ("e",), "B-4": ("d", "f")}, self.allocation)
        best, method, log = self._reply(latest)
        self.assertEqual(log["direct_block_reason"], "TARGET_SENSORS_CHANGED")
        self.assertEqual(log["direct_verified"], 0)
        self.assertEqual(method, "STANDALONE")
        self.assertEqual(best.refined.routes["B-4"].sensor_order, ("e", "f"))
        self.assertLess(best.refined.recovery_min, latest.refined.recovery_min)

    def test_other_spare_capacity_or_instance_prevents_direct_merge(self):
        changed = next(a for a in self.prep.allocations if a.spares)
        latest = self._plan(self.orders, changed)
        self.allocation_map[changed.spares] = changed
        _, _, log = self._reply(latest)
        self.assertEqual(log["direct_block_reason"], "SPARE_CHANGED")
        changed_capacity = replace(self.allocation, capacities=self.allocation.capacities | {0: 8})
        _, reason = _merge_part(self.snapshot, "case", self.old, changed_capacity, self.problem, 6)
        self.assertEqual(reason, "CAPACITY_CHANGED")
        best, method, log = self._reply(self.old, instance_id="other")
        self.assertEqual((best, method), (self.old, None))
        self.assertEqual(log["direct_block_reason"], "INSTANCE_CHANGED")

    def test_standalone_verified_improvement_survives_interrupted_direct_evaluation(self):
        latest = self._plan(self.orders | {"B-4": ("f", "e")}, self.allocation)
        from core.phase2_cvrp_subproblem import evaluate_partial

        with patch("core.phase2_cvrp_parallel.evaluate_partial", side_effect=(
            evaluate_partial(self.problem, self.snapshot.part, self.snapshot.plan, self.response.orders[0],
                             self.allocation, 6, self.scorer, self.prep.cache, self.prep.timings, inf),
            SearchBudgetExpired,
        )):
            best, method, log = self._reply(latest)
        self.assertEqual(method, "STANDALONE")
        self.assertEqual(log["candidates"][0]["direct_error"], "WALL_TIME_LIMIT")
        self.assertLess(best.refined.recovery_min, latest.refined.recovery_min)


class ParallelExecutionTest(unittest.TestCase):
    def setUp(self):
        self.problem = line_fleet({str(i): (1100 * i, 400 + (i % 3) * 200) for i in range(1, 7)}, 4)
        self.checkpoint = prepare_hybrid_checkpoint(
            self.problem, settings=HybridSettings(SearchSettings(search_seconds=0.45), warmup_seconds=0),
        )

    def test_classical_dp_progresses_while_delayed_ae_waits_and_jobs_do_not_overlap(self):
        entered, classical_during_wait = Event(), Event()
        outstanding = []
        from core.phase2_cvrp_local import _candidate

        def delayed(*_):
            outstanding.append(1)
            entered.set()
            classical_during_wait.wait(0.2)
            sleep(0.06)
            outstanding.pop()
            return AnnealingResult()

        def observe(*args, **kwargs):
            if entered.is_set() and outstanding:
                self.assertEqual(len(outstanding), 1)
                classical_during_wait.set()
            return _candidate(*args, **kwargs)

        with patch("core.phase2_cvrp_local._candidate", side_effect=observe):
            result = continue_parallel_cvrp(self.checkpoint, solver=delayed)
        self.assertTrue(classical_during_wait.is_set())
        self.assertGreater(result.seconds["ae_classical_overlap"], 0.02)
        self.assertTrue(result.calls)
        self.assertLessEqual(result.best.refined.recovery_min, self.checkpoint.best.refined.recovery_min)
        self.assertEqual(result.best.refined.recovered, self.checkpoint.prepared.count)
        values = [p.recovery_min for p in result.progress]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_backend_error_and_timeout_return_verified_classical_incumbent(self):
        active = Event()

        def broken(*_):
            raise RuntimeError("Connection timeout")

        def too_late(*_):
            active.set()
            sleep(0.7)
            return AnnealingResult()

        for mock in (broken, too_late):
            with self.subTest(backend=mock.__name__):
                outcome = continue_parallel_cvrp(self.checkpoint, solver=mock)
                self.assertTrue(outcome.calls)
                self.assertLessEqual(outcome.best.refined.recovery_min, self.checkpoint.best.refined.recovery_min)
                self.assertEqual(verify_cvrp_routes(self.problem, outcome.best.refined.routes,
                                                    outcome.best.refined.spares, self.checkpoint.prepared.count)[0], [])
        self.assertTrue(active.is_set())
        self.assertEqual(outcome.stop_reason, "WALL_TIME_LIMIT")
        self.assertEqual(outcome.calls[-1]["remote_job_status"], "UNKNOWN")

    def test_feedback_is_consumed_once_at_allocation_boundary_and_obsolete_feedback_is_dropped(self):
        checkpoint = self.checkpoint
        timing = perf_counter()
        controller = _ParallelSearch(checkpoint, checkpoint.prepared.allocations, checkpoint.prepared.cache,
                                     checkpoint.prepared.timings.copy(), lambda *_: AnnealingResult(), timing, timing + 1)
        controller.ae_disabled = True
        allocation = next(a for a in checkpoint.prepared.allocations if a.spares == checkpoint.best.refined.spares)
        used = {}
        controller.feedback = controller.version, checkpoint.best, used
        self.assertIsNone(controller.service())
        self.assertNotIn("feedback", used)
        self.assertIs(controller.service(allocation), checkpoint.best)
        self.assertEqual(controller.feedback_count, 1)
        self.assertIsNone(controller.service(allocation))
        stale = {}
        controller.feedback = controller.version - 1, checkpoint.best, stale
        self.assertIsNone(controller.service(allocation))
        self.assertEqual(stale["feedback"], "SUPERSEDED")

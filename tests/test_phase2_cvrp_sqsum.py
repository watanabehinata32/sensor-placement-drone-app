"""CVRP の 2 乗和目的（objective="sqsum"、車両別補助変数 τ[v]）の定式化と配線を確かめる（phase2-sqsum）.

確かめること
  1. 小問題の全ビット列で、制約の成否・目的値・最適値を、モデルを使わない独立計算と照合する
  2. 締切の判定が量子化で変わらない（2 乗和と 1 乗和で、締切を満たす巡回の集合が一致する）
  3. 1 乗和（sum）と feasibility のモデルは従来のまま（τ を作らない）
  4. 締切探索・部分問題型・並行探索型・AE ワーカー・Web の設定まで、目的の選択が届く
"""
from itertools import permutations, product
from math import ceil, inf, isclose
from multiprocessing import Pipe
from threading import Thread
import unittest

import numpy as np
from amplify import AmplifyAEClient

from core.phase2_cvrp import evaluate_base_representative_route
from core.phase2_cvrp_ae import AnnealingResult, _solve_in_worker
from core.phase2_cvrp_deadline import SearchSettings, solve_deadline_cvrp, verify_cvrp_routes
from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
from core.phase2_cvrp_model import SquareSumGrid, VisitScope, build_base_representatives, build_deadline_model
from core.phase2_cvrp_parallel import continue_parallel_cvrp
from test_phase2_cvrp import line_problem
from test_phase2_cvrp_deadline import clustered_problem
from test_phase2_cvrp_subproblem import line_fleet

SENSORS = {"s": (100, 200), "t": (1000, 300), "u": (2500, 500)}
CAPACITIES = {0: 2, 1: 1}
COUNT, DEADLINE = 2, 62


def _compiled(poly):
    return [(tuple(key), coefficient) for key, coefficient in poly.as_dict().items()]


def _value(compiled, bits):
    return sum(c for key, c in compiled if all(bits[i] for i in key))


def _legal(constraints, bits):
    for compiled, op, rhs in constraints:
        value = _value(compiled, bits)
        if (abs(value - rhs) > 1e-6) if op == "EQ" else (value > rhs + 1e-6):
            return False
    return True


def _slot_values(model, bits):
    return {v.vehicle_id: np.array([bits[v.x[i, j].as_variable().id] for i, j in np.ndindex(v.x.shape)],
                                   dtype=np.uint8).reshape(v.x.shape) for v in model.vehicles}


def _quantized_square(end_min, delta, deadline):
    """モデルを使わない目的の最小値: τ = delta·ceil(T/delta) の 2 乗 / D（未使用車は 0）."""
    return (delta * max(0, ceil(end_min / delta - 1e-9))) ** 2 / deadline


def _oracle_plans(problem, model):
    """全担当・全順序から、代表地点で締切を満たす計画と各車の T[v]（モデルを使わない）."""
    plans = {}
    vehicles = model.vehicles
    for chosen in permutations(SENSORS, COUNT):
        for owners in product(range(len(vehicles)), repeat=COUNT):
            orders = {v.vehicle_id: tuple(s for s, o in zip(chosen, owners) if o == k) for k, v in enumerate(vehicles)}
            if any(len(orders[v.vehicle_id]) > CAPACITIES[problem.vehicles[k].idx] for k, v in enumerate(vehicles)):
                continue
            ends = {}
            for v in vehicles:
                order = orders[v.vehicle_id]
                ends[v.vehicle_id] = (evaluate_base_representative_route(problem, v.base_id, order, v.data.candidates)
                                      .last_recovery_min if order else 0.0)
            if all(np.isfinite(t) and t <= DEADLINE + 1e-6 for t in ends.values()):
                plans[tuple(sorted(orders.items()))] = ends
    return plans


class SquareSumGridTest(unittest.TestCase):
    def test_bits_cover_the_deadline_including_decimal_boundaries(self):
        for deadline, delta, upper, bits in ((62, 5, 13, 4), (60, 5, 12, 4), (62, 20, 4, 3), (62, 31, 2, 2),
                                             (2.1, 0.3, 7, 3), (360, 1, 360, 9), (0, 1, 0, 0)):
            with self.subTest(deadline=deadline, delta=delta):
                grid = SquareSumGrid.from_deadline(deadline, delta)
                self.assertEqual((grid.upper_tick, grid.bit_count), (upper, bits))
                # 表現できる τ の最大が D 以上（どの T ≤ D にも T ≤ τ を満たす τ がある）
                self.assertGreaterEqual(grid.minutes((1 << grid.bit_count) - 1) + 1e-9, deadline)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SquareSumGrid.from_deadline(60, bad)


class SquareSumModelTest(unittest.TestCase):
    def setUp(self):
        self.problem = line_problem(SENSORS, spacing=2000)
        self.bases = build_base_representatives(self.problem)

    def _exhaustive(self, delta):
        model = build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE,
                                     objective="sqsum", square_delta_min=delta)
        objective = _compiled(model.model.objective)
        constraints = [(_compiled(p), str(op), rhs) for p, op, rhs in (c.conditional for c in model.model.constraints)]
        count = model.size()["variables"]
        self.assertEqual(count, len(model.model.variables))
        best_by_plan = {}
        for assignment in product((0, 1), repeat=count):
            bits = dict(enumerate(assignment))
            slots = _slot_values(model, bits)
            if not _legal(constraints, bits):
                # 不正なのは x の組（デコード不可）か、τ[v] < T[v] のどちらか
                try:
                    orders = model.decode_bits(slots)
                except ValueError:
                    continue
                tau = [grid_value for grid_value in self._taus(model, bits)]
                ends = [model.representative_recovery(v, orders[v.vehicle_id]) for v in model.vehicles]
                self.assertTrue(any(t > tau_v + 1e-6 for t, tau_v in zip(ends, tau)))
                continue
            orders = model.decode_bits(slots)
            key = tuple(sorted(orders.items()))
            value = _value(objective, bits)
            best_by_plan[key] = min(best_by_plan.get(key, inf), value)
        return model, best_by_plan

    @staticmethod
    def _taus(model, bits):
        taus, used = [], iter(model.square_bits)
        for v in model.vehicles:
            if not v.x.size:
                taus.append(0.0)
                continue
            b = next(used)
            taus.append(model.square_grid.minutes(sum(bits[x.as_variable().id] << k for k, x in enumerate(b))))
        return taus

    def test_all_bit_strings_match_independent_constraints_objective_and_optimum(self):
        oracle = _oracle_plans(self.problem, build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE))
        self.assertGreater(len(oracle), 2)
        for delta in (20, 31):     # 31 は D = 62 の約数（締切ちょうどの刻み）
            with self.subTest(delta=delta):
                model, best_by_plan = self._exhaustive(delta)
                # 締切を満たす巡回の集合は、モデルを使わない全列挙と一致（量子化で締切判定が変わらない）
                self.assertEqual(set(best_by_plan), set(oracle))
                for key, ends in oracle.items():
                    expected = sum(_quantized_square(t, delta, DEADLINE) for t in ends.values())
                    self.assertAlmostEqual(best_by_plan[key], expected)
                optimum = min(best_by_plan.values())
                self.assertAlmostEqual(optimum, min(sum(_quantized_square(t, delta, DEADLINE) for t in e.values())
                                                    for e in oracle.values()))

    def test_legal_plans_equal_the_sum_model_and_extra_parts_are_only_tau(self):
        sum_model = build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE, objective="sum")
        sq_model = build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE, objective="sqsum",
                                        square_delta_min=5)
        sum_constraints = [str(c) for c in sum_model.model.constraints]
        sq_constraints = [str(c) for c in sq_model.model.constraints]
        used = sum(1 for v in sq_model.vehicles if v.x.size)
        # 1 乗和の制約（締切 T[v] ≤ D を含む）はそのまま残り、足されるのは T[v] - τ[v] ≤ 0 の車両数ぶんだけ
        self.assertEqual(sq_constraints[:len(sum_constraints)], sum_constraints)
        self.assertEqual(len(sq_constraints) - len(sum_constraints), used)
        size = sq_model.size()
        self.assertEqual(size["auxiliary_variables"], used * 4)       # ceil(62/5) = 13 → 4 ビット
        self.assertEqual(size["variables"], sum_model.size()["variables"] + used * 4)
        self.assertEqual(sq_model.model.objective.degree(), 2)
        # x の全組（τ は最小の値）で、締切を満たす巡回の集合が 1 乗和と一致する
        legal_sum, legal_sq = set(), set()
        for assignment in product((0, 1), repeat=sum_model.size()["variables"]):
            values = dict(enumerate(assignment))
            for model, out in ((sum_model, legal_sum), (sq_model, legal_sq)):
                try:
                    out.add(tuple(sorted(model.decode_bits(_slot_values(model, values)).items())))
                except ValueError:
                    pass
        self.assertEqual(legal_sum, legal_sq)
        # SDK の変換で補助変数が増えない（Constraint モードのまま二次）
        converted, _ = sq_model.model.to_intermediate_model(AmplifyAEClient().acceptable_degrees)
        self.assertEqual(len(converted.variables), size["variables"])

    def test_sum_and_feasibility_models_are_unchanged(self):
        for objective in ("feasibility", "sum"):
            model = build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE, objective=objective,
                                         square_delta_min=0.5)
            self.assertIsNone(model.square_grid)
            self.assertEqual(model.square_bits, ())
            self.assertEqual(model.size()["variables"], 9)
            self.assertEqual(model.size()["auxiliary_variables"], 0)
        with self.assertRaises(ValueError):
            build_deadline_model(self.problem, self.bases, CAPACITIES, COUNT, DEADLINE, objective="cube")

    def test_zero_deadline_builds_no_tau_and_keeps_deadline_decisions(self):
        # D = 0: 量子化の上限 0 → τ のビットなし、目的 0、制約は 1 乗和モデルと同じ（締切 T[v] ≤ 0 が判定を担う）
        grid = SquareSumGrid.from_deadline(0, 1)
        self.assertEqual((grid.upper_tick, grid.bit_count, grid.scale_min), (0, 0, 1.0))
        for count in (0, COUNT):
            with self.subTest(count=count):
                sum_model = build_deadline_model(self.problem, self.bases, CAPACITIES, count, 0, objective="sum")
                sq_model = build_deadline_model(self.problem, self.bases, CAPACITIES, count, 0, objective="sqsum")
                self.assertEqual(sq_model.square_bits, ())
                self.assertEqual(sq_model.size()["auxiliary_variables"], 0)
                self.assertEqual(sq_model.size()["variables"], sum_model.size()["variables"])
                self.assertEqual([str(c) for c in sq_model.model.constraints],
                                 [str(c) for c in sum_model.model.constraints])
                self.assertEqual(sq_model.model.objective.as_dict(), {})

    def test_optimal_objective_stays_within_quantized_bound(self):
        # 最適な τ = δ·ceil(T/δ) は D を超えうる（δ が D を割り切らないとき）。上限は台数 × (δ·ceil(D/δ))² / D
        for delta in (20, 31):
            model, best_by_plan = self._exhaustive(delta)
            used = sum(1 for v in model.vehicles if v.x.size)
            bound = used * (delta * ceil(DEADLINE / delta)) ** 2 / DEADLINE
            self.assertLessEqual(max(best_by_plan.values()), bound + 1e-9)
            if delta == 20:   # τ の最大 80 > D = 62 となる計画があり、1 乗和の値域 used × D を超えうる
                self.assertGreater(bound, used * DEADLINE)

    def test_scoped_subproblem_and_44_sizes(self):
        problem = clustered_problem((44,), (8,))
        bases = build_base_representatives(problem)
        capacities = {v.idx: (9 if v.idx == 0 else 5) for v in problem.vehicles}
        full = build_deadline_model(problem, bases, capacities, 44, 360, objective="sqsum", square_delta_min=1)
        self.assertEqual(full.size()["variables"], 1936 + 8 * 9)        # ceil(360/1) = 360 → 9 ビット × 8 台
        ids = tuple(problem.vehicles[i].vehicle_id for i in (0, 1, 2))
        scope = VisitScope(ids, tuple(problem.candidates)[:19])
        part = build_deadline_model(problem, bases, capacities, 19, 360, objective="sqsum", scope=scope)
        self.assertEqual(part.size()["variables"], 361 + 3 * 9)
        self.assertEqual(len(part.square_bits), 3)


class SquareSumWiringTest(unittest.TestCase):
    def test_settings_validate_objective_and_delta(self):
        self.assertEqual(SearchSettings().square_delta_min, 1.0)
        SearchSettings("sqsum", square_delta_min=0.25)
        for bad in (dict(objective="cube"), dict(objective="sqsum", square_delta_min=0)):
            with self.assertRaises(ValueError):
                SearchSettings(**bad)

    def test_deadline_search_builds_sqsum_models_and_keeps_lexicographic_result(self):
        sensors = {"0": (4800, 1300), "1": (3600, 300), "2": (1400, 800), "3": (4400, 200)}
        problem = line_problem(sensors, length=6000, driving_minutes=30, spacing=2000)
        seen = []

        def exhaustive(model, _):
            seen.append(model)
            choices = []
            for order in permutations(sensors):
                for split in range(len(order) + 1):
                    routes = (order[:split], order[split:])
                    end = max(model.representative_recovery(v, seq) for v, seq in zip(model.vehicles, routes))
                    if end <= model.deadline_min:
                        choices.append((end, {v.vehicle_id: seq for v, seq in zip(model.vehicles, routes)}))
            return AnnealingResult((min(choices, key=lambda c: c[0])[1],), 1) if choices else AnnealingResult()

        results = {}
        for objective in ("sum", "sqsum"):
            seen.clear()
            settings = SearchSettings(objective, max_deadlines=6, retries=0, resolution_min=0.1, square_delta_min=0.5)
            results[objective] = solve_deadline_cvrp(problem, solver=exhaustive, settings=settings)
            self.assertTrue(seen)
            for model in seen:
                if objective == "sqsum":
                    self.assertEqual(model.square_grid.delta, 0.5)
                    self.assertEqual(model.square_grid.deadline_min, model.deadline_min)
                else:
                    self.assertIsNone(model.square_grid)
        for result in results.values():
            best = result.best.refined
            self.assertEqual(best.recovered, 4)
            self.assertEqual(verify_cvrp_routes(problem, best.routes, best.spares, 4)[0], [])
        # 同じ候補を返す求解器なら、最終計画（辞書式で採用）は目的の選択によらず同じ
        self.assertTrue(isclose(results["sum"].best.refined.recovery_min, results["sqsum"].best.refined.recovery_min))

    def _checkpoint(self, objective):
        problem = line_fleet({str(i): (1100 * i, 400 + (i % 3) * 200) for i in range(1, 7)}, 4)
        search = SearchSettings(objective, search_seconds=0.45, square_delta_min=2.0)
        return prepare_hybrid_checkpoint(problem, settings=HybridSettings(search, warmup_seconds=0))

    def test_subproblem_and_parallel_choose_sum_or_sqsum(self):
        for objective, expect_grid in (("sum", False), ("sqsum", True), ("feasibility", False)):
            checkpoint = self._checkpoint(objective)
            for name, run in (("subproblem", lambda s: continue_hybrid_cvrp(checkpoint, group_size=3, solver=s)),
                              ("parallel", lambda s: continue_parallel_cvrp(checkpoint, solver=s))):
                with self.subTest(objective=objective, method=name):
                    models = []

                    def record(model, _):
                        models.append(model)
                        return AnnealingResult()

                    result = run(record)
                    self.assertTrue(models)
                    for model in models:
                        self.assertEqual(model.square_grid is not None, expect_grid)
                        if expect_grid:
                            self.assertEqual(model.square_grid.delta, 2.0)
                            self.assertEqual(len(model.square_bits), sum(1 for v in model.vehicles if v.x.size))
                        else:
                            self.assertGreater(len(model.model.objective.as_dict()), 0)   # 従来の 1 乗和
                    best = result.best.refined
                    self.assertEqual(best.recovered, checkpoint.prepared.count)
                    self.assertLessEqual(best.recovery_min, checkpoint.best.refined.recovery_min + 1e-9)

    def test_ae_worker_message_carries_objective_and_delta(self):
        problem = line_problem(SENSORS, spacing=2000)
        bases = build_base_representatives(problem)
        received = []

        def solver(model, ms):
            received.append((model.square_grid, ms))
            return AnnealingResult()

        parent, child = Pipe()
        worker = Thread(target=_solve_in_worker, args=(child, solver, problem, bases), daemon=True)
        worker.start()
        from time import perf_counter
        for objective, delta in (("sqsum", 0.5), ("sum", 1.0)):
            parent.send((CAPACITIES, COUNT, DEADLINE, objective, 100, perf_counter() + 30, None, None, delta))
            self.assertIsInstance(parent.recv(), float)            # API 開始の通知
            reply = parent.recv()
            self.assertIsNone(reply.error_type)
        parent.close()
        worker.join(5)
        self.assertEqual(received[0][0].delta, 0.5)
        self.assertIsNone(received[1][0])


class WebSettingsTest(unittest.TestCase):
    def test_methods_offer_time_power_only_for_sum_family(self):
        from server import methods
        from server.worker import sum_objective
        for method_id in ("cvrp_sum", "cvrp_subproblem_ae", "cvrp_parallel_ae"):
            with self.subTest(method=method_id):
                params = methods.resolve_params(method_id, {})
                self.assertEqual((params["time_power"], params["square_delta_min"]), (1, 1.0))
                self.assertEqual(sum_objective(params), "sum")
                chosen = methods.resolve_params(method_id, {"time_power": 2, "square_delta_min": 0.5})
                self.assertEqual(sum_objective(chosen), "sqsum")
                with self.assertRaises(ValueError):
                    methods.resolve_params(method_id, {"time_power": 3})
        for method_id in ("cvrp_feasibility", "cvrp_direct", "cvrp_local", "hybrid", "enumeration"):
            with self.subTest(method=method_id), self.assertRaises(ValueError):
                methods.resolve_params(method_id, {"time_power": 2})


if __name__ == "__main__":
    unittest.main()

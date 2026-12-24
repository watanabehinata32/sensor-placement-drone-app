"""総数え上げ型の予備バッテリー対応（評価仕様 v1.2 案 §3）と、物理上限・探索の打ち切りの区別のテスト（AE は使わない）.

  ・物理上限：通常 flights_builtin 回、予備を積んだ車は +flights_per_spare 回。予備は全体 spare_total 個・1 台 1 個
  ・探索の打ち切り（1 台の最大飛行回数）は物理上限とは別に記録し、物理上限より小さいときは近似（truncated）
  ・ルート選択 QUBO：予備を使うルート（通常の回数を超える）の本数 ≦ spare_total
  ・小さい問題では、数え上げ＋ルート選択（AE の代わりに全探索）＋締切探索の結果が、
    core を使わずに全部試す厳密解（tests/oracle.py）と一致する
"""
import copy
import itertools
import math
import random
import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np

import core.phase2 as enumeration
from core.phase2 import (EnumerationTimeLimit, VariableLimitExceeded, auto_max_flights, build_route_selection,
                         decode_route_selection, enumerate_routes, route_depth_limits, solve_phase2)
from core.phase2_verify import verify_plan
from oracle import lexicographic, solve_exact
from test_phase2_dp_v01 import floyd, make_instance


def with_fleet(inst, **fleet):
    inst = copy.copy(inst)
    inst.cfg = copy.deepcopy(inst.cfg)
    for key, value in fleet.items():
        setattr(inst.cfg.fleet, key, value)
    return inst


def all_launch_ids(inst):
    return sorted({f.launch_id for f in inst.flights})


def line_instance(n_sensors=5, bases=("A", "B"), **fleet):
    """1 列に並んだ離陸地点（センサー 1 基に 1 か所）。走行時間は距離どおり（三角不等式を満たす）."""
    size = len(bases) + n_sensors
    position = [0] * len(bases) + [5 * (i + 1) for i in range(n_sensors)]
    drive = [[abs(position[a] - position[b]) for b in range(size)] for a in range(size)]
    flights = [(chr(ord("a") + i), i, 8, 4) for i in range(n_sensors)]
    inst = make_instance(drive, flights, charge=5, setup=1, max_flights=2, bases=bases)
    return with_fleet(inst, **{"spare_total": 1, "flights_per_spare": 2, **fleet})


class FakeClient:
    """Amplify のクライアントの代わり（制限時間の値だけを持つ）."""

    class Parameters:
        time_limit_ms = 1000

    def __init__(self):
        self.parameters = self.Parameters()


class ExactSelection:
    """AE の代わりに、ルート選択を全探索で解く（決まりを守る組のうち未回収が最少のもの）.

    build_route_selection を包んで、直前に作ったモデルの変数とルートを覚え、solve_with_amplify の代わりに
    {変数の id: 0/1} を返す。罰則の重みが正しければ AE の最良解もこれと同じ目的値になる。
    """

    def __init__(self):
        self.last = None
        self.calls = 0

    def build(self, original):
        def wrapper(inst, routes, penalty=1.0):
            model, r, u, all_routes, info = original(inst, routes, penalty)
            self.last = (inst, r, u, all_routes)
            return model, r, u, all_routes, info
        return wrapper

    def solve(self, model, client):
        self.calls += 1
        inst, r, u, all_routes = self.last
        cars = {}
        for veh in inst.vehicles:
            cars[veh.base_id] = cars.get(veh.base_id, 0) + 1
        best = None
        for k in range(len(inst.vehicles) + 1):
            for chosen in itertools.combinations(range(len(all_routes)), k):
                picked = [all_routes[i] for i in chosen]
                if any(sum(1 for p in picked if p["base"] == b) > n for b, n in cars.items()):
                    continue
                if sum(1 for p in picked if p.get("spare")) > inst.cfg.fleet.spare_total:
                    continue
                covered = [s for p in picked for s in p["sensors"]]
                if len(covered) != len(set(covered)):
                    continue
                value = (len(inst.targets) - len(covered), max((p["end_min"] for p in picked), default=0.0))
                if best is None or value < best[0]:
                    best = (value, chosen, set(covered))
        _, chosen, covered = best
        values = {r[i].variables[0].id: int(i in chosen) for i in range(len(all_routes))}
        values.update({u[k].variables[0].id: int(s not in covered) for k, s in enumerate(inst.targets)})
        return values


def solve_exactly(inst, **kwargs):
    exact = ExactSelection()
    with patch.object(enumeration, "build_route_selection", exact.build(enumeration.build_route_selection)), \
            patch.object(enumeration, "solve_with_amplify", exact.solve):
        out = solve_phase2(None, None, FakeClient(), inst=inst, progress=None, **kwargs)
    return out, exact


def qubo_energies(model, r, u):
    """全部のビット列（決定変数＋補助変数）で、罰則込みのエネルギーの最小値を決定変数ごとに出す."""
    coefficients = model.to_unconstrained_poly().as_dict()
    decision = [x.variables[0].id for x in r] + [x.variables[0].id for x in u]
    auxiliary = sorted({i for key in coefficients for i in key} - set(decision))
    order = decision + auxiliary
    n = len(order)
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1).astype(float)
    position = {var: k for k, var in enumerate(order)}
    energy = np.zeros(2 ** n)
    for key, coefficient in coefficients.items():
        term = np.full(2 ** n, coefficient)
        for var in key:
            term = term * bits[:, position[var]]
        energy += term
    best = {}
    for row, e in zip(bits[:, :len(decision)].astype(int), energy):
        key = tuple(row)
        best[key] = min(best.get(key, math.inf), e)
    return best


class DepthLimitTest(unittest.TestCase):
    def test_physical_limit_and_search_cutoff_are_recorded_separately(self):
        inst = make_instance([[0, 1], [1, 0]], [("a", 0, 8, 4)])
        inst = with_fleet(inst, flights_builtin=5, flights_per_spare=4, spare_total=1)
        limits = route_depth_limits(inst)
        self.assertEqual((limits["physical_max_flights"], limits["physical_max_flights_spare"]), (5, 9))
        self.assertEqual(limits["spare_total"], 1)
        self.assertEqual(limits["search_max_flights"], 2)      # ceil(1/1)+1
        self.assertTrue(limits["truncated"])                    # 物理上限 9 より小さい打ち切り＝近似
        given = route_depth_limits(inst, 12)
        self.assertEqual(given["search_max_flights"], 9)        # 指定しても物理上限は超えない
        self.assertFalse(given["truncated"])
        no_spare = route_depth_limits(with_fleet(inst, spare_total=0))
        self.assertIsNone(no_spare["physical_max_flights_spare"])

    def test_auto_rule_matches_the_old_rule_up_to_32_sensors_and_covers_capacity(self):
        for n in range(1, 33):
            self.assertEqual(auto_max_flights(n, 8, 9, 5), auto_max_flights(n, 8), n)
        self.assertEqual(auto_max_flights(40, 8, 9, 5), 6)
        self.assertEqual(auto_max_flights(44, 8, 9, 5), 9)    # 通常 7 台 × 5 ＋ 予備の 1 台 9 ＝ 44
        self.assertEqual(auto_max_flights(44, 8, 5, 5), 5)    # 予備がなければ物理上限 5


class EnumerationSpareTest(unittest.TestCase):
    def test_routes_beyond_the_builtin_flights_consume_the_spare(self):
        inst = line_instance(5, bases=("A",))
        routes = enumerate_routes(inst, all_launch_ids(inst), 9)
        self.assertEqual(max(len(r["flights"]) for r in routes), 4)    # 2 ＋ 予備 2
        for route in routes:
            self.assertEqual(route["spare"], len(route["flights"]) > 2)
        self.assertTrue(any(r["spare"] for r in routes))
        without = enumerate_routes(with_fleet(inst, spare_total=0), all_launch_ids(inst), 9)
        self.assertEqual(max(len(r["flights"]) for r in without), 2)
        self.assertFalse(any(r["spare"] for r in without))

    def test_search_cutoff_limits_the_depth(self):
        inst = line_instance(5, bases=("A",))
        routes = enumerate_routes(inst, all_launch_ids(inst), 3)
        self.assertEqual(max(len(r["flights"]) for r in routes), 3)

    def test_spare_route_is_kept_only_if_faster_than_without_spare(self):
        # 2 基を「1 飛行 2 基」でも「1 基ずつ 2 飛行」でも回れる。通常 1 回・予備 +1 回
        drive = [[0, 2], [2, 0]]
        inst = make_instance(drive, [("a", 0, 8, 4), ("b", 0, 8, 4)], charge=30, setup=1, max_flights=1)
        inst = with_fleet(inst, spare_total=1, flights_per_spare=1)
        from core.routing import Flight
        inst.flights.append(Flight(2, "F2", "L0", ["a", "b"], 12.0, [4.0, 9.0]))
        inst.point_of_flight.append(1)
        routes = enumerate_routes(inst, ["L0"], 9)
        both = [r for r in routes if r["sensors"] == frozenset("ab")]
        self.assertEqual(len(both), 1)
        self.assertFalse(both[0]["spare"])     # 2 飛行（予備）より 1 飛行 2 基のほうが早い

    def test_time_limit_stops_the_enumeration(self):
        inst = line_instance(5)
        with self.assertRaises(EnumerationTimeLimit):
            enumerate_routes(inst, all_launch_ids(inst), 4, end_at=perf_counter() - 1)


class RouteSelectionSpareModelTest(unittest.TestCase):
    def setUp(self):
        self.inst = line_instance(3, bases=("A", "B"))
        # 予備ルート 2 本（r0・r1）は重ならずに全部を覆う。予備は 1 個なので、予備なしの r2＋r3 を選ばないといけない
        self.routes = [
            dict(base="A", flights=[0, 1, 2], sensors=frozenset("ab"), end_min=30.0, spare=True),
            dict(base="B", flights=[0, 1, 2], sensors=frozenset("c"), end_min=31.0, spare=True),
            dict(base="A", flights=[0], sensors=frozenset("a"), end_min=10.0, spare=False),
            dict(base="B", flights=[1, 2], sensors=frozenset("bc"), end_min=20.0, spare=False),
        ]

    def test_spare_constraint_is_in_the_model_and_feasible_minimum_respects_it(self):
        model, r, u, all_routes, info = build_route_selection(self.inst, self.routes)
        self.assertEqual(info["n_spare_routes"], 2)
        energies = qubo_energies(model, r, u)
        lowest = min(energies.values())
        winners = [bits for bits, e in energies.items() if abs(e - lowest) < 1e-9]
        for bits in winners:
            picked = [i for i in range(len(all_routes)) if bits[i]]
            self.assertLessEqual(sum(all_routes[i]["spare"] for i in picked), 1)
            self.assertEqual(sum(bits[len(all_routes):]), 0)        # 全部回れる組がある
        self.assertEqual(winners, [(0, 0, 1, 1, 0, 0, 0)])                 # 予備なしの 2 本
        # 予備ルートを 2 本選ぶビット列は、各センサー 1 回を守っていても、決まりを守る最良より高い
        both_spares = (1, 1, 0, 0, 0, 0, 0)
        self.assertGreater(energies[both_spares], lowest)

    def test_decode_assigns_the_spare_and_reports_overuse(self):
        model, r, u, all_routes, info = build_route_selection(self.inst, self.routes)
        values = {x.variables[0].id: 0 for x in list(r) + list(u)}
        values[r[0].variables[0].id] = 1
        values[u[2].variables[0].id] = 1                                # c は未回収の印
        chosen, violations, marked, spares = decode_route_selection(self.inst, r, u, all_routes, values)
        self.assertEqual(violations, [])
        self.assertEqual(spares, {0})                                   # A の車が予備を積む
        self.assertEqual(marked, ["c"])
        values[r[1].variables[0].id] = 1
        values[u[2].variables[0].id] = 0
        _, violations, _, spares = decode_route_selection(self.inst, r, u, all_routes, values)
        self.assertTrue(any("予備を使うルートが 2 本" in v for v in violations))

    def test_variable_limit_is_checked_before_solving(self):
        inst = line_instance(4)
        with self.assertRaises(VariableLimitExceeded) as caught:
            solve_exactly(inst, variable_limit=3)
        self.assertGreater(caught.exception.n_variables, 3)


class AgreesWithExactOptimumTest(unittest.TestCase):
    def check(self, inst):
        out, _ = solve_exactly(inst, max_flights_per_route=9)
        exact = lexicographic(solve_exact(inst))
        check = verify_plan(inst, out["routes"], out["spares"])
        self.assertEqual(check["violations"], [])
        self.assertEqual(len(check["recovered"]), exact[0])
        self.assertAlmostEqual(check["makespan_recovery"], exact[1], places=6)
        return out

    def test_spare_is_needed_to_recover_everything(self):
        inst = line_instance(5, bases=("A", "B"))          # 2 台 × 2 回 ＝ 4 < 5 基
        out = self.check(inst)
        self.assertEqual(len(out["spares"]), 1)
        self.assertEqual(out["eval"]["recovered"], 5)
        self.assertTrue(out["steps"]["step4"]["max_recovery_reached"] is None)
        self.assertFalse(out["steps"]["step3"]["limits"]["truncated"])

    def test_without_spare_the_maximum_drops(self):
        inst = with_fleet(line_instance(5, bases=("A", "B")), spare_total=0)
        out = self.check(inst)
        self.assertEqual(out["eval"]["recovered"], 4)
        self.assertEqual(out["spares"], set())

    def test_random_small_cases(self):
        rng = random.Random(7)
        for trial in range(25):
            n = rng.randint(2, 5)
            size = 2 + n
            drive = floyd([[0 if a == b else rng.randint(1, 20) for b in range(size)] for a in range(size)])
            flights = []
            for i in range(n):
                for lp in rng.sample(range(n), rng.randint(1, 2)):
                    rec = rng.randint(3, 7)
                    flights.append((chr(ord("a") + i), lp, rec + rng.randint(0, 5), rec))
            inst = make_instance(drive, flights, charge=rng.choice([0, 10, 30]), setup=rng.choice([0, 5]),
                                 max_flights=rng.randint(1, 2), bases=("A", "B"))
            inst = with_fleet(inst, spare_total=rng.choice([0, 1]), flights_per_spare=rng.randint(1, 2))
            with self.subTest(trial=trial):
                self.check(inst)


class TargetRecoveryTest(unittest.TestCase):
    def test_target_count_is_the_first_objective(self):
        inst = line_instance(5, bases=("A", "B"))
        out, _ = solve_exactly(inst, max_flights_per_route=9, target_recovered=5)
        self.assertTrue(out["steps"]["step4"]["max_recovery_reached"])
        self.assertEqual(out["eval"]["recovered"], 5)

    def test_unreachable_target_is_reported_and_search_continues_with_what_was_reached(self):
        inst = line_instance(5, bases=("A", "B"))
        out, _ = solve_exactly(inst, max_flights_per_route=2, target_recovered=5)   # 打ち切りで予備ルートなし
        step4 = out["steps"]["step4"]
        self.assertFalse(step4["max_recovery_reached"])
        self.assertEqual(out["eval"]["recovered"], 4)
        self.assertEqual(step4["target_recovered"], 5)

    def test_time_limit_before_the_first_call_returns_no_plan(self):
        inst = line_instance(3)
        exact = ExactSelection()
        with patch.object(enumeration, "build_route_selection", exact.build(enumeration.build_route_selection)), \
                patch.object(enumeration, "solve_with_amplify", exact.solve), \
                patch.object(enumeration, "enumerate_routes", lambda *a, **k: enumerate_routes(*a[:3])):
            out = solve_phase2(None, None, FakeClient(), inst=inst, end_at=perf_counter() + 0.5)
        self.assertEqual(exact.calls, 0)
        self.assertEqual(out["routes"], {})
        self.assertEqual(out["steps"]["step4"]["stop_reason"], "time_limit")


if __name__ == "__main__":
    unittest.main()

"""v0.3：ハイブリッド方式を、独立した全列挙（tests/oracle.py）の厳密解と比べるテスト.

アニーリングは経験的な探索なので「いつも厳密解と同じ」を合格条件にはしない。代わりに次を確かめる。
  ・採用した解に決まりの違反がない（独立に数え直しても同じ回復数・時刻になる）
  ・厳密解より良いと誤って言わない（回復数が多すぎる・時刻が短すぎることがない）
  ・「証明済み」と出したものは、本当に数学的に成り立っている
  ・作られたカットは、本当にその締切で無理な組だけ
アニーリングの代わりは 3 通り：
  perfect … 条件を満たす担当を全部返す（このときだけ、厳密解に届くことも確かめる）
  weak    … 条件を満たす担当の一部をでたらめに返す（固定シード）
  empty   … 何も返さない（アニーリングが毎回失敗する）
"""
import itertools
import math
import random
import time
import unittest
from unittest.mock import patch

import numpy as np

from core.config import Config, FleetSpec
from core.phase2_dp import solve_vehicle
from core.phase2_hybrid import solve_hybrid
from core.routing import Flight, Instance, Vehicle
from oracle import lexicographic, plan_value, solve_exact, vehicle_routes

INF = math.inf
TOL = 1e-6


def build(drive, flights, *, bases, charge=0, setup=0, builtin=2, spare_total=0, per_spare=1, end_mode="recovery"):
    """小さい問題を作る. flights: [(センサーの並び, 離陸地点の番号, 飛行の分, [回復までの分...]), ...]."""
    n_launch = len(drive) - len(set(bases))
    base_ids = list(dict.fromkeys(bases))
    labels = base_ids + [f"L{i}" for i in range(n_launch)]
    vehicles, counter = [], {}
    for b in bases:
        counter[b] = counter.get(b, 0) + 1
        vehicles.append(Vehicle(len(vehicles), f"{b}-{counter[b]}", b, b))
    flight_objs = [Flight(i, f"F{i}", f"L{lp}", list(sensors), float(fm), [float(o) for o in offs])
                   for i, (sensors, lp, fm, offs) in enumerate(flights)]
    return Instance(
        vehicles=vehicles, flights=flight_objs, targets=sorted({s for f in flights for s in f[0]}), unreachable=[],
        drive=np.array(drive, dtype=float), labels=labels,
        point_of_base={b: i for i, b in enumerate(base_ids)},
        point_of_flight=[len(base_ids) + lp for _, lp, _, _ in flights],
        cfg=Config(fleet=FleetSpec(charge_min=charge, flights_builtin=builtin, launch_setup_min=setup,
                                   spare_total=spare_total, flights_per_spare=per_spare)),
        end_mode=end_mode,
    )


def floyd(drive):
    d = np.array(drive, dtype=float)
    for k in range(len(d)):
        d = np.minimum(d, d[:, [k]] + d[[k], :])
    return d


def random_case(rng):
    """複数基の飛行・予備・締切・担当禁止・一方通行・通行止め・三角不等式の崩れを含む小さい問題."""
    bases = rng.choice([("B1",), ("B1", "B2"), ("B1", "B1"), ("B1", "B2", "B2")])
    n_base = len(set(bases))
    n_launch = rng.randint(2, 3)
    size = n_base + n_launch
    drive = [[0 if a == b else (INF if rng.random() < 0.12 else rng.randint(1, 25)) for b in range(size)]
             for a in range(size)]
    if rng.random() < 0.6:
        drive = floyd(drive)          # 実データ（Dijkstra）と同じ「最短経路の表」
    sensors = ["a", "b", "c", "d"][:rng.randint(2, 4 if len(bases) < 3 else 3)]
    flights = []
    for s in sensors:
        for lp in rng.sample(range(n_launch), rng.randint(1, 2)):
            rec = rng.randint(2, 8)
            flights.append(([s], lp, rec + rng.randint(0, 5), [rec]))
    for _ in range(rng.randint(0, 2)):   # 2 基を回る飛行
        pair = rng.sample(sensors, 2)
        first = rng.randint(2, 6)
        second = first + rng.randint(1, 5)
        flights.append((pair, rng.randrange(n_launch), second + rng.randint(0, 4), [first, second]))
    inst = build(drive, flights, bases=bases, charge=rng.choice([0, 4, 12]), setup=rng.choice([0, 2, 5]),
                 builtin=rng.randint(1, 2), spare_total=rng.randint(0, 2), per_spare=rng.randint(1, 2),
                 end_mode=rng.choice(["recovery", "recovery", "return"]))
    options = {}
    if rng.random() < 0.3:
        options["deadlines"] = {s: rng.randint(8, 60) for s in rng.sample(sensors, rng.randint(1, len(sensors)))}
    if rng.random() < 0.2:
        options["return_deadlines"] = {v: rng.randint(15, 90) for v in range(len(inst.vehicles))}
    if rng.random() < 0.25:
        options["forbidden_assignments"] = {(rng.choice(sensors), rng.randrange(len(inst.vehicles)))}
    if rng.random() < 0.2:
        options["allow_unserved"] = False
    return inst, options


def perfect(problem, client):
    found = []
    for bits in itertools.product((0, 1), repeat=len(problem.pairs)):
        assignment = problem.decode_bits(bits)
        if assignment is not None:
            found.append(assignment)
    return found


def make_weak(seed):
    rng = random.Random(seed)

    def weak(problem, client):
        found = perfect(problem, client)
        return [a for a in found if rng.random() < 0.3]
    return weak


def run(inst, options, annealer, **kwargs):
    with patch("core.phase2_hybrid.solve_assignment", side_effect=annealer):
        return solve_hybrid(inst, lambda i, r: None, **options, **kwargs)


class HybridAgainstExactTest(unittest.TestCase):
    STEP = 0.01

    def check_safety(self, inst, options, out, exact):
        """どのアニーリングでも成り立つべきこと."""
        hybrid = out["steps"]["hybrid"]
        truth = lexicographic(exact)
        if not hybrid["has_solution"]:
            # 「無理と証明」と言ったなら、本当に計画が 1 つも無い
            if hybrid["no_solution_reason"] == "PROVEN_INFEASIBLE":
                self.assertIsNone(truth)
            return
        self.assertIsNotNone(truth, "厳密解では計画が無いのに、計画があると言った")
        self.assertEqual(out["violations"], [])
        self.assertTrue(hybrid["verified"])
        # 独立に数え直した値と、報告した値が同じ
        count, end = plan_value(inst, out["routes"])
        self.assertEqual(count, hybrid["max_recovered"])
        reported_end = out["eval"]["makespan_return" if inst.end_mode == "return" else "makespan_recovery"]
        self.assertAlmostEqual(end, reported_end, delta=0.006)
        # 予備：積んだ数 ≤ 個数、内蔵の回数を超えて飛ぶ車は必ず予備を積んでいる
        spares = {inst.vehicles.index(v) for v in inst.vehicles if v.vehicle_id in hybrid["spares"]}
        self.assertLessEqual(len(spares), inst.cfg.fleet.spare_total)
        for vehicle, route in out["routes"].items():
            if len(route) > inst.cfg.fleet.flights_builtin:
                self.assertIn(vehicle, spares)
        self.assertTrue(out["eval"]["battery_ok"])
        # 厳密解より良いと言わない
        true_count, true_end = truth
        self.assertLessEqual(count, true_count)
        self.assertIn(count, exact)
        self.assertGreaterEqual(end, exact[count] - TOL)
        # 証明状態は数学的な事実と一致する
        if hybrid["max_recovered_proven"]:
            self.assertEqual(count, true_count)
        if hybrid["max_recovered_by_flow"] is not None:
            self.assertGreaterEqual(hybrid["max_recovered_by_flow"], true_count)   # 最大フローは上界
        lower = hybrid["optimality_detail"]["lower_bound_proven"]
        if lower is not None:
            for c, best in exact.items():
                if c >= count:
                    self.assertLessEqual(lower, best + TOL)    # 証明済み下界 ≤ N* 基以上を回復する計画の最短
        if hybrid["time_optimality"] == "PROVEN_EXACT":
            self.assertLessEqual(end, exact[count] + TOL)
        if hybrid["time_optimality"] == "PROVEN_WITHIN_TOLERANCE":
            self.assertLessEqual(end, exact[count] + hybrid["optimality_tolerance_min"] + TOL)
        if hybrid["optimality"] == "PROVEN":
            self.assertEqual(count, true_count)
            self.assertLessEqual(abs(end - true_end), TOL)
        if hybrid["optimality"] == "PROVEN_WITHIN_TOLERANCE":
            self.assertEqual(count, true_count)
            self.assertLessEqual(end, true_end + hybrid["optimality_tolerance_min"] + TOL)
        self.assertEqual(hybrid["optimality_detail"]["bound_errors"], [])
        # カットは「予備を積んでも（飛べる回数を最大にしても）その締切では無理」な組だけ
        fleet = inst.cfg.fleet
        most = fleet.flights_builtin + (fleet.flights_per_spare if fleet.spare_total > 0 else 0)
        user_deadlines = options.get("deadlines", {})
        user_returns = options.get("return_deadlines", {})
        for cut in hybrid["cut_list"]:
            vehicle = [v.vehicle_id for v in inst.vehicles].index(cut["vehicle"])
            d = INF if cut["deadline"] is None else cut["deadline"] + 1e-4   # ログの丸め（小数 4 桁）の分だけ緩める
            if inst.end_mode == "return":
                sensor_limits, back = dict(user_deadlines), min(user_returns.get(vehicle, INF), d)
            else:
                sensor_limits = {s: min(user_deadlines.get(s, INF), d) for s in inst.targets}
                back = user_returns.get(vehicle, INF)
            self.assertEqual(vehicle_routes(inst, vehicle, cut["sensors"], most, deadlines=sensor_limits,
                                            return_deadline=back), {}, cut)

    def test_perfect_annealer_reaches_the_exact_optimum(self):
        rng = random.Random(2026)
        compared = proven = 0
        for case in range(70):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            out = run(inst, options, perfect, deadline_step_min=self.STEP, max_iterations=60)
            hybrid = out["steps"]["hybrid"]
            with self.subTest(case=case):
                self.check_safety(inst, options, out, exact)
                truth = lexicographic(exact)
                if truth is None:
                    self.assertFalse(hybrid["has_solution"])
                    continue
                compared += 1
                count, end = plan_value(inst, out["routes"])
                self.assertEqual(count, truth[0])                       # 最大回復数
                self.assertLessEqual(end, truth[1] + self.STEP + TOL)   # 刻み幅以内で最短
                proven += hybrid["optimality"] != "NOT_PROVEN"
        self.assertGreater(compared, 50)
        self.assertGreater(proven, 5)

    def test_weak_and_failing_annealers_never_overclaim(self):
        rng = random.Random(7)
        for case in range(70):
            inst, options = random_case(rng)
            exact = solve_exact(inst, **options)
            for name, annealer in (("weak", make_weak(case)), ("empty", lambda p, c: [])):
                out = run(inst, options, annealer, deadline_step_min=rng.choice([0.01, 1.0]), max_iterations=8)
                with self.subTest(case=case, annealer=name):
                    self.check_safety(inst, options, out, exact)


class OptimalityStatusRegressionTest(unittest.TestCase):
    """v0.2 で見つかった 2 つの誤り（docs/phase2_hybrid_v0.3_validation.md 2 節）."""

    def test_unproven_recovery_count_is_never_reported_as_proven(self):
        # 最大回復数は 2（A は B2 の車、B は B1 の車）。最大フローの担当（A → B1 の車）は B1 に帰れず時刻表にできない。
        # アニーリングは B だけの担当しか返さない → 見つかるのは 1 基。時刻の上下界の差は 0 になるが、全体は未証明
        drive = [[0, 9, 5, 3], [9, 0, 3, 3], [INF, 3, 0, 3], [1, 3, 3, 0]]
        inst = build(drive, [(["A"], 0, 2, [1]), (["B"], 1, 2, [1])], bases=("B1", "B2"), builtin=1)
        bad_flow = dict(count=2, assignment={0: frozenset({"A"}), 1: frozenset({"B"})}, spares=[],
                        allocations_tried=1)

        def only_b(problem, client):
            bits = tuple(int(p in {("B", 0), ("A", None)}) for p in problem.pairs)
            found = problem.decode_bits(bits)
            return [found] if found else []

        with patch("core.phase2_hybrid.max_recovery", return_value=bad_flow), \
                patch("core.phase2_hybrid.solve_assignment", side_effect=only_b):
            out = solve_hybrid(inst, lambda i, r: None, improve_initial=False)
        hybrid = out["steps"]["hybrid"]
        self.assertEqual(lexicographic(solve_exact(inst)), (2, 4.0))
        self.assertEqual(hybrid["max_recovered"], 1)
        self.assertFalse(hybrid["max_recovered_proven"])
        self.assertEqual(hybrid["time_optimality"], "PROVEN_EXACT")      # 1 基の中では最短
        self.assertEqual(hybrid["optimality"], "NOT_PROVEN")              # v0.2 は PROVEN と出していた

    def test_lower_bound_is_valid_when_the_table_breaks_the_triangle_inequality(self):
        # B1 → L1 は表では 10 分だが、L0 を経由すると 2 分。v0.2 は表の 10 分で「最短回復時刻」を出し、
        # 証明済み下界 8 分（＞ 真の最短 4 分）で PROVEN と出していた
        drive = [[0, 50, 1, 10], [50, 0, 50, 7], [1, 50, 0, 1], [10, 7, 1, 0]]
        inst = build(drive, [(["A"], 0, 1, [1]), (["B"], 1, 1, [1])], bases=("B1", "B2"), builtin=2)
        bad_flow = dict(count=2, assignment={0: frozenset({"A"}), 1: frozenset({"B"})}, spares=[],
                        allocations_tried=1)
        with patch("core.phase2_hybrid.max_recovery", return_value=bad_flow), \
                patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            out = solve_hybrid(inst, lambda i, r: None, improve_initial=False)
        hybrid = out["steps"]["hybrid"]
        self.assertEqual(lexicographic(solve_exact(inst)), (2, 4.0))
        self.assertEqual(out["eval"]["makespan_recovery"], 8.0)
        self.assertLessEqual(hybrid["lower_bound_proven"], 4.0)
        self.assertNotEqual(hybrid["optimality"], "PROVEN")

    def test_exact_and_tolerance_are_distinguished(self):
        # 1 台で A → B。最短は 4 分ちょうど。証明済み下界は 3 分（v0.5：2 回目の飛行は 1 回目の 1 分後以降。v0.4 までは 2 分）→ 差 1 分
        drive = floyd([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        inst = build(drive, [(["A"], 0, 1, [1]), (["B"], 1, 1, [1])], bases=("B1",), builtin=2)
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            loose = solve_hybrid(inst, lambda i, r: None, deadline_step_min=5.0)["steps"]["hybrid"]
            tight = solve_hybrid(inst, lambda i, r: None, deadline_step_min=0.5)["steps"]["hybrid"]
        self.assertEqual(loose["optimality"], "PROVEN_WITHIN_TOLERANCE")
        self.assertAlmostEqual(loose["optimality_gap_min"], 1.0)
        self.assertEqual(tight["optimality"], "NOT_PROVEN")

    def test_exact_proof_when_bounds_meet(self):
        drive = floyd([[0, 1], [1, 0]])
        inst = build(drive, [(["A"], 0, 2, [1])], bases=("B1",))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            hybrid = solve_hybrid(inst, lambda i, r: None)["steps"]["hybrid"]
        self.assertEqual(hybrid["optimality"], "PROVEN")
        self.assertEqual(hybrid["optimality_gap_min"], 0.0)

    def test_nothing_recoverable_is_proven(self):
        # どこからも帰れないので最大フロー上界は 1 だが、本当は 0。帰れない理由は最大フローでは見えないので未証明のまま
        inst = build([[0, 3], [INF, 0]], [(["A"], 0, 6, [3])], bases=("B1",))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            hybrid = solve_hybrid(inst, lambda i, r: None)["steps"]["hybrid"]
        self.assertEqual(hybrid["max_recovered"], 0)
        self.assertEqual(hybrid["optimality"], "NOT_PROVEN")
        # 拠点から行けない（上界 0）なら、0 基が最大と証明できる
        inst = build([[0, INF], [INF, 0]], [(["A"], 0, 6, [3])], bases=("B1",))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            hybrid = solve_hybrid(inst, lambda i, r: None)["steps"]["hybrid"]
        self.assertEqual(hybrid["max_recovered_by_flow"], 0)
        self.assertEqual(hybrid["optimality"], "PROVEN")


class NoSolutionReasonTest(unittest.TestCase):
    def test_proven_infeasible_versus_not_found(self):
        # 全部の回復が必須。A には行けない → 最大フロー上界 < 対象数 → 数学的に無理と証明できる
        inst = build([[0, INF, 1], [INF, 0, INF], [1, INF, 0]], [(["A"], 0, 2, [1]), (["B"], 1, 2, [1])],
                     bases=("B1",))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            hybrid = solve_hybrid(inst, lambda i, r: None, allow_unserved=False)["steps"]["hybrid"]
        self.assertFalse(hybrid["has_solution"])
        self.assertEqual(hybrid["no_solution_reason"], "PROVEN_INFEASIBLE")
        # 全部回れるが、DP が状態数の上限で止まる → 見つからなかっただけ（無理とは言わない）
        inst = build(floyd([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [(["A"], 0, 2, [1]), (["B"], 1, 2, [1])],
                     bases=("B1",))
        with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
            out = solve_hybrid(inst, lambda i, r: None, allow_unserved=False, max_states=0)
        self.assertFalse(out["steps"]["hybrid"]["has_solution"])
        self.assertEqual(out["steps"]["hybrid"]["no_solution_reason"], "NOT_FOUND")
        self.assertEqual(out["steps"]["hybrid"]["cuts"], 0)                # UNKNOWN からカットは作らない


class InterruptionKeepsBestTest(unittest.TestCase):
    def instance(self):
        # 1 台で A → B（最後の回復 4 分）。証明済み下界は 2 分なので、段2の二分探索に入る
        drive = floyd([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        return build(drive, [(["A"], 0, 1, [1]), (["B"], 1, 1, [1])], bases=("B1",), builtin=2)

    def test_time_limit_keeps_the_verified_plan(self):
        def slow(problem, client):
            time.sleep(0.25)
            return []
        with patch("core.phase2_hybrid.solve_assignment", side_effect=slow):
            out = solve_hybrid(self.instance(), lambda i, r: None, time_limit_s=0.4, deadline_step_min=0.01)
        hybrid = out["steps"]["hybrid"]
        self.assertEqual(hybrid["stop_reason"], "TIME_LIMIT")
        self.assertTrue(hybrid["has_solution"])
        self.assertTrue(hybrid["verified"])
        self.assertEqual(out["violations"], [])
        self.assertEqual(hybrid["max_recovered"], 2)
        self.assertNotEqual(hybrid["optimality"], "PROVEN")
        self.assertGreater(hybrid["optimality_gap_min"], 0)

    def test_annealer_error_keeps_the_verified_plan(self):
        def broken(problem, client):
            raise RuntimeError("通信エラー（テスト）")
        with patch("core.phase2_hybrid.solve_assignment", side_effect=broken):
            out = solve_hybrid(self.instance(), lambda i, r: None, deadline_step_min=0.01)
        hybrid = out["steps"]["hybrid"]
        self.assertEqual(hybrid["stop_reason"], "ANNEALER_ERROR")
        self.assertTrue(hybrid["has_solution"])
        self.assertEqual(out["violations"], [])

    def test_dp_time_limit_returns_unknown_not_infeasible(self):
        inst = self.instance()
        result = solve_vehicle(inst, 0, {"A", "B"}, stop_at=time.monotonic() - 1)
        self.assertEqual(result.status, "UNKNOWN")


class VehicleDPWithMultiSensorFlightsTest(unittest.TestCase):
    """車両別 DP ＝ 全列挙（複数基の飛行・予備による回数・締切・帰着の締切・禁止された順番）."""

    def test_random_cases(self):
        rng = random.Random(99)
        compared = 0
        for case in range(400):
            inst, _ = random_case(rng)
            vehicle = rng.randrange(len(inst.vehicles))
            assigned = frozenset(rng.sample(inst.targets, rng.randint(0, len(inst.targets))))
            limit = rng.randint(1, 4)
            deadlines = {s: rng.randint(5, 60) for s in assigned} if rng.random() < 0.4 else None
            back = rng.randint(10, 120) if rng.random() < 0.3 else None
            banned = set()
            if rng.random() < 0.3 and len(inst.flights) > 1:
                banned = {tuple(rng.sample(range(len(inst.flights)), 2))}
            truth = vehicle_routes(inst, vehicle, assigned, limit, deadlines=deadlines,
                                   return_deadline=INF if back is None else back, forbidden_transitions=banned)
            result = solve_vehicle(inst, vehicle, assigned, deadlines=deadlines, return_deadline=back,
                                   forbidden_transitions=banned, max_flights=limit)
            with self.subTest(case=case):
                if not truth:
                    self.assertEqual(result.status, "PROVEN_INFEASIBLE")
                    continue
                compared += 1
                self.assertEqual(result.status, "FEASIBLE")
                self.assertIn(result.route, truth)                         # 復元したルートは決まりを守る
                self.assertAlmostEqual(truth[result.route], min(truth.values()), places=9)
        self.assertGreater(compared, 150)


class SpareBatteryTest(unittest.TestCase):
    """予備バッテリー：担当の数だけでは要るかどうか決まらない場合など."""

    def test_spare_needed_although_count_is_within_capacity(self):
        # 内蔵 1 回。A・B を 1 回で回る飛行（L0）はあるが、L0 から拠点に帰れない。
        # 担当 2 基 ≤ 上限（1 回 × 2 基）なので、数だけ見ると予備は要らない。実際は 2 回飛ぶので予備が要る
        drive = [[0, 2, 2, 2], [INF, 0, 2, 2], [2, 2, 0, 2], [2, 2, 2, 0]]
        flights = [(["A", "B"], 0, 9, [3, 6]), (["A"], 1, 4, [2]), (["B"], 2, 4, [2])]
        for spare_total, expected in ((0, 1), (1, 2)):
            inst = build(drive, flights, bases=("B1",), builtin=1, spare_total=spare_total, per_spare=1)
            out = run(inst, {}, perfect, deadline_step_min=0.01, max_iterations=30)
            hybrid = out["steps"]["hybrid"]
            with self.subTest(spare_total=spare_total):
                self.assertEqual(lexicographic(solve_exact(inst))[0], expected)
                self.assertEqual(hybrid["max_recovered"], expected)
                self.assertEqual(out["violations"], [])
                self.assertEqual(hybrid["spares"], ["B1-1"] if spare_total else [])

    def test_spare_changes_time_but_not_count(self):
        # 内蔵 1 回：A・B を 1 回で回る遅い飛行（最後の回復 13 分）しかない。予備で 2 回飛べば 1 基ずつ速く回れる
        drive = floyd([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
        flights = [(["A", "B"], 0, 14, [6, 13]), (["A"], 1, 2, [1]), (["B"], 2, 2, [1])]
        results = {}
        for spare_total in (0, 1):
            inst = build(drive, flights, bases=("B1",), builtin=1, spare_total=spare_total, per_spare=1)
            exact = lexicographic(solve_exact(inst))
            out = run(inst, {}, perfect, deadline_step_min=0.01, max_iterations=30)
            count, end = plan_value(inst, out["routes"])
            with self.subTest(spare_total=spare_total):
                self.assertEqual(count, exact[0])
                self.assertLessEqual(end, exact[1] + 0.01 + TOL)
                self.assertGreaterEqual(end, exact[1] - TOL)
                results[spare_total] = (count, end, out["steps"]["hybrid"]["spares"])
        self.assertEqual(results[0][0], results[1][0])           # 回復数は同じ
        self.assertLess(results[1][1], results[0][1])            # 予備があると早く終わる
        self.assertEqual(results[1][2], ["B1-1"])

    def test_number_of_spares_changes_max_recovery(self):
        # 3 台（別の拠点）・各台は自分の近くの 3 基だけ回れる・内蔵 2 回・予備で +1 回
        size = 3 + 9
        drive = np.full((size, size), 50.0)
        np.fill_diagonal(drive, 0)
        flights = []
        for v in range(3):
            for k in range(3):
                lp = 3 * v + k
                drive[v, 3 + lp] = drive[3 + lp, v] = 1
                flights.append(([f"s{v}{k}"], lp, 2, [1]))
        drive = floyd(drive)
        for spare_total, expected in ((0, 6), (1, 7), (2, 8), (3, 9)):
            inst = build(drive, flights, bases=("B1", "B2", "B3"), builtin=2, spare_total=spare_total, per_spare=1)
            with patch("core.phase2_hybrid.solve_assignment", return_value=[]):
                out = solve_hybrid(inst, lambda i, r: None, deadline_step_min=1.0)
            hybrid = out["steps"]["hybrid"]
            with self.subTest(spare_total=spare_total):
                self.assertEqual(hybrid["max_recovered_by_flow"], expected)
                self.assertEqual(hybrid["max_recovered"], expected)        # 最大フローの担当がそのまま時刻表になる
                self.assertTrue(hybrid["max_recovered_proven"])
                self.assertEqual(len(hybrid["spares"]), min(spare_total, 3))
                self.assertEqual(out["violations"], [])
                self.assertTrue(out["eval"]["battery_ok"])


if __name__ == "__main__":
    unittest.main()

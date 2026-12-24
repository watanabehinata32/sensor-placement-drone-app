"""拠点ごとの担当範囲（phase2-territory）の定義・生成段階での除外・一貫した適用・Web の記録を確かめる.

確かめること
  1. 定義ファイルの読み込みと、センサー → 担当できる拠点の対応（重複可・定義漏れはエラー）
  2. 限定なし（None）は従来と同じ問題・モデルになる
  3. CVRP 型：担当外の (拠点, センサー) は拠点別候補・訪問枠変数・最大フローに現れない
  4. 初期解・締切探索・古典局所探索・部分問題型・並行探索型の最終計画が担当範囲を守る
  5. 独立検証器が担当範囲外の回復を違反として検出する（CVRP 型・総数え上げ型の両方）
  6. 総数え上げ型：担当外のセンサーを回るルートを数え上げない
  7. Web：条件への記録、condition_key（限定なしは従来どおり）、CSV、非対応の方式の拒否
"""
import json
import os
import tempfile
import unittest

from core.config import Config
from core.phase2 import enumerate_routes
from core.phase2_cvrp import CvrpRoadNetwork, build_cvrp_problem
from core.phase2_cvrp_ae import AnnealingResult
from core.phase2_cvrp_deadline import SearchSettings, prepare_cvrp, solve_deadline_cvrp, verify_cvrp_routes
from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
from core.phase2_cvrp_local import solve_local_cvrp
from core.phase2_cvrp_model import build_base_representatives, build_deadline_model
from core.phase2_cvrp_parallel import continue_parallel_cvrp
from core.phase2_verify import verify_plan
from core.territory import allowed_bases, base_allowed, base_municipalities, load_territory_file
from server.settings import APP_DIR
from test_phase2_cvrp import road
from test_phase2_dp_v01 import make_instance

# 2 拠点（道路の両端）。センサーはどちらの拠点からも届く。市町村 W（西）・E（東）・C（中央、重複）
SENSORS = {"w1": (1500, 300), "w2": (2500, 300), "c1": (5800, 300), "e1": (9500, 300), "e2": (10500, 300)}
MUNICIPALITY = {"w1": "W", "w2": "W", "c1": "C", "e1": "E", "e2": "E"}
TERRITORY = {"A": {"W", "C"}, "B": {"E", "C"}}


def two_base_problem(allowed=None, vehicles=(2, 2), spare_total=1):
    nodes = {"a": (0, 0), "b": (12_000, 0)}
    cfg = Config()
    cfg.road.launch_spacing_m = 500
    cfg.fleet.spare_total = spare_total
    net = CvrpRoadNetwork([road("R", "a", "b", nodes, 60)], nodes, SENSORS, cfg)
    bases = [{"base_id": "A", "node_id": "a", "vehicles": vehicles[0]},
             {"base_id": "B", "node_id": "b", "vehicles": vehicles[1]}]
    return build_cvrp_problem(net, (), SENSORS, bases, allowed_bases=allowed)


def territory_allowed(territory=TERRITORY):
    return allowed_bases(territory, MUNICIPALITY, SENSORS, ("A", "B"))


def assert_plan_in_territory(test, problem, routes):
    base_of = {v.vehicle_id: v.base_id for v in problem.vehicles}
    for vehicle_id, route in routes.items():
        for sensor in route.sensor_order:
            test.assertIn(base_of[vehicle_id], problem.allowed_bases[sensor], f"{vehicle_id} → {sensor}")


class TerritoryDefinitionTest(unittest.TestCase):
    def test_distributed_file_matches_the_agreed_territories(self):
        territory = load_territory_file(os.path.join(APP_DIR, "data", "territories.json"))
        self.assertEqual(base_municipalities(territory), {
            "B1": frozenset({"M01", "M02", "M04", "M05", "M06", "M07"}),
            "B2": frozenset({"M01", "M02", "M03"}),
            "B3": frozenset({"M05", "M07", "M08"}),
        })
        self.assertEqual(len(territory["sha256"]), 64)
        self.assertTrue(territory["id"] and territory["version"])

    def test_overlap_is_allowed_and_definition_gaps_are_errors(self):
        allowed = territory_allowed()
        self.assertEqual(allowed["w1"], {"A"})
        self.assertEqual(allowed["c1"], {"A", "B"})          # 重複する市町村は両方の拠点が担当できる
        self.assertEqual(allowed["e2"], {"B"})
        # どの拠点の担当にも入らない市町村は空集合（どの車両も回復できない）
        self.assertEqual(allowed_bases({"A": {"W"}, "B": {"E"}}, MUNICIPALITY, SENSORS, ("A", "B"))["c1"], frozenset())
        with self.assertRaises(ValueError):                  # 車両のいる拠点が定義にない
            allowed_bases({"A": {"W"}}, MUNICIPALITY, SENSORS, ("A", "B"))
        with self.assertRaises(ValueError):                  # 所属市町村が不明なセンサー
            allowed_bases(TERRITORY, {"w1": "W"}, SENSORS, ("A", "B"))
        self.assertTrue(base_allowed(None, "w1", "B"))
        self.assertFalse(base_allowed(allowed, "w1", "B"))

    def test_malformed_files_are_rejected(self):
        for body in ({"version": "1", "bases": {}}, {"territory_id": "t", "version": "1", "bases": {}},
                     {"territory_id": "t", "version": "1", "bases": {"A": {"municipalities": ["M", "M"]}}},
                     {"territory_id": "t", "version": "1", "unit": "road", "bases": {"A": {"municipalities": []}}}):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(body, f)
            try:
                with self.assertRaises(ValueError):
                    load_territory_file(f.name)
            finally:
                os.unlink(f.name)


class CvrpGenerationTest(unittest.TestCase):
    def test_no_territory_keeps_the_existing_problem_and_model(self):
        plain, unlimited = two_base_problem(), two_base_problem(allowed_bases({"A": {"W", "C", "E"}, "B": {"W", "C", "E"}},
                                                                               MUNICIPALITY, SENSORS, ("A", "B")))
        self.assertIsNone(plain.allowed_bases)
        for problem in (plain, unlimited):
            bases = build_base_representatives(problem)
            self.assertEqual({b: set(data.candidates) for b, data in bases.items()}, {"A": set(SENSORS), "B": set(SENSORS)})
        capacities = {v.idx: 2 for v in plain.vehicles}
        sizes = [build_deadline_model(p, build_base_representatives(p), capacities, 5, 999).size() for p in (plain, unlimited)]
        self.assertEqual(sizes[0], sizes[1])

    def test_out_of_territory_pairs_are_removed_before_model_building(self):
        problem = two_base_problem(territory_allowed())
        # 候補・代表行列（道路と離陸地点）は限定なしと同じ。拠点別の候補だけが絞られる
        plain = two_base_problem()
        self.assertEqual(problem.candidates, plain.candidates)
        self.assertEqual(problem.representatives, plain.representatives)
        bases = build_base_representatives(problem)
        self.assertEqual(set(bases["A"].candidates), {"w1", "w2", "c1"})
        self.assertEqual(set(bases["B"].candidates), {"c1", "e1", "e2"})
        capacities = {v.idx: 2 for v in problem.vehicles}
        model = build_deadline_model(problem, bases, capacities, 5, 999, objective="sum")
        for v in model.vehicles:
            self.assertEqual(set(v.data.candidates) <= {s for s in SENSORS if v.base_id in problem.allowed_bases[s]}, True)
        full = build_deadline_model(plain, build_base_representatives(plain), capacities, 5, 999, objective="sum")
        # 1 台あたり 訪問枠 2（容量）× 担当できるセンサー数：限定なし 2×5 → 限定あり 2×3
        self.assertEqual(full.size()["variables"], 4 * 2 * 5)
        self.assertEqual(model.size()["variables"], 4 * 2 * 3)

    def test_max_recovery_uses_the_territory(self):
        # 西の 2 基を担当できるのは A だけ。A の車を 1 台・内蔵 1 飛行にすると、西は 1 基しか回れない
        allowed = territory_allowed()
        for limit, expected in ((None, 5), (allowed, 4)):
            problem = two_base_problem(limit, vehicles=(1, 2), spare_total=0)
            problem.cfg.fleet.flights_builtin = 1
            prepared = prepare_cvrp(problem, SearchSettings())
            self.assertEqual(prepared.count, min(expected, 3))     # 3 台 × 1 飛行
        problem = two_base_problem(allowed, vehicles=(1, 2), spare_total=0)
        problem.cfg.fleet.flights_builtin = 2
        self.assertEqual(prepare_cvrp(problem, SearchSettings()).count, 5)

    def test_problem_requires_a_territory_for_every_down_sensor(self):
        with self.assertRaises(ValueError):
            two_base_problem({"w1": {"A"}})


class CvrpPipelineTest(unittest.TestCase):
    def setUp(self):
        self.problem = two_base_problem(territory_allowed())

    def _check(self, result):
        best = result.best.refined
        self.assertEqual(best.recovered, 5)
        assert_plan_in_territory(self, self.problem, best.routes)
        self.assertEqual(verify_cvrp_routes(self.problem, best.routes, best.spares, 5)[0], [])
        initial = getattr(result, "initial_best", None)       # 部分問題型・並行探索型はチェックポイントで確かめる
        if initial is not None:
            assert_plan_in_territory(self, self.problem, initial.refined.routes)

    def test_initial_plan_and_deadline_search(self):
        seen = []
        result = solve_deadline_cvrp(self.problem, solver=self._recorder(seen),
                                     settings=SearchSettings("sum", max_deadlines=3, retries=0, search_seconds=5))
        self._check(result)
        self._check_models(seen)

    def _recorder(self, seen):
        # 求解器の中の例外は探索側で BACKEND_ERROR として扱われるので、ここでは記録だけして後で確かめる
        def solver(model, _):
            seen.append(model)
            return AnnealingResult()
        return solver

    def _check_models(self, seen):
        self.assertTrue(seen)
        for model in seen:
            # どの車両の訪問枠にも担当外のセンサーは現れない
            for v in model.vehicles:
                for sensor in v.data.candidates:
                    self.assertIn(v.base_id, self.problem.allowed_bases[sensor])

    def test_local_search(self):
        self._check(solve_local_cvrp(self.problem, settings=SearchSettings(search_seconds=0.5), seed=0))

    def test_subproblem_and_parallel(self):
        search = SearchSettings("sum", search_seconds=0.5)
        checkpoint = prepare_hybrid_checkpoint(self.problem, settings=HybridSettings(search, warmup_seconds=0.1))
        assert_plan_in_territory(self, self.problem, checkpoint.best.refined.routes)
        for run in (lambda s: continue_hybrid_cvrp(checkpoint, group_size=2, solver=s),
                    lambda s: continue_parallel_cvrp(checkpoint, solver=s)):
            models = []
            self._check(run(self._recorder(models)))
            self._check_models(models)

    def test_verifier_rejects_out_of_territory_recovery(self):
        # 限定なしで作った計画のうち、担当外の回復を含むものは、限定ありの問題では違反になる
        plain = two_base_problem()
        result = solve_local_cvrp(plain, settings=SearchSettings(search_seconds=0.3), seed=0)
        routes, spares = result.best.refined.routes, result.best.refined.spares
        from core.phase2_cvrp import optimize_launch_sites
        a1 = next(v for v in plain.vehicles if v.base_id == "A")
        # A の車に東のセンサーを 1 基回らせた計画を作る（限定なしでは正しい）
        moved = dict(routes)
        for vid, route in routes.items():
            if "e2" in route.sensor_order:
                base = next(v.base_id for v in plain.vehicles if v.vehicle_id == vid)
                moved[vid] = optimize_launch_sites(plain, base, tuple(s for s in route.sensor_order if s != "e2"))
        moved[a1.vehicle_id] = optimize_launch_sites(plain, "A", routes[a1.vehicle_id].sensor_order + ("e2",))
        spares_ok = spares if len(moved[a1.vehicle_id].sensor_order) <= plain.cfg.fleet.flights_builtin else frozenset({a1.idx})
        self.assertEqual(verify_cvrp_routes(plain, moved, spares_ok, 5)[0], [])
        violations, _ = verify_cvrp_routes(self.problem, moved, spares_ok, 5)
        self.assertTrue(any("担当範囲外" in v and "e2" in v for v in violations), violations)


class EnumerationTest(unittest.TestCase):
    def _instance(self):
        # 拠点 A・B と離陸地点 L0〜L2。L0→w、L1→c、L2→e の 1 飛行 1 基
        drive = [[0, 50, 5, 10, 20], [50, 0, 20, 10, 5], [5, 20, 0, 8, 15], [10, 10, 8, 0, 8], [20, 5, 15, 8, 0]]
        flights = [("w", 0, 10, 5), ("c", 1, 10, 5), ("e", 2, 10, 5)]
        return make_instance(drive, flights, bases=("A", "B"))

    def test_routes_outside_the_territory_are_not_enumerated(self):
        inst = self._instance()
        plain = enumerate_routes(inst, ["L0", "L1", "L2"], 3)
        self.assertEqual({r["base"] for r in plain if "e" in r["sensors"]}, {"A", "B"})
        inst.allowed_bases = {"w": frozenset({"A"}), "c": frozenset({"A", "B"}), "e": frozenset({"B"})}
        limited = enumerate_routes(inst, ["L0", "L1", "L2"], 3)
        for route in limited:
            for sensor in route["sensors"]:
                self.assertIn(route["base"], inst.allowed_bases[sensor])
        # 担当内のセンサーだけのルートは、限定なしの同じルートと同じ（終わる時刻も同じ）
        same = {(r["base"], r["sensors"]): r["end_min"] for r in plain}
        for route in limited:
            self.assertAlmostEqual(route["end_min"], same[route["base"], route["sensors"]])
        expected = {(r["base"], r["sensors"]) for r in plain
                    if all(r["base"] in inst.allowed_bases[s] for s in r["sensors"])}
        self.assertEqual({(r["base"], r["sensors"]) for r in limited}, expected)
        self.assertLess(len(limited), len(plain))

    def test_verify_plan_flags_out_of_territory_recovery(self):
        inst = self._instance()
        plan = {0: [2], 1: [0]}            # A の車が e、B の車が w を回る
        self.assertEqual(verify_plan(inst, plan)["violations"], [])
        inst.allowed_bases = {"w": frozenset({"A"}), "c": frozenset({"A", "B"}), "e": frozenset({"B"})}
        violations = verify_plan(inst, plan)["violations"]
        self.assertEqual(len([v for v in violations if "担当範囲外" in v]), 2)
        self.assertEqual(verify_plan(inst, {0: [0, 1], 1: [2]})["violations"], [])


class WebTerritoryTest(unittest.TestCase):
    def setUp(self):
        from server import data, jobs, methods
        self.data, self.jobs, self.methods = data, jobs, methods

    def _conditions(self, territory):
        from server.eval_cases import build_cases
        case = {c["id"]: c for c in build_cases()}["sample"]
        conditions = dict(closed=list(case["closed"]), down=list(case["down"]), bases=list(case["bases"]),
                          fleet={k: case["fleet"][k] for k in ("charge_min", "flights_builtin", "spare_total",
                                                               "flights_per_spare")}, end_mode="recovery")
        if territory:
            conditions["territory"] = self.data.territory_definition()
        return conditions

    def test_condition_key_is_unchanged_without_territory(self):
        plain, limited = self._conditions(False), self._conditions(True)
        self.assertNotIn("territory", plain)
        key = self.jobs.condition_key(plain)
        # 担当範囲を入れる前の鍵の作り方（phase2-web-solver-select）と同じ値
        import hashlib
        canonical = dict(closed=sorted(plain["closed"]), down=sorted(plain["down"]),
                         bases=sorted((b["base_id"], b["node_id"], int(b["vehicles"])) for b in plain["bases"]),
                         fleet={k: plain["fleet"][k] for k in sorted(plain["fleet"])}, end_mode="recovery")
        self.assertEqual(key, hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()[:16])
        self.assertNotEqual(self.jobs.condition_key(limited), key)

    def test_conditions_build_limited_problems_and_record_the_definition(self):
        limited = self._conditions(True)
        self.assertEqual(limited["territory"]["id"], "base_territory_v1")
        allowed = self.data.territory_allowed(limited)
        sensors = self.data.sensors()
        territory = base_municipalities(limited["territory"])
        for sensor, bases in allowed.items():
            self.assertEqual(bases, {b for b in ("B1", "B2", "B3") if sensors[sensor][2] in territory[b]})
        self.assertIsNone(self.data.territory_allowed(self._conditions(False)))
        problem = self.data.cvrp_problem(limited)
        self.assertEqual(problem.allowed_bases, allowed)
        _, inst = self.data.app_instance(limited)
        self.assertEqual(inst.allowed_bases, allowed)
        _, plain_inst = self.data.app_instance(self._conditions(False))
        self.assertIsNone(plain_inst.allowed_bases)

    def test_csv_records_the_territory_setting(self):
        record = dict(run_id="r", status="done", case=None, condition_key="k", method_id="cvrp_sum",
                      method_label="CVRP", method_version="v", implementation={}, evaluation_version="v1.1",
                      params={}, summary=dict(comm_down=1, max_recoverable=1, max_recoverable_proven=True, recovered=1,
                                              recovery_min=1.0, lower_bound_min=None, gap_min=None, violations=0),
                      perf={}, created_at="t", conditions=dict(closed=[]))
        header, row = self.jobs.export_csv([record]).lstrip("\ufeff").splitlines()[:2]
        column = header.split(",").index("territory")
        self.assertEqual(row.split(",")[column], "none")
        record["conditions"]["territory"] = self.data.territory_definition()
        row = self.jobs.export_csv([record]).lstrip("\ufeff").splitlines()[1]
        self.assertEqual(row.split(",")[column], "base_territory_v1@2026-12-23")

    def test_only_enumeration_and_cvrp_methods_support_territory(self):
        supported = {m["id"] for m in self.methods.METHODS if m["supports"]["territory"]}
        self.assertEqual(supported, {m["id"] for m in self.methods.METHODS} - {"hybrid"})
        self.assertIn("enumeration", supported)


class WebRequestTest(unittest.TestCase):
    def test_request_with_territory_is_recorded_and_hybrid_is_rejected(self):
        try:
            from server import main
        except Exception as error:     # 道路網の読み込み等に失敗する環境では飛ばす
            self.skipTest(f"server.main を読み込めません: {error}")
        req = main.Phase2Request(closed=[], down=[], bases=[], case_id="sample", territory=True, method="cvrp_sum")
        conditions, case = main._phase2_conditions(req)
        self.assertEqual(case["id"], "sample")
        self.assertEqual(conditions["territory"]["id"], "base_territory_v1")
        plain, _ = main._phase2_conditions(main.Phase2Request(closed=[], down=[], bases=[], case_id="sample"))
        self.assertNotIn("territory", plain)
        req = main.Phase2Request(closed=[], down=[], bases=[], case_id="sample", territory=True, method="hybrid",
                                 params={})
        with self.assertRaisesRegex(ValueError, "担当範囲"):
            main._phase2_method(req, conditions)


if __name__ == "__main__":
    unittest.main()

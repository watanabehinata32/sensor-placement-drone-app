"""CVRP v0.1の前処理・固定順序DPを、EVALUATION.md v1.1の各ケースで確認する。

リポジトリ直下で実行する。
    for case in sample 8 16 24 32 40 44; do
        python3 tools/check_cvrp_v01.py --case "$case"
    done
各プロセスで1ケースを計測するため、ピークRSSにはPythonとライブラリの分も含む。
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import Config, DroneSpec, FleetSpec
from core.data_io import load_roads, load_scenario, load_sensors
from core.phase2_cvrp import (
    CvrpRoadNetwork,
    build_cvrp_problem,
    evaluate_representative_route,
    optimize_launch_sites,
    verification_instance,
)
from core.phase2_verify import verify_plan

# 評価仕様 v1.1 §5で確定済みの選択順を使用する。
SCALE_ORDER = (
    "P01_1", "P02_1", "P03_1", "P04_2", "P05_1", "P06_1", "P07_1", "P08_1",
    "P01_2", "P02_2", "P03_2", "P04_3", "P05_2", "P06_2", "P07_2", "P08_2",
    "P01_3", "P02_3", "P03_4", "P04_4", "P05_3", "P06_3", "P07_3", "P08_3",
    "P01_4", "P02_4", "P03_6", "P04_5", "P05_4", "P06_4", "P07_4", "P08_4",
    "P01_5", "P02_5", "P03_7", "P04_6", "P05_5", "P06_5", "P07_5", "P08_5",
    "P01_6", "P02_7", "P03_9", "P04_7",
)
SAMPLE_UNREACHABLE = {"P07_1", "P07_5", "P07_7", "P07_9"}
INPUTS = (
    "EVALUATION.md", "data/phase1_exact_placement.json", "data/data_transformed.json",
    "data/roads_company/scenario.json", "data/roads_company/road_nodes.geojson",
    "data/roads_company/road_segments.geojson", "data/roads_company/facilities.geojson",
    "data/roads_company/loader_config.json",
)


def load_case(case):
    """固定配置と共通シナリオからネットワーク、閉鎖区間、通信断ID、拠点を返す。"""
    data = ROOT / "data"
    roads = data / "roads_company"
    segments, nodes = load_roads(str(roads / "road_segments.geojson"), str(roads / "road_nodes.geojson"),
                                 config=str(roads / "loader_config.json"))
    sensors = load_sensors(data / "data_transformed.json")
    scenario = load_scenario(roads / "scenario.json")
    placement = json.loads((data / "phase1_exact_placement.json").read_text(encoding="utf-8"))
    installed = {row["id"] for row in placement["placed"]}
    if len(installed) != 80 or placement["total_cost"] != 6240:
        raise ValueError("評価仕様の固定配置と一致しません")

    down = scenario["comm_down"] if case == "sample" else SCALE_ORDER[:int(case)]
    closed = scenario["closed_segments"] if case == "sample" else ()
    if not set(down) <= installed:
        raise ValueError("評価ケースに未設置のセンサーがあります")

    raw = scenario["raw"]
    drone = raw["drone"]
    dock = raw["dock"]
    vehicle = raw["vehicle"]
    cfg = Config(
        drone=DroneSpec(speed_kmh=drone["cruise_speed_kmh"], hover_min=drone["on_station_time_min"],
                        max_flight_min=drone["max_flight_time_min"], max_sensors_per_flight=1),
        fleet=FleetSpec(charge_min=dock["charge_time_min"], flights_builtin=1 + dock["internal_charges"],
                        spare_total=raw["fleet"]["total_spare_batteries"],
                        flights_per_spare=dock["charges_per_spare_battery"],
                        launch_setup_min=vehicle["launch_setup_time_min"]),
    )
    network = CvrpRoadNetwork(segments, nodes, sensors, cfg,
                              launchable_highways=vehicle["launchable_highways"],
                              max_round_trip_km=drone["max_round_trip_km"])
    return network, closed, down, scenario["bases"]


TERRITORY_FILE = ROOT / "data" / "territories.json"


def load_problem(case, territory=None):
    """load_case の入力から CVRP 問題を作る。territory（load_territory_file の辞書）があれば担当範囲で限定する。"""
    from core.territory import allowed_bases, base_municipalities
    network, closed, down, bases = load_case(case)
    allowed = None
    if territory is not None:
        active = [b["base_id"] for b in bases if int(b.get("vehicles", 1)) > 0]
        allowed = allowed_bases(base_municipalities(territory), {s: network.sensors[s][2] for s in down}, down, active)
    return build_cvrp_problem(network, closed, down, bases, allowed_bases=allowed)


def fixed_orders(problem):
    """通信断順に各車へ1基ずつ渡す検証用の固定計画。上限を超える分は1号車に配る。"""
    fleet = problem.cfg.fleet
    normal_slots = list(problem.vehicles) * fleet.flights_builtin
    spare_vehicle = problem.vehicles[0]
    extra_slots = [spare_vehicle] * fleet.flights_per_spare if fleet.spare_total else []
    sensors = problem.representative_times.sensor_ids
    slots = (normal_slots + extra_slots)[:len(sensors)]
    orders = {vehicle.vehicle_id: [] for vehicle in problem.vehicles}
    for sensor_id, vehicle in zip(sensors, slots, strict=True):
        orders[vehicle.vehicle_id].append(sensor_id)
    spares = {spare_vehicle.idx} if len(sensors) > len(normal_slots) else set()
    return orders, spares


def verify_routes(problem, routes, spares):
    """既存の独立検証器に渡し、各車の順序・時刻と照合する。"""
    inst, routes_by_index = verification_instance(problem, routes)
    for vehicle in inst.vehicles:
        route = routes[vehicle.vehicle_id]
        actual_order = tuple(inst.flights[f].sensors[0] for f in routes_by_index[vehicle.idx])
        if actual_order != route.sensor_order:
            raise RuntimeError(f"巡回順序が変わりました: {vehicle.vehicle_id}")
    result = verify_plan(inst, routes_by_index, spares, allow_unserved=False)
    for key, field in (("makespan_recovery", "last_recovery_min"), ("makespan_return", "return_min")):
        reported = max(getattr(route, field) for route in routes.values())
        if abs(result[key] - reported) > 1e-6:
            raise RuntimeError(f"時刻が独立検証と一致しません: {key}")
    return result


def check_case(case):
    """前処理とDPの壁時計時間、候補数、時刻、独立検証結果を返す。"""
    started = perf_counter()
    network, closed, down, bases = load_case(case)
    network_ready = perf_counter()
    problem = build_cvrp_problem(network, closed, down, bases)
    problem_ready = perf_counter()
    expected_unreachable = SAMPLE_UNREACHABLE if case == "sample" else set()
    if set(problem.unreachable_sensor_ids) != expected_unreachable:
        raise RuntimeError(f"評価仕様と到達可能性が一致しません: {case}")

    orders, spares = fixed_orders(problem)
    reference = {
        v.vehicle_id: evaluate_representative_route(problem, v.base_id, orders[v.vehicle_id])
        for v in problem.vehicles
    }
    started_dp = perf_counter()
    optimized = {
        v.vehicle_id: optimize_launch_sites(problem, v.base_id, orders[v.vehicle_id])
        for v in problem.vehicles
    }
    dp_seconds = perf_counter() - started_dp
    before = verify_routes(problem, reference, spares)
    after = verify_routes(problem, optimized, spares)
    if before["violations"] or after["violations"]:
        raise RuntimeError(f"制約違反があります: {before['violations']}, {after['violations']}")
    if any(optimized[v].last_recovery_min > reference[v].last_recovery_min + 1e-6 for v in orders):
        raise RuntimeError("離陸地点の最適化によって回復時刻が悪化しました")

    counts = [len(group) for group in problem.candidates.values()]
    representative_count = len(problem.representatives)
    unique_points = {candidate.launch_id for group in problem.candidates.values() for candidate in group}
    rep = problem.representative_times
    peak_rss_mib = None
    if resource is not None:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mib = peak_rss / (1024 ** (2 if sys.platform == "darwin" else 1))
    return dict(
        case=case, evaluation_version="v1.1", algorithm="fixed-order launch-site DP",
        solver="SciPy Dijkstra and NumPy", trial=1, time_limit_seconds=None,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        platform=platform.platform(), python=platform.python_version(), machine=platform.machine(),
        input_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in INPUTS},
        spare_vehicle_ids=[v.vehicle_id for v in problem.vehicles if v.idx in spares],
        settings=problem.cfg.to_dict(), fixed_orders=orders,
        comm_down=len(down), reachable=representative_count, unreachable=list(problem.unreachable_sensor_ids),
        candidate_pairs=sum(counts), unique_launch_points=len(unique_points),
        representative_count=representative_count,
        average_candidates_per_reachable=sum(counts) / representative_count,
        max_candidates_per_sensor=max(counts),
        matrix_shapes=dict(between=rep.drive_between_min.shape, transition=rep.transition_min.shape,
                           start=rep.first_launch_min.shape, return_from_last=rep.launch_to_return_min.shape),
        data_and_road_network_seconds=network_ready - started,
        candidates_and_matrices_seconds=problem_ready - network_ready,
        preprocessing_seconds=problem_ready - started, dp_seconds=dp_seconds,
        peak_rss_mib=peak_rss_mib,
        recovery_before_min=before["makespan_recovery"], recovery_after_min=after["makespan_recovery"],
        improvement_min=before["makespan_recovery"] - after["makespan_recovery"],
        return_before_min=before["makespan_return"], return_after_min=after["makespan_return"],
        violations_before=before["violations"], violations_after=after["violations"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("sample", "8", "16", "24", "32", "40", "44"), required=True)
    print(json.dumps(check_case(parser.parse_args().case), ensure_ascii=False))

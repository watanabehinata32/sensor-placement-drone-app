"""Phase 2 CVRP v0.1 の入力生成と、巡回順序を固定した離陸地点の最適化。

各飛行で1基を回復する。距離は m、走行・飛行・回復に関する時間はすべて分。
"""
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from math import inf, isfinite
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .config import Config
from .preprocess import EPS, RoadNetwork
from .routing import Flight, Instance, Vehicle
from .territory import base_allowed


class CvrpRoadNetwork(RoadNetwork):
    """既存の候補生成を使い、離陸候補を正確に同じ位置の場合だけ統合する。

    共通の物理条件 common-v1（core/physical.py）の道路網でもある。総数え上げ型も、この道路網の run() で
    前処理する（一方通行を守る向きありのグラフ・丸めない時間・往復距離の上限）。
    """

    directed = True
    exact_times = True

    def __init__(self, segments, nodes, sensors, cfg=None, *,
                 launchable_highways=("trunk", "primary", "secondary"), max_round_trip_km=20.0):
        cfg = deepcopy(cfg) if cfg is not None else Config()
        cfg.road.add_sensor_projections = True
        super().__init__(segments, nodes, sensors, cfg, launch_merge_m=0.0,
                         launchable_highways=frozenset(launchable_highways))
        self.max_round_trip_m = max_round_trip_km * 1000

    def open_drive_graph(self, closed):
        """閉鎖を除いた有向グラフ。両方向通行の区間は逆向きにも辺を持つ。"""
        weights = {}
        for u, v, seconds, segment_id in zip(self.eu, self.ev, self.ew, self.eseg, strict=True):
            if segment_id in closed:
                continue
            edge = (int(u), int(v))
            weights[edge] = min(weights.get(edge, inf), seconds)
            if not self.segments[segment_id].get("oneway", False):
                reverse = edge[::-1]
                weights[reverse] = min(weights.get(reverse, inf), seconds)
        rows, columns = zip(*weights) if weights else ((), ())
        return csr_matrix((list(weights.values()), (rows, columns)),
                          shape=(self.n_vertices, self.n_vertices), dtype=float)


@dataclass(frozen=True)
class LaunchCandidate:
    sensor_id: str
    launch_id: str
    x: float
    y: float
    road_segment_ids: tuple[str, ...]  # 区間端点では、接続する開通済み離陸可能区間
    flight_distance_m: float         # 片道
    flight_min: float                # 滞空を含む往復
    recovery_offset_min: float       # 離陸から滞空終了まで
    reachable_from_bases: tuple[str, ...]
    returnable_to_bases: tuple[str, ...]
    vertex: int


@dataclass(frozen=True)
class RepresentativeTimes:
    """将来の割当・順序の入力。到達不能な値は +inf。

    センサー順は sensor_ids、拠点順は base_ids。センサー間の行列は [出発, 到着]。
    """
    sensor_ids: tuple[str, ...]
    base_ids: tuple[str, ...]
    drive_from_base_min: np.ndarray   # [拠点, センサー]
    first_launch_min: np.ndarray     # [拠点, センサー]
    drive_between_min: np.ndarray    # [センサー, センサー]
    transition_min: np.ndarray       # [センサー, センサー] 前の離陸から次の離陸まで
    flight_min: np.ndarray           # [センサー] 離陸から着陸まで
    recovery_offset_min: np.ndarray  # [センサー] 離陸から回復まで
    drive_to_base_min: np.ndarray    # [センサー, 拠点]
    launch_to_return_min: np.ndarray # [センサー, 拠点] 最後の離陸から拠点帰着まで


@dataclass(frozen=True)
class CvrpProblem:
    cfg: Config
    vehicles: tuple[Vehicle, ...]
    candidates: dict[str, tuple[LaunchCandidate, ...]]
    representatives: dict[str, LaunchCandidate]
    unreachable_sensor_ids: tuple[str, ...]
    representative_times: RepresentativeTimes
    drive_graph: csr_matrix
    base_vertices: tuple[int, ...]
    from_base_min: np.ndarray        # [拠点, 道路網の頂点]
    to_base_min: np.ndarray          # [拠点, 道路網の頂点]
    sensor_xy: dict[str, tuple[float, float]] = field(default_factory=dict)
    max_round_trip_m: float = 20_000.0
    # 拠点ごとの担当範囲: センサー → 担当できる拠点の集合（core.territory）。None は限定なし（従来どおり）。
    # 道路の通行は限定しないので、候補・走行時間・代表行列は限定なしと同じで、拠点別の候補だけを絞る。
    allowed_bases: Mapping[str, frozenset[str]] | None = None


@dataclass(frozen=True)
class ScheduledFlight:
    candidate: LaunchCandidate
    launch_min: float
    recovery_min: float
    landing_min: float


@dataclass(frozen=True)
class FixedOrderResult:
    base_id: str
    sensor_order: tuple[str, ...]
    stops: tuple[ScheduledFlight, ...]
    last_recovery_min: float
    return_min: float

    @property
    def feasible(self):
        """走行・飛行・帰着が可能。飛行回数と予備の配分は計画全体で検証する。"""
        return isfinite(self.return_min)


class SearchBudgetExpired(TimeoutError):
    """探索を途中で終了し、部分計画を破棄する。"""


def check_search_budget(end_at):
    if end_at is not None and perf_counter() >= end_at:
        raise SearchBudgetExpired


def _drive_minutes(graph, origins, destinations, *, end_at=None):
    """出発点を重複排除して計算し、必要な到着点の列だけを保持する。"""
    sources, row_indices = np.unique(np.asarray(origins, dtype=int), return_inverse=True)
    ends = np.asarray(destinations, dtype=int)
    minutes = np.empty((len(sources), len(ends)))
    if len(ends):
        # scipy は全頂点への距離を返す。まとめて計算する出発点数を抑える。
        batch_size = 64
        for start in range(0, len(sources), batch_size):
            check_search_budget(end_at)
            batch = slice(start, start + batch_size)
            seconds = dijkstra(graph, directed=True, indices=sources[batch])
            minutes[batch] = seconds[:, ends] / 60
    return minutes[row_indices]


def _representative_times(representatives, base_ids, graph, from_base, to_base, cfg):
    sensor_ids = tuple(representatives)
    vertices = [candidate.vertex for candidate in representatives.values()]
    flight = np.array([candidate.flight_min for candidate in representatives.values()])
    recovery = np.array([candidate.recovery_offset_min for candidate in representatives.values()])
    drive_from = from_base[:, vertices]
    drive_to = to_base[:, vertices].T
    drive_between = _drive_minutes(graph, vertices, vertices)
    setup = cfg.fleet.launch_setup_min
    transition = flight[:, None] + np.maximum(cfg.fleet.charge_min, drive_between + setup)
    return RepresentativeTimes(sensor_ids, base_ids, drive_from, drive_from + setup, drive_between,
                               transition, flight, recovery, drive_to, flight[:, None] + drive_to)


def build_cvrp_problem(network: CvrpRoadNetwork, closed_segments, comm_down, bases, *,
                       allowed_bases: Mapping[str, Iterable[str]] | None = None) -> CvrpProblem:
    """道路網、閉鎖区間ID、通信断ID、既存形式の拠点情報から全候補と代表行列を作る。

    allowed_bases: 担当範囲（センサー → 担当できる拠点）。None なら限定なし。
    """
    closed = set(closed_segments)
    sensor_ids = tuple(comm_down)
    bases = tuple(bases)
    if unknown := closed - network.segments.keys():
        raise ValueError(f"不明な閉鎖区間ID: {sorted(unknown)}")
    if unknown := set(sensor_ids) - network.sensors.keys():
        raise ValueError(f"不明なセンサーID: {sorted(unknown)}")
    if len(set(sensor_ids)) != len(sensor_ids):
        raise ValueError("通信断センサーIDが重複しています")
    if len({b["base_id"] for b in bases}) != len(bases):
        raise ValueError("拠点IDが重複しています")
    if allowed_bases is not None:
        if missing := [s for s in sensor_ids if s not in allowed_bases]:
            raise ValueError(f"担当範囲が指定されていない通信断センサーがあります: {missing}")
        allowed_bases = {s: frozenset(allowed_bases[s]) for s in sensor_ids}

    active_bases = [(b, int(b.get("vehicles", 1))) for b in bases]
    active_bases = [(b, count) for b, count in active_bases if count > 0]
    base_ids = tuple(b["base_id"] for b, _ in active_bases)
    base_vertices = tuple(network.vidx[b["node_id"]] for b, _ in active_bases)
    vehicles = []
    for b, count in active_bases:
        for i in range(count):
            base_id = b["base_id"]
            vehicles.append(Vehicle(len(vehicles), f"{base_id}-{i + 1}", base_id, b.get("name") or base_id))

    graph = network.open_drive_graph(closed)
    vertices = range(network.n_vertices)
    from_base = _drive_minutes(graph, base_vertices, vertices)
    to_base = _drive_minutes(graph.T.tocsr(), base_vertices, vertices)
    reachable_from = np.isfinite(from_base)
    returnable_to = np.isfinite(to_base)
    usable_vertex = (reachable_from & returnable_to).any(axis=0)
    drone = network.cfg.drone
    max_distance = min(drone.one_way_reach_m, network.max_round_trip_m / 2)
    speed = drone.speed_kmh * 1000 / 60

    open_segments = []
    for point in network.launch_points:
        segments = point["node_segments"] if point["segment_id"] is None else (point["segment_id"],)
        open_segments.append(tuple(sorted(set(segments) - closed)))

    candidates = {}
    representatives = {}
    for sensor_id in sensor_ids:
        options = []
        for index, distance in sorted(network.sensor_lp[sensor_id].items()):
            point = network.launch_points[index]
            vertex = point["vertex"]
            if not usable_vertex[vertex] or not open_segments[index] or distance > max_distance + EPS:
                continue
            one_way = distance / speed
            options.append(LaunchCandidate(
                sensor_id, point["launch_id"], point["x"], point["y"], open_segments[index],
                distance, 2 * one_way + drone.hover_min, one_way + drone.hover_min,
                tuple(base_ids[i] for i in np.flatnonzero(reachable_from[:, vertex])),
                tuple(base_ids[i] for i in np.flatnonzero(returnable_to[:, vertex])),
                vertex,
            ))
        candidates[sensor_id] = tuple(options)
        if options:
            representatives[sensor_id] = min(options, key=lambda p: (p.flight_distance_m, p.launch_id))

    cfg = deepcopy(network.cfg)
    times = _representative_times(representatives, base_ids, graph, from_base, to_base, cfg)
    unreachable = tuple(sensor_id for sensor_id in sensor_ids if not candidates[sensor_id])
    return CvrpProblem(cfg, tuple(vehicles), candidates, representatives, unreachable, times,
                       graph, base_vertices, from_base, to_base,
                       {s: tuple(network.sensors[s][:2]) for s in sensor_ids}, network.max_round_trip_m,
                       allowed_bases)


def base_representative_data(problem: CvrpProblem, base_id: str):
    """拠点へ往復できる候補から、1基ずつ最寄り点を選ぶ。行列のセンサー軸は選択順。

    担当範囲があれば、その拠点の担当外のセンサーはここで除く（訪問枠変数・最大フロー・初期解・局所探索・
    部分問題はすべてこの拠点別の候補から作るので、担当外の組は生成段階で現れない）。
    """
    base_index = problem.representative_times.base_ids.index(base_id)
    representatives = {}
    for sensor, candidates in problem.candidates.items():
        if not base_allowed(problem.allowed_bases, sensor, base_id):
            continue
        feasible = (p for p in candidates if base_id in p.reachable_from_bases and base_id in p.returnable_to_bases)
        candidate = min(feasible, key=lambda p: (p.flight_distance_m, p.launch_id), default=None)
        if candidate is not None:
            representatives[sensor] = candidate
    times = _representative_times(representatives, (base_id,), problem.drive_graph,
                                  problem.from_base_min[base_index:base_index + 1],
                                  problem.to_base_min[base_index:base_index + 1], problem.cfg)
    return representatives, times


def _schedule(problem, base_id, sensor_order, pools, *, cache=None, end_at=None):
    check_search_budget(end_at)
    base_ids = problem.representative_times.base_ids
    if base_id not in base_ids:
        raise ValueError(f"車両がいる拠点のIDを指定してください: {base_id}")
    if len(set(sensor_order)) != len(sensor_order):
        raise ValueError("巡回順序に重複したセンサーIDがあります")
    if not sensor_order:
        return FixedOrderResult(base_id, sensor_order, (), 0.0, 0.0)

    infeasible = FixedOrderResult(base_id, sensor_order, (), inf, inf)
    options = [pools[sensor_id] for sensor_id in sensor_order]
    if not all(options):
        return infeasible

    base_idx = base_ids.index(base_id)
    setup = problem.cfg.fleet.launch_setup_min
    charge = problem.cfg.fleet.charge_min
    vertices = [[candidate.vertex for candidate in group] for group in options]
    launch_times = [problem.from_base_min[base_idx, vertices[0]] + setup]
    predecessors = []
    for position in range(1, len(options)):
        check_search_budget(end_at)
        if not np.isfinite(launch_times[-1]).any():
            return infeasible
        origins, destinations = vertices[position - 1], vertices[position]

        def compute_drive():
            return _drive_minutes(problem.drive_graph, origins, destinations, end_at=end_at)

        drive = cache.drive_matrix(origins, destinations, compute_drive) if cache else compute_drive()
        previous_flight = np.array([candidate.flight_min for candidate in options[position - 1]])
        next_times = (launch_times[-1] + previous_flight)[:, None] + np.maximum(charge, drive + setup)
        parent = np.argmin(next_times, axis=0)
        predecessors.append(parent)
        launch_times.append(next_times[parent, np.arange(len(parent))])

    check_search_budget(end_at)
    return_drive = problem.to_base_min[base_idx, vertices[-1]]
    recoveries = launch_times[-1] + np.array([candidate.recovery_offset_min for candidate in options[-1]])
    recoveries = np.where(np.isfinite(return_drive), recoveries, inf)
    last = int(np.argmin(recoveries))
    if not isfinite(recoveries[last]):
        return infeasible

    chosen = [last]
    for parent in reversed(predecessors):
        chosen.append(int(parent[chosen[-1]]))
    stops = []
    for position, index in enumerate(reversed(chosen)):
        candidate = options[position][index]
        launch = float(launch_times[position][index])
        stops.append(ScheduledFlight(candidate, launch, launch + candidate.recovery_offset_min,
                                     launch + candidate.flight_min))
    return FixedOrderResult(base_id, sensor_order, tuple(stops), stops[-1].recovery_min,
                            stops[-1].landing_min + float(return_drive[last]))


def optimize_launch_sites(problem: CvrpProblem, base_id: str, sensor_order: Iterable[str],
                          *, cache=None, end_at=None) -> FixedOrderResult:
    """固定順に全候補から選ぶ。DPの時刻更新は O(mK²)、走行時間の探索は別途必要。"""
    check_search_budget(end_at)
    order = tuple(sensor_order)
    if cache is None:
        return _schedule(problem, base_id, order, problem.candidates, end_at=end_at)
    cache.ensure_problem(problem)

    def compute():
        return _schedule(problem, base_id, order, problem.candidates, cache=cache, end_at=end_at)

    return cache.fixed_order(base_id, order, compute)


def evaluate_representative_route(problem: CvrpProblem, base_id: str,
                                  sensor_order: Iterable[str]) -> FixedOrderResult:
    """同じ順序を代表地点だけで実行した時刻。後段DPとの比較に使う。"""
    order = tuple(sensor_order)
    pools = {s: (problem.representatives[s],) if problem.candidates[s] else () for s in order}
    return _schedule(problem, base_id, order, pools)


def evaluate_base_representative_route(problem: CvrpProblem, base_id: str, sensor_order: Iterable[str],
                                       representatives: Mapping[str, LaunchCandidate], *, end_at=None) -> FixedOrderResult:
    """指定拠点の代表だけを使って固定順序の時刻表を再計算する。"""
    order = tuple(sensor_order)
    pools = {s: (representatives[s],) if s in representatives else () for s in order}
    return _schedule(problem, base_id, order, pools, end_at=end_at)


def verification_instance(problem: CvrpProblem, routes: Mapping[str, FixedOrderResult], *, end_at=None):
    """車両ID別の計画を、既存 verify_plan(inst, routes, spares=...) 用に変換する。"""
    vehicle_by_id = {vehicle.vehicle_id: vehicle for vehicle in problem.vehicles}
    selected = {}
    flights = []
    candidate_vertices = []
    flight_routes = {}

    for vehicle_id, route in routes.items():
        vehicle = vehicle_by_id[vehicle_id]
        if vehicle.base_id != route.base_id or not route.feasible:
            raise ValueError(f"実行可能で、車両の拠点が一致する巡回を指定してください: {vehicle_id}")
        flight_routes[vehicle.idx] = []
        for stop in route.stops:
            candidate = stop.candidate
            key = candidate.sensor_id, candidate.launch_id
            if key not in selected:
                f = len(flights)
                selected[key] = f
                candidate_vertices.append(candidate.vertex)
                flights.append(Flight(
                    f, f"{candidate.sensor_id}@{candidate.launch_id}", candidate.launch_id,
                    [candidate.sensor_id], candidate.flight_min, [candidate.recovery_offset_min],
                    candidate.x, candidate.y,
                ))
            flight_routes[vehicle.idx].append(selected[key])

    base_ids = problem.representative_times.base_ids
    vertices = list(problem.base_vertices)
    point_of_base = {b: i for i, b in enumerate(base_ids)}
    points = {v: i for i, v in enumerate(vertices)}
    point_of_flight = []
    for vertex in candidate_vertices:
        if vertex not in points:
            points[vertex] = len(vertices)
            vertices.append(vertex)
        point_of_flight.append(points[vertex])
    instance = Instance(
        vehicles=list(problem.vehicles), flights=flights, targets=list(problem.representatives),
        unreachable=list(problem.unreachable_sensor_ids),
        drive=_drive_minutes(problem.drive_graph, vertices, vertices, end_at=end_at),
        labels=list(base_ids) + [f"vertex:{v}" for v in vertices[len(base_ids):]],
        point_of_base=point_of_base, point_of_flight=point_of_flight, cfg=problem.cfg,
        sensor_xy=problem.sensor_xy,
        n_flights_all=sum(map(len, problem.candidates.values())),
        allowed_bases=problem.allowed_bases,
    )
    return instance, flight_routes

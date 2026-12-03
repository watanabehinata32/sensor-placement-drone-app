"""v0.3 の答え合わせ用：小さい問題を「全部試す」だけで解く、独立した厳密解の計算.

core/ の部品（DP・最大フロー・QUBO・routing の時刻計算・phase2_verify）は 1 つも使わない。
Instance の数値（走行時間の表・飛行・設定）だけを読み、時刻を自分で数える。

  ・vehicle_routes … 1 台が、決まったセンサーの組をちょうど 1 回ずつ回る全部の順番と、その時刻
  ・solve_exact    … 担当の分け方 × 予備の積み方 × 順番 を全部試し、回復数ごとの最短の終了時刻を出す
"""
import itertools
import math
from functools import lru_cache

EPS = 1e-9


def timeline(inst, vehicle, route):
    """(各センサーの回復時刻 dict, 最後の回復, 帰着) を表から数える。走れない区間があれば None."""
    fleet = inst.cfg.fleet
    base = inst.point_of_base[inst.vehicles[vehicle].base_id]
    here, free_at, landed = base, 0.0, None
    recovered = {}
    for f in route:
        flight = inst.flights[f]
        there = inst.point_of_flight[f]
        drive = float(inst.drive[here][there])
        if not math.isfinite(drive):
            return None
        launch = free_at + drive + fleet.launch_setup_min
        if landed is not None:
            launch = max(launch, landed + fleet.charge_min)
        for sensor, offset in zip(flight.sensors, flight.recover_off):
            recovered[sensor] = launch + offset
        landed = launch + flight.flight_min
        free_at, here = landed, there
    back = float(inst.drive[here][base]) if route else 0.0
    if not math.isfinite(back):
        return None
    end_return = free_at + back if route else 0.0
    return recovered, max(recovered.values(), default=0.0), end_return


def vehicle_routes(inst, vehicle, sensors, flight_limit, *, deadlines=None, return_deadline=math.inf,
                   forbidden_transitions=()):
    """1 台が sensors をちょうど 1 回ずつ回る、決まりを守る全部のルート {route: 終了時刻（end_mode の定義）}."""
    deadlines = deadlines or {}
    sensors = frozenset(sensors)
    if not sensors:
        return {(): 0.0} if return_deadline >= -EPS else {}
    usable = [f for f, flight in enumerate(inst.flights)
              if set(flight.sensors) <= sensors and len(set(flight.sensors)) == len(flight.sensors)]
    found = {}
    for count in range(1, min(flight_limit, len(sensors)) + 1):
        for route in itertools.permutations(usable, count):
            covered = [s for f in route for s in inst.flights[f].sensors]
            if len(covered) != len(set(covered)) or set(covered) != sensors:
                continue
            if set(zip(route, route[1:])) & set(forbidden_transitions):
                continue
            times = timeline(inst, vehicle, route)
            if times is None:
                continue
            recovered, end_recovery, end_return = times
            if end_return > return_deadline + EPS:
                continue
            if any(t > deadlines.get(s, math.inf) + EPS for s, t in recovered.items()):
                continue
            found[route] = end_return if inst.end_mode == "return" else end_recovery
    return found


def solve_exact(inst, *, deadlines=None, return_deadlines=None, forbidden_assignments=(), allow_unserved=True):
    """全部試して、{回復数: その数での最短の終了時刻} を返す（実行できる計画がある回復数だけ）.

    予備は 1 台 0〜1 個・全体 spare_total 個。積んだ車は flights_per_spare 回多く飛べる。
    """
    deadlines = deadlines or {}
    return_deadlines = return_deadlines or {}
    forbidden = set(forbidden_assignments)
    fleet = inst.cfg.fleet
    n_vehicles = len(inst.vehicles)
    targets = list(inst.targets)

    @lru_cache(maxsize=None)
    def best_end(vehicle, sensors, with_spare):
        limit = fleet.flights_builtin + (fleet.flights_per_spare if with_spare else 0)
        routes = vehicle_routes(inst, vehicle, sensors, limit, deadlines=deadlines,
                                return_deadline=return_deadlines.get(vehicle, math.inf))
        return min(routes.values(), default=math.inf)

    spare_sets = [set(c) for k in range(min(max(fleet.spare_total, 0), n_vehicles) + 1)
                  for c in itertools.combinations(range(n_vehicles), k)]
    best = {}
    options = [[None] + list(range(n_vehicles)) if allow_unserved else list(range(n_vehicles)) for _ in targets]
    for owners in itertools.product(*options):
        if any((s, o) in forbidden for s, o in zip(targets, owners) if o is not None):
            continue
        mine = {v: frozenset(s for s, o in zip(targets, owners) if o == v) for v in range(n_vehicles)}
        count = sum(o is not None for o in owners)
        for spares in spare_sets:
            ends = [best_end(v, mine[v], v in spares) for v in range(n_vehicles)]
            if any(not math.isfinite(e) for e in ends):
                continue
            end = max([e for v, e in enumerate(ends) if mine[v]], default=0.0)
            if end < best.get(count, math.inf):
                best[count] = end
    return best


def lexicographic(best_by_count):
    """{回復数: 最短} から辞書式の最適 (最大回復数, その数での最短)。計画が 1 つも無ければ None."""
    if not best_by_count:
        return None
    count = max(best_by_count)
    return count, best_by_count[count]


def plan_value(inst, routes):
    """計画 {車: ルート} の (回復数, 終了時刻) を、この oracle の数え方で数える（終了時刻は end_mode の定義）."""
    recovered, end = set(), 0.0
    for vehicle, route in routes.items():
        times = timeline(inst, vehicle, list(route))
        assert times is not None, "走れない区間を含む計画"
        rec, end_recovery, end_return = times
        recovered |= set(rec)
        if route:
            end = max(end, end_return if inst.end_mode == "return" else end_recovery)
    return len(recovered), end

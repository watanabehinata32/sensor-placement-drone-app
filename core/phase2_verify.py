"""二段階目の計画を、DP や routing.route_times を使わずに検証する（v0.3 で追加）.

DP（phase2_dp.py）と時刻表（routing.py）は Instance.gap() という同じ式を共有している。
同じ式で作って同じ式で確かめても、式そのものの誤りは見つからない。そこでここでは、
走行時間の表・飛行の表・設定の値だけから、時刻を 1 つずつ数え直して決まりを確かめる。

時刻の数え方（README「二段階目で置いている仮定」と同じルールを、別の書き方で書いたもの）
  ・車は時刻 0 に拠点を出る。出発時のドローンは満充電
  ・離陸地点に着いたら準備（launch_setup_min）。2 回目からは、着陸から充電（charge_min）が終わるまでも待つ
    （充電は走行中・準備中も進む）→ 離陸 ＝ max(着いた時刻 ＋ 準備, 前の着陸 ＋ 充電)
  ・センサーの回復 ＝ 離陸 ＋ その飛行の「回復までの分」。着陸 ＝ 離陸 ＋ 飛行の分
  ・最後の着陸のあと拠点へ戻る
  ・最後の回復時刻は「全部の回復時刻の最大」で数える（最後の飛行の最後のセンサーとは決めつけない）
"""
import math

TOLERANCE = 1e-6   # 分。小数の誤差の余裕


def vehicle_timeline(inst, vehicle, route):
    """車 vehicle が飛行 route をこの順に行うときの時刻を、表から直接数える.

    戻り値: dict(launches, landings, recoveries={センサー: 時刻}, end_recovery, end_return, finite)
    """
    fleet = inst.cfg.fleet
    base_point = inst.point_of_base[inst.vehicles[vehicle].base_id]
    point = base_point
    clock = 0.0               # 今いる場所を出られる時刻（最初は出発 0、その後は着陸の時刻）
    landed = None
    launches, landings, recoveries = [], [], {}
    finite = True
    for flight_index in route:
        flight = inst.flights[flight_index]
        launch_point = inst.point_of_flight[flight_index]
        leg = float(inst.drive[point, launch_point])
        if not math.isfinite(leg):
            finite = False
        ready = clock + leg + fleet.launch_setup_min
        if landed is not None:
            ready = max(ready, landed + fleet.charge_min)
        launches.append(ready)
        for sensor, offset in zip(flight.sensors, flight.recover_off):
            recoveries.setdefault(sensor, []).append(ready + offset)
        landed = ready + flight.flight_min
        landings.append(landed)
        clock = landed
        point = launch_point
    back = float(inst.drive[point, base_point]) if route else 0.0
    if not math.isfinite(back):
        finite = False
    end_return = (clock + back) if route else 0.0
    all_recoveries = [t for times in recoveries.values() for t in times]
    return dict(launches=launches, landings=landings, recoveries=recoveries,
                end_recovery=max(all_recoveries, default=0.0), end_return=end_return, finite=finite)


def verify_plan(inst, routes, spares=frozenset(), *, deadlines=None, return_deadlines=None,
                forbidden_assignments=(), forbidden_transitions=None, allow_unserved=True):
    """計画（{車: 飛行の並び}, 予備を積む車）が決まりを全部守っているかを確かめる.

    戻り値: dict(violations=[文字列], recovered={センサー: 時刻}, makespan_recovery, makespan_return,
                 makespan（inst.end_mode の定義）, unserved=未回収数)
    violations が空なら、決まりは全部守られている。
    """
    deadlines = deadlines or {}
    return_deadlines = return_deadlines or {}
    forbidden_assignments = set(forbidden_assignments)
    forbidden_transitions = forbidden_transitions or {}
    fleet = inst.cfg.fleet
    drone = inst.cfg.drone
    violations = []
    spares = set(spares)
    spare_total = max(int(fleet.spare_total), 0)

    if len(spares) > spare_total:
        violations.append(f'予備バッテリーを {len(spares)} 台に積んでいる（全体で {spare_total} 個まで）')
    if any(not 0 <= v < len(inst.vehicles) for v in spares):
        violations.append('予備バッテリーを積む車の番号が不正')
    if any(not 0 <= v < len(inst.vehicles) for v in routes):
        violations.append('計画に不明な車がある')
        return dict(violations=violations, recovered={}, makespan_recovery=math.inf,
                    makespan_return=math.inf, makespan=math.inf, unserved=len(inst.targets))

    recovered = {}
    makespan_recovery = makespan_return = 0.0
    targets = set(inst.targets)
    for vehicle, route in sorted(routes.items()):
        route = list(route)
        name = inst.vehicles[vehicle].vehicle_id
        if any(not 0 <= f < len(inst.flights) for f in route):
            violations.append(f'{name}: 不明な飛行がある')
            continue
        limit = fleet.flights_builtin + (fleet.flights_per_spare if vehicle in spares else 0)
        if len(route) > limit:
            violations.append(f'{name}: 飛行 {len(route)} 回（バッテリーで {limit} 回まで）')
        banned = set(forbidden_transitions.get(vehicle, ()))
        if banned.intersection(zip(route, route[1:])):
            violations.append(f'{name}: 禁止された順番の飛行がある')
        for flight_index in route:
            flight = inst.flights[flight_index]
            if flight.flight_min > drone.max_flight_min + TOLERANCE:
                violations.append(f'{name}: 飛行 {flight.flight_id} が {drone.max_flight_min} 分を超える')
            offsets = list(flight.recover_off)
            if any(b < a - TOLERANCE for a, b in zip(offsets, offsets[1:])) or \
                    (offsets and offsets[-1] > flight.flight_min + TOLERANCE):
                violations.append(f'{name}: 飛行 {flight.flight_id} の回復時刻が着陸より後か、順に並んでいない')
        timeline = vehicle_timeline(inst, vehicle, route)
        if not timeline['finite']:
            violations.append(f'{name}: 走れない区間（通行止め・帰れない）を通る')
        if timeline['end_return'] > return_deadlines.get(vehicle, math.inf) + TOLERANCE:
            violations.append(f'{name}: 帰着 {timeline["end_return"]:.3f} 分が締切を過ぎる')
        for sensor, times in timeline['recoveries'].items():
            if sensor not in targets:
                violations.append(f'{name}: 回復対象でないセンサー {sensor} を回る')
            if len(times) > 1 or sensor in recovered:
                violations.append(f'{sensor}: 2 回以上回復している')
            if (sensor, vehicle) in forbidden_assignments:
                violations.append(f'{sensor}: 担当禁止の車 {name} が回復している')
            allowed = inst.allowed_bases
            if allowed is not None and inst.vehicles[vehicle].base_id not in allowed.get(sensor, ()):
                violations.append(f'{sensor}: 担当範囲外の拠点の車 {name} が回復している')
            if min(times) > deadlines.get(sensor, math.inf) + TOLERANCE:
                violations.append(f'{sensor}: 回復 {min(times):.3f} 分が締切を過ぎる')
            recovered.setdefault(sensor, min(times))
        if route:
            makespan_recovery = max(makespan_recovery, timeline['end_recovery'])
            makespan_return = max(makespan_return, timeline['end_return'])
    for vehicle, limit in return_deadlines.items():
        if not routes.get(vehicle) and 0.0 > limit + TOLERANCE:
            violations.append(f'{inst.vehicles[vehicle].vehicle_id}: 帰着の締切が負（出発しなくても守れない）')
    unserved = len(targets - set(recovered))
    if not allow_unserved and unserved:
        violations.append(f'全部の回復が必須なのに {unserved} 基が未回収')
    makespan = makespan_return if inst.end_mode == 'return' else makespan_recovery
    return dict(violations=violations, recovered=recovered, makespan_recovery=makespan_recovery,
                makespan_return=makespan_return, makespan=makespan, unserved=unserved)

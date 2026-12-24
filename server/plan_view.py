"""計算用プロセスから届いた計画を、地図・時刻表・アニメーション用の共通形式にし、独立検証器で確かめ直す.

どの解法の計画も、ここで同じ形（従来の画面が読む vehicles・recover_time・events など）にそろえる。
  - CVRP 型 … 車両ごとの離陸地点と時刻 → core.phase2_cvrp.verify_cvrp_routes（独立検証）→ routing.evaluate（時刻表）
  - 総数え上げ型・担当割当型 … 車両ごとの飛行 ID → core.phase2_verify.verify_plan（独立検証）→ routing.evaluate
検証は計算用プロセスでの検証とは別に、サーバー本体でもう一度行う（中断時に保持した計画も同じ）。
"""
import math

from core.phase2_verify import verify_plan
from core.routing import evaluate
from server import data


def _vehicle_name(vehicle):
    base_short = vehicle.base_name.split('（')[0]
    return f"{base_short} {vehicle.vehicle_id.split('-')[-1]}号車"


def build_view(inst, routes, spares, ev, network, conditions, violations, verified=None):
    """inst（routing.Instance）と routes {車の番号: [飛行の番号]} から画面用の dict を作る（従来の route_result と同じ形）."""
    legs = []
    for v, route in routes.items():
        if route:
            stops = [inst.vehicles[v].base_id] + [inst.flights[f].launch_id for f in route] + [inst.vehicles[v].base_id]
            legs += list(zip(stops[:-1], stops[1:]))
    paths = network.drive_paths(conditions['closed'], legs, conditions['bases']) if legs else {}
    fleet = inst.cfg.fleet
    vehicles = []
    for v, veh in enumerate(inst.vehicles):
        route = routes.get(v, [])
        stops = [veh.base_id] + [inst.flights[f].launch_id for f in route] + [veh.base_id]
        legs_xy = [[[round(x, 1), round(y, 1), round(sec, 1)] for x, y, sec in paths.get((a, b), [])]
                   for a, b in zip(stops[:-1], stops[1:])]
        line = [p[:2] for leg in legs_xy for p in leg]
        table = ev['vehicles'][v]
        flights = []
        for i, f in enumerate(route):
            flight = inst.flights[f]
            recover = [ev['recover_time'].get(s) for s in flight.sensors]
            flights.append(dict(order=i + 1, launch=[flight.x, flight.y], launch_id=flight.launch_id,
                                sensors=flight.sensors, recover_min=[None if t is None else round(t, 3) for t in recover]))
        has_spare = v in spares
        vehicles.append(dict(
            id=veh.vehicle_id, name=_vehicle_name(veh), base_id=veh.base_id, path=line if route else [],
            legs=legs_xy if route else [], flights=flights, events=table['events'],
            end_recovery=table['end_recovery'], end_return=table['end_return'],
            assigned=[s for f in route for s in inst.flights[f].sensors], spare=has_spare,
            flight_capacity=fleet.flights_builtin + (fleet.flights_per_spare if has_spare else 0),
        ))
    return dict(
        vehicles=vehicles, recover_time={s: round(t, 3) for s, t in ev['recover_time'].items()},
        targets=list(inst.targets), unreachable=list(inst.unreachable), missing=list(ev['missing']),
        violations=list(violations), makespan_recovery=ev['makespan_recovery'], makespan_return=ev['makespan_return'],
        makespan=ev['makespan'], feasible=ev['feasible'], hover_min=inst.cfg.drone.hover_min,
        spares=[inst.vehicles[v].vehicle_id for v in sorted(spares)],
        # 独立検証器の値（丸める前）。比較・記録にはこちらを使う
        verified=dict(recovered=len((verified or {}).get('recovered', ev['recover_time'])),
                      makespan_recovery=(verified or ev)['makespan_recovery'],
                      makespan_return=(verified or ev)['makespan_return']),
    )


def cvrp_view(conditions, compact):
    from core.phase2_cvrp import FixedOrderResult, ScheduledFlight, verification_instance
    from core.phase2_cvrp_deadline import verify_cvrp_routes

    problem = data.cvrp_problem(conditions)
    vehicle_by_id = {v.vehicle_id: v for v in problem.vehicles}
    routes = {}
    for vehicle in problem.vehicles:
        item = compact['vehicles'].get(vehicle.vehicle_id)
        if item is None:
            raise ValueError(f'計画に車両 {vehicle.vehicle_id} がありません')
        stops = []
        for sensor, launch_id, launch_min, recovery_min, landing_min in item['stops']:
            candidate = next((c for c in problem.candidates.get(sensor, ()) if c.launch_id == launch_id), None)
            if candidate is None:
                raise ValueError(f'{sensor} の離陸候補 {launch_id} が問題にありません')
            stops.append(ScheduledFlight(candidate, launch_min, recovery_min, landing_min))
        routes[vehicle.vehicle_id] = FixedOrderResult(item['base_id'], tuple(s.candidate.sensor_id for s in stops),
                                                      tuple(stops), item['last_recovery_min'], item['return_min'])
    spares = frozenset(vehicle_by_id[v].idx for v in compact['spares'])
    count = sum(len(r.stops) for r in routes.values())
    violations, verified = verify_cvrp_routes(problem, routes, spares, count)
    inst, by_index = verification_instance(problem, routes)
    ev = evaluate(inst, by_index, spares=spares)
    return build_view(inst, by_index, spares, ev, data.cvrp_network(conditions['fleet']), conditions, violations,
                      verified)


def instance_view(conditions, compact, extra_violations=()):
    _, inst = data.app_instance(conditions)
    index_of_flight = {f.flight_id: i for i, f in enumerate(inst.flights)}
    index_of_vehicle = {v.vehicle_id: i for i, v in enumerate(inst.vehicles)}
    routes = {index_of_vehicle[v]: [index_of_flight[f] for f in flights] for v, flights in compact['routes'].items()}
    spares = frozenset(index_of_vehicle[v] for v in compact['spares'])
    ev = evaluate(inst, routes, spares=spares)
    check = verify_plan(inst, routes, spares, allow_unserved=True)
    violations = list(dict.fromkeys(list(extra_violations) + check['violations']))
    return build_view(inst, routes, spares, ev, data.instance_network(conditions), conditions, violations, check)


def plan_view(conditions, compact, extra_violations=()):
    if compact is None:
        return None
    if compact['kind'] == 'cvrp':
        view = cvrp_view(conditions, compact)
        view['violations'] = list(dict.fromkeys(list(extra_violations) + view['violations']))
        return view
    return instance_view(conditions, compact, extra_violations)


def finite_or_none(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None

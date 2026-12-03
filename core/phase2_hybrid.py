"""二段階目のハイブリッド方式：車への担当割当（QUBO）＋ 1 台ごとの巡回順（動的計画法）。

流れ（目的は「①回復できる数を最大 → ②その数のまま、最後の回復時刻を最小」の順）
  段1 最大フロー（古典）… 回復できる最大の数 N* と担当を厳密に求め、DP で時刻表にして
                          初めの計画（上の端）にする（phase2_maxflow.py）
  段2 締切 D の二分探索 … 「N* 基を回復し、全部 D 分以内に終わる計画はあるか」を、
                          D を上の端と下の端の真ん中に置いて調べ、範囲を半分ずつ絞る
                          ・見つかった → 上の端 = その計画の終了時刻（もっと短い D を試す）
                          ・見つからない → 下の端 = D（もっと長い D を試す）
各 D の中では「割当 QUBO → 車ごとの DP」をくり返し、DP が「この担当は D に間に合わない」と
示した組（車, 担当の組）は次の QUBO で選べないようにする（カット）。

注意：アニーリングで見つからなかっただけでは「D では無理」と証明できない。
だから二分探索は「ヒューリスティック（経験的なやり方）」として使う（2026-11-20 ひなたさん決定・設計書第10節）。
下の端は 2 つに分けて持つ。
  ・証明済み下界 …… 計算で「これより早くは絶対に終わらない」と言える時刻。探索の失敗では上げない
  ・探索上の暫定下限 … 二分探索で使う下の端。D で見つからなければ D まで上げる（証明ではない）
答えは「制限時間内に見つけた、検証済みの最良の計画」。

最適性の証明状態（v0.3 で分けた。docs/phase2_hybrid_specification.md 第 10 節）
  ・回復数の最適性   … 検証済みの計画の回復数 ＝ 最大フローの上界 のときだけ「最大」と言える
  ・回復時刻の最適性 … 「回復数 N* の計画の中で」上の端 − 証明済み下界 が 0（厳密）か許容誤差以下か
  ・全体（辞書式）   … 上の 2 つが両方そろったときだけ。回復数が未証明なら、時刻の差が 0 でも全体は未証明
  厳密（差 0）と、許容誤差（例：1 分）以内は別の状態として返す。
"""

import math
import time

from .phase2_assignment import build_assignment_model, solve_assignment
from .phase2_dp import TIME_EPSILON, VehicleResult, solve_vehicle
from .phase2_bounds import drive_is_shortest_path_closed, shortest_path_closure, slot_flow_lower_bound
from .phase2_initial import bottleneck_assignment, iterated_local_search, local_search
from .phase2_maxflow import max_recovery
from .phase2_verify import vehicle_timeline, verify_plan
from .routing import evaluate, route_times

BOUND_TOLERANCE = 1e-6   # 分。上の端と下界がこの差以内なら「差 0（厳密）」とみなす（小数の誤差の分だけ）


def solve_hybrid(
    inst, client_factory, *, allow_unserved=True, deadlines=None, return_deadlines=None,
    forbidden_assignments=(), forbidden_transitions=None, max_iterations=12,
    max_states=50_000, time_limit_s=60, deadline_step_min=1.0, progress=None,
    use_dp_cache=True, improve_initial=True, use_slot_bound=True, use_pair_proxy=True,
    deadline_strategy='bisect', classical_only=False, use_pair_conflicts=True,
):
    """段1（最大回復数）と段2（締切 D の二分探索）で計画を探し、ルートと探索の記録を返す。

    max_iterations     … 1 つの D（段1は締切なし）で QUBO を解き直す最大の回数
    time_limit_s       … 全体の計算時間の上限（秒）
    deadline_step_min  … 上の端と下の端の差がこれ以下（分）になったら二分探索をやめる
    deadlines / return_deadlines … 画面や API で指定された締切（出発からの分）
    """
    started = time.monotonic()
    stop_at = started + time_limit_s
    deadlines = deadlines or {}
    return_deadlines = return_deadlines or {}
    forbidden_assignments = set(forbidden_assignments)
    forbidden_transitions = {
        vehicle: frozenset(transitions)
        for vehicle, transitions in (forbidden_transitions or {}).items()
    }

    # 各（センサー, 車）について「その車がどうやっても、これより早くは回復できない時刻」を調べる。
    # ・QUBO の目的（代理の費用）に使う
    # ・締切 D のときに「どうやっても D に間に合わない担当」を外すのに使う
    # ・証明済み下界と、最大フローの候補（行けるかどうか）に使う
    # v0.3：拠点から離陸地点までの走行は、表の値ではなく「最短経路の閉包」で数える。
    #   車は別の離陸地点を経由して進めるので、表が三角不等式を満たさないと（実データでも丸めで最大 0.018 分崩れる）
    #   表の値は「最も早い」にならず、下界や上界の証明が成り立たなくなるため。
    closure = shortest_path_closure(inst.drive)
    setup_min = inst.cfg.fleet.launch_setup_min
    eligible = {sensor: [] for sensor in inst.targets}
    earliest = {}
    capacities = {}          # 予備なしで担当できる数の上限 {車: 数}
    spare_capacity = {}      # 予備を積むと増える担当の数 {車: 数}
    spare_total = max(int(inst.cfg.fleet.spare_total), 0)   # 予備バッテリーの個数（全体）
    first_launch = {}        # v0.5：車ごとの「最初の離陸」の最短時刻（閉包で計算。下界用）
    sensors_per_flight = {}  # v0.5：車ごとの、使える飛行の最大基数（下界用）
    for vehicle in range(len(inst.vehicles)):
        max_sensors = 0
        base_point = inst.point_of_base[inst.vehicles[vehicle].base_id]
        for flight_index, flight in enumerate(inst.flights):
            if any((sensor, vehicle) in forbidden_assignments or sensor not in eligible for sensor in flight.sensors):
                continue
            max_sensors = max(max_sensors, len(flight.sensors))
            launch = closure[base_point, inst.point_of_flight[flight_index]] + setup_min
            first_launch[vehicle] = min(first_launch.get(vehicle, math.inf), launch)
            for sensor, offset in zip(flight.sensors, flight.recover_off):
                key = (sensor, vehicle)
                earliest[key] = min(earliest.get(key, math.inf), launch + offset)
        capacities[vehicle] = inst.max_flights() * max_sensors
        sensors_per_flight[vehicle] = max_sensors
        # 予備を積むと増える担当の数（1 飛行で max_sensors 基まで × 増える回数）
        spare_capacity[vehicle] = (inst.max_flights(has_spare=True) - inst.max_flights()) * max_sensors
        # 担当できる上限（予備を積める場合は予備込み）が 1 以上の車だけを候補にする
        #（v0.3：内蔵の回数が 0 でも、予備を積めば飛べる車を落とさない）
        most = capacities[vehicle] + (spare_capacity[vehicle] if spare_total > 0 else 0)
        for sensor in eligible:
            key = (sensor, vehicle)
            if key in earliest and most > 0:
                eligible[sensor].append(vehicle)
    # 走って行けない（inf）組は、費用だけ「いちばん遅い値 + 1」にしておく（QUBO の係数を有限にするため）
    finite_costs = [cost for cost in earliest.values() if math.isfinite(cost)]
    fallback_cost = max(finite_costs, default=0.0) + 1.0
    costs = {key: cost if math.isfinite(cost) else fallback_cost for key, cost in earliest.items()}

    n_targets = len(inst.targets)
    recover_offset_min = {}
    for flight in inst.flights:
        for sensor, offset in zip(flight.sensors, flight.recover_off):
            recover_offset_min[sensor] = min(recover_offset_min.get(sensor, math.inf), offset)
    bound_info = {}

    # v0.5：割当 QUBO の 2 次の代理費用。同じ車が s と t を担当すると、少なくとも
    #   充電 1 回分の間隔（最短の飛行 ＋ max(充電, 準備)）＋ 2 基の離陸地点の間の移動（閉包の最短）
    # だけ遅くなる、という目安。実データで実際の最後の回復時刻との順位相関が 0.45 → 0.89（良い解の近く）。
    pair_costs = None
    if use_pair_proxy:
        gap_min = min((f.flight_min for f in inst.flights), default=0.0) + max(inst.cfg.fleet.charge_min, setup_min)
        points_of = {}
        for index, flight in enumerate(inst.flights):
            for sensor in flight.sensors:
                points_of.setdefault(sensor, set()).add(inst.point_of_flight[index])
        pair_costs = {}
        sensor_list = sorted(eligible)
        for i, s_a in enumerate(sensor_list):
            for s_b in sensor_list[i + 1:]:
                travel = min((closure[p, q] for p in points_of.get(s_a, ()) for q in points_of.get(s_b, ())),
                             default=math.inf)
                if not math.isfinite(travel):
                    continue
                for vehicle in set(eligible[s_a]) & set(eligible[s_b]):
                    pair_costs[vehicle, s_a, s_b] = gap_min + travel

    # v0.5：同じ車が s と t を両方回るときの、2 基目（遅い方）の回復時刻の下界 pair_bound[(車, s, t)]（s < t）。
    #   t → s の順なら：拠点→t の離陸地点（閉包）＋ 準備 ＋ t の飛行 ＋ max(充電, t→s の離陸地点（閉包）＋ 準備) ＋ s の回復まで
    #   （間に別の飛行が挟まっても、間隔の合計は充電以上かつ走行＋準備以上なので、この値以上）
    #   s と t を 1 回で回る飛行があれば、その飛行の最後の回復も候補（両者の最小）
    # 締切 D がこの下界より前なら、その 2 基を同じ車に載せる計画は D では存在しない → QUBO の衝突にしてよい
    pair_bound = {}
    if use_pair_conflicts:
        import numpy as np
        charge = inst.cfg.fleet.charge_min
        flights_of = {}
        for index, flight in enumerate(inst.flights):
            for sensor, offset in zip(flight.sensors, flight.recover_off):
                flights_of.setdefault(sensor, []).append((index, offset))
        sensor_list = sorted(eligible)
        for vehicle in range(len(inst.vehicles)):
            base_point = inst.point_of_base[inst.vehicles[vehicle].base_id]
            mine = [s_ for s_ in sensor_list if vehicle in eligible[s_]]
            data = {}
            for s_ in mine:
                idx = [i for i, _ in flights_of.get(s_, ()) if not any(
                    (x, vehicle) in forbidden_assignments for x in inst.flights[i].sensors)]
                pts = np.array([inst.point_of_flight[i] for i in idx], dtype=int)
                data[s_] = (idx, pts, np.array([closure[base_point, q] for q in pts]) + setup_min,
                            np.array([inst.flights[i].flight_min for i in idx]),
                            np.array([dict(flights_of[s_])[i] for i in idx]))
            for i_a, s_a in enumerate(mine):
                for s_b in mine[i_a + 1:]:
                    best_pair = math.inf
                    for first, second in ((s_a, s_b), (s_b, s_a)):
                        idx_f, pts_f, launch_f, fly_f, _ = data[first]
                        idx_s, pts_s, _, _, off_s = data[second]
                        if not len(idx_f) or not len(idx_s):
                            continue
                        between = np.maximum(charge, closure[np.ix_(pts_f, pts_s)] + setup_min)
                        value = (launch_f + fly_f)[:, None] + between + off_s[None, :]
                        best_pair = min(best_pair, float(value.min()))
                    for i in set(data[s_a][0]) & set(data[s_b][0]):     # 2 基を 1 回で回る飛行
                        flight = inst.flights[i]
                        best_pair = min(best_pair, closure[base_point, inst.point_of_flight[i]] + setup_min
                                        + max(o for x, o in zip(flight.sensors, flight.recover_off) if x in (s_a, s_b)))
                    pair_bound[vehicle, s_a, s_b] = best_pair

    def lower_bound_for(count):
        """count 基以上を回復する計画の証明済み下界（v0.5：従来の下界と、回復の順番・充電を考えた下界の大きい方）."""
        simple = _proven_lower(_fastest_times(eligible, earliest), count)
        if not use_slot_bound or count <= 0:
            return simple
        slot = slot_flow_lower_bound(
            eligible, earliest, first_launch, sensors_per_flight, count=count,
            min_flight_min=min((f.flight_min for f in inst.flights), default=0.0),
            charge_min=inst.cfg.fleet.charge_min, setup_min=setup_min, recover_offset_min=recover_offset_min,
            flights_builtin=inst.max_flights(), flights_per_spare=inst.max_flights(True) - inst.max_flights(),
            spare_total=spare_total, deadlines=deadlines)
        bound_info.update(simple=round(simple, 4), slot=None if slot is None else round(slot, 4))
        return simple if slot is None else max(simple, slot)

    cuts = []            # (車, 担当の組, そのときの D)。D 以下の締切ならいつでも「無理」のまま使える
    stats = dict(iterations=0, states=0, variables=0, unresolved=0)

    # ---- 探索のログ（性能検証と、問題が起きたときの原因探し用。2026-11-20 ひなたさん依頼）----
    # 1 回の「割当 QUBO → 車ごとの DP」ごとに 1 行（dict）を iteration_log に足す。
    # 段1の最大フローも 1 行として残す。結果の steps.hybrid.iteration_log で取り出せる。
    iteration_log = []
    now_state = dict(proven_lower=None, search_lower=None, best_end=None)   # 外側（段1・段2）が書き換える
    totals = dict(anneal_calls=0, anneal_seconds=0.0, dp_calls=0, dp_seconds=0.0, dp_states=0, dp_transitions=0,
                  qubo_build_seconds=0.0, max_flow_seconds=0.0,
                  dp_cache_hits=0, dp_cache_misses=0, dp_cache_saved_seconds=0.0,
                  amplify_execution_seconds=0.0, amplify_queue_seconds=0.0)

    def elapsed():
        """探索を始めてからの秒数."""
        return round(time.monotonic() - started, 4)

    def direct_dp(vehicle, sensors, sensor_limits, return_limit, record, has_spare, vehicle_log):
        """solve_vehicle を呼び、かかった時間・状態数・遷移数を record と totals（と vehicle_log）に足す."""
        t0 = time.monotonic()
        result = solve_vehicle(
            inst, vehicle, sensors, deadlines=sensor_limits, return_deadline=return_limit,
            forbidden_transitions=forbidden_transitions.get(vehicle, ()), max_states=max_states, stop_at=stop_at,
            max_flights=inst.max_flights(has_spare=has_spare),
        )
        seconds = time.monotonic() - t0
        for key, value in (('dp_calls', 1), ('dp_seconds', seconds), ('dp_states', result.states),
                           ('dp_transitions', result.transitions)):
            record[key] = record.get(key, 0) + value
            totals[key] += value
            if vehicle_log is not None:
                vehicle_log[key] = vehicle_log.get(key, 0) + value
        stats['states'] += result.states
        return result, seconds

    # ---- DP キャッシュ（v0.4）--------------------------------------------------------------
    # キー：(車, 担当の組, 飛べる回数)。値：利用者の締切（回復・帰着）だけで解いた DP の結果と、その最短の終了時刻。
    # 締切 D を足した問題の答えは、ここから厳密に決まる（docs/phase2_hybrid_v0.4.md 3 節）：
    #   R* ＝ 利用者の締切だけでの最短ルート、E* ＝ その終了時刻（最後の回復／帰着）とすると
    #   ・E* ≤ D なら R* は D でも決まりを守り、しかも最短（D を足すと選べるルートが減るだけ）
    #   ・E* > D なら D では無理（D を守るルートは利用者の締切も守り、終了 ≤ D < E* となって矛盾）
    #   ・利用者の締切だけで無理なら、D でも無理
    # UNKNOWN（状態数・時間の上限で止まった）は保存しない。そのときは D 込みで直接 DP を解く（今までと同じ）。
    # 担当禁止・禁止された順番・候補の飛行は 1 回の solve_hybrid の中で変わらないので、キーに入れなくてよい。
    dp_cache = {}

    def run_dp(vehicle, sensors, d_value, record, has_spare=False, vehicle_log=None):
        """締切 d_value（inf なら無し）での、車 vehicle・担当 sensors の DP の答え（VehicleResult）."""
        sensors = tuple(sorted(sensors))
        user_limits = {s: deadlines[s] for s in sensors if s in deadlines}
        user_return = return_deadlines.get(vehicle)
        if use_dp_cache:
            key = (vehicle, sensors, inst.max_flights(has_spare=has_spare))
            entry = dp_cache.get(key)
            if entry is None:
                totals['dp_cache_misses'] += 1
                base, seconds = direct_dp(vehicle, sensors, user_limits, user_return, record, has_spare, vehicle_log)
                if base.status != 'UNKNOWN':
                    end = None
                    if base.status == 'FEASIBLE':
                        timeline = vehicle_timeline(inst, vehicle, base.route)
                        end = timeline['end_return'] if inst.end_mode == 'return' else timeline['end_recovery']
                    entry = dp_cache[key] = (base, end, seconds)
            else:
                totals['dp_cache_hits'] += 1
                totals['dp_cache_saved_seconds'] += entry[2]
                if vehicle_log is not None:
                    for name in ('dp_calls', 'dp_seconds', 'dp_states', 'dp_transitions'):
                        vehicle_log.setdefault(name, 0)
                    vehicle_log['cache_hits'] = vehicle_log.get('cache_hits', 0) + 1
                record['cache_hits'] = record.get('cache_hits', 0) + 1
            if entry is not None:
                base, end, _ = entry
                if base.status == 'PROVEN_INFEASIBLE':
                    return VehicleResult('PROVEN_INFEASIBLE')
                if end <= d_value + TIME_EPSILON:
                    return VehicleResult('FEASIBLE', base.route)
                return VehicleResult('PROVEN_INFEASIBLE')
        # キャッシュを使わない／利用者の締切だけの DP が上限で止まった → D 込みで直接解く
        sensor_limits, return_limit = dict(user_limits), user_return
        if math.isfinite(d_value):
            if inst.end_mode == 'return':
                return_limit = min(math.inf if user_return is None else user_return, d_value)
            else:
                sensor_limits = {s: min(user_limits.get(s, math.inf), d_value) for s in sensors}
        return direct_dp(vehicle, sensors, sensor_limits, return_limit, record, has_spare, vehicle_log)[0]

    def schedule(assignment, d_value, record):
        """担当 {車: センサーの集合} を、車ごとの DP で時刻表にする（予備バッテリーの配分も決める）.

        予備：担当が予備なしの上限を超える車に積む（予備は回数だけを増やすので、それ以外の車に積んでも意味がない）。
        DP が「無理」と言ったら、理由を 2 つに分ける：
          ・容量（バッテリー）不足 … 予備を積めば回れる。カットは作らない（容量の制約で扱う）
          ・時間・道路の理由     … 予備を積んでも（飛べる回数を最大にしても）回れない。これだけをカットにする
        戻り値: (routes {車: 飛行の並び} か None, spares 予備を積む車の集合, new_cuts [(車, 組)], vehicle_logs, 失敗の理由)
        """
        spares = set(v for v, sensors in assignment.items() if len(sensors) > capacities.get(v, len(sensors)))
        routes, new_cuts, vehicle_logs, failure = {}, [], [], None
        for vehicle, sensors in sorted(assignment.items()):
            sensors = tuple(sorted(sensors))
            vlog = dict(vehicle=inst.vehicles[vehicle].vehicle_id, assigned=len(sensors), spare=vehicle in spares)
            vehicle_logs.append(vlog)
            result = run_dp(vehicle, sensors, d_value, record, has_spare=vehicle in spares, vehicle_log=vlog)
            if result.status == 'PROVEN_INFEASIBLE' and vehicle not in spares and spare_total > 0:
                # 予備なしでは無理。予備を積めば（飛べる回数を最大にすれば）回れるかを調べて、理由を分ける
                retry = run_dp(vehicle, sensors, d_value, record, has_spare=True, vehicle_log=vlog)
                if retry.status == 'FEASIBLE':
                    if len(spares) < spare_total:     # 予備が余っていれば積む
                        spares.add(vehicle)
                        vlog['spare'] = True
                        result = retry
                    else:
                        vlog['status'] = 'CAPACITY'
                        failure = failure or '予備バッテリーが足りない（容量不足。カットは作らない）'
                        continue
                else:
                    result = retry
            vlog['status'] = result.status
            if result.status == 'PROVEN_INFEASIBLE':
                # 飛べる回数を最大にしても無理 ＝ 時間・道路の理由 → この D ではカットにしてよい
                new_cuts.append((vehicle, frozenset(sensors)))
                failure = failure or 'DP で間に合わない車がある'
            elif result.status == 'UNKNOWN':
                stats['unresolved'] += 1
                failure = failure or 'DP が時間・状態数の上限で止まった'
            else:
                routes[vehicle] = result.route
        for vlog in vehicle_logs:
            for key in ('dp_seconds',):
                if key in vlog:
                    vlog[key] = round(vlog[key], 6)
        return (None if failure else routes), frozenset(spares), new_cuts, vehicle_logs, failure

    def search(deadline, unserved_count, label, stop_when_found, max_unserved=None):
        """締切 deadline（None なら締切なし）で、割当 QUBO → 車ごとの DP をくり返す。

        戻り値: (いちばん良い計画 dict(routes, spares) か None, その評価 (未回収数, 終了時刻) か None, 止まった理由)
        """
        d_value = math.inf if deadline is None else deadline
        # センサーごとの回復の締切 = 指定された締切 と D の早いほう（「最後の回復」で測るとき）
        sensor_limits = dict(deadlines)
        vehicle_limits = dict(return_deadlines)
        if deadline is not None:
            if inst.end_mode == 'return':
                for vehicle in range(len(inst.vehicles)):
                    vehicle_limits[vehicle] = min(vehicle_limits.get(vehicle, math.inf), deadline)
            else:
                for sensor in inst.targets:
                    sensor_limits[sensor] = min(sensor_limits.get(sensor, math.inf), deadline)
        # D に絶対間に合わない担当（最短でも D を過ぎる組）は、はじめから候補に入れない。
        # 走行時間が inf の組は判断できないので外さない（DP に任せる）
        usable = {
            sensor: [v for v in vehicles
                     if deadline is None or not math.isfinite(earliest[sensor, v])
                     or earliest[sensor, v] <= deadline + TIME_EPSILON]
            for sensor, vehicles in eligible.items()
        }

        best_routes, best_score = None, None
        seen = set()
        for _ in range(max_iterations):
            if time.monotonic() >= stop_at:
                return best_routes, best_score, 'TIME_LIMIT'
            # この D で使ってよいカット = 同じか、より長い D で「無理」と分かった組
            active_cuts = sorted(
                {(v, sensors) for v, sensors, at in cuts if at >= d_value},
                key=lambda cut: (cut[0], tuple(sorted(cut[1]))),
            )
            t_build = time.monotonic()
            problem = build_assignment_model(
                usable, costs, allow_unserved=allow_unserved, cuts=active_cuts,
                capacities=capacities, unserved_count=unserved_count, max_unserved=max_unserved,
                spare_capacity=spare_capacity, spare_total=spare_total, pair_costs=pair_costs,
                conflicts=[key for key, value in pair_bound.items() if value > d_value + TIME_EPSILON],
            )
            build_seconds = time.monotonic() - t_build
            totals['qubo_build_seconds'] += build_seconds
            stats['variables'] = len(problem.pairs)
            if problem.statically_infeasible:
                return best_routes, best_score, 'NO_ASSIGNMENT_IN_MODEL'
            remaining = stop_at - time.monotonic()
            if remaining <= 0:
                return best_routes, best_score, 'TIME_LIMIT'
            stats['iterations'] += 1
            if progress:
                progress(f'{label}：割当 QUBO と車両別 DP（通算 {stats["iterations"]} 回目）')
            record = dict(
                iteration=stats['iterations'], stage=label,
                deadline=None if deadline is None else round(deadline, 4),
                lower_bound_proven=now_state['proven_lower'], lower_bound_search=now_state['search_lower'],
                cuts_total=len({(v, c) for v, c, _ in cuts}), cuts_active=len(active_cuts),
                qubo=problem.size(), qubo_build_seconds=round(build_seconds, 6),
                candidates=[], dp_calls=0, dp_seconds=0.0, dp_states=0, dp_transitions=0,
                cache_hits=0,      # v0.4：この反復で DP キャッシュが当たった数（下で dp_cache_hits を写す）
            )
            iteration_log.append(record)
            t0 = time.monotonic()
            totals['anneal_calls'] += 1
            try:
                assignments = solve_assignment(problem, client_factory(stats['iterations'], remaining))
            except RuntimeError as error:
                record.update(anneal_seconds=round(time.monotonic() - t0, 4), anneal_error=str(error),
                              elapsed_seconds=elapsed())
                totals['anneal_seconds'] += time.monotonic() - t0
                return best_routes, best_score, 'ANNEALER_ERROR'
            anneal_seconds = time.monotonic() - t0
            totals['anneal_seconds'] += anneal_seconds
            report = problem.last_report or {}
            record.update(
                anneal_seconds=round(anneal_seconds, 4), anneal_calls_total=totals['anneal_calls'],
                solutions_returned=report.get('solutions'), solutions_valid=report.get('valid'),
                violations=dict(report.get('violations', {})),   # 決まりを破った解の、破った内容ごとの数
                # v0.4：Amplify が返す時間（取れないものは None。推測はしない）
                amplify_execution_seconds=report.get('execution_seconds'),
                amplify_queue_seconds=report.get('queue_seconds'),
                amplify_response_seconds=report.get('response_seconds'),
            )
            for key in ('execution_seconds', 'queue_seconds'):
                if report.get(key) is not None:
                    totals['amplify_' + key] += report[key]

            new_cut = False
            for assignment in assignments:
                if time.monotonic() >= stop_at:
                    break
                key = tuple((v, tuple(sorted(sensors))) for v, sensors in sorted(assignment.items()))
                if key in seen:
                    record['candidates'].append(dict(status='前と同じ担当', end=None))
                    continue
                seen.add(key)

                # 車ごとに、決まった担当を回るいちばん早い順番を DP で求める（予備の配分もここで決まる）
                routes, spares, new_cuts, vehicle_logs, failure = schedule(assignment, d_value, record)
                for vehicle, sensors in new_cuts:
                    # この車にこの担当の組は、この D では（予備を積んでも）無理 → 次の QUBO で選べないようにする
                    cuts.append((vehicle, sensors, d_value))
                    new_cut = True
                if routes is None:
                    record['candidates'].append(dict(status=failure, end=None, vehicles=vehicle_logs))
                    continue

                score = _validate_routes(
                    inst, routes, assignment, sensor_limits, vehicle_limits,
                    forbidden_assignments, forbidden_transitions, allow_unserved, spares,
                )
                if score is None:
                    record['candidates'].append(dict(status='独立検証で不合格', end=None, vehicles=vehicle_logs))
                    continue
                record['candidates'].append(dict(status='検証済み', end=round(score[1], 4), unserved=score[0],
                                                 vehicles=vehicle_logs))
                if best_score is None or score < best_score:
                    best_routes, best_score = dict(routes=routes, spares=spares), score

            # この反復が終わった時点の「最良の最後の回復時刻」と経過時間
            if best_score is not None and (now_state['best_end'] is None or best_score[1] < now_state['best_end']) \
                    and deadline is not None:
                now_state['best_end'] = round(best_score[1], 4)
            record.update(best_end=now_state['best_end'], elapsed_seconds=elapsed())
            if best_routes is not None and stop_when_found:
                return best_routes, best_score, 'FOUND'
            if not new_cut:
                # QUBO の中身が前と同じになるので、解き直しても同じ答えになりやすい → ここでやめる
                return best_routes, best_score, 'NO_NEW_CUT'
        return best_routes, best_score, 'ITERATION_LIMIT'

    # ---- 段1：締切なしで、回復できる最大の数を求める --------------------------------
    # 何も回らない計画（全部未回収）は、未回収を許すときだけ「計画あり」とみなす
    empty_ok = (allow_unserved or not inst.targets) and all(d >= 0 for d in return_deadlines.values())
    best = dict(routes={}, spares=frozenset()) if empty_ok else None
    best_score = (n_targets, 0.0)
    stop_reason = 'NO_TARGETS'
    history = []
    max_recovered = 0
    max_recovered_by_flow = None   # 最大フローで出した N*
    max_recovered_proven = False   # N* が「本当に最大」と言えるか
    initial_info = None            # v0.4：初めの計画の改善の記録
    if inst.targets:
        # 段1-a：最大フローで N* と担当を求める（古典の厳密な計算）
        if progress:
            progress('段1（最大フローで回復できる最大の数を計算）')
        single_sensor_flights = all(len(flight.sensors) == 1 for flight in inst.flights)
        flow_eligible = {
            sensor: [v for v in vehicles
                     if math.isfinite(earliest[sensor, v])
                     and earliest[sensor, v] <= deadlines.get(sensor, math.inf) + TIME_EPSILON]
            for sensor, vehicles in eligible.items()
        }
        # 1 回の飛行で 1 基なら「担当できる数 ＝ 飛べる回数」。そうでなければ capacities（大きめの上限）を使う
        base_capacity = {v: (inst.max_flights() if single_sensor_flights else capacities[v])
                         for v in range(len(inst.vehicles))}
        # 予備バッテリーの配分も含めて最大を求める（予備を積む車の選び方を全部試す。phase2_maxflow.py）。
        # 1 飛行 1 基でないときの「増える数」は車ごとに違いうるので、いちばん大きい値を使う（上限としては正しい）
        t_flow = time.monotonic()
        flow = max_recovery(flow_eligible, base_capacity, spare_total=spare_total,
                            capacity_per_spare=(inst.max_flights(has_spare=True) - inst.max_flights()
                                                if single_sensor_flights else max(spare_capacity.values(), default=0)),
                            vehicle_group={v: veh.base_id for v, veh in enumerate(inst.vehicles)})
        totals['max_flow_seconds'] += time.monotonic() - t_flow
        max_recovered_by_flow = flow['count']
        # 段1-b：最大フローの担当を DP で時刻表にする（初めの実行可能な計画と、上の端）
        # 段1で決めた予備の配分は「初めの計画」にだけ使う。段2では固定せず、アニーリングが担当と一緒に決め直す
        flow_record = dict(iteration=0, stage='段1 最大フロー', deadline=None, max_recovered_by_flow=flow['count'],
                           spare_allocations_tried=flow['allocations_tried'], spares_by_flow=sorted(
                               inst.vehicles[v].vehicle_id for v in flow['spares']), candidates=[],
                           dp_calls=0, dp_seconds=0.0, dp_states=0, dp_transitions=0, cache_hits=0)
        iteration_log.append(flow_record)
        routes, spares, _, vehicle_logs, failure = schedule(flow['assignment'], math.inf, flow_record)
        score = None
        if routes is not None:
            score = _validate_routes(inst, routes, flow['assignment'], deadlines, return_deadlines,
                                     forbidden_assignments, forbidden_transitions, allow_unserved, spares)
        flow_record['candidates'].append(
            dict(status='検証済み', end=round(score[1], 4), unserved=score[0], vehicles=vehicle_logs)
            if score is not None
            else dict(status=f'最大フローの担当を時刻表にできない（{failure or "独立検証で不合格"}）', end=None,
                      vehicles=vehicle_logs))
        # 段1-c（v0.4）：回復数を変えずに、古典の計算で初めの計画の終了時刻を縮める（core/phase2_initial.py）
        if improve_initial and flow['count'] > 0:
            t_init = time.monotonic()
            per_spare = (inst.max_flights(has_spare=True) - inst.max_flights()
                         if single_sensor_flights else max(spare_capacity.values(), default=0))
            slots = {v: base_capacity[v] + (per_spare if v in flow['spares'] else 0) for v in base_capacity}
            min_flight = min((f.flight_min for f in inst.flights), default=0.0)
            step = {v: min_flight + max(inst.cfg.fleet.charge_min, setup_min) for v in base_capacity}

            def evaluate_assignment(assignment):
                """担当を車両別 DP で数え、((最後の終了, 合計), {車: 終了}) を返す。予備が足りない・無理なら None."""
                ends, need_spare = {}, 0
                for vehicle, sensors in assignment.items():
                    result = run_dp(vehicle, sensors, math.inf, flow_record)
                    if result.status != 'FEASIBLE' and spare_total > 0:
                        result = run_dp(vehicle, sensors, math.inf, flow_record, has_spare=True)
                        need_spare += 1
                    if result.status != 'FEASIBLE' or need_spare > spare_total:
                        return None
                    timeline = vehicle_timeline(inst, vehicle, result.route)
                    ends[vehicle] = timeline['end_return'] if inst.end_mode == 'return' else timeline['end_recovery']
                return (max(ends.values(), default=0.0), sum(ends.values())), ends

            start_assignment = bottleneck_assignment(flow_eligible, earliest, slots, step, flow['count'])
            candidates = [a for a in (start_assignment, flow['assignment']) if a]
            initial_info = dict(flow_makespan=None if score is None else round(score[1], 4))
            best_candidate = None
            for label, assignment in zip(('bottleneck', 'max_flow'), candidates):
                if best_candidate is not None:
                    break      # ボトルネック割当から良い計画ができたら、偏った最大フローの担当からは探さない（DP が重い）
                improved, value, evaluations, moves = local_search(
                    assignment, flow_eligible, evaluate_assignment,
                    deadline_at=min(stop_at, time.monotonic() + max(1.0, 0.1 * time_limit_s)))
                initial_info[label] = dict(evaluations=evaluations, moves=moves,
                                           makespan=None if value is None else round(value[0], 4))
                if value is not None and (best_candidate is None or value < best_candidate[1]):
                    best_candidate = (improved, value)
            if classical_only and best_candidate is not None:
                # 比較用：アニーリングの代わりに、残りの時間をすべて古典の反復局所探索に使う
                improved, value, rounds = iterated_local_search(
                    best_candidate[0], best_candidate[1][0], flow_eligible,
                    evaluate_assignment, deadline_at=stop_at)
                initial_info['classical_only_rounds'] = rounds
                best_candidate = (improved, (value, 0.0))
            if best_candidate is not None:
                assignment = best_candidate[0]
                new_routes, new_spares, _, new_logs, new_failure = schedule(assignment, math.inf, flow_record)
                new_score = None if new_routes is None else _validate_routes(
                    inst, new_routes, assignment, deadlines, return_deadlines, forbidden_assignments,
                    forbidden_transitions, allow_unserved, new_spares)
                if new_score is not None and (score is None or new_score < score):
                    routes, spares, score = new_routes, new_spares, new_score
                    flow_record['candidates'].append(dict(status='検証済み', source='初めの計画の古典改善',
                                                          end=round(score[1], 4), unserved=score[0], vehicles=new_logs))
            initial_info.update(final_makespan=None if score is None else round(score[1], 4),
                                seconds=round(time.monotonic() - t_init, 4))
            flow_record['initial_improvement'] = initial_info
        if score is not None:
            best, best_score = dict(routes=routes, spares=spares), score
            stop_reason = 'MAX_FLOW'
            now_state['best_end'] = round(score[1], 4)
            flow_record.update(best_end=now_state['best_end'], elapsed_seconds=elapsed())
        else:
            flow_record.update(best_end=None, elapsed_seconds=elapsed())
            # 最大フローの担当が時刻表にできなかった（締切の指定などで前提が崩れた）とき：
            # アニーリングで「N* 基を回復する担当」を探し、それも無理なら回復数を決めずに探す
            unserved = n_targets - max_recovered_by_flow
            if classical_only:          # 比較用の古典のみ方式ではアニーリングを使わない
                routes, score, stop_reason = None, None, 'CLASSICAL_ONLY'
            else:
                routes, score, stop_reason = search(None, unserved if allow_unserved else None,
                                                    '段1（N* 基を回復する担当を探す）', stop_when_found=True)
            if routes is None and not classical_only:
                routes, score, stop_reason = search(None, None, '段1（回復数を最大に）', stop_when_found=False)
            if routes is not None and score < best_score:
                best, best_score = routes, score
            if stop_reason == 'ANNEALER_ERROR' and best is None:
                raise RuntimeError('割当 QUBO を解けませんでした')
        max_recovered = n_targets - best_score[0]

    # N* が証明済みか（段2で「回復数をちょうど N*」に固定してよいか）を、ここで判断しておく
    # v0.3：最大フローの候補は「最短経路の閉包」で判定しているので、表が三角不等式を満たさなくても上界になる
    #（以前は三角不等式を条件にしていたため、丸め誤差のある実データでは一度も上界として使えなかった）
    flow_is_upper_bound = max_recovered_by_flow is not None
    n_star_proven = best is not None and (
        max_recovered == n_targets or (flow_is_upper_bound and max_recovered == max_recovered_by_flow))

    # N* が未証明なら、段2に入る前に「もっと多く回復できる担当」を、時間の締切なしで探しておく
    #（見つかれば N* を 1 つずつ上げる。アニーリングで見つからなくても「無理」とは言わない）
    while best is not None and not n_star_proven and not classical_only and allow_unserved and max_recovered < n_targets \
            and stop_reason not in ('TIME_LIMIT', 'ANNEALER_ERROR'):
        plan, score, why = search(None, None, f'段1（{max_recovered + 1} 基以上を回復できるか）',
                                  stop_when_found=True, max_unserved=n_targets - max_recovered - 1)
        if plan is None or score[0] >= best_score[0]:
            if why in ('TIME_LIMIT', 'ANNEALER_ERROR'):
                stop_reason = why
            break
        best, best_score = plan, score
        max_recovered = n_targets - score[0]
        n_star_proven = max_recovered == n_targets or (flow_is_upper_bound and max_recovered == max_recovered_by_flow)

    # ---- 段2：回復数 N* のまま、締切 D を二分探索して最後の時刻を縮める ------------------
    # N* が未証明なら、回復数は「N* 以上」にして、もっと多く回復できる答えも残す（見つかったら N* を上げる）
    upper = None
    proven_lower = None      # 証明済み下界（計算で言える「これより早くは無理」）
    search_lower = None      # 探索上の暫定下限（二分探索の下の端。証明ではない）
    if classical_only and best is not None:
        stop_reason = 'CLASSICAL_ONLY'      # 比較用：段2（アニーリング）は行わない
    if best is not None and max_recovered > 0 and stop_reason not in ('TIME_LIMIT', 'ANNEALER_ERROR', 'CLASSICAL_ONLY'):
        upper = best_score[1]
        # 下の端：N* 基を回復するなら、どれか 1 基は「各センサーの最短回復時刻」の N* 番目以降になる
        fastest = _fastest_times(eligible, earliest)
        # これは「証明済み下界」：どの計画でもこの時刻より前には N* 基目が回復できない
        # v0.3：上の端で切り詰めない（min(…, upper) にすると、下界の誤りが「差 0 ＝ 証明済み」に化けて見えなくなる）。
        # 下界が上の端を超えたら、それは計算の誤りなので bound_errors に記録し、証明には使わない
        proven_lower = lower_bound_for(max_recovered)
        search_lower = min(proven_lower, upper)   # 二分探索はここから始める
        now_state.update(proven_lower=round(proven_lower, 4), search_lower=round(search_lower, 4),
                         best_end=round(upper, 4))
        def fix_or_cap():
            """段2の QUBO に渡す「未回収の数」の決まり：(ちょうどの数, 上限)."""
            if not allow_unserved:
                return None, None
            if n_star_proven:
                return n_targets - max_recovered, None          # 証明済み：ちょうど N* 基
            return None, n_targets - max_recovered              # 未証明：N* 基以上（未回収はこの数以下）

        # v0.5：締切の決め方 'bisect'（中点）／'descend'（上の端から 2 割だけ下げる）。
        # 暫定下限は証明ではないので、差が詰まっても時間が残り、証明済み下界との差があれば
        # 暫定下限を証明済み下界に戻して探し直す（アニーリングは毎回結果が変わり、カットは残る）。
        ratio = 0.2 if deadline_strategy == 'descend' else 0.5
        researches = 0
        while True:
            if upper - search_lower <= deadline_step_min:
                if (upper - proven_lower > deadline_step_min and researches < 3
                        and stop_at - time.monotonic() > 0 and search_lower > proven_lower):
                    researches += 1
                    history.append(dict(deadline=None, found=False, reason='RESEARCH',
                                        search_lower_reset_to=round(proven_lower, 2)))
                    search_lower = proven_lower
                    now_state['search_lower'] = round(search_lower, 4)
                    continue
                stop_reason = 'DEADLINE_CONVERGED'
                break
            deadline = upper - ratio * (upper - search_lower)
            exact_unserved, cap_unserved = fix_or_cap()
            routes, score, why = search(
                deadline, exact_unserved, f'段2（締切 D = {deadline:.1f} 分）', stop_when_found=True,
                max_unserved=cap_unserved,
            )
            if routes is not None and score[0] < best_score[0]:
                # N* より多く回復できる計画が見つかった（N* が未証明だったとき）→ N* を上げて探し直す
                best, best_score = routes, score
                max_recovered = n_targets - score[0]
                upper = score[1]
                proven_lower = lower_bound_for(max_recovered)
                search_lower = min(proven_lower, upper)
                now_state.update(proven_lower=round(proven_lower, 4), search_lower=round(search_lower, 4),
                                 best_end=round(upper, 4))
                history.append(dict(deadline=round(deadline, 2), found=True, end=round(score[1], 2),
                                    more_recovered=max_recovered))
                continue
            if routes is not None and score[0] == best_score[0]:
                best, best_score = routes, score
                upper = score[1]   # 見つかった：実際の終了時刻まで上の端を下げる
                now_state['best_end'] = round(upper, 4)
                history.append(dict(deadline=round(deadline, 2), found=True, end=round(score[1], 2)))
                continue
            history.append(dict(deadline=round(deadline, 2), found=False, reason=why))
            if why in ('TIME_LIMIT', 'ANNEALER_ERROR'):
                stop_reason = why
                break
            # 見つからない：暫定の下限だけ D に上げて、もっと長い D を試す。
            # 「D では無理」と証明できたわけではないので、証明済み下界（proven_lower）は上げない
            search_lower = deadline
            now_state['search_lower'] = round(search_lower, 4)

    # 段2に入らずに止まった（時間切れなど）ときも、検証済みの計画があれば上の端と証明済み下界は出せる
    if best is not None and max_recovered > 0 and upper is None:
        upper = best_score[1]
        proven_lower = lower_bound_for(max_recovered)
        search_lower = None

    # 計画が無いとき、「探索で見つからなかった」のか「数学的に無理と証明できた」のかを分ける（v0.3）
    #   証明できるのは：全部の回復が必須なのに最大フローの上界が対象数に届かない／帰着の締切が負
    #   それ以外（アニーリングで見つからない・DP が上限で止まった・時間切れ）は NOT_FOUND（無理とは言わない）
    if best is not None:
        no_solution_reason = None
    elif (not allow_unserved and max_recovered_by_flow is not None and max_recovered_by_flow < n_targets) \
            or any(limit < 0 for limit in return_deadlines.values()):
        no_solution_reason = 'PROVEN_INFEASIBLE'
    else:
        no_solution_reason = 'NOT_FOUND'

    # ---- 最適性の証明状態（v0.3 で 3 つに分けた）--------------------------------------------
    # 下界・上界の食い違い（起きたら計算の誤り。証明には使わず、記録だけ残す）
    bound_errors = []
    if max_recovered_by_flow is not None and max_recovered > max_recovered_by_flow:
        bound_errors.append(f'回復数 {max_recovered} が最大フローの上界 {max_recovered_by_flow} を超えた')
    if upper is not None and proven_lower is not None and proven_lower > upper + BOUND_TOLERANCE:
        bound_errors.append(f'証明済み下界 {proven_lower:.6f} が見つけた計画 {upper:.6f} を超えた')

    # ① 回復数の最適性
    #   最大フローは「行けるなら担当できる（行けるかは最短経路の閉包で判定）」「担当できる数は飛べる回数 ×
    #   1 飛行の最大基数」という、本当よりゆるい条件で解いているので、その数は最大回復数の上界になる。
    #   検証済みの計画がその上界と同じ数を回復できていれば、それが最大だと言える。
    #   （帰着できない・離陸地点間を走れない・締切に間に合わない、などで上界まで届かなければ未証明）
    max_recovered_proven = best is not None and not bound_errors and (
        max_recovered == n_targets or (flow_is_upper_bound and max_recovered == max_recovered_by_flow))

    # ② 回復数を N*（＝見つけた計画の回復数）に固めたときの、回復時刻の最適性
    #   証明済み下界は「N* 基以上を回復する、どの計画の終了時刻よりも小さいか等しい」値。
    #   差が 0（小数の誤差以内）なら厳密、許容誤差（deadline_step_min）以内なら「許容誤差内」。
    gap = None
    if best is None:
        time_optimality = 'NO_SOLUTION'
    elif max_recovered == 0:
        time_optimality = 'PROVEN_EXACT'      # 何も回復しない計画の終了時刻は 0
        gap = 0.0
    elif upper is not None and proven_lower is not None and not bound_errors:
        gap = max(upper - proven_lower, 0.0)
        if gap <= BOUND_TOLERANCE:
            time_optimality = 'PROVEN_EXACT'
        elif gap <= deadline_step_min:
            time_optimality = 'PROVEN_WITHIN_TOLERANCE'
        else:
            time_optimality = 'NOT_PROVEN'
    else:
        time_optimality = 'NOT_PROVEN'

    # ③ 全体（辞書式）の最適性：①と②の両方がそろったときだけ。
    #   v0.2 では②だけで PROVEN にしていたため、回復数が未証明でも PROVEN と出ることがあった（v0.3 で修正）
    if best is None:
        optimality = 'NO_SOLUTION'
    elif max_recovered_proven and time_optimality == 'PROVEN_EXACT':
        optimality = 'PROVEN'
    elif max_recovered_proven and time_optimality == 'PROVEN_WITHIN_TOLERANCE':
        optimality = 'PROVEN_WITHIN_TOLERANCE'
    else:
        optimality = 'NOT_PROVEN'

    routes = best['routes'] if best is not None else {}
    spares = best['spares'] if best is not None else frozenset()
    ev = evaluate(inst, routes, spares=spares)
    # 採用した計画を、DP とは別の数え方（phase2_verify.py）で最後にもう一度確かめる
    final_check = verify_plan(
        inst, routes, spares, deadlines=deadlines, return_deadlines=return_deadlines,
        forbidden_assignments=forbidden_assignments, forbidden_transitions=forbidden_transitions,
        allow_unserved=allow_unserved,
    ) if best is not None else dict(violations=[])
    return dict(
        inst=inst, routes=routes, eval=ev, missing=ev['missing'], violations=final_check['violations'],
        steps=dict(hybrid=dict(
            iterations=stats['iterations'], cuts=len({(v, s) for v, s, _ in cuts}),
            assignment_variables=stats['variables'], flight_candidates=len(inst.flights),
            dp_states=stats['states'], unresolved=stats['unresolved'],
            stop_reason=stop_reason, has_solution=best is not None,
            max_recovered=max_recovered,
            max_recovered_proven=max_recovered_proven,
            max_recovered_by_flow=max_recovered_by_flow,
            spare_total=spare_total,
            cut_list=[dict(vehicle=inst.vehicles[v].vehicle_id, sensors=sorted(c),
                           deadline=None if not math.isfinite(at) else round(at, 4)) for v, c, at in cuts],
            spares=sorted(inst.vehicles[v].vehicle_id for v in spares),
            deadline_upper=None if upper is None else round(upper, 2),
            lower_bound_proven=None if proven_lower is None else round(proven_lower, 2),
            lower_bound_search=None if search_lower is None else round(search_lower, 2),
            optimality=optimality,
            # v0.3：証明状態の内訳（回復数・回復時刻・全体を分けて持つ）
            time_optimality=time_optimality,
            optimality_gap_min=None if gap is None else round(gap, 6),
            optimality_tolerance_min=deadline_step_min,
            optimality_detail=dict(
                recovery_count='PROVEN_MAX' if max_recovered_proven else (
                    'NO_SOLUTION' if best is None else 'NOT_PROVEN'),
                recovery_count_found=max_recovered,
                recovery_count_upper_bound=max_recovered_by_flow,
                time_given_count=time_optimality,
                makespan_upper=None if upper is None else round(upper, 6),
                lower_bound_proven=None if proven_lower is None else round(proven_lower, 6),
                lower_bound_search=None if search_lower is None else round(search_lower, 6),
                gap_min=None if gap is None else round(gap, 6),
                tolerance_min=deadline_step_min,
                overall=optimality,
                bound_errors=bound_errors,
                drive_table_triangle_inequality=drive_is_shortest_path_closed(inst.drive),
            ),
            verified=best is not None and not final_check['violations'],
            no_solution_reason=no_solution_reason,
            iteration_log=iteration_log,
            totals=dict(
                anneal_calls=totals['anneal_calls'], anneal_seconds=round(totals['anneal_seconds'], 4),
                dp_calls=totals['dp_calls'], dp_seconds=round(totals['dp_seconds'], 4),
                dp_states=totals['dp_states'], dp_transitions=totals['dp_transitions'],
                qubo_build_seconds=round(totals['qubo_build_seconds'], 4),
                max_flow_seconds=round(totals['max_flow_seconds'], 4),
                cuts=len({(v, c) for v, c, _ in cuts}), cache_hits=totals['dp_cache_hits'],
                dp_cache_hits=totals['dp_cache_hits'], dp_cache_misses=totals['dp_cache_misses'],
                dp_cache_hit_rate=(round(totals['dp_cache_hits'] / (totals['dp_cache_hits'] + totals['dp_cache_misses']), 4)
                                   if totals['dp_cache_hits'] + totals['dp_cache_misses'] else None),
                dp_cache_saved_seconds=round(totals['dp_cache_saved_seconds'], 4),
                amplify_execution_seconds=round(totals['amplify_execution_seconds'], 4),
                amplify_queue_seconds=round(totals['amplify_queue_seconds'], 4),
                initial_improvement=initial_info,
                lower_bounds=bound_info,
                elapsed_seconds=elapsed(),
            ),
            deadline_history=history,
        )),
        seconds=round(time.monotonic() - started, 2),
    )


def _validate_routes(
    inst, routes, assignment, deadlines, return_deadlines,
    forbidden_assignments, forbidden_transitions, allow_unserved, spares=frozenset(),
):
    """DP が返したルートを、DP とは別の数え方（phase2_verify.verify_plan）で確かめ、合格なら (未回収数, 終了時刻).

    v0.3：以前は DP と同じ式（routing.route_times）で確かめていたので、式そのものの誤りは見つけられなかった。
    今は表から時刻を数え直す独立の検証に通し、さらに DP 側の時刻と食い違わないことも確かめる。
    """
    if routes.keys() != assignment.keys():
        return None
    check = verify_plan(
        inst, routes, spares, deadlines=deadlines, return_deadlines=return_deadlines,
        forbidden_assignments=forbidden_assignments, forbidden_transitions=forbidden_transitions,
        allow_unserved=allow_unserved,
    )
    if check['violations']:
        return None
    for vehicle, route in routes.items():
        served = {sensor for flight_index in route for sensor in inst.flights[flight_index].sensors}
        if served != set(assignment[vehicle]):
            return None
        # DP・時刻表（route_times）の時刻と、独立に数えた時刻が同じか
        timeline = vehicle_timeline(inst, vehicle, route)
        _, end_recovery, end_return = route_times(inst, vehicle, route)
        if abs(end_recovery - timeline['end_recovery']) > 1e-6 or abs(end_return - timeline['end_return']) > 1e-6:
            return None
    return check['unserved'], check['makespan']


def _fastest_times(eligible, earliest):
    """各センサーの「どの車でも、これより早くは回復できない時刻」を小さい順に並べたもの."""
    return sorted(
        min((earliest[sensor, v] for v in vehicles), default=math.inf)
        for sensor, vehicles in eligible.items()
    )


def _proven_lower(fastest, count):
    """count 基を回復する計画の終了時刻の証明済み下界 ＝ 各センサーの最短回復時刻の count 番目.

    count 基の回復時刻はどれも各自の最短以上なので、その最大は「最短を小さい順に並べた count 番目」以上になる。
    終了を「全車帰着」で測るときも、帰着 ≥ 回復なので同じ値が下界になる。
    """
    if count <= 0:
        return 0.0
    value = fastest[count - 1]
    return value if math.isfinite(value) else 0.0

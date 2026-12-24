"""二段階目（災害時のドローン巡回）を、QUBO 2 つで解く.

お題 PDF スライド 7 の「解き方の見通し」どおり、次の順に進める。

  ① 前処理（普通のコード）     … 通行止めを除いた道路網で走行時間を求め、各センサーに届く飛行を数え上げる。
                                   どの離陸地点からも届かないセンサーは「対応不能」。（preprocess.py）
  ② 飛行の選択（QUBO その 1）  … 通信断センサーを全部覆う飛行の組を選ぶ（集合被覆）。
                                   今は使わない（use_flight_selection=False が初期値。2026-11-11）。
  ③ ルートの数え上げ（普通のコード）
                               … 車ごとに「拠点 → 離陸地点で飛行 → … → 拠点」のルートを数え上げる。
                                   使う離陸地点は①の全部（②を使うときは②で選んだ地点だけ）／
                                   回るセンサーの組が同じルートは、いちばん早く終わる 1 本だけ残す。
  ④ ルートの選択（QUBO その 2）… 拠点ごとに、台数までのルートを選ぶ（どの車が走るかは⑤で割り当てる）。
  ⑤ 後処理（普通のコード）     … 選んだルートを時刻つきの予定表にし、決まりを守れているか確かめる。

ソルバーは Fixstars Amplify AE だけを使う（トークンは .env から読み、ここには書かない）。
QUBO の答えで回れなかったセンサーを、あとから別の方法で付け足すことはしない（画面で「⚠ 未回収」と出す）。

④ の解き方（2026-11-19 から「締切 D ＋ 二分探索」）:
  締切 D を決め、終わる時刻が D より遅いルートを外してから、次の式を Amplify で解く。
  H ＝ A ×（u ＝ 1 の数）
     ＋ λ1 ×（各拠点で選ぶルートが台数以下、の罰則）
     ＋ λ2 ×（各センサーは「どれか 1 ルートで回収」か「u ＝ 1（未回収の印）」のちょうど 1 つ、の罰則）
  式の中に時刻は入らない。「D までに全部回れるか」だけを聞く。
  回れたら D を早め、回れなかったら D を遅らせる（二分探索）。D の候補はルートの終わる時刻の一覧。
  予備バッテリー（2026-12-24 から対応。評価仕様 v1.2 案 §3）:
    通常の車は flights_builtin 回（5 回）まで、予備を積んだ車は flights_builtin + flights_per_spare 回（9 回）まで飛べる。
    予備は全体で spare_total 個（1 個）、1 台に 1 個まで。通常の回数を超えるルートは「予備を使うルート」とし、
    ④ で「予備を使うルートの本数 ≦ spare_total」の罰則を足す（1 本のルート ＝ 1 台なので、1 台 1 個は自動で守られる）。
  物理的な飛行回数の上限（上の 5・9 回）と、数え上げを軽くするための探索の打ち切り（1 台の最大飛行回数）は分けて持つ。
  打ち切りが物理上限より小さいときは近似であり、steps.step3.limits.truncated と実験記録に残す。
  アニーリングは「回れない」を証明できないので、答えは「見つけた中でいちばん早い締切」になる。
"""
import time
from bisect import bisect_left
from time import perf_counter

import numpy as np
from amplify import ConstraintList, Poly, VariableGenerator, greater_equal, less_equal, one_hot, solve

from .routing import build_instance, evaluate, route_times


# ④の二分探索で「回れなかった」と出たとき、Amplify の制限時間を何倍にしてもう 1 回だけ解き直すか
# （アニーリングは本当は回れるのに見つけられないことがあるため。2026-11-19 案 B2）
RETRY_TIME_FACTOR = 3

# Amplify AE に 1 回で渡せる変数の上限（phase2_web_solver_select の評価で、24 基・38,874 変数がこの上限でエラーになった）
AMPLIFY_VARIABLE_LIMIT = 16384


class EnumerationTimeLimit(TimeoutError):
    """共通の制限時間（end_at）までにルートの数え上げが終わらなかった."""


class VariableLimitExceeded(ValueError):
    """ルート選択 QUBO の変数が Amplify の上限を超えた（AE に投入しない）."""

    def __init__(self, n_variables, limit=AMPLIFY_VARIABLE_LIMIT):
        super().__init__(f'ルート選択 QUBO の変数 {n_variables} が Amplify の上限 {limit} を超えています（AE に投入しません）')
        self.n_variables = n_variables
        self.limit = limit


def _check_time(end_at):
    if end_at is not None and perf_counter() >= end_at:
        raise EnumerationTimeLimit('共通の制限時間までにルートの数え上げが終わりませんでした')


def add_up(variables, numbers, weights=None):
    """variables のうち numbers 番目の変数を足し合わせた式（weights があれば重みを掛けて足す）."""
    total = Poly()
    for k, i in enumerate(numbers):
        total += variables[i] if weights is None else float(weights[k]) * variables[i]
    return total


# ============================================================
# Amplify で解く（クライアントは solvers.make_amplify_client で作る）
# ============================================================
def solve_with_amplify(model, client):
    """Amplify にモデルを渡して、いちばん良い答えの変数の値を返す.

    filter_solution=False: 罰則（決まり）を守れていない答えも返してもらう。
    守れていない所は⑤の後処理で見つけて画面に出す（あとから勝手に直さない）。
    """
    result = solve(model, client, filter_solution=False)
    if len(result) == 0:
        raise RuntimeError('Amplify から答えが返ってきませんでした')
    return result.best.values


def read_values(variables, values):
    """変数の配列に、答えの値（0 か 1）を入れて取り出す.

    values は Amplify の答え（amplify.Values）か、テスト用の {変数の id: 0/1}（AE を使わない全探索の答え）。
    """
    if isinstance(values, dict):
        return np.array([int(round(values.get(v.variables[0].id, 0))) for v in variables], dtype=int)
    return np.round(variables.evaluate(values)).astype(int)


# ============================================================
# ② 飛行の選択（集合被覆の QUBO）
# ============================================================
def build_flight_selection(inst, penalty=1.0):
    """② のモデルを作る.

    変数  z[f] = 1 … 飛行 f を選ぶ（f は①で数え上げた飛行。どの離陸地点から・どのセンサーを回るか）

    H1 ＝（選んだ飛行の本数）
        ＋ ε ×（選んだ飛行の「近い拠点からの走行時間 ＋ 飛行時間」の合計）
        ＋ λ_cover ×（どの選んだ飛行にも入っていないセンサーの罰則）

    ・本数を少なくする … 離陸する回数（＝充電の回数）が少ないほど早く終わりやすい
    ・ε の項 … 本数が同じなら、拠点から近くて飛行の短いほうを選ぶ（ε は全部足しても 1 未満になる小ささ）
    ・λ_cover の項 … 「各センサーを 1 本以上の飛行が覆う」という決まり（集合被覆）
    """
    flights = inst.flights
    n_vehicles = len(inst.vehicles)
    # 各飛行の「いちばん近い拠点から走って準備するまでの時間 ＋ 飛行時間」（分）
    time_of_flight = np.array([min(inst.drive_from_base(v, f) for v in range(n_vehicles)) + flights[f].flight_min
                               for f in range(len(flights))])
    # ε: 対象のセンサーの数だけ飛行を選んでも、ε の項の合計が 1 未満になる大きさ
    epsilon = 1.0 / (max(len(inst.targets), 1) * float(time_of_flight.max()) + 1.0)
    cost = 1.0 + epsilon * time_of_flight          # 1 本あたりの費用（1 〜 2 未満）
    lam_cover = 2.0 * penalty                      # 費用の最大（2 未満）より大きくする

    gen = VariableGenerator()
    z = gen.array('Binary', len(flights))
    total_cost = add_up(z, range(len(flights)), cost)                  # 選んだ飛行の費用の合計

    penalty_cover = ConstraintList()
    for s in inst.targets:
        covering = [f for f, flight in enumerate(flights) if s in flight.sensors]
        if covering:   # 届く飛行が 1 本も無いセンサーは①で「対応不能」になっているので、ここには来ない
            penalty_cover.append(lam_cover * greater_equal(add_up(z, covering), 1))

    model = total_cost + penalty_cover
    return model, z, dict(n_variables=len(flights), lam_cover=lam_cover, epsilon=epsilon)


def decode_flight_selection(inst, z, values):
    """② の答えから、選んだ飛行と、③で使ってよい離陸地点を取り出す."""
    chosen = [f for f, v in enumerate(read_values(z, values)) if v == 1]
    covered = {s for f in chosen for s in inst.flights[f].sensors}
    launch_ids = sorted({inst.flights[f].launch_id for f in chosen})
    uncovered = [s for s in inst.targets if s not in covered]   # 罰則を守れず、覆われなかったセンサー
    return dict(chosen_flights=chosen, launch_ids=launch_ids, uncovered=uncovered)


# ============================================================
# ③ ルートの数え上げ（普通のコード）
# ============================================================
# 自動で決める探索の打ち切りの上限（物理上限を指定しないときの既定。従来どおり 5 回）
AUTO_MAX_FLIGHTS_CAP = 5


def auto_max_flights(n_targets, n_vehicles, physical_cap=AUTO_MAX_FLIGHTS_CAP, builtin=None):
    """1 台の最大飛行回数（探索の打ち切り）を、被害の大きさから自動で決める（2026-11-11 ひなたさんと決めた規則を拡張）.

    最大回数 ＝（回れるセンサー数 ÷ 台数 の切り上げ）＋ 1、ただし physical_cap 回（物理上限）まで。
      ・切り上げ … 全部の車で同じ数ずつ回れば、全センサーを回れる最小の回数
      ・＋ 1     … センサーが偏っている所では、近くの車が多めに回った方が早く終わるので 1 回だけ余裕を持たせる
      ・容量     … builtin（通常の車の回数）を渡したとき、通常の車だけでは回り切れない数なら、
                   予備を積む 1 台が残りを回れる回数（センサー数 − (台数 − 1) × builtin）までは数え上げる
    1 飛行 1 基なら、回数 ＝ 回るセンサー数。32 基以下（8 台）では従来の規則（上限 5）と同じ値になる。
    これは物理制約ではなく近似の打ち切り。物理上限より小さいときは route_depth_limits の truncated で記録する。
    """
    if n_vehicles <= 0:
        return 1
    needed = -(-n_targets // n_vehicles)          # 切り上げの割り算
    depth = needed + 1
    if builtin is not None and n_targets > n_vehicles * builtin:
        depth = max(depth, n_targets - (n_vehicles - 1) * builtin)
    return max(1, min(depth, physical_cap))


def spare_available(inst):
    fleet = inst.cfg.fleet
    return int(fleet.spare_total) > 0 and int(fleet.flights_per_spare) > 0


def route_depth_limits(inst, max_flights_per_route=None):
    """物理的な飛行回数の上限と、数え上げの打ち切りを分けて返す（実験記録に残す形）.

    max_flights_per_route: 探索の打ち切り（1 台の最大飛行回数）。None か 0 なら auto_max_flights で自動。
    """
    fleet = inst.cfg.fleet
    normal = int(fleet.flights_builtin)
    with_spare = normal + int(fleet.flights_per_spare) if spare_available(inst) else None
    physical = with_spare or normal
    if max_flights_per_route:
        depth, auto = min(int(max_flights_per_route), physical), False
    else:
        depth, auto = auto_max_flights(len(inst.targets), len(inst.vehicles), physical, normal), True
    return dict(
        physical_max_flights=normal, physical_max_flights_spare=with_spare,
        spare_total=int(fleet.spare_total), spare_per_vehicle_max=1 if with_spare else 0,
        search_max_flights=depth, search_rule='auto' if auto else 'given',
        truncated=depth < physical,
        note=(f'探索の打ち切り：1 台 {depth} 飛行まで数え上げる（物理上限は通常 {normal}・予備あり {physical} 飛行）。近似'
              if depth < physical else f'打ち切りなし（物理上限の {physical} 飛行まで数え上げる）'),
    )


def enumerate_routes(inst, launch_ids, max_flights_per_route, *, end_at=None):
    """車ごとのルートを数え上げる.

    ルート = 拠点を出て、離陸地点で飛行を順に行い、拠点に戻る道のり（時刻のルールは routing.route_times）。
    使う飛行: ②で選んだ離陸地点から出る飛行すべて（同じ地点から別のセンサーの組を回る飛行も使える）。
    決まり:
      ・1 本のルートの中で、同じセンサーを 2 回回らない
      ・飛ぶ回数は物理上限まで：通常 flights_builtin 回、予備があれば flights_builtin + flights_per_spare 回。
        通常の回数を超えるルートは「予備を使うルート」（spare=True）
      ・max_flights_per_route（探索の打ち切り）も超えない（数え上げが増えすぎないため。近似）
    減らし方:
      ・同じ拠点の車は同じ場所から出るので、ルートは拠点ごとに 1 回だけ数える
      ・途中までの並びは「回ったセンサーの組 ＋ 最後の飛行 ＋ 飛行回数」が同じなら、いちばん早いものだけ伸ばす
      ・最後に「回ったセンサーの組」が同じなら、いちばん早く終わる 1 本だけ残す。ただし予備を使うルートは、
        同じ組を予備なしで回るルートより早く終わるときだけ残す（予備は全体で 1 個しかないため）
    end_at: perf_counter の時刻。過ぎたら EnumerationTimeLimit（共通の制限時間）

    戻り値: [{"base": 拠点の ID, "flights": [飛行の番号...], "sensors": frozenset, "end_min": 分, "spare": bool}, ...]
    """
    allowed = set(launch_ids)
    all_pool = [f for f, flight in enumerate(inst.flights) if flight.launch_id in allowed]
    builtin = int(inst.cfg.fleet.flights_builtin)
    longest = min(max_flights_per_route, inst.max_flights(has_spare=spare_available(inst)))
    territory = getattr(inst, 'allowed_bases', None)

    routes = []
    first_vehicle_of_base = {}
    for v, veh in enumerate(inst.vehicles):
        first_vehicle_of_base.setdefault(veh.base_id, v)
    for base_id, v0 in first_vehicle_of_base.items():
        _check_time(end_at)
        # 担当範囲があれば、この拠点の担当外のセンサーを回る飛行を数え上げの前に外す（道路・離陸地点は限定しない）
        pool = all_pool if territory is None else [
            f for f in all_pool if all(base_id in territory.get(s, ()) for s in inst.flights[f].sensors)]
        # 途中までの並び: (センサーの組, 最後の飛行, 飛行回数) → (最後の飛行の離陸時刻, 飛行の並び)
        partial = {}
        for f in pool:
            t = inst.drive_from_base(v0, f)
            if np.isfinite(t):
                key = (frozenset(inst.flights[f].sensors), f, 1)
                if key not in partial or t < partial[key][0]:
                    partial[key] = (t, [f])
        finished = list(partial.values())
        for _ in range(longest - 1):        # 飛行を 1 回ずつ付け足す
            grown = {}
            for (done, last, length), (t, seq) in partial.items():
                _check_time(end_at)
                for g in pool:
                    if done & set(inst.flights[g].sensors):
                        continue            # 同じセンサーを 2 回回らない
                    t_next = t + inst.gap(last, g)
                    if not np.isfinite(t_next):
                        continue
                    key = (done | frozenset(inst.flights[g].sensors), g, length + 1)
                    if key not in grown or t_next < grown[key][0]:
                        grown[key] = (t_next, seq + [g])
            partial = grown
            finished += list(partial.values())

        # 「センサーの組」と「予備を使うか」ごとに、いちばん早く終わる 1 本を残す
        best = {}
        for _, seq in finished:
            _, end_recovery, end_return = route_times(inst, v0, seq)
            end = end_recovery if inst.end_mode == 'recovery' else end_return
            if not np.isfinite(end_return):
                continue                    # 拠点に帰れないルートは使わない
            sensors = frozenset(s for f in seq for s in inst.flights[f].sensors)   # 回ったセンサーの組
            key = (sensors, len(seq) > builtin)
            if key not in best or end < best[key][0]:
                best[key] = (end, seq)
        # ルートは「拠点ごと」に 1 つの一覧にする（2026-11-11 案A）。
        # 同じ拠点の車は出発地点も性能も同じなので、どの車が走っても中身は同じ。車ごとに配ると
        # 「車を入れ替えただけの同じ答え」がたくさんでき、変数も台数倍になるため。どの車が走るかは⑤で決める。
        for (sensors, spare), (end, seq) in best.items():
            if spare and (sensors, False) in best and best[(sensors, False)][0] <= end + 1e-9:
                continue                    # 予備なしで同じ組を同じか早く回れるなら、予備を使うルートは要らない
            routes.append(dict(base=base_id, flights=seq, sensors=sensors, end_min=float(end), spare=spare))
    return routes


# ============================================================
# ④ ルートの選択（QUBO その 2）
# ============================================================
def build_route_selection(inst, routes, penalty=1.0):
    """④ のモデルを作る（routes には締切 D 以内に終わるルートだけを渡す）.

    変数  r[i] = 1 … ルート i（ある拠点の 1 本）を選ぶ
          u[s] = 1 … センサー s を回収しない（未回収の印。D までに回れないときに使う）

    H ＝ A ×（u ＝ 1 の数）
       ＋ λ1 ×（各拠点で選ぶルートが台数以下、の罰則）＋ λ2 ×（各センサーは 1 ルートで回収か u ＝ 1 のちょうど 1 つ、の罰則）
       ＋ λ1 ×（予備を使うルートの本数が spare_total 以下、の罰則）
    時刻の項は入れない（締切 D はルートを外すことで守る）。
    """
    # 拠点ごとの台数（選べるルートの本数の上限）
    cars_at_base = {}
    for veh in inst.vehicles:
        cars_at_base[veh.base_id] = cars_at_base.get(veh.base_id, 0) + 1
    # 「出発しない車」は、その拠点でルートを台数より少なく選ぶことで表すので、空ルートの変数は要らない
    all_routes = list(routes)
    spare_total = int(inst.cfg.fleet.spare_total)

    # 重みの決め方（λ ＞ A）
    #   A: 未回収の印 1 個あたりの損。
    #   λ: 決まりを 1 つ破ると、1 本のルートで回れる数（最大 most_sensors 基）だけ印を減らして得できる。
    #      それより大きくして、決まりを破るほうが損になるようにする。
    A = 1.0
    most_sensors = max((len(route['sensors']) for route in all_routes), default=1)
    lam = penalty * (A * most_sensors + 1.0)
    lam1 = lam2 = lam

    gen = VariableGenerator()
    r = gen.array('Binary', len(all_routes))
    u = gen.array('Binary', len(inst.targets))

    # 目的: 未回収の印の数（少ないほど良い）
    objective = A * add_up(u, range(len(inst.targets)))

    # λ1: 各拠点で選ぶルートの本数は、その拠点の台数以下（例: 県庁 4 本以下）
    penalty_vehicle = ConstraintList()
    for base_id, n_cars in cars_at_base.items():
        mine = [i for i, route in enumerate(all_routes) if route['base'] == base_id]
        if len(mine) > n_cars:      # 候補が台数以下なら、決まりは必ず守られるので入れない
            penalty_vehicle.append(lam1 * less_equal(add_up(r, mine), n_cars))

    # λ1: 予備を使うルート（通常の飛行回数を超える）の本数は、予備の個数以下
    penalty_spare = ConstraintList()
    spare_routes = [i for i, route in enumerate(all_routes) if route.get('spare')]
    if len(spare_routes) > spare_total:
        penalty_spare.append(lam1 * less_equal(add_up(r, spare_routes), spare_total))

    # λ2: 各センサーは「どれか 1 ルートで回収」か「u ＝ 1」のちょうど 1 つ
    penalty_sensor = ConstraintList()
    for k, s in enumerate(inst.targets):
        collecting = [i for i, route in enumerate(all_routes) if s in route['sensors']]
        penalty_sensor.append(lam2 * one_hot(add_up(r, collecting) + u[k]))

    model = objective + penalty_vehicle + penalty_spare + penalty_sensor
    info = dict(n_routes=len(routes), n_spare_routes=len(spare_routes),
                n_variables=len(all_routes) + len(inst.targets), A=round(A, 3), lam=round(lam, 3))
    return model, r, u, all_routes, info


def solve_one_deadline(inst, routes, deadline, client, penalty, variable_limit=AMPLIFY_VARIABLE_LIMIT):
    """締切 deadline（分）以内に終わるルートだけで ④ を 1 回解く.

    戻り値: dict(chosen=各車のルート, spares=予備を積む車, violations=決まりを守れていない所, marked=未回収の印のセンサー,
                 latest=選んだルートでいちばん遅く終わる時刻（分）, info=モデルの大きさ)
    variable_limit: 変数がこれを超えたら AE に投入せず VariableLimitExceeded（None なら確かめない）
    """
    t_start = time.time()
    usable = [route for route in routes if route['end_min'] <= deadline]
    model, r, u, all_routes, info = build_route_selection(inst, usable, penalty)
    if variable_limit is not None and info['n_variables'] > variable_limit:
        raise VariableLimitExceeded(info['n_variables'], variable_limit)
    values = solve_with_amplify(model, client)
    chosen, violations, marked, spares = decode_route_selection(inst, r, u, all_routes, values)
    picked = read_values(r, values)
    ends = [all_routes[i]['end_min'] for i in range(len(all_routes)) if picked[i] == 1]
    return dict(chosen=chosen, spares=spares, violations=violations, marked=marked,
                latest=max(ends) if ends else 0.0, info=info, seconds=time.time() - t_start)


def _solver_seconds(client):
    limit = getattr(getattr(client, 'parameters', None), 'time_limit_ms', None)
    try:
        return limit.total_seconds()
    except AttributeError:
        return (limit or 0) / 1000


def solve_by_deadline_search(inst, routes, client, penalty=1.0, say=print, *, target_recovered=None, end_at=None,
                             variable_limit=AMPLIFY_VARIABLE_LIMIT):
    """④ を「締切 D ＋ 二分探索」で解く（2026-11-19 案 A2・B2・C1）.

    1. まず締切をいちばん遅くして（＝全ルートを使って）解き、何基回れるかを確かめる（基準）。
       target_recovered（共通の最大回復数。最大フローの上界）を渡したときは、その数を回れた答えを基準にする
       （辞書式の第一目的）。再試行しても届かなければ、届いた数を基準にして続け、max_recovery_reached=False を残す。
    2. D の候補 ＝ ルートの終わる時刻を小さい順に並べた一覧（答えは必ずどれかのルートの終わる時刻になるため）。
       ただし「各センサーを回れるいちばん早い時刻」のうち最も遅いものより前は、絶対に間に合わないので外す。
    3. 候補の真ん中の D で解く。基準と同じ数だけ回れて決まりも守れていれば「間に合う」→ D を早める。
       回れなければ制限時間を RETRY_TIME_FACTOR 倍にしてもう 1 回だけ解き、それでも駄目なら D を遅らせる。
    end_at（perf_counter の時刻）: 次の AE 呼び出しが終わる見込みの時刻がこれを過ぎるなら、そこで探索を止める
    （共通の制限時間。止めたときは stop_reason='time_limit'）。
    """
    # 下の端: 各センサーを回れるいちばん早い時刻を求め、その中で最も遅いもの
    fastest = {}
    for route in routes:
        for s in route['sensors']:
            fastest[s] = min(fastest.get(s, float('inf')), route['end_min'])
    lowest_possible = max(fastest.values(), default=0.0)
    candidates = sorted({route['end_min'] for route in routes if route['end_min'] >= lowest_possible})
    if not candidates:
        candidates = [0.0]
    tries = []                 # 解いた締切ごとの記録（締切・回復数・実際の最後の回復時刻・計算時間・見つかったか）
    required = {'count': target_recovered}   # 「間に合う」に必要な回復数（None は決まりを守れていれば良い）
    stop = {'reason': None}

    def recovered_of(result):
        return len(inst.targets) - len(result['marked'])

    def is_ok(result):
        """「間に合う」か: 決まりを守れていて、回復数が必要な数に届いている."""
        if result['violations']:
            return False
        return required['count'] is None or recovered_of(result) >= required['count']

    def write_down(deadline, result):
        """1 回解いた結果を記録する（あとで画面や報告で、探索の様子を見られるように）."""
        tries.append(dict(deadline=round(deadline, 2), recovered=recovered_of(result),
                          latest=round(result['latest'], 2), seconds=round(result['seconds'], 2),
                          found=is_ok(result), spares=len(result.get('spares', ()))))

    def time_allows(factor=1):
        if end_at is None:
            return True
        return perf_counter() + factor * _solver_seconds(client) + 1.0 <= end_at

    def solve_and_retry(deadline):
        """1 回解き、間に合わなければ制限時間を延ばしてもう 1 回だけ解く."""
        result = solve_one_deadline(inst, routes, deadline, client, penalty, variable_limit)
        write_down(deadline, result)
        if is_ok(result) or not time_allows(RETRY_TIME_FACTOR):
            return result
        normal_limit = client.parameters.time_limit_ms
        client.parameters.time_limit_ms = normal_limit * RETRY_TIME_FACTOR
        try:
            say(f'④ 締切 {deadline:.1f} 分では見つからなかったので、制限時間を {RETRY_TIME_FACTOR} 倍にして解き直しています')
            again = solve_one_deadline(inst, routes, deadline, client, penalty, variable_limit)
            write_down(deadline, again)
        finally:
            client.parameters.time_limit_ms = normal_limit      # 次の締切では元の制限時間に戻す
        return again if is_ok(again) else result

    def summary(best, **extra):
        return dict(full_info, tries=tries, n_solves=len(tries), target_recovered=target_recovered,
                    max_recovery_reached=(None if target_recovered is None or best is None or best['violations']
                                          else recovered_of(best) >= target_recovered),
                    stop_reason=stop['reason'], **extra)

    # 1. 基準（締切をいちばん遅くしたとき）
    say(f'④ ルートの選択を Amplify で解いています（締切なし・ルートの候補 {len(routes)} 本）')
    if not time_allows():
        stop['reason'] = 'time_limit'
        full_info = {}
        return None, summary(None, deadline_min=None, lower_bound_search=None)
    best = solve_and_retry(candidates[-1])
    full_info = best['info']
    if best['violations']:
        # 締切なしでも決まりを守れなかった。二分探索はせず、その答えを（⚠ つきで）そのまま返す
        return best, summary(best, deadline_min=None, lower_bound_search=None)
    if not is_ok(best):
        required['count'] = recovered_of(best)    # 最大回復数に届かなかった：届いた数で続ける（記録に残す）
    elif required['count'] is None:
        required['count'] = recovered_of(best)

    # 2〜3. 二分探索（candidates の番号で探す。high はいつも「間に合うとわかっている」番号）
    not_found_latest = None    # 見つからなかった締切のうち、いちばん遅いもの（探索上の暫定下限）
    low, high = 0, bisect_left(candidates, best['latest'])
    high = min(high, len(candidates) - 1)
    while low < high:
        if not time_allows():
            stop['reason'] = 'time_limit'
            break
        middle = (low + high) // 2
        deadline = candidates[middle]
        say(f'④ 締切 {deadline:.1f} 分で全部回れるか、Amplify で確かめています（候補 {high - low + 1} 個に絞り中）')
        result = solve_and_retry(deadline)
        if is_ok(result):
            best = result
            # 実際に選ばれたルートの終わる時刻が締切より早ければ、そこまで一気に早める
            high = min(middle, bisect_left(candidates, result['latest']))
        else:
            # 見つからなかった ＝「無理」とみなして、探索上の暫定下限を上げる（無理だと証明できたわけではない）
            low = middle + 1
            not_found_latest = deadline
    # lower_bound_search: 探索上の暫定下限（この締切以下では、アニーリングで答えが見つからなかった）。
    #   証明済みの下限ではないので、画面や報告では「見つけた中で」と言う。None は一度も見つからなかったことがない。
    return best, summary(best, deadline_min=round(best['latest'], 2),
                         lower_bound_search=None if not_found_latest is None else round(not_found_latest, 2))


def decode_route_selection(inst, r, u, all_routes, values):
    """④ の答えから、各車のルート・予備を積む車と、決まりを守れていない所を取り出す."""
    picked = read_values(r, values)
    marked = read_values(u, values)
    violations = []
    routes = {}
    spares = set()
    # 拠点ごとに、選ばれたルートをその拠点の車へ 1 号車から順に割り当てる
    for base_id in dict.fromkeys(veh.base_id for veh in inst.vehicles):
        cars = [v for v, veh in enumerate(inst.vehicles) if veh.base_id == base_id]
        chosen = [i for i, route in enumerate(all_routes) if route['base'] == base_id and picked[i] == 1]
        # 終わるのが遅いルートから順に並べる（どの順でも結果は同じ。表示をそろえるため）
        chosen.sort(key=lambda i: -all_routes[i]['end_min'])
        if len(chosen) > len(cars):
            violations.append(f'{base_id}: ルートが {len(chosen)} 本選ばれました（台数は {len(cars)} 台）')
            # 台数を超えた分は使わない（直して付け足すことはしない）
        for v, i in zip(cars, chosen):
            routes[v] = list(all_routes[i]['flights'])
            if all_routes[i].get('spare'):
                spares.add(v)       # 通常の回数を超えるルートを走る車が予備を積む
    spare_total = int(inst.cfg.fleet.spare_total)
    n_spare_picked = sum(1 for i, route in enumerate(all_routes) if picked[i] == 1 and route.get('spare'))
    if n_spare_picked > spare_total:
        violations.append(f'予備を使うルートが {n_spare_picked} 本選ばれました（予備は全体で {spare_total} 個）')
    for k, s in enumerate(inst.targets):
        n = sum(1 for i, route in enumerate(all_routes) if picked[i] == 1 and s in route['sensors']) + marked[k]
        if n != 1:
            violations.append(f'{s}: 「回収」と「未回収の印」が合わせて {n} 個（決まりは 1 個）')
    return routes, violations, [s for k, s in enumerate(inst.targets) if marked[k] == 1], spares


# ============================================================
# ①〜⑤ を通して解く
# ============================================================
def solve_phase2(pre, cfg, client, end_mode='recovery', penalty=1.0, max_flights_per_route=None, progress=None,
                 use_flight_selection=False, allowed_bases=None, *, target_recovered=None, end_at=None,
                 variable_limit=AMPLIFY_VARIABLE_LIMIT, inst=None):
    """① の前処理の結果 pre から、②〜⑤ を順に行う.

    use_flight_selection: True なら ② 飛行の選択（集合被覆の QUBO）で離陸地点を絞ってから ③ に進む。
        False（今の初期値・2026-11-11）なら ② を飛ばし、①で見つけた離陸地点を全部 ③ で使う。
        ② は走行を見ずに離陸地点を選ぶので、全体で一番良いルートを取りこぼすことがあるため。
        「全部回る」という決まりは ④ の「センサー担当の罰則」に入っているので、② が無くても守られる。

    client: Amplify AE のクライアント（solvers.make_amplify_client で作る）
    progress: 進み具合を画面に伝えるための関数（文字列を受け取る）
    allowed_bases: 拠点ごとの担当範囲（センサー → 担当できる拠点。core.territory）。None なら限定なし
    target_recovered: 共通の最大回復数（最大フローの上界）。④ の第一目的の目標（None なら従来どおり）
    end_at: 共通の制限時間（perf_counter の時刻）。数え上げが終わらなければ EnumerationTimeLimit、
            締切探索は次の AE が間に合わないところで止める
    variable_limit: ルート選択 QUBO の変数の上限（超えたら VariableLimitExceeded）
    inst: 組み立て済みの Instance（呼び出し側で作ったとき。None なら pre から作る）
    """
    def say(text):
        if progress:
            progress(text)

    t_start = time.time()
    if inst is None:
        inst = build_instance(pre, cfg, end_mode=end_mode, cand_per_base=None,   # ①の飛行を全部そのまま使う
                              allowed_bases=allowed_bases)
    if not inst.targets:
        raise ValueError('ドローンで回復できる通信断センサーがありません（被害を設定してください）')
    if not inst.vehicles:
        raise ValueError('車が 0 台です（詳しい設定で台数を決めてください）')

    if use_flight_selection:
        # ② 飛行の選択（集合被覆の QUBO）で、使う離陸地点を絞る
        say(f'② 飛行の選択を Amplify で解いています（飛行の候補 {len(inst.flights)} 本）')
        model2, z, info2 = build_flight_selection(inst, penalty)
        selection = decode_flight_selection(inst, z, solve_with_amplify(model2, client))
        launch_ids = selection['launch_ids']
        uncovered_in_step2 = selection['uncovered']
        step2_info = dict(used=True, candidates=len(inst.flights), chosen=len(selection['chosen_flights']),
                          launch_points=len(launch_ids), **info2)
    else:
        # ② は飛ばす：①で見つけた離陸地点を全部使う
        launch_ids = sorted({flight.launch_id for flight in inst.flights})
        uncovered_in_step2 = []
        step2_info = dict(used=False, candidates=len(inst.flights), launch_points=len(launch_ids))

    # ③ ルートの数え上げ
    # 物理上限（通常 5・予備あり 9 飛行）と探索の打ち切り（1 台の最大飛行回数。指定が無ければ自動）を分けて記録する
    limits = route_depth_limits(inst, max_flights_per_route)
    max_flights_per_route = limits['search_max_flights']
    say(f'③ ルートを数え上げています（使う離陸地点 {len(launch_ids)} か所・1台 {max_flights_per_route} 回まで）')
    t3 = perf_counter()
    routes = enumerate_routes(inst, launch_ids, max_flights_per_route, end_at=end_at)
    step3 = dict(limits=limits, n_routes=len(routes), n_spare_routes=sum(1 for r in routes if r['spare']),
                 seconds=perf_counter() - t3)

    # ④ ルートの選択
    # 締切 D を決めて「D までに全部回れるか」を何回か解き、間に合ういちばん早い D を探す
    best, info4 = solve_by_deadline_search(inst, routes, client, penalty, say, target_recovered=target_recovered,
                                           end_at=end_at, variable_limit=variable_limit)
    steps = dict(step2=step2_info, step3=step3, step4=dict(max_flights_per_route=max_flights_per_route, **info4))
    if best is None:
        # 制限時間内に AE を 1 回も呼べなかった（計画なし）
        return dict(inst=inst, routes={}, spares=set(), eval=None, violations=[], missing=list(inst.targets),
                    marked_unrecovered=[], uncovered_in_step2=uncovered_in_step2, steps=steps,
                    seconds=round(time.time() - t_start, 1))
    chosen, violations, marked, spares = best['chosen'], best['violations'], best['marked'], best['spares']

    # ⑤ 後処理: 時刻つきの予定表と、決まりの確認（バッテリー・走れるか・重複）は routing.evaluate で行う
    say('⑤ 予定表を作っています')
    ev = evaluate(inst, chosen, spares=spares)
    if ev['duplicated']:
        violations.append(f'2 回回ったセンサー: {"、".join(ev["duplicated"])}')
    if not ev['battery_ok']:
        violations.append('飛ぶ回数がバッテリーで飛べる回数を超えています')
    if not ev['finite']:
        violations.append('走って行けない区間を含むルートがあります')
    return dict(
        inst=inst, routes=chosen, spares=spares, eval=ev, violations=violations,
        missing=ev['missing'],                       # 回収できなかったセンサー（画面で ⚠ 未回収）
        marked_unrecovered=marked,                   # ④で u ＝ 1（未回収の印）になったセンサー
        uncovered_in_step2=uncovered_in_step2,       # ②でどの飛行にも覆われなかったセンサー（② を飛ばしたときは空）
        steps=steps,
        seconds=round(time.time() - t_start, 1),
    )

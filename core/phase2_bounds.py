"""二段階目の「下界」と、証明に使う前提のチェック.

下界 ＝「どんな計画でも、これより早くは終わらない」と計算で言える時刻。
アニーリングの結果とは関係なく成り立つので「証明済み」として使える。
"""
import math

import numpy as np


def vehicle_lower_bound(inst, sensors):
    """1 台がセンサーの組 sensors を回るときの、最後の回復時刻の下界（設計書 7.1 節）.

    下界 ＝ 準備 ＋（各センサーの「離陸から回復まで」の最短の合計）＋ 充電 ×（基数 − 1）
    なぜ成り立つか：
      ・最初の離陸は「走行 ＋ 準備」以降なので、準備より前にはならない
      ・次の離陸までは「飛行 ＋ max(充電, 走行 ＋ 準備)」かかるので、少なくとも「回復まで ＋ 充電」はかかる
    1 回の飛行で 1 基だけ回る前提の式。空の組は 0。どれかのセンサーに飛行が無ければ inf（回れない）。
    """
    sensors = list(sensors)
    if not sensors:
        return 0.0
    fleet = inst.cfg.fleet
    total = fleet.launch_setup_min + fleet.charge_min * (len(sensors) - 1)
    for sensor in sensors:
        fastest = min((offset for flight in inst.flights
                       for s, offset in zip(flight.sensors, flight.recover_off) if s == sensor), default=math.inf)
        total += fastest
    return total


def shortest_path_closure(drive):
    """走行時間の表の「最短経路の閉包」（Floyd–Warshall）. closure[a, c] ＝ 表の区間をつないで a から c へ行く最短.

    v0.3 で追加。DP や時刻表は表の値（drive）をそのまま使うが、車は離陸地点を経由しながら進むので、
    ある離陸地点に着ける最も早い時刻は「表の区間をつないだ最短」以上になる。
    だから「これより早くは無理」（下界）や「行けるかどうか」（最大フローの候補）は closure で判断すれば、
    表が三角不等式を満たさなくても（丸め誤差・手で作った表・一部だけ書き換えた表）正しい。
    表がもともと最短経路の表なら closure ＝ drive。
    """
    closure = np.array(drive, dtype=float)
    for middle in range(len(closure)):
        np.minimum(closure, closure[:, [middle]] + closure[[middle], :], out=closure)
    return closure


def drive_is_shortest_path_closed(drive, tolerance=1e-9):
    """走行時間の表が「最短経路の表」になっているか（三角不等式 d[a,c] ≤ d[a,b] + d[b,c] がすべて成り立つか）.

    これが成り立てば、「拠点から直接行けない点には、途中を経由しても行けない」と言える。
    最大回復数の証明や、締切で担当を外すときの「拠点からの最短」は、この前提に頼っている。
    前処理（Dijkstra で作った表）なら必ず成り立つ。手で作った表や、一部だけ書き換えた表では崩れることがある。
    """
    drive = np.asarray(drive, dtype=float)
    n = len(drive)
    for middle in range(n):
        via = drive[:, [middle]] + drive[[middle], :]      # a → middle → c の時間
        if np.any(drive > via + tolerance):
            return False
    return True


def slot_flow_lower_bound(eligible, earliest, first_launch, sensors_per_flight, *, count, min_flight_min,
                          charge_min, setup_min, recover_offset_min, flights_builtin, flights_per_spare,
                          spare_total, deadlines=None):
    """v0.5：「回復の順番」と充電を考えた証明済み下界（count 基以上を回復する計画の終了時刻の下界）.

    車 v の j 回目の飛行の離陸は、最初の離陸の最短 a_v に、1 回ごとに少なくとも
      g ＝ （最短の飛行時間）＋ max(充電, 準備)
    を足した時刻以降（次の離陸 ＝ 離陸 ＋ 飛行 ＋ max(充電, 走行 ＋ 準備)、走行 ≥ 0 のため）。
    センサー s がその飛行で回復するなら、回復時刻 ≥ est(s, v, j) ＝ max(e_{s,v}, a_v + (j−1)g + o_min(s))
    （o_min(s) は離陸から s の回復までの最短）。
    1 回の飛行は高々 m_v 基なので、車 v が回る k 基目（飛行の順）は ceil(k / m_v) 回目以降の飛行に乗る。

    締切 D の計画があれば、各車の担当を飛行の順に並べると「センサー → (車, k 番目)」の割当で、
    est ≤ D の組だけを使うものができる。予備を積んだ車だけが K0·m_v 番目より後を使え、その合計は
    予備の個数 B × 増える回数 × 最大の m 以下。この割当の最大は最大フローで求まる。
    だから「est ≤ T の組だけでは count 基を割り当てられない」T より前には終われない。
    戻り値：count 基を割り当てられる最小の T（その T が下界）。割り当てられなければ None。
    """
    import networkx as nx

    deadlines = deadlines or {}
    gap = min_flight_min + max(charge_min, setup_min)
    pool = spare_total * flights_per_spare * max(sensors_per_flight.values(), default=0) if spare_total > 0 else 0
    options = []   # (est, センサー, 車, k)
    for sensor, vehicles in eligible.items():
        for v in vehicles:
            m = sensors_per_flight.get(v, 0)
            if m <= 0 or not math.isfinite(earliest[sensor, v]):
                continue
            slots = flights_builtin * m + (flights_per_spare * m if pool else 0)
            for k in range(1, slots + 1):
                j = -(-k // m)
                est = max(earliest[sensor, v], first_launch[v] + (j - 1) * gap + recover_offset_min[sensor])
                if est <= deadlines.get(sensor, math.inf) + 1e-9:
                    options.append((est, sensor, v, k))
    if count <= 0:
        return 0.0

    def assignable(limit):
        graph = nx.DiGraph()
        for est, sensor, v, k in options:
            if est > limit:
                continue
            graph.add_edge('src', ('s', sensor), capacity=1)
            graph.add_edge(('s', sensor), ('slot', v, k), capacity=1)
            if k <= flights_builtin * sensors_per_flight[v]:
                graph.add_edge(('slot', v, k), 'sink', capacity=1)
            else:
                graph.add_edge(('slot', v, k), 'extra', capacity=1)
        if pool:
            graph.add_edge('extra', 'sink', capacity=pool)
        if 'src' not in graph or 'sink' not in graph:
            return 0
        return nx.maximum_flow_value(graph, 'src', 'sink')

    thresholds = sorted({o[0] for o in options})
    low, high, answer = 0, len(thresholds) - 1, None
    while low <= high:
        middle = (low + high) // 2
        if assignable(thresholds[middle]) >= count:
            answer, high = thresholds[middle], middle - 1
        else:
            low = middle + 1
    return answer

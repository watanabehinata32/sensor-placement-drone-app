"""段1の初めの計画を、古典の計算で良くする（v0.4）.

最大フローは「何基回復できるか」だけを見るので、担当が 1 台に偏り、終了時刻が悪い（実データで約 505 分）。
ここでは回復数（最大フローの値 N）を変えずに、担当を入れ替えて終了時刻を縮める。割当 QUBO は置き換えない
（段2の締切探索はこれまでどおりアニーリングで行い、ここで作るのは二分探索の最初の上の端だけ）。

  1. ボトルネック割当：車 v の k 番目の担当に「最短回復時刻 ＋ (k−1) × 1 回あたりの最短間隔」という目安時刻を付け、
     目安時刻が T 以下の組だけで N 基を割り当てられる最小の T を、最大フローの二分探索で求める
  2. 局所探索：いちばん遅い車の担当を、別の車へ移す／別の車の担当と入れ替える。各車の終了時刻は車両別 DP で
     正確に数え（DP キャッシュが効く）、(最後の終了時刻, 各車の終了時刻の合計) が良くなる間だけ続ける

どちらも担当の数を変えないので、回復数は N のまま。作った担当は呼び出し側で DP → 独立検証に通してから採用する。
"""
import time

import networkx as nx


def bottleneck_assignment(eligible, earliest, slots, step, count, *, flow_func=None):
    """目安時刻の最大を最小にしながら count 基を割り当てる。できなければ None.

    eligible: {センサー: [車]}、earliest: {(センサー, 車): 最短回復時刻}、slots: {車: 担当できる数}、
    step: {車: 2 基目以降 1 基ごとに足す目安の間隔（分）}
    flow_func: 必要に応じて指定する NetworkX のフローソルバー
    """
    options = [(earliest[s, v] + k * step[v], s, v, k)
               for s, vehicles in eligible.items() for v in vehicles for k in range(slots.get(v, 0))]
    thresholds = sorted({o[0] for o in options})

    def assign(limit):
        graph = nx.DiGraph()
        for est, s, v, k in options:
            if est <= limit:
                graph.add_edge('src', ('s', s), capacity=1)
                graph.add_edge(('s', s), ('slot', v, k), capacity=1)
                graph.add_edge(('slot', v, k), 'sink', capacity=1)
        if 'src' not in graph or 'sink' not in graph:
            return 0, {}
        value, flow = nx.maximum_flow(graph, 'src', 'sink', flow_func=flow_func)
        result = {}
        for s in eligible:
            for node, amount in flow.get(('s', s), {}).items():
                if amount > 0.5:
                    result.setdefault(node[1], set()).add(s)
        return value, result

    low, high, best = 0, len(thresholds) - 1, None
    while low <= high:
        middle = (low + high) // 2
        value, result = assign(thresholds[middle])
        if value >= count:
            best, high = result, middle - 1
        else:
            low = middle + 1
    return None if best is None else {v: frozenset(s) for v, s in best.items()}


def local_search(assignment, eligible, evaluate, *, deadline_at, max_evaluations=400):
    """いちばん遅い車の担当を移す・入れ替える局所探索.

    evaluate(assignment) → (（最後の終了時刻, 終了時刻の合計）, {車: 終了時刻}) か None（時刻表にできない）。
    戻り値: (良くした担当, その評価, 評価した回数, 採用した手の数)
    """
    current = {v: frozenset(s) for v, s in assignment.items() if s}
    result = evaluate(current)
    evaluations, moves = 1, 0
    if result is None:
        return current, None, evaluations, moves
    score, ends = result
    improved = True
    while improved and evaluations < max_evaluations and time.monotonic() < deadline_at:
        improved = False
        slowest = max(ends, key=ends.get)
        candidates = []
        for s in sorted(current[slowest]):
            for other in eligible.get(s, ()):
                if other == slowest:
                    continue
                moved = dict(current)
                moved[slowest] = current[slowest] - {s}
                moved[other] = current.get(other, frozenset()) | {s}
                candidates.append(moved)
                for t in sorted(current.get(other, ())):           # 入れ替え
                    if slowest in eligible.get(t, ()):
                        swapped = dict(current)
                        swapped[slowest] = current[slowest] - {s} | {t}
                        swapped[other] = current[other] - {t} | {s}
                        candidates.append(swapped)
        for candidate in candidates:
            if evaluations >= max_evaluations or time.monotonic() >= deadline_at:
                break
            candidate = {v: s for v, s in candidate.items() if s}
            evaluations += 1
            value = evaluate(candidate)
            if value is not None and value[0] < score:
                current, (score, ends), improved = candidate, value, True
                moves += 1
                break
    return current, score, evaluations, moves


def iterated_local_search(assignment, score, eligible, evaluate, *, deadline_at, seed=0, max_moves=3):
    """v0.5：比較用の「古典のみ」方式。時間いっぱい「でたらめに 1〜max_moves 手動かす → 局所探索」をくり返す.

    担当の数は変えない（回復数はそのまま）。戻り値: (最良の担当, その評価, 試した回数)
    """
    import random
    rng = random.Random(seed)
    best, best_score = {v: frozenset(s) for v, s in assignment.items() if s}, score
    rounds = 0
    while time.monotonic() < deadline_at:
        rounds += 1
        trial = dict(best)
        for _ in range(rng.randint(1, max_moves)):
            owners = [v for v, s in trial.items() if s]
            if not owners:
                break
            v = rng.choice(owners)
            s = rng.choice(sorted(trial[v]))
            others = [w for w in eligible.get(s, ()) if w != v]
            if not others:
                continue
            w = rng.choice(others)
            trial[v] = trial[v] - {s}
            trial[w] = trial.get(w, frozenset()) | {s}
        trial = {v: s for v, s in trial.items() if s}
        improved, value, _, _ = local_search(trial, eligible, evaluate, deadline_at=deadline_at)
        if value is not None and (best_score is None or value[0] < best_score):
            best, best_score = improved, value[0]
    return best, best_score, rounds

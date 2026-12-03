"""v0.3：車両割当 QUBO（core/phase2_assignment.py）を、全ビット列の列挙で確かめるテスト.

補助変数も含めた全部のビット列について QUBO のエネルギーを計算し、
  ① 罰則が 0 にできる ⇔ 決まりを全部守る（決まりは、このファイルで別に書いた判定で数える）
  ② 決まりを守るビット列では、エネルギー ＝ 目的（代理の費用 ＋ 未回収 2 点/基）
  ③ 決まりを破るビット列は、どの補助変数の値でも、決まりを守る最良の解よりエネルギーが高い
     （＝制約違反の解が正しい解より有利になることがない）
  ④ エネルギー最小のビット列は、決まりを守り、目的が最小の担当
を確かめる。対象の決まり：1 基 1 回（担当か未回収）・車の上限・予備の配分と個数・回復数の固定・
未回収の上限・担当禁止（候補から外す）・完全一致のカット。
"""
import itertools
import random
import unittest

import numpy as np

from core.phase2_assignment import _bounded_slack, build_assignment_model
from amplify import VariableGenerator


def all_energies(problem):
    """全部のビット列（決定変数 ＋ 補助変数）のエネルギーを numpy でまとめて計算する.

    戻り値: (決定変数の並び [2^n, len(pairs)], エネルギー [2^n])
    """
    coefficients = problem.model.as_dict()
    decision_ids = [variable.variables[0].id for variable in problem.variables]
    other_ids = sorted({i for key in coefficients for i in key} - set(decision_ids))
    order = decision_ids + other_ids
    position = {var_id: k for k, var_id in enumerate(order)}
    n = len(order)
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1).astype(float)
    energy = np.zeros(2 ** n)
    for key, coefficient in coefficients.items():
        term = np.full(2 ** n, coefficient)
        for var_id in key:
            term = term * bits[:, position[var_id]]
        energy += term
    return bits[:, :len(decision_ids)].astype(int), energy


def proxy_weights(costs, pairs, pair_costs=None):
    """代理費用の正規化を、実装とは別に書き直したもの（1 次と 2 次の係数の Σ|重み| ＝ 1）.

    戻り値: 決定ベクトル → 目的の値 を計算する関数（v0.5 で 2 次の費用に対応）
    """
    raw = [float(costs[s, v]) for s, v in pairs if v is not None]
    quad = [(v, s, t, float(c)) for (v, s, t), c in (pair_costs or {}).items()
            if s != t and (s, v) in pairs and (t, v) in pairs]
    scale = max([abs(w) for w in raw] + [abs(q[3]) for q in quad], default=0) or 1
    span = (sum(abs(w) / scale for w in raw) + sum(abs(q[3]) / scale for q in quad)) or 1
    it = iter(w / scale / span for w in raw)
    linear = {(s, v): (next(it) if v is not None else 2.0) for s, v in pairs}

    def objective(decision):
        chosen = {p for p, b in zip(pairs, decision) if b}
        value = sum(linear[p] for p in chosen)
        value += sum(c / scale / span for v, s, t, c in quad if (s, v) in chosen and (t, v) in chosen)
        return value
    return objective


def independent_check(spec, pairs, decision):
    """決まりを守るかを、QUBO を使わずに判定する。守るなら担当 {車: センサーの組} を返す."""
    chosen = [pair for pair, bit in zip(pairs, decision) if bit]
    per_sensor = {s: [v for (t, v) in chosen if t == s] for s in spec["eligible"]}
    if any(len(options) != 1 for options in per_sensor.values()):
        return None
    if any(v is None for options in per_sensor.values() for v in options) and not spec["allow_unserved"]:
        return None
    assigned = {}
    for s, (v,) in per_sensor.items():
        if v is not None:
            assigned.setdefault(v, set()).add(s)
    unserved = sum(options == [None] for options in per_sensor.values())
    if spec["unserved_count"] is not None and unserved != spec["unserved_count"]:
        return None
    if spec["max_unserved"] is not None and unserved > spec["max_unserved"]:
        return None
    need_spare = 0
    for v, limit in spec["capacities"].items():
        n = len(assigned.get(v, ()))
        extra = spec["spare_capacity"].get(v, 0) if spec["spare_total"] > 0 else 0
        if n > limit + extra:
            return None
        need_spare += n > limit
    if need_spare > spec["spare_total"]:
        return None
    for v, failed in spec["cuts"]:
        if frozenset(assigned.get(v, ())) == frozenset(failed):
            return None
    for v, a, b in spec.get("conflicts", ()):          # v0.5：同じ車に載せてはいけない 2 基
        if {a, b} <= assigned.get(v, set()):
            return None
    return {v: frozenset(s) for v, s in assigned.items()}


def random_spec(rng):
    sensors = ["a", "b", "c"][:rng.randint(1, 3)]
    vehicles = list(range(rng.randint(1, 2)))
    eligible = {s: [v for v in vehicles if rng.random() < 0.75] for s in sensors}
    allow_unserved = rng.random() < 0.7
    spec = dict(
        eligible=eligible, allow_unserved=allow_unserved,
        costs={(s, v): rng.choice([0, 1, 3, 7.5, 20]) for s in sensors for v in vehicles},
        capacities={v: rng.randint(0, 2) for v in vehicles},
        spare_capacity={v: rng.randint(0, 2) for v in vehicles},
        spare_total=rng.randint(0, 2),
        unserved_count=None, max_unserved=None, cuts=[],
    )
    if allow_unserved:
        pick = rng.random()
        if pick < 0.3:
            spec["unserved_count"] = rng.randint(0, len(sensors))
        elif pick < 0.6:
            spec["max_unserved"] = rng.randint(0, len(sensors) - 1)
    if rng.random() < 0.4 and len(sensors) >= 2:   # v0.5：締切に間に合わない 2 基の組
        spec["conflicts"] = {(rng.choice(vehicles), *rng.sample(sensors, 2)) for _ in range(rng.randint(1, 2))}
    if rng.random() < 0.5:   # v0.5：同じ車の 2 基に付く 2 次の代理費用
        spec["pair_costs"] = {(v, s, t): rng.choice([0, 2, 30.5])
                              for v in vehicles for s in sensors for t in sensors if s < t}
    for _ in range(rng.randint(0, 2)):
        v = rng.choice(vehicles)
        options = [s for s in sensors if v in eligible[s]]
        spec["cuts"].append((v, frozenset(rng.sample(options, rng.randint(0, len(options))))))
    return spec


def build(spec):
    return build_assignment_model(
        spec["eligible"], spec["costs"], allow_unserved=spec["allow_unserved"], cuts=spec["cuts"],
        capacities=spec["capacities"], unserved_count=spec["unserved_count"], max_unserved=spec["max_unserved"],
        spare_capacity=spec["spare_capacity"], spare_total=spec["spare_total"],
        pair_costs=spec.get("pair_costs"), conflicts=spec.get("conflicts", ()),
    )


class ExhaustiveQuboTest(unittest.TestCase):
    def test_random_models(self):
        rng = random.Random(303)
        checked = 0
        for case in range(250):
            spec = random_spec(rng)
            problem = build(spec)
            n_bits = len(problem.model.variables)
            if n_bits > 18:
                continue
            objective_of = proxy_weights(spec["costs"], problem.pairs, spec.get("pair_costs"))
            with self.subTest(case=case, spec=spec):
                decisions = list(itertools.product((0, 1), repeat=len(problem.pairs)))
                valid = {d: independent_check(spec, problem.pairs, d) for d in decisions}
                # decode_bits（実装の判定）と、別に書いた判定が一致する
                for d in decisions:
                    self.assertEqual(problem.decode_bits(d), valid[d], d)
                if problem.statically_infeasible:
                    self.assertTrue(all(a is None for a in valid.values()))   # 「無理」と言うなら本当に無理
                    continue
                if not problem.model.variables:
                    continue
                checked += 1
                bits, energy = all_energies(problem)
                best_by_decision = {}
                for row, e in zip(map(tuple, bits), energy):
                    best_by_decision[row] = min(best_by_decision.get(row, np.inf), e)
                objective = {d: objective_of(d) for d in decisions}
                feasible = [d for d in decisions if valid[d] is not None]
                for d in decisions:
                    if valid[d] is not None:   # ①② 罰則 0、エネルギー ＝ 目的
                        self.assertAlmostEqual(best_by_decision[d], objective[d], places=9)
                    else:                      # ① 違反は、補助変数をどう選んでも罰則 ≥ 2（重み 2 以上 × 整数の 2 乗 ≥ 1）
                        self.assertGreaterEqual(best_by_decision[d] - objective[d], 2 - 1e-9, d)
                if not feasible:
                    continue
                best_feasible = min(objective[d] for d in feasible)
                for d in decisions:
                    if valid[d] is None:       # ③ 違反は必ず不利
                        self.assertGreater(best_by_decision[d], best_feasible + 1e-9, d)
                winner = tuple(bits[int(np.argmin(energy))])
                self.assertIsNotNone(valid[winner])                             # ④
                self.assertAlmostEqual(objective[winner], best_feasible, places=9)
        self.assertGreater(checked, 100)

    def test_more_recovery_always_beats_any_proxy_cost(self):
        """未回収 1 基の重み 2 ＞ 代理費用の総変動幅 1：回復数が多い担当ほどエネルギーが低い（目的①が優先）."""
        rng = random.Random(5)
        for case in range(40):
            spec = random_spec(rng)
            spec.update(allow_unserved=True, unserved_count=None, max_unserved=None)
            problem = build(spec)
            objective_of = proxy_weights(spec["costs"], problem.pairs, spec.get("pair_costs"))
            feasible = [d for d in itertools.product((0, 1), repeat=len(problem.pairs))
                        if independent_check(spec, problem.pairs, d) is not None]
            with self.subTest(case=case):
                for d1, d2 in itertools.combinations(feasible, 2):
                    u1 = sum(b for p, b in zip(problem.pairs, d1) if p[1] is None)
                    u2 = sum(b for p, b in zip(problem.pairs, d2) if p[1] is None)
                    if u1 == u2:
                        continue
                    e1, e2 = objective_of(d1), objective_of(d2)
                    self.assertEqual(u1 < u2, e1 < e2)


class SpareAllocationQuboTest(unittest.TestCase):
    def test_two_vehicles_needing_a_spare_with_only_one_spare(self):
        """2 台とも予備が要る担当は、予備 1 個では罰則 ≥ 2。予備 2 個なら罰則 0."""
        for spare_total, allowed in ((1, False), (2, True)):
            spec = dict(eligible={"a": [0], "b": [0], "c": [1], "d": [1]}, allow_unserved=False,
                        costs={("a", 0): 1, ("b", 0): 1, ("c", 1): 1, ("d", 1): 1}, capacities={0: 1, 1: 1},
                        spare_capacity={0: 1, 1: 1}, spare_total=spare_total, unserved_count=None,
                        max_unserved=None, cuts=[])
            problem = build(spec)
            bits, energy = all_energies(problem)
            everyone = tuple(1 for _ in problem.pairs)       # 2 台とも 2 基ずつ担当
            best = min(e for row, e in zip(map(tuple, bits), energy) if row == everyone)
            objective = proxy_weights(spec["costs"], problem.pairs)(everyone)
            with self.subTest(spare_total=spare_total):
                self.assertEqual(problem.decode_bits(everyone) is not None, allowed)
                if allowed:
                    self.assertAlmostEqual(best, objective, places=9)
                else:
                    self.assertGreaterEqual(best - objective, 2 - 1e-9)


class SlackRangeTest(unittest.TestCase):
    def test_bounded_slack_takes_exactly_zero_to_limit(self):
        for limit in range(0, 41):
            generator = VariableGenerator()
            slack = _bounded_slack(generator, limit)
            coefficients = slack.as_dict()
            weights = [coefficients[key] for key in coefficients if len(key) == 1]
            values = {sum(c) for k in range(len(weights) + 1) for c in itertools.combinations(weights, k)}
            with self.subTest(limit=limit):
                self.assertEqual(values, set(range(limit + 1)))   # 0〜limit をちょうど表せる（はみ出さない）

    def test_size_counts_each_kind_of_variable(self):
        spec = dict(eligible={"a": [0], "b": [0], "c": [0]}, allow_unserved=True,
                    costs={("a", 0): 1, ("b", 0): 2, ("c", 0): 3}, capacities={0: 1}, spare_capacity={0: 2},
                    spare_total=1, unserved_count=None, max_unserved=1, cuts=[(0, frozenset({"a"}))])
        problem = build(spec)
        size = problem.size()
        self.assertEqual(size["variables"], 6)          # 担当 3 ＋ 未回収 3
        self.assertEqual(size["spare_variables"], 1)
        # 補助：上限（0〜3 → 2 ビット）＋ 未回収の上限（0〜1 → 1 ビット）＋ カット（0〜2 → 2 ビット）
        self.assertEqual(size["auxiliary"], 5)
        self.assertEqual(len(problem.model.variables), 12)


if __name__ == "__main__":
    unittest.main()

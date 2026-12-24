"""全方式で共通の最大回復数（上界）と理論下界（評価仕様 v1.2 案 §5）.

辞書式の目的「① 最大回復数の確保 → ② その数を保ったまま最後の回復時刻の最小化」を、どの方式でも同じ物差しで
測るため、共通の物理条件（core/physical.py の common-v1）で作った CvrpProblem から次を計算する。
CVRP 型の prepare_cvrp と同じ計算（同じ関数）なので、CVRP 型の値と必ず一致する。

  max_recoverable … 最大フロー（センサー → 担当できる車 → 飛行回数の容量。予備の配分ごと）の最大値。上界
  lower_bound_min … 証明済み下界（飛行回数下界と枠割当最大フロー下界の大きい方。max_recoverable 基を回復するとき）

最大回復数が「証明された」と扱うのは、独立検証済みの実行可能計画がこの上界と同じ数を回復したときだけ
（jobs._finish で判定する）。総数え上げ型の探索の打ち切りは解の範囲を狭めるだけなので、上界・下界はそのまま使える。
"""
from dataclasses import dataclass
from time import perf_counter

from networkx.algorithms.flow import edmonds_karp

from .phase2_cvrp_deadline import _lower_bounds, _spare_sets
from .phase2_cvrp_model import build_base_representatives
from .phase2_maxflow import max_flow_assignment


@dataclass(frozen=True)
class CommonBounds:
    max_recoverable: int
    lower_bound_min: float
    capacity_lower_min: float
    slot_flow_lower_min: float | None
    flow_by_spares: dict
    reachable: int
    seconds: float


def common_bounds(problem):
    """CvrpProblem（共通の物理条件）から、共通の最大回復数（上界）と理論下界を計算する."""
    started = perf_counter()
    bases = build_base_representatives(problem)
    eligible = {s: tuple(v.idx for v in problem.vehicles if s in bases[v.base_id].candidates)
                for s in problem.candidates}
    fleet = problem.cfg.fleet
    flows = {}
    for spares in _spare_sets(problem):
        capacities = {v.idx: fleet.flights_builtin + (fleet.flights_per_spare if v.idx in spares else 0)
                      for v in problem.vehicles}
        assignment = max_flow_assignment(eligible, capacities, flow_func=edmonds_karp)
        flows[tuple(sorted(problem.vehicles[i].vehicle_id for i in spares))] = sum(map(len, assignment.values()))
    count = max(flows.values())
    capacity_bound, slot_bound = _lower_bounds(problem, eligible, count)
    return CommonBounds(
        max_recoverable=count, lower_bound_min=max(capacity_bound, slot_bound or 0.0),
        capacity_lower_min=capacity_bound, slot_flow_lower_min=slot_bound,
        flow_by_spares={'+'.join(k) or 'none': v for k, v in flows.items()},
        reachable=sum(1 for c in problem.candidates.values() if c),
        seconds=perf_counter() - started,
    )

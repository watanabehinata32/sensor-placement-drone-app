"""拠点別代表地点を使う訪問枠モデル。Amplify AE Constraint 用の制約を保持する。"""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, isfinite

import numpy as np
from amplify import ConstraintList, Model, Poly, PolyArray, VariableGenerator, einsum, equal_to, less_equal

from .phase2_cvrp import CvrpProblem, LaunchCandidate, RepresentativeTimes, base_representative_data

TIME_TOLERANCE = 1e-6  # 分
OBJECTIVES = ("feasibility", "sum", "sqsum")


@dataclass(frozen=True)
class BaseRepresentatives:
    candidates: dict[str, LaunchCandidate]
    times: RepresentativeTimes
    recovery_gap_min: np.ndarray  # [s,t] 回復から次の回復までの g


def build_base_representatives(problem: CvrpProblem) -> dict[str, BaseRepresentatives]:
    """同じ拠点に属する車両は同じ a・f・h・d・c・g を共有する。"""
    result = {}
    for base in problem.representative_times.base_ids:
        candidates, times = base_representative_data(problem, base)
        offset = times.recovery_offset_min
        gaps = times.transition_min - offset[:, None] + offset[None, :]
        result[base] = BaseRepresentatives(candidates, times, gaps)
    return result


@dataclass(frozen=True)
class VisitSlots:
    vehicle_id: str
    base_id: str
    data: BaseRepresentatives
    x: PolyArray
    end_min: Poly  # T[v]


@dataclass(frozen=True)
class RecoveryTimeGrid:
    """全車両で共有する最大回復時刻の量子化範囲。"""

    delta: float
    lower_tick: int
    upper_tick: int

    @classmethod
    def from_bounds(cls, lower_min, upper_min, delta):
        if (not all(map(isfinite, (lower_min, upper_min, delta))) or delta <= 0
                or min(lower_min, upper_min) < 0 or lower_min > upper_min + TIME_TOLERANCE):
            raise ValueError("最大回復時刻の上下界または量子化幅が不正です")
        # 小数の分刻みで、例として 2.1 / 0.3 が丸めで 7 を超えることを防ぐ。
        step = Fraction(str(delta))
        lower = ceil(Fraction(str(lower_min)) / step)
        upper = ceil(Fraction(str(max(lower_min, upper_min))) / step)
        return cls(delta, lower, upper)

    @property
    def max_offset(self):
        return self.upper_tick - self.lower_tick

    @property
    def bit_count(self):
        return self.max_offset.bit_length()

    def minutes(self, ticks):
        return float(Fraction(str(self.delta)) * ticks)

    def decode(self, time_bits):
        if time_bits is None and self.bit_count == 0:
            return self.minutes(self.lower_tick)
        bits = np.asarray(time_bits)
        if bits.shape != (self.bit_count,) or not np.isin(bits, (0, 1)).all():
            raise ValueError("最大回復時刻のビット値が不正です")
        offset = sum(int(bit) << i for i, bit in enumerate(bits))
        if offset > self.max_offset:
            raise ValueError("最大回復時刻のビット値が表現範囲を超えています")
        return self.minutes(self.lower_tick + offset)


@dataclass(frozen=True)
class DeadlineModel:
    model: Model
    vehicles: tuple[VisitSlots, ...]
    recovery_count: int
    deadline_min: float
    time_grid: RecoveryTimeGrid | None = None
    time_bits: PolyArray | None = None
    square_grid: "SquareSumGrid | None" = None
    square_bits: tuple[PolyArray, ...] = ()

    def decode(self, values):
        """SDKのビット値から車両ID別の巡回順序を復元する。"""
        return self.decode_with_time(values)[0]

    def decode_with_time(self, values):
        """SDKのビット値から車両ID別の巡回順序を復元し、制約を再確認する。"""
        bits = {v.vehicle_id: v.x.evaluate(values, 0) for v in self.vehicles}
        time_bits = self.time_bits.evaluate(values, 0) if self.time_bits is not None else None
        limit = self.time_grid.decode(time_bits) if self.time_grid is not None else self.deadline_min
        orders = self._decode_visit_bits(bits, limit)
        for v in self.vehicles:
            recovery = self.representative_recovery(v, orders[v.vehicle_id])
            if abs(v.end_min.evaluate(values, 0) - recovery) > TIME_TOLERANCE:
                raise ValueError("T[v] とデコードした代表地点の回復時刻が一致しません")
        return orders, limit if self.time_grid is not None else None

    def decode_bits(self, bits_by_vehicle, *, time_bits=None):
        """1枠1基、連続枠、重複、N*、到達可能性、回復時刻上限をチェックする。"""
        limit = self.time_grid.decode(time_bits) if self.time_grid is not None else self.deadline_min
        return self._decode_visit_bits(bits_by_vehicle, limit)

    def _decode_visit_bits(self, bits_by_vehicle, limit):
        if bits_by_vehicle.keys() != {v.vehicle_id for v in self.vehicles}:
            raise ValueError("車両IDが一致しません")
        orders = {}
        seen = set()
        for v in self.vehicles:
            bits = np.asarray(bits_by_vehicle[v.vehicle_id])
            if bits.shape != v.x.shape or not np.isin(bits, (0, 1)).all():
                raise ValueError("飛行枠の形状またはビット値が不正です")
            occupied = bits.sum(axis=1)
            if (occupied > 1).any() or (occupied[1:] > occupied[:-1]).any():
                raise ValueError("飛行枠に複数基または途中の空き枠があります")
            order = tuple(v.data.times.sensor_ids[s] for _, s in np.argwhere(bits == 1))
            if len(set(order)) != len(order) or seen.intersection(order):
                raise ValueError("センサーが重複しています")
            recovery = self.representative_recovery(v, order)
            if not isfinite(recovery) or recovery > limit + TIME_TOLERANCE:
                raise ValueError("代表地点では締切までに回復・帰着可能な巡回ができません")
            orders[v.vehicle_id] = order
            seen.update(order)
        if len(seen) != self.recovery_count:
            raise ValueError("指定した回復数と一致しません")
        return orders

    @staticmethod
    def representative_recovery(vehicle, order):
        return representative_recovery(vehicle.data, order)

    def size(self):
        """目的と全制約の多項式の出現項数。同じ結合が複数式に出ればそれぞれ数える。"""
        expressions = [self.model.objective] + [c.conditional[0] for c in self.model.constraints]
        linear = quadratic = 0
        for poly in expressions:
            for key in poly.as_dict():
                if len(key) == 1:
                    linear += 1
                elif len(key) == 2:
                    quadratic += 1
        square = sum(bits.size for bits in self.square_bits)
        return dict(variables=sum(v.x.size for v in self.vehicles) + (self.time_grid.bit_count if self.time_grid else 0)
                    + square, linear_terms=linear, quadratic_terms=quadratic, constraints=len(self.model.constraints),
                    auxiliary_variables=square)


def representative_recovery(data, order, index=None):
    """a+h に g を加算した最後の回復時刻。未使用車は0分。"""
    if not order:
        return 0.0
    times = data.times
    if index is None:
        index = {sensor: i for i, sensor in enumerate(times.sensor_ids)}
    route = [index[sensor] for sensor in order]
    first = route[0]
    end = times.first_launch_min[0, first] + times.recovery_offset_min[first]
    return float(end + sum(data.recovery_gap_min[s, t] for s, t in zip(route, route[1:])))


@dataclass(frozen=True)
class SquareSumGrid:
    """2乗和目的の車両別補助変数 τ[v] の量子化。

    τ[v] = delta × Σ_k 2^k b[v,k]（k = 0..bit_count-1）。upper_tick = ceil(D / delta) とし、
    bit_count は upper_tick を表せる最小のビット数。τ[v] の表現範囲の最大は delta × (2^bit_count - 1) ≥ D なので、
    締切 T[v] ≤ D を満たす任意の巡回に対し T[v] ≤ τ[v] を満たす τ[v] が必ず存在する（締切判定は量子化で変わらない）。
    """

    delta: float
    deadline_min: float
    upper_tick: int
    scale_min: float  # 目的の正規化 Σ τ[v]² / scale_min（scale_min = D。D = 0 のときは 1）

    @classmethod
    def from_deadline(cls, deadline_min, delta):
        if not isfinite(delta) or delta <= 0:
            raise ValueError("2乗和の量子化幅が不正です")
        step = Fraction(str(delta))
        upper = ceil(Fraction(str(deadline_min)) / step)
        return cls(delta, deadline_min, upper, deadline_min if deadline_min > 0 else 1.0)

    @property
    def bit_count(self):
        return self.upper_tick.bit_length()

    def minutes(self, ticks):
        return float(Fraction(str(self.delta)) * ticks)


def _square_sum_objective(vehicles, grid, generator, constraints):
    """各車に τ[v] を作り、T[v] - τ[v] ≤ 0 を加え、Σ τ[v]² / scale を返す（二次）。"""
    objective = Poly()
    bits_by_vehicle = []
    for v in vehicles:
        if not v.x.size or not grid.bit_count:
            # 未使用車は T[v] = 0。D = 0 では締切制約が T[v] ≤ 0 を課すので τ は不要。
            continue
        bits = generator.array("Binary", shape=(grid.bit_count,), name=f"tau_{v.vehicle_id}")
        ticks = sum(((1 << k) * bit for k, bit in enumerate(bits)), Poly())
        tau = grid.delta * ticks
        constraints.append(less_equal(v.end_min - tau, 0))
        objective += tau * tau / grid.scale_min
        bits_by_vehicle.append(bits)
    return objective, tuple(bits_by_vehicle)


@dataclass(frozen=True)
class VisitScope:
    vehicle_ids: tuple[str, ...]
    sensor_ids: tuple[str, ...]


def _restrict_base(data, sensors):
    times = data.times
    indices = np.array([i for i, sensor in enumerate(times.sensor_ids) if sensor in sensors], dtype=int)
    pairs = np.ix_(indices, indices)
    ids = tuple(times.sensor_ids[i] for i in indices)
    selected = replace(times, sensor_ids=ids,
                       drive_from_base_min=times.drive_from_base_min[:, indices],
                       first_launch_min=times.first_launch_min[:, indices],
                       drive_between_min=times.drive_between_min[pairs],
                       transition_min=times.transition_min[pairs],
                       flight_min=times.flight_min[indices],
                       recovery_offset_min=times.recovery_offset_min[indices],
                       drive_to_base_min=times.drive_to_base_min[indices],
                       launch_to_return_min=times.launch_to_return_min[indices])
    return BaseRepresentatives({sensor: data.candidates[sensor] for sensor in ids}, selected,
                               data.recovery_gap_min[pairs])


def build_deadline_model(problem: CvrpProblem, bases: dict[str, BaseRepresentatives], capacities,
                         recovery_count: int, deadline_min: float, *, objective="feasibility", scope: VisitScope | None = None,
                         square_delta_min: float = 1.0) -> DeadlineModel:
    """予備配分と D を固定して x[v,i,s]、T[v]、Constraint モデルを作る。

    objective: feasibility（目的なし）、sum（Σ T[v]）、sqsum（Σ τ[v]² / D、T[v] ≤ τ[v]。τ は square_delta_min 刻み）。
    いずれも締切 T[v] ≤ D と回復数の等式は同じ。square_delta_min は sqsum のときだけ使う。
    """
    if objective not in OBJECTIVES:
        raise ValueError("objective は feasibility・sum・sqsum のいずれかを指定してください")
    if not isfinite(deadline_min) or deadline_min < 0 or recovery_count < 0:
        raise ValueError("締切または回復数が不正です")

    generator = VariableGenerator()
    constraints = ConstraintList()
    vehicles, sensors = problem.vehicles, problem.candidates
    if scope is not None:
        vehicle_ids, sensor_ids = set(scope.vehicle_ids), set(scope.sensor_ids)
        vehicles = tuple(v for v in vehicles if v.vehicle_id in vehicle_ids)
        if len(vehicles) != len(scope.vehicle_ids) or len(sensor_ids) != len(scope.sensor_ids):
            raise ValueError("部分問題の車両またはセンサーが重複しているか不明です")
        if not sensor_ids.issubset(sensors) or recovery_count > len(sensor_ids):
            raise ValueError("部分問題のセンサーまたは回復数が不正です")
        sensors = tuple(s for s in sensors if s in sensor_ids)
        bases = {base: _restrict_base(bases[base], sensor_ids) for base in {v.base_id for v in vehicles}}
    vehicles, total_time = _build_visit_slots(vehicles, sensors, bases, capacities, recovery_count,
                                               deadline_min, generator, constraints)
    if objective == "sqsum":
        grid = SquareSumGrid.from_deadline(deadline_min, square_delta_min)
        square, bits = _square_sum_objective(vehicles, grid, generator, constraints)
        return DeadlineModel(Model(square, constraints), vehicles, recovery_count, deadline_min,
                             square_grid=grid, square_bits=bits)
    model = Model(total_time if objective == "sum" else Poly(), constraints)
    return DeadlineModel(model, vehicles, recovery_count, deadline_min)


def build_direct_model(problem: CvrpProblem, bases: dict[str, BaseRepresentatives], capacities,
                       recovery_count: int, lower_min: float, upper_min: float, *, delta=1.0) -> DeadlineModel:
    """代表地点での最大回復時刻 T を最小化する Constraint モデルを作る。"""
    if recovery_count < 0:
        raise ValueError("回復数が不正です")
    grid = RecoveryTimeGrid.from_bounds(lower_min, upper_min, delta)
    generator = VariableGenerator()
    constraints = ConstraintList()
    time_bits = None
    objective = Poly(grid.minutes(grid.lower_tick))
    if grid.bit_count:
        time_bits = generator.array("Binary", shape=(grid.bit_count,), name="recovery_time")
        offset = sum(((1 << i) * bit for i, bit in enumerate(time_bits)), Poly())
        objective += grid.delta * offset
        constraints.append(less_equal(offset, grid.max_offset))
    vehicles, _ = _build_visit_slots(problem.vehicles, problem.candidates, bases, capacities, recovery_count,
                                     objective, generator, constraints)
    return DeadlineModel(Model(objective, constraints), vehicles, recovery_count,
                         grid.minutes(grid.upper_tick), grid, time_bits)


def _build_visit_slots(fleet, sensors, bases, capacities, recovery_count, time_limit, generator, constraints):
    totals = {s: Poly() for s in sensors}
    total_time = Poly()
    vehicles = []
    for vehicle in fleet:
        data = bases[vehicle.base_id]
        times = data.times
        slots = min(capacities[vehicle.idx], recovery_count) if times.sensor_ids else 0
        x = generator.array("Binary", shape=(slots, len(times.sensor_ids)), name=vehicle.vehicle_id)
        end = Poly()
        if slots:
            occupied = x.sum(axis=1)
            for i in range(slots):
                constraints.append(less_equal(occupied[i], 1))
                if i + 1 < slots:
                    constraints.append(less_equal(occupied[i + 1] - occupied[i], 0))
            assigned = x.sum(axis=0)
            for j, sensor in enumerate(times.sensor_ids):
                totals[sensor] += assigned[j]

            end = ((times.first_launch_min[0] + times.recovery_offset_min) * x[0]).sum()
            if slots > 1:
                gaps = data.recovery_gap_min
                finite = np.isfinite(gaps)
                end += einsum("is,st,it->", x[:-1], np.where(finite, gaps, 0), x[1:])
                # Binary の積はすべて非負。和を0にすれば各到達不能遷移が禁止される。
                if not finite.all():
                    for i in range(slots - 1):
                        banned = einsum("s,st,t->", x[i], (~finite).astype(float), x[i + 1])
                        constraints.append(equal_to(banned, 0))
            recovery_constraint = (less_equal(end - time_limit, 0) if isinstance(time_limit, Poly)
                                   else less_equal(end, time_limit))
            constraints.append(recovery_constraint)
            total_time += end
        vehicles.append(VisitSlots(vehicle.vehicle_id, vehicle.base_id, data, x, end))

    for assigned in totals.values():
        if assigned.variables:
            constraints.append(less_equal(assigned, 1))
    if recovery_count:
        constraints.append(equal_to(sum(totals.values(), Poly()), recovery_count))
    return tuple(vehicles), total_time

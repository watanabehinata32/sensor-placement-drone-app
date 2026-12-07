"""Amplify AE v1 Constraint クライアントと、二次不等式の疎通確認。"""
from dataclasses import dataclass

from amplify import AmplifyAEClient, ConstraintList, Model, Poly, VariableGenerator, equal_to, less_equal, solve

from .solvers import make_amplify_client


@dataclass(frozen=True)
class AnnealingResult:
    orders: tuple[dict[str, tuple[str, ...]], ...] = ()
    returned: int = 0
    rejected: int = 0
    execution_seconds: float | None = None
    queue_seconds: float | None = None
    response_seconds: float | None = None
    engine_version: str | None = None


def _constraint_client(token, time_limit_ms):
    if not 1 <= time_limit_ms <= 10_000:
        raise ValueError("Amplify の実行時間は1〜10000 msで指定してください")
    client = make_amplify_client(token, time_limit_ms)
    client.solver = "Constraint"
    return client


def _smoke_model():
    x = VariableGenerator().array("Binary", 3)
    constraints = ConstraintList([equal_to(x.sum(), 2), less_equal(x[0] * x[1], 0.5)])
    return x, Model(Poly(), constraints)


def check_constraint_sdk():
    """SDK内で変換し、制約が二次のまま保たれ、変数が増えないことを確かめる。"""
    _, model = _smoke_model()
    converted, _ = model.to_intermediate_model(AmplifyAEClient().acceptable_degrees)
    return dict(variables=len(converted.variables), constraints=len(converted.constraints),
                quadratic_inequalities=sum(
                    c.conditional[0].degree() == 2 and str(c.conditional[1]) == "LE"
                    for c in converted.constraints
                ))


def check_constraint_account(token, time_limit_ms=1000):
    """実アカウントで二次不等式を含む小問題を解き、返却ビットも検証する。"""
    if not token:
        return "TOKEN_MISSING"
    x, model = _smoke_model()
    result = solve(model, _constraint_client(token, time_limit_ms), filter_solution=False)
    for solution in result:
        bits = x.evaluate(solution.values, 0)
        if bits.sum() == 2 and bits[0] * bits[1] == 0:
            return "SUCCESS"
    return "NOT_FOUND"


def _seconds(value):
    return value.total_seconds() if value is not None else None


class AmplifyDeadlineSolver:
    """1回の求解を行い、制約を再検査した巡回順序と時間情報を返す。"""

    def __init__(self, token):
        if not token:
            raise ValueError("AMPLIFY_TOKEN が設定されていません")
        self._token = token

    def __call__(self, problem, time_limit_ms) -> AnnealingResult:
        client = _constraint_client(self._token, time_limit_ms)
        result = solve(problem.model, client, filter_solution=False)
        plans = []
        seen = set()
        returned = rejected = 0
        for solution in result:
            returned += 1
            try:
                orders = problem.decode(solution.values)
            except ValueError:
                rejected += 1
                continue
            key = tuple(orders.items())
            if key not in seen:
                seen.add(key)
                plans.append(orders)
        response = getattr(result, "client_result", None)
        return AnnealingResult(
            tuple(plans), returned, rejected,
            _seconds(getattr(response, "execution_time_ms", None)),
            _seconds(getattr(response, "queue_time_ms", None)),
            _seconds(getattr(result, "response_time", None)),
            getattr(response, "version", None),
        )

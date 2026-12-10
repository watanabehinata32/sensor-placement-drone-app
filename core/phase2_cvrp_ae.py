"""Amplify AE v1 Constraint クライアントと、二次不等式の疎通確認。"""
from dataclasses import dataclass
from multiprocessing import get_context
from time import perf_counter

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
    solver_times_min: tuple[float, ...] = ()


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
        plans = {}
        returned = rejected = 0
        for solution in result:
            returned += 1
            try:
                orders, time_min = problem.decode_with_time(solution.values)
            except ValueError:
                rejected += 1
                continue
            key = tuple(orders.items())
            if key not in plans or (time_min is not None and time_min < plans[key][1]):
                plans[key] = orders, time_min
        response = getattr(result, "client_result", None)
        return AnnealingResult(
            tuple(orders for orders, _ in plans.values()), returned, rejected,
            _seconds(getattr(response, "execution_time_ms", None)),
            _seconds(getattr(response, "queue_time_ms", None)),
            _seconds(getattr(result, "response_time", None)),
            getattr(response, "version", None),
            tuple(t for _, t in plans.values() if t is not None),
        )


def _error_category(exc):
    message = str(exc).casefold()
    for category, indicators in (
        ("AUTHENTICATION", ("http 401", "http 403", "unauthorized", "invalid token", "authentication")),
        ("RATE_OR_QUOTA", ("http 429", "rate limit", "too many requests", "quota")),
        ("CONNECTION", ("timeout", "timed out", "connection", "ssl", "network", "http 503", "http 504")),
        ("MODEL", ("constraint", "problem size", "variable limit", "unsupported degree")),
    ):
        if any(indicator in message for indicator in indicators):
            return category
    return "UNCLASSIFIED"


def _solve_in_worker(connection, solver, problem, bases):
    # AmplifyのネイティブModelはプロセス間でシリアライズできない。
    from .phase2_cvrp_model import build_deadline_model, build_direct_model

    with connection:
        while True:
            try:
                capacities, count, deadline, objective, solver_ms, end_at, direct_bounds, scope = connection.recv()
            except EOFError:
                return
            model_seconds = actual_ms = None
            try:
                start = perf_counter()
                if direct_bounds is None:
                    model = build_deadline_model(problem, bases, capacities, count, deadline,
                                                 objective=objective, scope=scope)
                else:
                    lower, upper, delta = direct_bounds
                    model = build_direct_model(problem, bases, capacities, count, lower, upper, delta=delta)
                model_seconds = perf_counter() - start
                remaining_ms = int((end_at - perf_counter()) * 1000)
                if remaining_ms < 1:
                    connection.send((None, None, model_seconds, 0, None))
                    continue
                actual_ms = min(solver_ms, remaining_ms)
                result = solver(model, actual_ms)
            except Exception as exc:
                connection.send((None, type(exc).__name__, model_seconds, actual_ms, _error_category(exc)))
            else:
                connection.send((result, None, model_seconds, actual_ms, None))


class IsolatedAmplifySession:
    """ネイティブSDKの実行を分離し、親プロセスの待機を終了できるようにする。"""

    def __init__(self, solver, problem, bases):
        self._context = get_context("spawn")
        self._args = solver, problem, bases
        self._connection = None
        self._process = None
        self.request_in_flight = False

    def _start(self):
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_solve_in_worker, args=(child, *self._args), daemon=True)
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._connection = parent
        self._process = process

    def solve(self, capacities, count, deadline, objective, solver_ms, end_at, *, direct_bounds=None, scope=None):
        if self._connection is None:
            self._start()
        remaining = end_at - perf_counter()
        if remaining < 0.001:
            raise TimeoutError
        self._connection.send((capacities, count, deadline, objective, solver_ms, end_at, direct_bounds, scope))
        self.request_in_flight = True
        if not self._connection.poll(max(0, end_at - perf_counter())):
            raise TimeoutError
        reply = self._connection.recv()
        self.request_in_flight = False
        return reply

    def close(self):
        if self._connection is None:
            return
        self._connection.close()
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(timeout=0.05)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=0.05)
        if self._process.exitcode is not None:
            self._process.close()

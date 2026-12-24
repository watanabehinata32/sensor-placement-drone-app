"""Phase 2 の 1 回の求解を、サーバー本体とは別のプロセスで行う.

別プロセスにする理由
  - 長い求解（CPU を使い続ける古典探索）で Web サーバーの応答が止まらないようにする
  - 中断のとき、計算用プロセスを止めればローカルの待機を確実に打ち切れる

アルゴリズム（core/）は変更しない。ここでは既存の関数を既存の実験設定どおりに呼び、外側から次の 3 つだけを観測する。
  1. 独立検証器（verify_cvrp_routes・担当割当型の _validate_routes・ルート選択の結果）を通った計画のうち最良のもの
  2. Amplify AE の呼び出し（投入・応答・実行中か）
  3. 処理段階の文字列
観測用の関数は元の関数を呼んで結果をそのまま返し、比較と記録しかしない（探索の判断には使わない）。
観測した最良計画は、中断したときに保持する検証済み最良解としてサーバー本体へ送る（本体で再度、独立検証する）。
"""
import os

# 比較実験（tools/run_cvrp_parallel.py）と同じく、古典計算のライブラリスレッドを 1 本にそろえる。numpy を読む前に設定する
THREAD_LIMITS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                 'NUMEXPR_NUM_THREADS')
for _key in THREAD_LIMITS:
    os.environ[_key] = '1'

import math  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from dataclasses import asdict  # noqa: E402
from time import perf_counter  # noqa: E402

TOLERANCE = 1e-6


def na(reason='計測対象外'):
    """数値を出せない項目（画面では 0 ではなく理由を出す）."""
    return dict(na=reason)


NOT_APPLICABLE = '計測対象外'
NOT_MEASURED = '未計測'


# ============================================================
# 観測（親プロセスへの通知）
# ============================================================
class Monitor:
    def __init__(self, conn, started):
        self.conn = conn
        self.started = started
        self.lock = threading.Lock()
        self.best_value = None          # (回復数, -最後の回復時刻)
        self.events = []                # 最良の更新 [(経過秒, 最後の回復時刻, 回復数, AE 呼び出し番号, 段階)]
        self.ae = dict(calls=0, replies=0, errors=0, in_flight=False, in_flight_since=None, solver_ms=None,
                       last_submit_at=None)
        self.search_phase = False       # 最初の AE 投入より後か
        self.search_stage = None        # 最初の AE 投入で切り替える段階の文字列
        self.patches = []

    def elapsed(self):
        return perf_counter() - self.started

    def send(self, *message):
        try:
            with self.lock:
                self.conn.send(message)
        except (OSError, ValueError):
            pass

    def stage(self, text):
        self.send('stage', str(text), self.elapsed())

    def _ae_changed(self):
        self.send('ae', dict(self.ae), self.elapsed())

    def ae_submit(self, solver_ms):
        self.ae.update(calls=self.ae['calls'] + 1, in_flight=True, in_flight_since=self.elapsed(),
                       solver_ms=solver_ms, last_submit_at=self.elapsed())
        if not self.search_phase:
            self.search_phase = True
            if self.search_stage:
                self.stage(self.search_stage)
        self._ae_changed()

    def ae_reply(self, error=False):
        self.ae.update(replies=self.ae['replies'] + (0 if error else 1), errors=self.ae['errors'] + bool(error),
                       in_flight=False, in_flight_since=None)
        self._ae_changed()

    def ae_abandon(self):
        if self.ae['in_flight']:
            self.ae.update(in_flight=False, in_flight_since=None)
            self._ae_changed()

    def offer(self, recovered, recovery_min, plan_factory):
        """検証済みの計画を受け取り、これまでより良ければ記録して親へ送る（計画の組み立ては良いときだけ）."""
        value = (recovered, -recovery_min)
        if self.best_value is not None and value <= (self.best_value[0], self.best_value[1] + TOLERANCE):
            return
        try:
            plan = plan_factory()
        except Exception:      # 観測の失敗で探索を止めない
            return
        improved_from = self.best_value
        self.best_value = value
        event = dict(t=self.elapsed(), recovery_min=recovery_min, recovered=recovered,
                     ae_call=self.ae['calls'], search_phase=self.search_phase,
                     improvement=improved_from is not None)
        self.events.append(event)
        self.send('best', dict(event, plan=plan), self.elapsed())

    def patch(self, owner, name, wrapper):
        original = getattr(owner, name)
        setattr(owner, name, wrapper(original))
        self.patches.append((owner, name, original))


# ------------------------------------------------------------
# CVRP 型の観測
# ------------------------------------------------------------
def cvrp_plan_compact(routes, spares, problem):
    """CVRP の計画（車両 ID → FixedOrderResult）を、プロセス間で送れる形にする."""
    by_idx = {v.idx: v.vehicle_id for v in problem.vehicles}
    return dict(kind='cvrp', spares=sorted(by_idx[i] for i in spares), vehicles={
        vehicle_id: dict(base_id=route.base_id, last_recovery_min=route.last_recovery_min, return_min=route.return_min,
                         stops=[[s.candidate.sensor_id, s.candidate.launch_id, s.launch_min, s.recovery_min,
                                 s.landing_min] for s in route.stops])
        for vehicle_id, route in routes.items()})


def install_cvrp(mon):
    import core.phase2_cvrp_ae as ae
    import core.phase2_cvrp_deadline as deadline
    import core.phase2_cvrp_local as local

    def verify_wrapper(original):
        def verify(problem, routes, spares, expected_count, *args, **kwargs):
            violations, result = original(problem, routes, spares, expected_count, *args, **kwargs)
            if not violations and result is not None:
                mon.offer(expected_count, float(result['makespan_recovery']),
                          lambda: cvrp_plan_compact(routes, spares, problem))
            return violations, result
        return verify

    mon.patch(deadline, 'verify_cvrp_routes', verify_wrapper)
    mon.patch(local, 'verify_cvrp_routes', verify_wrapper)

    def submit_wrapper(original):
        def submit(self, capacities, count, deadline_min, objective, solver_ms, end_at, **kwargs):
            out = original(self, capacities, count, deadline_min, objective, solver_ms, end_at, **kwargs)
            mon.ae_submit(solver_ms)
            return out
        return submit

    def poll_wrapper(original):
        def poll_response(self, timeout=0.0):
            reply = original(self, timeout)
            if reply is not None:
                mon.ae_reply(error=reply.error_type is not None or reply.answer is None)
            return reply
        return poll_response

    def close_wrapper(original):
        def close(self):
            if self.request_in_flight:
                mon.ae_abandon()
            return original(self)
        return close

    def prepare_wrapper(original):
        def prepare_cvrp(problem, settings):
            prepared = original(problem, settings)
            # 最大回復数（上界）と証明済み下界は準備の段階で決まる。中断しても記録に残せるよう先に送る
            mon.send('bounds', _bounds_cvrp(prepared.count, None, prepared.lower, prepared.capacity_bound,
                                            prepared.slot_bound), mon.elapsed())
            return prepared
        return prepare_cvrp

    import core.phase2_cvrp_hybrid as cvrp_hybrid
    mon.patch(deadline, 'prepare_cvrp', prepare_wrapper)
    mon.patch(cvrp_hybrid, 'prepare_cvrp', prepare_wrapper)

    mon.patch(ae.IsolatedAmplifySession, 'submit', submit_wrapper)
    mon.patch(ae.IsolatedAmplifySession, 'poll_response', poll_wrapper)
    mon.patch(ae.IsolatedAmplifySession, 'close', close_wrapper)


# ------------------------------------------------------------
# 総数え上げ型・担当割当型の観測（Amplify の solve と、検証の関数）
# ------------------------------------------------------------
class AmplifyCallLog:
    def __init__(self):
        self.calls = []

    def summary(self):
        def total(key):
            values = [c[key] for c in self.calls if c.get(key) is not None]
            return sum(values) if values else None
        return dict(calls=len(self.calls), wall_seconds=total('wall_seconds'),
                    execution_seconds=total('execution_seconds'), queue_seconds=total('queue_seconds'),
                    max_variables=max((c['variables'] for c in self.calls if c.get('variables') is not None), default=None),
                    max_constraints=max((c['constraints'] for c in self.calls if c.get('constraints') is not None),
                                        default=None))


def _seconds(value):
    try:
        return value.total_seconds()
    except AttributeError:
        return None


def solve_wrapper_factory(mon, log):
    def wrapper(original):
        def solve(model, client, *args, **kwargs):
            entry = dict(variables=None, constraints=None)
            try:
                entry['variables'] = len(model.variables)
            except Exception:
                pass
            try:
                # Model なら Amplify の制約の数。Poly（罰則を目的に足した QUBO）なら Amplify の制約は 0
                entry['constraints'] = len(model.constraints) if hasattr(model, 'constraints') else 0
            except Exception:
                pass
            limit = getattr(getattr(client, 'parameters', None), 'time_limit_ms', None)
            limit_ms = _seconds(limit) * 1000 if _seconds(limit) is not None else limit
            mon.ae_submit(limit_ms)
            start = perf_counter()
            try:
                result = original(model, client, *args, **kwargs)
            except Exception as exc:
                from core.phase2_cvrp_ae import _error_category
                entry['wall_seconds'] = perf_counter() - start
                entry['error'] = True
                entry['status'] = 'BACKEND_ERROR'
                entry['error_type'] = type(exc).__name__
                entry['error_category'] = _error_category(exc)
                entry['error_message'] = str(exc)[:300]
                log.calls.append(entry)
                mon.ae_reply(error=True)
                raise
            entry['wall_seconds'] = perf_counter() - start
            entry['execution_seconds'] = _seconds(getattr(result, 'execution_time', None))
            client_result = getattr(result, 'client_result', None)
            entry['queue_seconds'] = _seconds(getattr(client_result, 'queue_time_ms', None)) if client_result else None
            entry['response_seconds'] = _seconds(getattr(result, 'response_time', None))
            entry['engine_version'] = getattr(client_result, 'version', None) if client_result else None
            entry['solver_limit_ms'] = limit_ms
            log.calls.append(entry)
            mon.ae_reply()
            return result
        return solve
    return wrapper


def instance_plan_compact(inst, routes, spares):
    return dict(kind='instance', spares=sorted(inst.vehicles[v].vehicle_id for v in spares),
                routes={inst.vehicles[v].vehicle_id: [inst.flights[f].flight_id for f in route]
                        for v, route in routes.items()})


# ============================================================
# 方式ごとの実行
# ============================================================
def _token(required):
    from server.settings import amplify_token
    token = amplify_token()
    if required and not token:
        raise ValueError('Amplify のトークンが設定されていません（.env の AMPLIFY_TOKEN）。AE を使う方式は実行できません')
    return token


def _bounds_cvrp(count, proven, lower, capacity_bound=None, slot_bound=None):
    return dict(max_recoverable=count, max_recoverable_proven=proven,
                max_recoverable_note='最大フロー（緩和問題）による上界。検証済み計画がこの数を回復したときだけ最大と証明',
                lower_bound_min=lower, lower_bound_kind='証明済み下界（飛行回数下界と枠割当最大フロー下界の大きい方）',
                capacity_lower_min=capacity_bound, slot_flow_lower_min=slot_bound)


def _cvrp_call_metrics(calls):
    dispatched = [c for c in calls if 'solver_limit_ms' in c and c.get('remote_job_status') != 'NOT_DISPATCHED']
    replies = [c for c in calls if 'returned' in c]

    def total(key):
        values = [c[key] for c in calls if c.get(key) is not None]
        return sum(values) if values else None
    sizes = [c['size'] for c in calls if isinstance(c.get('size'), dict)]
    return dict(
        anneal_calls=len(dispatched), anneal_replies=len(replies),
        anneal_valid_replies=sum(1 for c in replies if (c.get('verified') or 0) + (c.get('reused_verified') or 0) > 0
                                 or (c.get('direct_verified') or 0) > 0),
        backend_errors=sum(1 for c in calls if c.get('status') == 'BACKEND_ERROR'),
        error_types=sorted({c.get('error_category') or c.get('error_type') for c in calls
                            if c.get('status') == 'BACKEND_ERROR'} - {None}),
        execution_seconds=total('execution_seconds'), queue_seconds=total('queue_seconds'),
        max_variables=max((s['variables'] for s in sizes), default=None),
        max_constraints=max((s['constraints'] for s in sizes), default=None),
        variables_by_call=[s['variables'] for s in sizes],
    )


def _ae_failure_text(metrics, source_is_classical):
    if metrics['anneal_calls'] == 0:
        return 'AE を一度も呼び出していません（探索時間内に投入できなかった、または下界に到達済み）'
    if metrics['anneal_replies'] == 0:
        return 'AE から応答を受け取れませんでした（全呼び出しが失敗または時間切れ）'
    if metrics['backend_errors'] and source_is_classical:
        return f'AE の呼び出しに失敗がありました（{metrics["backend_errors"]} 回）'
    return None


def sum_objective(params):
    """CVRP の sum 系（CVRP・sum／部分問題型／並行探索型）の AE 目的。time_power=2 なら 2 乗和、既定は従来の 1 乗和."""
    return 'sqsum' if params.get('time_power') == 2 else 'sum'


def cvrp_candidates(problem):
    """CVRP 型の候補数（間引き前＝共通の物理条件で届く組、間引き後＝拠点ごとの代表地点）."""
    from core.phase2_cvrp_model import build_base_representatives
    bases = build_base_representatives(problem)
    return dict(
        sensor_launch_pairs=sum(len(c) for c in problem.candidates.values()),
        launch_points_used=len({p.launch_id for c in problem.candidates.values() for p in c}),
        representatives_by_base={b: len(d.candidates) for b, d in bases.items()},
        note='間引き前＝共通の物理条件で届く（センサー, 離陸点）の組（DP の再最適化はこの全候補を使う）。'
             '間引き後＝拠点ごとに 1 基 1 か所の代表地点（訪問枠モデルと最大フローが使う。CVRP 型の特徴）',
    )


def run_cvrp_deadline(job, mon):
    from core.phase2_cvrp_ae import AmplifyDeadlineSolver
    from core.phase2_cvrp_deadline import SearchSettings, solve_deadline_cvrp
    from core.phase2_cvrp_direct import solve_direct_cvrp
    from server import data
    from server.methods import METHOD_BY_ID

    method, p = METHOD_BY_ID[job['method']], job['params']
    solver = AmplifyDeadlineSolver(_token(True))
    mon.stage('前処理（離陸候補・代表行列）')
    t0 = perf_counter()
    problem = data.cvrp_problem(job['conditions'])
    preprocessing = perf_counter() - t0
    install_cvrp(mon)
    direct = job['method'] == 'cvrp_direct'
    search_seconds = remaining_seconds(job, mon, p['search_seconds'])   # 共通の制限時間の残りで頭打ち
    if direct:
        settings = SearchSettings('feasibility', search_seconds=search_seconds, solver_ms=p['solver_ms'])
        mon.search_stage = '直接最小化（Amplify AE）'
    else:
        objective = sum_objective(p) if method['objective'] == 'sum' else method['objective']
        settings = SearchSettings(objective, p['max_deadlines'], p['retries'], search_seconds,
                                  p['solver_ms'], p['resolution_min'], square_delta_min=p.get('square_delta_min', 1.0))
        mon.search_stage = f'締切探索（Amplify AE・{objective}）'
    mon.stage('最大フロー・古典初期計画・下界')
    if direct:
        outcome = solve_direct_cvrp(problem, settings=settings, solver=solver, delta=p['delta_min'])
    else:
        outcome = solve_deadline_cvrp(problem, settings=settings, solver=solver)
    solve_wall = perf_counter() - t0
    calls = [c for a in outcome.allocations for c in a.calls]
    metrics = _cvrp_call_metrics(calls)
    s = outcome.seconds
    best, initial = outcome.best.refined, outcome.initial_best.refined
    source_is_classical = outcome.best_source == 'CLASSICAL_INITIAL'
    setup = sum(s.get(k, 0.0) for k in ('base_representatives', 'max_flow', 'initial', 'lower_bound'))
    ae_improvements = len({e['ae_call'] for e in mon.events if e['search_phase'] and e['improvement']})
    return dict(
        plan=cvrp_plan_compact(best.routes, best.spares, problem), recovered=best.recovered,
        recovery_min=best.recovery_min, unreachable=list(problem.unreachable_sensor_ids),
        source=dict(code=outcome.best_source,
                    label='古典初期解（AE では改善なし）' if source_is_classical else 'AE の解を全候補 DP・独立検証した計画',
                    annealing=not source_is_classical),
        ae_failure=_ae_failure_text(metrics, source_is_classical), stop_reason=outcome.stop_reason,
        bounds=_bounds_cvrp(outcome.recovery_upper_bound, outcome.max_recovery_proven, outcome.proven_lower_min,
                            outcome.capacity_lower_min, outcome.slot_flow_lower_min),
        initial=dict(recovery_min=initial.recovery_min, recovered=initial.recovered, label='古典初期計画（最大フロー＋貪欲順＋DP）'),
        perf=dict(
            total_wall=solve_wall, preprocessing=preprocessing, classical_setup=setup,
            classical_preprocessing=preprocessing + setup, warmup=na(NOT_APPLICABLE),
            search_wall=s.get('search_wall', 0.0),
            anneal_calls=metrics['anneal_calls'], anneal_replies=metrics['anneal_replies'],
            anneal_valid_replies=metrics['anneal_valid_replies'], backend_errors=metrics['backend_errors'],
            anneal_execution=metrics['execution_seconds'] if metrics['execution_seconds'] is not None else na(
                NOT_MEASURED if metrics['anneal_calls'] else NOT_APPLICABLE),
            api_wait=s.get('api', 0.0) if metrics['anneal_calls'] else na(NOT_APPLICABLE),
            queue=metrics['queue_seconds'] if metrics['queue_seconds'] is not None else na(NOT_MEASURED),
            dp=s.get('dp', 0.0), dp_search=s.get('dp_search', 0.0), verification=s.get('verification', 0.0),
            model_build=s.get('model', 0.0),
            variables=metrics['max_variables'] if metrics['max_variables'] is not None else na(NOT_APPLICABLE),
            constraints=metrics['max_constraints'] if metrics['max_constraints'] is not None else na(NOT_APPLICABLE),
            variables_note='訪問枠モデルの二値変数（直接最小化は時刻ビット、2 乗和は τ[v] のビットを含む）。Constraint モードのため不等式のスラック変数は作らない。最大値',
            ae_improvements=ae_improvements, overlap=na(NOT_APPLICABLE),
        ),
        details=dict(error_types=metrics['error_types'], variables_by_call=metrics['variables_by_call'],
                     seconds=s, cache=outcome.cache_stats, candidates=cvrp_candidates(problem),
                     search_seconds_applied=search_seconds,
                     allocations=[dict(spares=sorted(problem.vehicles[i].vehicle_id for i in a.spares),
                                       flow_upper=a.flow_upper, stop_reason=a.stop_reason,
                                       representative_upper_min=a.representative_upper_min,
                                       search_floor_min=a.representative_search_floor_min, calls=a.calls)
                                  for a in outcome.allocations]),
    )


def run_cvrp_checkpoint(job, mon):
    from core.phase2_cvrp_ae import AmplifyDeadlineSolver
    from core.phase2_cvrp_deadline import SearchSettings
    from core.phase2_cvrp_hybrid import HybridSettings, continue_hybrid_cvrp, prepare_hybrid_checkpoint
    from core.phase2_cvrp_parallel import continue_parallel_cvrp
    from server import data

    p, method_id = job['params'], job['method']
    uses_ae = method_id != 'cvrp_local'
    solver = AmplifyDeadlineSolver(_token(True)) if uses_ae else None
    mon.stage('前処理（離陸候補・代表行列）')
    t0 = perf_counter()
    problem = data.cvrp_problem(job['conditions'])
    preprocessing = perf_counter() - t0
    install_cvrp(mon)
    search_seconds = remaining_seconds(job, mon, p['search_seconds'])   # 共通の制限時間の残りで頭打ち
    search = SearchSettings(objective=sum_objective(p), search_seconds=search_seconds,
                            solver_ms=p.get('solver_ms', SearchSettings.solver_ms),
                            square_delta_min=p.get('square_delta_min', 1.0))
    settings = HybridSettings(search, warmup_seconds=min(p['warmup_seconds'], search_seconds))
    mon.stage(f'最大フロー・古典初期計画のあと、初回古典局所探索（{p["warmup_seconds"]:g} 秒）')
    checkpoint = prepare_hybrid_checkpoint(problem, settings=settings, seed=p['seed'])
    search_started = perf_counter()
    if method_id == 'cvrp_parallel_ae':
        mon.stage('古典局所探索と部分問題 AE（3 台）の並行探索')
        result = continue_parallel_cvrp(checkpoint, solver=solver)
        group = 3
    elif method_id == 'cvrp_subproblem_ae':
        mon.stage(f'部分問題 AE（{p["group_size"]} 台・逐次）')
        result = continue_hybrid_cvrp(checkpoint, group_size=p['group_size'], solver=solver)
        group = p['group_size']
    else:
        mon.stage('古典反復局所探索（全予備配分）')
        result = continue_hybrid_cvrp(checkpoint)
        group = None
    solve_wall = perf_counter() - t0
    prepared = checkpoint.prepared
    best = result.best.refined
    calls = list(result.calls)
    metrics = _cvrp_call_metrics(calls) if uses_ae else None
    s = result.seconds
    initial = prepared.initial.refined
    cp = checkpoint.best.refined
    # 解の出所：探索の記録（core が記録した Progress）の最後の更新元
    last = result.progress[-1] if result.progress else None
    origin = last.source if last else 'INITIAL'
    if not uses_ae:
        source = dict(code='CLASSICAL', label='古典局所探索（アニーリングなし）', annealing=False)
    elif best.recovery_min < cp.recovery_min - TOLERANCE and origin.startswith('AE'):
        source = dict(code=origin, label='AE の部分問題の解を結合・DP・独立検証した計画', annealing=True)
    elif best.recovery_min < cp.recovery_min - TOLERANCE:
        source = dict(code=origin, label='AE の解を取り込んだ後の古典局所探索で改善した計画' if origin == 'CLASSICAL_AFTER_FEEDBACK'
                      else '古典局所探索で改善した計画（AE 以外）', annealing=origin == 'CLASSICAL_AFTER_FEEDBACK')
    else:
        source = dict(code='CHECKPOINT', label='古典初期計画＋初回古典局所探索のチェックポイント（AE では改善なし）',
                      annealing=False)
    ae_improvements = sum(1 for c in calls if c.get('improved')) if uses_ae else na(NOT_APPLICABLE)
    # core の Progress の秒数を「ジョブ開始からの秒数」にそろえる。
    #   初回古典局所探索の記録 … 初回探索の開始（前処理＋初期計画の後）からの秒数
    #   続きの記録           … charged_seconds（初回探索に充当した秒数）＋ 続きを始めてからの秒数
    warmup_start = preprocessing + checkpoint.setup_wall_seconds
    offset = (search_started - t0) - checkpoint.charged_seconds
    n_warm = len(checkpoint.progress)
    trace = [dict(t=(warmup_start + ev.at_seconds) if i < n_warm else max(warmup_start, offset + ev.at_seconds),
                  recovery_min=ev.recovery_min, recovered=ev.recovered, source=ev.source)
             for i, ev in enumerate(result.progress)]
    perf = dict(
        total_wall=solve_wall, preprocessing=preprocessing, classical_setup=checkpoint.setup_wall_seconds,
        classical_preprocessing=preprocessing + checkpoint.setup_wall_seconds,
        warmup=checkpoint.warmup_wall_seconds, search_wall=s.get('search_wall', 0.0),
        dp=s.get('dp', 0.0), dp_search=s.get('dp_search', 0.0), verification=s.get('verification', 0.0),
        model_build=s.get('model', 0.0) if uses_ae else na(NOT_APPLICABLE),
    )
    if uses_ae:
        perf.update(
            anneal_calls=metrics['anneal_calls'], anneal_replies=metrics['anneal_replies'],
            anneal_valid_replies=metrics['anneal_valid_replies'], backend_errors=metrics['backend_errors'],
            anneal_execution=metrics['execution_seconds'] if metrics['execution_seconds'] is not None else na(
                NOT_MEASURED if metrics['anneal_calls'] else NOT_APPLICABLE),
            api_wait=s.get('api', 0.0) if metrics['anneal_calls'] else na(NOT_APPLICABLE),
            queue=metrics['queue_seconds'] if metrics['queue_seconds'] is not None else na(NOT_MEASURED),
            variables=metrics['max_variables'] if metrics['max_variables'] is not None else na(NOT_APPLICABLE),
            constraints=metrics['max_constraints'] if metrics['max_constraints'] is not None else na(NOT_APPLICABLE),
            variables_note=f'{group} 台の部分問題の訪問枠モデルの二値変数（2 乗和は τ[v] のビットを含む。Constraint モード。スラック変数なし）。最大値',
            ae_improvements=ae_improvements, ipc=s.get('ipc', 0.0),
            overlap=s.get('ae_classical_overlap', 0.0) if method_id == 'cvrp_parallel_ae' else na(NOT_APPLICABLE),
        )
        if method_id == 'cvrp_parallel_ae':
            perf.update(classical_active=s.get('classical_active'), classical_after_warmup=s.get('classical_after_warmup'),
                        feedback_count=s.get('feedback_count'),
                        classical_after_feedback_gain_min=s.get('classical_after_feedback_gain_min'))
    else:
        perf.update(anneal_calls=0, anneal_replies=0, anneal_execution=na(NOT_APPLICABLE), api_wait=na(NOT_APPLICABLE),
                    queue=na(NOT_APPLICABLE), variables=na(NOT_APPLICABLE), constraints=na(NOT_APPLICABLE),
                    ae_improvements=na(NOT_APPLICABLE), overlap=na(NOT_APPLICABLE))
    return dict(
        plan=cvrp_plan_compact(best.routes, best.spares, problem), recovered=best.recovered,
        recovery_min=best.recovery_min, unreachable=list(problem.unreachable_sensor_ids),
        source=source, ae_failure=_ae_failure_text(metrics, not source['annealing']) if uses_ae else None,
        stop_reason=result.stop_reason,
        bounds=_bounds_cvrp(prepared.count, best.recovered == prepared.count, prepared.lower,
                            prepared.capacity_bound, prepared.slot_bound),
        initial=dict(recovery_min=initial.recovery_min, recovered=initial.recovered, label='古典初期計画（最大フロー＋貪欲順＋DP）'),
        checkpoint=dict(recovery_min=cp.recovery_min, recovered=cp.recovered,
                        label=f'初回古典局所探索後（{p["warmup_seconds"]:g} 秒）のチェックポイント'),
        trace=trace, perf=perf,
        details=dict(seconds=s, cache=result.cache_stats, calls=calls, group_size=group,
                     candidates=cvrp_candidates(problem), search_seconds_applied=search_seconds,
                     progress=[asdict(ev) for ev in result.progress], trace_offset_seconds=offset,
                     error_types=metrics['error_types'] if metrics else [],
                     variables_by_call=metrics['variables_by_call'] if metrics else []),
    )


def run_hybrid(job, mon):
    import core.phase2_assignment as assignment_module
    import core.phase2_hybrid as hybrid_module
    from core.solvers import make_amplify_client
    from server import data

    p, cond, extras = job['params'], job['conditions'], job.get('extras') or {}
    token = _token(True)
    mon.stage('① 前処理（走行時間と飛行の数え上げ）')
    t0 = perf_counter()
    pre, inst = data.app_instance(cond)
    preprocessing = perf_counter() - t0
    log = AmplifyCallLog()
    mon.patch(assignment_module, 'solve', solve_wrapper_factory(mon, log))

    def validate_wrapper(original):
        def validate(inst_, routes, *args, **kwargs):
            score = original(inst_, routes, *args, **kwargs)
            if score is not None:
                spares = args[-1] if args else kwargs.get('spares', frozenset())
                mon.offer(len(inst_.targets) - score[0], float(score[1]),
                          lambda: instance_plan_compact(inst_, routes, spares))
            return score
        return validate
    mon.patch(hybrid_module, '_validate_routes', validate_wrapper)

    vehicle_indices = {v.vehicle_id: i for i, v in enumerate(inst.vehicles)}
    unknown_sensors = (set(extras.get('recovery_deadlines', {})) | {s for s, _ in extras.get('forbidden_assignments', [])}) \
        - set(pre['sensors'])
    unknown_vehicles = (set(extras.get('return_deadlines', {})) | {v for _, v in extras.get('forbidden_assignments', [])}) \
        - vehicle_indices.keys()
    if unknown_sensors or unknown_vehicles:
        raise ValueError('締切・担当禁止に不明なIDがあります')

    def client_factory(iteration, remaining):
        return make_amplify_client(token, max(1, min(p['solver_ms'], int(remaining * 1000))))

    out = hybrid_module.solve_hybrid(
        inst, client_factory, allow_unserved=extras.get('allow_unserved', True),
        deadlines=extras.get('recovery_deadlines', {}),
        return_deadlines={vehicle_indices[v]: d for v, d in extras.get('return_deadlines', {}).items()},
        forbidden_assignments={(s, vehicle_indices[v]) for s, v in extras.get('forbidden_assignments', [])},
        max_iterations=p['max_iterations'], time_limit_s=p['search_seconds'], deadline_step_min=p['resolution_min'],
        progress=mon.stage,
    )
    solve_wall = perf_counter() - t0
    h = out['steps']['hybrid']
    totals = h['totals']
    ev = out['eval']
    end_key = 'makespan_return' if cond['end_mode'] == 'return' else 'makespan_recovery'
    final_end = ev[end_key]
    initial_info = totals.get('initial_improvement') or {}
    initial_end = initial_info.get('final_makespan', initial_info.get('flow_makespan'))
    recovered = len(ev['recover_time'])
    calls = log.summary()
    improved_by_ae = initial_end is not None and final_end < initial_end - TOLERANCE
    if not h['has_solution']:
        source = dict(code='NO_SOLUTION', label='計画なし', annealing=False)
    elif improved_by_ae:
        source = dict(code='ASSIGNMENT_QUBO', label='担当割当 QUBO（AE）の担当を車両別 DP・独立検証した計画', annealing=True)
    else:
        source = dict(code='CLASSICAL_STAGE1', label='段1の古典計画（最大フロー＋古典改善＋DP。AE では改善なし）',
                      annealing=False)
    ae_failure = None
    if h['stop_reason'] == 'ANNEALER_ERROR':
        ae_failure = '割当 QUBO の求解（AE）に失敗したため、確認済みの計画を返しました'
    elif calls['calls'] == 0:
        ae_failure = 'AE を一度も呼び出していません'
    ae_improvements = len({e['ae_call'] for e in mon.events if e['search_phase'] and e['improvement']})
    lower = h.get('lower_bound_proven')
    return dict(
        plan=instance_plan_compact(inst, out['routes'], set(
            vehicle_indices[v] for v in h.get('spares', []))), recovered=recovered,
        recovery_min=ev['makespan_recovery'], unreachable=list(inst.unreachable),
        source=source, ae_failure=ae_failure, stop_reason=h['stop_reason'],
        bounds=dict(max_recoverable=h.get('max_recovered_by_flow'),
                    max_recoverable_proven=bool(h.get('max_recovered_proven')),
                    max_recoverable_note='最大フロー（緩和問題）による上界',
                    lower_bound_min=lower if lower is not None else na('算出なし（段2に入らなかった）'),
                    lower_bound_kind='証明済み下界（v0.5：回復の順番と充電を考えた下界を含む）',
                    optimality=h.get('optimality'), search_lower_min=h.get('lower_bound_search')),
        initial=dict(recovery_min=initial_end, recovered=None if initial_end is None else recovered,
                     label='段1の古典初期計画（最大フロー＋古典改善＋DP）') if initial_end is not None else None,
        perf=dict(
            total_wall=solve_wall, preprocessing=preprocessing,
            classical_setup=(totals.get('max_flow_seconds') or 0.0) + ((initial_info or {}).get('seconds') or 0.0),
            classical_preprocessing=preprocessing + (totals.get('max_flow_seconds') or 0.0)
            + ((initial_info or {}).get('seconds') or 0.0),
            warmup=na(NOT_APPLICABLE), search_wall=totals.get('elapsed_seconds'),
            anneal_calls=totals.get('anneal_calls', calls['calls']), anneal_replies=calls['calls'] - sum(
                1 for c in log.calls if c.get('error')),
            anneal_execution=totals.get('amplify_execution_seconds') if calls['execution_seconds'] is not None
            else na(NOT_MEASURED),
            api_wait=totals.get('anneal_seconds') if calls['calls'] else na(NOT_APPLICABLE),
            queue=totals.get('amplify_queue_seconds') if calls['queue_seconds'] is not None else na(NOT_MEASURED),
            dp=totals.get('dp_seconds'), model_build=totals.get('qubo_build_seconds'),
            variables=calls['max_variables'] if calls['max_variables'] is not None else na(NOT_APPLICABLE),
            constraints=calls['max_constraints'] if calls['max_constraints'] is not None else na(NOT_APPLICABLE),
            variables_note='割当 QUBO の Amplify モデルの変数（担当・予備・補助変数を含む）。最大値',
            constraints_note='Amplify に渡した制約の数の最大値（罰則として目的に足した決まりは数えない）',
            ae_improvements=ae_improvements, overlap=na(NOT_APPLICABLE),
        ),
        details=dict(hybrid={k: v for k, v in h.items() if k not in ('iteration_log',)},
                     iteration_log=h.get('iteration_log'), amplify_calls=log.calls),
    )


def job_end_at(job, mon):
    """共通の制限時間（job['time_limit'] 秒。計算用プロセスの開始から数える壁時計）の締めの時刻。なければ None."""
    limit = job.get('time_limit')
    return None if not limit else mon.started + float(limit)


def remaining_seconds(job, mon, requested):
    """方式の探索時間（requested 秒）を、共通の制限時間の残りで頭打ちにする（少なくとも 1 秒）."""
    end_at = job_end_at(job, mon)
    if end_at is None:
        return requested
    return max(1.0, min(float(requested), end_at - perf_counter()))


def run_enumeration(job, mon):
    import core.phase2 as enumeration
    from core.phase2_common_bounds import common_bounds
    from core.phase2_verify import verify_plan
    from core.solvers import make_amplify_client
    from server import data

    p, cond = job['params'], job['conditions']
    token = _token(True)
    limits = [x for x in (job.get('time_limit'), p.get('search_seconds')) if x]
    end_at = mon.started + min(limits) if limits else None
    mon.stage('① 前処理（道路網・走行時間・飛行の数え上げ）')
    t0 = perf_counter()
    pre, inst = data.app_instance(cond)
    preprocessing = perf_counter() - t0
    # 共通の最大回復数（最大フローの上界）と理論下界。共通の物理条件のときだけ（従来の前処理とは候補が違うため）
    common = None
    bounds_seconds = 0.0
    if data.uses_common_physical(cond):
        mon.stage('共通の最大回復数（最大フロー）と理論下界')
        t1 = perf_counter()
        common = common_bounds(data.cvrp_problem(cond))
        bounds_seconds = perf_counter() - t1
        mon.send('bounds', _bounds_cvrp(common.max_recoverable, None, common.lower_bound_min,
                                        common.capacity_lower_min, common.slot_flow_lower_min), mon.elapsed())
    log = AmplifyCallLog()
    mon.patch(enumeration, 'solve', solve_wrapper_factory(mon, log))
    verification = dict(seconds=0.0, count=0)

    def deadline_wrapper(original):
        def solve_one_deadline(inst, routes, deadline, client, penalty, *args, **kwargs):
            result = original(inst, routes, deadline, client, penalty, *args, **kwargs)
            if not result['violations']:
                # 共通の独立検証器（verify_plan）を通った計画だけを、検証が終わった時刻で記録する
                start = perf_counter()
                check = verify_plan(inst, result['chosen'], result['spares'])
                verification['seconds'] += perf_counter() - start
                verification['count'] += 1
                if not check['violations']:
                    mon.offer(len(check['recovered']), float(check['makespan_recovery']),
                              lambda: instance_plan_compact(inst, result['chosen'], result['spares']))
            return result
        return solve_one_deadline
    mon.patch(enumeration, 'solve_one_deadline', deadline_wrapper)

    outcome = None
    out = None
    try:
        out = enumeration.solve_phase2(
            pre, None, make_amplify_client(token, p['solver_ms']), end_mode=cond['end_mode'], penalty=p['penalty'],
            max_flights_per_route=p.get('max_flights_per_route') or None, progress=mon.stage, inst=inst,
            target_recovered=common.max_recoverable if common else None, end_at=end_at)
    except enumeration.EnumerationTimeLimit as error:
        outcome = dict(code='TIMEOUT_ENUMERATION', label=str(error))
    except enumeration.VariableLimitExceeded as error:
        outcome = dict(code='VARIABLE_LIMIT', label=str(error), variables=error.n_variables, limit=error.limit)
    solve_wall = perf_counter() - t0
    calls = log.summary()
    summary_pre = pre['summary']
    candidates = dict(
        launch_points_total=summary_pre.get('launch_points_total'),
        launch_points_usable=summary_pre.get('launch_candidates_usable'),
        sensor_launch_pairs=summary_pre.get('sensor_launch_pairs'),
        flights_before_pruning=summary_pre.get('flights_before_pruning'),
        flights_after_pruning=summary_pre.get('flights'),
        launch_points_after_pruning=summary_pre.get('launch_points_used'),
        note='間引き前＝共通の物理条件で届く（センサー, 離陸点）の組。間引き後＝支配される離陸点を除いた飛行（総数え上げ型の特徴）',
    )
    bounds = (_bounds_cvrp(common.max_recoverable, None, common.lower_bound_min, common.capacity_lower_min,
                           common.slot_flow_lower_min) if common else
              dict(max_recoverable=na('計測対象外（従来の前処理では共通の最大回復数を計算しない）'),
                   max_recoverable_proven=False, lower_bound_min=na('計測対象外（従来の前処理）')))
    bounds['reachable'] = len(inst.targets)
    if out is None or out['eval'] is None:
        if outcome is None:
            outcome = dict(code='TIMEOUT_NO_SOLUTION', label='制限時間内に AE を呼び出せず、計画がありません')
        steps = (out or {}).get('steps')
        return dict(
            plan=None, recovered=None, recovery_min=None, unreachable=list(inst.unreachable),
            source=None, ae_failure=outcome['label'], stop_reason=outcome['code'], outcome=outcome,
            bounds=bounds, initial=None,
            perf=dict(total_wall=solve_wall, preprocessing=preprocessing, common_bounds=bounds_seconds,
                      anneal_calls=calls['calls'], variables=outcome.get('variables') or na(NOT_MEASURED)),
            details=dict(candidates=candidates, steps=steps, amplify_calls=log.calls),
        )
    ev = out['eval']
    steps = out['steps']
    step3, step4 = steps['step3'], steps['step4']
    tries = step4.get('tries', [])
    found = [t for t in tries if t['found']]
    improvements, best_so_far = 0, None
    for t in found:
        if best_so_far is not None and t['latest'] < best_so_far - TOLERANCE:
            improvements += 1
        best_so_far = t['latest'] if best_so_far is None else min(best_so_far, t['latest'])
    initial = found[0] if found else None
    stopped = step4.get('stop_reason') == 'time_limit'
    outcome = dict(code='TIME_LIMIT' if stopped else 'COMPLETED',
                   label='共通の制限時間で締切探索を止めた（それまでの最良の検証済み計画）' if stopped else '締切探索が収束した')
    ae_wall = calls['wall_seconds'] or 0.0
    return dict(
        plan=instance_plan_compact(inst, out['routes'], out['spares']), recovered=len(ev['recover_time']),
        recovery_min=ev['makespan_recovery'], unreachable=list(inst.unreachable),
        source=dict(code='ROUTE_SELECTION_QUBO', label='ルート選択 QUBO（AE）で選んだルート', annealing=True)
        if found else dict(code='VIOLATING', label='締切なしでも決まりを守れなかった AE の解（⚠）', annealing=True),
        ae_failure=None if calls['calls'] else 'AE を一度も呼び出していません', stop_reason=step4.get('stop_reason'),
        outcome=outcome, bounds=dict(bounds, search_lower_min=step4.get('lower_bound_search'),
                                     search_lower_note='探索上の暫定下限（アニーリングで見つからなかった締切。証明ではない）',
                                     max_recovery_reached_by_search=step4.get('max_recovery_reached')),
        initial=dict(recovery_min=initial['latest'], recovered=initial['recovered'],
                     label='締切なしで解いた最初の AE の解') if initial else None,
        perf=dict(
            total_wall=solve_wall, preprocessing=preprocessing, common_bounds=bounds_seconds,
            classical_setup=step3['seconds'] + bounds_seconds,
            classical_preprocessing=preprocessing + bounds_seconds + step3['seconds'],
            enumeration=step3['seconds'],
            warmup=na(NOT_APPLICABLE), search_wall=max(0.0, solve_wall - preprocessing - bounds_seconds - step3['seconds']),
            anneal_calls=calls['calls'], anneal_replies=calls['calls'] - sum(1 for c in log.calls if c.get('error')),
            anneal_execution=calls['execution_seconds'] if calls['execution_seconds'] is not None else na(NOT_MEASURED),
            api_wait=ae_wall if calls['calls'] else na(NOT_APPLICABLE),
            queue=calls['queue_seconds'] if calls['queue_seconds'] is not None else na(NOT_MEASURED),
            dp=na('計測対象外（DP を使わない）'), model_build=na(NOT_MEASURED),
            verification=verification['seconds'],
            variables=calls['max_variables'] if calls['max_variables'] is not None else step4.get('n_variables'),
            constraints=calls['max_constraints'] if calls['max_constraints'] is not None else na(NOT_MEASURED),
            variables_note='ルート選択 QUBO の Amplify モデルの変数（ルート＋未回収の印）。締切なしのときが最大',
            constraints_note='Amplify に渡した制約の数の最大値（各拠点の台数以下＋予備の個数以下＋各センサー 1 回の罰則）',
            ae_improvements=improvements, overlap=na(NOT_APPLICABLE),
        ),
        details=dict(candidates=candidates, steps=steps, limits=step3['limits'],
                     marked_unrecovered=out.get('marked_unrecovered'),
                     qubo_violations=out['violations'], amplify_calls=log.calls),
    )


RUNNERS = dict(
    enumeration=run_enumeration, hybrid=run_hybrid,
    cvrp_feasibility=run_cvrp_deadline, cvrp_sum=run_cvrp_deadline, cvrp_direct=run_cvrp_deadline,
    cvrp_subproblem_ae=run_cvrp_checkpoint, cvrp_parallel_ae=run_cvrp_checkpoint, cvrp_local=run_cvrp_checkpoint,
)


def _terminate_children(*_):
    """中断（SIGTERM）: AE の子プロセスも止めてから終わる（ローカルの待機の打ち切り。リモートのジョブは取り消さない）."""
    import multiprocessing
    for child in multiprocessing.active_children():
        try:
            child.kill()
        except Exception:
            pass
    os._exit(0)


def entry(conn, job):
    """計算用プロセスの入口. conn には ('stage'|'ae'|'best'|'result'|'error', 内容, 経過秒) を送る."""
    signal.signal(signal.SIGTERM, _terminate_children)
    started = perf_counter()
    mon = Monitor(conn, started)
    import time as _time
    # wall: 計算用プロセスの開始時刻（time.time）。親は、ジョブ開始からの経過秒にそろえるのに使う
    mon.send('started', dict(pid=os.getpid(), threads={k: os.environ.get(k) for k in THREAD_LIMITS},
                             wall=_time.time() - (perf_counter() - started)), 0.0)
    try:
        result = RUNNERS[job['method']](job, mon)
        result['live_events'] = mon.events
        if 'trace' not in result:
            result['trace'] = [dict(t=e['t'], recovery_min=e['recovery_min'], recovered=e['recovered'],
                                    source='AE' if e['search_phase'] else 'CLASSICAL') for e in mon.events]
        for key in ('recovery_min',):
            if isinstance(result.get(key), float) and not math.isfinite(result[key]):
                result[key] = None
        mon.send('result', result, mon.elapsed())
    except BaseException as error:   # noqa: BLE001  計算の失敗は画面に伝える（トークンの値は含めない）
        mon.send('error', dict(message=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()),
                 mon.elapsed())
    finally:
        try:
            conn.close()
        except OSError:
            pass

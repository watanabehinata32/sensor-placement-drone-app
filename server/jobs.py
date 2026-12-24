"""Phase 2 の求解ジョブ（別プロセスの起動・進み具合の受信・中断・結果の記録）.

- 1 ジョブ = 1 つの計算用プロセス（server/worker.py）。サーバー本体はプロセスからの通知を受けるだけなので、
  長い求解の間も画面の操作（地図・被害の設定・他の結果の表示）は止まらない。
- 同時に実行するのは 1 件まで（計算時間の比較がほかの求解の CPU 使用でゆがまないように）。
- 中断 = 計算用プロセスを止める（ローカルの待機の打ち切り）。Amplify 側のリモートジョブは取り消さない
  （SDK にジョブ取消の手段がないため）。取消を送っていないことと、AE の投入中だったかを記録に残す。
  中断時点で独立検証を通った計画があれば、本体でもう一度独立検証してから保持する。
- 終わったジョブは比較用の記録（評価ケース・入力条件・解法・パラメータ・実装バージョン・結果・計算性能）にし、
  web_runs/ に JSON で保存する（サーバーを起動し直しても比較できるように）。
"""
import csv
import hashlib
import io
import json
import math
import os
import platform
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from multiprocessing import get_context

from server import methods as method_registry
from server.eval_cases import EVALUATION_VERSION
from server.plan_view import plan_view
from server.settings import APP_DIR

RUNS_DIR = os.path.join(APP_DIR, 'web_runs')
INTEGRATION_VERSION = 'phase2-evaluation-unify v2'
TOLERANCE = 1e-6
# 共通の評価時点（秒。ジョブ開始からの壁時計。評価仕様 v1.2 案 §6）
EVAL_CHECKPOINTS = (10, 30, 60, 180)

# 結果の種別（評価仕様 v1.2 案 §6：制限時間までに解がなければ、その理由を明示する）
OUTCOMES = {
    'COMPLETED': '方式の探索が制限時間内に終わった',
    'TIME_LIMIT': '共通の制限時間で探索を止めた（それまでの検証済み最良解）',
    'TIMEOUT_NO_SOLUTION': '制限時間までに独立検証済みの計画が得られなかった',
    'TIMEOUT_ENUMERATION': '制限時間までにルートの数え上げが終わらなかった',
    'VARIABLE_LIMIT': 'QUBO の変数が Amplify の上限を超えた（AE に投入しない）',
    'NO_SOLUTION': '探索は終わったが、独立検証済みの計画がない',
    'CANCELLED': '利用者が中断した',
    'ERROR': '計算に失敗した',
    'UNSUPPORTED': '方式がこの条件に対応していない（実行しない）',
    'HARNESS_ERROR': '評価基盤の側で試行を実行できなかった',
}


def max_recovery_proven(max_recoverable, recovered, violations):
    """最大回復数が証明されたか（全方式で共通の規則）：上界があり、独立検証で違反のない計画がその数を回復した."""
    return bool(isinstance(max_recoverable, int) and not isinstance(max_recoverable, bool) and recovered is not None
                and recovered == max_recoverable and not violations)


def checkpoint_table(events, *, max_recoverable=None, lower_bound=None, time_limit=None,
                     checkpoints=EVAL_CHECKPOINTS):
    """各評価時点 T までに得られた独立検証済みの最良解（回復数 → 最後の回復時刻の辞書式）.

    events: [{t（ジョブ開始からの秒）, recovered, recovery_min}]。t が T を過ぎた解は、T の値に使わない
    （制限時間の後に得られた解を遡って採用しない）。T が制限時間より後なら評価しない（not_evaluated）。
    """
    table = []
    for limit in checkpoints:
        row = dict(t=limit)
        if time_limit is not None and limit > time_limit + TOLERANCE:
            row.update(status='not_evaluated', note=f'制限時間 {time_limit:g} 秒より後の評価時点')
            table.append(row)
            continue
        eligible = [e for e in events if e.get('t') is not None and e['t'] <= limit + TOLERANCE
                    and e.get('recovery_min') is not None]
        best = max(eligible, key=lambda e: (e['recovered'], -e['recovery_min']), default=None)
        if best is None:
            row.update(status='no_solution', recovered=None, recovery_min=None, found_at=None,
                       max_recovery_proven=False, gap_to_lower_min=None, optimal_proven=False)
        else:
            proven = isinstance(max_recoverable, int) and best['recovered'] == max_recoverable
            gap = (best['recovery_min'] - lower_bound if proven and isinstance(lower_bound, (int, float)) else None)
            # 下界との差が 0（小数の誤差以内）なら、その回復数での最適値と証明できる（真の最適値との差 0）
            row.update(status='solution', recovered=best['recovered'], recovery_min=best['recovery_min'],
                       found_at=best['t'], max_recovery_proven=proven, gap_to_lower_min=gap,
                       optimal_proven=gap is not None and gap <= 1e-6)
        table.append(row)
    return table


def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def condition_key(conditions):
    """同じ災害条件かどうかの判定に使う鍵（通信断・通行止めは集合として比べる）."""
    canonical = dict(closed=sorted(conditions['closed']), down=sorted(conditions['down']),
                     bases=sorted((b['base_id'], b['node_id'], int(b['vehicles'])) for b in conditions['bases']),
                     fleet={k: conditions['fleet'][k] for k in sorted(conditions['fleet'])},
                     end_mode=conditions['end_mode'])
    territory = conditions.get('territory')
    if territory:
        # 担当範囲なしの鍵は従来と同じ（過去の記録と比べられる）。ありのときだけ定義の中身を鍵に含める
        canonical['territory'] = dict(id=territory['id'], version=territory['version'],
                                      bases={b: sorted(s['municipalities']) for b, s in territory['bases'].items()})
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()[:16]


def _clean(value):
    """JSON に書けない値（inf・nan・集合など）を直す."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(v) for v in value]
    return value


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


class Job:
    def __init__(self, job_id, method, params, conditions, case, extras, environment, time_limit=None):
        self.id = job_id
        self.method = method
        self.params = params
        self.conditions = conditions
        self.case = case
        self.extras = extras
        self.environment = environment
        self.created_at = _now_iso()
        self.started = time.monotonic()
        self.started_wall = time.time()
        self.time_limit = time_limit      # 共通の制限時間（秒。None は方式の設定のまま）
        self.worker_offset = 0.0          # 計算用プロセスの開始 − ジョブの開始（秒）。最良解の時刻をジョブ開始からにそろえる
        self.cancel_reason = None
        self.status = 'running'
        self.stage = '受付'
        self.stage_history = []
        self.ae = dict(calls=0, replies=0, errors=0, in_flight=False)
        self.best = None          # 最良の検証済み計画（数値と計画）
        self.best_within_limit = None     # 共通の制限時間までに独立検証を通った最良の計画（最終結果に採用してよいもの）
        self.bounds = None        # 準備の段階で分かった最大回復数（上界）と下界（CVRP 型）
        self.trace = []           # 最終回復時刻の推移 [{t, recovery_min, recovered}]
        self.record = None
        self.view = None
        self.error = None
        self.finished_elapsed = None
        self.process = None
        self.conn = None
        self.cancel_requested = False
        self.lock = threading.Lock()

    def elapsed(self):
        return (self.finished_elapsed if self.finished_elapsed is not None
                else time.monotonic() - self.started)


class JobManager:
    def __init__(self, git_version, fingerprint, runs_dir=None):
        self.runs_dir = runs_dir or RUNS_DIR      # 評価基盤（tools/run_evaluation.py）は別の場所に保存する
        self.jobs = {}
        self.runs = {}            # run_id → 記録（比較用）
        self.git_version = git_version
        self.fingerprint = fingerprint
        self.lock = threading.Lock()
        self._load_runs()

    # ------------------------------------------------------------
    # 記録の保存と読み込み
    # ------------------------------------------------------------
    def _load_runs(self):
        if not os.path.isdir(self.runs_dir):
            return
        for name in sorted(os.listdir(self.runs_dir)):
            if name.endswith('.json'):
                try:
                    with open(os.path.join(self.runs_dir, name), encoding='utf-8') as f:
                        record = json.load(f)
                    self.runs[record['run_id']] = record
                except (OSError, ValueError, KeyError):
                    continue

    def _save(self, record):
        os.makedirs(self.runs_dir, exist_ok=True)
        path = os.path.join(self.runs_dir, f"{record['run_id']}.json")
        temp = path + '.partial'
        with open(temp, 'w', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False, allow_nan=False)
        os.replace(temp, path)

    def delete_run(self, run_id):
        with self.lock:
            record = self.runs.pop(run_id, None)
        if record is None:
            return False
        try:
            os.remove(os.path.join(self.runs_dir, f'{run_id}.json'))
        except OSError:
            pass
        return True

    # ------------------------------------------------------------
    # 起動
    # ------------------------------------------------------------
    def running(self):
        return [j for j in self.jobs.values() if j.status == 'running']

    def start(self, method, params, conditions, case, extras, time_limit=None):
        from server import worker
        with self.lock:
            if self.running():
                raise RuntimeError('別の求解が実行中です。終わるのを待つか、中断してから実行してください'
                                   '（計算時間を比較できるよう、同時に実行するのは 1 件までです）')
            job_id = uuid.uuid4().hex[:12]
            environment = dict(python=platform.python_version(), platform=platform.platform())
            try:
                import amplify
                environment['amplify_sdk'] = amplify.__version__
            except Exception:
                environment['amplify_sdk'] = None
            environment.update(cpu_count=os.cpu_count(), machine=platform.machine(), processor=platform.processor())
            job = Job(job_id, method, params, conditions, case, extras, environment, time_limit)
            self.jobs[job_id] = job
            context = get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            spec = dict(method=method, params=params, conditions=conditions, extras=extras, time_limit=time_limit)
            # AE の子プロセスを作れるよう daemon にはしない
            process = context.Process(target=worker.entry, args=(sender, spec), daemon=False,
                                      name=f'phase2-{method}-{job_id}')
            process.start()
            sender.close()
            job.process, job.conn = process, receiver
            threading.Thread(target=self._receive, args=(job,), daemon=True).start()
            return job

    # ------------------------------------------------------------
    # 計算用プロセスからの通知
    # ------------------------------------------------------------
    def _receive(self, job):
        result = error = None
        while True:
            try:
                kind, body, at = job.conn.recv()
            except (EOFError, OSError):
                break
            with job.lock:
                if job.status != 'running':
                    continue
                if kind == 'stage':
                    job.stage = body
                    job.stage_history.append(dict(t=round(at, 3), stage=body))
                elif kind == 'ae':
                    job.ae = body
                elif kind == 'best':
                    # 時刻は計算用プロセスでの独立検証が終わった時刻。ジョブ開始からの秒にそろえる
                    t_job = body['t'] + job.worker_offset
                    job.best = dict(body, t_job=t_job)
                    if job.time_limit is None or t_job <= job.time_limit + TOLERANCE:
                        job.best_within_limit = job.best
                    job.trace.append(dict(t=t_job, worker_t=body['t'],
                                          recovery_min=body['recovery_min'], recovered=body['recovered']))
                elif kind == 'bounds':
                    job.bounds = body
                elif kind == 'started':
                    job.environment['worker'] = {k: v for k, v in body.items() if k != 'wall'}
                    if isinstance(body.get('wall'), (int, float)):
                        job.worker_offset = max(0.0, body['wall'] - job.started_wall)
                elif kind == 'result':
                    result = body
                elif kind == 'error':
                    error = body
        try:
            job.process.join(timeout=5)
        except Exception:
            pass
        with job.lock:
            if job.status != 'running' or job.cancel_requested:
                return      # 中断は cancel() の側で整理する
            job.finished_elapsed = time.monotonic() - job.started
            try:
                if result is not None:
                    self._finish(job, 'done', result)
                else:
                    message = (error or {}).get('message') or '計算用プロセスが結果を返さずに終了しました'
                    job.error = message
                    self._finish(job, 'error', None, error=error or dict(message=message))
            except Exception as exc:   # noqa: BLE001
                job.status = 'error'
                job.error = f'結果の整理に失敗しました: {type(exc).__name__}: {exc}'
                job.record = dict(error_detail=traceback.format_exc())

    # ------------------------------------------------------------
    # 中断
    # ------------------------------------------------------------
    def cancel(self, job_id, reason='user'):
        """中断する。reason='time_limit' は評価基盤が共通の制限時間で止めたとき."""
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        with job.lock:
            if job.status != 'running':
                return job
            job.cancel_requested = True
            job.cancel_reason = reason
            ae_at_cancel = dict(job.ae)
            elapsed = time.monotonic() - job.started
        process = job.process
        if process is not None and process.is_alive():
            process.terminate()              # 計算用プロセスは AE の子プロセスを止めてから終わる
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join(timeout=3)
        with job.lock:
            if job.status != 'running':
                return job
            job.finished_elapsed = elapsed
            in_flight = bool(ae_at_cancel.get('in_flight'))
            cancel = dict(
                at_seconds=round(elapsed, 3),
                local_wait='打ち切りました（計算用プロセスを停止。AE の応答待ちも含めてローカルの待機を中断）',
                remote_job=('取消を送っていません（Amplify SDK にジョブ取消の手段がないため）。'
                            + (f'中断時に AE ジョブ 1 件を投入中でした。AE 側では最長 {ae_at_cancel.get("solver_ms")} ms'
                               ' まで実行され得ます' if in_flight else '中断時に投入中の AE ジョブはありませんでした')),
                ae_in_flight_at_cancel=in_flight, ae_at_cancel=ae_at_cancel,
            )
            try:
                self._finish(job, 'cancelled', None, cancel=cancel)
            except Exception as exc:   # noqa: BLE001
                job.status = 'cancelled'
                job.error = f'中断後の整理に失敗しました: {type(exc).__name__}: {exc}'
        return job

    # ------------------------------------------------------------
    # 結果の整理（共通の形）
    # ------------------------------------------------------------
    def _finish(self, job, status, result, *, cancel=None, error=None):
        method = method_registry.METHOD_BY_ID[job.method]
        conditions = job.conditions
        retained_note = None
        if result is not None:
            plan = result.get('plan')
            extra = (result.get('details') or {}).get('qubo_violations') or []
        else:
            # 中断・エラー：最後に届いた検証済み最良計画（あれば）を保持する
            plan = job.best['plan'] if job.best else None
            extra = []
            when = '中断' if status == 'cancelled' else 'エラー発生'
            retained_note = (f'{when}時点で独立検証を通っていた最良の計画を保持しています（サーバー本体でも再検証済み）'
                             if plan else f'{when}時点で独立検証を通った計画はありませんでした')
        # 共通の制限時間（評価仕様 v1.2 案 §6）：制限時間より後に独立検証を通った解は最終結果に採用しない。
        # 猶予（後処理・記録保存のため）の間に見つかった解は after_limit に参考として残すだけ
        after_limit = None
        if job.time_limit is not None and job.best is not None \
                and job.best.get('t_job', 0.0) > job.time_limit + TOLERANCE:
            after_limit = dict(recovered=job.best['recovered'], recovery_min=job.best['recovery_min'],
                               t=job.best['t_job'], note='制限時間より後に独立検証を通った解（参考。最終結果・評価時点には使わない）')
            within = job.best_within_limit
            plan = within['plan'] if within else None
            extra = []
            result = dict(result, plan=plan, recovered=None, recovery_min=None,
                          source=(dict(code='AT_TIME_LIMIT', label='制限時間までに独立検証を通った最良計画',
                                       annealing=None, search_phase=within.get('search_phase'),
                                       ae_call=within.get('ae_call')) if within else None)) \
                if result is not None else None
            retained_note = ('制限時間までに独立検証を通った最良の計画を最終結果にしています（制限時間より後の解は採用しない）'
                             if plan else '制限時間までに独立検証を通った計画はありませんでした')
        verify_started = time.perf_counter()
        view = plan_view(conditions, plan, extra) if plan else None
        server_verification = time.perf_counter() - verify_started
        recovered = view['verified']['recovered'] if view else None
        recovery_min = _num(view['verified']['makespan_recovery']) if view else None
        violations = view['violations'] if view else []
        down = conditions['down']
        unreachable = view['unreachable'] if view else (result or {}).get('unreachable')
        bounds = (result or {}).get('bounds') or dict(job.bounds or {})
        if result is None and bounds and plan is not None:
            # 中断時：上界と同じ数を回復した検証済み計画があれば、回復数は最大と証明できる
            bounds['max_recoverable_proven'] = None
        perf = dict((result or {}).get('perf') or {})
        if status != 'done':
            # 中断・エラーでは、計算用プロセス内の内訳は受け取れていない（推測しない）
            perf = dict(total_wall=job.finished_elapsed, anneal_calls=job.ae.get('calls', 0),
                        note='中断・エラーのため、全体時間と AE 呼び出し回数以外は未計測')
        max_rec = bounds.get('max_recoverable')
        lower = bounds.get('lower_bound_min')
        # 最大回復数の証明（全方式で共通の規則。評価仕様 v1.2 案 §5）：サーバー本体で独立検証した計画が違反なしで、
        # 上界（共通の最大フロー）と同じ数を回復したときだけ。方式が返した値には頼らない
        proven = max_recovery_proven(max_rec, recovered, violations)
        gap = None
        gap_note = None
        if recovery_min is None or not isinstance(lower, (int, float)):
            gap_note = '算出対象外（理論下界がない）' if not isinstance(lower, (int, float)) else '算出対象外（計画がない）'
        elif not (proven and isinstance(max_rec, int) and recovered == max_rec):
            gap_note = '算出対象外（回復数が最大と証明されていないため、下界と比べない）'
        else:
            gap = recovery_min - lower
        worker_check = None
        if result is not None and view is not None:
            mismatch = []
            if result.get('recovered') is not None and result['recovered'] != recovered:
                mismatch.append(f'回復数 {result["recovered"]} → 再検証 {recovered}')
            if _num(result.get('recovery_min')) is not None and recovery_min is not None \
                    and abs(result['recovery_min'] - recovery_min) > (1e-4 if plan.get('kind') == 'cvrp' else 0.006):
                # 総数え上げ型・担当割当型の時刻表（routing.evaluate）は小数第 2 位で丸めるので、その分は許す
                mismatch.append(f'最後の回復時刻 {result["recovery_min"]:.4f} → 再検証 {recovery_min:.4f}')
            worker_check = dict(consistent=not mismatch, mismatches=mismatch)
        initial = (result or {}).get('initial')
        improvement = None
        if initial and initial.get('recovery_min') is not None and recovery_min is not None \
                and initial.get('recovered') in (None, recovered):
            improvement = initial['recovery_min'] - recovery_min
        summary = dict(
            method=method['label'], comm_down=len(down),
            unreachable=len(unreachable) if unreachable is not None else None,
            reachable=(len(down) - len(unreachable)) if unreachable is not None else None,
            max_recoverable=max_rec if isinstance(max_rec, int) else None,
            max_recoverable_na=max_rec.get('na') if isinstance(max_rec, dict) else None,
            max_recoverable_proven=proven, max_recoverable_note=bounds.get('max_recoverable_note'),
            recovered=recovered, recovery_min=recovery_min,
            return_min=_num(view['verified']['makespan_return']) if view else None,
            lower_bound_min=lower if isinstance(lower, (int, float)) else None,
            lower_bound_na=lower.get('na') if isinstance(lower, dict) else None,
            lower_bound_kind=bounds.get('lower_bound_kind'), search_lower_min=bounds.get('search_lower_min'),
            gap_min=gap, gap_note=gap_note, violations=len(violations), violation_list=violations,
            source=(result or {}).get('source') or (dict(code='RETAINED', label='中断時点の検証済み最良計画',
                                                         annealing=None) if plan else None),
            ae_failure=(result or {}).get('ae_failure'), stop_reason=(result or {}).get('stop_reason'),
            initial=initial, checkpoint=(result or {}).get('checkpoint'), improvement_min=improvement,
            worker_check=worker_check, retained_note=retained_note, cancel=cancel, after_limit=after_limit,
            error=(error or {}).get('message') if error else None,
            spares=view['spares'] if view else [],
        )
        trace = (result or {}).get('trace') or job.trace
        perf['server_verification'] = server_verification
        if isinstance(perf.get('total_wall'), (int, float)):
            # 全体の壁時計（ジョブ開始から結果がそろうまで＋サーバー本体での独立検証）
            perf['total_wall_with_verification'] = (job.finished_elapsed or perf['total_wall']) + server_verification
        outcome = (result or {}).get('outcome')
        if outcome is None:
            if status == 'cancelled':
                code = ('TIME_LIMIT' if plan else 'TIMEOUT_NO_SOLUTION') if job.cancel_reason == 'time_limit' else 'CANCELLED'
            elif status == 'error':
                code = 'ERROR'
            elif plan is None:
                code = 'NO_SOLUTION'
            elif job.time_limit and (job.finished_elapsed or 0.0) >= job.time_limit - 1.0:
                code = 'TIME_LIMIT'
            else:
                code = 'COMPLETED'
            outcome = dict(code=code, label=OUTCOMES[code])
        if job.time_limit is not None and outcome.get('code') in ('COMPLETED', 'TIME_LIMIT', 'TIMEOUT_NO_SOLUTION') \
                and (after_limit is not None or (job.finished_elapsed or 0.0) > job.time_limit + 1.0):
            # 探索が制限時間内に終わらなかった（制限時間到達）。解の有無で分ける（求解失敗とは区別する）
            code = 'TIME_LIMIT' if plan else 'TIMEOUT_NO_SOLUTION'
            outcome = dict(code=code, label=OUTCOMES[code])
        events = sorted(job.trace, key=lambda e: e['t'])
        evaluation = dict(
            time_limit=job.time_limit, finished_elapsed=job.finished_elapsed,
            finished_within_limit=None if not job.time_limit else (job.finished_elapsed or 0.0) <= job.time_limit + 1.0,
            worker_offset=job.worker_offset,
            checkpoints=checkpoint_table(events, max_recoverable=max_rec if isinstance(max_rec, int) else None,
                                         lower_bound=lower if isinstance(lower, (int, float)) else None,
                                         time_limit=job.time_limit),
            note='各評価時点の値は、その時点までに計算用プロセスで独立検証を通った最良解（時刻はジョブ開始から）。'
                 '最終の計画（summary）はサーバー本体でもう一度独立検証する',
        )
        record = _clean(dict(
            run_id=f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{job.method}-{job.id[:6]}",
            job_id=job.id, status=status, created_at=job.created_at, finished_at=_now_iso(),
            method_id=job.method, method_label=method['label'], method_version=method['version'],
            uses_ae=method['uses_ae'],
            implementation=dict(self.git_version, integration=INTEGRATION_VERSION),
            evaluation_version=EVALUATION_VERSION,
            case=dict(id=job.case['id'], label=job.case['label']) if job.case else None,
            condition_key=condition_key(conditions), conditions=conditions,
            inputs=self.fingerprint, params=job.params, extras=job.extras, environment=job.environment,
            summary=summary, perf=perf, trace=trace, stage_history=job.stage_history,
            outcome=outcome, evaluation=evaluation, events=events,
            physical=(conditions.get('physical') or {}).get('id') or 'app-legacy',
            details=(result or {}).get('details'),
            error_detail=(error or {}).get('traceback') if error else None,
        ))
        job.view = _clean(view) if view else None
        record['has_plan'] = view is not None
        job.record = record
        job.status = status
        if error:
            job.error = error.get('message')
        stored = dict(record, view=job.view)
        with self.lock:
            self.runs[record['run_id']] = stored
        try:
            self._save(stored)
        except OSError:
            pass

    # ------------------------------------------------------------
    # 画面への答え
    # ------------------------------------------------------------
    def snapshot(self, job):
        with job.lock:
            best = None
            if job.best:
                best = {k: job.best[k] for k in ('t', 'recovery_min', 'recovered')}
            out = dict(job_id=job.id, method=job.method, status=job.status, stage=job.stage,
                       elapsed=round(job.elapsed(), 2), ae=job.ae, best=best, trace=job.trace[-400:],
                       bounds=_clean(job.bounds),
                       error=job.error, record=None, result=None)
            if job.status != 'running':
                out['record'] = job.record
                if job.view is not None:
                    out['result'] = dict(job.view, steps={}, seconds=(job.record or {}).get('perf', {}).get('total_wall'),
                                         solver=(job.record or {}).get('method_label'))
            return out


# ------------------------------------------------------------
# 比較表の出力
# ------------------------------------------------------------
def _checkpoint(record, limit, key):
    for row in (record.get('evaluation') or {}).get('checkpoints') or []:
        if row.get('t') == limit:
            return row.get(key)
    return None


def _thinned(candidates):
    if 'flights_after_pruning' in candidates:
        return candidates['flights_after_pruning']
    by_base = candidates.get('representatives_by_base')
    return sum(by_base.values()) if by_base else None


def ae_calls(record):
    """記録に残っている AE 呼び出しごとの記録（方式ごとに置き場所が違うのをまとめる）."""
    details = record.get('details') or {}
    calls = list(details.get('amplify_calls') or [])
    if isinstance(details.get('calls'), list):
        calls += [c for c in details['calls'] if isinstance(c, dict)]
    for allocation in details.get('allocations') or []:
        calls += [c for c in (allocation.get('calls') or []) if isinstance(c, dict)]
    return calls


def ae_timing(record):
    """AE の求解時間と、通信・待機時間を分けて集計する.

    execution … AE 側の求解時間（Amplify の execution_time）
    queue     … AE 側のキュー待ち（client_result.queue_time_ms。取れたときだけ）
    wall      … 手元から見た 1 回の呼び出しの往復（投入〜応答受信。時間切れ・失敗の呼び出しも含む）
    comm_wait … wall − execution（通信・キュー待ち・サーバー側の前後処理。求解時間が取れた呼び出しだけ）
    """
    calls = [c for c in ae_calls(record) if c.get('remote_job_status') != 'NOT_DISPATCHED'
             and (c.get('wall_seconds') is not None or c.get('error') or c.get('status'))]

    def total(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return sum(values) if values else None
    paired = [c for c in calls if isinstance(c.get('wall_seconds'), (int, float))
              and isinstance(c.get('execution_seconds'), (int, float))]
    errors = [c for c in calls if c.get('error') or c.get('status') == 'BACKEND_ERROR']
    timeouts = [c for c in calls if c.get('status') == 'WALL_TIME_LIMIT']
    categories = sorted({str(c.get('error_category') or c.get('error_type') or 'UNCLASSIFIED') for c in errors})
    versions = sorted({str(c.get('engine_version')) for c in calls if c.get('engine_version')})
    return dict(calls=len(calls), execution=total(c.get('execution_seconds') for c in calls),
                queue=total(c.get('queue_seconds') for c in calls), wall=total(c.get('wall_seconds') for c in calls),
                comm_wait=total(c['wall_seconds'] - c['execution_seconds'] for c in paired),
                errors=len(errors), error_categories=categories, timeouts=len(timeouts), engine_versions=versions)


def _ae(key):
    def get(record):
        value = ae_timing(record)[key]
        return ';'.join(value) if isinstance(value, list) else value
    return get


def _success_at_limit(record):
    """求解成功（評価仕様 v1.2 案 §7）：制限時間までに、最大回復数を達成した独立検証済みの計画があった."""
    rows = (record.get('evaluation') or {}).get('checkpoints') or []
    limit = (record.get('evaluation') or {}).get('time_limit')
    evaluated = [c for c in rows if c.get('status') != 'not_evaluated']
    if limit is None or not evaluated:
        return None
    last = max(evaluated, key=lambda c: c['t'])
    return bool(last.get('status') == 'solution' and last.get('max_recovery_proven'))


CSV_FIELDS = tuple([
    ('run_id', lambda r: r['run_id']), ('status', lambda r: r['status']),
    ('case', lambda r: (r.get('case') or {}).get('id', 'custom')), ('condition_key', lambda r: r['condition_key']),
    ('territory', lambda r: territory_label(r['conditions'].get('territory'))),
    ('method_id', lambda r: r['method_id']), ('method', lambda r: r['method_label']),
    ('method_version', lambda r: r['method_version']),
    ('commit', lambda r: r['implementation'].get('commit')), ('branch', lambda r: r['implementation'].get('branch')),
    ('dirty', lambda r: r['implementation'].get('dirty')), ('evaluation_version', lambda r: r['evaluation_version']),
    ('params', lambda r: json.dumps(r['params'], ensure_ascii=False, sort_keys=True)),
    ('comm_down', lambda r: r['summary']['comm_down']), ('closed', lambda r: len(r['conditions']['closed'])),
    ('max_recoverable', lambda r: r['summary']['max_recoverable']),
    ('max_recoverable_proven', lambda r: r['summary']['max_recoverable_proven']),
    ('recovered', lambda r: r['summary']['recovered']), ('last_recovery_min', lambda r: r['summary']['recovery_min']),
    ('lower_bound_min', lambda r: r['summary']['lower_bound_min']), ('gap_min', lambda r: r['summary']['gap_min']),
    ('violations', lambda r: r['summary']['violations']),
    ('total_wall_seconds', lambda r: _num(r['perf'].get('total_wall'))),
    ('anneal_calls', lambda r: _num(r['perf'].get('anneal_calls'))),
    ('variables_max', lambda r: _num(r['perf'].get('variables'))),
    ('constraints_max', lambda r: _num(r['perf'].get('constraints'))),
    ('source', lambda r: ((r['summary'].get('source') or {}).get('code'))),
    ('outcome', lambda r: (r.get('outcome') or {}).get('code')),
    ('physical', lambda r: r.get('physical') or 'app-legacy'),
    ('time_limit_seconds', lambda r: (r.get('evaluation') or {}).get('time_limit')),
    ('seed', lambda r: r['params'].get('seed')),
    ('total_wall_with_verification', lambda r: _num(r['perf'].get('total_wall_with_verification'))),
    ('input_sha256', lambda r: hashlib.sha256(json.dumps(r['inputs'].get('sha256'), sort_keys=True).encode()).hexdigest()[:16]),
    ('search_truncated', lambda r: (((r.get('details') or {}).get('limits')) or {}).get('truncated')),
    ('sensor_launch_pairs', lambda r: (((r.get('details') or {}).get('candidates')) or {}).get('sensor_launch_pairs')),
    ('candidates_after_thinning', lambda r: _thinned(((r.get('details') or {}).get('candidates')) or {})),
] + [item for limit in EVAL_CHECKPOINTS for item in (
    (f'recovered_at_{limit}s', lambda r, limit=limit: _checkpoint(r, limit, 'recovered')),
    (f'last_recovery_min_at_{limit}s', lambda r, limit=limit: _checkpoint(r, limit, 'recovery_min')),
)] + [

    ('ae_failure', lambda r: r['summary'].get('ae_failure')), ('created_at', lambda r: r['created_at']),
    # ここから phase2-evaluation-unify v2（ベースライン計測）で追加した列（既存の列の順は変えない）
    ('success_at_limit', _success_at_limit),
    ('annealing_source', lambda r: ((r['summary'].get('source') or {}).get('annealing'))),
    ('after_limit_recovery_min', lambda r: (r['summary'].get('after_limit') or {}).get('recovery_min')),
    ('ae_dispatched', _ae('calls')), ('ae_execution_seconds', _ae('execution')), ('ae_queue_seconds', _ae('queue')),
    ('ae_wall_seconds', _ae('wall')), ('ae_comm_wait_seconds', _ae('comm_wait')),
    ('ae_errors', _ae('errors')), ('ae_error_categories', _ae('error_categories')),
    ('ae_timeouts', _ae('timeouts')), ('ae_engine_versions', _ae('engine_versions')),
    ('variant', lambda r: (r.get('trial') or {}).get('variant')),
    ('trial', lambda r: (r.get('trial') or {}).get('trial')),
    ('finished_at', lambda r: r.get('finished_at')),
])


def territory_label(territory):
    """比較表に残す担当範囲の設定（なし／ID@版）."""
    return f"{territory['id']}@{territory['version']}" if territory else 'none'


def export_csv(records):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([name for name, _ in CSV_FIELDS])
    for record in records:
        row = []
        for _, get in CSV_FIELDS:
            try:
                value = get(record)
            except (KeyError, TypeError, AttributeError):
                value = None
            row.append('' if value is None else value)
        writer.writerow(row)
    return '﻿' + buffer.getvalue()    # Excel で文字化けしないよう BOM を付ける

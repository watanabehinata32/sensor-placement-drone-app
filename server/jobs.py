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
INTEGRATION_VERSION = 'phase2-web-solver-select v1'
TOLERANCE = 1e-6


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
    def __init__(self, job_id, method, params, conditions, case, extras, environment):
        self.id = job_id
        self.method = method
        self.params = params
        self.conditions = conditions
        self.case = case
        self.extras = extras
        self.environment = environment
        self.created_at = _now_iso()
        self.started = time.monotonic()
        self.status = 'running'
        self.stage = '受付'
        self.stage_history = []
        self.ae = dict(calls=0, replies=0, errors=0, in_flight=False)
        self.best = None          # 最良の検証済み計画（数値と計画）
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
    def __init__(self, git_version, fingerprint):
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
        if not os.path.isdir(RUNS_DIR):
            return
        for name in sorted(os.listdir(RUNS_DIR)):
            if name.endswith('.json'):
                try:
                    with open(os.path.join(RUNS_DIR, name), encoding='utf-8') as f:
                        record = json.load(f)
                    self.runs[record['run_id']] = record
                except (OSError, ValueError, KeyError):
                    continue

    def _save(self, record):
        os.makedirs(RUNS_DIR, exist_ok=True)
        path = os.path.join(RUNS_DIR, f"{record['run_id']}.json")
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
            os.remove(os.path.join(RUNS_DIR, f'{run_id}.json'))
        except OSError:
            pass
        return True

    # ------------------------------------------------------------
    # 起動
    # ------------------------------------------------------------
    def running(self):
        return [j for j in self.jobs.values() if j.status == 'running']

    def start(self, method, params, conditions, case, extras):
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
            job = Job(job_id, method, params, conditions, case, extras, environment)
            self.jobs[job_id] = job
            context = get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            spec = dict(method=method, params=params, conditions=conditions, extras=extras)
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
                    job.best = body
                    job.trace.append(dict(t=body['t'], recovery_min=body['recovery_min'], recovered=body['recovered']))
                elif kind == 'bounds':
                    job.bounds = body
                elif kind == 'started':
                    job.environment['worker'] = body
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
    def cancel(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        with job.lock:
            if job.status != 'running':
                return job
            job.cancel_requested = True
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
        view = plan_view(conditions, plan, extra) if plan else None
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
        proven = bounds.get('max_recoverable_proven')
        if proven is None:   # 中断時：最大フローの上界と同じ数を回復した検証済み計画なら、最大と証明できる
            proven = isinstance(max_rec, int) and recovered is not None and recovered == max_rec
        proven = bool(proven)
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
            worker_check=worker_check, retained_note=retained_note, cancel=cancel,
            error=(error or {}).get('message') if error else None,
            spares=view['spares'] if view else [],
        )
        trace = (result or {}).get('trace') or job.trace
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
CSV_FIELDS = (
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
    ('ae_failure', lambda r: r['summary'].get('ae_failure')), ('created_at', lambda r: r['created_at']),
)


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

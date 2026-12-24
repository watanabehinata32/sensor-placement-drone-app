"""複数試行の評価基盤（評価仕様 v1.2 案 §7〜§9）.

Web と同じ実行の仕組み（server/jobs.JobManager → 計算用プロセス server/worker.py → サーバー本体での独立検証）を
そのまま使い、評価ケース × 担当範囲 × 方式の変種 × 試行 を順に 1 件ずつ実行する（計算時間がゆがまないよう同時に 1 件）。

  ・共通の制限時間（既定 180 秒。ジョブ開始からの壁時計）を全方式に渡し、方式の探索時間はその残りで頭打ちにする。
    制限時間＋猶予を過ぎても終わらなければ、計算用プロセスを止め（reason='time_limit'）、それまでの検証済み最良解を残す。
  ・各評価時点（10・30・60・180 秒）の値は、その時点までに独立検証を通った最良解（jobs.checkpoint_table）。
  ・試行ごとの記録（評価条件・乱数シード・コミット SHA・入力データのハッシュ・ソルバー設定・実行環境・結果）を JSON で保存し、
    試行の一覧と、条件ごとの集計（中央値・最良値・ばらつき・成功率）を CSV・JSON で出力する。
"""
import csv
import io
import json
import math
import os
import statistics
import time
from copy import deepcopy

from server import data
from server import methods as method_registry
from server.eval_cases import EVALUATION_VERSION, build_cases
from server.jobs import EVAL_CHECKPOINTS, ae_timing, export_csv

EVALUATION_DRAFT_VERSION = 'v1.2-draft'
DEFAULT_TIME_LIMIT = 180.0
DEFAULT_TRIALS = 5
GRACE_SECONDS = 15.0       # 制限時間を過ぎてから計算用プロセスを止めるまでの猶予（プロセス終了・記録保存のためだけ。
                           # 追加の探索や解の採用には使わない：制限時間より後の解は jobs._finish が最終結果から外す）
AE_SOLVER_MS = 3000        # AE の 1 回あたりの求解時間（全方式で共通の基準。評価仕様 v1.2 案 §6）
STARTUP_ALLOWANCE = 5.0    # 実行時間の見積もりに足す 1 試行あたりの起動・後処理（秒。計測の実績から）

# 比較に使う方式の変種（server/methods.py の id ＋ 固定するパラメータ）
VARIANTS = {
    'enumeration': dict(method='enumeration', params={}, label='総数え上げ型'),
    'cvrp_sum': dict(method='cvrp_sum', params=dict(time_power=1), label='CVRP 全体探索型・1 乗和'),
    'cvrp_sqsum': dict(method='cvrp_sum', params=dict(time_power=2), label='CVRP 全体探索型・2 乗和'),
    'cvrp_parallel': dict(method='cvrp_parallel_ae', params=dict(time_power=1), label='CVRP 並行探索型・1 乗和'),
    'cvrp_parallel_sqsum': dict(method='cvrp_parallel_ae', params=dict(time_power=2), label='CVRP 並行探索型・2 乗和'),
    'cvrp_local': dict(method='cvrp_local', params={}, label='古典局所探索'),
}

# 比較実験の構成（評価仕様 v1.2 案 §9）
COMPARISONS = {
    'enumeration_vs_cvrp': dict(variants=['enumeration', 'cvrp_sum', 'cvrp_parallel'], territories=[False],
                                label='総数え上げ型 vs CVRP 型'),
    'territory': dict(variants=['enumeration', 'cvrp_sum', 'cvrp_parallel'], territories=[False, True],
                      label='担当範囲限定あり vs なし'),
    'sum_vs_sqsum': dict(variants=['cvrp_sum', 'cvrp_sqsum', 'cvrp_parallel', 'cvrp_parallel_sqsum'], territories=[False],
                         label='CVRP の 1 乗和 vs 2 乗和'),
    'local_vs_parallel': dict(variants=['cvrp_local', 'cvrp_parallel'], territories=[False],
                              label='古典局所探索 vs AE 並行探索'),
    # 1 月の有料プラン前後で比べるベースライン（全変種 × 全ケース × 担当範囲あり・なし × 5 試行 × 180 秒）
    'baseline': dict(variants=['enumeration', 'cvrp_sum', 'cvrp_sqsum', 'cvrp_parallel', 'cvrp_parallel_sqsum',
                               'cvrp_local'], territories=[False, True], label='環境変更前後の比較用ベースライン（全条件）',
                     order='round'),
}


def case_conditions(case, territory=False):
    """評価ケースの条件（Web の _phase2_conditions と同じ形）。担当範囲ありなら定義を記録する."""
    conditions = dict(closed=list(case['closed']), down=list(case['down']), bases=deepcopy(case['bases']),
                      fleet={k: case['fleet'][k] for k in ('charge_min', 'flights_builtin', 'spare_total',
                                                           'flights_per_spare')},
                      end_mode='recovery')
    if territory:
        conditions['territory'] = data.territory_definition()
        data.territory_allowed(conditions)
    return conditions


def trial_params(variant, time_limit, seed, solver_ms=AE_SOLVER_MS):
    """変種の固定パラメータに、共通の制限時間・AE の求解時間・試行の乱数シードを重ねる（方式が使わない項目は入れない）."""
    method = method_registry.METHOD_BY_ID[VARIANTS[variant]['method']]
    given = dict(VARIANTS[variant]['params'])
    if 'solver_ms' in method['params']:
        given['solver_ms'] = int(solver_ms)     # 方式の既定値に頼らず、評価の基準値で固定する
    if 'search_seconds' in method['params']:
        given['search_seconds'] = min(float(time_limit), method_registry.PARAMS['search_seconds']['max'])
    if 'warmup_seconds' in method['params']:
        given['warmup_seconds'] = min(method['defaults']['warmup_seconds'], given.get('search_seconds', time_limit))
    if 'seed' in method['params']:
        given['seed'] = int(seed)
    return method_registry.resolve_params(method['id'], given)


def check_supported(variant, case, territory):
    """方式が条件に対応していなければ理由を返す（実行せず UNSUPPORTED として記録する）."""
    method = method_registry.METHOD_BY_ID[VARIANTS[variant]['method']]
    supports = method['supports']
    if territory and not supports.get('territory'):
        return '担当範囲の限定に対応していない'
    if supports.get('max_down') is not None and len(case['down']) > supports['max_down']:
        return f'通信断 {supports["max_down"]} 基まで'
    return None


def plan_trials(variants, case_ids, territories, trials=DEFAULT_TRIALS, seed_base=0, order='condition'):
    """実行する試行の一覧（乱数シードは seed_base ＋ 試行番号）.

    order='condition' … 条件ごとに試行 0..trials-1 を続けて実行する
    order='round'     … 全条件の試行 0 → 全条件の試行 1 → … の順（途中で止めても、どの条件にも同じ回数の試行が残る）
    """
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f'不明な変種: {unknown}（{sorted(VARIANTS)}）')
    if order == 'round':
        return [dict(variant=v, case=c, territory=bool(t), trial=k, seed=seed_base + k)
                for k in range(trials) for c in case_ids for t in territories for v in variants]
    return [dict(variant=v, case=c, territory=bool(t), trial=k, seed=seed_base + k)
            for c in case_ids for t in territories for v in variants for k in range(trials)]


def run_trial(manager, spec, *, time_limit=DEFAULT_TIME_LIMIT, grace=GRACE_SECONDS, poll=0.5, cases=None,
              solver_ms=AE_SOLVER_MS):
    """1 試行を実行して記録を返す（共通の制限時間＋猶予で止める）。対応していない条件は実行しない."""
    cases = cases or {c['id']: c for c in build_cases()}
    case = cases[spec['case']]
    variant = VARIANTS[spec['variant']]
    method = method_registry.METHOD_BY_ID[variant['method']]
    reason = check_supported(spec['variant'], case, spec['territory'])
    trial_info = dict(spec, variant_label=variant['label'], time_limit=time_limit, grace=grace, solver_ms=solver_ms,
                      evaluation_draft=EVALUATION_DRAFT_VERSION, key=trial_key(spec))
    if reason:
        return dict(status='unsupported', trial=trial_info, method_id=method['id'], outcome=dict(code='UNSUPPORTED',
                    label=reason), case=dict(id=case['id'], label=case['label']))
    conditions = data.attach_physical(case_conditions(case, spec['territory']), method)
    params = trial_params(spec['variant'], time_limit, spec['seed'], solver_ms)
    job = manager.start(method['id'], params, conditions, case, {}, time_limit=time_limit)
    while True:
        with job.lock:
            status = job.status
        if status != 'running':
            break
        if job.elapsed() > time_limit + grace:
            manager.cancel(job.id, reason='time_limit')
            break
        time.sleep(poll)
    for _ in range(200):            # 結果の整理（サーバー本体での独立検証）が終わるのを待つ
        if job.record is not None:
            break
        time.sleep(0.05)
    record = dict(job.record or {})
    record['trial'] = trial_info
    if record.get('run_id'):
        stored = dict(manager.runs.get(record['run_id'], {}), trial=trial_info)
        manager.runs[record['run_id']] = stored
        try:
            manager._save(stored)
        except OSError:
            pass
    return record


# ------------------------------------------------------------
# 集計
# ------------------------------------------------------------
def _spread(values):
    if not values:
        return dict(n=0, median=None, best=None, worst=None, stdev=None, iqr=None)
    ordered = sorted(values)
    if len(ordered) >= 2:
        q = statistics.quantiles(ordered, n=4, method='inclusive')
        iqr, stdev = q[2] - q[0], statistics.stdev(ordered)
    else:
        iqr, stdev = 0.0, 0.0
    return dict(n=len(ordered), median=statistics.median(ordered), best=ordered[0], worst=ordered[-1],
                stdev=stdev, iqr=iqr)


def summarize(records, checkpoints=EVAL_CHECKPOINTS):
    """条件（変種・ケース・担当範囲）ごとに、評価時点ごとの成功率と最後の回復時刻の中央値・最良値・ばらつきを出す.

    成功 ＝ その評価時点までに独立検証済みの計画があり、回復数が最大と証明された（上界と一致）試行。
    最後の回復時刻の統計は成功した試行だけで取る（回復数が違う結果を時刻だけで比べない）。
    gap_to_lower は証明済みの理論下界との差（真の最適値との差ではない）。
    """
    groups = {}
    for record in records:
        trial = record.get('trial') or {}
        key = (trial.get('variant'), trial.get('case'), bool(trial.get('territory')))
        groups.setdefault(key, []).append(record)
    rows = []
    for (variant, case, territory), items in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        outcomes = {}
        for r in items:
            code = (r.get('outcome') or {}).get('code') or r.get('status')
            outcomes[code] = outcomes.get(code, 0) + 1
        row = dict(variant=variant, variant_label=VARIANTS.get(variant, {}).get('label'), case=case,
                   territory=territory, trials=len(items), outcomes=outcomes,
                   max_recoverable=next((r['summary'].get('max_recoverable') for r in items if r.get('summary')), None),
                   lower_bound_min=next((r['summary'].get('lower_bound_min') for r in items if r.get('summary')), None),
                   # 探索の打ち切り（近似条件）で実行した試行の数。厳密な数え上げとは区別する
                   search_truncated=sum(1 for r in items if (((r.get('details') or {}).get('limits')) or {})
                                        .get('truncated')),
                   ae_errors=sum(ae_timing(r)['errors'] for r in items if r.get('run_id')),
                   ae_execution_seconds=_spread([t for t in (ae_timing(r)['execution'] for r in items
                                                              if r.get('run_id')) if t is not None]),
                   ae_comm_wait_seconds=_spread([t for t in (ae_timing(r)['comm_wait'] for r in items
                                                              if r.get('run_id')) if t is not None]),
                   checkpoints={})
        for limit in checkpoints:
            entries = []
            for r in items:
                for c in (r.get('evaluation') or {}).get('checkpoints') or []:
                    if c.get('t') == limit:
                        entries.append(c)
            evaluated = [c for c in entries if c.get('status') != 'not_evaluated']
            success = [c for c in evaluated if c.get('status') == 'solution' and c.get('max_recovery_proven')]
            recovered = [c['recovered'] for c in evaluated if c.get('recovered') is not None]
            gaps = [c['gap_to_lower_min'] for c in success if c.get('gap_to_lower_min') is not None]
            row['checkpoints'][limit] = dict(
                evaluated=len(evaluated), with_solution=sum(1 for c in evaluated if c.get('status') == 'solution'),
                success=len(success),
                # 評価していない時点（制限時間より後）は成功率を出さない（0 と区別する）
                success_rate=(len(success) / len(items)) if items and evaluated else None,
                optimal_proven=sum(1 for c in success if c.get('optimal_proven')),
                recovered=_spread(recovered), recovery_min=_spread([c['recovery_min'] for c in success]),
                gap_to_lower_min=_spread(gaps))
        rows.append(row)
    return rows


SUMMARY_FIELDS = ['variant', 'variant_label', 'case', 'territory', 'trials', 'outcomes', 'max_recoverable',
                  'lower_bound_min', 'search_truncated', 'ae_errors']


def export_summary_csv(rows, checkpoints=EVAL_CHECKPOINTS):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    stats = ('success_rate', 'with_solution', 'recovered_median', 'recovery_min_median', 'recovery_min_best',
             'recovery_min_worst', 'recovery_min_stdev', 'recovery_min_iqr', 'gap_to_lower_median')
    writer.writerow(SUMMARY_FIELDS + [f'{s}_at_{t}s' for t in checkpoints for s in stats])
    for row in rows:
        out = [json.dumps(row[k], ensure_ascii=False, sort_keys=True) if isinstance(row[k], dict) else row[k]
               for k in SUMMARY_FIELDS]
        for limit in checkpoints:
            c = row['checkpoints'][limit]
            out += [c['success_rate'], c['with_solution'], c['recovered']['median'], c['recovery_min']['median'],
                    c['recovery_min']['best'], c['recovery_min']['worst'], c['recovery_min']['stdev'],
                    c['recovery_min']['iqr'], c['gap_to_lower_min']['median']]
        writer.writerow(['' if v is None or (isinstance(v, float) and not math.isfinite(v)) else v for v in out])
    return '\ufeff' + buffer.getvalue()


def write_outputs(out_dir, records, manifest):
    """試行の記録・一覧 CSV・集計（CSV・JSON）・manifest を保存する."""
    os.makedirs(out_dir, exist_ok=True)
    rows = summarize(records)
    with open(os.path.join(out_dir, 'trials.csv'), 'w', encoding='utf-8', newline='') as f:
        # 実行しなかった（UNSUPPORTED）・評価基盤の失敗（HARNESS_ERROR）の試行も除外せず 1 行ずつ残す
        f.write(export_csv(records))
    with open(os.path.join(out_dir, 'summary.csv'), 'w', encoding='utf-8', newline='') as f:
        f.write(export_summary_csv(rows))
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(manifest=manifest, rows=rows), f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(out_dir, 'trials.json'), 'w', encoding='utf-8') as f:
        json.dump([{k: v for k, v in r.items() if k != 'view'} for r in records], f, ensure_ascii=False,
                  default=str)
    with open(os.path.join(out_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    return rows


def trial_key(spec):
    """試行を一意に表す名前（結果ファイルの名前。再開のときに実行済みかを判定する）."""
    return f"{spec['variant']}__case-{spec['case']}__{'territory' if spec['territory'] else 'none'}__trial-{spec['trial']}"


def _sha256_file(path):
    import hashlib
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def data_fingerprint():
    """入力データのハッシュ（評価ケースの入力ファイル＋担当範囲の定義＋評価ケースの定義そのもの）."""
    import hashlib
    from server.eval_cases import input_fingerprint
    out = input_fingerprint()
    territory_path = os.path.join(data.DATA_DIR, 'territories.json')
    out['extra_sha256'] = {'data/territories.json': _sha256_file(territory_path)}
    cases = build_cases()
    out['cases_sha256'] = hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False,
                                                    default=str).encode()).hexdigest()
    return out


def environment_info():
    """実行環境（取れる範囲で）."""
    import platform
    import subprocess
    import sys

    def sysctl(name):
        try:
            return subprocess.check_output(['sysctl', '-n', name], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    packages = {}
    for name in ('amplify', 'numpy', 'scipy', 'networkx', 'fastapi'):
        try:
            module = __import__(name)
            packages[name] = getattr(module, '__version__', None)
        except Exception:
            packages[name] = None
    memory = sysctl('hw.memsize')
    return dict(python=platform.python_version(), python_executable=sys.executable, platform=platform.platform(),
                machine=platform.machine(), processor=platform.processor(), cpu_brand=sysctl('machdep.cpu.brand_string'),
                cpu_count=os.cpu_count(), memory_bytes=int(memory) if memory and memory.isdigit() else None,
                hostname_hash=__import__('hashlib').sha256(platform.node().encode()).hexdigest()[:12],
                packages=packages)


def solver_environment(token, solver_ms=AE_SOLVER_MS):
    """Amplify AE の環境（SDK の版・接続先・エンジンの版）。エンジンの版は AE に問い合わせる（求解はしない）."""
    try:
        import amplify
    except Exception as exc:
        return dict(sdk=None, error=f'amplify を読み込めません: {exc}')
    client = amplify.AmplifyAEClient()
    out = dict(sdk=amplify.__version__, client='AmplifyAEClient', url=client.url, solver_ms=solver_ms,
               token_present=bool(token), engine_version=None)
    if token:
        client.token = token
        try:
            out['engine_version'] = client.version
        except Exception as exc:
            out['engine_error'] = f'{type(exc).__name__}: {exc}'[:300]
    return out


def estimate_seconds(specs, time_limit, grace, cases):
    """実行時間の見積もり（上限 ＝ 制限時間＋猶予＋起動、目安 ＝ 制限時間＋起動）。対応していない条件は 0 秒."""
    runnable = [sp for sp in specs if not check_supported(sp['variant'], cases[sp['case']], sp['territory'])]
    return dict(trials=len(specs), runnable=len(runnable),
                typical_seconds=len(runnable) * (time_limit + STARTUP_ALLOWANCE),
                upper_seconds=len(runnable) * (time_limit + grace + STARTUP_ALLOWANCE),
                ae_trials=sum(1 for sp in runnable
                              if method_registry.METHOD_BY_ID[VARIANTS[sp['variant']]['method']]['uses_ae']))


def preflight(specs, *, time_limit, grace, cases, token, git, out_dir=None, solver_ms=AE_SOLVER_MS):
    """実験を始める前の確認（計算資源・AE の接続・実行時間の見積もり・コミットの状態）. 問題の一覧も返す."""
    import shutil
    estimate = estimate_seconds(specs, time_limit, grace, cases)
    env = environment_info()
    solver = solver_environment(token, solver_ms)
    disk = shutil.disk_usage(out_dir if out_dir and os.path.isdir(out_dir) else data.APP_DIR if hasattr(data, 'APP_DIR')
                             else os.getcwd())
    problems = []
    if estimate['ae_trials'] and not token:
        problems.append('AE を使う試行があるのに Amplify のトークンがありません')
    if estimate['ae_trials'] and token and not solver.get('engine_version'):
        problems.append('AE に接続できません: ' + str(solver.get('engine_error')))
    if (git or {}).get('dirty'):
        problems.append('未コミットの変更があります（記録するコミット SHA と実際のコードが一致しない）')
    if not (git or {}).get('commit'):
        problems.append('コミット SHA を取得できません')
    if disk.free < 2 * 1024 ** 3:
        problems.append('空きディスクが 2 GB 未満です')
    return dict(estimate=estimate, environment=env, solver=solver, disk_free_bytes=disk.free, git=git,
                problems=problems)


def manifest_for(args_dict, git, fingerprint, *, solver=None, environment=None, amplify_plan=None):
    """実験全体の記録（評価条件・コミット・入力データのハッシュ・ソルバー環境・実行環境・全パラメータ）."""
    variants = args_dict.get('variants', [])
    resolved = {v: trial_params(v, args_dict.get('time_limit', DEFAULT_TIME_LIMIT), 0,
                                args_dict.get('solver_ms', AE_SOLVER_MS)) for v in variants}
    return dict(evaluation_version=EVALUATION_VERSION, evaluation_draft=EVALUATION_DRAFT_VERSION,
                implementation=git, inputs=fingerprint, settings=args_dict, checkpoints=list(EVAL_CHECKPOINTS),
                amplify_plan=amplify_plan, solver=solver,
                environment=environment or environment_info(),
                variants={k: dict(VARIANTS[k], resolved_params_seed0=resolved[k],
                                  method_version=method_registry.METHOD_BY_ID[VARIANTS[k]['method']]['version'])
                          for k in variants},
                policy=dict(
                    adoption='制限時間までに独立検証を通った最良解だけを最終結果・評価時点に使う（猶予の間の解は after_limit に参考として残す）',
                    grace='猶予はプロセス終了・記録保存のためだけ',
                    success='制限時間までに最大回復数を達成した独立検証済みの計画があれば求解成功（制限時間到達と求解失敗を区別）',
                    truncation='総数え上げ型の探索打ち切りは近似条件として search_truncated に記録し、厳密解と混同しない',
                    solver_ms=f'AE の 1 回あたりの求解時間は {args_dict.get("solver_ms", AE_SOLVER_MS)} ms'))


# ------------------------------------------------------------
# 途中から再開できる実行（既存の結果は上書きしない）
# ------------------------------------------------------------
RESUME_KEYS = ('variants', 'cases', 'territories', 'trials', 'seed_base', 'time_limit', 'grace', 'solver_ms', 'order')


class ExperimentStore:
    """1 つの実験フォルダ.

    results/<試行の名前>.json … 試行ごとの生の記録（排他的に新規作成。既にあれば書かない＝上書きしない）
    trials/<run_id>.json      … ジョブの記録（Web と同じ形。run_id は毎回新しい）
    progress.jsonl            … 開始・終了・失敗の出来事（追記だけ）
    manifest.json             … 実験全体の記録（再開のたびに sessions へ追記）
    trials.csv・summary.*      … results/ から作り直す集計（派生ファイル）
    """

    def __init__(self, out_dir):
        self.out = out_dir
        self.results_dir = os.path.join(out_dir, 'results')
        self.manifest_path = os.path.join(out_dir, 'manifest.json')

    def exists(self):
        return os.path.exists(self.manifest_path)

    def create(self, manifest):
        if os.path.exists(self.out) and os.listdir(self.out):
            raise FileExistsError(f'{self.out} は空ではありません（既存の結果を上書きしません。続きは --resume）')
        os.makedirs(self.results_dir, exist_ok=True)
        manifest = dict(manifest, sessions=[])
        self._write_manifest(manifest)
        return manifest

    def load_manifest(self):
        with open(self.manifest_path, encoding='utf-8') as f:
            return json.load(f)

    def _write_manifest(self, manifest):
        tmp = self.manifest_path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, self.manifest_path)

    def check_resume(self, manifest, settings, git, *, allow_commit_change=False):
        """再開してよいか（同じ条件・同じコミットか）。違えば理由の一覧."""
        old = manifest.get('settings') or {}
        problems = [f'{k}: {old.get(k)!r} → {settings.get(k)!r}' for k in RESUME_KEYS if old.get(k) != settings.get(k)]
        old_commit = (manifest.get('implementation') or {}).get('commit')
        if old_commit != (git or {}).get('commit') and not allow_commit_change:
            problems.append(f'commit: {old_commit} → {(git or {}).get("commit")}')
        return problems

    def add_session(self, manifest, session):
        manifest.setdefault('sessions', []).append(session)
        self._write_manifest(manifest)

    def done_keys(self):
        if not os.path.isdir(self.results_dir):
            return set()
        return {name[:-5] for name in os.listdir(self.results_dir) if name.endswith('.json')}

    def load_results(self):
        records = []
        for name in sorted(os.listdir(self.results_dir)):
            if name.endswith('.json'):
                with open(os.path.join(self.results_dir, name), encoding='utf-8') as f:
                    records.append(json.load(f))
        return records

    def save_result(self, key, record):
        path = os.path.join(self.results_dir, key + '.json')
        tmp = path + f'.{os.getpid()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump({k: v for k, v in record.items() if k != 'view'}, f, ensure_ascii=False, default=str)
        try:
            os.link(tmp, path)            # 既にあれば失敗する（上書きしない）
        finally:
            os.remove(tmp)
        return path

    def log(self, **event):
        event.setdefault('at', time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        with open(os.path.join(self.out, 'progress.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + '\n')


def harness_error_record(spec, exc, tb, *, time_limit, grace, solver_ms):
    return dict(status='harness_error', trial=dict(spec, key=trial_key(spec), time_limit=time_limit, grace=grace,
                                                   solver_ms=solver_ms, variant_label=VARIANTS[spec['variant']]['label'],
                                                   evaluation_draft=EVALUATION_DRAFT_VERSION),
                outcome=dict(code='HARNESS_ERROR', label=f'{type(exc).__name__}: {exc}'[:300]), error_detail=tb,
                case=dict(id=spec['case']))


class AeGuard:
    """AE の利用制限・継続的な通信障害を見つけたら実験を一時停止させる.

    - 認証・利用制限（AUTHENTICATION・RATE_OR_QUOTA）のエラーが 1 回でも出たら止める
    - AE を使う試行で、呼び出しの半分以上が失敗した試行が consecutive 回続いたら止める
    """
    FATAL = {'AUTHENTICATION', 'RATE_OR_QUOTA'}

    def __init__(self, consecutive=3):
        self.consecutive = consecutive
        self.streak = 0

    def check(self, record):
        if not record.get('uses_ae') or not record.get('run_id'):
            return None
        t = ae_timing(record)
        if fatal := self.FATAL & set(t['error_categories']):
            return f'AE の利用制限・認証のエラー（{",".join(sorted(fatal))}）'
        failing = t['errors'] > 0 and t['errors'] * 2 >= max(1, t['calls'])
        if record.get('outcome', {}).get('code') == 'ERROR' and t['errors']:
            failing = True
        self.streak = self.streak + 1 if failing else 0
        if self.streak >= self.consecutive:
            return f'AE 呼び出しの半分以上が失敗した試行が {self.streak} 回続いた（{",".join(t["error_categories"])}）'
        return None


def run_experiment(store, manager, specs, manifest, *, time_limit, grace, solver_ms, cases, on_trial=None,
                   max_trials=None, guard=None):
    """未実行の試行を順に実行し、1 試行ごとに結果を保存する（途中で止めても、次回 --resume で続きから）."""
    import traceback
    done = store.done_keys()
    pending = [sp for sp in specs if trial_key(sp) not in done]
    if max_trials is not None:
        pending = pending[:max_trials]
    session = dict(started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), commit=(manager.git_version or {}).get('commit'),
                   dirty=(manager.git_version or {}).get('dirty'), already_done=len(done), pending=len(pending))
    store.add_session(manifest, session)
    for i, spec in enumerate(pending, 1):
        key = trial_key(spec)
        store.log(event='start', key=key)
        try:
            record = run_trial(manager, spec, time_limit=time_limit, grace=grace, cases=cases, solver_ms=solver_ms)
        except Exception as exc:     # 評価基盤の側の失敗も除外せず記録する
            record = harness_error_record(spec, exc, traceback.format_exc(), time_limit=time_limit, grace=grace,
                                          solver_ms=solver_ms)
        store.save_result(key, record)
        store.log(event='finish', key=key, outcome=(record.get('outcome') or {}).get('code'),
                  run_id=record.get('run_id'))
        if on_trial:
            on_trial(i, len(pending), spec, record)
        write_outputs(store.out, store.load_results(), manifest)
        reason = guard.check(record) if guard else None
        if reason:
            session['paused'] = reason
            store.log(event='paused', key=key, reason=reason)
            break
    session['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    manifest['sessions'][-1] = session
    store._write_manifest(manifest)
    return write_outputs(store.out, store.load_results(), manifest)

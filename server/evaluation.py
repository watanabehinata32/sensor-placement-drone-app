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
from server.jobs import EVAL_CHECKPOINTS, export_csv

EVALUATION_DRAFT_VERSION = 'v1.2-draft'
DEFAULT_TIME_LIMIT = 180.0
DEFAULT_TRIALS = 5
GRACE_SECONDS = 15.0       # 制限時間を過ぎてから計算用プロセスを止めるまでの猶予（後処理のため。値には使わない）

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


def trial_params(variant, time_limit, seed):
    """変種の固定パラメータに、共通の制限時間と試行の乱数シードを重ねる（方式が使わない項目は入れない）."""
    method = method_registry.METHOD_BY_ID[VARIANTS[variant]['method']]
    given = dict(VARIANTS[variant]['params'])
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


def plan_trials(variants, case_ids, territories, trials=DEFAULT_TRIALS, seed_base=0):
    """実行する試行の一覧（条件の順に、試行番号 0..trials-1。乱数シードは seed_base ＋ 試行番号）."""
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f'不明な変種: {unknown}（{sorted(VARIANTS)}）')
    return [dict(variant=v, case=c, territory=bool(t), trial=k, seed=seed_base + k)
            for c in case_ids for t in territories for v in variants for k in range(trials)]


def run_trial(manager, spec, *, time_limit=DEFAULT_TIME_LIMIT, grace=GRACE_SECONDS, poll=0.5, cases=None):
    """1 試行を実行して記録を返す（共通の制限時間＋猶予で止める）。対応していない条件は実行しない."""
    cases = cases or {c['id']: c for c in build_cases()}
    case = cases[spec['case']]
    variant = VARIANTS[spec['variant']]
    method = method_registry.METHOD_BY_ID[variant['method']]
    reason = check_supported(spec['variant'], case, spec['territory'])
    trial_info = dict(spec, variant_label=variant['label'], time_limit=time_limit, grace=grace,
                      evaluation_draft=EVALUATION_DRAFT_VERSION)
    if reason:
        return dict(status='unsupported', trial=trial_info, method_id=method['id'], outcome=dict(code='UNSUPPORTED',
                    label=reason), case=dict(id=case['id'], label=case['label']))
    conditions = data.attach_physical(case_conditions(case, spec['territory']), method)
    params = trial_params(spec['variant'], time_limit, spec['seed'])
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
                  'lower_bound_min']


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
    ran = [r for r in records if r.get('run_id')]
    rows = summarize(records)
    with open(os.path.join(out_dir, 'trials.csv'), 'w', encoding='utf-8', newline='') as f:
        f.write(export_csv(ran))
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


def manifest_for(args_dict, git, fingerprint):
    import platform
    try:
        import amplify
        sdk = amplify.__version__
    except Exception:
        sdk = None
    return dict(evaluation_version=EVALUATION_VERSION, evaluation_draft=EVALUATION_DRAFT_VERSION,
                implementation=git, inputs=fingerprint, settings=args_dict, checkpoints=list(EVAL_CHECKPOINTS),
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 machine=platform.machine(), cpu_count=os.cpu_count(), amplify_sdk=sdk),
                variants={k: VARIANTS[k] for k in args_dict.get('variants', [])})

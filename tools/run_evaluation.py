"""複数試行の比較実験を実行する（評価仕様 v1.2 案 §7〜§9。server/evaluation.py の CLI）.

例:
  # 構成と実行時間の見積もり、計算資源・AE の接続・コミットの状態を確かめる（実行しない）
  python3 tools/run_evaluation.py --comparison baseline --preflight
  # 構成を一覧で確かめるだけ（実行しない）
  python3 tools/run_evaluation.py --comparison enumeration_vs_cvrp --cases sample,8 --dry-run
  # 古典局所探索だけ（AE なし）で、配布サンプルを 2 試行・制限 30 秒
  python3 tools/run_evaluation.py --variants cvrp_local --cases sample --trials 2 --time-limit 30 --out runs/eval_try
  # ベースライン（全変種 × 全 7 ケース × 担当範囲あり・なし × 5 試行 × 180 秒）
  caffeinate -i python3 tools/run_evaluation.py --comparison baseline --amplify-plan free --out runs/baseline_2026-12
  # 止まったら（中断・停電・スリープなど）同じコマンドに --resume を付けて続きから
  caffeinate -i python3 tools/run_evaluation.py --comparison baseline --amplify-plan free --out runs/baseline_2026-12 --resume

出力（--out のフォルダ。既存の結果は上書きしない）:
  results/<試行の名前>.json … 試行ごとの生の記録（一度書いたら変えない。再開のときは実行済みとして飛ばす）
  trials/<run_id>.json      … ジョブの記録（Web と同じ形）
  progress.jsonl            … 開始・終了の出来事（追記だけ）
  manifest.json             … 評価条件・全パラメータ・コミット SHA・入力ハッシュ・Amplify SDK と AE エンジンの版・
                              利用プラン・実行環境・実行の区切り（sessions）
  trials.csv・trials.json・summary.csv・summary.json … results/ から毎回作り直す一覧と集計
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import evaluation  # noqa: E402
from server.eval_cases import build_cases, git_version  # noqa: E402
from server.jobs import JobManager  # noqa: E402

ALL_CASES = ['sample', '8', '16', '24', '32', '40', '44']


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--comparison', choices=sorted(evaluation.COMPARISONS),
                        help='比較実験の構成（変種と担当範囲を決める）')
    parser.add_argument('--variants', help=f'変種をカンマ区切りで（{",".join(sorted(evaluation.VARIANTS))}）')
    parser.add_argument('--cases', default=','.join(ALL_CASES), help='評価ケース（カンマ区切り）')
    parser.add_argument('--territory', choices=['none', 'on', 'both'], help='担当範囲（構成の既定を上書き）')
    parser.add_argument('--trials', type=int, default=evaluation.DEFAULT_TRIALS)
    parser.add_argument('--seed-base', type=int, default=0, help='試行 k の乱数シード ＝ seed-base ＋ k')
    parser.add_argument('--time-limit', type=float, default=evaluation.DEFAULT_TIME_LIMIT,
                        help='共通の制限時間（秒。前処理からの壁時計）')
    parser.add_argument('--grace', type=float, default=evaluation.GRACE_SECONDS,
                        help='制限時間後、計算用プロセスを止めるまでの猶予（秒。終了・保存のためだけ）')
    parser.add_argument('--solver-ms', type=int, default=evaluation.AE_SOLVER_MS, help='AE の 1 回あたりの求解時間')
    parser.add_argument('--order', choices=['condition', 'round'], help='試行の順（構成の既定を上書き）')
    parser.add_argument('--amplify-plan', help='Amplify の利用プラン（記録用。例: free / paid-2027-01）')
    parser.add_argument('--out', help='出力フォルダ')
    parser.add_argument('--resume', action='store_true', help='--out の実験を続きから（実行済みの試行は飛ばす）')
    parser.add_argument('--allow-commit-change', action='store_true', help='再開時にコミットが変わっていても続ける')
    parser.add_argument('--allow-dirty', action='store_true', help='未コミットの変更があっても実行する（ベースラインでは使わない）')
    parser.add_argument('--max-trials', type=int, help='今回実行する試行の上限（動作確認用）')
    parser.add_argument('--ae-failure-streak', type=int, default=3,
                        help='AE 呼び出しの半分以上が失敗した試行がこの回数続いたら一時停止（利用制限・認証エラーは 1 回で停止）')
    parser.add_argument('--dry-run', action='store_true', help='試行の一覧を出すだけで実行しない')
    parser.add_argument('--preflight', action='store_true', help='計算資源・AE の接続・実行時間の見積もりを出すだけ')
    args = parser.parse_args(argv)
    if not args.comparison and not args.variants:
        parser.error('--comparison か --variants を指定してください')
    return args


def _hours(seconds):
    return f'{seconds / 3600:.1f} 時間'


def print_preflight(report):
    est, env, solver = report['estimate'], report['environment'], report['solver']
    print('— 実行前の確認 —')
    print(f'試行 {est["trials"]}（実行するもの {est["runnable"]}、うち AE を使うもの {est["ae_trials"]}）')
    print(f'実行時間の見積もり：目安 {_hours(est["typical_seconds"])}・上限 {_hours(est["upper_seconds"])}'
          '（1 件ずつ順に実行）')
    print(f'計算機：{env.get("cpu_brand")}・{env.get("cpu_count")} コア・メモリ '
          f'{(env.get("memory_bytes") or 0) / 1024 ** 3:.0f} GB・空きディスク {report["disk_free_bytes"] / 1024 ** 3:.0f} GB')
    print(f'Amplify SDK {solver.get("sdk")}・AE エンジン {solver.get("engine_version")}・接続先 {solver.get("url")}'
          f'・トークン {"あり" if solver.get("token_present") else "なし"}')
    git = report['git'] or {}
    print(f'コミット {git.get("commit")}（{git.get("branch")}）・未コミットの変更 {"あり" if git.get("dirty") else "なし"}')
    for problem in report['problems']:
        print('問題：' + problem)
    if not report['problems']:
        print('問題なし')


def main(argv=None):
    args = parse_args(argv)
    preset = evaluation.COMPARISONS.get(args.comparison) or {}
    variants = args.variants.split(',') if args.variants else preset['variants']
    territories = dict(none=[False], on=[True], both=[False, True]).get(args.territory) or preset.get('territories',
                                                                                                    [False])
    order = args.order or preset.get('order', 'condition')
    case_ids = args.cases.split(',')
    cases = {c['id']: c for c in build_cases()}
    if unknown := [c for c in case_ids if c not in cases]:
        raise SystemExit(f'不明な評価ケース: {unknown}')
    specs = evaluation.plan_trials(variants, case_ids, territories, args.trials, args.seed_base, order)
    settings = dict(comparison=args.comparison, variants=variants, cases=case_ids, territories=territories,
                    trials=args.trials, seed_base=args.seed_base, time_limit=args.time_limit, grace=args.grace,
                    solver_ms=args.solver_ms, order=order)
    print(f'{len(specs)} 試行（変種 {variants} × ケース {case_ids} × 担当範囲 {territories} × {args.trials} 回）'
          f'・制限 {args.time_limit:g} 秒・AE {args.solver_ms} ms', flush=True)
    if args.dry_run:
        for spec in specs:
            reason = evaluation.check_supported(spec['variant'], cases[spec['case']], spec['territory'])
            print(evaluation.trial_key(spec), '→ 実行しない: ' + reason if reason else '')
        return 0
    from server.settings import amplify_token
    token = amplify_token()
    git = git_version()
    report = evaluation.preflight(specs, time_limit=args.time_limit, grace=args.grace, cases=cases, token=token,
                                  git=git, out_dir=args.out, solver_ms=args.solver_ms)
    print_preflight(report)
    if args.preflight:
        return 0
    if not args.out:
        raise SystemExit('--out を指定してください')
    blocking = [p for p in report['problems'] if not (args.allow_dirty and p.startswith('未コミット'))]
    if blocking:
        raise SystemExit('実行前の確認で問題があるため始めません')
    store = evaluation.ExperimentStore(args.out)
    if args.resume:
        if not store.exists():
            raise SystemExit(f'{args.out} に再開できる実験がありません')
        manifest = store.load_manifest()
        if problems := store.check_resume(manifest, settings, git, allow_commit_change=args.allow_commit_change):
            raise SystemExit('前回と条件が違うため再開しません: ' + '; '.join(problems))
    else:
        if store.exists():
            raise SystemExit(f'{args.out} には既に実験があります（上書きしません。続きは --resume）')
        manifest = store.create(evaluation.manifest_for(
            settings, git, evaluation.data_fingerprint(), solver=report['solver'],
            environment=report['environment'], amplify_plan=args.amplify_plan))
    manager = JobManager(git, manifest['inputs'], runs_dir=os.path.join(args.out, 'trials'))
    started = time.time()

    def on_trial(i, n, spec, record):
        s = record.get('summary') or {}
        print(f'[{i}/{n}] {evaluation.trial_key(spec)} → {(record.get("outcome") or {}).get("code")} '
              f'recovered={s.get("recovered")} last={s.get("recovery_min")} proven={s.get("max_recoverable_proven")} '
              f'({time.time() - started:.0f} 秒経過)', flush=True)

    rows = evaluation.run_experiment(store, manager, specs, manifest, time_limit=args.time_limit, grace=args.grace,
                                     solver_ms=args.solver_ms, cases=cases, on_trial=on_trial,
                                     max_trials=args.max_trials, guard=evaluation.AeGuard(args.ae_failure_streak))
    paused = (store.load_manifest().get('sessions') or [{}])[-1].get('paused')
    if paused:
        print('一時停止しました：' + paused + '（原因を確かめてから --resume で続きから）')
    remaining = len(specs) - len(store.done_keys())
    for row in rows:
        evaluated = [t for t, c in row['checkpoints'].items() if c['evaluated']]
        last = row['checkpoints'][max(evaluated)] if evaluated else row['checkpoints'][min(row['checkpoints'])]
        print(row['variant'], row['case'], 'territory' if row['territory'] else '', row['outcomes'],
              'success', last['success'], '/', row['trials'], 'median', last['recovery_min']['median'])
    print(f'未実行の試行 {remaining} 件' + ('（--resume で続きから）' if remaining else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

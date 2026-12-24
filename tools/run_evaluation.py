"""複数試行の比較実験を実行する（評価仕様 v1.2 案 §7〜§9。server/evaluation.py の CLI）.

例:
  # 構成を確かめるだけ（実行しない）
  python3 tools/run_evaluation.py --comparison enumeration_vs_cvrp --cases sample,8 --dry-run
  # 古典局所探索だけ（AE なし）で、配布サンプルを 2 試行・制限 30 秒
  python3 tools/run_evaluation.py --variants cvrp_local --cases sample --trials 2 --time-limit 30 --out runs/eval_try
  # 総数え上げ型 vs CVRP 型（全 7 ケース × 5 試行・180 秒）
  python3 tools/run_evaluation.py --comparison enumeration_vs_cvrp --out runs/eval_enum_cvrp

出力（--out のフォルダ）: trials/（試行ごとの記録 JSON）、trials.csv・trials.json（試行の一覧）、
summary.csv・summary.json（条件ごとの集計）、manifest.json（評価条件・コミット SHA・入力ハッシュ・実行環境）。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import evaluation  # noqa: E402
from server.eval_cases import build_cases, git_version, input_fingerprint  # noqa: E402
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
    parser.add_argument('--grace', type=float, default=evaluation.GRACE_SECONDS)
    parser.add_argument('--out', help='出力フォルダ')
    parser.add_argument('--dry-run', action='store_true', help='試行の一覧を出すだけで実行しない')
    args = parser.parse_args(argv)
    if not args.comparison and not args.variants:
        parser.error('--comparison か --variants を指定してください')
    return args


def main(argv=None):
    args = parse_args(argv)
    preset = evaluation.COMPARISONS.get(args.comparison) or {}
    variants = args.variants.split(',') if args.variants else preset['variants']
    territories = dict(none=[False], on=[True], both=[False, True]).get(args.territory) or preset.get('territories',
                                                                                                    [False])
    case_ids = args.cases.split(',')
    cases = {c['id']: c for c in build_cases()}
    if unknown := [c for c in case_ids if c not in cases]:
        raise SystemExit(f'不明な評価ケース: {unknown}')
    specs = evaluation.plan_trials(variants, case_ids, territories, args.trials, args.seed_base)
    settings = dict(comparison=args.comparison, variants=variants, cases=case_ids, territories=territories,
                    trials=args.trials, seed_base=args.seed_base, time_limit=args.time_limit, grace=args.grace)
    print(f'{len(specs)} 試行（変種 {variants} × ケース {case_ids} × 担当範囲 {territories} × {args.trials} 回）'
          f'・制限 {args.time_limit:g} 秒', flush=True)
    if args.dry_run:
        for spec in specs:
            reason = evaluation.check_supported(spec['variant'], cases[spec['case']], spec['territory'])
            print(spec, '→ 実行しない: ' + reason if reason else '')
        return 0
    if not args.out:
        raise SystemExit('--out を指定してください')
    git, fingerprint = git_version(), input_fingerprint()
    manifest = evaluation.manifest_for(settings, git, fingerprint)
    manager = JobManager(git, fingerprint, runs_dir=os.path.join(args.out, 'trials'))
    records = []
    started = time.time()
    for i, spec in enumerate(specs, 1):
        record = evaluation.run_trial(manager, spec, time_limit=args.time_limit, grace=args.grace, cases=cases)
        records.append(record)
        s = record.get('summary') or {}
        print(f'[{i}/{len(specs)}] {spec["variant"]} case={spec["case"]} territory={spec["territory"]} '
              f'trial={spec["trial"]} → {(record.get("outcome") or {}).get("code")} recovered={s.get("recovered")} '
              f'last={s.get("recovery_min")} proven={s.get("max_recoverable_proven")} '
              f'({time.time() - started:.0f} 秒経過)', flush=True)
        evaluation.write_outputs(args.out, records, manifest)     # 途中で止めても、それまでの結果が残るように
    rows = evaluation.write_outputs(args.out, records, manifest)
    for row in rows:
        evaluated = [t for t, c in row['checkpoints'].items() if c['evaluated']]
        last = row['checkpoints'][max(evaluated)] if evaluated else row['checkpoints'][min(row['checkpoints'])]
        print(row['variant'], row['case'], 'territory' if row['territory'] else '', row['outcomes'],
              'success', last['success'], '/', row['trials'], 'median', last['recovery_min']['median'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

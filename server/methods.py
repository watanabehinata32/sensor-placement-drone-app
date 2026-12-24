"""Phase 2 の解法の一覧（画面のプルダウン・詳細パラメータ・説明の正本）.

新しい解法や目的関数を足すときは、
  1. ここの METHODS に 1 項目を足す（表示名・説明・役割・使うパラメータ・既定値・対応する制約）
  2. server/worker.py の RUNNERS に同じ id の実行関数を足す
だけでよい。画面（web/app.js）は /api/phase2/methods の答えからプルダウンと入力欄を作るので、書き換え不要。

既定値は各方式の既存の実験設定に合わせている（出典は default_source に書く）。
アルゴリズム本体（core/）は変更しない。ここは「どの関数をどの設定で呼ぶか」だけを決める。
"""
from copy import deepcopy

# ------------------------------------------------------------
# パラメータの定義（全方式で共通の意味。どの方式が使うかは METHODS 側で決める）
# ------------------------------------------------------------
PARAMS = {
    'search_seconds': dict(label='全体探索時間', unit='秒', type='float', min=1, max=1800, step=1,
                           help='探索全体の壁時計の上限。前処理（道路網・候補・最大フロー・初期解）は含まない方式がある（方式の説明を参照）'),
    'solver_ms': dict(label='AEの1ジョブあたりの求解時間', unit='ミリ秒', type='int', min=1, max=10000, step=500,
                      help='Amplify AE に渡す time_limit_ms。残り時間が短いときは方式側で短くする'),
    'max_deadlines': dict(label='締切探索の最大回数', unit='回', type='int', min=0, max=200, step=1,
                          help='異なる締切 D を試す回数の上限（同じ D の再試行は数えない）'),
    'retries': dict(label='同じ締切の再試行回数', unit='回', type='int', min=0, max=10, step=1,
                    help='AE で解が見つからなかった締切を、同じ条件でもう一度解く回数'),
    'resolution_min': dict(label='締切探索の時間分解能', unit='分', type='float', min=0.001, max=60, step=0.5,
                           help='上の端と下の端の差がこれ以下になったら締切探索を止める'),
    'delta_min': dict(label='直接最小化の時間刻み', unit='分', type='float', min=0.01, max=60, step=0.5,
                      help='最大回復時刻を二値で表すときの量子化幅'),
    'group_size': dict(label='部分問題の対象車両数', unit='台', type='choice', choices=[2, 3],
                       help='1 回の AE で巡回を作り直す車両の台数'),
    'warmup_seconds': dict(label='初回古典局所探索時間', unit='秒', type='float', min=0, max=1800, step=1,
                           help='古典初期計画のあと、共通チェックポイントを作るまでの古典局所探索の時間（全体探索時間に含む）'),
    'seed': dict(label='乱数シード', unit='', type='int', min=0, max=2**31 - 1, step=1,
                 help='古典局所探索の乱数。AE 自体にはシードを渡せない（AE の結果は試行ごとに変わり得る）'),
    'penalty': dict(label='罰則の強さ（倍率）', unit='倍', type='float', min=0.1, max=100, step=0.5,
                    help='ルート選択 QUBO の罰則係数に掛ける倍率'),
    'time_power': dict(label='回復時刻の和の次数', unit='乗', type='choice', choices=[1, 2],
                       help='AE の目的。1 = 各車の最後の回復時刻 T[v] の和（従来）、2 = T[v] の 2 乗和（補助変数 τ[v] を使う二次式）。'
                            '最終計画の採否はどちらも「回復数 → 最後の回復時刻」の辞書式で変わらない'),
    'square_delta_min': dict(label='2乗和の量子化幅', unit='分', type='float', min=0.01, max=60, step=0.5,
                             help='2 乗和のときの τ[v] の刻み。締切 T[v] ≤ D はそのまま課すので、刻みで締切の判定は変わらない'),
    'max_iterations': dict(label='1つの締切での割当QUBOの最大反復回数', unit='回', type='int', min=1, max=200, step=1,
                           help='同じ締切 D で「割当 QUBO → 車両別 DP → カット」をくり返す上限'),
}

# 担当範囲（supports.territory）: 拠点ごとに回復できるセンサーを所属市町村で限定する（data/territories.json）。
# 主力の総数え上げ型・CVRP 型だけが対応する。担当割当型は比較・検証用として限定なしのまま保持する。
CVRP_PROBLEM_NOTES = [
    '目的は辞書式（① 回復数最大 → ② その回復数のまま最後の回復時刻を最小）。「全車帰着」を目的にはできない',
    '通信断は44基まで（評価仕様 v1.1 の範囲。core/phase2_cvrp_deadline.prepare_cvrp の制限）',
    '1 飛行 1 基。予備バッテリーは全体 0〜1 個（積んだ車は +4 飛行）を、予備配分ごとに探索する',
    '離陸候補は 250 m 間隔＋区間端点＋センサー最寄り点。同じ位置の点だけを統合（0 m）し、離陸可能道路は trunk・primary・secondary',
    '帰着できない巡回は不可。帰着時刻は参考値で、目的には入れない',
]
APP_NETWORK_NOTES = [
    '道路網はアプリ従来の前処理（離陸候補 250 m 間隔＋端点＋最寄り点、1 m 以内の点を統合）を使う。CVRP 型の候補集合とは一致しない',
]

METHODS = [
    dict(
        id='enumeration', label='総数え上げ型', family='route_enumeration',
        version='ルート全列挙＋締切 D 二分探索（main 08da6d0 の core/phase2.py）',
        summary='拠点ごとに車 1 台が回るルートを全部数え上げ、「どのルートを選ぶか」を QUBO にして Amplify AE で選ぶ。'
                '締切 D より遅いルートを外して解き直す二分探索で、最後の回復時刻を縮める。',
        roles=dict(classical='前処理（走行時間・離陸地点）、ルートの全列挙（1 台の最大飛行回数は自動）、二分探索の制御、予定表と検証',
                   annealing='ルート選択 QUBO（各拠点の台数以下・各センサー 1 回）を締切ごとに 1〜2 回解く'),
        uses_ae=True, params=['solver_ms', 'penalty'],
        defaults=dict(solver_ms=3000, penalty=1.0),
        default_source='README・main の既定（Amplify 3000 ms・罰則 1 倍）',
        supports=dict(territory=True, end_mode_return=True, spare_battery=False, max_down=None, seed=False, time_budget=False),
        problem_notes=APP_NETWORK_NOTES + [
            '予備バッテリーは扱わない（1 台 5 飛行まで）。評価仕様の「予備 1 個」とは条件が異なる',
            '1 台の最大飛行回数を ceil(回れる数 ÷ 台数)+1（上限 5）で打ち切る近似。厳密解ではない',
            '全体の時間上限はない（二分探索が収束するまで。中断は可能）。最大回復数・理論下界は計算しない',
        ],
        sources=['core/phase2.py', 'core/routing.py', 'core/preprocess.py'],
    ),
    dict(
        id='hybrid', label='担当割当型ハイブリッド', family='assignment_hybrid',
        version='車両割当 QUBO＋車両別 DP v0.5（phase2-hybrid-v0.5 → phase2-cvrp-v0.5 に含まれる core/phase2_hybrid.py）',
        summary='最大フローで回復できる最大数と初めの計画を古典で求め、締切 D の二分探索の中で「車への担当割当」を QUBO で、'
                '担当が決まった車の巡回順を車両別 DP で求める。DP が間に合わないと示した担当はカットとして次の QUBO から外す。',
        roles=dict(classical='最大フロー（最大回復数の上界）、初期計画の古典改善、車両別 DP、証明済み下界、独立検証',
                   annealing='担当割当 QUBO（予備バッテリーの配分を含む）を締切ごとにくり返し解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'resolution_min', 'max_iterations'],
        defaults=dict(search_seconds=60, solver_ms=3000, resolution_min=1.0, max_iterations=12),
        default_source='solve_hybrid の既定（60 秒・刻み 1 分・反復 12 回）とアプリの Amplify 3000 ms',
        supports=dict(territory=False, end_mode_return=True, spare_battery=True, max_down=None, seed=False, time_budget=True),
        problem_notes=APP_NETWORK_NOTES + [
            '予備バッテリーを扱う（全体 1 個・1 台 0〜1 個・+4 飛行。scenario.json の値）',
            'API では回復締切・帰着締切・担当禁止も指定できる（画面からは指定しない）',
        ],
        sources=['core/phase2_hybrid.py', 'core/phase2_assignment.py', 'core/phase2_dp.py', 'core/phase2_maxflow.py',
                 'core/phase2_initial.py', 'core/phase2_bounds.py', 'core/phase2_verify.py'],
    ),
    dict(
        id='cvrp_feasibility', label='CVRP型・feasibility', family='cvrp',
        version='CVRP 締切探索 v0.2/v0.3（phase2-cvrp-v0.5 425e00e）',
        summary='最大フローと古典初期計画のあと、締切 D の二分探索で「D 以内に全担当を回れる訪問枠の割当」を'
                ' Amplify AE（Constraint モード）で探す。目的なし（実行可能解の探索）。',
        roles=dict(classical='候補・代表行列、最大フロー、初期計画、下界、AE 解の全候補 DP と独立検証、締切の更新',
                   annealing='締切つき訪問枠モデル（feasibility）を締切ごとに解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'max_deadlines', 'retries', 'resolution_min'],
        defaults=dict(search_seconds=60, solver_ms=3000, max_deadlines=16, retries=1, resolution_min=1.0),
        default_source='tools/run_cvrp_deadline.py の既定',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=False, time_budget=True),
        problem_notes=CVRP_PROBLEM_NOTES, objective='feasibility',
        sources=['core/phase2_cvrp.py', 'core/phase2_cvrp_deadline.py', 'core/phase2_cvrp_model.py',
                 'core/phase2_cvrp_ae.py', 'core/phase2_cvrp_cache.py'],
    ),
    dict(
        id='cvrp_sum', label='CVRP型・sum', family='cvrp',
        version='CVRP 締切探索 v0.2/v0.3（phase2-cvrp-v0.5 425e00e）',
        summary='feasibility と同じ締切探索で、締切つきモデルの目的を「各車の回復終了時刻（代表地点）の合計」の最小化にする。',
        roles=dict(classical='候補・代表行列、最大フロー、初期計画、下界、AE 解の全候補 DP と独立検証、締切の更新',
                   annealing='締切つき・回復終了時刻合計最小化の訪問枠モデルを締切ごとに解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'max_deadlines', 'retries', 'resolution_min',
                              'time_power', 'square_delta_min'],
        defaults=dict(search_seconds=60, solver_ms=3000, max_deadlines=16, retries=1, resolution_min=1.0,
                      time_power=1, square_delta_min=1.0),
        default_source='tools/run_cvrp_deadline.py の既定（--objective sum）。2 乗和は phase2-sqsum で追加（既定は 1 乗和）',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=False, time_budget=True),
        problem_notes=CVRP_PROBLEM_NOTES, objective='sum',
        sources=['core/phase2_cvrp.py', 'core/phase2_cvrp_deadline.py', 'core/phase2_cvrp_model.py',
                 'core/phase2_cvrp_ae.py', 'core/phase2_cvrp_cache.py'],
    ),
    dict(
        id='cvrp_direct', label='CVRP型・直接最小化', family='cvrp',
        version='CVRP 直接最小化 v0.3（phase2-cvrp-v0.5 425e00e）',
        summary='締切を探索せず、最大回復時刻を時間刻みの二値変数で表したモデルを Amplify AE で解き、最大回復時刻を直接最小化する。',
        roles=dict(classical='候補・代表行列、最大フロー、初期計画、下界、AE 解の全候補 DP と独立検証',
                   annealing='最大回復時刻（量子化）を目的とする訪問枠モデルを予備配分ごとに解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'delta_min'],
        defaults=dict(search_seconds=60, solver_ms=3000, delta_min=1.0),
        default_source='tools/run_cvrp_deadline.py の既定（--objective direct --delta-min 1）',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=False, time_budget=True),
        problem_notes=CVRP_PROBLEM_NOTES,
        sources=['core/phase2_cvrp_direct.py', 'core/phase2_cvrp_deadline.py', 'core/phase2_cvrp_model.py',
                 'core/phase2_cvrp_ae.py'],
    ),
    dict(
        id='cvrp_subproblem_ae', label='CVRP型・部分問題型AE', family='cvrp_checkpoint',
        version='CVRP 部分問題 AE v0.4（phase2-cvrp-v0.5 425e00e、v0.5 の比較方式 B）',
        summary='古典初期計画と初回古典局所探索で共通チェックポイントを作り、最遅車両を含む 2〜3 台の部分問題を選んで'
                ' Amplify AE で巡回を作り直す（逐次実行）。対象外の車両は固定し、全候補 DP と独立検証で採否を決める。',
        roles=dict(classical='初期計画、初回古典局所探索（チェックポイント）、部分問題の選択、全候補 DP、独立検証',
                   annealing='選んだ 2〜3 台の部分問題（締切つき sum モデル）を 1 件ずつ解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'group_size', 'warmup_seconds', 'seed',
                              'time_power', 'square_delta_min'],
        defaults=dict(search_seconds=60, solver_ms=3000, group_size=3, warmup_seconds=10, seed=0,
                      time_power=1, square_delta_min=1.0),
        default_source='tools/run_cvrp_subproblem.py / run_cvrp_parallel.py の既定（60 秒・初回 10 秒・3000 ms・3 台・シード 0）',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=True, time_budget=True),
        problem_notes=CVRP_PROBLEM_NOTES + ['予備配分はチェックポイントで最良だった配分に固定して部分問題を解く'],
        sources=['core/phase2_cvrp_hybrid.py', 'core/phase2_cvrp_subproblem.py', 'core/phase2_cvrp_local.py',
                 'core/phase2_cvrp_deadline.py', 'core/phase2_cvrp_model.py', 'core/phase2_cvrp_ae.py'],
    ),
    dict(
        id='cvrp_parallel_ae', label='CVRP型・並行探索型AE', family='cvrp_checkpoint',
        version='CVRP 並行探索 AE v0.5（phase2-cvrp-v0.5 425e00e、比較方式 C）',
        summary='共通チェックポイントから、全予備配分の古典局所探索を続けながら、3 台の部分問題 AE を同時に最大 1 件進める。'
                ' AE の応答は投入時点・最新の計画の両方に結合して検証し、改善すれば古典探索へ戻す。',
        roles=dict(classical='初期計画、初回古典局所探索、全予備配分の古典局所探索（AE と並行）、応答の結合・DP・独立検証',
                   annealing='3 台の部分問題（締切つき sum モデル）を別プロセスで非同期に 1 件ずつ解く'),
        uses_ae=True, params=['search_seconds', 'solver_ms', 'warmup_seconds', 'seed', 'time_power', 'square_delta_min'],
        defaults=dict(search_seconds=60, solver_ms=3000, warmup_seconds=10, seed=0, time_power=1, square_delta_min=1.0),
        default_source='tools/run_cvrp_parallel.py の既定（60 秒・初回 10 秒・3000 ms・シード 0。部分問題は 3 台固定）',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=True, time_budget=True,
                      overlap=True),
        problem_notes=CVRP_PROBLEM_NOTES + ['部分問題の車両数は 3 台に固定（core の実装どおり）'],
        sources=['core/phase2_cvrp_parallel.py', 'core/phase2_cvrp_hybrid.py', 'core/phase2_cvrp_subproblem.py',
                 'core/phase2_cvrp_local.py', 'core/phase2_cvrp_ae.py'],
    ),
    dict(
        id='cvrp_local', label='古典局所探索', family='cvrp_checkpoint',
        version='CVRP 古典反復局所探索（phase2-cvrp-v0.5 425e00e、比較方式 A）',
        summary='アニーリングを使わない比較用。部分問題型・並行探索型と同じ共通チェックポイントから、'
                '全予備配分の古典反復局所探索（反転・移動・交換・挿入＋摂動）を全体探索時間まで続ける。',
        roles=dict(classical='初期計画、初回古典局所探索、反復局所探索、全候補 DP、独立検証',
                   annealing='使わない'),
        uses_ae=False, params=['search_seconds', 'warmup_seconds', 'seed'],
        defaults=dict(search_seconds=60, warmup_seconds=10, seed=0),
        default_source='tools/run_cvrp_parallel.py の方式 A（60 秒・初回 10 秒・シード 0）',
        supports=dict(territory=True, end_mode_return=False, spare_battery=True, max_down=44, seed=True, time_budget=True),
        problem_notes=CVRP_PROBLEM_NOTES,
        sources=['core/phase2_cvrp_local.py', 'core/phase2_cvrp_hybrid.py', 'core/phase2_cvrp_deadline.py'],
    ),
]
METHOD_BY_ID = {m['id']: m for m in METHODS}
LEGACY_IDS = {}   # 旧 API の method 名 → 新 id（enumeration・hybrid は同じ名前のまま）


def catalog():
    """画面に渡す解法とパラメータの定義（コピーを返す）."""
    return dict(methods=deepcopy(METHODS), params=deepcopy(PARAMS))


def resolve_params(method_id, given):
    """既定値に画面の値を重ね、型と範囲を確かめる。方式に関係のない項目はエラーにする."""
    method = METHOD_BY_ID.get(method_id)
    if method is None:
        raise ValueError(f'不明な解法です: {method_id}')
    given = dict(given or {})
    unknown = set(given) - set(method['params'])
    if unknown:
        raise ValueError(f'{method["label"]} では使わない設定です: {", ".join(sorted(unknown))}')
    out = dict(method['defaults'])
    for key, value in given.items():
        spec = PARAMS[key]
        try:
            if spec['type'] == 'int':
                value = int(value)
                if float(value) != float(given[key]):
                    raise ValueError
            elif spec['type'] == 'float':
                value = float(value)
            elif spec['type'] == 'choice':
                value = int(value)
                if value not in spec['choices']:
                    raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f'{spec["label"]} の値が不正です: {given[key]!r}') from None
        if spec['type'] in ('int', 'float') and not (spec['min'] <= value <= spec['max']):
            raise ValueError(f'{spec["label"]} は {spec["min"]}〜{spec["max"]} で指定してください')
        out[key] = value
    if 'warmup_seconds' in out and 'search_seconds' in out and out['warmup_seconds'] > out['search_seconds']:
        raise ValueError('初回古典局所探索時間は全体探索時間以下にしてください')
    return out

# センサー配置と災害時ドローン巡回（sensor_app）

企業のお題「新緑県 広域観測網の最適化問題」の一段階目（センサーの配置）と二段階目（災害時のドローン巡回）を、
1 つの Web サイトで解くアプリです。計算は Python（FastAPI）、画面は HTML と JavaScript です。
ソルバーは Fixstars Amplify AE。二段階目は Amplify だけで解く（一段階目だけ、トークンがないとき確認用に手元のタブーサーチ）。

## 起動のしかた（Mac）

```bash
cd sensor_app
python3 -m pip install -r requirements.txt     # 最初の 1 回だけ
cp .env.example .env                            # 最初の 1 回だけ。.env を開いて AMPLIFY_TOKEN= の後ろにトークンを書く
python3 -m uvicorn server.main:app --port 8000
```

ブラウザで http://127.0.0.1:8000 を開きます。止めるときはターミナルで Ctrl + C。
画面右上に「ソルバー: Amplify AE」と出ていれば、トークンが読めています。

## 使い方

1. 最初に「一段階目から」か「二段階目から（厳密解の配置／保存した配置ファイル）」を選ぶ。
2. **① 配置**: 「QUBO で配置を計算」。結果は地図（種類ごとの色とカバー円）と市町村ごとの表に出る。
   「配置をファイルに保存」で placement.json に保存でき、あとで読み込める。
3. **② 被害**: 地図のクリックで通行止め（道路）と通信断（センサー）を切り替える。震源を置いてまとめてつくることもできる。
   最初はサンプルの地震（資料 p.6 の図から読み取ったもの）が入っている。車・バッテリー・QUBO の重みは「詳しい設定」。
4. 「ドローンの巡回を計算」→ **③ 結果**: 車ごとの走行ルート・ドローンの飛行・回復時刻と、車ごとの時刻表。
   地図の下の ▶ とスライダーで、車（道路の速さどおり）とドローン（🛸）の動きを再生できる（1・5・10 倍）。
   センサーは回復した時刻に赤から緑に変わり、左上に「○○分：回復 n 基」と車ごとの状態が出る。時刻表の横棒を押すとその時刻へ飛ぶ。
   「被害を変える」で ② に戻って解き直せる。① をやり直すと、設置しなくなったセンサーは通信断から外れる（知らせが出る）。

## 初期値と判定

- 一段階目: マス目 500 m・λ_cov 4・制限時間 5000 ミリ秒・罰則（1 地点 1 台、α・β）は重みなし（= 1）。
  前回の公開版（Render、GitHub の Optimal-Sensor-Placement-in-Two-Dimensions）と同じ。
  中央市のカバー率下限は元データの 100% から 95% に下げている。センサー性能表・市町村の必要値表は「詳しい設定」で変えられる。
- 判定はゆるみなし（カバー率が下限に少しでも届かなければ ✗）。前回の版にあった「0.1 ポイントまでおまけ」はやめた。
- 二段階目: Amplify の制限時間 3000 ミリ秒で ④ルートの選択 を 1 回解く（②は今は飛ばしている）。前提は次の「二段階目で置いている仮定」。

## フォルダの中身

| 場所 | 中身 |
|---|---|
| `server/main.py` | 計算の窓口（/api/...）。画面から条件を受け取り、core の計算を呼んで答えを返す |
| `server/settings.py` | .env からトークンを読む |
| `core/phase1.py` | 一段階目の QUBO（phase2_app/page_phase1.py の式をそのまま移したもの） |
| `core/preprocess.py` | 二段階目 ① 前処理（走行時間・届く離陸地点・飛行の数え上げ・対応不能の判定） |
| `core/phase2.py` | 二段階目 ② 飛行の選択 QUBO → ③ ルートの数え上げ → ④ ルートの選択 QUBO → ⑤ 後処理 |
| `core/routing.py` | 時間の数え方（走行・準備・充電）と、ルートから予定表を作る評価 |
| `web/` | 画面（index.html・app.js・style.css）。地図は Leaflet（web/vendor に同梱） |
| `data/` | 配布データ・厳密解の配置・道路データ。今は data/roads_company（先方の本データ、2026-11-04）を使う。data/roads は前の仮データ（phase2_roads_v2） |

## 窓口（API）の一覧

| 窓口 | すること |
|---|---|
| GET `/api/map` | 地図データ（県・市町村・候補地点・道路・拠点・凡例の色）とサンプルの被害 |
| POST `/api/phase1/solve` | 一段階目を解く |
| POST `/api/phase1/check` | 読み込んだ配置のコストと達成状況 |
| GET `/api/phase1/exact` | 厳密解の配置（保存ファイルを読むだけ） |
| POST `/api/damage` | 震源から被害をつくる |
| POST `/api/preprocess` | ドローンで届かないセンサーの判定 |
| POST `/api/phase2/solve` → GET `/api/phase2/jobs/{番号}` | 二段階目を解く（受付番号で進み具合を問い合わせる） |

## 二段階目で置いている仮定（2026-11-11 時点）

先方のお題に書かれていない点や、こちらで決めた点。値は `core/config.py` と `phase2_roads_company/loader_config.json`。

**ドローン**
- 速度 40 km/h、1 回の飛行は 15 分まで。センサーの真上で 3 分滞空した時点で「回復」とする。
- 離陸地点からセンサーまでは直線で飛び、同じ離陸地点に戻る。
- 1 回の飛行で回るセンサーは 1 基（今のデータでは、2 基を 15 分で回れる組が無い）。
- 片道の届く距離は約 4 km（(15 分 − 3 分) × 40 km/h ÷ 2）。どの離陸地点からも届かないセンサーは「対応不能」として外す。

**車と離陸地点**
- 車は 8 台（県庁 4・西南市役所 2・北東町役場 2）。最後は自分の拠点に戻る。同じ拠点の車は性能が同じとして扱う。
- 走る速さは道路の種類で決める（高速 60・ランプ 30・国道 40・主要地方道 30・一般県道 20 km/h）。通行止めの区間は通らない。
- 離陸できるのは国道・主要地方道・一般県道の上だけ（高速道路では止まれない）。候補は 250 m おき（区間の端と、センサーに最も近い点も加える）。
- 離陸地点に着いてから離陸まで、準備に 10 分かかる。

**バッテリー**
- 着陸後、次に飛ぶまで充電 30 分。充電は走行中・準備中も進む（次の離陸までの待ちは「充電 30 分」と「走行 ＋ 準備 10 分」の長い方）。
- 1 台が飛べる回数はバッテリーで 5 回まで（お題の「内蔵 4 回」を「出発時の満充電 1 回 ＋ 充電 4 回」と読んだ）。
- 予備バッテリー：従来方式（ルート列挙）は扱わない。ハイブリッド方式は扱う（全体 1 個・1 台 0〜1 個・積むと飛べる回数 +4 回。
  個数と回数は scenario.json から読む。予備は回数だけを増やし、充電時間は変えない、という仮のモデル）。
- 従来方式で 1 台が飛ぶ最大回数は自動で決める：回れるセンサー数 ÷ 台数 の切り上げ ＋ 1、上限 5 回（サンプルでは 3 回）。
- 道路は向きなしで最短経路を求める（一方通行は扱わない。今の企業データには一方通行の区間は無い。あれば前処理の warnings に数が出る）。

**解き方**
- ②飛行の選択（集合被覆）は今は飛ばし、①で見つけた離陸地点を全部 ③ で使う。
- ③ではルートを拠点ごとに作り、回るセンサーの組が同じなら「最後の回復」が一番早い 1 本だけ残す。
- ④の式：H ＝ A ×（未回収の数）＋（各ルートの最後の回復時刻³ の合計、時間単位）＋ λ ×（各拠点で選ぶルートが台数以下、の罰則）＋ λ ×（各センサーはちょうど 1 回、の罰則）。
  お題の目的①（回復数を最大）は A で、目的②（最後の回復時刻を最小）は 3 乗の合計で近づけている（最後の回復時刻そのものを最小にする式ではない）。
- どの車がどのルートを走るかは、⑤で拠点ごとに 1 号車から順に割り当てる。

## わかっている課題

- 回れなかったセンサーは付け足さず、③ に「⚠ 未回収」と出す。決まり（罰則）を守れていない所も ③ に出す。
- 1 台が飛ぶ最大回数が 4・5 回になる大きな被害では、ルートの候補が数千〜1 万本に増えて重くなる（サンプル 3 回なら 1,407 本）。
- サンプル地震（Mac・Amplify 1 回、2026-11-11）：14 基すべて回収・違反なし、最後の回復 142.62 分・全車帰着 207.26 分。

## まだ入れていないもの（後で）

- 厳密解で解く機能（どんな条件で比べるかを決めてから）
- アニメーションの「次の回復まで進む」「1 台だけ表示」

## 確認用の小さな道具（tools/）

- `python3 tools/check_phase2.py` … サンプルの地震で二段階目を 1 回解き、後処理で足した数などを 1 行で出す（httpx が要る）
- `python3 tools/try_phase1_settings.py` … 一段階目を重み・制限時間を変えて何通りか解く

## 二段階目のハイブリッド方式（試作）

二段階目の「詳しい設定」→「巡回の解き方」で「車両割当QUBOと車両別DP」を選べます。既定はルートを列挙する従来方式です。ハイブリッド方式は車両への担当割当をアニーリングで生成し、固定された担当の巡回順を車両ごとの動的計画法で計算します。目的は「①回復数を最大 → ②その数のまま最後の時刻を最小」の順で、2 段で解きます。

- 段1：最大フロー（古典の計算）で回復数の **上界** と担当を求め、DP で時刻表にして初めの計画（上の端）にする。最大フローは帰着や充電待ちを見ない緩めた問題なので、その数が実際に回復できるとは限らない。検証済みの計画が上界と同じ数を回復できたときだけ、回復数が最大と証明できる（`max_recovered_proven`）
- 段2：「N* 基を回復して、全部 締切 D 以内に終わる計画はあるか」を二分探索する。D は上の端と下の端（各センサーの最短回復時刻の N* 番目）の真ん中。見つかれば上の端をその終了時刻に、見つからなければ「探索上の暫定下限」だけを D に動かし（「証明済み下界」は動かさない）、差が 1 分以下になったら止める

最適性の証明状態（v0.3。詳しくは [docs/phase2_hybrid_specification.md](docs/phase2_hybrid_specification.md) 10 節）：

| 項目 | 値 |
|---|---|
| `steps.hybrid.optimality`（全体） | `PROVEN`（回復数が最大 かつ 時刻が厳密に最短）／`PROVEN_WITHIN_TOLERANCE`（回復数が最大 かつ 最短との差が許容誤差＝刻み幅以内）／`NOT_PROVEN`／`NO_SOLUTION` |
| `steps.hybrid.time_optimality`（回復数を固定したときの時刻） | `PROVEN_EXACT`／`PROVEN_WITHIN_TOLERANCE`／`NOT_PROVEN` |
| `steps.hybrid.optimality_detail` | 回復数の状態（`PROVEN_MAX`/`NOT_PROVEN`）と上界、上の端・証明済み下界・暫定下限・ギャップ・許容誤差、下界の食い違い（`bound_errors`） |
| `steps.hybrid.no_solution_reason` | 計画が無いとき：`PROVEN_INFEASIBLE`（数学的に無理と証明）／`NOT_FOUND`（探索で見つからなかっただけ） |
| `violations` | 採用した計画を、DP とは別の数え方（`core/phase2_verify.py`）で確かめた違反の一覧（空なら違反なし） |

回復数が未証明なら、時刻の差が 0 でも全体は `PROVEN` にならない（v0.2 ではなっていた）。最短回復時刻と下界は、走行時間の表の最短経路の閉包で計算する（表が丸めで三角不等式を少し破っていても正しい）。

各 D では、DP が「この車にこの担当の組は D に間に合わない」と示した組を次の QUBO で選べないようにして解き直します（新しく外す組が出なくなったら、その D はやめる）。全体の計算時間は 60 秒まで、1 つの D で解き直すのは 12 回までです。アニーリングで見つからないことは「無理」の証明ではないので、得られた解は「見つけた中で最短」で、大域最適の証明には使えません。

`POST /api/phase2/solve` の既存項目に `"method": "hybrid"` を追加すると試せます。任意項目は `recovery_deadlines`（センサーID → 回復締切）、`return_deadlines`（車両ID → 帰着締切）、`forbidden_assignments`（`[センサーID, 車両ID]` の一覧）、`allow_unserved`（既定 `true`。 `false` は前処理で到達可能と判定された全対象の回復が必須）です。締切は出発からの分数で、指定時刻ちょうどを含みます。車両IDは例えば拠点 `B1` の1号車なら `B1-1` です。`steps.hybrid.has_solution` は指定条件を満たす計画の有無を示し、従来の `feasible` は到達可能な全対象が回復した場合に真になります。

探索のログは `steps.hybrid.iteration_log`（1 回の「割当 QUBO → DP」ごとに 1 行。段1の最大フローは 0 行目）と `steps.hybrid.totals`（合計）に入ります。各行の項目：締切 `deadline`、`lower_bound_proven`（証明済み下界）・`lower_bound_search`（暫定下限）、`candidates`（候補ごとの結果と実際の最後の回復時刻。時刻が出ていないものは null）、`best_end`（その時点の最良）、`anneal_seconds`・`anneal_calls_total`、`dp_seconds`・`dp_states`・`dp_transitions`、`qubo`（変数・補助変数・二次の結合の数）、`cuts_total`・`cuts_active`、`violations`（決まりを破った解の、破った内容ごとの数）、`cache_hits`（キャッシュは未実装なので null）、`elapsed_seconds`（探索開始からの秒数）、`qubo_build_seconds`（QUBO の組み立て時間）。`totals` には `qubo_build_seconds`・`max_flow_seconds` も入ります。

### テストと検証（v0.3）

- 単体テスト（Amplify を使わない。約 40 秒）：`python3 -m unittest discover -s tests -v`
  - `tests/oracle.py` は core の部品を使わずに全部試す厳密解の計算。`test_phase2_v03_exact.py` はこれと比べ、`test_phase2_v03_qubo.py` は QUBO の全ビット列を調べる
- Amplify を使う統合テスト（トークンが要る。約 80 秒）：`RUN_AMPLIFY_INTEGRATION=1 python3 -m unittest discover -s tests -p "test_integration_amplify.py" -v`
- 企業データでの性能ベースライン：`python3 tools/run_hybrid_baseline.py --runs 3`（結果は `docs/baseline/` に JSON と CSV。トークンが無ければ「未実施」と記録）

設計書・検証結果・ベースラインは `docs/` にあります：
[phase2_hybrid_specification.md](docs/phase2_hybrid_specification.md)・[phase2_hybrid_v0.3_validation.md](docs/phase2_hybrid_v0.3_validation.md)・[phase2_hybrid_v0.3_baseline.md](docs/phase2_hybrid_v0.3_baseline.md)・[phase2_hybrid_v0.4.md](docs/phase2_hybrid_v0.4.md)・[phase2_hybrid_v0.5.md](docs/phase2_hybrid_v0.5.md)（v0.5：下界の強化・2 次の代理費用・2 基の衝突・締切の決め方。計測ツールの `--strategy`・`--classical-only` など）（v0.4：初期解の古典改善・DP キャッシュ・Amplify の時間の記録。計測ツールは `--no-initial`・`--no-cache` で各改善を切れる）

## 二段階目：Web アプリでの解法選択（2026-12-10、ブランチ phase2-web-solver-select）

② の「最適化方式」で解法を選び、同じ災害条件で回復計画を作って比べられます。アルゴリズム本体（core/）は変えず、
既存の関数を既存の実験設定どおりに呼びます。

| 最適化方式 | 呼ぶ関数（ソース） | 既定値（既存実験の設定） |
|---|---|---|
| 総数え上げ型 | `core/phase2.solve_phase2`（main 08da6d0 のルート全列挙＋締切 D 二分探索） | AE 3000 ms・罰則 1 倍 |
| 担当割当型ハイブリッド | `core/phase2_hybrid.solve_hybrid`（v0.5） | 60 秒・AE 3000 ms・刻み 1 分・反復 12 回 |
| CVRP型・feasibility / sum | `core/phase2_cvrp_deadline.solve_deadline_cvrp` | 60 秒・3000 ms・締切 16 回・再試行 1・分解能 1 分 |
| CVRP型・直接最小化 | `core/phase2_cvrp_direct.solve_direct_cvrp` | 60 秒・3000 ms・刻み 1 分 |
| CVRP型・部分問題型AE | `prepare_hybrid_checkpoint` → `continue_hybrid_cvrp(group_size, solver)` | 60 秒・初回 10 秒・3000 ms・3 台・シード 0 |
| CVRP型・並行探索型AE | `prepare_hybrid_checkpoint` → `core/phase2_cvrp_parallel.continue_parallel_cvrp` | 60 秒・初回 10 秒・3000 ms・シード 0 |
| 古典局所探索 | `prepare_hybrid_checkpoint` → `continue_hybrid_cvrp()`（v0.5 の比較方式 A） | 60 秒・初回 10 秒・シード 0 |

- 解法の一覧・パラメータ・説明・対応できる制約は `server/methods.py` だけに書く。新しい解法や目的関数（例：CVRP の 2 乗和・3 乗和）は、
  ここに 1 項目と `server/worker.py` の `RUNNERS` に実行関数を足せば、画面（プルダウン・入力欄）は変更不要。2 乗和・3 乗和は未実装。
- 求解は別プロセス（`server/worker.py`）で行うので、長い求解中も画面は止まらない。同時に実行するのは 1 件まで（計算時間の比較のため）。
- 実行中は、処理段階・経過時間・AE の投入/応答回数・独立検証を通った現時点の最良解・最終回復時刻の推移を表示する（取れない値は出さない）。
- 「中断」は計算用プロセスを止める（ローカルの待機の打ち切り）。Amplify のリモートジョブは取り消さない（SDK に手段がない）ことと、
  投入中だったかを記録する。中断時点の検証済み最良解はサーバー本体で再検証して保持する。
- 結果は「基本結果」「計算性能」「回復計画」で共通の形に表示する。算出できない値は 0 ではなく「計測対象外」「未計測」。
  AE 方式で古典の解が残った場合は「古典計算による解（アニーリングの成功ではない）」と明示する。
- 評価ケース（`server/eval_cases.py`）：EVALUATION.md v1.1 の配布サンプルと 8・16・24・32・40・44 基。選ぶと Phase 1 厳密解の配置・
  通信断・通行止め・車両・運用条件（予備 1 個 +4 飛行）が仕様どおりに設定される。地図で変えると任意の条件に戻る。
- 結果は `web_runs/`（git 管理外）に JSON で保存し、④ で比較・JSON/CSV 出力できる（評価ケース・入力条件・入力ファイルの SHA-256・
  解法・パラメータ・コミット・環境を含む）。

窓口：`GET /api/phase2/methods`、`GET /api/eval/cases`、`POST /api/phase2/solve`（`method`・`params`・`case_id`）、
`GET /api/phase2/jobs/{id}`、`POST /api/phase2/jobs/{id}/cancel`、`GET /api/phase2/runs`、`GET /api/phase2/runs/{id}`、
`GET /api/phase2/runs/export?format=json|csv&ids=...`、`DELETE /api/phase2/runs/{id}`。

解法間で異なる問題設定（画面の「問題設定・対応できる制約」にも表示）：
- CVRP 型は通信断 44 基まで・「最後の回復時刻」だけが目的（「全車帰着」は不可）・離陸候補は同じ位置だけ統合。
- 担当割当型はアプリ従来の前処理（離陸候補を 1 m 以内で統合）で、候補集合が CVRP 型と一致しない（比較・検証用に保持）。
- 総数え上げ型は 2026-12-24（phase2-evaluation-unify）から、CVRP 型と同じ物理条件・予備バッテリー・共通の最大回復数を使う（下記）。
  1 台の最大飛行回数（探索の打ち切り）が物理上限より小さいときは近似として記録する。

## 二段階目：評価条件の統一と複数試行の評価基盤（2026-12-24、ブランチ phase2-evaluation-unify）

総数え上げ型と CVRP 型を同じ条件で比べるための実装。詳細は [phase2_evaluation_unify.md](docs/phase2_evaluation_unify.md)、
評価仕様の更新案は [EVALUATION_v1.2_draft.md](docs/EVALUATION_v1.2_draft.md)（main の EVALUATION.md v1.1 は未変更）。

- 共通の物理条件 common-v1（`core/physical.py`）：250 m 間隔＋区間端点＋最寄り点、同じ位置だけ統合、一方通行を守る、丸めない時間、1 飛行 1 基
- 総数え上げ型の予備バッテリー（通常 5・予備あり 9 飛行、全体 1 個）。物理上限と探索の打ち切りを分けて記録
- 共通の最大回復数と理論下界（`core/phase2_common_bounds.py`）。証明は「独立検証済みの計画が上界と一致」のときだけ
- 共通の制限時間と評価時点（10・30・60・180 秒）の検証済み最良解、結果の種別（COMPLETED・TIME_LIMIT・TIMEOUT_*・VARIABLE_LIMIT など）
- 複数試行：`python3 tools/run_evaluation.py --comparison enumeration_vs_cvrp --out runs/eval`（構成：`enumeration_vs_cvrp`・
  `territory`・`sum_vs_sqsum`・`local_vs_parallel`。`--dry-run` で一覧だけ）。試行ごとの JSON、試行一覧と集計の CSV・JSON を出力
- ベースライン計測（構成 `baseline`。計画は [baseline_plan_2026-12.md](docs/baseline_plan_2026-12.md)）：
  `--preflight` で計算資源・AE 接続・見積もりを確認、`--resume` で途中から再開（既存の結果は上書きしない）。
  制限時間後の解は最終結果に使わない、AE は 1 回 3,000 ms に固定、AE の求解時間と通信・待機時間を分けて記録

## Render で公開する

1. https://dashboard.render.com/blueprint/new?repo=https://github.com/watanabehinata32-png/sensor-placement-drone-app を開く（render.yaml を読む）
2. AMPLIFY_TOKEN の欄にトークンを貼る
3. 「Apply」（作成）を押す。数分で URL ができる（無料プランは、しばらく使わないと止まり、次に開くと起動に 1 分ほどかかる）

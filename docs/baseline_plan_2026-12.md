# Phase 2 ベースライン計測の計画（2026 年 12 月・Amplify 有料プラン利用前）

## 目的
- 1 月の Amplify 有料プラン利用期間に、同じ条件で再実験する。
- 環境変更の前後で、性能を比べるための基準を取る。
- 評価条件は EVALUATION v1.2 案（`docs/EVALUATION_v1.2_draft.md`）に従う。

## 条件
| 項目 | 内容 |
|---|---|
| 方式（変種） | 総数え上げ型、CVRP 全体探索型（1 乗和・2 乗和）、CVRP 並行探索型（1 乗和・2 乗和）、古典局所探索型 |
| 担当範囲 | 限定なし・あり |
| 評価ケース | 配布サンプル、通信断 8・16・24・32・40・44 基（v1.1 のまま） |
| 試行 | 各条件 5 回（乱数シード 0〜4） |
| 制限時間 | 180 秒（前処理から独立検証までを含む壁時計） |
| 評価時点 | 10・30・60・180 秒（1 回の 180 秒の実行の中で記録する。時点ごとに別の実行はしない） |
| AE の求解時間 | 1 回 3,000 ms（評価基盤が固定して渡す） |
| 猶予 | 15 秒（プロセスの終了と記録の保存のためだけ。制限時間後の解は最終結果に使わない） |
| 試行の順 | 全条件の 1 回目 → 全条件の 2 回目 → …（途中で止まっても、どの条件も同じ回数がそろう） |

- 合計 6 変種 × 7 ケース × 2 × 5 回 ＝ **420 試行**。うち AE を使うのは 350 試行。
- 計算時間がゆがまないよう、1 件ずつ順に実行する。

## 計算資源と実行時間（2026-12-24 に確認）
| 項目 | 確認結果 |
|---|---|
| 計算機 | Apple M5・10 コア・メモリ 24 GB・空きディスク 677 GB・電源接続 |
| Amplify | SDK 1.7.3・AE エンジン 1.4.1+Ampere・接続先 optigan.fixstars.com・トークンあり・接続確認済み |
| 実行時間 | 目安 21.6 時間・上限 23.3 時間（420 試行 ×（180 秒＋起動 5 秒）、上限は猶予 15 秒も含む） |
| 記録の容量 | 1 試行あたり数百 KB 程度。合計でも数百 MB 以内の見込み |

- 総数え上げ型の大きいケースは、数え上げが 180 秒で終わらないため、ほぼ毎回 180 秒かかる。
  - 対象：担当範囲なしの 24 基以上、担当範囲ありの 32 基以上。
- 小さいケースの一部は早く終わるので、実際は目安より短くなる見込み。
- 年内（12 月 31 日まで）に、1 回の連続実行（約 1 日）で全条件を終えられる見込み。
  - 途中で止まっても `--resume` で続きから実行できる。

### AE の使用量の見込み
- CVRP 型の AE は、180 秒の間に約 3 秒ごとに呼び出される。1 試行あたり求解時間は約 2〜3 分、呼び出しは約 50 回。
- 総数え上げ型は呼び出しが少なく、実際の求解時間も短い（配布サンプルで 10 回・計 0.5 秒）。
- AE を使う 350 試行の合計は、**求解時間で約 12 時間・呼び出し約 1 万 5 千回**の見込み。
- 無料プランの利用上限（月あたりの実行時間・呼び出し回数など）は、手元からは取得できない。
  - **Fixstars Amplify の管理画面で、上限が足りるか確認が必要。**
  - 2026-12-24 に利用者が公式サイトで確認：無料の評価・検証プランは、累計の実行回数・実行時間とも無制限と案内されている。
- 自動の一時停止（`--ae-failure-streak`、既定 3）：
  - 認証・利用制限のエラーが 1 回でも出たら止める。
  - AE 呼び出しの半分以上が失敗した試行が 3 回続いたら止める。
  - 止まった理由は manifest.json の `sessions[].paused` と progress.jsonl に残る。原因を確かめてから `--resume` で続ける。

## 記録するもの
| 記録 | 場所 |
|---|---|
| コミット SHA・ブランチ・未コミットの変更の有無 | manifest.json `implementation`、各試行 `implementation` |
| データのハッシュ（入力ファイルの SHA-256、担当範囲の定義、評価ケースの定義） | manifest.json `inputs` |
| Amplify SDK の版、AE エンジンの版、接続先、利用プラン | manifest.json `solver`・`amplify_plan`、CSV `ae_engine_versions` |
| 実行環境（CPU・メモリ・OS・Python・主なパッケージの版） | manifest.json `environment` |
| 実行日時 | manifest.json `sessions`、progress.jsonl、各試行の `created_at`・`finished_at` |
| 全パラメータ | manifest.json `settings`・`variants`、各試行の `params` |
| 生の試行結果 | results/<試行の名前>.json（AE 呼び出しごとの記録、events、評価時点の値を含む） |
| AE の時間の内訳 | CSV `ae_execution_seconds`（求解）、`ae_queue_seconds`（キュー待ち）、`ae_wall_seconds`（往復）、`ae_comm_wait_seconds`（通信・待機） |
| タイムアウト・変数上限超過・通信エラー | outcome（TIME_LIMIT・TIMEOUT_NO_SOLUTION・TIMEOUT_ENUMERATION・VARIABLE_LIMIT・ERROR・HARNESS_ERROR）、CSV `ae_errors`・`ae_error_categories`・`ae_timeouts` |

## 実行方法
1. 評価基盤の修正をコミットする（未コミットの変更があると、実行前の確認で止まる）。
2. 実行前の確認：

   ```
   python3 tools/run_evaluation.py --comparison baseline --preflight
   ```

3. 実行（スリープを防ぐため `caffeinate -i` を付ける）：

   ```
   caffeinate -i python3 tools/run_evaluation.py --comparison baseline --amplify-plan free --out runs/baseline_2026-12
   ```

   - まず全 84 条件の 1 回目だけを実行して（`--max-trials 84`）、通信エラー・利用制限・記録内容を確かめてから、`--resume` で残りを実行する。
4. 止まったときは、同じコマンドに `--resume` を付けて続きから実行する。
   - 実行済みの試行は飛ばし、既存の結果は上書きしない。
   - 前回と条件やコミットが違うと再開しない。
5. 終わったら、`runs/baseline_2026-12/` を保存する。集計は summary.csv・summary.json。

## 1 月の再実験
- 同じコミットで、`--amplify-plan` だけを変えて別のフォルダに出力する。

  ```
  caffeinate -i python3 tools/run_evaluation.py --comparison baseline --amplify-plan paid-2027-01 --out runs/baseline_2027-01
  ```

- 比べる前に、2 つの manifest.json で次の点を確認する。
  - 同じもの：`inputs`（データのハッシュ）、`settings`、`variants`、`implementation.commit`。
  - 違うもの：`solver`（AE エンジンの版）、`amplify_plan`。
- AE にはシードを渡せないので、AE を使う方式の試行は再現できない。比べるのは 5 試行の分布（中央値・最良・ばらつき・成功率）。

## 注意
- 実行中に同じ計算機で重い処理をすると、計算時間がゆがむ。
- 試行の途中で止めると、その試行は結果が残らず、再開時にもう一度実行される。どこで止めたかは progress.jsonl に残る。
- 結果の解釈（どの方式が良いかなど）は、計測が終わってから行う。

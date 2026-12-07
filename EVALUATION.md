# Phase 2 共通評価仕様 v1.1（2026-12-08）
 
## 0. AI・開発者への指示
Phase 2 の実装、比較実験、性能報告を行う前に本書を読むこと。目的は異なる定式化を同一条件で比較すること。main の本書を正本とする。既存実装のデフォルト値と本書が異なる場合、黙ってデフォルトに従わず、評価用の設定を明示し、未対応なら未対応と報告すること。下記の「暫定統一案」はチーム確認前の提案であり、確定事項と区別する。仕様変更は版を更新し、異なる版の結果を同条件として比較しない。
 
## 1. 目的と範囲（合意済み）
- 評価軸は大規模問題への対応、計算速度、解の精度の3つ。
- 実験A（配布サンプル）は基礎性能の確認。実験B（通行止めなし）は、車両8台・予備バッテリー1個の飛行能力を使い切る44基までの規模に各解法が対応できるかを確認する。
- 現段階の開発目標は通信断44基まで。センサーの優先度は全基同一。45基以上や優先度付き回復は次段階とし、今回の必須評価には含めない。
- Phase 2 の目的は辞書式に (1) 回復数最大化、(2) その最大回復数を維持したまま最後の回復時刻を最小化。総巡回時間や帰着時刻を主目的に置き換えない。
 
## 2. 共通入力（Phase 1 配置固定）
Phase 1 は再計算しない。保存済みの整数計画による厳密解として記録されている配置を評価の固定入力とする。最適性自体は本書作成時に再証明していない。コストが同じ別配置への差し替えは禁止。
 
| 市町村 | ID接頭辞 | 広域型 | 標準型 | 高精度型 | 設置数 | コスト | 未設置番号 |
|---|---|---:|---:|---:|---:|---:|---|
| 西海市 | P01 | 0 | 8 | 2 | 10 | 880 | なし |
| 南山町 | P02 | 3 | 4 | 2 | 9 | 1380 | なし |
| 西南市 | P03 | 0 | 3 | 4 | 7 | 460 | 3,5,8 |
| 北西市 | P04 | 0 | 2 | 8 | 10 | 520 | 1 |
| 北嶺村 | P05 | 0 | 9 | 2 | 11 | 980 | なし |
| 中央市 | P06 | 2 | 0 | 7 | 9 | 880 | なし |
| 東南村 | P07 | 0 | 2 | 11 | 13 | 640 | なし |
| 北東町 | P08 | 0 | 1 | 10 | 11 | 500 | 6,10 |
| 合計 | | 5 | 29 | 46 | 80 | 6240 | 6地点 |
 
単価は広域型300、標準型100、高精度型40。候補86地点のうち80基設置。座標・種類・IDを固定する。市町村ID M01〜M08 と候補地点ID P01_1 等を混同しない。座標は data_transformed.json の municipalities[].candidate_locations をIDで結合する。
 
### 固定データの識別子
以下は2026-12-08時点で main と phase2-hybrid が一致している Git blob SHA（git hash-object で照合可能）。変更された入力は別版として扱う。
 
| パス | Git blob SHA |
|---|---|
| data/phase1_exact_placement.json | 980b4e227715cb2a5ee81c2585529e58c59e4ede |
| data/data_transformed.json | dae92c528fbce44ba107d2f22c35d5e27fa3a7c7 |
| data/roads_company/scenario.json | 01d59eb80610449727a9fe2b22dfcbbdda1ff16b |
| data/roads_company/road_nodes.geojson | 799a62724b75f9eb05636911a36c4195b7b800c8 |
| data/roads_company/road_segments.geojson | 7152100ea64e3a75e49f8ed2f7df3833b403338b |
| data/roads_company/facilities.geojson | 5572026fd6a9ebf4a346237be74e8246cc1aa4e0 |
| data/roads_company/loader_config.json | 490be27f3cbb1fa13910925d605613b07b4d9212 |
 
他チームメンバーの実装も同一入力を使用すること（同一性は未確認）。data/roads の旧仮データを混用しない。
 
## 3. 共通の運用条件
以下は配布シナリオとこれまでの議論に基づく評価条件。
- 車両8台：B1 県庁4台（N00164）、B2 西南市役所2台（N00276）、B3 北東町役場2台（N00407）。車両ごとにドローン1機。
- 飛行速度40 km/h、最大飛行15分、滞空3分、往復距離上限20 km、通信半径0 m。離陸地点に戻る。1飛行1基を現在の評価モデルとする（44基の目標の前提）。1基の片道到達距離4 km。
- 準備10分、着陸後充電30分。走行・準備中の充電を認め、次の離陸までの時間は max(30分, 走行時間＋準備10分)。回復時刻はセンサー地点の滞空終了時刻。
- 通常車は初期満充電1回＋内蔵充電4回で最大5飛行。予備バッテリーは全体で1個、1車両に最大1個、追加4飛行（最大9飛行）。全車合計44飛行。予備の時刻への影響は現時点では考慮しない仮定。既存コードの spare_total=0 等をそのまま使わない。
- 道路速度 km/h：motorway 60、motorway_link 30、trunk 40、primary 30、secondary 20。速度倍率1.0。閉鎖区間は走行不可。離陸可能道路は trunk、primary、secondary。
- 44は容量による上限で、地理的到達性・帰着等による最大回復数は別途検証する。44基全回復を無条件に正解としない。
 
### チーム確認が必要な暫定統一案
- 離陸候補：現行アプリと同じ250m間隔＋区間端点＋センサーから道路への最寄り点。道路ノード限定方式と混同しない。候補生成・座標・距離計算を共通化する。
- 各車両は出発拠点に帰着可能であること。帰着時刻は参考指標とし、最後の回復時刻には加えない。
- 1車両の探索上限 ceil(センサー数/車両数)+1 などは物理制約ではない。使用する場合は近似として記録し、厳密解と称さない。
- 上記の離陸地点・帰着条件・予備バッテリー解釈・1飛行1基モデルは比較開始前にチームで確認する。異なる条件で報告済みの130.08分や142.62分は共通条件の正解として固定しない。
 
## 4. 実験A：配布サンプル（基礎評価）
data/roads_company/scenario.json (sample_01) を被害条件としてそのまま使用する。通信断18基・通行止め34区間。18基は固定配置にすべて存在する。
- 南山町 P02_1, P02_7
- 中央市 P06_2, P06_5, P06_8, P06_9
- 東南村 P07_1〜P07_12
既存の報告では14基回復・4基対応不能だが、共通条件で独立検証して確定する。最大回復数を満たすか、最後の回復時刻、計算時間、制約違反を確認する。
 
## 5. 実験B：規模別評価（通行止めなし）

- 配置、道路網、車両、飛行条件は実験Aと同じ。 `closed_segments=[]` とし、通信断センサーのみ変更する。
- 固定配置の設置済みセンサーのうち、下記の共通判定で回復可能なものだけを使う。市町村 P01〜P08 の順に、各市町村から該当するセンサーを1基ずつ選ぶ。市町村内はID末尾の整数の昇順とし、未設置・到達不能の地点を飛ばす。選び終わった市町村は以後の巡から外す。
- 1つの順序を生成し、先頭N基を通信断にする。Nを増やすと末尾にIDを追加する。主評価ケースは N=8,16,24,32,40,44。必要に応じて1〜44の任意の整数で追加評価する。0は動作確認用。
- 本方式は再現性を優先した単一の規模系列。地理的に偏った被害への一般化は別途評価する。

### 共通の到達可能性判定

通行止めのない共通道路網で、車両がある拠点から到達し、同じ拠点へ戻れる離陸可能区間を調べる。離陸可能区間は離陸可の属性を持つ trunk、primary、secondary とする。固定データでは一方通行がなく、3拠点は同じ道路連結成分にある。

センサー座標から各区間の折れ線上の最近点までの直線距離をメートル座標で求める。最短距離が4,000 m以下なら回復可能とする。4,000 mは、往復20 kmの距離上限と、片道・復路の飛行および3分滞空を15分以内に行う条件のうち、厳しい方から求める。この判定には、解法ごとの離陸候補の間引きや探索上限を使わない。区間への最近点を離陸点にすれば、共通条件での1基飛行を構成できる。

設置済み80基のうち77基が回復可能。到達不能の `P02_6`、`P07_13`、`P08_13` を飛ばす。南山町の6巡目は、最寄りの離陸可能区間まで約4.785 kmの `P02_6` を飛ばし、次の設置済みで回復可能な `P02_7`（約2.691 km）を選ぶ。

### 固定データでのID一覧と最大回復数

各ケースの通信断IDは、表の先頭から該当行までの連結とする。例えば44基は最初の5巡の40基に `P01_6`、`P02_7`、`P03_9`、`P04_7` を追加する。

| 通信断N | 前のケースから追加するID（選択順） | 最大回復数 |
|---:|---|---:|
| 8 | `P01_1`, `P02_1`, `P03_1`, `P04_2`, `P05_1`, `P06_1`, `P07_1`, `P08_1` | 8 |
| 16 | `P01_2`, `P02_2`, `P03_2`, `P04_3`, `P05_2`, `P06_2`, `P07_2`, `P08_2` | 16 |
| 24 | `P01_3`, `P02_3`, `P03_4`, `P04_4`, `P05_3`, `P06_3`, `P07_3`, `P08_3` | 24 |
| 32 | `P01_4`, `P02_4`, `P03_6`, `P04_5`, `P05_4`, `P06_4`, `P07_4`, `P08_4` | 32 |
| 40 | `P01_5`, `P02_5`, `P03_7`, `P04_6`, `P05_5`, `P06_5`, `P07_5`, `P08_5` | 40 |
| 44 | `P01_6`, `P02_7`, `P03_9`, `P04_7` | 44 |

選んだ全基の離陸点にどの拠点からも往復できる。44基を通常車7台に5基ずつ、予備を積む1台に9基割り当て、各車が担当の離陸点を順に巡って帰着する計画を構成できる。各飛行の準備・充電時間は待機を含めて満たせる。実験Bには回復・帰着の時刻の上限がないため、44基すべてを回復できる。この計画から取り除く基を増やせば、各接頭辞のケースでも全基を回復できる。したがって表の最大回復数は各ケースの通信断数に等しい。最後の回復時刻の最適値は別途評価する。

### 参考生成コード

リポジトリ直下で実行する。共通の入力読み込みを使い、折れ線に対する最近点の計算から通信断IDを生成する。

```python
from collections import defaultdict
from copy import deepcopy
import json
from math import dist
from pathlib import Path

from core.data_io import load_sensors
from core.road_loader import load_roads

data_dir = Path("data")
road_dir = data_dir / "roads_company"
placement = json.loads((data_dir / "phase1_exact_placement.json").read_text(encoding="utf-8"))
base = json.loads((road_dir / "scenario.json").read_text(encoding="utf-8"))
sensors = load_sensors(data_dir / "data_transformed.json")
network = load_roads(
    str(road_dir / "road_segments.geojson"),
    str(road_dir / "road_nodes.geojson"),
    str(road_dir / "loader_config.json"),
)
base_nodes = [b["node_id"] for b in base["drone_bases"] if b["vehicles"] > 0]
launchable = set(base["vehicle"]["launchable_highways"])
drone = base["drone"]
speed_m_per_min = drone["cruise_speed_kmh"] * 1000 / 60
round_trip_m = min(
    drone["max_round_trip_km"] * 1000,
    (drone["max_flight_time_min"] - drone["on_station_time_min"]) * speed_m_per_min,
)
reach_m = round_trip_m / 2  # 通信半径0 m、1飛行1基


def point_to_segment_m(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    squared_length = dx**2 + dy**2
    if squared_length == 0:
        return dist(point, a)
    fraction = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / squared_length
    fraction = min(1.0, max(0.0, fraction))
    return dist(point, (a[0] + fraction * dx, a[1] + fraction * dy))


def node_xy(node_id):
    node = network.nodes[node_id]
    return node["x"], node["y"]


lines = []
for segment in network.launch_segments(base_nodes, closed=()):
    if segment.road_class in launchable:
        points = [node_xy(segment.u), *segment.coords[1:-1], node_xy(segment.v)]
        lines.extend(zip(points, points[1:]))

placed_ids = {p["id"] for p in placement["placed"]}
nearest_m = {
    sensor_id: min(point_to_segment_m(sensors[sensor_id][:2], a, b) for a, b in lines)
    for sensor_id in placed_ids
}
reachable = {sensor_id for sensor_id, distance in nearest_m.items() if distance <= reach_m}
groups = defaultdict(list)
for sensor_id in reachable:
    prefix, number = sensor_id.rsplit("_", 1)
    groups[prefix].append((int(number), sensor_id))
for group in groups.values():
    group.sort()
order = [
    groups[prefix][k][1]
    for k in range(max(map(len, groups.values())))
    for prefix in sorted(groups)
    if k < len(groups[prefix])
]
assert len(order) == len(set(order)) == len(reachable) == 77
assert placed_ids - reachable == {"P02_6", "P07_13", "P08_13"}


def scale_scenario(n):
    if not 0 <= n <= 44:
        raise ValueError("v1.1 evaluation supports 0..44")
    scenario = deepcopy(base)
    scenario.update(
        scenario_id=f"scale_{n:02d}",
        title=f"規模別評価：通信断{n}基・通行止めなし",
        description="固定配置・回復可能なセンサーの市町村ラウンドロビン順（評価仕様 v1.1）",
        comm_down_sensors=order[:n],
        closed_segments=[],
    )
    return scenario


# 固定データで上記の構成による最大回復数を検証する。
assert not any(segment.oneway for segment in network.segments)
assert set(base_nodes) <= network.reachable_nodes(base_nodes[:1], closed=())
vehicles = sum(b["vehicles"] for b in base["drone_bases"])
builtin_flights = 1 + base["dock"]["internal_charges"]
spare_total = base["fleet"]["total_spare_batteries"]
extra_flights = base["dock"]["charges_per_spare_battery"]
assert (vehicles, builtin_flights, spare_total, extra_flights) == (8, 5, 1, 4)
flight_capacity = vehicles * builtin_flights + spare_total * extra_flights
assert scale_scenario(44)["comm_down_sensors"][40:] == ["P01_6", "P02_7", "P03_9", "P04_7"]
previous = []
for n in (8, 16, 24, 32, 40, 44):
    scenario = scale_scenario(n)
    ids = scenario["comm_down_sensors"]
    assert len(ids) == len(set(ids)) == n and set(ids) <= reachable
    assert ids[:len(previous)] == previous and scenario["closed_segments"] == []
    max_recovered = min(len(ids), flight_capacity)
    assert max_recovered == n
    print(f"N={n}, 最大回復数={max_recovered}: {', '.join(ids)}")
    previous = ids
```

## 6. 比較対象と共通評価
ルート列挙型（改良版を含む）、DP＋担当割当型、CVRP型（適用可能性を検討中）、古典厳密解法（基準）、その他の方式を同じ入力で比較する。未実装方式を実装済みと扱わない。
 
| 評価軸 | 記録する内容 |
|---|---|
| 大規模対応 | 通信断数、到達可能数、変数数（補助・スラックを含む）、候補数、完走/タイムアウト/メモリ不足/未対応 |
| 計算速度 | 前処理、候補生成、初期解、ソルバー、通信・待ち時間、後処理、全体の壁時計時間（秒） |
| 解の精度 | 実回復数、最大回復数の証明有無、最後の回復時刻（分）、厳密最適値または妥当な下界との差、制約違反、成功率 |
 
- 回復数が異なる結果を回復時刻だけで優劣判定しない。まず回復数を比較する。同じ回復数の場合のみ時刻を比較する。
- 最適値が証明されていれば相対誤差 = (実測時刻−最適時刻)/最適時刻。正の下界しかなければ下界との差を別の指標として表示し、最適値との誤差と混同しない。回復数が一致しない場合や分母0は算出対象外。
- 独立した検証器でID、回復の重複、車両、閉鎖区間、到達性、飛行・充電・準備・帰着条件、予備バッテリー配分、時刻を確認する。
- 厳密解法は候補集合が完全で、同一の運用条件で最適性が証明された場合のみ厳密最適値と記録する。アニーリングで解が見つからないことは実行不能の証明ではない。
- 実験ごとに仕様版、入力ハッシュ、アルゴリズム名、コードのコミットSHA、設定、ソルバー名、実行環境、乱数シード（可能なら）、制限時間、試行番号を保存する。比較時の計測範囲をそろえる。
- 確率的手法は複数試行（暫定案：各5回）とし、全試行を保存する。最良値だけでなく中央値、ばらつき、実行可能解の成功率を報告する。時間上限は比較前にチームで決める。
- 同じ問題に対する異なる制限・前処理・ソルバーは区別して報告。QUBOの変数数は締切ごとに変わる場合、最大値と各呼び出しの値を残す。
 
## 7. 実装時の確認事項
- 配置の80基とコスト6240、候補86地点を検証する。
- sample_01 の通信断18基・閉鎖34区間、全IDの存在を検証する。
- 規模系列の件数、重複なし、設置済みIDのみ、閉鎖なし、市町村内の数値順、入れ子関係をテストし、§5のID一覧と照合する。
- 共通道路網と飛行条件から全対象の回復可能性を確認する。南山町は `P02_6` を飛ばして `P02_7` を選ぶ。
- 予備1個を含む容量制約と、各主評価ケースの最大回復数を検証する。44基ケースでは全44基の回復・帰着が可能なことを確認する。
- 評価基盤を既存アルゴリズムから分離する（例：bench/）。共通入力、独立検証、結果出力、各アルゴリズムのアダプターを整備する。現時点では仕様書のみ。
 
## 8. 次段階
44基までの対応を検証した後、重要センサーの優先度、45〜80基の通信断、複数の被害分布・通行止めへの対応を検討する。現段階でこれらを必須制約に追加しない。

## 9. 変更履歴

| 版 | 日付 | 変更内容 |
|---|---|---|
| v1.1 | 2026-12-08 | 実験Bを共通道路網と飛行条件で回復可能な設置済みセンサーに限定。従来の44基ケースでは `P02_6` が届かず最大43基だったため、`P02_7` を選ぶ系列に更新し、44基全回復の根拠と検証コードを追加した。 |
| v1.0 | 2026-12-08 | Phase 2の共通入力・評価条件と、配布サンプルおよび通信断44基までの評価系列を定義した。 |

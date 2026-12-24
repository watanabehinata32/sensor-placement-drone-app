"""Phase 2 の共通の物理条件（評価仕様 v1.2 案 §4）.

総数え上げ型と CVRP 型が同じ物理条件で解くように、離陸候補・走行時間・飛行の条件をここで 1 つに決める。
道路網の実体は core.phase2_cvrp.CvrpRoadNetwork（CVRP 型がこれまで使ってきたもの）で、総数え上げ型も
その run() で前処理する。各方式の特徴（総数え上げ型の支配される離陸点の削減、CVRP 型の代表地点の選択と
全候補 DP による再最適化）は物理条件ではないので、ここでは決めない（方式側で残し、間引き前後の候補数を記録する）。

  common-v1 … 本ブランチ（phase2-evaluation-unify）で定めた共通条件。CVRP 型の従来の条件と同じ
  app-legacy … 従来のアプリの前処理（担当割当型が使う。比較・検証用に保持）。common-v1 とは次が違う：
               1 m 以内の候補点を統合、1 飛行で最大 4 基、時間を小数 3 桁に丸める、向きなしのグラフ、往復上限なし
"""
COMMON_PHYSICAL_ID = 'common-v1'
LEGACY_PHYSICAL_ID = 'app-legacy'

LEGACY_DESCRIPTION = dict(
    id=LEGACY_PHYSICAL_ID,
    label='従来のアプリの前処理（担当割当型）',
    launch_spacing_m=250.0, segment_endpoints=True, sensor_projections=True, launch_merge_m=1.0,
    launchable_highways='motorway・motorway_link 以外（固定データでは trunk・primary・secondary と同じ）',
    closed_segments='走行不可・その区間上の候補は使わない', oneway='無視（向きなしのグラフ）',
    max_sensors_per_flight=4, max_round_trip_km=None, time_precision='round3',
)


def describe(network, fleet):
    """道路網（CvrpRoadNetwork）と運用条件から、実験記録に残す共通の物理条件を作る."""
    drone = network.cfg.drone
    road = network.cfg.road
    return dict(
        id=COMMON_PHYSICAL_ID,
        label='共通の物理条件（総数え上げ型・CVRP 型）',
        launch_spacing_m=float(road.launch_spacing_m),       # この間隔以下で道路上に候補点を置く
        segment_endpoints=True,                              # 道路区間の端点
        sensor_projections=bool(road.add_sensor_projections),   # センサーから道路への最寄り点
        launch_merge_m=0.0,                                  # 正確に同じ位置の点だけを統合する
        launchable_highways=sorted(network.launchable_highways),
        closed_segments='走行不可・その区間上の候補は使わない',
        oneway='守る（向きありのグラフ。拠点から行けて拠点へ戻れる候補だけを使う）',
        speed_kmh=float(drone.speed_kmh), max_flight_min=float(drone.max_flight_min), hover_min=float(drone.hover_min),
        max_round_trip_km=network.max_round_trip_m / 1000, one_way_reach_m=float(drone.one_way_reach_m),
        max_sensors_per_flight=int(drone.max_sensors_per_flight),   # 1 飛行 1 基
        launch_setup_min=float(network.cfg.fleet.launch_setup_min),
        time_precision='float64',                            # 走行・飛行・回復の時間は丸めない（表示のときだけ丸める）
        road_speed_factor=float(road.speed_factor),
        fleet={k: fleet[k] for k in sorted(fleet)},
    )

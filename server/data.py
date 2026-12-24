"""サーバー本体と計算用プロセスで共有する、入力データ・道路網・問題の組み立て.

どちらのプロセスでも同じ関数で同じ入力を作る（計算用プロセスの計画を、サーバー本体で地図に描いて独立検証するため）。
道路網は初回だけ作って覚える（CVRP 用は運用条件ごと。どちらも 1 秒未満）。
"""
import json
import os
from copy import deepcopy
from functools import lru_cache

from core.config import Config, DroneSpec, FleetSpec
from core.data_io import load_roads, load_scenario, load_sensors
from server.settings import APP_DIR

DATA_DIR = os.path.join(APP_DIR, 'data')
ROADS_DIR = os.path.join(DATA_DIR, 'roads_company')
PATHS = dict(
    sensors=os.path.join(DATA_DIR, 'data_transformed.json'),
    exact=os.path.join(DATA_DIR, 'phase1_exact_placement.json'),
    segments=os.path.join(ROADS_DIR, 'road_segments.geojson'),
    nodes=os.path.join(ROADS_DIR, 'road_nodes.geojson'),
    facilities=os.path.join(ROADS_DIR, 'facilities.geojson'),
    scenario=os.path.join(ROADS_DIR, 'scenario.json'),
    loader_config=os.path.join(ROADS_DIR, 'loader_config.json'),
    style=os.path.join(ROADS_DIR, 'style.json'),
    territory=os.path.join(DATA_DIR, 'territories.json'),
)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


@lru_cache(maxsize=1)
def roads():
    return load_roads(PATHS['segments'], PATHS['nodes'], config=PATHS['loader_config'])


@lru_cache(maxsize=1)
def sensors():
    return load_sensors(PATHS['sensors'])


@lru_cache(maxsize=1)
def scenario():
    return load_scenario(PATHS['scenario'])


@lru_cache(maxsize=1)
def app_network():
    """アプリ従来の前処理（総数え上げ型・担当割当型が使う）."""
    from core.preprocess import RoadNetwork
    segments, nodes = roads()
    return RoadNetwork(segments, nodes, sensors(), Config())


def app_config(fleet):
    """総数え上げ型・担当割当型の設定. 従来の run_phase2 と同じ作り方（予備は scenario.json の値）."""
    cfg = Config()
    cfg.fleet = FleetSpec(charge_min=fleet['charge_min'], flights_builtin=fleet['flights_builtin'])
    cfg.fleet.spare_total = int(fleet['spare_total'])
    cfg.fleet.flights_per_spare = int(fleet['flights_per_spare'])
    return cfg


@lru_cache(maxsize=8)
def _cvrp_network(charge_min, flights_builtin, spare_total, flights_per_spare):
    """CVRP 型の道路網. tools/check_cvrp_v01.load_case と同じ作り方（運用条件だけ画面の値）."""
    from core.phase2_cvrp import CvrpRoadNetwork
    raw = scenario()['raw']
    drone, dock, vehicle = raw['drone'], raw['dock'], raw['vehicle']
    cfg = Config(
        drone=DroneSpec(speed_kmh=drone['cruise_speed_kmh'], hover_min=drone['on_station_time_min'],
                        max_flight_min=drone['max_flight_time_min'], max_sensors_per_flight=1),
        fleet=FleetSpec(charge_min=charge_min, flights_builtin=flights_builtin, spare_total=spare_total,
                        flights_per_spare=flights_per_spare, launch_setup_min=vehicle['launch_setup_time_min']),
    )
    segments, nodes = roads()
    return CvrpRoadNetwork(segments, nodes, sensors(), cfg, launchable_highways=vehicle['launchable_highways'],
                           max_round_trip_km=drone['max_round_trip_km'])


def cvrp_network(fleet):
    return _cvrp_network(float(fleet['charge_min']), int(fleet['flights_builtin']), int(fleet['spare_total']),
                         int(fleet['flights_per_spare']))


@lru_cache(maxsize=1)
def _territory_definition():
    from core.territory import load_territory_file
    territory = load_territory_file(PATHS['territory'])
    known = {m for _, _, m in sensors().values()}
    if unknown := sorted({m for spec in territory['bases'].values() for m in spec['municipalities']} - known):
        raise ValueError(f'担当範囲の定義に不明な市町村IDがあります: {unknown}')
    return territory


def territory_definition():
    """data/territories.json の担当範囲（実験記録にそのまま残す形。コピーを返す）."""
    return deepcopy(_territory_definition())


def territory_allowed(conditions, sensor_ids=None):
    """条件に担当範囲があれば、センサー → 担当できる拠点の集合。なければ None（限定なし）.

    条件に記録した定義（conditions['territory']）を使う。保存済みの結果を再検証するときに、
    あとから定義ファイルが変わっても、実行時と同じ担当範囲で確かめられるようにするため。
    """
    territory = conditions.get('territory')
    if not territory:
        return None
    from core.territory import allowed_bases, base_municipalities
    all_sensors = sensors()
    base_ids = [b['base_id'] for b in conditions['bases'] if int(b.get('vehicles', 1)) > 0]
    ids = conditions['down'] if sensor_ids is None else sensor_ids
    return allowed_bases(base_municipalities(territory), {s: all_sensors[s][2] for s in ids}, ids, base_ids)


def cvrp_problem(conditions):
    from core.phase2_cvrp import build_cvrp_problem
    return build_cvrp_problem(cvrp_network(conditions['fleet']), conditions['closed'], conditions['down'],
                              conditions['bases'], allowed_bases=territory_allowed(conditions))


def physical_definition(fleet):
    """共通の物理条件 common-v1（core/physical.py）。実験記録の conditions['physical'] にそのまま残す."""
    from core.physical import describe
    return describe(cvrp_network(fleet), fleet)


def legacy_physical_definition():
    from core.physical import LEGACY_DESCRIPTION
    return deepcopy(LEGACY_DESCRIPTION)


def attach_physical(conditions, method):
    """方式が使う物理条件（server/methods.py の physical）を条件に記録する.

    condition_key には入れない（災害条件ではなく、方式が解く問題の物理条件のため）。
    """
    from core.physical import COMMON_PHYSICAL_ID
    if method.get('physical') == COMMON_PHYSICAL_ID:
        conditions['physical'] = physical_definition(conditions['fleet'])
    else:
        conditions['physical'] = legacy_physical_definition()
    return conditions


def uses_common_physical(conditions):
    """条件が共通の物理条件か。physical の記録がない（このブランチより前の）記録は従来の前処理で再検証する."""
    from core.physical import COMMON_PHYSICAL_ID
    return (conditions.get('physical') or {}).get('id') == COMMON_PHYSICAL_ID


def instance_network(conditions):
    """総数え上げ型・担当割当型の前処理に使う道路網（共通の物理条件なら CVRP 型と同じ道路網）."""
    return cvrp_network(conditions['fleet']) if uses_common_physical(conditions) else app_network()


def instance_config(conditions):
    if uses_common_physical(conditions):
        return deepcopy(cvrp_network(conditions['fleet']).cfg)
    return app_config(conditions['fleet'])


def app_instance(conditions):
    """総数え上げ型・担当割当型の入力（前処理 → Instance）. どちらも飛行の候補を全部使う（cand_per_base=None）.

    共通の物理条件（conditions['physical'].id == common-v1）なら CVRP 型と同じ道路網で前処理する。
    """
    from core.routing import build_instance
    pre = instance_network(conditions).run(conditions['closed'], conditions['down'], conditions['bases'])
    cfg = instance_config(conditions)
    return pre, build_instance(pre, cfg, end_mode=conditions['end_mode'], cand_per_base=None,
                               allowed_bases=territory_allowed(conditions))


def default_fleet():
    raw = scenario()['raw']
    return dict(charge_min=float(raw['dock']['charge_time_min']), flights_builtin=1 + int(raw['dock']['internal_charges']),
                spare_total=int(raw.get('fleet', {}).get('total_spare_batteries', 0)),
                flights_per_spare=int(raw.get('dock', {}).get('charges_per_spare_battery', 0)))


def copy_conditions(conditions):
    return deepcopy(conditions)

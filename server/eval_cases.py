"""共通評価仕様 EVALUATION.md v1.1 の評価ケース（Phase 1 固定配置・通信断・通行止め・運用条件）.

仕様の §4（実験A：配布サンプル）と §5（実験B：規模別、通行止めなし）を、そのまま入力にする。
ここは仕様を写すだけで、仕様は変更しない。tests/test_web_eval_cases.py で仕様の表・参考コードと照合する。
"""
import hashlib
import json
import os
import subprocess

from server.settings import APP_DIR

EVALUATION_VERSION = 'v1.1'
DATA_DIR = os.path.join(APP_DIR, 'data')
ROADS_DIR = os.path.join(DATA_DIR, 'roads_company')

# §5 の選択順（市町村ラウンドロビン。P02_6・P07_13・P08_13 は到達不能なので飛ばす）
SCALE_ORDER = (
    'P01_1', 'P02_1', 'P03_1', 'P04_2', 'P05_1', 'P06_1', 'P07_1', 'P08_1',
    'P01_2', 'P02_2', 'P03_2', 'P04_3', 'P05_2', 'P06_2', 'P07_2', 'P08_2',
    'P01_3', 'P02_3', 'P03_4', 'P04_4', 'P05_3', 'P06_3', 'P07_3', 'P08_3',
    'P01_4', 'P02_4', 'P03_6', 'P04_5', 'P05_4', 'P06_4', 'P07_4', 'P08_4',
    'P01_5', 'P02_5', 'P03_7', 'P04_6', 'P05_5', 'P06_5', 'P07_5', 'P08_5',
    'P01_6', 'P02_7', 'P03_9', 'P04_7',
)
SCALE_SIZES = (8, 16, 24, 32, 40, 44)
SAMPLE_UNREACHABLE = ('P07_1', 'P07_5', 'P07_7', 'P07_9')   # 既存の報告（4 基対応不能）。前処理の結果と照合する

# 比較の記録に残す入力ファイル（§2 の識別子の表と同じもの＋仕様書）
INPUT_FILES = (
    'EVALUATION.md', 'data/phase1_exact_placement.json', 'data/data_transformed.json',
    'data/roads_company/scenario.json', 'data/roads_company/road_nodes.geojson',
    'data/roads_company/road_segments.geojson', 'data/roads_company/facilities.geojson',
    'data/roads_company/loader_config.json',
)
# §2 の Git blob SHA（git hash-object で照合できる値）
EXPECTED_BLOB_SHA = {
    'data/phase1_exact_placement.json': '980b4e227715cb2a5ee81c2585529e58c59e4ede',
    'data/data_transformed.json': 'dae92c528fbce44ba107d2f22c35d5e27fa3a7c7',
    'data/roads_company/scenario.json': '01d59eb80610449727a9fe2b22dfcbbdda1ff16b',
    'data/roads_company/road_nodes.geojson': '799a62724b75f9eb05636911a36c4195b7b800c8',
    'data/roads_company/road_segments.geojson': '7152100ea64e3a75e49f8ed2f7df3833b403338b',
    'data/roads_company/facilities.geojson': '5572026fd6a9ebf4a346237be74e8246cc1aa4e0',
    'data/roads_company/loader_config.json': '490be27f3cbb1fa13910925d605613b07b4d9212',
}


def _read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def git_blob_sha(path):
    data = open(path, 'rb').read()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def input_fingerprint():
    """入力ファイルの SHA-256 と、§2 の blob SHA との一致."""
    sha256, blob_ok = {}, {}
    for name in INPUT_FILES:
        path = os.path.join(APP_DIR, name)
        sha256[name] = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        if name in EXPECTED_BLOB_SHA:
            blob_ok[name] = git_blob_sha(path) == EXPECTED_BLOB_SHA[name]
    return dict(sha256=sha256, blob_sha_matches_spec=blob_ok, all_match=all(blob_ok.values()))


def operating_conditions(scenario_raw):
    """§3 の運用条件（scenario.json の値。既存コードの spare_total=0 などの既定値は使わない）."""
    dock, fleet = scenario_raw['dock'], scenario_raw['fleet']
    return dict(charge_min=float(dock['charge_time_min']), flights_builtin=1 + int(dock['internal_charges']),
                spare_total=int(fleet['total_spare_batteries']),
                flights_per_spare=int(dock['charges_per_spare_battery']),
                launch_setup_min=float(scenario_raw['vehicle']['launch_setup_time_min']))


def build_cases():
    """評価ケースの一覧. 各ケースは通信断・通行止め・拠点・運用条件・固定配置を全部持つ."""
    from core.data_io import load_scenario
    loaded = load_scenario(os.path.join(ROADS_DIR, 'scenario.json'))   # tools/check_cvrp_v01.load_case と同じ読み方
    scenario = loaded['raw']
    placement = _read_json(os.path.join(DATA_DIR, 'phase1_exact_placement.json'))
    installed = [p['id'] for p in placement['placed']]
    if len(installed) != 80 or placement['total_cost'] != 6240:
        raise ValueError('評価仕様の固定配置（80 基・総コスト 6240）と一致しません')
    bases = [dict(base_id=b['base_id'], node_id=b['node_id'], name=b['name'], vehicles=int(b['vehicles']))
             for b in loaded['bases']]
    common = dict(bases=bases, fleet=operating_conditions(scenario), placement_ids=installed,
                  placement_total_cost=placement['total_cost'], evaluation_version=EVALUATION_VERSION)
    cases = [dict(id='sample', label='配布サンプル（通信断18基・通行止め34区間）', experiment='A',
                  down=list(loaded['comm_down']), closed=sorted(loaded['closed_segments']),
                  maximum_recoverable=None, expected_unreachable=list(SAMPLE_UNREACHABLE), **common)]
    for n in SCALE_SIZES:
        cases.append(dict(id=str(n), label=f'規模別 {n}基（通行止めなし）', experiment='B',
                          down=list(SCALE_ORDER[:n]), closed=[], maximum_recoverable=n,
                          expected_unreachable=[], **common))
    for case in cases:
        if not set(case['down']) <= set(installed):
            raise ValueError(f'評価ケース {case["id"]} に未設置のセンサーがあります')
    return cases


def git_version():
    """実装のバージョン（コミット・ブランチ・未コミットの変更の有無）. git が無ければ None."""
    def run(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=APP_DIR, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run('status', '--porcelain', '--untracked-files=no')
    return dict(commit=run('rev-parse', 'HEAD'), branch=run('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty=None if status is None else bool(status))

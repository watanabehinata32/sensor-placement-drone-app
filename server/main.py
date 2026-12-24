"""センサー配置と災害時ドローン巡回の Web サイト（計算の窓口・FastAPI）.

起動（sensor_app フォルダで）:
    uvicorn server.main:app --reload
ブラウザで http://127.0.0.1:8000 を開く。

しくみ:
- 画面（web/ の HTML と JavaScript）は、ここにある「窓口（/api/...）」に条件を送り、答えを JSON で受け取る。
- サーバーは「いまの配置」や「いまの被害」を覚えない。毎回、画面から全部の条件を送ってもらう
  （開いている人ごとに状態が混ざらず、作りも簡単になるため）。
- 覚えておくのは、起動時に 1 回だけ読むデータ（道路網など）と、二段階目の計算の進み具合だけ。
- ソルバーは Amplify AE。トークンは .env（環境変数 AMPLIFY_TOKEN）から読み、画面にもログにも出さない。
  一段階目だけは、トークンがないとき確認用に手元のタブーサーチで解く（画面に「確認用」と出す）。
  二段階目は Amplify だけで解く（列挙方式もハイブリッド方式も。トークンがなければ、その旨を画面に出して止める）。
"""
import json
import math
import os
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, NonNegativeFloat

from core import phase1
from core.config import Config
from core.damage import make_damage
from core.local_client import LocalSAClient
from core.solvers import make_amplify_client
from server import data as shared_data
from server import methods as method_registry
from server.eval_cases import EVALUATION_VERSION, build_cases, git_version, input_fingerprint
from server.jobs import JobManager, export_csv
from server.settings import APP_DIR, amplify_token

DATA_DIR = os.path.join(APP_DIR, 'data')
# 道路データ: 先方（国際航業）から届いた本データ（2026-11-04）。中身は phase2_roads_company/ と同じ。
# 前の仮データ（資料の図から作った phase2_roads_v2）に戻すときは 'roads_company' を 'roads' にし、
# scenario を 'scenario_eq_tonan_west.json'、loader_config を None にする。
ROADS_DIR = os.path.join(DATA_DIR, 'roads_company')
WEB_DIR = os.path.join(APP_DIR, 'web')
PATHS = dict(
    sensors=os.path.join(DATA_DIR, 'data_transformed.json'),          # 一段階目の配布データ（候補地点・市町村）
    exact=os.path.join(DATA_DIR, 'phase1_exact_placement.json'),      # 一段階目の厳密解の配置（読むだけ）
    segments=os.path.join(ROADS_DIR, 'road_segments.geojson'),
    nodes=os.path.join(ROADS_DIR, 'road_nodes.geojson'),
    facilities=os.path.join(ROADS_DIR, 'facilities.geojson'),
    scenario=os.path.join(ROADS_DIR, 'scenario.json'),                # 先方のサンプルの地震（最初に表示する被害）
    loader_config=os.path.join(ROADS_DIR, 'loader_config.json'),     # 道路の読み込み設定（車の速度は先方シナリオの値）
    style=os.path.join(ROADS_DIR, 'style.json'),                      # 資料の凡例の色
)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ============================================================
# 起動時に 1 回だけ読むデータ
# ============================================================
print('データを読み込んでいます…')
PHASE1_DATA = phase1.load_phase1_data(PATHS['sensors'])
SEGMENTS, NODES = shared_data.roads()
ALL_SENSORS = shared_data.sensors()                   # 候補地点 86 か所 {ID: (x, y, 市町村 ID)}
SCENARIO = shared_data.scenario()
# 道路網（離陸候補点）は候補地点 86 か所すべてで 1 回だけ作る。
# どの配置でも、設置したセンサーの分はこの中に含まれるので、配置が変わっても作り直さなくてよい。
# 計算用プロセス（server/worker.py）も同じ server/data.py の関数で同じ道路網を作る。
NETWORK = shared_data.app_network()
# 共通評価仕様 v1.1 の評価ケースと、比較の記録に残す入力ファイルの指紋・実装のバージョン
EVAL_CASES = {c['id']: c for c in build_cases()}
INPUT_FINGERPRINT = input_fingerprint()
GIT_VERSION = git_version()
JOBS = JobManager(GIT_VERSION, INPUT_FINGERPRINT)
SEGMENT_INFO = {f['properties']['segment_id']: f['properties'] for f in read_json(PATHS['segments'])['features']}
print('読み込みおわり')

app = FastAPI(title='センサー配置と災害時ドローン巡回')


def solver_label():
    return 'Amplify AE' if amplify_token() else '手元のタブーサーチ（確認用：トークン未設定）'


# ============================================================
# 2-1 地図データ
# ============================================================
@app.get('/api/map')
def get_map():
    """地図に描くもの全部（県・市町村・候補地点・道路・拠点・凡例の色）と、サンプルの被害・初期の設定."""
    raw = PHASE1_DATA['raw']
    roads = [dict(id=s['segment_id'], cls=s['highway'], name=s['name'] or '',
                  cls_ja=SEGMENT_INFO.get(s['segment_id'], {}).get('road_class_ja') or SEGMENT_INFO.get(s['segment_id'], {}).get('road_type', ''),
                  coords=[[round(x, 1), round(y, 1)] for x, y in s['coords']])
             for s in SEGMENTS]
    facilities = [dict(f['properties'], x=f['geometry']['coordinates'][0], y=f['geometry']['coordinates'][1])
                  for f in read_json(PATHS['facilities'])['features']]
    fleet = Config().fleet
    return dict(
        boundary=raw['prefecture_outer_boundary']['vertices'],
        municipalities=[dict(id=m['id'], name=m['name'].split(' (')[0], polygon=m['polygon_vertices'])
                        for m in raw['municipalities']],
        candidates=[dict(id=c['id'], x=c['x'], y=c['y'], muni=m['id'])
                    for m in raw['municipalities'] for c in m['candidate_locations']],
        # 一段階目の「詳しい設定」の表の初期値（センサーの性能と市町村の必要値。中央市のカバー率下限は 95%）
        sensor_types=[dict(name=s['name'], cost=float(PHASE1_DATA['cost'][k]), radius_km=float(PHASE1_DATA['radius'][k]) / 1000,
                           alpha=float(PHASE1_DATA['alpha'][k]), beta=float(PHASE1_DATA['beta'][k]))
                      for k, s in enumerate(PHASE1_DATA['specs'])],
        muni_needs=[dict(name=m['name'].split(' (')[0], n_candidates=len(m['candidate_locations']),
                         need_alpha=float(PHASE1_DATA['need_a'][i]), need_beta=float(PHASE1_DATA['need_b'][i]),
                         need_coverage=float(PHASE1_DATA['need_c'][i]))
                    for i, m in enumerate(PHASE1_DATA['munis'])],
        roads=roads,
        facilities=facilities,
        style=read_json(PATHS['style']),
        sample=dict(title=SCENARIO['title'], closed=sorted(SCENARIO['closed_segments']), down=SCENARIO['comm_down'],
                    epicenter=SCENARIO['raw'].get('epicenter'), bases=SCENARIO['bases']),
        defaults=dict(phase1=phase1.DEFAULTS,
                      fleet=dict(charge_min=fleet.charge_min, flights_builtin=fleet.flights_builtin),
                      damage=dict(sensor_radius_km=20.0, sensor_strength=1.0, road_radius_km=20.0, road_strength=0.5)),
        solver=solver_label(),
    )


# ============================================================
# 2-2 一段階目を解く ／ 配置の確認 ／ 2-3 厳密解の配置
# ============================================================
class Phase1Request(BaseModel):
    grid: float = 500
    lam_one: float = 1.0
    lam_ab: float = 1.0
    lam_cov: float = 4.0
    cross: bool = False
    time_limit_ms: int = 5000
    sensors: list = None   # 表で変えたセンサーの性能 [{"cost", "radius_km", "alpha", "beta"}]（None なら元の値）
    munis: list = None     # 表で変えた市町村の必要値 [{"need_alpha", "need_beta", "need_coverage"}]


class PlacementRequest(BaseModel):
    placed: list          # [{"id": 地点 ID, "type_name": 種類の名前}, ...]
    grid: float = 500
    cross: bool = False
    sensors: list = None
    munis: list = None


def placement_summary(data, place, covers, source):
    """配置 1 つ分の答え（画面に出すもの）をまとめる."""
    rows = phase1.check_placement(data, covers, place)
    return dict(placed=phase1.placement_to_list(data, place),
                total_cost=float((data['cost'] * place).sum()),
                count=int(place.sum()), rows=rows, all_ok=all(r['ok'] for r in rows),
                multi=int((place.sum(axis=1) > 1).sum()),     # 1 地点に 2 台以上置いた所の数（罰金が効いていない印）
                source=source)


@app.post('/api/phase1/solve')
def solve_phase1(req: Phase1Request):
    data = phase1.with_changes(PHASE1_DATA, req.sensors, req.munis)
    covers = phase1.make_covers(data, grid=req.grid, cross=req.cross)
    model, x = phase1.build_model(data, covers, req.lam_one, req.lam_ab, req.lam_cov)
    token = amplify_token()
    if token:
        client = make_amplify_client(token, req.time_limit_ms)
    else:
        client = LocalSAClient(method='tabu')
    started = time.time()
    try:
        place = phase1.solve_placement(model, x, client)
    except Exception as error:   # 通信の失敗などは画面に伝える（トークンの値は含まれない）
        raise HTTPException(500, f'一段階目の計算に失敗しました: {error}')
    out = placement_summary(data, place, covers, f'一段階目で計算した配置（{solver_label()}）')
    out['seconds'] = round(time.time() - started, 1)
    return out


@app.post('/api/phase1/check')
def check_phase1(req: PlacementRequest):
    """保存した配置などを読み込んだとき、コストと市町村ごとの達成状況を計算し直す."""
    data = phase1.with_changes(PHASE1_DATA, req.sensors, req.munis)
    covers = phase1.make_covers(data, grid=req.grid, cross=req.cross)
    try:
        place = phase1.list_to_placement(data, req.placed)
    except KeyError as error:
        raise HTTPException(400, f'配置に知らない地点か種類があります: {error}')
    return placement_summary(data, place, covers, '読み込んだ配置')


@app.get('/api/phase1/exact')
def exact_placement():
    """厳密解（総コスト 6,240）の配置. 保存してあるファイルを読むだけ."""
    exact = read_json(PATHS['exact'])
    covers = phase1.make_covers(PHASE1_DATA)
    place = phase1.list_to_placement(PHASE1_DATA, exact['placed'])
    return placement_summary(PHASE1_DATA, place, covers, f'厳密解の配置（総コスト {exact["total_cost"]:,}）')


# ============================================================
# 2-4 被害をつくる ／ 2-5 前処理
# ============================================================
class DamageRequest(BaseModel):
    placed_ids: list       # 設置したセンサーの地点 ID
    epicenter: list        # [x, y]
    sensor_radius_km: float = 20.0
    sensor_strength: float = 1.0
    road_radius_km: float = 20.0
    road_strength: float = 0.5
    seed: int = 0


@app.post('/api/damage')
def damage(req: DamageRequest):
    sensors = {s: ALL_SENSORS[s] for s in req.placed_ids if s in ALL_SENSORS}
    down, closed = make_damage(tuple(req.epicenter), sensors, SEGMENTS, req.sensor_radius_km, req.sensor_strength,
                               req.road_radius_km, req.road_strength, seed=req.seed)
    return dict(down=sorted(down), closed=sorted(closed))


class Conditions(BaseModel):
    closed: list           # 通行止めの区間 ID
    down: list             # 通信断のセンサー ID
    bases: list            # [{"base_id", "node_id", "name", "vehicles"}]


@app.post('/api/preprocess')
def preprocess(req: Conditions):
    """ドローンで届かないセンサー（対応不能）の判定と、飛べる飛行の数. 被害を変えるたびに画面から呼ぶ（0.2 秒ほど）."""
    res = NETWORK.run(req.closed, req.down, req.bases)
    return dict(unreachable=res['unreachable'], reachable=sorted(s for s, v in res['sensors'].items()
                                                                 if v['status'] == 'reachable'),
                n_flights=len(res['flights']), n_launch_points=len(res['launch_points']))


# ============================================================
# 2-6 二段階目を解く（解法を選び、受付番号で進み具合を問い合わせる）
# ============================================================
# 解法の一覧・パラメータ・既定値・説明は server/methods.py、各解法の実行は server/worker.py（別プロセス）、
# 進み具合・中断・結果の記録は server/jobs.py。ここは画面からの条件を確かめて渡すだけ。
class Phase2Request(Conditions):
    end_mode: str = 'recovery'          # 'recovery' = 最後の回復時刻（資料の目的②）、'return' = 全車帰着
    charge_min: float = 30.0
    flights_builtin: int = 5
    method: str = 'enumeration'         # server/methods.py の id（従来の 'enumeration'・'hybrid' もそのまま）
    params: dict | None = None          # 方式ごとの詳細パラメータ（None なら既定値。従来の項目は下の penalty・time_limit_ms）
    case_id: str | None = None          # 共通評価仕様 v1.1 の評価ケース（None なら画面の任意の条件）
    territory: bool = False             # 拠点ごとの担当範囲（data/territories.json）で回復対象を限定するか
    # 従来の項目（params を送らない古い画面・スクリプト用）
    penalty: float = 1.0
    time_limit_ms: int = 3000
    # 担当割当型だけが使う任意の条件（API 用）
    allow_unserved: bool = True
    recovery_deadlines: dict[str, NonNegativeFloat] = Field(default_factory=dict)
    return_deadlines: dict[str, NonNegativeFloat] = Field(default_factory=dict)
    forbidden_assignments: list[tuple[str, str]] = Field(default_factory=list)


def _phase2_conditions(req):
    """画面の条件、または評価ケースの条件（仕様どおり）を組み立てる."""
    if req.end_mode not in ('recovery', 'return'):
        raise ValueError('終了時刻の定義が不明です')
    if not math.isfinite(req.charge_min) or req.charge_min < 0 or req.flights_builtin < 0:
        raise ValueError('充電時間と飛行可能回数は0以上を指定してください')
    fleet_default = shared_data.default_fleet()
    if req.case_id:
        case = EVAL_CASES.get(req.case_id)
        if case is None:
            raise ValueError(f'不明な評価ケースです: {req.case_id}')
        # 画面の被害が評価ケースと食い違っていたら、黙って置き換えずに止める
        if (req.down and set(req.down) != set(case['down'])) or (req.closed and set(req.closed) != set(case['closed'])):
            raise ValueError('画面の被害（通信断・通行止め）が評価ケースと一致しません。評価ケースを選び直してください')
        if req.end_mode != 'recovery':
            raise ValueError('評価仕様の目的は「最後の回復時刻」です。評価ケースでは終了時刻の定義を変えられません')
        conditions = dict(closed=list(case['closed']), down=list(case['down']), bases=list(case['bases']),
                          fleet={k: case['fleet'][k] for k in ('charge_min', 'flights_builtin', 'spare_total',
                                                               'flights_per_spare')},
                          end_mode='recovery')
        return _with_territory(conditions, req), case
    unknown = set(req.down) - set(ALL_SENSORS)
    if unknown:
        raise ValueError(f'不明なセンサーIDがあります: {sorted(unknown)}')
    fleet = dict(charge_min=float(req.charge_min), flights_builtin=int(req.flights_builtin),
                 spare_total=fleet_default['spare_total'], flights_per_spare=fleet_default['flights_per_spare'])
    bases = [dict(base_id=b['base_id'], node_id=b['node_id'], name=b.get('name') or b['base_id'],
                  vehicles=int(b.get('vehicles', 0))) for b in req.bases]
    conditions = dict(closed=list(req.closed), down=list(req.down), bases=bases, fleet=fleet, end_mode=req.end_mode)
    return _with_territory(conditions, req), None


def _with_territory(conditions, req):
    """担当範囲ありなら、定義（ID・版・SHA-256・拠点ごとの市町村）を条件に記録する。なしなら条件は従来のまま."""
    if req.territory:
        conditions['territory'] = shared_data.territory_definition()
        shared_data.territory_allowed(conditions)   # 車両のいる拠点が定義にない等は、ここで 400 にする
    return conditions


def _phase2_method(req, conditions):
    method_id = method_registry.LEGACY_IDS.get(req.method, req.method)
    method = method_registry.METHOD_BY_ID.get(method_id)
    if method is None:
        raise ValueError(f'不明な解法です: {req.method}')
    given = req.params
    if given is None:          # 従来の項目から（古い画面・スクリプトとの互換）
        given = {k: v for k, v in dict(solver_ms=req.time_limit_ms, penalty=req.penalty).items() if k in method['params']}
    params = method_registry.resolve_params(method_id, given)
    supports = method['supports']
    if conditions['end_mode'] == 'return' and not supports['end_mode_return']:
        raise ValueError(f'{method["label"]} は「最後の回復時刻」だけを目的にできます（「全車帰着」は未対応）')
    if supports.get('max_down') is not None and len(conditions['down']) > supports['max_down']:
        raise ValueError(f'{method["label"]} は通信断 {supports["max_down"]} 基までです（評価仕様 v1.1 の範囲。'
                         f'今は {len(conditions["down"])} 基）')
    if not conditions['down']:
        raise ValueError('通信断のセンサーがありません（被害を設定してください）')
    if conditions.get('territory') and not supports.get('territory'):
        raise ValueError(f'{method["label"]} は担当範囲の限定に対応していません（限定なしで実行するか、'
                         '総数え上げ型・CVRP 型を選んでください）')
    if sum(int(b['vehicles']) for b in conditions['bases']) == 0:
        raise ValueError('車が 0 台です（詳しい設定で台数を決めてください）')
    if method['uses_ae'] and not amplify_token():
        raise ValueError('Amplify のトークンが設定されていません（.env の AMPLIFY_TOKEN）。AE を使う方式は実行できません')
    extras = {}
    has_extras = req.recovery_deadlines or req.return_deadlines or req.forbidden_assignments or not req.allow_unserved
    if has_extras:
        if method_id != 'hybrid':
            raise ValueError('締切・担当禁止・全件必須を指定する場合は担当割当型ハイブリッドを選んでください')
        extras = dict(allow_unserved=req.allow_unserved, recovery_deadlines=dict(req.recovery_deadlines),
                      return_deadlines=dict(req.return_deadlines),
                      forbidden_assignments=[list(x) for x in req.forbidden_assignments])
    shared_data.attach_physical(conditions, method)
    return method_id, params, extras


@app.get('/api/phase2/methods')
def phase2_methods():
    """解法の一覧（プルダウン・詳細パラメータ・説明・対応する制約）."""
    return dict(method_registry.catalog(), ae_available=bool(amplify_token()), evaluation_version=EVALUATION_VERSION,
                implementation=GIT_VERSION)


@app.get('/api/phase2/territory')
def phase2_territory():
    """拠点ごとの担当範囲の定義（data/territories.json）."""
    return shared_data.territory_definition()


@app.get('/api/eval/cases')
def eval_cases():
    """共通評価仕様 v1.1 の評価ケース（通信断・通行止め・拠点・運用条件・固定配置）と入力ファイルの照合結果."""
    return dict(evaluation_version=EVALUATION_VERSION, inputs=INPUT_FINGERPRINT,
                cases=[{k: v for k, v in c.items()} for c in EVAL_CASES.values()])


@app.post('/api/phase2/solve')
def solve_phase2(req: Phase2Request):
    try:
        conditions, case = _phase2_conditions(req)
        method_id, params, extras = _phase2_method(req, conditions)
        job = JOBS.start(method_id, params, conditions, case, extras)
    except ValueError as error:
        raise HTTPException(400, str(error))
    except RuntimeError as error:
        raise HTTPException(409, str(error))
    return dict(job_id=job.id, method=method_id, params=params, case_id=case['id'] if case else None)


@app.get('/api/phase2/jobs/{job_id}')
def phase2_job(job_id: str):
    job = JOBS.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, 'その受付番号はありません（サーバーを起動し直した可能性があります）')
    return JOBS.snapshot(job)


@app.post('/api/phase2/jobs/{job_id}/cancel')
def cancel_phase2_job(job_id: str):
    try:
        job = JOBS.cancel(job_id)
    except KeyError:
        raise HTTPException(404, 'その受付番号はありません')
    return JOBS.snapshot(job)


def _run_summary(record):
    return {k: v for k, v in record.items() if k not in ('view', 'details', 'trace', 'stage_history', 'error_detail')}


@app.get('/api/phase2/runs')
def phase2_runs():
    """これまでの実行結果（比較用。地図用の計画と詳細ログは除く）."""
    return dict(runs=[_run_summary(r) for r in sorted(JOBS.runs.values(), key=lambda r: r['run_id'])])


@app.get('/api/phase2/runs/export')
def export_phase2_runs(format: Literal['json', 'csv'] = 'json', ids: str = Query(default='')):
    wanted = [i for i in ids.split(',') if i]
    records = [r for r in sorted(JOBS.runs.values(), key=lambda r: r['run_id']) if not wanted or r['run_id'] in wanted]
    if format == 'csv':
        return Response(export_csv(records), media_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="phase2-runs.csv"'})
    body = json.dumps(dict(evaluation_version=EVALUATION_VERSION, exported_by='phase2-web-solver-select',
                           runs=[{k: v for k, v in r.items() if k != 'view'} for r in records]),
                      ensure_ascii=False, indent=1)
    return Response(body, media_type='application/json',
                    headers={'Content-Disposition': 'attachment; filename="phase2-runs.json"'})


@app.get('/api/phase2/runs/{run_id}')
def phase2_run(run_id: str):
    record = JOBS.runs.get(run_id)
    if record is None:
        raise HTTPException(404, 'その実行結果はありません')
    return record


@app.delete('/api/phase2/runs/{run_id}')
def delete_phase2_run(run_id: str):
    if not JOBS.delete_run(run_id):
        raise HTTPException(404, 'その実行結果はありません')
    return dict(deleted=run_id)


# ============================================================
# 画面（web/ のファイル）
# ============================================================
app.mount('/web', StaticFiles(directory=WEB_DIR), name='web')


@app.get('/')
def index():
    return FileResponse(os.path.join(WEB_DIR, 'index.html'))

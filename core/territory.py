"""拠点ごとの担当範囲（回復対象センサーの所属市町村による限定）.

担当範囲は「どの拠点の車両が、どのセンサーを回復してよいか」だけを決める。車両が通行できる道路は限定しない。
複数の拠点が同じ市町村を担当してよい（重複可）。定義は data/territories.json で管理する。

定義（拠点 → 市町村の集合）から、センサーごとに担当できる拠点の集合 allowed_bases[センサー] を作り、
CVRP 型（core.phase2_cvrp.CvrpProblem）と総数え上げ型（core.routing.Instance）に渡す。
allowed_bases が None なら限定なし（従来の挙動）。
"""
import hashlib
import json
from collections.abc import Iterable, Mapping


def load_territory_file(path):
    """定義ファイルを読み、形式を確かめ、実験記録にそのまま残せる辞書にして返す."""
    with open(path, 'rb') as f:
        raw = f.read()
    data = json.loads(raw.decode('utf-8'))
    for key in ('territory_id', 'version', 'bases'):
        if key not in data:
            raise ValueError(f'担当範囲の定義に {key} がありません: {path}')
    if data.get('unit', 'municipality') != 'municipality':
        raise ValueError('担当範囲の単位は municipality（センサーの所属市町村）だけに対応しています')
    bases = {}
    for base_id, spec in data['bases'].items():
        municipalities = spec.get('municipalities') if isinstance(spec, dict) else None
        if not isinstance(municipalities, list) or not all(isinstance(m, str) for m in municipalities):
            raise ValueError(f'拠点 {base_id} の municipalities は市町村IDの配列で指定してください')
        if len(set(municipalities)) != len(municipalities):
            raise ValueError(f'拠点 {base_id} の市町村IDが重複しています')
        bases[str(base_id)] = dict(name=spec.get('name') or str(base_id), municipalities=sorted(municipalities))
    if not bases:
        raise ValueError('担当範囲の定義に拠点がありません')
    return dict(id=str(data['territory_id']), version=str(data['version']), label=data.get('label', ''),
                unit='municipality', bases=bases, sha256=hashlib.sha256(raw).hexdigest())


def base_municipalities(territory) -> dict[str, frozenset[str]]:
    """load_territory_file の辞書（または実験記録に残した同じ形）から、拠点 → 市町村の集合."""
    return {base_id: frozenset(spec['municipalities']) for base_id, spec in territory['bases'].items()}


def allowed_bases(municipalities_by_base: Mapping[str, Iterable[str]], sensor_municipality: Mapping[str, str],
                  sensor_ids: Iterable[str], base_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """センサーごとに、担当できる拠点の集合を返す.

    車両のいる拠点が定義にない場合は、黙って「担当なし」にせずエラーにする（定義の書き漏れを見逃さない）。
    どの拠点の担当にも入らない市町村のセンサーは、空集合（どの車両も回復できない）になる。
    """
    municipalities_by_base = {b: frozenset(m) for b, m in municipalities_by_base.items()}
    base_ids = tuple(base_ids)
    if missing := [b for b in base_ids if b not in municipalities_by_base]:
        raise ValueError(f'担当範囲の定義に、車両のいる拠点がありません: {missing}')
    out = {}
    for sensor in sensor_ids:
        if sensor not in sensor_municipality:
            raise ValueError(f'センサーの所属市町村が不明です: {sensor}')
        municipality = sensor_municipality[sensor]
        out[sensor] = frozenset(b for b in base_ids if municipality in municipalities_by_base[b])
    return out


def base_allowed(allowed: Mapping[str, frozenset[str]] | None, sensor: str, base_id: str) -> bool:
    """限定なし（None）なら常に True。限定ありなら、その拠点がそのセンサーを担当できるか."""
    return allowed is None or base_id in allowed.get(sensor, ())

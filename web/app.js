// センサー配置と災害時ドローン巡回: 画面の動き
//
// しくみ:
//   - いまの状態（配置・通行止め・通信断・結果）は、このファイルの state にだけ持つ（サーバーは覚えない）。
//   - 計算が必要なときは、サーバーの窓口（/api/...）に条件を全部送って答えをもらう。
//   - 地図は 1 つで、① 配置 / ② 被害 / ③ 結果 のどれを見ているか（state.view）で描くものを変える。
//   - 座標は県の資料と同じメートル（x: 東向き, y: 北向き）。Leaflet には [y, x] の順で渡す。

// ============================================================
// 状態
// ============================================================
const state = {
  data: null,              // /api/map の答え（道路・市町村・候補地点・色など）
  placement: null,         // いま使っている配置（/api/phase1/... の答え）
  closed: new Set(),       // 通行止めの区間 ID
  down: new Set(),         // 通信断のセンサー ID
  unreachable: new Set(),  // 通信断のうち、ドローンで届かない（対応不能）センサー
  history: [],             // 「1つ戻す」用に、変える前の {closed, down} を積む
  epicenter: null,         // 震源 [x, y]
  damageSeed: 0,           // 震源から被害をつくるときの乱数の種（押すたびに変える）
  result: null,            // 二段階目の結果
  resultKey: '',           // 結果を出したときの条件（被害を変えたら「計算し直して」と出すため）
  view: 'p1',              // いま見ている段: 'p1' 配置 / 'p2' 被害 / 'p3' 結果 / 'p4' 比較
  methods: null,           // /api/phase2/methods の答え（解法の一覧・パラメータの定義）
  methodParams: {},        // 解法ごとに画面で変えたパラメータ {解法 id: {名前: 値}}
  cases: {},               // 共通評価仕様の評価ケース {id: ケース}
  caseId: null,            // いま選んでいる評価ケース（null は任意の条件）
  job: null,               // 実行中の求解 {job_id, ...}
  record: null,            // ③ に出している結果の記録（解法・条件・計算性能など）
  runs: [],                // これまでの実行結果（④ の比較）
};

// 車ごとの色（結果の地図と時刻表）
const VEHICLE_COLORS = ['#e8590c', '#1971c2', '#2f9e44', '#9c36b5', '#f08c00', '#0c8599', '#c2255c', '#5c940d',
                        '#495057', '#364fc7'];
// 一段階目のセンサーの種類ごとの色（種類の並び順）
const TYPE_COLORS = ['#e8590c', '#1971c2', '#2f9e44'];

const $ = (id) => document.getElementById(id);
const toLatLng = (x, y) => [y, x];      // メートル座標 → Leaflet の [縦, 横]

// サーバーの窓口を呼ぶ（body を渡すと POST、なければ GET）
async function api(path, body, method) {
  const options = body === undefined ? (method ? { method } : {}) :
    { method: method || 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  const json = await response.json();
  if (!response.ok) throw new Error(json.detail || `エラー（${response.status}）`);
  return json;
}

// ============================================================
// 地図の準備
// ============================================================
// CRS.Simple: 緯度経度ではなく、座標をそのまま平面として描く（架空の県なので実地図は敷かない）
const map = L.map('map', { crs: L.CRS.Simple, minZoom: -10, maxZoom: 0, zoomSnap: 0.25,
                           renderer: L.canvas({ tolerance: 6 }) });   // tolerance: 細い道路もクリックしやすくする
const layers = {
  area: L.layerGroup().addTo(map),      // 県と市町村
  roads: L.layerGroup().addTo(map),     // 道路
  closed: L.layerGroup().addTo(map),    // 通行止めの印
  result: L.layerGroup().addTo(map),    // 結果のルート
  sensors: L.layerGroup().addTo(map),   // センサー
  bases: L.layerGroup().addTo(map),     // ドローン拠点
  epicenter: L.layerGroup().addTo(map), // 震源
};
const roadById = {};                    // 区間 ID → 道路のデータ
const roadLines = [];                   // 描いた道路の線と、その本来の色・太さ（③ で灰色にして戻すため）

function drawArea() {
  const areas = state.data.style.areas;
  const outline = state.data.boundary.map(([x, y]) => toLatLng(x, y));
  L.polygon(outline, { color: areas.prefecture_outline.color, weight: areas.prefecture_outline.width_px,
                       fillColor: areas.prefecture_fill.color, fillOpacity: 1, interactive: false }).addTo(layers.area);
  for (const muni of state.data.municipalities) {
    const polygon = L.polygon(muni.polygon.map(([x, y]) => toLatLng(x, y)),
      { color: areas.municipality_border.color, weight: areas.municipality_border.width_px,
        dashArray: areas.municipality_border.dash.join(' '), fill: false, interactive: false }).addTo(layers.area);
    // 市町村の名前を真ん中あたりに出す
    L.marker(polygon.getBounds().getCenter(), { interactive: false,
      icon: L.divIcon({ className: 'mark', html: `<div style="color:#8a958f;font-size:12px;white-space:nowrap;
        transform:translate(-50%,-50%)">${muni.name}</div>` }) }).addTo(layers.area);
  }
  map.fitBounds(L.polygon(outline).getBounds(), { padding: [10, 10] });
}

function drawRoads() {
  const roadStyle = state.data.style.roads;
  // 資料と同じく、細い道から先に描いて太い道（高速など）を上に重ねる
  const roads = [...state.data.roads].sort((a, b) =>
    (roadStyle[a.cls]?.draw_order ?? 0) - (roadStyle[b.cls]?.draw_order ?? 0));
  for (const road of roads) {
    roadById[road.id] = road;
    const look = roadStyle[road.cls] || { color: '#999', width_px: 1.5 };
    const line = L.polyline(road.coords.map(([x, y]) => toLatLng(x, y)),
                            { color: look.color, weight: look.width_px, opacity: 0.9 });
    line.bindTooltip(`${road.id} ${road.name || '名前なし'}（${road.cls_ja}）`, { sticky: true, className: 'road-name' });
    line.on('click', () => onRoadClick(road.id));
    line.addTo(layers.roads);
    roadLines.push({ line, look });
  }
}

function drawBases() {
  // ドローン拠点: 紫の丸に白い建物の形（拠点）を入れた印を、拠点のちょうど真上に置く。
  // 名前は文字の周りを白くふちどって地図になじませる（箱で囲まない）。どの段でも、いちばん上に重ねる
  layers.bases.clearLayers();
  const look = state.data.style.markers.drone_base;
  const building = `<svg width="14" height="14" viewBox="0 0 14 14" style="display:block;margin:5px auto 0">
    <path d="M7 1.5 L12.5 6 V12.5 H8.6 V9 H5.4 V12.5 H1.5 V6 Z" fill="#fff"/></svg>`;
  for (const f of state.data.facilities.filter((f) => f.kind === 'drone_base')) {
    const input = $(`base-${f.facility_id}`);
    const count = input ? +input.value : f.dock_vehicles;
    L.marker(toLatLng(f.x, f.y), { interactive: false, zIndexOffset: 5000, icon: L.divIcon({ className: 'mark',
      iconSize: [24, 24], iconAnchor: [12, 12],
      html: `<div style="position:relative;width:24px;height:24px">
        <div style="width:24px;height:24px;border-radius:50%;background:${look.color};border:2px solid #fff;
          box-sizing:border-box;box-shadow:0 1px 4px rgba(0,0,0,0.45)">${building}</div>
        <div class="base-label" style="color:${look.text_color}">${f.name}<span>${count}台</span></div></div>` }) })
      .addTo(layers.bases);
  }
}

// 三角の印（センサー）. 色と大きさを変えて、通信正常・通信断・回復済みを描き分ける
function triangleIcon(color, size, ring, label) {
  const ringHtml = ring ? `<circle cx="12" cy="12" r="11" fill="none" stroke="${ring}" stroke-width="2.5"/>` : '';
  const labelHtml = label ? `<div style="position:absolute;left:14px;top:-16px;font-size:11px;white-space:nowrap;
    background:rgba(255,255,255,0.85);padding:0 2px">${label}</div>` : '';
  return L.divIcon({ className: 'mark', iconSize: [24, 24], iconAnchor: [12, 12],
    html: `<div style="position:relative"><svg width="24" height="24">${ringHtml}
      <polygon points="12,${12 - size * 0.6} ${12 - size * 0.55},${12 + size * 0.45} ${12 + size * 0.55},${12 + size * 0.45}"
      fill="${color}" stroke="#fff" stroke-width="1"/></svg>${labelHtml}</div>` });
}

// ============================================================
// センサーと通行止めを描く（見ている段で描き方を変える）
// ============================================================
function placedTypeOf() {
  // 地点 ID → 置いたセンサーの種類の名前
  const types = {};
  for (const p of state.placement?.placed || []) types[p.id] = p.type_name;
  return types;
}

function drawSensors() {
  layers.sensors.clearLayers();
  anim.sensorMarkers = {};
  const placed = placedTypeOf();
  const markers = state.data.style.markers;
  const typeNames = state.data.sensor_types.map((t) => t.name);
  for (const c of state.data.candidates) {
    const at = toLatLng(c.x, c.y);
    const typeName = placed[c.id];
    if (!typeName) {
      // 置いていない候補地点は小さな灰色の点
      L.circleMarker(at, { radius: 2, color: '#bbb', fillOpacity: 1, interactive: false }).addTo(layers.sensors);
      continue;
    }
    if (state.view === 'p1') {
      // ① 配置: 種類ごとの色の丸と、カバーする範囲の円
      const k = typeNames.indexOf(typeName);
      const color = TYPE_COLORS[k % TYPE_COLORS.length];
      L.circle(at, { radius: +$(`st-radius-${k}`).value * 1000, color, weight: 1, fillOpacity: 0.08,
                     interactive: false }).addTo(layers.sensors);
      L.circleMarker(at, { radius: 5, color: '#fff', weight: 1, fillColor: color, fillOpacity: 1 })
        .bindTooltip(`${c.id} ${typeName}`).addTo(layers.sensors);
      continue;
    }
    // ② 被害 ・ ③ 結果: 三角の印
    const isDown = state.down.has(c.id);
    const unreachable = state.unreachable.has(c.id);
    let color = markers.sensor_normal.color, size = markers.sensor_normal.size_px, label = '';
    if (isDown) {
      color = markers.sensor_down.color;
      size = markers.sensor_down.size_px;
      const t = state.view === 'p3' && state.result ? state.result.recover_time[c.id] : undefined;
      if (t !== undefined) { color = '#2b8a3e'; label = `${c.id} ${t.toFixed(0)}分`; }
      else if (unreachable) label = `${c.id} 届かない`;
    }
    if (state.view === 'p3' && isDown && !unreachable && state.result) {
      // ③ で回復の対象のセンサーは、アニメーションの時刻に合わせて赤→緑に変える（setTime で描き直す）
      const marker = L.marker(at, { icon: triangleIcon(markers.sensor_down.color, size, null, '') });
      marker.bindTooltip(`${c.id} ${typeName}（通信断）`);
      marker.addTo(layers.sensors);
      anim.sensorMarkers[c.id] = { marker, recovered: null };
      continue;
    }
    const marker = L.marker(at, { icon: triangleIcon(color, size, unreachable ? markers.unreachable.color : null, label) });
    marker.bindTooltip(`${c.id} ${typeName}${isDown ? '（通信断' + (unreachable ? '・ドローンで届かない' : '') + '）' : ''}`);
    marker.on('click', () => onSensorClick(c.id));
    marker.addTo(layers.sensors);
  }
}

function drawClosed() {
  layers.closed.clearLayers();
  if (state.view === 'p1') return;
  const look = state.data.style.markers.closed_segment;
  for (const id of state.closed) {
    const road = roadById[id];
    if (!road) continue;
    const coords = road.coords.map(([x, y]) => toLatLng(x, y));
    L.polyline(coords, { color: look.color, weight: 4, dashArray: '4 4', interactive: false }).addTo(layers.closed);
    const middle = coords[Math.floor(coords.length / 2)];
    L.marker(middle, { interactive: false, icon: L.divIcon({ className: 'mark', iconSize: [0, 0],
      html: `<div style="transform:translate(-50%,-55%);font-size:${look.size_px + 6}px;font-weight:bold;
        color:${look.color};text-shadow:0 0 2px #fff">×</div>` }) }).addTo(layers.closed);
  }
}

function drawEpicenter() {
  layers.epicenter.clearLayers();
  if (state.view !== 'p2' || !state.epicenter) return;
  L.marker(toLatLng(...state.epicenter), { interactive: false, icon: L.divIcon({ className: 'mark', iconSize: [0, 0],
    html: '<div style="transform:translate(-50%,-50%);font-size:20px">💥</div>' }) }).addTo(layers.epicenter);
}

function drawLegend() {
  const style = state.data.style;
  const rows = [];
  for (const cls of state.view === 'p3' ? [] : ['motorway', 'trunk', 'primary', 'secondary']) {
    const r = style.roads[cls];
    rows.push(`<div><span class="legend-line" style="border-top:${Math.max(r.width_px, 2)}px solid ${r.color}"></span>${r.label}</div>`);
  }
  rows.push(`<div><span class="legend-mark" style="color:${style.markers.drone_base.color}">●</span>ドローン拠点</div>`);
  if (state.view === 'p1') {
    state.data.sensor_types.forEach((t, k) =>
      rows.push(`<div><span class="legend-mark" style="color:${TYPE_COLORS[k]}">●</span>${t.name}</div>`));
  } else {
    rows.push(`<div><span class="legend-mark" style="color:${style.markers.sensor_down.color}">▲</span>通信断センサー</div>`);
    rows.push(`<div><span class="legend-mark" style="color:${style.markers.sensor_normal.color}">▲</span>通信正常</div>`);
    rows.push(`<div><span class="legend-mark" style="color:${style.markers.unreachable.color}">◯</span>対応不能（届かない）</div>`);
    rows.push(`<div><span class="legend-mark"><b>×</b></span>通行止め区間</div>`);
    if (state.view === 'p3') rows.push('<div><span class="legend-mark" style="color:#2b8a3e">▲</span>回復（分）</div>');
  }
  $('legend').innerHTML = rows.join('');
}

// ③ 結果では、車のルートとドローンの飛行が目立つよう、道路を種類によらず薄い灰色の細い線にする
function styleRoads() {
  const plain = state.view === 'p3';
  for (const { line, look } of roadLines) {
    line.setStyle(plain ? { color: '#d0d4d2', weight: 1.2, opacity: 1 }
                        : { color: look.color, weight: look.width_px, opacity: 0.9 });
  }
}

function redraw() {
  styleRoads();
  drawBases();
  drawSensors();
  drawClosed();
  drawEpicenter();
  drawResultMap();
  drawLegend();
}

// ============================================================
// 段の切り替え
// ============================================================
function setView(view) {
  state.view = view;
  if (view !== 'p3') pause();
  if (view === 'p4') renderRuns();
  const showPlayer = view === 'p3' && !!state.result;
  $('player').hidden = !showPlayer;
  $('map-area').classList.toggle('with-player', showPlayer);   // 下端に操作パネルを出す分、地図を縮める
  map.invalidateSize();
  for (const [id, v] of [['step1', 'p1'], ['step2', 'p2'], ['step3', 'p3'], ['step4', 'p4']]) {
    $(id).classList.toggle('active', v === view);
    if (v === view) $(id).scrollIntoView({ behavior: 'smooth', block: 'start' });   // 見ている段を左の欄の上に出す
  }
  redraw();
}
document.querySelectorAll('.step h2').forEach((h) => h.addEventListener('click', () => {
  if (h.dataset.view !== 'p1' && !state.placement) return;     // 配置がないうちは ② ③ に進めない
  setView(h.dataset.view);
}));

// ============================================================
// ① 配置
// ============================================================
function updateBanner() {
  const p = state.placement;
  $('placement-banner').textContent = p
    ? `使っている配置: ${p.source}（${p.count} 台・総コスト ${p.total_cost.toLocaleString()}）`
    : '配置: まだ選んでいません';
}

// 配置を新しくしたとき. 設置していないセンサーが通信断に入っていたら外して知らせる（5-5）
function setPlacement(summary) {
  const first = !state.placement;
  state.placement = summary;
  if (first) setSampleDamage();      // 初めて配置が決まったら、サンプルの地震の被害から始める
  const placedIds = new Set(summary.placed.map((p) => p.id));
  const dropped = [...state.down].filter((id) => !placedIds.has(id));
  dropped.forEach((id) => state.down.delete(id));
  $('p2-note').textContent = dropped.length
    ? `配置が変わったので、設置していないセンサー ${dropped.join('、')} を通信断から外しました。` : '';
  updateBanner();
  renderPhase1Result();
  $('btn-to-p2').hidden = false;
  onDamageChanged(false);
}

function renderPhase1Result() {
  const p = state.placement;
  const rows = p.rows.map((r) => `<tr><td>${r.name}</td><td>${r.count}</td>
    <td>${r.alpha.toFixed(0)} / ${r.need_alpha.toFixed(0)}</td><td>${r.beta.toFixed(0)} / ${r.need_beta.toFixed(0)}</td>
    <td>${(Math.floor(r.coverage * 1000 + 1e-6) / 10).toFixed(1)}% / ${(r.need_coverage * 100).toFixed(0)}%</td>
    <td class="${r.ok ? 'ok' : 'ng'}">${r.ok ? '✓' : '✗'}</td></tr>`).join('');
  $('p1-result').innerHTML = `
    <div class="metrics">
      <div class="metric"><div class="value">${p.total_cost.toLocaleString()}</div><div class="label">総コスト</div></div>
      <div class="metric"><div class="value">${p.count} 台</div><div class="label">設置台数</div></div>
      <div class="metric"><div class="value">${p.rows.filter((r) => r.ok).length} / ${p.rows.length}</div>
        <div class="label">要求を満たした市町村</div></div>
    </div>
    ${p.multi ? `<p class="note">1つの地点に2台以上置いた所が ${p.multi} か所あります（λ_one を大きくしてみてください）</p>` : ''}
    <table><tr><th>市町村</th><th>台数</th><th>α</th><th>β</th><th>カバー率</th><th>判定</th></tr>${rows}</table>`;
}

// 「詳しい設定」のセンサーの性能表と市町村の必要値表（数字を書き換えると次の計算から使う）
function numberCell(id, value, step) {
  return `<td><input type="number" id="${id}" value="${value}" step="${step}"></td>`;
}
function fillPhase1Tables() {
  // 性能表は「行 = コスト・半径・α・β、列 = センサーの種類」にして横に広がらないようにする。
  // 列の見出しは名前の前半（例: 広域型）だけにし、正式名はマウスを乗せると出る
  const types = state.data.sensor_types;
  const shortName = (name) => (name.includes('型') ? name.split('型')[0] + '型' : name.slice(0, 3) + '型');   // 高精度局所モニター → 高精度型
  const rowsSpec = [['コスト', 'cost', 10], ['半径(km)', 'radius_km', 0.5], ['α値', 'alpha', 1], ['β値', 'beta', 1]];
  const ids = { cost: 'st-cost', radius_km: 'st-radius', alpha: 'st-alpha', beta: 'st-beta' };
  $('p1-sensor-table').innerHTML = `<tr><th></th>${types.map((t) => `<th title="${t.name}">${shortName(t.name)}</th>`).join('')}</tr>` +
    rowsSpec.map(([label, key, step]) => `<tr><td>${label}</td>${types.map((t, k) =>
      numberCell(`${ids[key]}-${k}`, t[key], step)).join('')}</tr>`).join('');
  $('p1-muni-table').innerHTML = '<tr><th>市町村</th><th>候補</th><th>α必要量</th><th>β必要量</th><th>カバー率下限</th></tr>' +
    state.data.muni_needs.map((m, i) => `<tr><td>${m.name}</td><td>${m.n_candidates}</td>
      ${numberCell(`mn-alpha-${i}`, m.need_alpha, 1)}${numberCell(`mn-beta-${i}`, m.need_beta, 1)}
      ${numberCell(`mn-cov-${i}`, m.need_coverage, 0.05)}</tr>`).join('');
}
function sensorTable() {
  return state.data.sensor_types.map((t, k) => ({ cost: +$(`st-cost-${k}`).value, radius_km: +$(`st-radius-${k}`).value,
    alpha: +$(`st-alpha-${k}`).value, beta: +$(`st-beta-${k}`).value }));
}
function muniTable() {
  return state.data.muni_needs.map((m, i) => ({ need_alpha: +$(`mn-alpha-${i}`).value,
    need_beta: +$(`mn-beta-${i}`).value, need_coverage: +$(`mn-cov-${i}`).value }));
}
$('btn-p1-reset').onclick = () => fillPhase1Tables();

function phase1Settings() {
  return { grid: +$('p1-grid').value, lam_one: +$('p1-lam-one').value, lam_ab: +$('p1-lam-ab').value,
           lam_cov: +$('p1-lam-cov').value, cross: $('p1-cross').checked, time_limit_ms: +$('p1-time').value,
           sensors: sensorTable(), munis: muniTable() };
}

async function runWithButton(button, statusId, message, work) {
  // ボタンを押せなくして、終わるまで「計算中」を出す
  button.disabled = true;
  $(statusId).className = 'status';
  $(statusId).textContent = message;
  try {
    await work();
    $(statusId).textContent = '';
  } catch (error) {
    $(statusId).className = 'status error';
    $(statusId).textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

$('btn-p1-solve').onclick = () => runWithButton($('btn-p1-solve'), 'p1-status', 'QUBO を解いています…', async () => {
  const summary = await api('/api/phase1/solve', phase1Settings());
  setPlacement(summary);
  $('p1-status').textContent = `計算おわり（${summary.seconds} 秒）`;
});
// 厳密解の配置を読み、いまの表の値でコストと達成状況を数え直す
async function loadExact() {
  const exact = await api('/api/phase1/exact');
  const s = phase1Settings();
  const summary = await api('/api/phase1/check', { placed: exact.placed, grid: s.grid, cross: s.cross,
                                                   sensors: s.sensors, munis: s.munis });
  summary.source = exact.source;
  setPlacement(summary);
}
$('btn-p1-exact').onclick = () => runWithButton($('btn-p1-exact'), 'p1-status', '読み込んでいます…', loadExact);

// 配置をファイルに保存（ブラウザのダウンロード）
$('btn-p1-save').onclick = () => {
  if (!state.placement) return;
  const p = state.placement;
  const text = JSON.stringify({ source: p.source, total_cost: p.total_cost, placed: p.placed }, null, 1);
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  link.download = 'placement.json';
  link.click();
};

// 保存した配置を読む（① の欄と、最初の入口の両方から使う）
async function loadPlacementFile(file) {
  const saved = JSON.parse(await file.text());
  const s = phase1Settings();
  const summary = await api('/api/phase1/check', { placed: saved.placed, grid: s.grid, cross: s.cross,
                                                   sensors: s.sensors, munis: s.munis });
  summary.source = `保存した配置（${file.name}）`;
  setPlacement(summary);
}
$('file-p1-load').onchange = (e) => runWithButton($('btn-p1-solve'), 'p1-status', '読み込んでいます…',
  () => loadPlacementFile(e.target.files[0]));
$('btn-to-p2').onclick = () => setView('p2');

// ============================================================
// ② 被害
// ============================================================
const clickMode = () => document.querySelector('input[name=click-mode]:checked').value;

function remember() {
  state.history.push({ closed: new Set(state.closed), down: new Set(state.down) });
  if (state.history.length > 30) state.history.shift();
}

function onRoadClick(id) {
  if (state.view !== 'p2' || clickMode() !== 'road') return;
  remember();
  state.closed.has(id) ? state.closed.delete(id) : state.closed.add(id);
  onDamageChanged();
}

function onSensorClick(id) {
  if (state.view !== 'p2' || clickMode() !== 'sensor') return;
  remember();
  state.down.has(id) ? state.down.delete(id) : state.down.add(id);
  onDamageChanged();
}

// 震源を置いたら、震源に近いものほど被害を受けやすいように、まとめて被害をつくる
map.on('click', async (e) => {
  if (state.view !== 'p2' || clickMode() !== 'epicenter') return;
  state.epicenter = [e.latlng.lng, e.latlng.lat];
  state.damageSeed += 1;
  const answer = await api('/api/damage', {
    placed_ids: state.placement.placed.map((p) => p.id), epicenter: state.epicenter, seed: state.damageSeed,
    sensor_radius_km: +$('d-s-radius').value, sensor_strength: +$('d-s-strength').value,
    road_radius_km: +$('d-r-radius').value, road_strength: +$('d-r-strength').value });
  remember();
  state.closed = new Set(answer.closed);
  state.down = new Set(answer.down);
  $('p2-note').textContent = `震源から被害をつくりました（もう一度クリックすると別の被害になります）`;
  onDamageChanged();
});

$('btn-sample').onclick = () => { remember(); setSampleDamage(); onDamageChanged(); };
$('btn-clear').onclick = () => { remember(); state.closed.clear(); state.down.clear(); onDamageChanged(); };
$('btn-undo').onclick = () => {
  const last = state.history.pop();
  if (!last) return;
  state.closed = last.closed;
  state.down = last.down;
  onDamageChanged();
};

function setSampleDamage() {
  // サンプルの地震（資料の図から読み取ったもの）. 通信断は設置したセンサーの中だけにする
  const placedIds = new Set((state.placement?.placed || []).map((p) => p.id));
  state.closed = new Set(state.data.sample.closed);
  state.down = new Set(state.data.sample.down.filter((id) => placedIds.has(id)));
  const e = state.data.sample.epicenter;
  state.epicenter = e ? [e.x, e.y] : null;
}

function bases() {
  // 拠点ごとの車の台数（詳しい設定の入力欄から）
  return state.data.sample.bases.map((b) => ({ ...b, vehicles: +$(`base-${b.base_id}`).value }));
}

// 結果を出したときの条件の鍵。被害・車の台数だけでなく、充電時間・内蔵飛行回数・終わりの数え方・担当範囲も含める
// （どれかを変えたら、表示中の結果は前の条件のものだと「計算し直して」で知らせる）
function conditionParts() {
  return {
    damage: [[...state.closed].sort(), [...state.down].sort()], bases: bases(),
    fleet: fleetValues(), end_mode: endMode(), territory: territoryOn(),
  };
}
function damageKey() { return JSON.stringify(conditionParts()); }
const CONDITION_LABELS = { damage: '被害', bases: '車の台数', fleet: '充電時間・内蔵飛行回数', end_mode: '終わりの数え方', territory: '担当範囲' };

// 被害が変わったら: 対応不能の判定をサーバーに頼み、地図と数を描き直す
let preprocessTimer = null;
function onDamageChanged(draw = true) {
  if (draw) redraw();
  updateCounts();
  if (state.cases && Object.keys(state.cases).length) checkCase();
  updateMethodWarning();
  if (state.view === 'p4') renderRuns();
  clearTimeout(preprocessTimer);
  preprocessTimer = setTimeout(async () => {     // 続けてクリックしたときは最後の 1 回だけ頼む
    if (!state.placement) return;
    const answer = await api('/api/preprocess', { closed: [...state.closed], down: [...state.down], bases: bases() });
    state.unreachable = new Set(answer.unreachable);
    updateCounts();
    redraw();
  }, 250);
  renderStaleNote();
}

function updateCounts() {
  const unreachable = [...state.down].filter((id) => state.unreachable.has(id)).length;
  $('damage-counts').textContent =
    `通信断 ${state.down.size} 基（うちドローンで届かない ${unreachable} 基）・通行止め ${state.closed.size} 区間`;
}

function fleetValues() {
  return { charge_min: +$('f-charge').value, flights_builtin: +$('f-builtin').value };
}
function endMode() { return document.querySelector('input[name=end-mode]:checked').value; }

function phase2Request() {
  const method = $('phase2-method').value;
  return {
    closed: [...state.closed], down: [...state.down], bases: bases(),
    method, params: currentParams(method), case_id: state.caseId,
    end_mode: endMode(), ...fleetValues(), territory: territoryOn(),
  };
}
function territoryOn() { return $('p2-territory').checked; }
function renderTerritoryInfo() {
  const t = state.territory;
  if (!t) { $('territory-info').textContent = '担当範囲の定義を読み込めませんでした'; return; }
  const bases = Object.entries(t.bases).map(([id, b]) => `${b.name}（${id}）: ${b.municipalities.join('・')}`).join(' ／ ');
  $('territory-info').textContent = territoryOn()
    ? `${t.id}（${t.version}）… ${bases}。所属市町村で回復対象を限定し、道路は限定しません。重複する市町村は複数拠点が担当できます。`
    : '限定なし（従来どおり、どの拠点の車両もすべてのセンサーを回復できる）';
}

// 二段階目を解く: 受付番号をもらい、1 秒ごとに進み具合を問い合わせる（中断もできる）
$('btn-p2-solve').onclick = async () => {
  const button = $('btn-p2-solve');
  button.disabled = true;
  $('p2-status').className = 'status';
  $('p2-status').textContent = '受け付けています…';
  try {
    const request = phase2Request();
    const key = damageKey();
    const accepted = await api('/api/phase2/solve', request);
    state.job = { ...accepted, key, endMode: request.end_mode, started: Date.now() };
    $('p2-status').textContent = '';
    $('p2-progress').hidden = false;
    $('btn-p2-cancel').disabled = false;
    while (true) {
      const job = await api(`/api/phase2/jobs/${accepted.job_id}`);
      renderProgress(job);
      if (job.status !== 'running') { await onJobFinished(job); break; }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } catch (error) {
    $('p2-status').className = 'status error';
    $('p2-status').textContent = error.message;
  } finally {
    button.disabled = false;
    state.job = null;
  }
};

$('btn-p2-cancel').onclick = async () => {
  if (!state.job) return;
  $('btn-p2-cancel').disabled = true;
  $('p2-status').className = 'status';
  $('p2-status').textContent = '中断しています（計算用プロセスを止めています）…';
  try {
    await api(`/api/phase2/jobs/${state.job.job_id}/cancel`, {});
  } catch (error) {
    $('p2-status').className = 'status error';
    $('p2-status').textContent = `中断できませんでした: ${error.message}`;
  }
};

const fmt = (x, digits = 2) => (typeof x === 'number' && Number.isFinite(x) ? x.toFixed(digits) : '—');

// 実行中の表示: 処理段階・経過時間・AE の呼び出し・現時点の最良解・推移（取得できたものだけ）
function renderProgress(job) {
  const method = methodById(job.method);
  const ae = job.ae || {};
  const lines = [`<div><b>${method ? method.label : job.method}</b>（${{ running: '実行中', done: '完了',
    cancelled: '中断', error: 'エラー' }[job.status] || job.status}）</div>`,
    `<div>処理段階: ${escapeHtml(job.stage || '—')}</div>`, `<div>経過時間: ${fmt(job.elapsed, 1)} 秒</div>`];
  if (method && method.uses_ae) {
    const flight = ae.in_flight ? `・投入中 1 件（投入から ${fmt(job.elapsed - (ae.in_flight_since ?? job.elapsed), 1)} 秒・上限 ${ae.solver_ms ?? '—'} ms）` : '';
    lines.push(`<div>アニーリング呼び出し: 投入 ${ae.calls ?? 0} 回・応答 ${ae.replies ?? 0} 回${ae.errors ? `・失敗 ${ae.errors} 回` : ''}${flight}</div>`);
  } else {
    lines.push('<div>アニーリング呼び出し: なし（この方式は AE を使いません）</div>');
  }
  const label = method && method.id === 'enumeration'
    ? '現時点の最良解（ルート選択の決まりを満たす解。独立検証は終了時）' : '現時点の検証済み最良解';
  lines.push(job.best
    ? `<div>${label}: 回復 ${job.best.recovered} 基・最後の${endModeLabel(state.job?.endMode)} ${fmt(job.best.recovery_min)} 分（${fmt(job.best.t, 1)} 秒時点）</div>`
    : `<div>${label}: まだありません</div>`);
  if (job.bounds) {
    lines.push(`<div>最大回復数の上界（最大フロー）: ${job.bounds.max_recoverable} 基・証明済み下界: ${fmt(job.bounds.lower_bound_min)} 分</div>`);
  }
  $('progress-text').innerHTML = lines.join('');
  $('progress-chart').innerHTML = traceSvg(job.trace || [], job.elapsed);
}
function endModeLabel(mode) { return mode === 'return' ? '終了（帰着）' : '回復'; }

function escapeHtml(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

// 最終回復時刻の推移（階段状の折れ線）。点は検証済み最良解が更新された時刻
function traceSvg(trace, until) {
  const points = trace.filter((p) => typeof p.recovery_min === 'number');
  if (!points.length) return '';
  const w = 420, h = 90, pad = 28;
  const tMax = Math.max(until || 0, ...points.map((p) => p.t), 1);
  const vals = points.map((p) => p.recovery_min);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 1) { lo -= 0.5; hi += 0.5; }
  const x = (t) => pad + (w - pad - 6) * (t / tMax);
  const y = (v) => 6 + (h - 24) * (1 - (v - lo) / (hi - lo));
  let d = `M${x(points[0].t)},${y(points[0].recovery_min)}`;
  for (let i = 1; i < points.length; i++) d += ` H${x(points[i].t)} V${y(points[i].recovery_min)}`;
  d += ` H${x(tMax)}`;
  const dots = points.map((p) => `<circle cx="${x(p.t)}" cy="${y(p.recovery_min)}" r="2.2" fill="${(p.source || '').startsWith('AE') ? '#c2255c' : '#1971c2'}"><title>${fmt(p.t, 1)} 秒: ${fmt(p.recovery_min)} 分${p.source ? '（' + p.source + '）' : ''}</title></circle>`).join('');
  return `<svg class="trace" width="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="最終回復時刻の推移">
    <text x="2" y="12" font-size="10" fill="#666">${fmt(hi, 1)}分</text><text x="2" y="${h - 14}" font-size="10" fill="#666">${fmt(lo, 1)}分</text>
    <text x="${w - 6}" y="${h - 2}" font-size="10" fill="#666" text-anchor="end">${fmt(tMax, 0)} 秒</text>
    <line x1="${pad}" y1="${h - 18}" x2="${w - 6}" y2="${h - 18}" stroke="#ddd"/>
    <path d="${d}" fill="none" stroke="#1971c2" stroke-width="1.6"/>${dots}</svg>
    <div class="hint" style="font-size:11px;margin:0">最終回復時刻の推移（<span style="color:#1971c2">●</span> 古典・初期 <span style="color:#c2255c">●</span> AE 由来。実行中は更新の時刻だけ）</div>`;
}

async function onJobFinished(job) {
  $('btn-p2-cancel').disabled = true;
  if (job.status === 'error' && !job.result) {
    $('p2-status').className = 'status error';
    $('p2-status').textContent = `計算に失敗しました: ${job.error}`;
  } else {
    $('p2-status').className = 'status';
    $('p2-status').textContent = job.status === 'cancelled' ? '中断しました（結果は ③ に表示）' : '';
  }
  if (job.record) {
    showRecord(job.record, job.result, state.job?.key ?? damageKey());
  }
  await loadRuns();
}

function showRecord(record, view, key) {
  state.record = record;
  state.result = view ? { ...view } : null;
  if (state.result) state.result.endMode = record.conditions?.end_mode || 'recovery';
  state.resultKey = key;
  anim.time = 0;
  renderPhase3();
  setView('p3');
}

// ============================================================
// ③ 結果
// ============================================================
// ============================================================
// ③ のアニメーション（時刻スライダーで、車・ドローン・センサーの様子を再生する）
// ============================================================
// 時刻 t（分）のとき: 車は時刻表の「走行」の間だけ道路に沿って動き、ドローンは離陸点 → センサー（3 分滞空）→ … →
// 離陸点と直線で飛ぶ。どちらも時刻表（events）の時刻から、その間の位置を割合で求める（線形補間）。
const anim = {
  time: 0, end: 1, playing: false, lastFrame: null,
  vehicles: [],          // 車ごとの動きの予定（buildPlans で作る）
  sensorMarkers: {},     // 回復の対象のセンサーの印
  layer: L.layerGroup().addTo(map),
};

// 折れ線の各点に「出発から何秒で着くか」を持たせる（サーバーが道路の速さから求めた値 = 3 つ目の数）。
// 割合はこの秒数で測るので、高速道路では速く、一般道では遅く動く（同じ道なら同じ速さになる）
function withDistances(points) {
  const coords = points.map((p) => [p[0], p[1]]);
  const along = points.map((p) => p[2] ?? 0);
  return { coords, along, length: along[along.length - 1] || 0 };
}

// 折れ線の始めから割合 r（0〜1）の位置と、そこまでの点の列
function pointAlong(line, r) {
  if (line.coords.length === 0) return { at: null, done: [] };
  const target = Math.min(Math.max(r, 0), 1) * line.length;
  let i = 1;
  while (i < line.coords.length - 1 && line.along[i] < target) i++;
  const piece = line.along[i] - line.along[i - 1] || 1;
  const u = Math.min(Math.max((target - line.along[i - 1]) / piece, 0), 1);
  const [x1, y1] = line.coords[i - 1], [x2, y2] = line.coords[Math.min(i, line.coords.length - 1)];
  const at = [x1 + (x2 - x1) * u, y1 + (y2 - y1) * u];
  return { at, done: [...line.coords.slice(0, i), at] };
}

// 時刻表から、車ごとに「走行の区切り」と「飛行の区切り」を時刻つきで作る
function buildPlans(result) {
  const sensorXY = {};
  for (const c of state.data.candidates) sensorXY[c.id] = [c.x, c.y];
  const hover = result.hover_min;
  return result.vehicles.map((v, k) => {
    const drives = [], flights = [];
    let driveStart = null, legIndex = 0, flight = null;
    for (const e of v.events) {
      if (e.kind === '出発' || e.kind === '着陸') driveStart = e.t;
      if ((e.kind === '到着' || e.kind === '帰着') && driveStart !== null) {
        drives.push({ t0: driveStart, t1: e.t, line: withDistances(v.legs[legIndex] || []) });
        legIndex += 1;
        driveStart = null;
      }
      if (e.kind === '離陸') {
        const launch = v.flights[flights.length].launch;
        flight = { t0: e.t, points: [{ t: e.t, xy: launch }], sensors: [] };
      }
      if (e.kind === '回復' && flight) {
        // センサーの上に着くのは回復の 3 分前（そこから 3 分滞空して回復）
        flight.points.push({ t: e.t - hover, xy: sensorXY[e.where] }, { t: e.t, xy: sensorXY[e.where] });
        flight.sensors.push({ id: e.where, t0: e.t - hover, t1: e.t });
      }
      if (e.kind === '着陸' && flight) {
        flight.points.push({ t: e.t, xy: flight.points[0].xy });
        flight.t1 = e.t;
        flights.push(flight);
        flight = null;
      }
    }
    return { vehicle: v, color: VEHICLE_COLORS[k % VEHICLE_COLORS.length], drives, flights };
  }).filter((plan) => plan.vehicle.events.length);
}

// 時刻 t の車の位置・走った道・状態
function vehicleAt(plan, t) {
  const v = plan.vehicle;
  let at = plan.drives.length ? plan.drives[0].line.coords[0] : null;
  const done = [];
  let status = '出発前';
  for (const d of plan.drives) {
    if (t >= d.t1) {                       // 走り終えた区切り
      done.push(...d.line.coords);
      at = d.line.coords[d.line.coords.length - 1] || at;
      status = '待機';
    } else if (t >= d.t0) {                // いま走っている区切り
      const r = (t - d.t0) / Math.max(d.t1 - d.t0, 1e-9);
      const p = pointAlong(d.line, r);
      done.push(...p.done);
      at = p.at || at;
      status = '走行中';
      break;
    } else break;
  }
  const flying = plan.flights.find((f) => t >= f.t0 && t < f.t1);
  if (flying) status = 'ドローン飛行中';
  if (t >= v.end_return) status = '帰着';
  return { at, done, status, flying };
}

// 飛行中のドローンの位置と、滞空中のセンサー
function droneAt(flight, t) {
  const pts = flight.points;
  for (let i = 1; i < pts.length; i++) {
    if (t <= pts[i].t) {
      const span = Math.max(pts[i].t - pts[i - 1].t, 1e-9);
      const u = Math.min(Math.max((t - pts[i - 1].t) / span, 0), 1);
      const [x1, y1] = pts[i - 1].xy, [x2, y2] = pts[i].xy;
      const hovering = flight.sensors.find((s) => t >= s.t0 && t < s.t1);
      return { xy: [x1 + (x2 - x1) * u, y1 + (y2 - y1) * u], hovering: hovering?.id };
    }
  }
  return { xy: pts[pts.length - 1].xy, hovering: null };
}

const STATUS_COLOR = { '走行中': '#1971c2', 'ドローン飛行中': '#2b8a3e', '待機': '#868e96', '帰着': '#adb5bd',
                       '出発前': '#adb5bd' };

function setupAnimation() {
  anim.vehicles = buildPlans(state.result);
  anim.end = Math.max(...anim.vehicles.map((p) => p.vehicle.end_return), 1);
  $('player-slider').max = anim.end;
  $('player-slider').step = 0.1;
  setTime(Math.min(anim.time, anim.end));
}

// 時刻 t の様子を地図・状況表示・時刻表に描く
function setTime(t) {
  anim.time = t;
  anim.layer.clearLayers();
  const r = state.result;
  if (state.view !== 'p3' || !r) return;
  const markers = state.data.style.markers;
  const rows = [];
  for (const plan of anim.vehicles) {
    const now = vehicleAt(plan, t);
    if (now.done.length > 1) {
      L.polyline(now.done.map(([x, y]) => toLatLng(x, y)), { color: plan.color, weight: 5, opacity: 0.95,
                                                              interactive: false }).addTo(anim.layer);
    }
    if (now.at) {
      L.marker(toLatLng(...now.at), { interactive: false, zIndexOffset: 1000, icon: L.divIcon({ className: 'mark',
        iconSize: [16, 16], iconAnchor: [8, 8], html: `<div style="width:16px;height:16px;border-radius:50%;
        background:${plan.color};border:2px solid #fff;box-shadow:0 0 3px #000"></div>` }) }).addTo(anim.layer);
    }
    if (now.flying) {
      const drone = droneAt(now.flying, t);
      L.polyline([now.flying.points[0].xy, drone.xy].map(([x, y]) => toLatLng(x, y)),
                 { color: plan.color, weight: 2, dashArray: '3 4', interactive: false }).addTo(anim.layer);
      L.marker(toLatLng(...drone.xy), { interactive: false, zIndexOffset: 1100, icon: L.divIcon({ className: 'mark',
        iconSize: [0, 0], html: '<div style="transform:translate(-50%,-50%);font-size:16px">🛸</div>' }) })
        .addTo(anim.layer);
      if (drone.hovering) {      // 滞空中のセンサーの周りを光らせる
        L.marker(toLatLng(...drone.xy), { interactive: false, icon: L.divIcon({ className: 'mark', iconSize: [0, 0],
          html: '<div class="hover-glow"></div>' }) }).addTo(anim.layer);
      }
    }
    rows.push(`<div><span style="color:${plan.color}">●</span> ${plan.vehicle.name}：
      <span style="color:${STATUS_COLOR[now.status]}">${now.status}</span></div>`);
  }
  // センサーの色: 回復した時刻を過ぎたら緑、それまでは赤
  let recovered = 0;
  for (const [id, item] of Object.entries(anim.sensorMarkers)) {
    const done = r.recover_time[id] !== undefined && t >= r.recover_time[id];
    if (done) recovered += 1;
    if (item.recovered !== done) {
      item.marker.setIcon(triangleIcon(done ? '#2b8a3e' : markers.sensor_down.color, markers.sensor_down.size_px, null,
                                       done ? `${id} ${r.recover_time[id].toFixed(0)}分` : (r.missing.includes(id) ? `${id} ⚠ 未回収` : '')));
      item.recovered = done;
    }
  }
  $('player-status').innerHTML = `<b>${t.toFixed(1)} 分：回復 ${recovered} / ${r.targets.length} 基</b>${rows.join('')}`;
  $('player-slider').value = t;
  $('player-time').textContent = `${t.toFixed(1)} / ${anim.end.toFixed(0)} 分`;
  document.querySelectorAll('.gantt-cursor').forEach((c) => { c.style.left = `${(100 * t / anim.end).toFixed(2)}%`; });
}

// 再生: 1 秒ごとに「速さ」分だけ時刻を進める
function frame(now) {
  if (!anim.playing) return;
  if (anim.lastFrame !== null) {
    const speed = +$('player-speed').value;            // 1 秒あたり何分進めるか
    const next = anim.time + (now - anim.lastFrame) / 1000 * speed;
    if (next >= anim.end) { setTime(anim.end); pause(); return; }
    setTime(next);
  }
  anim.lastFrame = now;
  requestAnimationFrame(frame);
}
function play() {
  if (anim.time >= anim.end) anim.time = 0;            // 最後まで行っていたら最初から
  anim.playing = true;
  anim.lastFrame = null;
  $('player-play').textContent = '⏸';
  requestAnimationFrame(frame);
}
function pause() {
  anim.playing = false;
  $('player-play').textContent = '▶';
}
$('player-play').onclick = () => (anim.playing ? pause() : play());
$('player-slider').oninput = (e) => { pause(); setTime(+e.target.value); };

// 時刻表の横棒をクリックしたら、その時刻へ飛ぶ
$('p3-result').addEventListener('click', (e) => {
  const track = e.target.closest('.gantt-track');
  if (!track) return;
  const box = track.getBoundingClientRect();
  pause();
  setTime(Math.min(Math.max((e.clientX - box.left) / box.width, 0), 1) * anim.end);
});

function drawResultMap() {
  anim.layer.clearLayers();
  layers.result.clearLayers();
  if (state.view !== 'p3' || !state.result) return;
  const sensorXY = {};
  for (const c of state.data.candidates) sensorXY[c.id] = [c.x, c.y];
  state.result.vehicles.forEach((v, k) => {
    if (!v.flights.length) return;
    const color = VEHICLE_COLORS[k % VEHICLE_COLORS.length];
    // 車の走行ルート（道路に沿った線）. これから走る道は薄く描き、走り終えた道はアニメーションで濃く重ねる
    L.polyline(v.path.map(([x, y]) => toLatLng(x, y)), { color, weight: 4, opacity: 0.25, interactive: false })
      .addTo(layers.result);
    for (const f of v.flights) {
      // ドローンの飛行（離陸点 → センサー → … → 離陸点）は点線
      const points = [f.launch, ...f.sensors.map((s) => sensorXY[s]), f.launch].map(([x, y]) => toLatLng(x, y));
      L.polyline(points, { color, weight: 2, dashArray: '4 5', interactive: false }).addTo(layers.result);
      // 離陸点に「何回目の飛行か」の数字
      L.marker(toLatLng(...f.launch), { icon: L.divIcon({ className: 'mark', iconSize: [18, 18], iconAnchor: [9, 9],
        html: `<div style="width:18px;height:18px;border-radius:50%;background:${color};color:#fff;font-size:11px;
          text-align:center;line-height:18px;border:1px solid #fff">${f.order}</div>` }) })
        .bindTooltip(`${v.name} の ${f.order} 回目: ${f.sensors.join('・')}`).addTo(layers.result);
    }
  });
  setupAnimation();
}

// 時刻表のできごとの並び（前, 次）→ その間の帯の種類と色
const BAR_KIND = {
  '出発→到着': ['走行', '#adb5bd'], '着陸→到着': ['走行', '#adb5bd'], '着陸→帰着': ['走行（帰り）', '#dee2e6'],
  '準備→離陸': ['離陸の準備', '#a5d8ff'], '準備→充電待ち': ['離陸の準備', '#a5d8ff'],
  '充電待ち→離陸': ['充電待ち', '#ffd43b'], '離陸→回復': ['飛行（行き・滞空）', '#2b8a3e'],
  '回復→着陸': ['飛行（帰り）', '#8ce99a'], '回復→回復': ['飛行（次のセンサーへ）', '#69db7c'],
};

function ganttHtml(result) {
  const used = result.vehicles.filter((v) => v.events.length);
  const end = Math.max(...used.map((v) => v.end_return), 1);   // 横軸の長さ = いちばん遅い帰着
  const pct = (t) => `${(100 * t / end).toFixed(2)}%`;
  const rows = used.map((v) => {
    const k = result.vehicles.indexOf(v);
    const bars = [];
    for (let i = 0; i + 1 < v.events.length; i++) {
      const a = v.events[i], b = v.events[i + 1];
      const kind = BAR_KIND[`${a.kind}→${b.kind}`];
      if (!kind || b.t - a.t < 1e-6) continue;
      bars.push(`<div class="gantt-bar" title="${kind[0]} ${a.where}→${b.where} ${a.t.toFixed(1)}〜${b.t.toFixed(1)} 分"
        style="left:${pct(a.t)};width:${pct(b.t - a.t)};background:${kind[1]}"></div>`);
    }
    for (const e of v.events.filter((e) => e.kind === '回復')) {
      bars.push(`<div class="gantt-star" title="${e.where} 回復 ${e.t.toFixed(1)} 分" style="left:${pct(e.t)}">★</div>`);
    }
    return `<div class="gantt-row"><div class="gantt-name" style="color:${VEHICLE_COLORS[k % VEHICLE_COLORS.length]}">
      ${v.name}</div><div class="gantt-track">${bars.join('')}
      <div class="gantt-end" style="left:${pct(result.makespan_recovery)}"></div>
      <div class="gantt-cursor"></div></div></div>`;
  });
  const legend = [...new Map(Object.values(BAR_KIND).map(([n, c]) => [n, c])).entries()]
    .map(([n, c]) => `<span style="display:inline-block;width:10px;height:10px;background:${c}"></span> ${n}`).join('　');
  return `${rows.join('')}<p class="hint" style="font-size:11px">${legend}　<span style="color:#c92a2a">★</span> 回復
    　<span style="color:#c92a2a">┆</span> 最後の回復　（横軸 0〜${end.toFixed(0)} 分）</p>`;
}

function timetableHtml(result) {
  return result.vehicles.filter((v) => v.events.length).map((v) => `
    <details><summary>${v.name}（飛行 ${v.flights.length} 回・最後の回復 ${v.end_recovery.toFixed(1)} 分・帰着
      ${v.end_return.toFixed(1)} 分）</summary>
      <table><tr><th>時刻（分）</th><th>できごと</th><th>場所</th></tr>
      ${v.events.map((e) => `<tr><td>${e.t.toFixed(1)}</td><td>${e.kind}</td>
        <td>${e.where}${e.note ? '（' + e.note + '）' : ''}</td></tr>`).join('')}</table></details>`).join('');
}

// 数値か、出せない理由（{na: '計測対象外'} など）を表示する。出せない項目を 0 にしない
function valueOrNa(value, unit = '', digits = 2) {
  if (value && typeof value === 'object' && 'na' in value) return `<span class="na">${escapeHtml(value.na)}</span>`;
  if (value === null || value === undefined) return '<span class="na">未計測</span>';
  if (typeof value === 'number') return `${Number.isInteger(value) && !unit.includes('秒') && !unit.includes('分') ? value : value.toFixed(digits)}${unit ? ' ' + unit : ''}`;
  return escapeHtml(value);
}
function rowsHtml(rows) {
  return `<table class="kv">${rows.filter(Boolean).map(([k, v, note]) =>
    `<tr><th>${k}</th><td>${v}${note ? `<div class="sub-note">${note}</div>` : ''}</td></tr>`).join('')}</table>`;
}

const STOP_REASONS = {
  WALL_TIME_LIMIT: '全体探索時間に達した', PROVEN_BOUND_MET: '証明済み下界に到達（最適）',
  DEADLINE_LIMIT: '締切探索の最大回数に達した', REPRESENTATIVE_SEARCH_EXHAUSTED: '締切の探索範囲を使い切った',
  BACKEND_ERROR: 'AE の呼び出しに失敗が続いた', NEIGHBORHOODS_EXHAUSTED: '近傍を使い切った',
  NO_REPRESENTATIVE_SUBPROBLEM: '部分問題の候補がない', FLOW_UPPER_UNVERIFIED: '最大フローの上界を満たす計画がない',
  CLASSICAL_ONLY: '古典計算のみ', ITERATION_LIMIT: '試行回数の上限', TIME_LIMIT: '探索時間の上限',
  NO_ASSIGNMENT_IN_MODEL: '割当条件を満たせない', ANNEALER_ERROR: 'AE の求解に失敗', MAX_FLOW: '段1の計画のまま',
  NO_NEW_CUT: '新しいカットがなく終了',
};

function basicResultHtml(rec) {
  const s = rec.summary, perf = rec.perf || {};
  const caseText = rec.case ? `${rec.case.label}（評価仕様 ${rec.evaluation_version}）` : '任意の条件';
  const maxRec = s.max_recoverable !== null && s.max_recoverable !== undefined
    ? `${s.max_recoverable} 基（${s.max_recoverable_proven ? '最大と証明済み' : '上界。到達は未証明'}）`
    : `<span class="na">${escapeHtml(s.max_recoverable_na || '計測対象外')}</span>`;
  const lower = s.lower_bound_min !== null && s.lower_bound_min !== undefined
    ? `${fmt(s.lower_bound_min)} 分` : `<span class="na">${escapeHtml(s.lower_bound_na || '算出対象外')}</span>`;
  const gap = s.gap_min !== null && s.gap_min !== undefined
    ? `${fmt(s.gap_min)} 分（相対 ${(100 * s.gap_min / Math.max(s.lower_bound_min, 1e-9)).toFixed(1)}%。最適値との誤差ではない）`
    : `<span class="na">${escapeHtml(s.gap_note || '算出対象外')}</span>`;
  return rowsHtml([
    ['使用した解法', `${escapeHtml(rec.method_label)}`, escapeHtml(rec.method_version)],
    ['評価ケース', escapeHtml(caseText)],
    ['物理条件', escapeHtml(rec.physical || (rec.conditions?.physical?.id) || 'app-legacy（記録なし＝従来の前処理）')],
    ['結果の種別', rec.outcome ? `${escapeHtml(rec.outcome.code)}（${escapeHtml(rec.outcome.label || '')}）` : '<span class="na">記録なし</span>'],
    ['担当範囲', rec.conditions?.territory
      ? `あり（${escapeHtml(rec.conditions.territory.id)}・${escapeHtml(rec.conditions.territory.version)}）` : 'なし（どの拠点も全センサーを回復できる）'],
    ['通信断センサー数', `${s.comm_down} 基${s.unreachable ? `（うちドローンで届かない ${s.unreachable} 基）` : ''}`],
    ['最大回復可能数', maxRec, s.max_recoverable_note ? escapeHtml(s.max_recoverable_note) : ''],
    ['実際の回復数', s.recovered === null ? '<span class="na">計画なし</span>' : `${s.recovered} 基`],
    ['最終回復時刻', s.recovery_min === null ? '<span class="na">計画なし</span>' : `<b>${fmt(s.recovery_min)} 分</b>`,
     s.return_min !== null ? `全車帰着（参考）${fmt(s.return_min)} 分` : ''],
    ['理論下界', lower, s.lower_bound_kind ? escapeHtml(s.lower_bound_kind) : (s.search_lower_min != null
      ? `探索上の暫定下限 ${fmt(s.search_lower_min)} 分（証明ではないので理論下界には使わない）` : '')],
    ['理論下界との差', gap],
    ['制約違反数', `<span class="${s.violations ? 'ng' : 'ok'}">${s.violations} 件</span>`,
     '独立検証器（サーバー本体で再検証）による'],
    ['解の出所', s.source ? escapeHtml(s.source.label) : '—'],
    s.initial ? ['初期解', `${fmt(s.initial.recovery_min)} 分`, escapeHtml(s.initial.label)] : null,
    s.checkpoint ? ['チェックポイント', `${fmt(s.checkpoint.recovery_min)} 分`, escapeHtml(s.checkpoint.label)] : null,
    s.stop_reason ? ['停止理由', escapeHtml(STOP_REASONS[s.stop_reason] || s.stop_reason), escapeHtml(s.stop_reason)] : null,
    s.spares && s.spares.length ? ['予備バッテリー', `${s.spares.join('、')} に 1 個`] : ['予備バッテリー', '積まない'],
  ]);
}

function performanceHtml(rec) {
  const p = rec.perf || {};
  const method = methodById(rec.method_id);
  const ae = rec.uses_ae;
  const replies = ae && typeof p.anneal_calls === 'number'
    ? `（応答 ${p.anneal_replies ?? '—'} 回${p.anneal_valid_replies != null ? `・有効解を含む ${p.anneal_valid_replies} 回` : ''}${p.backend_errors ? `・失敗 ${p.backend_errors} 回` : ''}）` : '';
  const rows = [
    ['全体計算時間', valueOrNa(p.total_wall, '秒'), '計算用プロセスでの壁時計（前処理から探索終了まで）。並行実行の時間は加算しない'],
    ['古典前処理時間', valueOrNa(p.classical_preprocessing, '秒'),
     (typeof p.preprocessing === 'number' ? `前処理 ${fmt(p.preprocessing)} 秒` : '') +
     (typeof p.classical_setup === 'number' ? `・初期計画など ${fmt(p.classical_setup)} 秒` : '')],
    p.warmup && typeof p.warmup === 'number' ? ['初回古典局所探索', valueOrNa(p.warmup, '秒'), '全体探索時間に含む'] : null,
    ['アニーリング呼び出し回数', ae ? `${valueOrNa(p.anneal_calls, '回')}${replies}` : '<span class="na">計測対象外（AE を使わない）</span>'],
    ['アニーリング実行時間', valueOrNa(p.anneal_execution, '秒'), 'Amplify が返した実行時間の合計'],
    ['API待ち時間', valueOrNa(p.api_wait, '秒'), typeof p.queue === 'number' ? `AE 実行を含む壁時計。うち待ち行列 ${fmt(p.queue)} 秒` : 'AE 実行を含む壁時計'],
    ['DP処理時間', valueOrNa(p.dp, '秒'), typeof p.dp_search === 'number' ? `うち探索中 ${fmt(p.dp_search)} 秒` : ''],
    ['決定変数数', valueOrNa(p.variables), p.variables_note ? escapeHtml(p.variables_note) : ''],
    ['制約数', valueOrNa(p.constraints), p.constraints_note ? escapeHtml(p.constraints_note) : '1 回の呼び出しでの最大値'],
    ['初期解からの改善量', rec.summary.improvement_min != null ? `${fmt(rec.summary.improvement_min)} 分` : '<span class="na">算出対象外</span>'],
    ['AEによる改善回数', ae ? valueOrNa(p.ae_improvements, '回') : '<span class="na">計測対象外（AE を使わない）</span>',
     ae ? 'AE の応答から作った計画が、その時点の最良を更新した回数' : ''],
  ];
  if (method && method.supports && method.supports.overlap) {
    rows.push(['古典探索とAEの重複時間', valueOrNa(p.overlap, '秒'),
      `AE の求解区間と古典近傍探索の区間の重なり。古典稼働 ${fmt(p.classical_active)} 秒・AE 待ち ${fmt(typeof p.api_wait === 'number' ? p.api_wait : null)} 秒は同じ壁時計の上で重なっており、合計しても全体時間にはならない`]);
  }
  if (p.note) rows.push(['注', escapeHtml(p.note)]);
  return rowsHtml(rows);
}

function assignmentHtml(result) {
  const rows = result.vehicles.map((v, k) => `<tr><td style="color:${VEHICLE_COLORS[k % VEHICLE_COLORS.length]}">${v.name}</td>
    <td>${v.spare ? '🔋 予備' : ''}</td><td>${v.flights.length} / ${v.flight_capacity}</td>
    <td class="left">${v.flights.map((f) => f.sensors.join('・')).join(' → ') || '—'}</td>
    <td>${v.flights.length ? fmt(v.end_recovery, 1) : '—'}</td><td>${v.flights.length ? fmt(v.end_return, 1) : '—'}</td></tr>`).join('');
  return `<table class="assign"><tr><th>車両</th><th>予備</th><th>飛行/上限</th><th class="left">担当センサー（巡回順）</th>
    <th>最後の回復</th><th>帰着</th></tr>${rows}</table>`;
}

function renderPhase3() {
  const rec = state.record;
  const r = state.result;
  if (!rec) { $('p3-result').innerHTML = '<p class="hint">② で「ドローンの巡回を計算」を押すと、ここに結果が出ます。</p>'; return; }
  const s = rec.summary;
  const method = methodById(rec.method_id);
  const banners = [];
  if (rec.status === 'cancelled') {
    banners.push(`<p class="warning">■ ${fmt(s.cancel?.at_seconds, 1)} 秒で中断しました。${escapeHtml(s.retained_note || '')}<br>
      ローカルの待機: ${escapeHtml(s.cancel?.local_wait || '')}<br>リモートのジョブ: ${escapeHtml(s.cancel?.remote_job || '')}</p>`);
  }
  if (rec.status === 'error') banners.push(`<p class="warning">⚠ 計算に失敗しました: ${escapeHtml(s.error || '')}<br>${escapeHtml(s.retained_note || '')}</p>`);
  if (s.ae_failure) banners.push(`<p class="warning">⚠ AE: ${escapeHtml(s.ae_failure)}</p>`);
  if (rec.uses_ae && s.source && s.source.annealing === false && rec.status === 'done') {
    banners.push(`<p class="warning">この計画は古典計算による解です（${escapeHtml(s.source.label)}）。アニーリングによる求解・改善の成功ではありません。</p>`);
  }
  if (s.worker_check && !s.worker_check.consistent) {
    banners.push(`<p class="warning">⚠ 計算用プロセスの値とサーバー本体の再検証の値が一致しません: ${escapeHtml(s.worker_check.mismatches.join('、'))}</p>`);
  }
  const missingWarning = r && r.missing.length ? `<p class="warning">⚠ 未回収 ${r.missing.length} 基：${r.missing.join('、')}</p>` : '';
  const violationWarning = s.violation_list && s.violation_list.length ? `<p class="warning">⚠ 制約違反（独立検証）：<br>
    ${s.violation_list.map(escapeHtml).join('<br>')}</p>` : '';
  const notes = method ? `<details><summary>この方式の問題設定・対応できる制約（他の方式との違い）</summary>
    <ul class="notes">${method.problem_notes.map((n) => `<li>${escapeHtml(n)}</li>`).join('')}</ul>
    <p class="hint">パラメータ: ${escapeHtml(JSON.stringify(rec.params))}<br>実装: ${escapeHtml(rec.implementation?.branch || '')}
      ${escapeHtml((rec.implementation?.commit || '').slice(0, 7))}${rec.implementation?.dirty ? '（未コミットの変更あり）' : ''}・記録 ${escapeHtml(rec.run_id)}</p></details>` : '';
  const plan = r ? `
    <div class="metrics">
      <div class="metric"><div class="value">${fmt(r.makespan_recovery, 1)} 分</div>
        <div class="label">最後のセンサーの回復${r.endMode === 'return' ? '' : '（目的）'}</div></div>
      <div class="metric"><div class="value">${fmt(r.makespan_return, 1)} 分</div>
        <div class="label">全車が拠点に帰着${r.endMode === 'return' ? '（目的）' : '（参考）'}</div></div>
      <div class="metric"><div class="value">${Object.keys(r.recover_time).length} / ${r.targets.length}</div>
        <div class="label">回復したセンサー</div></div>
    </div>
    ${r.unreachable.length ? `<p class="note">ドローンで届かない（対応不能）: ${r.unreachable.join('、')}</p>` : ''}
    <h3>車両ごとの担当・巡回順序・予備バッテリー</h3>${assignmentHtml(r)}
    <h3>車ごとの時刻表</h3>${ganttHtml(r)}${timetableHtml(r)}` : '<p class="hint">表示できる計画はありません。</p>';
  $('p3-result').innerHTML = `
    <div id="stale-note" class="note"></div>
    ${banners.join('')}${missingWarning}${violationWarning}
    <h3>基本結果</h3>${basicResultHtml(rec)}
    <h3>計算性能</h3>${performanceHtml(rec)}
    ${(rec.trace || []).length ? `<h3>最終回復時刻の推移</h3>${traceSvg(rec.trace, rec.perf?.total_wall)}` : ''}
    <h3>回復計画</h3>${plan}${notes}`;
  $('btn-back-p2').hidden = false;
  renderStaleNote();
}

// 結果を出したあとに被害・台数・担当範囲などの条件を変えたら、表示中の結果が前の条件のものだと知らせる
function renderStaleNote() {
  const note = $('stale-note');
  if (!note) return;
  if (!state.result || damageKey() === state.resultKey) { note.textContent = ''; return; }
  let before = null;
  try { before = JSON.parse(state.resultKey); } catch (error) { before = null; }
  const now = conditionParts();
  const changed = before && typeof before === 'object' && !Array.isArray(before)
    ? Object.keys(CONDITION_LABELS).filter((k) => JSON.stringify(before[k]) !== JSON.stringify(now[k])) : [];
  const what = changed.length ? changed.map((k) => CONDITION_LABELS[k]).join('・') : '条件';
  const territoryNote = changed.includes('territory')
    ? `（表示中の結果は担当範囲${before.territory ? 'あり' : 'なし'}で計算したもの）` : '';
  note.textContent = `※ 結果を出したあとに${what}が変わりました${territoryNote}。表示中の結果は前の条件のものです。② でもう一度計算してください。`;
}
$('btn-back-p2').onclick = () => setView('p2');

// ============================================================
// 最適化方式（解法）の選択と詳細パラメータ
// ============================================================
// 一覧・既定値・説明はサーバーの /api/phase2/methods（server/methods.py）から作る。新しい解法を足しても、ここは変えなくてよい
function methodById(id) { return state.methods?.methods.find((m) => m.id === id) || null; }

function currentParams(methodId) {
  const method = methodById(methodId);
  if (!method) return {};
  return { ...method.defaults, ...(state.methodParams[methodId] || {}) };
}

function renderMethodOptions() {
  const select = $('phase2-method');
  select.innerHTML = state.methods.methods.map((m) => `<option value="${m.id}">${escapeHtml(m.label)}</option>`).join('');
  select.value = localStorage.getItem('phase2-method') && methodById(localStorage.getItem('phase2-method'))
    ? localStorage.getItem('phase2-method') : state.methods.methods[0].id;
  select.onchange = () => { localStorage.setItem('phase2-method', select.value); renderMethod(); };
  renderMethod();
}

function renderMethod() {
  const method = methodById($('phase2-method').value);
  if (!method) return;
  $('method-info').innerHTML = `<div>${escapeHtml(method.summary)}</div>
    <div class="roles"><span class="tag classical">古典計算</span> ${escapeHtml(method.roles.classical)}</div>
    <div class="roles"><span class="tag anneal">アニーリング</span> ${escapeHtml(method.roles.annealing)}</div>
    <details class="sub"><summary>問題設定・対応できる制約（他の方式との違い）</summary>
      <ul class="notes">${method.problem_notes.map((n) => `<li>${escapeHtml(n)}</li>`).join('')}</ul>
      <div class="hint" style="font-size:12px">版: ${escapeHtml(method.version)}<br>既定値の出典: ${escapeHtml(method.default_source)}<br>
      ソースコード: ${method.sources.map(escapeHtml).join('、')}</div></details>`;
  // 選んだ方式に関係するパラメータだけを出す
  const values = currentParams(method.id);
  const defs = state.methods.params;
  $('method-params').innerHTML = method.params.map((name) => {
    const d = defs[name];
    const unit = d.unit ? `（${d.unit}）` : '';
    const changed = values[name] !== method.defaults[name] ? ' class="changed"' : '';
    const input = d.type === 'choice'
      ? `<select data-param="${name}">${d.choices.map((c) => `<option value="${c}"${c === values[name] ? ' selected' : ''}>${c}</option>`).join('')}</select>`
      : `<input type="number" data-param="${name}" value="${values[name]}" min="${d.min}" max="${d.max}" step="${d.step}">`;
    return `<label title="${escapeHtml(d.help)}"${changed}>${escapeHtml(d.label)}${unit}${input}</label>`;
  }).join('') + (method.supports.time_budget ? '' : '<p class="hint" style="font-size:12px">この方式には全体の時間上限がありません（締切の二分探索が収束するまで。中断はできます）。</p>')
    + (method.supports.seed ? '' : '<p class="hint" style="font-size:12px">この方式に乱数シードの設定はありません（AE にシードは渡せません）。</p>');
  $('method-params').querySelectorAll('[data-param]').forEach((el) => {
    el.onchange = () => {
      const name = el.dataset.param;
      const d = defs[name];
      const value = d.type === 'float' ? parseFloat(el.value) : parseInt(el.value, 10);
      state.methodParams[method.id] = { ...(state.methodParams[method.id] || {}), [name]: value };
      if (value === method.defaults[name]) delete state.methodParams[method.id][name];
      el.parentElement.classList.toggle('changed', value !== method.defaults[name]);
    };
  });
  updateMethodWarning();
}
$('btn-params-reset').onclick = () => { delete state.methodParams[$('phase2-method').value]; renderMethod(); };

// 選んだ方式で今の条件を解けるかを、実行の前に知らせる（最終判断はサーバー）
function updateMethodWarning() {
  const method = methodById($('phase2-method')?.value);
  if (!method) return;
  const messages = [];
  if (method.uses_ae && !state.methods.ae_available) messages.push('Amplify のトークンが設定されていないため、この方式は実行できません');
  if (!method.supports.end_mode_return && endMode() === 'return') messages.push('この方式は「最後の回復時刻」だけを目的にできます（詳しい設定の「終了時刻の定義」を戻してください）');
  if (method.supports.max_down && state.down.size > method.supports.max_down) messages.push(`この方式は通信断 ${method.supports.max_down} 基まで（今は ${state.down.size} 基）`);
  if (!method.supports.spare_battery) messages.push('この方式は予備バッテリーを扱いません（評価仕様の「予備 1 個」とは条件が異なります）');
  if (territoryOn() && !method.supports.territory) messages.push('この方式は担当範囲の限定に対応していません（限定なしで実行するか、総数え上げ型・CVRP 型を選んでください）');
  $('method-warning').hidden = !messages.length;
  $('method-warning').innerHTML = messages.map(escapeHtml).join('<br>');
}

// ============================================================
// 共通評価仕様 v1.1 の評価ケース
// ============================================================
function renderCaseOptions() {
  const select = $('eval-case');
  select.innerHTML = '<option value="custom">任意の条件（地図で設定）</option>' +
    Object.values(state.cases).map((c) => `<option value="${c.id}">${escapeHtml(c.label)}</option>`).join('');
  select.onchange = () => selectCase(select.value);
}

async function selectCase(id) {
  if (id === 'custom') { state.caseId = null; renderCaseNote(); return; }
  const c = state.cases[id];
  // 評価ケースは Phase 1 の厳密解の配置（80 基・総コスト 6,240）に固定する
  if (!isExactPlacement()) await loadExact();
  remember();
  state.closed = new Set(c.closed);
  state.down = new Set(c.down);
  for (const b of c.bases) { const input = $(`base-${b.base_id}`); if (input) input.value = b.vehicles; }
  $('f-charge').value = c.fleet.charge_min;
  $('f-builtin').value = c.fleet.flights_builtin;
  document.querySelector('input[name=end-mode][value=recovery]').checked = true;
  state.epicenter = null;
  state.caseId = id;
  onDamageChanged();
  renderCaseNote();
}

function isExactPlacement() {
  const p = state.placement;
  const ids = new Set(Object.values(state.cases)[0]?.placement_ids || []);
  return !!p && p.total_cost === 6240 && p.placed.length === ids.size && p.placed.every((x) => ids.has(x.id))
    && (p.source || '').startsWith('厳密解');
}

// 評価ケースから条件が変わっていたら、任意の条件として扱う（黙って評価ケースとして記録しない）
function caseStillMatches() {
  const c = state.cases[state.caseId];
  if (!c) return false;
  const same = (a, b) => a.size === b.length && b.every((x) => a.has(x));
  const fleet = fleetValues();
  return same(state.down, c.down) && same(state.closed, c.closed) && isExactPlacement()
    && c.bases.every((b) => +($(`base-${b.base_id}`)?.value ?? -1) === b.vehicles)
    && fleet.charge_min === c.fleet.charge_min && fleet.flights_builtin === c.fleet.flights_builtin
    && endMode() === 'recovery';
}

function checkCase() {
  if (state.caseId && !caseStillMatches()) {
    state.caseId = null;
    $('eval-case').value = 'custom';
    renderCaseNote('評価ケースから条件が変わったため、任意の条件として扱います。');
    return;
  }
  renderCaseNote();
}

function renderCaseNote(extra) {
  const c = state.cases[state.caseId];
  $('eval-case-note').innerHTML = (extra ? `<span class="note">${escapeHtml(extra)}</span><br>` : '') + (c
    ? `共通評価仕様 ${c.evaluation_version}・実験${c.experiment}：Phase 1 厳密解の配置（80 基・総コスト ${c.placement_total_cost.toLocaleString()}）、`
      + `通信断 ${c.down.length} 基・通行止め ${c.closed.length} 区間、車両 ${c.bases.map((b) => `${b.base_id} ${b.vehicles}台`).join('・')}、`
      + `充電 ${c.fleet.charge_min} 分・内蔵 ${c.fleet.flights_builtin} 飛行・予備 ${c.fleet.spare_total} 個（+${c.fleet.flights_per_spare} 飛行）`
      + (c.maximum_recoverable ? `、最大回復数 ${c.maximum_recoverable}（仕様 §5）` : '') + '。地図で被害を変えると任意の条件になります。'
    : '');
}

// ============================================================
// ④ 実行結果の比較
// ============================================================
async function loadRuns() {
  try {
    state.runs = (await api('/api/phase2/runs')).runs;
  } catch (error) { state.runs = []; }
  renderRuns();
}

function sameConditions(c) {
  if (!c) return false;
  const same = (a, b) => a.size === b.length && b.every((x) => a.has(x));
  const fleet = fleetValues();
  return same(state.down, c.down) && same(state.closed, c.closed) && c.end_mode === endMode()
    && Boolean(c.territory) === territoryOn()
    && c.fleet.charge_min === fleet.charge_min && c.fleet.flights_builtin === fleet.flights_builtin
    && c.bases.every((b) => +($(`base-${b.base_id}`)?.value ?? -1) === b.vehicles);
}

function visibleRuns() {
  const all = [...state.runs].reverse();
  return $('runs-filter').value === 'all' ? all : all.filter((r) => sameConditions(r.conditions));
}

function renderRuns() {
  const runs = visibleRuns();
  if (!runs.length) {
    $('runs-table').innerHTML = `<p class="hint">${state.runs.length ? '今の条件と同じ結果はまだありません（「すべての結果」で全件）' : 'まだ結果はありません'}。</p>`;
    return;
  }
  // 同じ条件の中で、回復数が最多 → 最後の回復時刻が最短の結果に ★（回復数が違う結果を時刻だけで比べない）
  const bestOf = {};
  for (const r of runs) {
    const s = r.summary;
    if (s.recovered == null || s.violations) continue;
    const b = bestOf[r.condition_key];
    if (!b || s.recovered > b.recovered || (s.recovered === b.recovered && s.recovery_min < b.recovery_min - 1e-6)) {
      bestOf[r.condition_key] = { recovered: s.recovered, recovery_min: s.recovery_min, id: r.run_id };
    }
  }
  const num = (v, unit, digits = 2) => (typeof v === 'number' ? `${Number.isInteger(v) ? v : v.toFixed(digits)}${unit}` : '<span class="na">—</span>');
  const status = { done: '完了', cancelled: '中断', error: 'エラー' };
  $('runs-table').innerHTML = `<table class="runs"><tr><th></th><th class="left">条件</th><th class="left">解法</th>
    <th>回復</th><th>最終回復</th><th>全体時間</th><th>変数</th><th>違反</th><th>状態</th><th></th></tr>
    ${runs.map((r) => {
      const s = r.summary, p = r.perf || {};
      const star = bestOf[r.condition_key]?.id === r.run_id ? '★ ' : '';
      const cond = (r.case ? `評価:${r.case.id}` : `任意 ${r.condition_key.slice(0, 6)}`) + (r.conditions.territory ? '・担当範囲あり' : '');
      return `<tr data-run="${r.run_id}"><td><input type="checkbox" class="run-check" value="${r.run_id}"></td>
        <td class="left" title="${escapeHtml(r.run_id)}">${escapeHtml(cond)}</td>
        <td class="left" title="${escapeHtml(JSON.stringify(r.params))}">${escapeHtml(r.method_label)}${s.source && r.uses_ae && s.source.annealing === false ? ' <span class="na">(古典解)</span>' : ''}</td>
        <td>${s.recovered ?? '—'}${s.max_recoverable != null ? '/' + s.max_recoverable : ''}</td>
        <td>${star}${num(s.recovery_min, '')}</td><td>${num(p.total_wall, 's', 1)}</td>
        <td>${num(p.variables, '')}</td><td class="${s.violations ? 'ng' : ''}">${s.violations}</td>
        <td>${status[r.status] || r.status}</td>
        <td class="nowrap"><button class="mini" data-show="${r.run_id}" ${r.has_plan ? '' : 'disabled'}>表示</button><button class="mini" data-del="${r.run_id}">削除</button></td></tr>`;
    }).join('')}</table>
    <p class="hint" style="font-size:11px">★ 同じ条件の中で回復数が最多、そのうえで最後の回復時刻が最短（違反なし）。時刻は分、全体時間は計算用プロセスの壁時計。</p>`;
  $('runs-table').querySelectorAll('[data-show]').forEach((b) => { b.onclick = () => showRun(b.dataset.show); });
  $('runs-table').querySelectorAll('[data-del]').forEach((b) => {
    b.onclick = async () => { await api(`/api/phase2/runs/${b.dataset.del}`, undefined, 'DELETE'); await loadRuns(); };
  });
}
$('runs-filter').onchange = renderRuns;
$('btn-runs-refresh').onclick = loadRuns;

async function showRun(runId) {
  const rec = await api(`/api/phase2/runs/${runId}`);
  // 結果の条件を地図に反映する（「1つ戻す」で元に戻せる）
  remember();
  state.closed = new Set(rec.conditions.closed);
  state.down = new Set(rec.conditions.down);
  for (const b of rec.conditions.bases) { const input = $(`base-${b.base_id}`); if (input) input.value = b.vehicles; }
  $('f-charge').value = rec.conditions.fleet.charge_min;
  $('f-builtin').value = rec.conditions.fleet.flights_builtin;
  document.querySelector(`input[name=end-mode][value=${rec.conditions.end_mode}]`).checked = true;
  $('p2-territory').checked = Boolean(rec.conditions.territory);
  renderTerritoryInfo();
  if (rec.case && state.cases[rec.case.id]) {
    if (!isExactPlacement()) await loadExact();
    state.caseId = rec.case.id; $('eval-case').value = rec.case.id;
  } else { state.caseId = null; $('eval-case').value = 'custom'; }
  onDamageChanged(false);
  const view = rec.view;
  showRecord(rec, view, damageKey());
}

function exportRuns(format) {
  const checked = [...document.querySelectorAll('.run-check:checked')].map((c) => c.value);
  const ids = checked.length ? checked : visibleRuns().map((r) => r.run_id);
  window.location.href = `/api/phase2/runs/export?format=${format}&ids=${encodeURIComponent(ids.join(','))}`;
}
$('btn-export-json').onclick = () => exportRuns('json');
$('btn-export-csv').onclick = () => exportRuns('csv');

// ============================================================
// はじめに: データを読み、入力欄に初期値を入れ、入口を出す
// ============================================================
async function start() {
  state.data = await api('/api/map');
  const d = state.data.defaults;
  $('solver-label').textContent = `ソルバー: ${state.data.solver}`;
  $('p1-grid').value = d.phase1.grid; $('p1-lam-one').value = d.phase1.lam_one;
  $('p1-lam-ab').value = d.phase1.lam_ab; $('p1-lam-cov').value = d.phase1.lam_cov;
  $('p1-cross').checked = d.phase1.cross; $('p1-time').value = d.phase1.time_limit_ms;
  $('f-charge').value = d.fleet.charge_min; $('f-builtin').value = d.fleet.flights_builtin;
  $('d-s-radius').value = d.damage.sensor_radius_km; $('d-s-strength').value = d.damage.sensor_strength;
  $('d-r-radius').value = d.damage.road_radius_km; $('d-r-strength').value = d.damage.road_strength;
  fillPhase1Tables();
  $('base-inputs').innerHTML = state.data.sample.bases.map((b) =>
    `<label>${b.name.split('（')[0]}（${b.base_id}）<input type="number" id="base-${b.base_id}" min="0" max="10" value="${b.vehicles}"></label>`)
    .join('');
  state.data.sample.bases.forEach((b) => { $(`base-${b.base_id}`).onchange = () => onDamageChanged(); });
  ['f-charge', 'f-builtin'].forEach((id) => { $(id).onchange = () => onDamageChanged(false); });
  document.querySelectorAll('input[name=end-mode]').forEach((el) => { el.onchange = () => onDamageChanged(false); });
  const [methods, cases] = await Promise.all([api('/api/phase2/methods'), api('/api/eval/cases')]);
  state.methods = methods;
  state.cases = Object.fromEntries(cases.cases.map((c) => [c.id, c]));
  try { state.territory = await api('/api/phase2/territory'); } catch (error) { state.territory = null; }
  $('p2-territory').onchange = () => { renderTerritoryInfo(); updateMethodWarning(); renderRuns(); renderStaleNote(); };
  renderTerritoryInfo();
  renderMethodOptions();
  renderCaseOptions();
  loadRuns();

  drawArea();
  drawRoads();
  drawBases();
  setSampleDamage();
  setView('p1');
  $('entry-status').textContent = '';
}

// 入口のボタン
function closeEntry() { $('entry').hidden = true; }
$('entry-p1').onclick = () => { closeEntry(); setView('p1'); };
$('entry-exact').onclick = async () => {
  $('entry-status').textContent = '読み込んでいます…';
  await loadExact();
  closeEntry();
  setView('p2');
};
$('entry-file').onchange = async (e) => {
  try {
    await loadPlacementFile(e.target.files[0]);
    closeEntry();
    setView('p2');
  } catch (error) {
    $('entry-status').textContent = `読み込めませんでした: ${error.message}`;
  }
};

start().catch((error) => { $('entry-status').textContent = `データを読み込めませんでした: ${error.message}`; });

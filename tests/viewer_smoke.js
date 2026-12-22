/* Smoke test for the viewer script without a browser.

   usage: node tests/viewer_smoke.js path/to/viewer.html

   A tiny stand-in DOM is built from the ids in the page, the page script is
   run against it, and the main interactions are driven: selecting edges,
   scrubbing, probing, charts, units, export, display options, keyboard and
   the live-app flow.  Every canvas call is checked for non-finite numbers. */
'use strict';
const fs = require('fs');
const vm = require('vm');

const htmlPath = process.argv[2];
if (!htmlPath) { console.error('usage: node viewer_smoke.js viewer.html'); process.exit(2); }
const html = fs.readFileSync(htmlPath, 'utf8');

function scriptBody(id) {
  const m = html.match(new RegExp('<script id="' + id + '"[^>]*>([\\s\\S]*?)</script>'));
  return m ? m[1] : 'null';
}
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const appSource = scripts[scripts.length - 1];

let failures = 0;
function check(cond, msg) {
  if (cond) return;
  failures++;
  console.error('FAIL: ' + msg);
}

// ---------------------------------------------------------------- fake DOM
const ctxStats = { calls: 0, bad: [] };
function fakeContext(canvas) {
  const store = {};
  const numeric = new Set(['moveTo', 'lineTo', 'arc', 'rect', 'fillRect', 'strokeRect', 'clearRect', 'drawImage', 'setTransform', 'fillText']);
  return new Proxy(store, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'measureText') return (s) => ({ width: String(s).length * 6.5 });
      if (k === 'getImageData') return (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h });
      if (k === 'canvas') return canvas;
      return (...args) => {
        ctxStats.calls++;
        ctxStats[k] = (ctxStats[k] || 0) + 1;
        if (numeric.has(k)) {
          for (const a of args) if (typeof a === 'number' && !isFinite(a)) { ctxStats.bad.push(k + '(' + args.join(',') + ')'); break; }
        }
      };
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}

class Node {
  constructor(tag) {
    this.tagName = (tag || 'div').toUpperCase();
    this.children = []; this.parentNode = null; this.attrs = {}; this.listeners = {};
    this.style = { setProperty(k, v) { this[k] = v; } };
    this._text = ''; this.className = ''; this.hidden = false; this.value = ''; this.checked = false;
    this.type = ''; this.title = ''; this.onclick = null; this.rect = { left: 0, top: 0, width: 300, height: 150 };
    this.width = 300; this.height = 150; this.files = null;
    const self = this;
    this.classList = {
      add(c) { if (!self.className.split(/\s+/).includes(c)) self.className = (self.className + ' ' + c).trim(); },
      remove(c) { self.className = self.className.split(/\s+/).filter((x) => x !== c).join(' '); },
      contains(c) { return self.className.split(/\s+/).includes(c); },
      toggle(c, on) { const has = this.contains(c); const want = on === undefined ? !has : !!on; if (want) this.add(c); else this.remove(c); return want; },
    };
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(n) { n.parentNode = this; this.children.push(n); return n; }
  removeChild(n) { const i = this.children.indexOf(n); if (i >= 0) this.children.splice(i, 1); n.parentNode = null; return n; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.children = []; this._text = String(v); }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'class') this.className = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  hasAttribute(k) { return k in this.attrs; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn) { (this.listeners[type] || (this.listeners[type] = [])).push(fn); }
  dispatch(type, ev) {
    ev = Object.assign({ type, target: this, preventDefault() {}, stopPropagation() {}, button: 0, clientX: 0, clientY: 0 }, ev || {});
    (this.listeners[type] || []).slice().forEach((fn) => fn(ev));
    if (type === 'click' && typeof this.onclick === 'function') this.onclick(ev);
    return ev;
  }
  click() { this.dispatch('click'); }
  focus() {}
  contains(n) { for (let p = n; p; p = p.parentNode) if (p === this) return true; return false; }
  getBoundingClientRect() { return Object.assign({ right: this.rect.left + this.rect.width, bottom: this.rect.top + this.rect.height }, this.rect); }
  getContext() { if (!this._ctx) this._ctx = fakeContext(this); return this._ctx; }
  setPointerCapture() {}
}
class TextNode { constructor(t) { this.textContent = String(t); this.parentNode = null; } }

const byId = {};
for (const m of html.matchAll(/<([a-zA-Z0-9]+)\b([^>]*?\bid="([^"]+)"[^>]*)>/g)) {
  const [, tag, attrs, id] = m;
  if (tag === 'script') continue;
  const n = new Node(tag);
  n.id = id;
  const get = (k) => { const a = attrs.match(new RegExp('\\b' + k + '="([^"]*)"')); return a ? a[1] : null; };
  n.type = get('type') || '';
  if (get('value') !== null) n.value = get('value');
  n.checked = /\bchecked\b/.test(attrs);
  n.hidden = /\bhidden\b/.test(attrs);
  if (get('class')) n.className = get('class');
  if (tag === 'select') {
    const body = html.slice(m.index).match(/<select[^>]*>([\s\S]*?)<\/select>/)[1];
    const opts = [...body.matchAll(/<option value="([^"]*)"( selected)?/g)];
    const sel = opts.find((o) => o[2]) || opts[0];
    n.value = sel ? sel[1] : '';
  }
  byId[id] = n;
}
byId.stage.rect = { left: 0, top: 0, width: 900, height: 640 };
['chart-speed', 'chart-size', 'chart-profile'].forEach((id) => { byId[id].rect = { left: 0, top: 0, width: 360, height: 170 }; });

const docListeners = {};
const document = {
  title: '',
  body: new Node('body'),
  documentElement: new Node('html'),
  getElementById(id) { if (!byId[id]) throw new Error('missing element #' + id); return byId[id]; },
  createElement(tag) { return new Node(tag); },
  createElementNS(ns, tag) { return new Node(tag); },
  createTextNode(t) { return new TextNode(t); },
  addEventListener(type, fn) { (docListeners[type] || (docListeners[type] = [])).push(fn); },
};
function docDispatch(type, ev) {
  ev = Object.assign({ type, target: document.body, preventDefault() {}, key: '', code: '' }, ev || {});
  (docListeners[type] || []).forEach((fn) => fn(ev));
}

let rafQueue = [];
function flush(times) {
  for (let i = 0; i < (times || 3); i++) { const q = rafQueue; rafQueue = []; q.forEach((fn) => fn(i * 100 + 1000)); }
}
const clipboard = { last: null };
const storage = {};
class FakeImage { constructor() { this.complete = true; this.naturalWidth = 320; this.naturalHeight = 256; this.onload = null; } set src(v) { this._src = v; } }

function makeSandbox(appConfig, fetchImpl) {
  byId['edgetrack-data'] = { textContent: appConfig ? 'null' : scriptBody('edgetrack-data') };
  byId['edgetrack-app'] = { textContent: appConfig ? JSON.stringify(appConfig) : 'null' };
  const window = { devicePixelRatio: 2, addEventListener() {} };
  const sandbox = {
    window, document, console, atob, Blob, URL, setTimeout, clearTimeout,
    Image: FakeImage,
    requestAnimationFrame: (fn) => { rafQueue.push(fn); return rafQueue.length; },
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    navigator: { clipboard: { writeText: (t) => { clipboard.last = t; return Promise.resolve(); } } },
    localStorage: { getItem: (k) => (k in storage ? storage[k] : null), setItem: (k, v) => { storage[k] = String(v); } },
    fetch: fetchImpl || (() => Promise.reject(new Error('no network in the test'))),
    Int16Array, Int32Array, Float32Array, Uint8Array, Math, JSON, Number, String, Object, Array, Promise, isFinite, isNaN, Infinity, NaN,
  };
  sandbox.globalThis = sandbox;
  return sandbox;
}

// ---------------------------------------------------------------- static viewer
const sandbox = makeSandbox(null);
vm.createContext(sandbox);
vm.runInContext(appSource, sandbox, { filename: 'app.js' });
const ET = sandbox.window.EdgeTrack;
check(!!ET, 'window.EdgeTrack is exported');
flush();
const D = ET.data(), S = ET.state;
check(D && D.tracks.length > 0, 'data decoded with tracks');
check(S.sel > 0, 'an edge is pre-selected on load');
check(byId['edge-tiles'].children.length === 5 || byId['edge-tiles'].children.length === 6, 'tiles rendered: ' + byId['edge-tiles'].children.length);
check(/Edge \d+/.test(byId['edge-title'].textContent), 'edge title set');
check(byId['edge-story'].children.length >= 2, 'story has a beginning and an end');
check(byId['edge-list'].children.length === D.tracks.length, 'list has one row per edge');
check(ctxStats.stroke > 0 && ctxStats.drawImage > 0, 'stage drew image and edges');
check(byId['movie-name'].textContent.length > 0, 'movie name shown');
check(byId['welcome'].hidden && byId['veil'].hidden, 'no overlay over a loaded movie');

// every point decoded sensibly
let ptCount = 0, nanV = 0, nxtOk = 0, nxtAll = 0;
D.frames.forEach((fr, f) => {
  for (let i = 0; i < fr.n; i++) {
    ptCount++;
    if (!(fr.x[i] >= -1 && fr.x[i] <= D.W && fr.y[i] >= -1 && fr.y[i] <= D.H)) check(false, 'point out of range in frame ' + f);
    if (fr.v[i] !== fr.v[i]) nanV++;
    if (f < D.T - 1) { nxtAll++; if (fr.nxt[i] >= 0) { nxtOk++; if (fr.nxt[i] >= D.frames[f + 1].n) check(false, 'nxt out of range'); } }
  }
});
check(ptCount > 1000, 'points decoded: ' + ptCount);
check(nanV / ptCount < 0.1, 'few points without a speed: ' + (100 * nanV / ptCount).toFixed(1) + '%');
check(nxtOk / nxtAll > 0.85, 'most points link to the next frame: ' + (100 * nxtOk / nxtAll).toFixed(1) + '%');

// scrub through the movie with every edge selected in turn
D.tracks.forEach((t) => {
  ET.select(t.id, true); flush();
  check(S.sel === t.id, 'select edge ' + t.id);
  [t.first, Math.round((t.first + t.last) / 2), t.last, 0, D.T - 1].forEach((f) => { ET.setFrame(f); flush(); });
});
check(ctxStats.bad.length === 0, 'no non-finite numbers reached the canvas: ' + ctxStats.bad.slice(0, 3).join(' | '));

// absent-frame notice
const late = D.tracks.find((t) => t.first > 0);
if (late) {
  ET.select(late.id, false); ET.setFrame(0); flush();
  check(!byId['edge-absent'].hidden, 'absent notice shown before an edge exists');
  byId['edge-absent-go'].click(); flush();
  check(S.frame === late.first, 'absent notice jumps to the first frame of the edge');
  check(byId['edge-absent'].hidden, 'absent notice hidden once the edge is visible');
}

// pointer: hover, select, probe
function screenOf(f, i) { const fr = D.frames[f]; return [S.view.ox + (fr.x[i] + 0.5) * S.view.k, S.view.oy + (fr.y[i] + 0.5) * S.view.k]; }
ET.select(0); ET.setFrame(20); flush();
check(byId['edge-detail'].hidden && !byId['edge-empty'].hidden, 'empty state after clearing the selection');
check(byId['overview-tiles'].children.length === 3, 'overview tiles shown');
const fr20 = D.frames[20], seg0 = fr20.segs[0], pi = seg0.start + (seg0.count >> 1);
let [sx, sy] = screenOf(20, pi);
const view = byId.view, stage = byId.stage;
stage.dispatch('pointermove', { target: view, clientX: sx, clientY: sy });
check(S.hover === seg0.track, 'hover finds the edge under the pointer');
check(!byId['stage-tip'].hidden && /Edge/.test(byId['stage-tip'].textContent), 'hover tooltip shown');
stage.dispatch('pointerdown', { target: view, clientX: sx, clientY: sy, pointerId: 1 });
stage.dispatch('pointerup', { target: view, clientX: sx, clientY: sy, pointerId: 1 });
flush();
check(S.sel === seg0.track, 'click selects the edge');
check(S.probe === null, 'first click does not place a probe');
stage.dispatch('pointerdown', { target: view, clientX: sx, clientY: sy, pointerId: 1 });
stage.dispatch('pointerup', { target: view, clientX: sx, clientY: sy, pointerId: 1 });
flush();
check(S.probe && S.probe.track === seg0.track, 'second click places a probe');
if (S.probe) {
  let n = 0; for (let f = 0; f < D.T; f++) if (S.probe.chain[f] >= 0) n++;
  const tr = D.byId[seg0.track];
  check(n > 0.6 * tr.f.length, 'probe follows the edge through most of its life: ' + n + ' of ' + tr.f.length);
  check(/orange ring/.test(byId['probe-hint'].textContent), 'probe hint updated');
  check(byId['speed-legend'].children.length === 3, 'legend lists the probe series');
}
// drag pans instead of selecting
const before = S.sel, ox0 = S.view.ox;
stage.dispatch('pointerdown', { target: view, clientX: 400, clientY: 300, pointerId: 1 });
stage.dispatch('pointermove', { target: view, clientX: 440, clientY: 330 });
stage.dispatch('pointerup', { target: view, clientX: 440, clientY: 330, pointerId: 1 });
check(S.sel === before && Math.abs(S.view.ox - ox0 - 40) < 1e-6, 'drag pans the view and keeps the selection');
stage.dispatch('wheel', { target: view, clientX: 300, clientY: 300, deltaY: -200, deltaMode: 0 });
check(S.view.k > 1 && !S.view.fit, 'wheel zooms');
byId['zoom-fit'].click(); check(S.view.fit, 'fit button');
byId['zoom-in'].click(); byId['zoom-out'].click(); flush();

// charts: hover tooltip and click to seek
const cs = byId['chart-speed'];
cs.dispatch('pointermove', { clientX: 200, clientY: 60 }); flush();
check(!byId['chart-speed-tip'].hidden && /Frame \d+/.test(byId['chart-speed-tip'].textContent), 'chart tooltip: ' + byId['chart-speed-tip'].textContent);
const f0 = S.frame;
cs.dispatch('click', { clientX: 300, clientY: 60 }); flush();
check(S.frame !== f0, 'clicking the chart seeks');
cs.dispatch('pointerleave'); flush();
check(byId['chart-speed-tip'].hidden, 'chart tooltip hides on leave');
const cp = byId['chart-profile'];
cp.dispatch('pointermove', { clientX: 180, clientY: 60 }); flush();
check(S.profileHover >= 0, 'profile hover marks a point on the stage');
cp.dispatch('click', { clientX: 180, clientY: 60 }); flush();
check(S.probe && S.probe.chain[S.frame] >= 0, 'clicking the profile places the probe');
byId['speed-table-toggle'].click();
check(!byId['speed-table'].hidden && byId['chart-speed-box'].hidden, 'table view replaces the chart');
check(byId['speed-table'].children.length === 1, 'table built');
byId['speed-table-toggle'].click();
check(byId['speed-table'].hidden && !byId['chart-speed-box'].hidden, 'chart view restored');
[3, 5, 9, 1].forEach((n) => { byId['smooth-' + n].checked = true; byId['smooth-' + n].dispatch('change'); });

// units
byId['unit-pixel'].value = '0.5'; byId['unit-frame'].value = '0.1';
byId['unit-pixel'].dispatch('change'); flush();
check(/nm\/s/.test(byId['legend-title'].textContent), 'legend switches to physical units: ' + byId['legend-title'].textContent);
check(/nm\/s/.test(byId['chart-speed-title'].textContent), 'chart title carries the unit');
check(/nm/.test(byId['scalebar-label'].textContent), 'scale bar in nm: ' + byId['scalebar-label'].textContent);
check(/t = /.test(byId['hud-time'].textContent), 'time readout shown');
const trSel = D.byId[S.sel];
const tileText = byId['edge-tiles'].children[0].textContent;
check(/nm\/s/.test(tileText), 'speed tile in nm/s: ' + tileText);

// export
byId['edge-copy'].click();
check(typeof clipboard.last === 'string' && clipboard.last.split('\n').length === trSel.f.length + 2, 'edge CSV has one row per frame');
check(/^edge\tframe\ttime_s\tkind\tspeed_nm_per_s/.test(clipboard.last), 'copied table is tab-separated with unit names: ' + (clipboard.last || '').split('\n')[0]);
check(/speed_at_probe/.test(clipboard.last.split('\n')[0]), 'edge CSV includes the probe column');
byId['all-copy'].click();
check(clipboard.last.split('\n').length === D.tracks.length + 2, 'summary CSV has one row per edge');
byId['edge-csv'].click(); byId['all-csv'].click();
byId['unit-reset'].click(); flush();
check(/px\/frame/.test(byId['legend-title'].textContent), 'units reset to px/frame');

// display options
['identity', 'plain', 'speed'].forEach((m) => { byId['color-' + m].checked = true; byId['color-' + m].dispatch('change'); flush(); });
check(!byId['legend-speed'].hidden, 'speed legend visible in speed mode');
['show-arrows', 'show-trail', 'show-labels', 'show-dim'].forEach((id) => { byId[id].checked = !byId[id].checked; byId[id].dispatch('change'); flush(); byId[id].checked = !byId[id].checked; byId[id].dispatch('change'); });
byId['show-labels'].checked = true; byId['show-labels'].dispatch('change'); flush();
check(ctxStats.fillText > 0, 'edge numbers drawn');
['gold', 'off', 'grey'].forEach((v) => { byId['image-look'].value = v; byId['image-look'].dispatch('change'); flush(); });
byId['line-weight'].value = '3'; byId['line-weight'].dispatch('input');
byId['color-range'].value = '0.25'; byId['color-range'].dispatch('change'); flush();
check(/0\.25/.test(byId['legend-max'].textContent), 'custom colour range: ' + byId['legend-max'].textContent);
byId['color-range-auto'].click();

// list and tabs
byId['tab-all'].click();
check(!byId['panel-all'].hidden && byId['panel-edge'].hidden, 'tab switch');
['speed', 'life', 'length', 'id'].forEach((v) => { byId['sort-edges'].value = v; byId['sort-edges'].dispatch('change'); check(byId['edge-list'].children.length === D.tracks.length, 'sort ' + v); });
const row = byId['edge-list'].children[1];
row.dispatch('pointerenter'); check(S.hover > 0, 'row hover highlights on the stage'); row.dispatch('pointerleave');
row.click(); flush();
check(S.sel === D.tracks[1].id && !byId['panel-edge'].hidden, 'row click selects and returns to the edge tab');
byId['tab-run'].click();
check(byId['run-facts'].children.length >= 6, 'analysis facts listed');
check(/Edge clarity/.test(byId['run-facts'].textContent), 'edge clarity reported');
check(byId['run-actions'].hidden, 'run button hidden in a saved viewer');
check(/^×1$/.test(byId['out-sensitivity'].textContent), 'settings shown: ' + byId['out-sensitivity'].textContent);
byId['tab-edge'].click();

if (process.env.VERBOSE) {
  ET.select(D.tracks[0].id, true); ET.setFrame(30); flush();
  console.log('title   :', byId['edge-kind'].textContent, '/', byId['edge-title'].textContent);
  console.log('story   :', byId['edge-story'].children.map((c) => c.textContent).join(' | '));
  console.log('tiles   :', byId['edge-tiles'].children.map((c) => c.children.map((x) => x.textContent).join(' ~ ')).join('\n          '));
  console.log('life    :', byId['edge-life'].textContent);
  console.log('legend  :', byId['speed-legend'].textContent, '|', byId['legend-min'].textContent, byId['legend-max'].textContent);
  console.log('hud     :', byId['hud-frame-no'].textContent, byId['hud-time'].textContent, '| scalebar', byId['scalebar-label'].textContent, byId['scalebar-rule'].style.width);
  console.log('facts   :', byId['run-facts'].children.map((c) => c.textContent).join(' | '));
  console.log('list    :', byId['edge-list'].children.slice(0, 3).map((c) => c.textContent).join(' || '));
  const isl = D.tracks.find((t) => t.kind === 'island');
  if (isl) { ET.select(isl.id, true); flush(); console.log('island  :', byId['edge-tiles'].children.map((c) => c.children.map((x) => x.textContent).join(' ~ ')).join('\n          ')); }
  byId['edge-copy'].click(); console.log('csv     :', clipboard.last.split('\n').slice(0, 3).join('\n          '));
  byId['all-copy'].click(); console.log('summary :', clipboard.last.split('\n').slice(0, 3).join('\n          '));
}

// story links
const merged = D.tracks.find((t) => t.ended[0] === 'merged');
if (merged) {
  ET.select(merged.id, true); flush();
  check(/Merged into Edge \d+/.test(byId['edge-story'].textContent), 'merge told in the story: ' + byId['edge-story'].textContent);
  ET.select(merged.ended[1], true); flush();
  check(/merged into it/.test(byId['edge-story'].textContent), 'the other side of the merge is told too');
}

// keyboard and playback
docDispatch('keydown', { key: ' ', code: 'Space' });
check(S.playing, 'space starts playback');
const fPlay = S.frame; flush(6);
check(S.frame !== fPlay, 'playback advances frames');
docDispatch('keydown', { key: ' ', code: 'Space' });
check(!S.playing, 'space pauses');
ET.setFrame(10);
docDispatch('keydown', { key: 'ArrowRight' }); check(S.frame === 11, 'right arrow steps forward');
docDispatch('keydown', { key: 'ArrowLeft', shiftKey: true }); check(S.frame === 1, 'shift+left steps ten back');
docDispatch('keydown', { key: 'End' }); check(S.frame === D.T - 1, 'End goes to the last frame');
docDispatch('keydown', { key: 'Home' }); check(S.frame === 0, 'Home goes to the first frame');
docDispatch('keydown', { key: 'ArrowRight', target: Object.assign(new Node('input'), { type: 'number' }) });
check(S.frame === 0, 'arrow keys are left alone while typing in a field');
byId['btn-help'].click(); check(!byId['help'].hidden, 'help opens');
docDispatch('keydown', { key: 'Escape' }); check(byId['help'].hidden, 'Esc closes help first');
ET.select(D.tracks[0].id, true); flush();
const fr = D.frames[S.frame], sg = fr.segs.find((s) => s.track === S.sel);
ET.setProbe(S.frame, sg.start + 3); flush();
docDispatch('keydown', { key: 'Escape' }); check(S.probe === null && S.sel > 0, 'Esc removes the probe, keeps the edge');
docDispatch('keydown', { key: 'Escape' }); check(S.sel === 0, 'Esc again clears the selection');
byId['btn-play'].click(); byId['btn-play'].click(); byId['btn-next'].click(); byId['btn-prev'].click();
byId['frame-slider'].value = '42'; byId['frame-slider'].dispatch('input'); check(S.frame === 42, 'slider scrubs');
flush();
check(ctxStats.bad.length === 0, 'no non-finite numbers reached the canvas (end): ' + ctxStats.bad.slice(0, 3).join(' | '));
check(Object.keys(storage).some((k) => k.indexOf('edgetrack:prefs') === 0), 'preferences saved');

// keys belong to the control that has the focus
const fKeys = S.frame;
docDispatch('keydown', { key: ' ', code: 'Space', target: Object.assign(new Node('input'), { type: 'checkbox' }) });
check(!S.playing, 'space on a checkbox does not start playback');
docDispatch('keydown', { key: 'ArrowRight', target: new Node('select') });
docDispatch('keydown', { key: 'End', target: Object.assign(new Node('input'), { type: 'range' }) });
check(S.frame === fKeys, 'arrow keys and End are left to drop-downs and sliders');
byId['btn-play'].click(); ET.setFrame(5); byId['frame-slider'].value = '7'; byId['frame-slider'].dispatch('input');
check(!S.playing && S.frame === 7, 'scrubbing pauses playback');

// net advance starts at zero in the first frame of an edge
const stepEdge = D.tracks.find((t) => t.kind === 'step');
ET.select(stepEdge.id, true); ET.setFrame(stepEdge.first); flush();
const advTile = byId['edge-tiles'].children.find((c) => /Net advance/.test(c.textContent));
check(advTile && /^0/.test(advTile.children[1].textContent), 'net advance is 0 in the first frame: ' + (advTile && advTile.textContent));

// units: a typed calibration is shown and remembered, but the file's own calibration wins
const fresh = () => JSON.parse(scriptBody('edgetrack-data'));
const named = (name, px) => { const p = fresh(); p.meta.name = name; p.meta.pixel_size = px; p.meta.frame_interval = null; return p; };
ET.load(named('a.tif', null)); flush();
check(/pixels, frames/.test(byId['units-summary'].textContent), 'units button says pixels and frames: ' + byId['units-summary'].textContent);
byId['unit-pixel'].value = '0.5'; byId['unit-pixel'].dispatch('change'); flush();
check(/0\.5 nm\/px/.test(byId['units-summary'].textContent), 'units button shows the calibration: ' + byId['units-summary'].textContent);
ET.load(named('b.tif', null)); flush();
check(S.units.px === null, 'a calibration typed for one movie is not applied to another');
ET.load(named('a.tif', null)); flush();
check(S.units.px === 0.5, 'the typed calibration is remembered for its movie');
ET.load(named('b.tif', null)); ET.load(named('a.tif', 3)); flush();
check(S.units.px === 3, 'the calibration stored in the file wins over a remembered one: ' + S.units.px);

// settings outside the usual slider range are shown as they are
const wide = named('c.tif', null); wide.meta.settings.max_speed = 40; wide.meta.settings.unit = 'um';
ET.load(wide); flush();
check(byId['set-max-speed'].value === '40' && /^40 px/.test(byId['out-max-speed'].textContent), 'out-of-range setting is not clamped: ' + byId['out-max-speed'].textContent);

// a movie in which nothing was found says so
const none = named('d.tif', null); none.tracks = []; none.frames = none.frames.map(() => ({ segs: [], pts: '', nxt: '' }));
ET.load(none); flush();
check(/No edges were found/.test(byId['empty-title'].textContent) && !byId['edge-empty'].hidden, 'empty result explains itself: ' + byId['empty-title'].textContent);
ET.setFrame(3); flush();
ET.load(fresh()); flush();
check(ET.data().tracks.length === D.tracks.length && byId['edge-empty'].hidden && S.sel > 0, 'a normal movie loads again afterwards');
check(ctxStats.bad.length === 0, 'no non-finite numbers reached the canvas (reloads): ' + ctxStats.bad.slice(0, 3).join(' | '));

// ---------------------------------------------------------------- live app flow
const payloadText = scriptBody('edgetrack-data');
let progressCalls = 0; const posted = [];
function fakeFetch(url, opts) {
  opts = opts || {};
  const tokenOk = opts.headers && opts.headers['X-EdgeTrack-Token'] === 'secret';
  let body, status = 200;
  if (!tokenOk) { status = 403; body = { error: 'Missing or wrong token' }; }
  else if (url === '/api/progress') {
    progressCalls++;
    body = progressCalls < 2 ? { busy: false, has_result: false } : progressCalls < 4 ? { busy: true, stage: 'Finding edges', fraction: 0.5 } : { busy: false, has_result: true, save_dir: '/tmp/out' };
  } else if (url === '/api/result') body = JSON.parse(payloadText);
  else if (url.indexOf('/api/ls') === 0) body = { dir: '/data', parent: '/', entries: [{ name: 'sub', path: '/data/sub', type: 'dir', size: '' }, { name: 'm.tif', path: '/data/m.tif', type: 'movie', size: '3.0 MB' }] };
  else { posted.push([url, opts.body]); body = { ok: true, dir: '/tmp/out', files: ['a', 'b'] }; }
  return Promise.resolve({ ok: status === 200, status, json: () => Promise.resolve(body) });
}
const sb2 = makeSandbox({ token: 'secret', start_dir: '/data' }, fakeFetch);
vm.createContext(sb2);
Object.values(byId).forEach((n) => { if (n.listeners) n.listeners = {}; });
byId['welcome'].hidden = true; byId['btn-open'].hidden = true; byId['save-card'].hidden = true; byId['run-actions'].hidden = false;
vm.runInContext(appSource, sb2, { filename: 'app.js' });
const ET2 = sb2.window.EdgeTrack;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  await wait(30);
  check(ET2.data() === null, 'app mode starts without data');
  check(!byId['welcome'].hidden, 'welcome card shown in app mode');
  check(!byId['btn-open'].hidden && !byId['save-card'].hidden, 'open and save controls visible in app mode');
  byId['welcome-open'].click();
  await wait(30);
  check(!byId['open'].hidden && byId['open-list'].children.length === 3, 'file browser lists folders and movies: ' + byId['open-list'].children.length);
  byId['open-list'].children[2].click();
  await wait(1500);
  flush();
  check(posted.some((p) => p[0] === '/api/open' && /m\.tif/.test(p[1])), 'opening a movie posts its path');
  check(ET2.data() && ET2.data().tracks.length > 0, 'result loaded after polling');
  check(byId['veil'].hidden && byId['welcome'].hidden, 'overlays hidden after loading');
  check(byId['save-dir'].value === '/tmp/out', 'save folder suggested');
  byId['set-sensitivity'].value = '1.5'; byId['set-sensitivity'].dispatch('input');
  check(/^×1\.5$/.test(byId['out-sensitivity'].textContent), 'setting read-out follows the slider');
  progressCalls = 2;
  byId['run-form'].dispatch('submit');
  await wait(1200);
  const run = posted.find((p) => p[0] === '/api/analyze');
  check(run && JSON.parse(run[1]).settings.sensitivity === 1.5, 'run again posts the settings');
  byId['save-go'].click();
  await wait(30);
  check(/Saved 2 files/.test(byId['save-note'].textContent), 'save reports what was written: ' + byId['save-note'].textContent);
  flush();
  check(ctxStats.bad.length === 0, 'no non-finite numbers reached the canvas (app mode)');
  console.log(failures ? failures + ' check(s) failed' : 'viewer smoke test passed (' + ctxStats.calls + ' canvas calls)');
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });

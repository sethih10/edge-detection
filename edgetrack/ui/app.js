/* EdgeTrack 2 - behaviour of the page.
 *
 * Plain JavaScript, one file, no libraries.  The same file runs in two places:
 *   live    served by edgetrack/app.py; talks to the server (_work/spec/api.md)
 *   saved   inside a results file opened from disk; read only, everything is in #edgetrack-data
 *
 * Conventions used throughout
 *   frames      numbered as in the file, from 0
 *   positions   px of the full frame, pixel centres on whole numbers
 *   speeds      px per frame, positive = advancing (downhill) or growing
 *   directions  degrees counter-clockwise from right, 90 = up on screen
 * Numbers are turned into nm and seconds only where they are written (section 2).
 *
 * Contents
 *    1 helpers            6 settings rows      11 run, progress, state
 *    2 numbers, units     7 sending, preview   12 dock
 *    3 colours            8 stage              13 inspector
 *    4 state, storage     9 timeline, playing  14 menus, tooltip, dialogs
 *    5 server, frames    10 plots              15 keys, start
 */
(function () {
'use strict';

/* ======================================================================
 * 1  Helpers
 * ====================================================================== */
const doc = document, root = doc.documentElement;
const $ = (id) => doc.getElementById(id);
const $$ = (sel, from) => Array.from((from || doc).querySelectorAll(sel));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const isNum = (v) => typeof v === 'number' && isFinite(v);
const MINUS = '−', NNBSP = ' ', THIN = ' ', DASH = '–', DOT = ' · ';
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* Setters that touch the page only when something changes: playing a movie calls them many times a second. */
function setText(el, s) { if (el && el.textContent !== s) el.textContent = s; }
function setHTML(el, s) { if (el && el._etHTML !== s) { el.innerHTML = s; el._etHTML = s; } }
function setAttr(el, k, v) { if (!el) return; v = String(v); if (el.getAttribute(k) !== v) el.setAttribute(k, v); }
function show(el, on) { if (el && el.hidden === !!on) el.hidden = !on; }
function toggle(el, cls, on) { if (el && el.classList.contains(cls) !== !!on) el.classList.toggle(cls, !!on); }
function setVar(el, k, v) { v = String(v); if (el && el.style.getPropertyValue(k) !== v) el.style.setProperty(k, v); }
function fromTemplate(id) { return $(id).content.firstElementChild.cloneNode(true); }

/* One call per animation frame, whatever the number of requests. */
function perFrame(fn) {
  let due = false;
  return function () {
    if (due) return;
    due = true;
    requestAnimationFrame(function () { due = false; fn(); });
  };
}
function later(fn, ms) {
  let t = 0;
  const call = function () { clearTimeout(t); t = setTimeout(fn, ms); };
  call.cancel = function () { clearTimeout(t); };
  return call;
}

function bytesOf(b64) {
  const s = atob(b64), n = s.length, out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = s.charCodeAt(i);
  return out;
}
const f32 = (b64) => new Float32Array(bytesOf(b64).buffer);
const i16 = (b64) => new Int16Array(bytesOf(b64).buffer);

/* First index whose value is >= v in a rising list. */
function lowerBound(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; }
  return lo;
}
function indexOfFrame(list, f) { const k = lowerBound(list, f); return list[k] === f ? k : -1; }
function percentile(values, p) {
  const a = values.filter(isNum).sort((x, y) => x - y);
  if (!a.length) return 0;
  const x = (a.length - 1) * p / 100, i = Math.floor(x);
  return a[i] + (a[Math.min(i + 1, a.length - 1)] - a[i]) * (x - i);
}
const median = (v) => percentile(v, 50);

/* ======================================================================
 * 2  Numbers and units
 * ====================================================================== */
function fmt(v, digits) {
  if (!isNum(v)) return DASH;
  let s = Math.abs(v).toFixed(digits || 0);
  const neg = v < 0 && Number(s) !== 0;
  if (Math.abs(v) >= 999.5) { const p = s.split('.'); p[0] = p[0].replace(/\B(?=(\d{3})+$)/g, THIN); s = p.join('.'); }
  return (neg ? MINUS : '') + s;
}
/* Shortest writing of a number as it was typed or recommended: 1.5, 12, 0.125 */
function plain(v, least) {
  if (!isNum(v)) return '';
  let s = String(Number(v.toPrecision(6)));
  if (least && s.indexOf('e') < 0) { const d = (s.split('.')[1] || '').length; if (d < least) s = v.toFixed(least); }
  return s.replace('-', MINUS);
}
/* Decimals that show two significant figures of an error. */
function digitsFor(se, cap) {
  if (!isNum(se) || se <= 0) return cap === undefined ? 4 : Math.min(4, cap);
  const d = 1 - Math.floor(Math.log10(se) + 1e-9);
  return clamp(d, 0, cap === undefined ? 6 : cap);
}
function sig(v, n) { return isNum(v) && v !== 0 ? fmt(v, clamp((n || 2) - 1 - Math.floor(Math.log10(Math.abs(v)) + 1e-9), 0, 8)) : '0'; }
const percent = (share, digits) => fmt(100 * share, digits || 0) + NNBSP + '%';
const plural = (n, one, many) => fmt(n) + ' ' + (n === 1 ? one : many || one + 's');
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const tenTo = (e) => '10' + String(e).split('').map((c) => SUP[c]).join('');
const unitSpan = (s) => '<span class="unit">' + s + '</span>';

function duration(s) {
  if (!isNum(s)) return '';
  if (s < 9.95) return (s < 0.095 ? s.toFixed(2) : s < 1 ? s.toFixed(2) : s.toFixed(1)) + ' s';
  if (s < 59.5) return Math.round(s) + ' s';
  const m = Math.floor(Math.round(s) / 60), r = Math.round(s) % 60;
  return m + ' min' + (r ? ' ' + r + ' s' : '');
}
/* A rough time says no more than it knows. */
function roughly(s) {
  if (s < 10) return Math.max(1, Math.round(s)) + ' s';
  if (s < 55) return Math.round(s / 5) * 5 + ' s';
  return duration(Math.round(s / 10) * 10);
}
function nice125(v) {
  if (!(v > 0)) return 1;
  const e = Math.pow(10, Math.floor(Math.log10(v) + 1e-9)), m = v / e;
  return (m <= 1.0001 ? 1 : m <= 2.0001 ? 2 : m <= 5.0001 ? 5 : 10) * e;
}

/* What is known about the size of a pixel and the time of a frame. */
function units() {
  const u = S.used || {}, s = S.settings || {};
  const ps = u.pixel_size || s.pixel_size || null, dt = u.frame_interval || s.frame_interval || null;
  const um = (u.unit || s.unit) === 'um';
  return { nm: isNum(ps) && ps > 0 ? ps * (um ? 1000 : 1) : null, dt: isNum(Number(dt)) && Number(dt) > 0 ? Number(dt) : null, ps: ps, name: um ? 'µm' : 'nm' };
}
/* Speed: factor from px per frame, unit in text, unit on axes, most decimals. */
function speedUnit() {
  const u = units();
  if (u.nm && u.dt) return { f: u.nm / u.dt, text: 'nm/s', axis: 'nm/s', cap: 6 };
  if (u.nm) return { f: u.nm, text: 'nm per frame', axis: 'nm/frame', cap: 5 };
  if (u.dt) return { f: 1 / u.dt, text: 'px/s', axis: 'px/s', cap: 6 };
  return { f: 1, text: 'px per frame', axis: 'px/frame', cap: 4 };
}
/* Length: nm, or um from 1000 nm on (decided by the largest value that will stand beside it). */
function lengthUnit(largestPx) {
  const u = units();
  if (!u.nm) return { f: 1, text: 'px', digits: 0 };
  const big = (largestPx || 0) * u.nm >= 1000;
  const f = big ? u.nm / 1000 : u.nm;
  return { f: f, text: big ? 'µm' : 'nm', digits: clamp(2 - Math.floor(Math.log10(Math.max(1e-9, (largestPx || 1) * f))), 0, 3) };
}
/* Time axis: frame numbers, or s, min, h. */
function timeUnit() {
  const u = units();
  if (!u.dt) return { f: 1, title: 'Frame' };
  const span = u.dt * ((S.movie && S.movie.n_frames) || 1);
  return span > 3 * 3600 ? { f: u.dt / 3600, title: 'Time (h)' } : span > 600 ? { f: u.dt / 60, title: 'Time (min)' } : { f: u.dt, title: 'Time (s)' };
}
const DIRS = ['to the right', 'to the upper right', 'up', 'to the upper left', 'to the left', 'to the lower left', 'down', 'to the lower right'];
const dirWords = (deg) => DIRS[((Math.round(deg / 45) % 8) + 8) % 8];

/* The error of a speed decides the decimals of both. */
function speedPair(v, se) {
  const u = speedUnit(), d = digitsFor(isNum(se) ? se * u.f : Math.abs(v * u.f) / 10, u.cap);
  return { v: fmt(v * u.f, d), se: smallError(se * u.f, d), unit: u.text, d: d };
}
function smallError(se, d) {
  if (!isNum(se)) return DASH;
  const s = fmt(se, d);
  return Number(s.replace(MINUS, '-')) === 0 && se > 0 ? '<' + (Math.pow(10, -d)).toFixed(d) : s;
}

/* ======================================================================
 * 3  Colours
 * ====================================================================== */
const T = {};                                    // custom properties, read once per theme
const tok = (name) => T[name] || (T[name] = getComputedStyle(root).getPropertyValue('--' + name).trim());
const tokNum = (name) => parseFloat(tok(name));
function forgetColours() { for (const k in T) delete T[k]; ramp = null; }
const FONT = (size, weight) => (weight ? weight + ' ' : '') + (size || 12) + 'px "EdgeTrack Sans", "Source Sans 3", sans-serif';

function hexRGB(h) { h = h.replace('#', ''); return [0, 2, 4].map((i) => parseInt(h.substr(i, 2), 16)); }
function toLab(c) {
  const l = c.map((v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
  const X = (0.4124564 * l[0] + 0.3575761 * l[1] + 0.1804375 * l[2]) / 0.95047, Y = 0.2126729 * l[0] + 0.7151522 * l[1] + 0.072175 * l[2],
    Z = (0.0193339 * l[0] + 0.119192 * l[1] + 0.9503041 * l[2]) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  return [116 * f(Y) - 16, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z))];
}
function fromLab(c) {
  const fy = (c[0] + 16) / 116, fx = c[1] / 500 + fy, fz = fy - c[2] / 200;
  const g = (t) => (t * t * t > 0.008856 ? t * t * t : (t - 16 / 116) / 7.787);
  const X = 0.95047 * g(fx), Y = g(fy), Z = 1.08883 * g(fz);
  const l = [3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z];
  return l.map((v) => { v = clamp(v, 0, 1); return Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055)); });
}
const LEVELS = 48;                               // colours of the speed scale
let ramp = null;
/* Colour of a signed speed, u = v / vmax from -1 (fastest retreat) to +1 (fastest advance). */
function polarIndex(u) { return Math.round((clamp(u, -1, 1) + 1) / 2 * LEVELS); }
function polarAt(i) {
  if (!ramp) {
    const stops = [];
    for (let k = 1; k <= 9; k++) stops.push(toLab(hexRGB(tok('polar-' + k))));
    ramp = [];
    for (let k = 0; k <= LEVELS; k++) {
      const x = k / LEVELS * 8, a = Math.min(7, Math.floor(x)), f = x - a;
      ramp.push('rgb(' + fromLab(stops[a].map((v, j) => v * (1 - f) + stops[a + 1][j] * f)).join(',') + ')');
    }
  }
  return ramp[i];
}
const polar = (u) => polarAt(polarIndex(u));
const DARK = '#121212';

/* ======================================================================
 * 4  State and what is remembered
 * ====================================================================== */
const S = {
  readonly: false, token: '', version: '', movie: null, look: null,
  settings: {}, used: {}, changed: [], usedFrames: 0, preparedId: '', shift: null, estimate: null,
  result: null,                                  // facts about the last run (state.result)
  job: null, saveDir: '', recent: [], offline: false,
  P: null,                                       // the payload
  frame: 0, view: 'prepared', stage: 'preprocess', tab: '', sel: 0, hover: 0,
  zoom: null,                                    // null = fitted, else { k, cx, cy }: scale and image point in the middle
  overlay: 'found',                              // 'found' = edges of this frame, live; 'result' = what the run measured
  colour: 'speed', showUnmeasured: true, dim: false,
  drawing: false, line: null, kymo: null, kymoBusy: false,
  playing: false, dismissed: {}, names: {}, sort: { col: 'id', dir: 1 },
  ratio: [0, 0],
};

const PREFS = 'edgetrack2.prefs', VIEW = 'edgetrack2.view';
function stored(where, key) { try { return JSON.parse(where.getItem(key) || 'null') || {}; } catch (e) { return {}; } }
const prefs = stored(window.localStorage, PREFS);
prefs.folds = prefs.folds || {};
function savePrefs() { try { localStorage.setItem(PREFS, JSON.stringify(prefs)); } catch (e) { /* storage may be off */ } }
const movieKey = () => (S.movie ? S.movie.name + '|' + S.movie.n_frames : '');
const saveView = later(function () {
  if (!S.movie) return;
  try {
    sessionStorage.setItem(VIEW, JSON.stringify({ movie: movieKey(), id: S.movie.id, frame: S.frame, view: S.view, stage: S.stage, tab: S.tab, sel: S.sel,
      zoom: S.zoom, line: S.line, names: S.names, sort: S.sort, ratio: S.ratio, overlay: S.overlay, dismissed: S.dismissed }));
  } catch (e) { /* storage may be off */ }
}, 200);

const kindNow = () => (S.used && S.used.kind) || (S.look && (S.look.for_kind || S.look.kind)) || (S.P && S.P.kind) || '';
const isDomains = () => kindNow() === 'domains';
const resultHere = () => S.P && S.stage === 'analysis';
const upToDate = () => !!(S.result && S.result.up_to_date);
/* Which overlay is on the image: none in Preprocessing, live edges before a run or while settings are tried. */
function overlayMode() {
  if (S.stage !== 'analysis' || !S.movie) return 'none';
  if (S.compare) return 'found';
  return S.P && S.overlay === 'result' ? 'result' : S.readonly ? 'none' : 'found';
}

/* ======================================================================
 * 5  The server, and the frames of the movie
 * ====================================================================== */
class CallError extends Error { constructor(text, body, status) { super(text); this.body = body || {}; this.status = status || 0; } }

function headers(extra) { return Object.assign({ 'X-EdgeTrack-Token': S.token }, extra || {}); }
async function call(path, body, options) {
  let r;
  try {
    r = await fetch('/api/' + path, Object.assign(body === undefined ? { headers: headers() }
      : { method: 'POST', headers: headers({ 'Content-Type': 'application/json' }), body: JSON.stringify(body) }, options || {}));
  } catch (e) {
    if (e && e.name === 'AbortError') throw e;
    lost();
    throw new CallError('EdgeTrack is not answering.', null, -1);
  }
  found();
  let data = null;
  try { data = await r.json(); } catch (e) { /* not JSON: the status decides */ }
  if (!r.ok) throw new CallError((data && data.error) || 'EdgeTrack answered with a fault (' + r.status + ').', data, r.status);
  return data;
}
function lost() {
  if (S.offline) return;
  S.offline = true;
  pausePlay();
  jobLine({ mark: 'error', text: 'EdgeTrack is not answering. Start it again in its window; this page reconnects by itself.' });
  poll(2000);
}
function found() {
  if (!S.offline) return;
  S.offline = false;
  jobLine({ text: 'Connected again.' });
  refreshState();
}

/* Pictures are kept decoded, newest use last; the oldest go when the budget is spent. */
const Frames = {
  cache: new Map(), waiting: [], active: 0, BUDGET: 96e6, PARALLEL: 4, last: null,
  room() { return S.movie ? clamp(Math.floor(this.BUDGET / (S.movie.width * S.movie.height * 4)), 8, 240) : 8; },
  key(i, view) { return (view === 'original' ? 'o' + S.movie.id : 'p' + S.movie.id + '-' + S.preparedId) + '|' + i; },
  clear() {
    this.waiting = [];
    this.cache.forEach((e) => this.drop(e));
    this.cache.clear(); this.last = null;
  },
  drop(e) { e.dead = true; if (e.abort) e.abort.abort(); if (e.url) { URL.revokeObjectURL(e.url); e.url = null; } e.img = null; },
  /* the entry if the picture is ready, else null (and it is fetched) */
  get(i, view, urgent) {
    if (!S.movie) return null;
    const key = this.key(i, view);
    let e = this.cache.get(key);
    if (e) {
      this.cache.delete(key); this.cache.set(key, e);
      if (e.state === 'ready') return e;
      if (urgent && e.state === 'waiting') { this.waiting = this.waiting.filter((x) => x !== e); this.waiting.unshift(e); }
      this.pump();
      return null;
    }
    e = { key: key, i: i, view: view, state: 'waiting', img: null, url: null, dead: false, abort: null };
    this.cache.set(key, e);
    if (urgent) this.waiting.unshift(e); else this.waiting.push(e);
    while (this.cache.size > this.room()) {
      const first = this.cache.entries().next().value;
      if (first[1] === e) break;
      this.cache.delete(first[0]); this.drop(first[1]);
    }
    this.pump();
    return null;
  },
  pump() {
    this.waiting = this.waiting.filter((e) => !e.dead);
    while (this.active < this.PARALLEL && this.waiting.length) this.load(this.waiting.shift());
  },
  async load(e) {
    this.active++;
    e.state = 'loading';
    try {
      let src;
      if (S.readonly) src = savedPicture(e.i);
      else {
        e.abort = typeof AbortController === 'function' ? new AbortController() : null;
        const v = e.view === 'original' ? S.movie.id : S.movie.id + '-' + S.preparedId;
        const r = await fetch('/api/frame?i=' + e.i + '&view=' + e.view + '&v=' + encodeURIComponent(v), { headers: headers(), signal: e.abort ? e.abort.signal : undefined });
        if (!r.ok) throw new Error('frame ' + r.status);
        const blob = await r.blob();
        if (e.dead) return;
        src = e.url = URL.createObjectURL(blob);
      }
      if (!src) throw new Error('no picture');
      const img = new Image();
      await new Promise((ok, bad) => { img.onload = ok; img.onerror = () => bad(new Error('picture')); img.src = src; });
      if (e.dead) return;
      e.img = img; e.state = 'ready';
      if (e.i === S.frame) drawStage();
      if (S.playing && playTimer.waiting) playOn();
    } catch (err) {
      e.state = 'failed';
      if (this.cache.get(e.key) === e) this.cache.delete(e.key);
      if (!e.dead && e.i === S.frame && err && err.name !== 'AbortError' && !S.offline && !S.readonly) retryFrame();
      if (S.playing && playTimer.waiting && !e.dead) setTimeout(playOn, 300);
    } finally {
      this.active--;
      this.pump();
    }
  },
  /* fetch ahead: the next frames while playing, the neighbours while standing */
  ahead() {
    if (!S.movie || S.readonly && !S.P.images) return;
    const list = playList(), k = lowerBound(list, S.frame), n = S.playing ? Math.min(10, this.room() - 2) : 2;
    this.waiting = this.waiting.filter((e) => { const keep = e.i === S.frame; if (!keep) { this.cache.delete(e.key); e.dead = true; } return keep; });
    for (let j = 1; j <= n; j++) {
      if (S.playing) this.get(list[(k + j) % list.length], S.view);
      else { if (S.frame + j < S.movie.n_frames) this.get(S.frame + j, S.view); if (S.frame - j >= 0) this.get(S.frame - j, S.view); }
    }
  },
};
const retryFrame = later(function () { drawStage(); }, 1500);
function savedPicture(i) {
  const im = S.P.images;
  if (!im) return null;
  const k = indexOfFrame(im.frames, i);
  return k < 0 ? null : 'data:' + im.type + ';base64,' + im.data[k];
}

/* ======================================================================
 * 6  The setting rows
 * ====================================================================== */
const UNIT_NAMES = ['pixel_size', 'unit', 'frame_interval', 'image_width'];
/* settings that change what is found in one frame */
const DETECT = ['level', 'background', 'temporal_sigma', 'threshold', 'vote', 'min_area', 'domain', 'polarity', 'sensitivity', 'min_length', 'sigma', 'gap', 'bands', 'crop', 'crop_box'];
/* a changed row says how the count moved, or how the noise moved */
const COUNTED = ['threshold', 'vote', 'min_area', 'domain', 'polarity', 'sensitivity', 'min_length', 'sigma', 'gap', 'bands', 'background', 'level'];
const NOISE = ['temporal_sigma'];
const REASONED = ['hold_still', 'scan_sign', 'lag', 'max_speed'];           // a changed row repeats the reason
const ALWAYS_WHY = ['lag', 'max_speed', 'vote'];                             // an untouched row says it too
const WHOLE = ['first', 'last', 'step', 'vote', 'lag', 'min_lifetime', 'threshold'];
const DIGITS = { sensitivity: 2, sigma: 1 };
const NUDGE = { first: 1, last: 1, step: 1, temporal_sigma: 1, threshold: 1, vote: 2, min_area: 1, sensitivity: 0.05, min_length: 1, sigma: 0.1, gap: 1, max_speed: 0.1, lag: 1, min_lifetime: 1, line_width: 1, step_height: 0.001 };
const LEAST = { first: 0, last: 0, step: 1, temporal_sigma: 1, vote: 1, min_area: 0, threshold: 0, min_length: 0, gap: 0, lag: 1, min_lifetime: 1, line_width: 1 };

const R = {};                                    // setting name -> the parts of its row
function findRows() {
  $$('.row[data-setting]').forEach(function (el) {
    const name = el.dataset.setting;
    if (!name) return;
    const r = R[name] = {
      name: name, el: el, label: el.querySelector('.row__label'), hint: el.querySelector('.row__hint'), reset: el.querySelector('.row__reset'),
      fields: $$('.field__input', el), range: el.querySelector('.slider__input'), slider: el.querySelector('.slider'),
      radios: name === 'image_width' ? [] : $$('.seg__input', el), toggle: el.querySelector('.switch__input'), select: el.querySelector('select'),
      section: el.closest('.section'), more: el.closest('.more'), error: '',
    };
    r.field = r.fields[0] || null;
    r.fields.forEach((f) => f.setAttribute('aria-describedby', r.hint.id));
    wireRow(r);
  });
  R.kind = { name: 'kind', el: $('set-kind'), radios: $$('input', $('set-kind')), section: $('sec-kind') };
  R.kind.radios.forEach((x) => x.addEventListener('change', () => { if (x.checked) change('kind', x.value); }));
  R.unit = { name: 'unit', el: $('set-unit'), radios: $$('input', $('set-unit')) };
  R.unit.radios.forEach((x) => x.addEventListener('change', function () {
    if (!x.checked) return;
    /* pixel_size is in `unit` per px: keep the physical size when the unit changes */
    const was = S.used.unit || S.settings.unit || 'nm', ps = unitValue('pixel_size');
    change('unit', x.value);
    if (ps && was !== x.value) change('pixel_size', ps * (was === 'um' ? 1000 : 1) / (x.value === 'um' ? 1000 : 1));
  }));
}

const recommendation = (name) => (S.look && S.look.recommended && S.look.recommended[name]) || null;
function labelOf(name) {
  if (name === 'kind') return 'Image type';
  if (name === 'crop_box') return 'Area to use';
  return R[name] && R[name].label ? R[name].label.textContent.replace(/ ±$/, '') : name;
}
function same(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((v, i) => same(v, b[i]));
  if (isNum(a) && isNum(b)) return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a));
  if (typeof a === 'string' || typeof b === 'string') return a !== null && b !== null && String(a) === String(b);
  return (a === null || a === undefined) && (b === null || b === undefined);
}
function skipText(v) {                           // 320, 321, 322, 330 -> 320-322, 330
  if (typeof v === 'string') return v;
  const out = [], a = (v || []).slice().sort((x, y) => x - y);
  for (let i = 0; i < a.length;) {
    let j = i;
    while (j + 1 < a.length && a[j + 1] === a[j] + 1) j++;
    out.push(j > i ? a[i] + (j > i + 1 ? DASH : ', ') + a[j] : String(a[i]));
    i = j + 1;
  }
  return out.join(', ');
}
/* A value the way its control writes it. */
function written(name, v) {
  if (v === null || v === undefined) return '';
  if (name === 'skip') return skipText(v);
  return typeof v === 'number' ? plain(v, DIGITS[name]) : String(v);
}
/* A value in a sentence. */
function spoken(name, v) {
  const r = R[name];
  if (name === 'skip') return skipText(v) || 'none';
  if (name === 'between' || name === 'crop_box') return Array.isArray(v) ? v.map((x) => fmt(x)).join(name === 'between' ? DASH : ', ') : 'none';
  if (v === true) return 'On';
  if (v === false) return 'Off';
  if (r && r.radios && r.radios.length) { const x = r.radios.find((q) => q.value === String(v)); if (x) return x.parentNode.textContent.trim(); }
  if (r && r.select) { const o = Array.from(r.select.options).find((q) => q.value === String(v)); if (o) return o.textContent; }
  if ((name === 'temporal_sigma' || name === 'vote') && v === 1) return '1 frame (off)';
  const u = r && r.el.querySelector('.field__unit');
  return written(name, v) + (u ? ' ' + u.textContent : '');
}
const lowerFirst = (s) => (/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);

function rowState(name) {
  if (UNIT_NAMES.indexOf(name) >= 0) return 'unset';
  if (S.changed.indexOf(name) >= 0) return 'changed';
  return recommendation(name) ? 'auto' : 'unset';
}
function rowShown(name) {
  const kinds = R[name].el.dataset.kind;
  if (kinds && kinds.split(' ').indexOf(kindNow()) < 0) return false;
  if (UNIT_NAMES.indexOf(name) >= 0) return true;
  if (name === 'crop_box') return S.used.crop === 'box';
  if (!S.look || !S.look.recommended) return true;
  return !!recommendation(name) || (name === 'crop' && 'crop' in S.settings);
}

function renderSettings() {
  for (const name in R) if (R[name].label) renderRow(R[name]);
  renderChoices();
  renderSections();
  renderUnits();
}
function renderRow(r) {
  const name = r.name, v = S.used[name], rec = recommendation(name), state = rowState(name);
  show(r.el, rowShown(name));
  setAttr(r.el, 'data-state', state);
  toggle(r.el, 'is-comparing', S.compare === name);
  if (name === 'crop_box') {
    r.fields.forEach((f, i) => put(f, Array.isArray(v) ? String(Math.round(v[i])) : ''));
  } else if (name === 'between') {
    const b = v || (rec && rec.value) || [];
    r.fields.forEach((f, i) => put(f, isNum(b[i]) ? String(b[i]) : ''));
  } else if (name === 'image_width') {
    const ps = unitValue('pixel_size');
    put(r.field, isNum(ps) && S.movie ? plain(Number((ps * S.movie.width).toPrecision(6))) : '');
  } else if (UNIT_NAMES.indexOf(name) >= 0 && r.field) {
    const q = unitValue(name);
    put(r.field, isNum(q) ? plain(Number(q.toPrecision(name === 'pixel_size' ? 4 : 6))) : '');
  } else if (r.field) put(r.field, written(name, v));
  if (r.radios.length) {
    r.radios.forEach(function (x) {
      x.checked = x.value === String(v);
      toggle(x.parentNode, 'is-recommended', !!rec && String(rec.value) === x.value);
    });
  }
  if (r.toggle) {
    r.toggle.checked = !!v;
    const box = r.toggle.parentNode;
    toggle(box, 'is-recommended-on', !!rec && rec.value === true); toggle(box, 'is-recommended-off', !!rec && rec.value === false);
  }
  if (r.select && v !== undefined && v !== null) r.select.value = String(v);
  if (r.range) {
    const lo = +r.range.min, hi = +r.range.max, at = (q) => clamp((q - lo) / (hi - lo), 0, 1);
    if (isNum(v)) { if (+r.range.value !== v) r.range.value = v; setVar(r.slider, '--value', at(v).toFixed(4)); }
    if (rec && isNum(rec.value)) setVar(r.slider, '--rec', at(rec.value).toFixed(4));
  }
  toggle(r.field && r.field.parentNode, 'is-invalid', !!r.error);
  if (r.field) { if (r.error) r.field.setAttribute('aria-invalid', 'true'); else r.field.removeAttribute('aria-invalid'); }
  setHTML(r.hint, rowHint(r, state, rec));
}
/* Size and time in force: `used` may lack them (the server keeps units in `settings`). */
function unitValue(name) {
  const u = S.used || {}, s = S.settings || {}, v = isNum(u[name]) ? u[name] : s[name];
  return isNum(Number(v)) && v !== null && v !== '' && Number(v) > 0 ? Number(v) : null;
}
function put(field, text) { if (doc.activeElement !== field || !field._typing) { if (field.value !== text) field.value = text; } }

function rowHint(r, state, rec) {
  const name = r.name;
  if (r.error) return esc(r.error);
  if (name === 'crop_box') return S.readonly ? '' : Array.isArray(S.used.crop_box) ? 'Drag the box, or its sides, on the image.' : 'Drag on the image to draw the box.';
  if (state === 'auto') return rec && rec.why && ALWAYS_WHY.indexOf(name) >= 0 ? esc(whyOf(name, rec)) : '';
  if (state !== 'changed' || !rec) return '';
  let s = 'Recommended ' + esc(spoken(name, rec.value));
  if (S.readonly) return s;
  if (COUNTED.indexOf(name) >= 0 && name === lastCounted()) {
    const p = previewNow();
    if (!p) s += DOT + 'counting…';
    else if (!p.error && isNum(p.count)) {
      const many = S.changed.filter((n) => DETECT.indexOf(n) >= 0).length > 1;
      s += DOT + 'now finds ' + fmt(p.count) + ' ' + noun(p.count, p.noun) + ' in this frame (' + (many ? fmt(p.count_recommended) + ' with every setting as recommended' : 'was ' + fmt(p.count_recommended)) + ')';
    }
  } else if (NOISE.indexOf(name) >= 0) {
    const p = previewNow();
    if (!p) s += DOT + 'measuring…';
    else if (isNum(p.noise)) s += DOT + 'noise now ' + fmt(p.noise, 1) + ' grey levels (was ' + fmt(p.noise_recommended, 1) + ')';
  } else if (REASONED.indexOf(name) >= 0 && rec.why) s += ': ' + esc(lowerFirst(whyOf(name, rec)));
  return s;
}
/* The reason for a recommendation, in one sentence that arrives at its number. */
function whyOf(name, rec) {
  if (name === 'max_speed' && isNum(rec.value)) {
    const near = ((S.look && S.look.facts) || []).find((f) => f.key === 'neighbour_distance'), d = near && Number(near.value);
    /* the search was cut to a third of the gap to the next edge: say that, with the gap, not the 99 % move it replaced */
    if (isNum(d) && d > 0 && Math.abs(rec.value - Math.max(0.5, d / 3)) <= 0.13) return 'A third of the closest gap between neighbouring edges (' + fmt(d, 1) + ' px), so that a neighbour is not taken for the edge.';
  }
  return String(rec.why || '').replace(/(^|[\s(])-(?=\d)/g, '$1' + MINUS);
}
function lastCounted() {
  const c = S.changed.filter((n) => COUNTED.indexOf(n) >= 0);
  return c.indexOf(S.touched) >= 0 ? S.touched : c[c.length - 1];
}
const noun = (n, word) => { word = word || (isDomains() ? 'outlines' : 'edges'); return n === 1 ? word.replace(/s$/, '') : word; };

function renderChoices() {
  const kind = kindNow(), best = S.look && S.look.kind;
  R.kind.radios.forEach(function (x) {
    x.checked = x.value === kind;
    toggle(x.parentNode, 'is-chosen', x.checked); toggle(x.parentNode, 'is-recommended', x.value === best);
  });
  const unit = S.used.unit || (S.settings && S.settings.unit) || 'nm';
  R.unit.radios.forEach((x) => { x.checked = x.value === unit; });
  setText(R.pixel_size.el.querySelector('.field__unit'), unit === 'um' ? 'µm' : 'nm');
}

const SECTION_ROWS = {};                         // section key -> setting names in it
function rowsOf(sec) {
  return SECTION_ROWS[sec] || (SECTION_ROWS[sec] = Object.keys(R).filter((n) => R[n].section && R[n].section.dataset.section === sec && UNIT_NAMES.indexOf(n) < 0));
}
function renderSections() {
  $$('.section[data-section]').forEach(function (el) {
    const key = el.dataset.section, reset = $('sec-' + key + '-reset');
    if (reset) show(reset, !S.readonly && rowsOf(key).some((n) => S.changed.indexOf(n) >= 0));
    setHTML($('sec-' + key + '-summary'), sectionSummary(key));
  });
  const inside = Object.keys(R).filter((n) => R[n].more && !R[n].el.hidden), ch = inside.filter((n) => S.changed.indexOf(n) >= 0).length;
  const open = $('more-find-toggle').getAttribute('aria-expanded') === 'true';
  setHTML($('more-find-count'), open ? '' : inside.length + ' hidden' + (ch ? DOT + '<b>' + ch + ' changed</b>' : ''));
}
function sectionSummary(key) {
  const u = S.used;
  if (!S.movie) return '';
  switch (key) {
    case 'kind': return esc(spokenKind(kindNow()));
    case 'frames': return isNum(u.first) ? u.first + DASH + u.last + leftOut() : '';
    case 'area': return u.crop === 'box' && Array.isArray(u.crop_box) ? fmt(u.crop_box[2]) + ' × ' + fmt(u.crop_box[3]) + ' px at ' + fmt(u.crop_box[0]) + ', ' + fmt(u.crop_box[1]) : u.crop === 'box' ? 'A box, not drawn yet' : 'Whole image';
    case 'size': { const q = units(); return q.nm || q.dt ? unitsText() : 'px, frames until filled in'; }
    case 'clean': return esc(cleaning().join(DOT) || 'nothing');
    case 'still': return u.hold_still === 'automatic' ? 'Automatic' : 'Off';
    case 'find': { const p = previewNow(); return p && isNum(p.count) ? fmt(p.count) + ' ' + noun(p.count, p.noun) : ''; }
    case 'follow': return isNum(u.lag) ? '±' + u.lag + ' frames' + DOT + 'at least ' + u.min_lifetime + ' frames' : '';
    case 'selected': return S.sel ? (isDomains() ? 'Domain ' : 'Step ') + S.sel : '';
    default: return '';
  }
}
const spokenKind = (k) => ({ height: 'Height', lines: 'Deflection or amplitude', domains: 'Black and white' }[k] || '');
function skipped() {
  const u = S.used, list = typeof u.skip === 'string' ? parseSkip(u.skip) || [] : u.skip || [];
  return list.filter((f) => f >= u.first && f <= u.last);
}
const leftOut = () => { const n = skipped().length; return n ? ', ' + n + ' left out' : ''; };
function cleaning() {
  const u = S.used, k = kindNow(), out = [];
  if (k === 'height' && u.level && u.level !== 'off') out.push({ tilt: 'tilt taken out', lines: 'scan lines levelled', auto: 'levelled' }[u.level] || 'levelled');
  if (k === 'lines' && u.background) out.push('background evened out');
  if (k !== 'domains' && u.temporal_sigma > 1) out.push('averaged over ' + plain(u.temporal_sigma) + ' frames');
  if (k === 'domains' && u.vote > 1) out.push('flicker over ' + u.vote + ' frames');
  return out;
}
function unitsText() {
  const q = units(), out = [];
  out.push(q.nm ? plain(Number((+q.ps).toPrecision(3))) + ' ' + q.name + '/px' : 'px');
  out.push(q.dt ? plain(q.dt) + ' s/frame' : 'frames');
  return out.join(', ');
}
function renderUnits() {
  setText($('movie-units'), unitsText());
  const u = S.used, bits = [];
  if (isNum(u.first)) {
    bits.push('Frames ' + u.first + DASH + u.last + (u.step > 1 ? ', every ' + u.step + (u.step === 2 ? 'nd' : u.step === 3 ? 'rd' : 'th') : '') + leftOut());
    if (u.crop === 'box' && Array.isArray(u.crop_box)) bits.push('area ' + fmt(u.crop_box[2]) + ' × ' + fmt(u.crop_box[3]) + ' px');
    cleaning().forEach((s) => bits.push(s));
    if (u.hold_still === 'automatic') bits.push('held still');
    bits.push(unitsText());
  }
  setText($('recipe'), bits.join(DOT) || 'Preprocessing settings');
}

/* ---- reading what was typed -------------------------------------------- */
function numberIn(text) {
  let s = String(text).trim().replace(/−/g, '-').replace(/[  ]/g, '').replace(/(\d),(\d)/g, '$1.$2');
  const m = /^([-+]?[\d.]+(?:e[-+]?\d+)?)\s*(?:\/\s*([\d.]+))?\s*(.*)$/i.exec(s);
  if (!m || !isFinite(+m[1]) || (m[2] !== undefined && !(+m[2] > 0))) return null;
  return { v: m[2] ? +m[1] / +m[2] : +m[1], unit: m[3].trim().toLowerCase() };
}
function parseSkip(text) {
  const out = [];
  for (const part of String(text).split(/[,;\s]+(?![-–])/).filter(Boolean)) {
    const m = /^(\d+)(?:\s*[-–]\s*(\d+))?$/.exec(part.trim());
    if (!m) return null;
    const a = +m[1], b = m[2] === undefined ? a : +m[2];
    if (b < a || b - a > 1e5) return null;
    for (let f = a; f <= b; f++) out.push(f);
  }
  return Array.from(new Set(out)).sort((x, y) => x - y);
}
class Unusable extends Error {}
/* Text of a field -> value to send; throws Unusable with the sentence for the row. */
function readField(name, text) {
  const n = S.movie ? S.movie.n_frames : 1, u = S.used;
  if (name === 'skip') {
    const list = parseSkip(text.replace(/\s*[-–]\s*/g, '-'));
    if (!list) throw new Unusable('Frame numbers and ranges, for example 212, 388' + DASH + '390');
    if (list.some((f) => f >= n)) throw new Unusable('A whole number from 0 to ' + (n - 1));
    return list;
  }
  const q = numberIn(text);
  if (!q) throw new Unusable(name === 'frame_interval' ? 'A number of seconds, for example 0.125 or 1/8' : 'A number is needed here');
  let v = q.v;
  if (name === 'pixel_size' || name === 'image_width') {
    const here = (u.unit || S.settings.unit) === 'um' ? 1000 : 1, given = { nm: 1, um: 1000, 'µm': 1000, 'μm': 1000, mm: 1e6, a: 0.1, 'å': 0.1 }[q.unit];
    if (given) v = v * given / here;
    if (!(v > 0)) throw new Unusable('A number above 0');
    return name === 'image_width' ? v / S.movie.width : v;
  }
  if (name === 'frame_interval') {
    v *= { ms: 0.001, min: 60, h: 3600 }[q.unit] || 1;
    if (!(v > 0)) throw new Unusable('A number above 0');
    return v;
  }
  if (name === 'first' || name === 'last') {
    if (v !== Math.round(v) || v < 0 || v > n - 1) throw new Unusable('A whole number from 0 to ' + (n - 1));
    if (name === 'first' && v >= u.last) throw new Unusable('First frame must come before last frame (' + u.last + ')');
    if (name === 'last' && v <= u.first) throw new Unusable('Last frame must come after first frame (' + u.first + ')');
    return v;
  }
  if (WHOLE.indexOf(name) >= 0 && v !== Math.round(v)) throw new Unusable('A whole number is needed here');
  if (name === 'vote' && v % 2 === 0) throw new Unusable('An odd number of frames: 1, 3, 5 …');
  if (name in LEAST ? v < LEAST[name] : v <= 0) throw new Unusable(name in LEAST && LEAST[name] > 0 ? LEAST[name] + ' or more' : name in LEAST ? '0 or more' : 'A number above 0');
  return v;
}

function commit(r, field) {
  if (!field._typing) return;
  field._typing = false;
  const name = r.name, text = field.value.trim();
  try {
    r.error = '';
    if (name === 'crop_box' || name === 'between') return commitGroup(r);
    if (text === '') { if (name === 'image_width') change('pixel_size', null); else change(name, name === 'skip' ? (recommendation('skip') && (recommendation('skip').value || []).length ? [] : null) : null); return; }
    const v = readField(name, text);
    if (name === 'image_width') { if (!same(v, S.used.pixel_size)) change('pixel_size', v); } else if (!same(v, S.used[name])) change(name, v);
    renderRow(r);
  } catch (e) {
    if (!(e instanceof Unusable)) throw e;
    r.error = e.message; renderRow(r);
    field.value = text;
  }
}
function commitGroup(r) {
  const texts = r.fields.map((f) => f.value.trim());
  if (texts.every((s) => s === '')) return change(r.name, null);
  const v = texts.map((s) => { const q = numberIn(s); return q ? Math.round(q.v) : NaN; });
  if (v.some((x) => !isFinite(x))) { if (r.name === 'crop_box' && texts.some((s) => s === '')) return; throw new Unusable('Whole numbers are needed here'); }
  if (r.name === 'between') {
    if (v[0] >= v[1]) throw new Unusable('The second frame must come after the first');
    if (v[0] < S.used.first || v[1] > S.used.last) throw new Unusable('Two frames from ' + S.used.first + ' to ' + S.used.last);
    if (!same(v, S.used.between)) change('between', v);
  } else {
    const box = fitBox(v);
    if (!same(box, S.used.crop_box)) change('crop_box', box);
  }
  renderRow(r);
}
function fitBox(b) {
  const w = S.movie.width, h = S.movie.height, x = clamp(Math.round(b[0]), 0, w - 16), y = clamp(Math.round(b[1]), 0, h - 16);
  return [x, y, clamp(Math.round(b[2]), 16, w - x), clamp(Math.round(b[3]), 16, h - y)];
}

function wireRow(r) {
  const name = r.name;
  r.fields.forEach(function (f) {
    f.addEventListener('input', () => { f._typing = true; });
    f.addEventListener('blur', () => commit(r, f));
    f.addEventListener('change', () => commit(r, f));
    f.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); f._typing = true; commit(r, f); if (!r.error && f.select) f.select(); }
      else if (e.key === 'Escape') { f._typing = false; r.error = ''; renderRow(r); e.stopPropagation(); }
      else if ((e.key === 'ArrowUp' || e.key === 'ArrowDown') && NUDGE[name] && isNum(S.used[name])) {
        e.preventDefault();
        const d = NUDGE[name] * (e.shiftKey ? 10 : 1) * (e.key === 'ArrowUp' ? 1 : -1);
        f._typing = false; r.error = '';
        try { change(name, readField(name, String(Number(Math.max(name in LEAST ? LEAST[name] : NUDGE[name], S.used[name] + d).toFixed(4)))), true); } catch (err) { if (!(err instanceof Unusable)) throw err; }
      }
    });
  });
  if (r.range) {
    let fine = null;
    r.range.addEventListener('pointerdown', () => { fine = null; });
    r.range.addEventListener('input', function (e) {
      let v = +r.range.value;
      if (shiftDown) { if (!fine) fine = { raw: v, v: S.used[name] }; v = fine.v + (v - fine.raw) / 10; } else fine = null;
      const rec = recommendation(name), wide = r.slider.getBoundingClientRect().width || 288;
      if (!fine && rec && Math.abs(v - rec.value) <= 3 * (+r.range.max - +r.range.min) / wide) v = rec.value;
      v = Number(v.toFixed(4)); r.error = '';
      if (WHOLE.indexOf(name) >= 0) v = Math.round(v);
      change(name, v, true);
    });
    r.range.addEventListener('change', () => { renderRow(r); sendSoon(0); });
    r.range.addEventListener('dblclick', () => resetRow(name));
  }
  r.radios.forEach((x) => x.addEventListener('change', () => { if (x.checked) change(name, x.value); }));
  if (r.toggle) r.toggle.addEventListener('change', () => change(name, r.toggle.checked));
  if (r.select) r.select.addEventListener('change', () => change(name, name === 'scan_sign' ? +r.select.value : r.select.value));
  if (r.reset) r.reset.addEventListener('click', () => { resetRow(name); if (r.field) r.field.focus(); });
  wireLabel(r);
}
/* A label: double click resets; held down it shows the frame with the recommended value. */
function wireLabel(r) {
  let timer = 0, held = false;
  const end = function () { clearTimeout(timer); if (S.compare === r.name) { S.compare = null; S.compared = null; renderRow(r); drawStage(); renderLegend(); } };
  r.label.addEventListener('pointerdown', function (e) {
    if (e.button || S.readonly) return;
    held = false; clearTimeout(timer);
    if (S.changed.indexOf(r.name) < 0 || DETECT.indexOf(r.name) < 0) return;
    timer = setTimeout(() => { held = true; compare(r.name); }, 250);
  });
  ['pointerup', 'pointerleave', 'pointercancel'].forEach((t) => r.label.addEventListener(t, end));
  r.label.addEventListener('click', (e) => { if (held) { e.preventDefault(); held = false; } });
  r.label.addEventListener('dblclick', (e) => { e.preventDefault(); resetRow(r.name); });
}
async function compare(name) {
  const set = {}; set[name] = null;
  S.compare = name; renderRow(R[name]);
  try {
    const a = await call('preview', { i: S.frame, settings: set, store: false });
    if (S.compare === name && a.frame) { S.compared = a; drawStage(); renderLegend(); }
  } catch (e) { /* nothing to compare with: the picture stays */ }
}
function resetRow(name) {
  if (S.readonly || UNIT_NAMES.indexOf(name) >= 0) return;
  const r = R[name];
  if (r.error) r.error = '';
  (r.fields || []).forEach((f) => { f._typing = false; });
  if (S.changed.indexOf(name) >= 0 || S.settings[name] !== null) change(name, null);
  if (r.label) renderRow(r);
}
function resetSection(key) {
  rowsOf(key).forEach((n) => { if (S.changed.indexOf(n) >= 0) change(n, null); });
}

/* The one way a setting changes.  value null = follow the recommendation. */
function change(name, value, live) {
  if (S.readonly || !S.movie) return;
  const rec = recommendation(name);
  S.settings[name] = value;
  S.used[name] = value === null ? (rec ? rec.value : null) : value;
  const k = S.changed.indexOf(name), differs = UNIT_NAMES.indexOf(name) < 0 && value !== null && !!rec && !same(value, rec.value);
  if (differs && k < 0) S.changed.push(name); else if (!differs && k >= 0) S.changed.splice(k, 1);
  if (R[name]) R[name].error = '';
  S.dirty[name] = value; S.touched = name;
  if (name === 'crop' && value === 'box') foldSection('area', true);
  if (R[name] && R[name].more && !live && differs) openMore('find', true);
  if (DETECT.indexOf(name) >= 0 && S.stage === 'analysis') S.overlay = 'found';
  if (name === 'first' || name === 'last') renderRange();
  if (UNIT_NAMES.indexOf(name) >= 0) unitsChanged();
  if (name === 'between') refitSoon();
  renderSettings(); renderFind(); drawStage(); renderLegend();
  sendSoon(live ? 60 : 0);
}
function unitsChanged() { renderStageChips(); if (S.P) { renderDock(); renderInspector(); } renderLegend(); }

/* ======================================================================
 * 7  Sending settings, and the live preview
 *    One request is under way at most; what happened meanwhile goes with the next.
 * ====================================================================== */
S.dirty = {};
S.compare = null; S.compared = null; S.touched = '';
const Previews = new Map();                      // key -> answer, so that a frame seen before is there at once
let sending = false, sendTimer = 0, seq = 0, updating = 0, shiftDown = false;

function previewKey() { return S.movie ? S.frame + '|' + S.movie.id + '|' + kindNow() + '|' + JSON.stringify(DETECT.concat('hold_still').map((n) => S.used[n])) : ''; }
function previewNow() { return Previews.get(previewKey()) || null; }
/* "A box" is not sent before the box has been drawn. */
const waitingForBox = () => S.dirty.crop === 'box' && !Array.isArray(S.used.crop_box);
const toSend = () => Object.keys(S.dirty).filter((n) => !(n === 'crop' && waitingForBox()));
function wantPreview() {
  if (S.readonly || !S.movie || !S.look || Previews.has(previewKey())) return false;
  return overlayMode() === 'found' || (!S.playing && S.changed.some((n) => COUNTED.indexOf(n) >= 0 || NOISE.indexOf(n) >= 0));
}
function sendSoon(ms) { clearTimeout(sendTimer); sendTimer = setTimeout(send, ms || 0); }

async function send() {
  if (sending || S.readonly) return;
  const names = toSend(), preview = wantPreview(), set = {};
  if (!names.length && !preview) return;
  names.forEach((n) => { set[n] = S.dirty[n]; delete S.dirty[n]; });
  sending = true;
  const key = previewKey(), frame = S.frame;
  if (preview) { clearTimeout(updating); updating = setTimeout(() => { toggle($('sec-find'), 'is-updating', true); renderFind(); }, 150); }
  try {
    if (preview) {
      const t0 = performance.now(), a = await call('preview', { i: frame, settings: set, seq: ++seq });
      if (a.settings) takeSettings(a.settings);
      staleAgain = !!a.stale;
      if (!a.stale) {
        remember(key, a);
        if (!S.job || !S.job.busy) if (S.stage === 'analysis' && overlayMode() === 'found') jobLine({ text: 'Found in <b>' + duration((a.milliseconds || performance.now() - t0) / 1000) + '</b>' });
      }
    } else takeSettings(await call('settings', { settings: set }));
  } catch (e) { refused(e, set, key); }
  clearTimeout(updating); toggle($('sec-find'), 'is-updating', false);
  sending = false;
  renderSettings(); renderFind(); renderLegend(); drawStage(); renderRun();
  /* a stale answer means someone else asked for a newer preview: ask again, but not in a tight loop */
  if (!S.offline && (toSend().length || wantPreview())) sendSoon(staleAgain ? 250 : 0);
  staleAgain = false;
}
let staleAgain = false;
function remember(key, a) {
  Previews.set(key, a);
  while (Previews.size > 80) Previews.delete(Previews.keys().next().value);
}
/* The server's view of the settings; what was typed since it answered stays in force. */
function takeSettings(a) {
  const before = S.preparedId;
  S.confirmed = { settings: Object.assign({}, a.settings), used: Object.assign({}, a.used), changed: (a.changed || []).slice() };
  const mine = S.dirty, set = Object.assign({}, a.settings), used = Object.assign({}, a.used), changed = (a.changed || []).slice();
  for (const n in mine) {
    set[n] = S.settings[n]; used[n] = S.used[n];
    const k = changed.indexOf(n), here = S.changed.indexOf(n) >= 0;
    if (here && k < 0) changed.push(n); else if (!here && k >= 0) changed.splice(k, 1);
  }
  S.settings = set; S.used = used; S.changed = changed;
  ['usedFrames:used_frames', 'preparedId:prepared_id', 'shift:shift', 'estimate:estimate_seconds', 'result:result'].forEach(function (p) {
    const q = p.split(':'); if (q[1] in a) S[q[0]] = a[q[1]];
  });
  if (S.preparedId !== before) Frames.ahead();
  if (a.look_started) poll(50);
  renderRange(); renderStale();
}
function refused(e, set, key) {
  if (!(e instanceof CallError)) throw e;
  if (S.offline) { S.dirty = Object.assign(set, S.dirty); return; }
  const name = e.body.setting;
  if (S.confirmed) for (const n in set) if (!(n in S.dirty)) {
    S.settings[n] = S.confirmed.settings[n]; S.used[n] = S.confirmed.used[n];
    const k = S.changed.indexOf(n), was = S.confirmed.changed.indexOf(n) >= 0;
    if (was && k < 0) S.changed.push(n); else if (!was && k >= 0) S.changed.splice(k, 1);
  }
  if (name && R[name]) { R[name].error = e.message; renderRange(); }
  else remember(key, { error: e.message, count: null });
}

/* Words under "Find edges". */
function renderFind() {
  const el = $('find-readout');
  if (!S.movie || !S.look) return setHTML(el, '');
  if (S.readonly || (overlayMode() === 'result' && !previewNow())) {
    const fr = resultFrame(S.frame);
    if (!fr) return setHTML(el, '');
    const n = isDomains() ? fr.segs.length : frameCounts(fr).edges;
    return setHTML(el, '<b>' + fmt(n) + '</b> ' + noun(n) + ' in this frame');
  }
  const p = previewNow();
  if (!p) return setHTML(el, sending || wantPreview() ? 'Looking for ' + noun(2) + ' in this frame…' : '');
  if (p.error) return setHTML(el, esc(p.error));
  if (p.count === 0) return setHTML(el, isDomains() ? 'No outlines in this frame. Move the Threshold, or choose the other level under Domains are.' : 'No edges in this frame. Raise Sensitivity or lower Shortest edge to keep.');
  setHTML(el, '<b>' + fmt(p.count) + '</b> ' + noun(p.count, p.noun) + ' in this frame');
}

/* ======================================================================
 * 8  The stage: image, overlay, legend, pointer
 * ====================================================================== */
let stageCtx = null;
/* Canvas sized to its box in device pixels; null while it has no size. */
function surface(canvas, box) {
  const b = box.getBoundingClientRect(), w = Math.round(b.width), h = Math.round(b.height), d = window.devicePixelRatio || 1;
  if (w < 8 || h < 8) return null;
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx: ctx, w: w, h: h };
}
/* Where the movie lies in the well: scale k, corner ox, oy (screen px of the image's top left corner). */
function placement() {
  const b = $('well').getBoundingClientRect(), W = Math.round(b.width), H = Math.round(b.height), w = S.movie.width, h = S.movie.height;
  /* held still, frame i stands at -shift(i): fit the space all frames in use take, in both views, so that the flip never moves it */
  const e = shiftExtent(), sw = w + e[2] - e[0], shh = h + e[3] - e[1];
  const fit = Math.max(0.02, Math.min((W - 24) / sw, (H - 24) / shh));
  if (!S.zoom) return { k: fit, ox: Math.round((W - sw * fit) / 2 + e[2] * fit), oy: Math.round((H - shh * fit) / 2 + e[3] * fit), fit: fit, W: W, H: H };
  const k = S.zoom.k;
  return { k: k, ox: Math.round(W / 2 - S.zoom.cx * k), oy: Math.round(H / 2 - S.zoom.cy * k), fit: fit, W: W, H: H };
}
/* [min dx, min dy, max dx, max dy] of the shift over the frames in use, 0 included; zeros without a shift. */
function shiftExtent() {
  const sh = (S.P && S.readonly ? S.P.shift : S.shift);
  if (!sh || !sh.dx || !sh.dy) return [0, 0, 0, 0];
  const list = S.P && S.readonly ? S.P.used_frames : null, a = isNum(S.used.first) ? S.used.first : 0, z = isNum(S.used.last) ? S.used.last : sh.dx.length - 1;
  const key = sh.dx.length + '|' + (list ? list.length : a + '-' + z) + '|' + sh.dx[a] + '|' + sh.dx[z];
  if (shiftExtent.key === key && shiftExtent.sh === sh) return shiftExtent.e;
  const e = [0, 0, 0, 0], take = (i) => { const x = sh.dx[i], y = sh.dy[i]; if (isNum(x)) { e[0] = Math.min(e[0], x); e[2] = Math.max(e[2], x); } if (isNum(y)) { e[1] = Math.min(e[1], y); e[3] = Math.max(e[3], y); } };
  if (list) list.forEach(take); else for (let i = a; i <= z; i++) take(i);
  shiftExtent.key = key; shiftExtent.sh = sh; shiftExtent.e = e;
  return e;
}
/* How far the picture of frame i has to be moved to stand still (0, 0 in the original view). */
function shiftOf(i, view) {
  const sh = (S.P && S.readonly ? S.P.shift : S.shift);
  if (!sh || (view || S.view) !== 'prepared') return [0, 0];
  return [sh.dx[i] || 0, sh.dy[i] || 0];
}
function toImage(px, py, pl) { pl = pl || placement(); return [(px - pl.ox) / pl.k - 0.5, (py - pl.oy) / pl.k - 0.5]; }

/* ---- decoding the overlay of the result -------------------------------- */
const decoded = new Map();
function decodeFrame(fr, scale, vScale, vNan) {
  const n = fr.n, q = i16(fr.xy), x = new Float32Array(n), y = new Float32Array(n);
  for (let i = 0; i < n; i++) { x[i] = q[i] / scale; y[i] = q[n + i] / scale; }
  let v = null;
  if (fr.v) { const r = i16(fr.v); v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = r[i] === vNan ? NaN : r[i] / vScale; }
  return { i: fr.i, n: n, x: x, y: y, v: v, segs: fr.segs.map((s) => ({ edge: s[0], a: s[1], n: s[2], closed: !!s[3], polarity: s[4], kind: s[5] })) };
}
function resultFrame(i) {
  if (!S.P) return null;
  const k = indexOfFrame(S.P.used_frames, i);
  if (k < 0) return null;
  let f = decoded.get(k);
  if (!f) {
    const o = S.P.overlay;
    f = decodeFrame(o.frames[k], o.coord_scale, o.v_scale, o.v_nan);
    decoded.set(k, f);
    while (decoded.size > 48) decoded.delete(decoded.keys().next().value);
  }
  return f;
}
function previewFrame() {
  const p = S.compare ? S.compared : previewNow();
  if (!p || !p.frame) return null;
  return p._frame || (p._frame = decodeFrame(p.frame, p.coord_scale || 32, 1, 0));
}
function overlayFrame() { const m = overlayMode(); return m === 'result' ? resultFrame(S.frame) : m === 'found' ? previewFrame() : null; }

/* ---- colour scale of the speeds, round in the unit that is shown -------- */
function scaleMax() {
  if (!S.P) return { px: 1, shown: 1 };
  const f = speedUnit().f, shown = f === 1 ? S.P.vmax : nice125(S.P.vmax * f);
  return { px: shown / f || 1, shown: shown || 1 };
}
const stepById = (id) => (S.P && S.byId && S.byId.get(id)) || null;
const catOf = (id) => tok('cat-' + ((id - 1) % 7 + 1));
/* a family's colour in plots: --plot-cat-n where the theme tunes it (1 to 4), else the image's --cat-n */
const plotCat = (f) => { const k = (f - 1) % 7 + 1; return tok('plot-cat-' + k) || tok('cat-' + k); };

/* The colour of every point of a line, as a key; -1 = no speed (grey, dashed), -2 = not drawn. */
function colouring(fr) {
  const mode = overlayMode() === 'found' ? 'found' : S.colour;
  if (mode === 'found') { const lines = kindNow() === 'lines'; return { key: (s) => (lines && s.polarity < 0 ? 1 : 0), css: [tok('cat-1'), tok('cat-2')] }; }
  if (mode === 'speed' || (isDomains() && mode !== 'each')) {
    const m = scaleMax().px;
    return { point: (s, i) => { const v = fr.v ? fr.v[i] : NaN; return v === v ? polarIndex(v / m) : -1; }, css: { get: polarAt } };
  }
  if (mode === 'each') return { key: (s) => (s.edge ? (s.edge - 1) % 7 : -1), css: [1, 2, 3, 4, 5, 6, 7].map((i) => tok('cat-' + i)) };
  if (mode === 'direction') return { key: (s) => { const t = stepById(s.edge); return t && t.family ? (t.family - 1) % 7 : -1; }, css: [1, 2, 3, 4, 5, 6, 7].map((i) => tok('cat-' + i)) };
  return { key: (s) => { const t = stepById(s.edge), q = t ? judged(t).q : ''; return q === 'Good' ? 0 : q === 'Check' ? 1 : -1; }, css: [tok('overlay-good'), tok('overlay-check')] };
}

const drawStage = perFrame(paintStage);
function paintStage() {
  const s = surface($('stage'), $('well'));
  if (!s) return;
  const ctx = stageCtx = s.ctx;
  if (!S.movie) { renderStageChips(); return; }
  const pl = placement(), w = S.movie.width, h = S.movie.height, k = pl.k, iw = w * k, ih = h * k;
  /* 1 the image.  While the right one is on its way the last one stays. */
  let e = Frames.get(S.frame, S.view, true);
  if (e) Frames.last = { e: e, i: S.frame, view: S.view }; else if (Frames.last && Frames.last.e.img) e = Frames.last.e;
  /* held still: the picture, its clip and its frame stand at position - shift, so the content keeps its place */
  const sh = e && Frames.last ? shiftOf(Frames.last.i, Frames.last.view) : shiftOf(S.frame);
  const fx = Math.round(pl.ox - sh[0] * k), fy = Math.round(pl.oy - sh[1] * k);
  ctx.save();
  ctx.beginPath(); ctx.rect(fx, fy, iw, ih); ctx.clip();
  if (e && e.img) {
    ctx.imageSmoothingEnabled = k < 2;
    if ('imageSmoothingQuality' in ctx) ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(e.img, fx, fy, iw, ih);
    if (S.dim && S.stage === 'analysis') { ctx.fillStyle = 'rgba(109,109,109,0.349)'; ctx.fillRect(fx, fy, iw, ih); }   // grey 0-255 becomes 38-204
  }
  /* 3-7 the edges */
  const fr = overlayFrame();
  if (fr) paintOverlay(ctx, fr, pl, shiftOf(S.frame));
  paintBox(ctx, pl);
  ctx.restore();
  /* 2 the frame, just outside */
  ctx.strokeStyle = tok('well-frame'); ctx.lineWidth = 1;
  ctx.strokeRect(fx - 0.5, fy - 0.5, Math.round(iw) + 1, Math.round(ih) + 1);
  paintLine(ctx, pl);
  renderStageChips(pl);
}
function trace(ctx, fr, s, X, Y) {
  const a = s.a, b = s.a + s.n;
  ctx.moveTo(X(fr.x[a]), Y(fr.y[a]));
  for (let i = a + 1; i < b; i++) ctx.lineTo(X(fr.x[i]), Y(fr.y[i]));
  if (s.closed) ctx.closePath();
}
/* Cut the lines into runs of one colour; a run ends on the first point of the next, so no gap shows. */
function runsOf(fr, segs, c) {
  const out = new Map();
  const add = (key, a, b, s, close) => { let l = out.get(key); if (!l) out.set(key, l = []); l.push(a, b, close ? s.a : -1); };
  segs.forEach(function (s) {
    if (s.n < 2) return;
    const end = s.a + s.n;
    if (c.key) return add(c.key(s), s.a, end - 1, s, s.closed);
    let a = s.a, ka = c.point(s, a);
    for (let i = a + 1; i < end; i++) {
      const ki = c.point(s, i);
      if (ki !== ka) { add(ka, a, i, s, false); a = i; ka = ki; }
    }
    add(ka, a, end - 1, s, s.closed);
  });
  return out;
}
function strokeRuns(ctx, fr, runs, c, width, X, Y) {
  ctx.lineWidth = width; ctx.lineJoin = 'round';
  runs.forEach(function (l, key) {
    ctx.beginPath();
    for (let j = 0; j < l.length; j += 3) {
      ctx.moveTo(X(fr.x[l[j]]), Y(fr.y[l[j]]));
      for (let i = l[j] + 1; i <= l[j + 1]; i++) ctx.lineTo(X(fr.x[i]), Y(fr.y[i]));
      if (l[j + 2] >= 0) ctx.lineTo(X(fr.x[l[j + 2]]), Y(fr.y[l[j + 2]]));
    }
    if (key < 0) { ctx.strokeStyle = tok('overlay-unmeasured'); ctx.lineCap = 'butt'; ctx.setLineDash([4, 3]); }
    else { ctx.strokeStyle = c.css.get ? c.css.get(key) : c.css[key]; ctx.lineCap = 'round'; ctx.setLineDash([]); }
    ctx.stroke();
  });
  ctx.setLineDash([]);
}
function paintOverlay(ctx, fr, pl, sh) {
  const k = pl.k, dx = pl.ox + (0.5 - sh[0]) * k, dy = pl.oy + (0.5 - sh[1]) * k, X = (x) => x * k + dx, Y = (y) => y * k + dy;
  const c = colouring(fr), result = overlayMode() === 'result', sel = result ? S.sel : 0, wide = tokNum('overlay-width'), extra = tokNum('overlay-casing-extra');
  const hide = result && !S.showUnmeasured;
  let segs = fr.segs.filter((s) => s.n > 1);
  if (hide) segs = segs.filter((s) => (c.key ? c.key(s) >= 0 : s.edge > 0));
  const mine = sel ? segs.filter((s) => s.edge === sel) : [], rest = sel ? segs.filter((s) => s.edge !== sel) : segs;
  const runs = runsOf(fr, rest, c);
  if (hide) runs.delete(-1);
  ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  ctx.strokeStyle = tok('overlay-casing'); ctx.lineWidth = wide + 2 * extra;
  ctx.beginPath();
  if (hide && c.point) runs.forEach((l) => { for (let j = 0; j < l.length; j += 3) { ctx.moveTo(X(fr.x[l[j]]), Y(fr.y[l[j]])); for (let i = l[j] + 1; i <= l[j + 1]; i++) ctx.lineTo(X(fr.x[i]), Y(fr.y[i])); } });
  else rest.forEach((s) => trace(ctx, fr, s, X, Y));
  ctx.stroke();
  strokeRuns(ctx, fr, runs, c, wide, X, Y);
  if (result && S.hover && S.hover !== sel) {
    const hov = rest.filter((s) => s.edge === S.hover);
    if (hov.length) {
      ctx.strokeStyle = tok('overlay-casing'); ctx.lineWidth = wide + 1 + 2 * extra; ctx.lineCap = 'round'; ctx.beginPath();
      hov.forEach((s) => trace(ctx, fr, s, X, Y)); ctx.stroke();
      strokeRuns(ctx, fr, runsOf(fr, hov, c), c, wide + 1, X, Y);
    }
  }
  if (!mine.length) return;
  const ws = tokNum('overlay-width-selected'), halo = tokNum('overlay-halo-width');
  [[DARK, ws + 2 * halo + 2 * extra], [tok('overlay-halo'), ws + 2 * halo]].forEach(function (p) {
    ctx.strokeStyle = p[0]; ctx.lineWidth = p[1]; ctx.lineCap = 'round'; ctx.beginPath();
    mine.forEach((s) => trace(ctx, fr, s, X, Y)); ctx.stroke();
  });
  strokeRuns(ctx, fr, runsOf(fr, mine, c), c, ws, X, Y);
  /* ticks on the downhill side: to the right of the direction of travel, normal = (-ty, tx) */
  const ticks = [];
  mine.forEach(function (s) {
    let along = 0, next = 14, total = 0;
    for (let i = s.a + 1; i < s.a + s.n; i++) total += Math.hypot(fr.x[i] - fr.x[i - 1], fr.y[i] - fr.y[i - 1]) * k;
    for (let i = s.a + 1; i < s.a + s.n; i++) {
      const x0 = X(fr.x[i - 1]), y0 = Y(fr.y[i - 1]), ux = X(fr.x[i]) - x0, uy = Y(fr.y[i]) - y0, len = Math.hypot(ux, uy);
      if (!len) continue;
      while (next <= along + len && next < total - 6) {
        /* direction over a few points, so that a tick does not follow one jagged pair */
        const a = Math.max(s.a, i - 4), b = Math.min(s.a + s.n - 1, i + 3), tx = fr.x[b] - fr.x[a], ty = fr.y[b] - fr.y[a], tl = Math.hypot(tx, ty) || 1;
        const px = x0 + ux * (next - along) / len, py = y0 + uy * (next - along) / len, nx = -ty / tl, ny = tx / tl, r = ws / 2 + halo;
        ticks.push(px + nx * r, py + ny * r, px + nx * (r + 6), py + ny * (r + 6));
        next += 28;
      }
      along += len;
    }
  });
  [[tok('overlay-casing'), 3.2], [tok('overlay-halo'), 1.6]].forEach(function (p) {
    ctx.strokeStyle = p[0]; ctx.lineWidth = p[1]; ctx.lineCap = 'round'; ctx.beginPath();
    for (let i = 0; i < ticks.length; i += 4) { ctx.moveTo(ticks[i], ticks[i + 1]); ctx.lineTo(ticks[i + 2], ticks[i + 3]); }
    ctx.stroke();
  });
}
/* The area to use: the rest darkened; the outline where it can be changed. */
function paintBox(ctx, pl) {
  const b = S.boxDraft || (S.used.crop === 'box' && S.used.crop_box);
  if (!Array.isArray(b)) return;
  const k = pl.k, x = pl.ox + b[0] * k, y = pl.oy + b[1] * k, w = b[2] * k, h = b[3] * k, W = S.movie.width * k, H = S.movie.height * k;
  ctx.fillStyle = 'rgba(0,0,0,0.4)';
  ctx.fillRect(pl.ox, pl.oy, W, y - pl.oy); ctx.fillRect(pl.ox, y + h, W, pl.oy + H - y - h);
  ctx.fillRect(pl.ox, y, x - pl.ox, h); ctx.fillRect(x + w, y, pl.ox + W - x - w, h);
  if (S.stage !== 'preprocess') return;
  const X = Math.round(x) + 0.5, Y = Math.round(y) + 0.5, Q = Math.round(w) - 1, Z = Math.round(h) - 1;
  ctx.lineJoin = 'miter'; ctx.strokeStyle = tok('overlay-casing'); ctx.lineWidth = 3; ctx.strokeRect(X, Y, Q, Z);
  ctx.strokeStyle = tok('overlay-tool'); ctx.lineWidth = 1; ctx.strokeRect(X, Y, Q, Z);
}
/* The check line is kept in the coordinates of the held picture (the same as the original's when nothing is held). */
function lineOnScreen(pl) {
  const l = S.line;
  if (!l) return null;
  const s = S.view === 'prepared' ? [0, 0] : shiftOf(S.frame, 'prepared'), k = pl.k;
  return [pl.ox + (l[0] + s[0] + 0.5) * k, pl.oy + (l[1] + s[1] + 0.5) * k, pl.ox + (l[2] + s[0] + 0.5) * k, pl.oy + (l[3] + s[1] + 0.5) * k];
}
const lineShown = () => S.stage === 'analysis' && S.line && !isDomains() && (S.tab === 'checkline' || S.lineDraft);
function paintLine(ctx, pl) {
  if (!lineShown()) return;
  const p = lineOnScreen(pl);
  ctx.lineCap = 'butt'; ctx.setLineDash([]);
  [[tok('overlay-casing'), 3.2], [tok('overlay-tool'), 1.4]].forEach(function (q) {
    ctx.strokeStyle = q[0]; ctx.lineWidth = q[1]; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(p[2], p[3]); ctx.stroke();
  });
  const len = Math.hypot(p[2] - p[0], p[3] - p[1]) || 1, ux = (p[2] - p[0]) / len, uy = (p[3] - p[1]) / len;
  ctx.font = FONT(13, 600); ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'; ctx.lineJoin = 'round';
  [[p[0], p[1], 'A', -1], [p[2], p[3], 'B', 1]].forEach(function (q) {
    ctx.fillStyle = tok('overlay-tool'); ctx.strokeStyle = DARK; ctx.lineWidth = 1;
    ctx.fillRect(q[0] - 3.5, q[1] - 3.5, 7, 7); ctx.strokeRect(q[0] - 3.5, q[1] - 3.5, 7, 7);
    const x = q[0] + q[3] * ux * 14, y = q[1] + q[3] * uy * 14 + 4.5;
    ctx.strokeStyle = tok('overlay-casing'); ctx.lineWidth = 3; ctx.strokeText(q[2], x, y);
    ctx.fillStyle = tok('overlay-tool'); ctx.fillText(q[2], x, y);
  });
}

/* ---- tags on the well --------------------------------------------------- */
function renderStageChips(pl) {
  show($('scalebar'), !!S.movie); show($('zoom'), !!S.movie); show($('view-switch'), !!S.movie && !S.readonly);
  if (!S.movie) { setHTML($('frame-tag'), ''); return; }
  pl = pl || placement();
  const u = units(), t = u.dt ? DOT + fmt(S.frame * u.dt, digitsFor(u.dt * 10, 3)) + ' s' : '';
  setHTML($('frame-tag'), 'Frame ' + S.frame + ' <span class="chip__dim">of ' + (S.movie.n_frames - 1) + t + '</span>');
  setText($('zoom-readout'), Math.round(100 * pl.k) + NNBSP + '%');
  const f = u.nm || 1, most = 130 / pl.k * f;                  // longest length that fits, in nm or px
  const e = Math.pow(10, Math.floor(Math.log10(most))), m = most / e, L = (m >= 5 ? 5 : m >= 2 ? 2 : 1) * e;
  setText($('scalebar-label'), u.nm ? (L >= 1000 ? plain(L / 1000) + ' µm' : plain(L) + ' nm') : plain(L) + ' px');
  setVar($('scalebar'), '--len', Math.round(L / f * pl.k) + 'px');
  ['original', 'prepared'].forEach(function (v) { const b = $('view-' + v), on = S.view === v; setAttr(b, 'aria-checked', on); b.tabIndex = on ? 0 : -1; });
}
function wellNote(text) { setText($('well-note'), text || ''); show($('well-note'), !!text); }

/* ---- legend --------------------------------------------------------------- */
function legendKey(colour, text, cls) {
  const k = fromTemplate('tpl-legend-key'), s = k.querySelector('.legend__sample');
  if (cls) s.classList.add('legend__sample--' + cls);
  if (colour) s.style.setProperty('--sample', colour); else s.remove();
  k.querySelector('.legend__text').textContent = text;
  return k;
}
const familyName = (n) => S.names[n] || 'family ' + n;
function renderLegend() {
  const mode = overlayMode(), fr = overlayFrame();
  let title = '', unit = '', rampOn = false; const keys = [];
  if (mode === 'found') {
    const p = S.compare ? S.compared : previewNow();
    if (p && p.frame) {
      title = S.compare ? 'With the recommended value' : 'Found in this frame';
      if (p.kind === 'lines' || isNum(p.n_bright) && kindNow() === 'lines') {
        keys.push([tok('cat-1'), plural(p.n_bright, 'bright line')]); keys.push([tok('cat-2'), plural(p.n_dark, 'dark line')]);
      } else keys.push([tok('cat-1'), fmt(p.count) + ' ' + noun(p.count, p.noun)]);
    }
  } else if (mode === 'result') {
    const dom = isDomains(), grey = [tok('overlay-unmeasured'), 'no speed', 'dashed'];
    const some = S.showUnmeasured && fr && (fr.v ? fr.v.some((v) => v !== v) : true);
    if (S.colour === 'speed' || dom && S.colour !== 'each') {
      rampOn = true; title = dom ? 'Front speed' : 'Speed'; unit = speedUnit().text;
      if (S.sel) keys.push([tok('overlay-halo'), dom ? 'outer side' : 'downhill side', 'tick']);
      if (some) keys.push(grey);
    } else if (S.colour === 'each') { title = dom ? 'Each domain' : 'Each edge'; keys.push([null, 'one colour per ' + (dom ? 'domain' : 'edge')]); } else if (S.colour === 'direction') {
      title = 'Direction';
      S.P.families.forEach((f) => keys.push([tok('cat-' + ((f.family - 1) % 7 + 1)), familyName(f.family)]));
      if (S.showUnmeasured) keys.push([tok('overlay-unmeasured'), 'no family', 'dashed']);
    } else { title = 'Quality'; keys.push([tok('overlay-good'), 'good'], [tok('overlay-check'), 'check']); if (S.showUnmeasured) keys.push([tok('overlay-poor'), 'poor', 'dashed']); }
  }
  const sig_ = [mode, title, unit, rampOn, JSON.stringify(keys), root.dataset.theme, rampOn ? scaleMax().shown : 0].join('|');
  show($('legend'), !!title);
  if (renderLegend.last === sig_) return;
  renderLegend.last = sig_;
  $('legend-title').innerHTML = esc(title) + (unit ? '<span class="legend__unit" id="legend-unit">' + unit + '</span>' : '');
  show($('legend-ramp'), rampOn);
  const box = $('legend-keys'); box.textContent = '';
  keys.forEach((q) => box.appendChild(legendKey(q[0], q[1], q[2])));
  if (rampOn) paintRamp();
}
function paintRamp() {
  const m = scaleMax().shown, dom = isDomains(), box = $('legend-ticks'), d = digitsFor(m / 2 * 10, 6), half = digitsLeast(m / 2, d);
  box.textContent = '';
  [1, 0.5, 0, -0.5, -1].forEach(function (u, i) {
    const t = fromTemplate('tpl-legend-tick');
    t.style.setProperty('--at', String(i / 4));
    t.querySelector('.legend__value').textContent = u ? fmt(u * m, half) : '0';
    const w = u === 1 ? (dom ? 'growing' : 'advancing') : u === -1 ? (dom ? 'shrinking' : 'retreating') : '';
    t.querySelector('.legend__word').textContent = w;
    if (w) t.querySelector('.legend__value').after(' ');
    box.appendChild(t);
  });
  const c = $('legend-canvas'), s = surface(c, c.parentNode);
  if (!s) { renderLegend.last = ''; return; }
  for (let y = 0; y < s.h; y += 2) { s.ctx.fillStyle = polar(1 - 2 * (y + 1) / s.h); s.ctx.fillRect(0, y, s.w, 2.3); }
  s.ctx.strokeStyle = tok('overlay-casing'); s.ctx.lineWidth = 1; s.ctx.strokeRect(0.5, 0.5, s.w - 1, s.h - 1);
}
/* fewest decimals, up to most, that write v exactly */
function digitsLeast(v, most) { for (let d = 0; d < 8; d++) if (Math.abs(Number(v.toFixed(d)) - v) < 1e-9 * Math.abs(v) + 1e-15) return d; return most; }

/* ---- finding the step under the pointer ---------------------------------- */
function hit(px, py, reach) {
  const fr = overlayMode() === 'result' ? resultFrame(S.frame) : null;
  if (!fr) return null;
  const pl = placement(), sh = shiftOf(S.frame), k = pl.k, x = (px - pl.ox) / k - 0.5 + sh[0], y = (py - pl.oy) / k - 0.5 + sh[1], r = (reach || 8) / k;
  let best = r * r, out = null;
  fr.segs.forEach(function (s) {
    if (!s.edge) return;
    const last = s.a + s.n - 1;
    for (let i = s.a; i <= last; i++) {
      const j = i < last ? i + 1 : s.closed ? s.a : i, ax = fr.x[i], ay = fr.y[i];
      if (Math.abs(ax - x) > r + 12 || Math.abs(ay - y) > r + 12) continue;
      const ux = fr.x[j] - ax, uy = fr.y[j] - ay, l2 = ux * ux + uy * uy, t = l2 ? clamp(((x - ax) * ux + (y - ay) * uy) / l2, 0, 1) : 0;
      const d = (ax + t * ux - x) * (ax + t * ux - x) + (ay + t * uy - y) * (ay + t * uy - y);
      if (d < best) { best = d; out = { id: s.edge, seg: s, i: i, x: ax + t * ux, y: ay + t * uy }; }
    }
  });
  if (!out && isDomains()) {                      // inside a domain counts as well
    let area = Infinity;
    fr.segs.forEach(function (s) {
      if (!s.edge || !s.closed) return;
      let inside = false, A = 0;
      for (let i = s.a, j = s.a + s.n - 1; i < s.a + s.n; j = i++) {
        const xi = fr.x[i], yi = fr.y[i], xj = fr.x[j], yj = fr.y[j];
        if (yi > y !== yj > y && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
        A += xj * yi - xi * yj;
      }
      if (inside && Math.abs(A) < area) { area = Math.abs(A); out = { id: s.edge, seg: s, i: s.a, x: x, y: y }; }
    });
  }
  return out;
}

/* ---- pointer --------------------------------------------------------------- */
let drag = null;
function boxHandle(px, py, pl) {
  const b = S.used.crop_box;
  if (!Array.isArray(b)) return null;
  const k = pl.k, x0 = pl.ox + b[0] * k, y0 = pl.oy + b[1] * k, x1 = x0 + b[2] * k, y1 = y0 + b[3] * k, near = (a, c) => Math.abs(a - c) <= 6;
  if (px < x0 - 6 || px > x1 + 6 || py < y0 - 6 || py > y1 + 6) return null;
  const l = near(px, x0), r = near(px, x1), t = near(py, y0), d = near(py, y1);
  return l || r || t || d ? { l: l, r: r, t: t, b: d } : { move: true };
}
const boxMode = () => !S.readonly && S.stage === 'preprocess' && S.used.crop === 'box' && !$('sec-area-body').hidden;
function stagePoint(e) { const b = $('stage').getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; }

function stageDown(e) {
  if (!S.movie || e.button > 1) return;
  const p = stagePoint(e), pl = placement(), q = toImage(p[0], p[1], pl);
  drag = { x: p[0], y: p[1], moved: false, pan: false, zoom: S.zoom || { k: pl.k, cx: ((pl.W / 2) - pl.ox) / pl.k, cy: ((pl.H / 2) - pl.oy) / pl.k } };
  if (e.button === 1) drag.pan = true;
  else if (S.drawing) { drag.line = true; drag.from = q; }
  else if (lineShown() && !S.readonly && lineEnd(p, pl)) { drag.line = true; const l = S.line; drag.from = lineEnd(p, pl) === 1 ? [l[2], l[3]] : [l[0], l[1]]; drag.flip = lineEnd(p, pl) === 1; drag.held = true; }
  else if (boxMode()) { drag.box = boxHandle(p[0], p[1], pl) || { fresh: true }; drag.start = (S.used.crop_box || [0, 0, 0, 0]).slice(); drag.from = [q[0] + 0.5, q[1] + 0.5]; }
  else drag.pan = !!S.zoom;
  if ($('stage').setPointerCapture && e.pointerId !== undefined) try { $('stage').setPointerCapture(e.pointerId); } catch (err) { /* pointer gone */ }
}
function lineEnd(p, pl) {
  const l = lineOnScreen(pl);
  return Math.hypot(p[0] - l[0], p[1] - l[1]) <= 9 ? 1 : Math.hypot(p[0] - l[2], p[1] - l[3]) <= 9 ? 2 : 0;
}
function stageMove(e) {
  if (!S.movie) return;
  const p = stagePoint(e), pl = placement();
  S.pointer = p;
  if (!drag) { hoverAt(p); readCursor(); return; }
  if (!drag.moved && Math.hypot(p[0] - drag.x, p[1] - drag.y) < 3) return;
  drag.moved = true;
  const q = toImage(p[0], p[1], pl), w = S.movie.width, h = S.movie.height;
  if (drag.line) {
    const off = S.view === 'prepared' || drag.held ? [0, 0] : shiftOf(S.frame, 'prepared');
    const cl = (a) => [clamp(a[0], 0, w - 1), clamp(a[1], 0, h - 1)], a = drag.held ? drag.from : cl(drag.from).map((v, i) => v - off[i]);
    const here = shiftOf(S.frame, 'prepared'), bq = cl(q).map((v, i) => v - (S.view === 'prepared' ? 0 : here[i]));
    S.line = drag.flip ? [bq[0], bq[1], a[0], a[1]] : [a[0], a[1], bq[0], bq[1]];
    S.lineDraft = true;
  } else if (drag.box) {
    const b = drag.start, dx = (p[0] - drag.x) / pl.k, dy = (p[1] - drag.y) / pl.k, m = drag.box;
    let x0 = b[0], y0 = b[1], x1 = b[0] + b[2], y1 = b[1] + b[3];
    if (m.fresh) { x0 = clamp(Math.min(drag.from[0], q[0] + 0.5), 0, w); x1 = clamp(Math.max(drag.from[0], q[0] + 0.5), 0, w); y0 = clamp(Math.min(drag.from[1], q[1] + 0.5), 0, h); y1 = clamp(Math.max(drag.from[1], q[1] + 0.5), 0, h); }
    else if (m.move) { x0 = clamp(x0 + dx, 0, w - b[2]); y0 = clamp(y0 + dy, 0, h - b[3]); x1 = x0 + b[2]; y1 = y0 + b[3]; }
    else { if (m.l) x0 = clamp(x0 + dx, 0, x1 - 16); if (m.r) x1 = clamp(x1 + dx, x0 + 16, w); if (m.t) y0 = clamp(y0 + dy, 0, y1 - 16); if (m.b) y1 = clamp(y1 + dy, y0 + 16, h); }
    S.boxDraft = [Math.round(x0), Math.round(y0), Math.round(x1 - x0), Math.round(y1 - y0)];
    R.crop_box.fields.forEach((f, i) => { f.value = String(S.boxDraft[i]); });
  } else if (drag.pan) {
    toggle($('well'), 'is-panning', true);
    S.zoom = { k: drag.zoom.k, cx: clamp(drag.zoom.cx - (p[0] - drag.x) / drag.zoom.k, 0, w), cy: clamp(drag.zoom.cy - (p[1] - drag.y) / drag.zoom.k, 0, h) };
  }
  drawStage(); readCursor();
}
function stageUp(e) {
  const d = drag; drag = null;
  if (!d || !S.movie) return;
  toggle($('well'), 'is-panning', false);
  if (d.line) {
    S.lineDraft = false;
    if (d.moved && Math.hypot(S.line[2] - S.line[0], S.line[3] - S.line[1]) >= 5) { setDrawing(false); askKymograph(); } else if (d.moved) { S.line = S.kymo ? S.kymo.held : null; drawStage(); }
    renderDockBar(); return;
  }
  if (d.box) {
    const b = S.boxDraft; S.boxDraft = null;
    if (b && b[2] >= 4 && b[3] >= 4) change('crop_box', fitBox(b)); else renderSettings();
    drawStage(); return;
  }
  if (d.moved) { saveView(); return; }
  if (e.button) return;
  const h = hit(d.x, d.y);
  select(h ? h.id : 0);
}
function hoverAt(p) {
  const h = p && !S.drawing ? hit(p[0], p[1]) : null, id = h ? h.id : 0;
  const pl = p && placement();
  let cur = '';
  if (p && boxMode()) { const b = boxHandle(p[0], p[1], pl); cur = !b ? 'crosshair' : b.move ? 'move' : (b.l && b.t || b.r && b.b) ? 'nwse-resize' : (b.l && b.b || b.r && b.t) ? 'nesw-resize' : b.l || b.r ? 'ew-resize' : 'ns-resize'; }
  else if (id) cur = 'pointer'; else if (S.zoom && !S.drawing) cur = 'grab';
  if (p && lineShown() && !S.readonly && lineEnd(p, pl)) cur = 'move';
  if (S.drawing || drag) cur = '';
  if ($('stage').style.cursor !== cur) $('stage').style.cursor = cur;
  hoverStep(id, true);
}
function hoverStep(id, fromImage) {
  if (S.hover === id) return;
  const old = rowOf(S.hover), now = rowOf(id);
  S.hover = id;
  toggle(old, 'is-hover', false); toggle(now, 'is-hover', true);
  if (fromImage && now && S.tab === 'steps' && now.scrollIntoView) now.scrollIntoView({ block: 'nearest' });
  drawStage();
}
/* The line of the pointer in the status bar. */
let probe = null;
const readCursor = perFrame(function () {
  const p = S.pointer, box = $('cursor-readout');
  if (!S.movie || !p) { if (box.firstChild) box.textContent = ''; return; }
  const q = toImage(p[0], p[1]), sh = shiftOf(S.frame), x = q[0] + sh[0], y = q[1] + sh[1], items = [];
  if (q[0] < -0.5 || q[1] < -0.5 || q[0] > S.movie.width - 0.5 || q[1] > S.movie.height - 0.5) { box.textContent = ''; return; }
  const u = units();
  items.push(['x, y', fmt(x, 1) + ', ' + fmt(y, 1), 'px' + (u.nm ? DOT + (u.nm * S.movie.width >= 1e4 ? fmt(x * u.nm / 1000, 2) + ', ' + fmt(y * u.nm / 1000, 2) + ' µm' : fmt(x * u.nm) + ', ' + fmt(y * u.nm) + ' nm') : ''), true]);
  const g = greyAt(Math.round(x), Math.round(y));
  if (g !== null) {
    const d = S.movie.display || { lo: 0, hi: 255 };
    if (isDomains()) items.push(['level', g > 127 ? 'white' : 'black', '']);
    else items.push(['value', S.view === 'original' ? plain(Number((d.lo + g * (d.hi - d.lo) / 255).toPrecision(4))) : String(g), '']);
  }
  items.push(['frame', String(S.frame), '']);
  if (S.hover) items.push([isDomains() ? 'domain' : 'step', String(S.hover), '']);
  box.textContent = '';
  items.forEach(function (it) {
    const el = fromTemplate('tpl-status-item');
    if (it[3]) { el.classList.add('status__item--wide'); if (u.nm) el.style.width = '218px'; }
    el.querySelector('.status__name').textContent = it[0]; el.querySelector('b').textContent = it[1];
    if (it[2]) el.append(' ' + it[2]);
    box.appendChild(el);
  });
});
function greyAt(x, y) {
  const e = S.movie && Frames.cache.get(Frames.key(S.frame, S.view));
  if (!e || !e.img || x < 0 || y < 0 || x >= S.movie.width || y >= S.movie.height) return null;
  try {
    if (!probe) { const c = doc.createElement('canvas'); c.width = c.height = 1; probe = c.getContext('2d', { willReadFrequently: true }); }
    probe.clearRect(0, 0, 1, 1);
    const sx = (e.img.naturalWidth || S.movie.width) / S.movie.width;
    probe.drawImage(e.img, Math.floor(x * sx), Math.floor(y * sx), 1, 1, 0, 0, 1, 1);
    const d = probe.getImageData(0, 0, 1, 1).data;
    return d[3] ? d[0] : null;
  } catch (err) { return null; }
}

/* ---- zoom ------------------------------------------------------------------- */
function zoomTo(k, px, py) {
  if (!S.movie) return;
  const pl = placement(), x = px === undefined ? pl.W / 2 : px, y = py === undefined ? pl.H / 2 : py;
  k = clamp(k, Math.min(pl.fit, 1) * 0.5, 40);
  if (Math.abs(k / pl.fit - 1) < 0.02) return zoomFit();
  const ix = (x - pl.ox) / pl.k, iy = (y - pl.oy) / pl.k;
  S.zoom = { k: k, cx: clamp(ix + (pl.W / 2 - x) / k, 0, S.movie.width), cy: clamp(iy + (pl.H / 2 - y) / k, 0, S.movie.height) };
  drawStage(); saveView();
}
function zoomFit() { S.zoom = null; drawStage(); saveView(); }
const zoomStep = (dir) => zoomTo(placement().k * (dir > 0 ? 1.25 : 0.8));
function setView(v) {
  if (S.readonly || !S.movie || S.view === v) return;
  S.view = v; drawStage(); Frames.ahead(); saveView(); readCursor();
}

/* ---- selection ---------------------------------------------------------------- */
function select(id, keepRow) {
  if (id && !stepById(id)) id = 0;
  if (id) S.overlay = 'result';
  if (S.sel === id) { drawStage(); renderLegend(); return; }
  setAttr(rowOf(S.sel), 'aria-selected', 'false');
  S.sel = id;
  const row = rowOf(id);
  setAttr(row, 'aria-selected', 'true');
  if (row && !keepRow && row.scrollIntoView && S.tab === 'steps') row.scrollIntoView({ block: 'nearest' });
  rovingRow();
  drawStage(); renderLegend(); renderInspector(); renderFind(); renderSections();
  if (S.tab === 'checkline') renderCheckline();
  refitSoon();
  saveView();
}

/* ---- the selected step fitted between other frames, at once (POST series); the table follows at the next run ---- */
S.refit = null;                                   // { key, step, between, speed, se, n, frame, fitted } or { key, error }
function refitWanted() {
  if (S.readonly || !S.P || isDomains() || !S.sel || !stepById(S.sel)) return null;
  const b = S.used && S.used.between, ran = (S.P.used && S.P.used.between) || [S.P.used_frames[0], S.P.used_frames[S.P.used_frames.length - 1]];
  if (!Array.isArray(b) || same(b, ran)) return null;
  return { key: S.P.id + '|' + S.sel + '|' + b.join('-'), step: S.sel, between: b.slice() };
}
const refitHere = () => { const w = refitWanted(); return w && S.refit && S.refit.key === w.key && !S.refit.error ? S.refit : null; };
function refitSoon() { clearTimeout(refitSoon.t); refitSoon.t = setTimeout(refit, 120); }
async function refit() {
  const w = refitWanted();
  if (!w || (S.refit && S.refit.key === w.key)) { renderInspector(); return; }
  S.refit = { key: w.key, busy: true };
  renderInspector();
  try {
    const a = await call('series', { step: w.step, between: w.between, i: S.frame });
    if (S.refit && S.refit.key === w.key) S.refit = Object.assign({ key: w.key }, a, { between: a.between || w.between });
  } catch (e) {
    if (!(e instanceof CallError)) throw e;
    if (S.refit && S.refit.key === w.key) S.refit = { key: w.key, error: e.message };
  }
  renderInspector();
}

/* ======================================================================
 * 9  Timeline and playing
 * ====================================================================== */
/* Frames that playing runs through: those in use. */
function playList() {
  if (S.readonly) return S.P.images ? S.P.images.frames : S.P.used_frames;
  const u = S.used, n = S.movie.n_frames, a = isNum(u.first) ? u.first : 0, b = isNum(u.last) ? u.last : n - 1, st = isNum(u.step) ? Math.max(1, u.step) : 1;
  const key = [S.movie.id, a, b, st, skipText(u.skip)].join('|');
  if (playList.key !== key) {
    const out = new Set(isNum(u.first) ? skipped() : []), l = [];
    for (let i = a; i <= b; i += st) if (!out.has(i)) l.push(i);
    playList.key = key; playList.list = l.length ? l : [a];
  }
  return playList.list;
}
function setFrame(i, quiet) {
  if (!S.movie) return;
  i = clamp(Math.round(i), 0, S.movie.n_frames - 1);
  if (S.readonly) { const l = playList(), k = clamp(lowerBound(l, i), 0, l.length - 1); i = i < S.frame && l[k] > i && k ? l[k - 1] : l[k]; }
  if (i === S.frame && setFrame.done) return;
  setFrame.done = true;
  S.frame = i;
  renderFrame(); drawStage(); renderLegend(); renderFind();
  if (S.P && !S.P.domains) renderStepsFoot();
  Frames.ahead();
  if (!S.readonly) sendSoon(S.playing ? 0 : 60);
  drawTimePlots();
  if (!quiet) saveView();
  if (S.pointer) readCursor();
}
function renderFrame() {
  if (!S.movie) return;
  const n = S.movie.n_frames;
  setVar($('tl-track'), '--at', (100 * S.frame / Math.max(1, n - 1)).toFixed(3) + '%');
  const r = $('frame'); if (+r.max !== n - 1) r.max = n - 1; if (+r.value !== S.frame) r.value = S.frame;
  setAttr(r, 'aria-valuetext', 'Frame ' + S.frame);
  if (!$('frame-number')._typing) $('frame-number').value = String(S.frame);
  setText($('frame-total'), 'of ' + (n - 1));
}
function renderRange() {
  if (!S.movie) return;
  const n = S.movie.n_frames, u = S.used, a = isNum(u.first) ? u.first : 0, b = isNum(u.last) ? u.last : n - 1, pct = (v) => (100 * v / Math.max(1, n - 1)).toFixed(3) + '%';
  setVar($('tl-track'), '--first', pct(a)); setVar($('tl-track'), '--last', pct(b));
  setText($('tl-flag-first'), String(a)); setText($('tl-flag-last'), String(b));
  [['first', a], ['last', b]].forEach(function (p) {
    const h = $('tl-' + p[0]), rec = recommendation(p[0]), mark = $('tl-rec-' + p[0]);
    setAttr(h, 'aria-valuemax', n - 1); setAttr(h, 'aria-valuenow', p[1]); setAttr(h, 'aria-valuetext', 'Frame ' + p[1]);
    const off = !S.readonly && !!rec && isNum(rec.value) && rec.value !== p[1];
    show(mark, off); if (off) setVar(mark, '--rec', pct(rec.value));
  });
}
const paintTimeline = perFrame(function () {
  const s = surface($('timeline-canvas'), $('timeline-box'));
  if (!s || !S.movie) return;
  const ctx = s.ctx, W = s.w, n = S.movie.n_frames, c = (S.look && S.look.change) || [];
  ctx.fillStyle = tok('surface-inset'); ctx.fillRect(0, 0, W, 26);
  if (c.length > 1) {
    const lo = percentile(c, 2), hi = percentile(c, 99.5) || 1, X = (i) => (i + 0.5) / n * W;
    ctx.fillStyle = tok('text-3'); ctx.beginPath(); ctx.moveTo(0, 26);
    /* more frames than pixels: the largest change within a pixel is drawn */
    const per = Math.max(1, Math.floor(c.length / W));
    for (let i = 0; i < c.length; i += per) {
      let m = 0; for (let j = i; j < Math.min(c.length, i + per); j++) m = Math.max(m, c[j] || 0);
      ctx.lineTo(X(i), 25 - 21 * Math.pow(clamp((m - lo) / (hi - lo || 1), 0, 1), 0.6));
    }
    ctx.lineTo(W, 26); ctx.closePath(); ctx.fill();
  }
  ctx.strokeStyle = tok('line-control'); ctx.lineWidth = 1; ctx.strokeRect(0.5, 0.5, W - 1, 25);
  /* labels at least 60 px apart; the mock-ups (900 px for 503 frames) have one every 100 frames */
  let st = nice125(100 * (n - 1) / W); st = Math.max(1, Math.round(st));
  ctx.strokeStyle = tok('text-3'); ctx.fillStyle = tok('text-2'); ctx.font = FONT(12); ctx.textBaseline = 'alphabetic'; ctx.beginPath();
  for (let f = 0; f < n; f += st) {
    const x = Math.round(f / (n - 1) * (W - 1)) + 0.5;
    ctx.moveTo(x, 26); ctx.lineTo(x, 30);
    ctx.textAlign = f === 0 ? 'left' : x > W - 14 ? 'right' : 'center';
    ctx.fillText(String(f), f === 0 ? 0 : x, 43);
    const m = f + st / 2, xm = Math.round(m / (n - 1) * (W - 1)) + 0.5;
    if (st > 1 && m < n) { ctx.moveTo(xm, 26); ctx.lineTo(xm, 28.5); }
  }
  ctx.stroke();
});
function wireHandle(name) {
  const el = $('tl-' + name);
  let down = false;
  const set = function (v, live) {
    const u = S.used, n = S.movie.n_frames;
    v = clamp(Math.round(v), name === 'first' ? 0 : u.first + 1, name === 'first' ? u.last - 1 : n - 1);
    if (v !== u[name]) change(name, v, live);
    setFrame(v);
  };
  el.addEventListener('pointerdown', function (e) { if (e.button || S.readonly || !S.movie || !isNum(S.used.first)) return; down = true; pausePlay(); if (el.setPointerCapture && e.pointerId !== undefined) try { el.setPointerCapture(e.pointerId); } catch (err) { /* pointer gone */ } });
  el.addEventListener('pointermove', function (e) { if (!down) return; const b = $('tl-track').getBoundingClientRect(); set((e.clientX - b.left) / (b.width || 1) * (S.movie.n_frames - 1), true); });
  ['pointerup', 'pointercancel'].forEach((t) => el.addEventListener(t, () => { if (down) { down = false; sendSoon(0); } }));
  el.addEventListener('dblclick', () => resetRow(name));
  el.addEventListener('keydown', function (e) {
    if (S.readonly || !S.movie || !isNum(S.used.first)) return;
    const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageUp: 10, PageDown: -10 }[e.key];
    if (d) set(S.used[name] + d * (e.shiftKey ? 10 : 1), true);
    else if (e.key === 'Home') set(0, true); else if (e.key === 'End') set(S.movie.n_frames - 1, true); else return;
    e.preventDefault(); e.stopPropagation();
  });
}

let playTimer = { last: 0, waiting: false };
function play() {
  if (!S.movie || S.playing) return;
  S.playing = true;
  const l = playList();
  if (S.frame >= l[l.length - 1] || S.frame < l[0]) setFrame(l[0]);
  setText($('play-button'), 'Pause'); setAttr($('play-button'), 'aria-pressed', true);
  playTimer = { last: performance.now(), waiting: false };
  Frames.ahead(); requestAnimationFrame(playTick);
}
function pausePlay() {
  if (!S.playing) return;
  S.playing = false;
  setText($('play-button'), 'Play'); setAttr($('play-button'), 'aria-pressed', false);
  saveView(); sendSoon(0); drawTimePlots();
  if (S.tab === 'checkline' && S.line) refreshTrain();
}
function playTick(now) {
  if (!S.playing) return;
  now = performance.now();
  const rate = $('play-rate').value, gap = rate === 'max' ? 0 : 1000 / +rate;
  if (now - playTimer.last >= gap - 2) playOn(now); else requestAnimationFrame(playTick);
}
/* One frame on, if its picture is here; otherwise playing waits for it (the arrival calls again). */
function playOn(now) {
  if (!S.playing) return;
  const t = now || performance.now(), rate = $('play-rate').value, gap = rate === 'max' ? 0 : 1000 / +rate;
  if (t - playTimer.last < gap - 2) return;
  const l = playList(), k = lowerBound(l, S.frame), next = l[(l[k] === S.frame ? k + 1 : k) % l.length];
  if (!Frames.get(next, S.view, true)) { playTimer.waiting = true; return; }
  playTimer.waiting = false;
  playTimer.last = gap && t - playTimer.last < 2 * gap ? playTimer.last + gap : t;
  setFrame(next, true);
  requestAnimationFrame(playTick);
}

/* ======================================================================
 * 10  Plots: frame on four sides, ticks inward, no grid, titles "Quantity (unit)"
 * ====================================================================== */
function niceTicks(lo, hi, most) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  let st = nice125(span / most / 2.5), out = [];
  for (let k = 0; k < 12; k++) {
    const a = Math.ceil(lo / st - 1e-9), n = Math.floor(hi / st + 1e-9) - a + 1;
    if (n <= most) { for (let i = 0; i < n; i++) out.push(Number(((a + i) * st).toPrecision(12))); break; }
    st = nice125(st * 1.01);
  }
  return out;
}
class Plot {
  /* o: x: [lo, hi], y: [lo, hi], xTitle, yTitle, left, right, yFmt, xFmt, yTicks */
  constructor(name, o) {
    this.name = name; this.o = o;
    const s = surface($(name + '-canvas'), $(name + '-box'));
    this.ok = !!s;
    if (!s) return;
    this.ctx = s.ctx; this.w = s.w; this.h = s.h;
    this.y0 = 4.5; this.y1 = s.h - 33.5;
    this.yt = o.yTicks || niceTicks(o.y[0], o.y[1], clamp(Math.floor((this.y1 - this.y0) / 18), 2, 5));
    /* the left margin: the widest label 6 px from the frame, the rotated title (about 14 px) before it */
    const c = this.ctx, fy = o.yFmt || tickText(this.yt);
    c.font = FONT(12);
    const widest = Math.max.apply(null, this.yt.map((v) => c.measureText(fy(v)).width).concat(0));
    this.x0 = Math.max(o.left || 44, Math.ceil(widest) + 24) + 0.5; this.x1 = s.w - (o.right || 8) - 0.5;
    if (this.x1 - this.x0 < 20 || this.y1 - this.y0 < 12) { this.ok = false; return; }
    this.xt = niceTicks(o.x[0], o.x[1], clamp(Math.floor((this.x1 - this.x0) / 48), 2, 6));
    c.fillStyle = tok('plot-bg'); c.fillRect(this.x0, this.y0, this.x1 - this.x0, this.y1 - this.y0);
    c.save(); c.beginPath(); c.rect(this.x0, this.y0, this.x1 - this.x0, this.y1 - this.y0); c.clip();
  }
  X(v) { return this.x0 + (v - this.o.x[0]) / (this.o.x[1] - this.o.x[0]) * (this.x1 - this.x0); }
  Y(v) { return this.y1 - (v - this.o.y[0]) / (this.o.y[1] - this.o.y[0]) * (this.y1 - this.y0); }
  /* a line with gaps where a value is missing, or where more than `gap` in x is jumped */
  line(xs, ys, colour, width, dash) {
    const c = this.ctx; let pen = false;
    c.strokeStyle = colour || tok('plot-ink'); c.lineWidth = width || 1.5; c.lineJoin = 'round'; c.lineCap = 'butt'; c.setLineDash(dash || []);
    c.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const y = ys[i];
      if (y === null || y === undefined || y !== y) { pen = false; continue; }
      if (pen) c.lineTo(this.X(xs[i]), this.Y(y)); else c.moveTo(this.X(xs[i]), this.Y(y));
      pen = true;
    }
    c.stroke(); c.setLineDash([]);
  }
  dots(xs, ys, r) {
    const c = this.ctx, st = Math.max(1, Math.ceil(xs.length / 400));
    c.fillStyle = tok('plot-ink-2'); c.beginPath();
    for (let i = 0; i < xs.length; i += st) { const y = ys[i]; if (!isNum(y)) continue; const X = this.X(xs[i]), Y = this.Y(y); c.moveTo(X + r, Y); c.arc(X, Y, r, 0, 2 * Math.PI); }
    c.fill();
  }
  rule(v, across, dash, colour) {
    const c = this.ctx, p = Math.round(across ? this.Y(v) : this.X(v)) + 0.5;
    c.strokeStyle = colour || tok('plot-zero'); c.lineWidth = 1; c.lineCap = 'butt'; c.setLineDash(dash || [3, 3]);
    c.beginPath();
    if (across) { c.moveTo(this.x0, p); c.lineTo(this.x1, p); } else { c.moveTo(p, this.y0); c.lineTo(p, this.y1); }
    c.stroke(); c.setLineDash([]);
  }
  text(x, y, s, align, colour, weight, size) {
    const c = this.ctx;
    c.font = FONT(size || 12, weight); c.textAlign = align || 'left'; c.textBaseline = 'alphabetic'; c.fillStyle = colour || tok('plot-text'); c.fillText(s, x, y);
  }
  done() {
    const c = this.ctx, o = this.o, fx = o.xFmt || tickText(this.xt), fy = o.yFmt || tickText(this.yt);
    c.restore();
    c.strokeStyle = tok('plot-frame'); c.lineWidth = 1; c.setLineDash([]); c.beginPath();
    this.xt.forEach((v) => {
      const xx = this.X(v); if (xx < this.x0 - 0.6 || xx > this.x1 + 0.6) return;
      const x = Math.round(xx - 0.5) + 0.5;            // the frame lies on half pixels: a tick at its edge stays on it
      c.moveTo(x, this.y1); c.lineTo(x, this.y1 - 4); c.moveTo(x, this.y0); c.lineTo(x, this.y0 + 4);
      this.text(x, this.y1 + 15, fx(v), 'center');
    });
    this.yt.forEach((v) => {
      const yy = this.Y(v); if (yy < this.y0 - 0.6 || yy > this.y1 + 0.6) return;
      const y = Math.round(yy - 0.5) + 0.5;
      c.moveTo(this.x0, y); c.lineTo(this.x0 + 4, y); c.moveTo(this.x1, y); c.lineTo(this.x1 - 4, y);
      this.text(this.x0 - 6, y + 4, fy(v), 'right');
    });
    c.stroke();
    c.strokeRect(this.x0, this.y0, this.x1 - this.x0, this.y1 - this.y0);
    this.text((this.x0 + this.x1) / 2, this.h - 4, o.xTitle, 'center');
    /* a title longer than the plot is high keeps its unit only: "Speed (px/frame)" -> "px/frame" */
    let yt = o.yTitle || '';
    c.font = FONT(12);
    if (c.measureText(yt).width > this.y1 - this.y0 + 24) { const m = /\(([^)]*)\)\s*$/.exec(yt); if (m) yt = m[1]; }
    c.save(); c.translate(11, (this.y0 + this.y1) / 2); c.rotate(-Math.PI / 2); this.text(0, 0, yt, 'center'); c.restore();
    $(this.name + '-canvas')._plot = this;
  }
  /* the present frame, in every plot with a time axis */
  now(colour) { this.timed = true; this.rule(S.frame * timeUnit().f, false, [2, 3], colour); }
}
function tickText(ticks) {
  let st = Infinity;
  for (let i = 1; i < ticks.length; i++) st = Math.min(st, Math.abs(ticks[i] - ticks[i - 1]));
  const d = st < Infinity ? digitsLeast(Number(st.toPrecision(6)), 6) : ticks.length ? digitsLeast(Number(ticks[0].toPrecision(6)), 6) : 0;
  return (v) => fmt(v, d);
}
/* Powers of ten go into the title when every label would need more than two decimals. */
function tenFor(range) {
  const st = nice125(range / 5 * 0.999);
  if (st >= 0.0099 && range < 1e5) return { f: 1, e: 0 };
  const e = 3 * Math.floor(Math.log10(Math.max(range, 1e-30)) / 3 + 1e-9);
  return { f: Math.pow(10, -e), e: e };
}
const withTen = (t, unit) => (t.e ? tenTo(t.e) + ' ' : '') + unit;
function timeRange() { const f = S.P.used_frames, u = timeUnit(); return [f[0] * u.f, Math.max(f[0] + 1, f[f.length - 1]) * u.f]; }

/* Clicking a plot with a time axis moves the frame. */
function wirePlot(name) {
  $(name + '-canvas').addEventListener('click', function (e) {
    const p = this._plot;
    if (!p || !p.timed) return;
    const b = this.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    if (x < p.x0 - 4 || x > p.x1 + 4) return;
    const v = (p.o.x[0] + (x - p.x0) / (p.x1 - p.x0) * (p.o.x[1] - p.o.x[0])) / timeUnit().f;
    if (name === 'plot-kymograph') pickTrack(v, p, y);
    pausePlay(); setFrame(v);
  });
}
/* Plots that carry the mark of the present frame follow it; others stand. */
const drawTimePlots = perFrame(function () {
  if (!resultHere()) return;
  if (S.sel && !$('inspector').hidden) drawInspector();
  if (!$('dock').hidden && !S.dockFolded) drawDockPlots(true);
});

/* ======================================================================
 * 11  Opening, the first look, running: what the server is doing
 * ====================================================================== */
let pollTimer = 0, seenVersion = -1;
function poll(ms) { if (S.readonly) return; clearTimeout(pollTimer); pollTimer = setTimeout(readProgress, ms); }
async function readProgress() {
  let j;
  try { j = await call('progress'); } catch (e) { poll(S.offline ? 2000 : 4000); return; }
  const was = S.job, ended = was && was.busy && !j.busy;
  S.job = j;
  if (j.busy) showJob(j);
  if (ended || (seenVersion >= 0 && j.version !== seenVersion && !j.busy)) { seenVersion = j.version; await refreshState(); jobEnded(j, was || j); } else seenVersion = j.version;
  renderRun(); renderFound();
  poll(j.busy ? 300 : 4000);
}
async function refreshState() {
  let st;
  try { st = await call('state'); } catch (e) { if (!S.offline) jobLine({ mark: 'error', text: esc(e.message) }); return; }
  await takeState(st);
}
async function takeState(st) {
  const fresh = !S.movie || !st.movie || S.movie.id !== st.movie.id;
  if (fresh) forgetMovie();
  S.version = st.version || S.version; S.movie = st.movie; S.look = st.look || null; S.job = st.job || S.job;
  if (S.job && isNum(S.job.version)) seenVersion = S.job.version;
  S.saveDir = st.save_dir || ''; S.recent = st.recent || []; S.startDir = st.start_dir || '';
  takeSettings(st);
  if (fresh && S.movie) openView();
  if (!S.movie) { renderAll(); return; }
  if (!S.look && S.view === 'prepared') S.view = 'original'; else if (S.look && S.viewWaits) { S.view = 'prepared'; S.viewWaits = false; }
  if (!setFrame.placed && S.look) { setFrame.placed = true; S.frame = clamp(isNum(S.used.first) ? S.used.first : 0, 0, S.movie.n_frames - 1); }
  if (S.result && (!S.P || S.P.id !== S.result.id)) {
    try { takeResult(await call('result')); } catch (e) { if (!S.offline) notice('notices-analysis', 'error', esc(e.message)); }
  } else if (!S.result) dropResult();
  renderAll(); Frames.ahead(); sendSoon(0);
}
function forgetMovie() {
  pausePlay(); Frames.clear(); Previews.clear(); dropResult();
  S.dirty = {}; S.frame = 0; S.zoom = null; S.sel = 0; S.line = null; S.kymo = null; S.names = {}; S.ratio = [0, 0]; S.dismissed = {}; S.overlay = 'found'; S.tab = '';
  S.view = 'prepared'; S.viewWaits = true; S.boxDraft = null; S.compare = null; S.drawing = false; setFrame.placed = false;
  for (const n in R) R[n].error = '';
  ['notices-preprocess', 'notices-analysis', 'dock-notices'].forEach((id) => { $(id).textContent = ''; });
}
/* After a reload of the same movie: frame, zoom, stage, selection as they were. */
function openView() {
  const v = stored(window.sessionStorage, VIEW);
  if (v.movie === movieKey() && v.id === S.movie.id) {
    S.frame = clamp(v.frame || 0, 0, S.movie.n_frames - 1); setFrame.placed = true;
    S.view = v.view || 'prepared'; S.viewWaits = false; S.zoom = v.zoom || null; S.tab = v.tab || ''; S.wantSel = v.sel || 0; S.line = v.line || null; S.names = v.names || {};
    S.sort = v.sort || S.sort; S.ratio = v.ratio || S.ratio; S.dismissed = v.dismissed || {}; S.wantOverlay = v.overlay;
    if (v.stage) setStage(v.stage, true);
  } else {
    S.names = (prefs.names || {})[S.movie.name] || {};
    setStage('preprocess', true);
  }
}
function takeResult(P) {
  S.P = P; decoded.clear();
  S.byId = new Map();
  (P.steps || []).forEach((s) => S.byId.set(s.id, s));
  if (P.domains) P.domains.list.forEach((s) => S.byId.set(s.id, s));
  S.overlay = S.wantOverlay || 'result'; S.wantOverlay = null;
  if (S.sel && !stepById(S.sel)) S.sel = 0;
  if (S.wantSel) { S.sel = stepById(S.wantSel) ? S.wantSel : 0; S.wantSel = 0; }
  const tabs = P.kind === 'domains' ? ['coverage', 'overview', 'directions', 'export'] : ['overview', 'steps', 'checkline', 'directions', 'export'];
  if (tabs.indexOf(S.tab) < 0) S.tab = tabs[0];
  S.kymo = null; stepRows.made = null;
  if (['direction', 'quality'].indexOf(S.colour) >= 0 && P.kind === 'domains') S.colour = 'speed';
  if (S.landMeasured) { S.landMeasured = false; setTimeout(landOnMeasured, 0); }
}
/* After a run: a frame at the ends of the range has no point speeds (their window is cut short); go to the nearest that has. */
function landOnMeasured() {
  const P = S.P, f = P && P.used_frames;
  if (!f || !f.length || P.domains) return;
  const any = (i) => { const fr = resultFrame(i); if (!fr || !fr.v) return false; for (let k = 0; k < fr.v.length; k++) if (fr.v[k] === fr.v[k]) return true; return false; };
  if (indexOfFrame(f, S.frame) < 0 || any(S.frame)) return;
  const k0 = clamp(lowerBound(f, S.frame), 0, f.length - 1);
  for (let d = 1; d < f.length; d++) for (const k of [k0 + d, k0 - d]) if (k >= 0 && k < f.length && any(f[k])) return setFrame(f[k]);
}
function dropResult() { S.P = null; S.byId = null; S.kymo = null; decoded.clear(); S.sel = 0; S.hover = 0; stepRows.made = null; }

function showJob(j) {
  const left = isNum(j.seconds_left) && j.seconds_left > 0 ? DOT + 'about ' + roughly(j.seconds_left) + ' left' : '';
  const count = isNum(j.done) && isNum(j.total) && j.total > 0;
  const what = S.movie && j.job === 'run' ? ' frames' : '';
  let text = esc(j.stage || 'Working');
  if (j.job === 'run' && count) text += ', <b>' + fmt(j.done) + '</b> of ' + fmt(j.total) + what;
  jobLine({ text: text + left, value: j.fraction, stop: true });
}
function jobLine(o) {
  const mark = $('job-mark'), bar = $('job-progress');
  show(mark, !!o.mark); toggle(mark, 'status__mark--warn', o.mark === 'warn');
  show(bar, 'value' in o); if ('value' in o) setProgress(bar, o.value);
  setHTML($('job-text'), o.text || '');
  show($('job-stop'), !!o.stop);
}
function setProgress(bar, v) {
  toggle(bar, 'is-indeterminate', !isNum(v));
  if (isNum(v)) { setVar(bar, '--value', clamp(v, 0, 1).toFixed(3)); setAttr(bar, 'aria-valuenow', Math.round(100 * clamp(v, 0, 1))); } else bar.removeAttribute('aria-valuenow');
}
function jobEnded(j, was) {
  const kind = j.job || was.job;
  if (j.error) {
    jobLine({ mark: 'error', text: kind === 'run' ? 'The movie was not measured' : 'Not opened' });
    if (kind === 'run') notice('notices-analysis', 'error', esc(j.error)); else openDialog(j.error);
    return;
  }
  if (j.stopped) {
    const at = isNum(was.done) && isNum(was.total) && kind === 'run' ? ' after ' + fmt(was.done) + ' of ' + fmt(was.total) + ' frames' : '';
    S.stopped = kind === 'run';
    jobLine({ text: 'Stopped' + at }); renderRun(); return;
  }
  S.stopped = false;
  if (kind === 'run') {
    if (S.result) jobLine({ text: measuredText(S.result.frames, S.result.seconds) });
    if (!prefs.ranOnce && !rowsOf('follow').some((n) => S.changed.indexOf(n) >= 0)) { prefs.ranOnce = true; foldSection('follow', false); }
    $('notices-analysis').textContent = '';
    renderNotes();
  } else if (S.look) jobLine({ text: S.movie && S.movie.source === 'demo' ? 'Demo movie. Open your own with Ctrl O, or drop a file on the window.' : 'First look done in <b>' + duration(S.look.seconds) + '</b>' });
}
const measuredText = (n, s) => 'Measured ' + fmt(n) + ' frames in <b>' + duration(s) + '</b>';

async function startRun() {
  if (S.readonly || !S.movie || (S.job && S.job.busy)) return;
  S.landMeasured = true;
  clearTimeout(sendTimer);
  const set = {}; toSend().forEach((n) => { set[n] = S.dirty[n]; delete S.dirty[n]; });
  S.stopped = false; $('notices-analysis').textContent = '';
  try {
    await call('run', { settings: set });
    S.job = { busy: true, job: 'run', stage: 'Starting', done: null, total: null, fraction: 0, seconds: 0, seconds_left: null, error: null, stopped: false, version: seenVersion };
    showJob(S.job); renderRun(); poll(100);
  } catch (e) {
    if (e.body && e.body.setting && R[e.body.setting]) refused(e, set, ''); else if (!S.offline) notice('notices-analysis', 'error', esc(e.message));
    renderSettings(); renderRun();
  }
}
async function stopJob() {
  $('stop-button').disabled = true;
  try { await call('cancel', {}); } catch (e) { /* the progress line tells */ }
  poll(50);
}
function renderRun() {
  const b = $('run-button'), j = S.job, running = !!(j && j.busy && j.job === 'run'), other = !!(j && j.busy && !running);
  show(b, !running); show($('run-progress'), running); show($('stop-button'), running);
  if (!running) $('stop-button').disabled = false;
  const n = S.usedFrames || 0;
  if (running) {
    setProgress($('run-progress'), j.fraction);
    const count = isNum(j.done) && isNum(j.total) && j.total > 0 ? DOT + fmt(j.done) + ' of ' + fmt(j.total) + ' frames' : '';
    setHTML($('run-progress').querySelector('.progress__text'), '<b>' + esc(j.stage || 'Starting') + '</b>' + count);
    setText($('run-note'), 'Settings can be changed; they count for the next run.');
  } else if (S.result && S.P) {
    setText(b, 'Measure again');
    const ok = upToDate();
    b.className = 'btn ' + (ok ? 'btn--tall' : 'btn--primary') + ' btn--grow';
    setText($('run-note'), S.stopped ? 'Stopped. The earlier results are kept.' : ok ? 'Results are up to date with these settings.' : 'The results below the image are from earlier settings.');
  } else {
    setText(b, 'Measure the whole movie'); b.className = 'btn btn--primary btn--grow';
    setText($('run-note'), n && S.look ? fmt(n) + ' frames' + (S.estimate ? ', about ' + roughly(S.estimate) : '') : '');
  }
  b.disabled = !S.movie || other || !S.look;
  $('continue-button').disabled = !S.movie;
  $('save-button').disabled = !S.P;
}
/* Results from earlier settings stay, marked. */
function renderStale() {
  const stale = !!(S.P && S.result && !S.result.up_to_date), box = $('dock-notices'), since = (S.result && S.result.changed_since) || [];
  toggle($('dock'), 'is-stale', stale);
  const key = stale ? since.join() : '';
  if (box._key === key && !!box.firstChild === stale) return;
  box._key = key; box.textContent = '';
  if (!stale) return;
  const names = since.filter((n, i) => n !== 'crop_box' || since.indexOf('crop') < 0).map(labelOf), n = names.length;
  const list = n > 3 ? names.slice(0, 2).join(', ') + ' and ' + (n - 2) + ' more have' : n > 1 ? names.slice(0, -1).join(', ') + ' and ' + names[n - 1] + ' have' : n ? names[0] + ' has' : '';
  const el = fromTemplate('tpl-notice');
  el.querySelector('.notice__text').innerHTML = 'These results were made with earlier settings.' + (list ? ' <span class="notice__detail">' + esc(list) + ' changed since.</span>' : '');
  const x = el.querySelector('.notice__dismiss'); if (x) x.remove();
  el.querySelector('.notice__action').addEventListener('click', startRun);
  box.appendChild(el);
}

/* ---- notices --------------------------------------------------------------- */
function notice(where, level, html, action, onDismiss) {
  const box = $(where), el = fromTemplate('tpl-notice-error');
  if (level !== 'error') { el.classList.remove('notice--error'); el.classList.add(level === 'warning' || level === 'warn' ? 'notice--warn' : 'notice--plain'); el.setAttribute('role', 'status'); }
  el.querySelector('.notice__text').innerHTML = html;
  const b = el.querySelector('.notice__action');
  if (action) { b.textContent = action.text; b.addEventListener('click', () => { action.run(); if (!action.stay) el.remove(); }); } else b.remove();
  el.querySelector('.notice__dismiss').addEventListener('click', () => { el.remove(); if (onDismiss) onDismiss(); });
  if (level === 'error') Array.from(box.children).forEach((c) => { if (c.classList.contains('notice--error')) c.remove(); });
  box.appendChild(el);
  return el;
}
/* What the run has to say: warnings above the settings, with their remedy. */
function renderNotes() {
  const box = $('notices-analysis');
  $$('.notice', box).forEach((n) => { if (n._note) n.remove(); });
  if (!S.P) return;
  let shown = 0;
  (S.P.notes || []).forEach(function (n, i) {
    const key = S.P.id + '.' + i;
    if (n.level !== 'warning' || S.dismissed[key] || shown >= 2) return;
    shown++;
    let action = null;
    if (!S.readonly && n.setting && n.value !== null && n.value !== undefined && R[n.setting]) action = { text: 'Set it to ' + spoken(n.setting, n.value), run: () => { change(n.setting, n.value); S.dismissed[key] = 1; } };
    else if (isNum(n.frame)) action = { text: 'Show such a frame', stay: true, run: () => setFrame(n.frame) };
    notice('notices-analysis', 'warning', esc(n.text), action, () => { S.dismissed[key] = 1; saveView(); })._note = true;
  });
}

/* ---- first look ------------------------------------------------------------- */
function renderFound() {
  const L = S.look, j = S.job, busy = !!(j && j.busy && j.job !== 'run');
  show($('found-busy'), busy);
  if (busy) {
    setProgress($('look-progress'), j.fraction);
    const opening = /read/i.test(j.stage || '') || (!S.movie && j.job === 'open');
    setHTML($('found-text'), opening ? 'Reading ' + esc(j.name || 'the movie') + '…' : 'Looking at ' + (isNum(j.total) && j.total > 0 ? fmt(j.total) + ' of ' : '') + (S.movie ? fmt(S.movie.n_frames) + ' ' : 'the ') + 'frames: image type, usable frames, noise, movement of the picture.');
    wellNote(S.movie && !opening ? '' : opening && !S.movie ? 'Reading the movie…' : '');
    return;
  }
  wellNote('');
  setHTML($('found-text'), L ? esc((L.sentences || []).slice(0, 4).join(' ')) : S.movie ? 'The first look was stopped. It runs when settings are changed or the movie is measured.' : '');
  setText($('frames-reason'), L ? L.frames_why || '' : ''); setText($('size-note'), L ? L.size_note || '' : ''); setText($('still-readout'), L ? L.still_text || '' : '');
  const facts = (L && L.facts) || [], more = ((L && L.sentences) || []).slice(4).concat((L && L.more) || []);
  setHTML($('measured-facts'), facts.map((f) => '<dt>' + esc(f.label) + '</dt><dd>' + esc(String(f.text).replace(/-(?=\d)/g, MINUS)) + (f.unit ? ' ' + unitSpan(esc(f.unit)) : '') + '</dd>').join('')
    + (more.length ? '<div class="facts__rule"></div>' : '') + more.map((s) => '<div class="facts__head">' + esc(s) + '</div>').join(''));
  setText($('more-measured-count'), facts.length ? facts.length + ' numbers' : '');
  show($('sec-measured'), facts.length > 0);
}

/* ======================================================================
 * 12  The results dock
 * ====================================================================== */
const DOCK_TABS = { coverage: ['domains'], overview: 0, steps: ['height', 'lines'], checkline: ['height', 'lines'], directions: 0, export: 0 };
function renderDock() {
  const on = !!resultHere();
  if ($('dock').hidden === on) { show($('dock'), on); drawStage(); }
  if (!on) return;
  const kind = S.P.kind;
  $$('.dtab').forEach(function (b) {
    const t = b.dataset.tab, here = !DOCK_TABS[t] || DOCK_TABS[t].indexOf(kind) >= 0, sel = t === S.tab;
    show(b, here); setAttr(b, 'aria-selected', sel); b.tabIndex = sel ? 0 : -1; show($('dock-' + t), here && sel);
  });
  setAttr($('dock-collapse'), 'aria-expanded', !S.dockFolded); setText($('dock-collapse'), S.dockFolded ? 'Show' : 'Hide'); toggle($('dock'), 'is-collapsed', S.dockFolded);
  renderDockBar(); renderStale();
  if (S.dockFolded) return;
  ({ overview: renderOverview, steps: renderSteps, checkline: renderCheckline, directions: renderDirections, coverage: renderCoverage, export: renderExport })[S.tab]();
  drawDockPlots();
}
function renderDockBar() {
  if (!S.P) return;
  const t = S.tab, u = lengthUnit(S.line ? Math.hypot(S.line[2] - S.line[0], S.line[3] - S.line[1]) : 1);
  let s = '';
  if (t === 'checkline' && S.line && !S.lineDraft) s = 'A to B, ' + fmt(Math.hypot(S.line[2] - S.line[0], S.line[3] - S.line[1]) * u.f, u.digits) + ' ' + u.text;
  if (t === 'directions' && !isDomains()) { const n = S.P.steps.filter((x) => x.family).length; s = plural(n, 'step') + ' in ' + (S.P.families.length === 1 ? '1 family' : S.P.families.length + ' families'); }
  setText($('dock-summary'), s);
  const table = !S.dockFolded && ['steps', 'directions', 'coverage'].indexOf(t) >= 0;
  show($('table-copy'), table); show($('table-csv'), table && (!S.readonly || !!csvOf(t)));
  show($('checkline-draw'), !S.dockFolded && t === 'checkline' && !S.readonly);
  setText($('checkline-draw'), S.drawing ? 'Drag on the image' : 'Draw a line'); setAttr($('checkline-draw'), 'aria-pressed', S.drawing);
}
function setTab(t) { if (S.tab === t && !S.dockFolded) return; S.tab = t; if (S.dockFolded) foldDock(false); if (t !== 'checkline') setDrawing(false); renderDock(); drawStage(); saveView(); if (t === 'checkline' && S.line && !S.kymo) askKymograph(); }
function foldDock(on) { S.dockFolded = on; prefs.dockFolded = on; savePrefs(); renderDock(); drawStage(); }
function drawDockPlots(timeOnly) {
  if (!resultHere() || S.dockFolded) return;
  if (S.tab === 'coverage') { drawCoverage(); drawFront(); drawCount(); }
  else if (S.tab === 'checkline') drawKymograph();
  else if (S.tab === 'overview') { if (!timeOnly || isDomains()) drawHistogram(); }
  else if (S.tab === 'directions' && !timeOnly) drawPolar();
}
const factRows = (list) => list.map((p) => (p === '-' ? '<div class="facts__rule"></div>' : '<dt>' + p[0] + '</dt><dd>' + p[1] + '</dd>')).join('');

/* ---- Overview ---------------------------------------------------------------- */
function renderOverview() {
  const P = S.P, m = P.summary || {}, u = speedUnit();
  setText($('overview-sentence'), units().nm || units().dt || (!P.domains && m.template) ? calibratedSentence() : m.sentence || '');
  const f = [];
  if (P.domains) {
    const d = P.domains.summary;
    f.push(['Coverage', percent(d.coverage_first) + ' → ' + percent(d.coverage_last)]);   // the frames are in the sentence above
    if (isNum(d.front_speed)) { const p = speedPair(d.front_speed, d.front_speed_spread); f.push(['Mean front speed', p.v + ' ± ' + p.se + ' ' + unitSpan(p.unit)]); }
    if (isNum(d.front_speed_median)) f.push(['Median front speed', fmt(d.front_speed_median * u.f, digitsFor(d.front_speed_spread * u.f, u.cap)) + ' ' + unitSpan(u.text)]);
    f.push('-', ['Domains', fmt(d.domains_first) + ' → ' + fmt(d.domains_last)], ['Appeared', fmt(d.n_appeared)], ['Merged', fmt(d.n_merged)]);
    if (isNum(d.n_vanished)) f.push(['Vanished', fmt(d.n_vanished)]);
    if (isNum(d.growth_by_fastest_5pct)) f.push(['Growth by the fastest 5' + NNBSP + '%', percent(d.growth_by_fastest_5pct)]);
  } else {
    const st = (n) => fmt(n || 0) + ' ' + unitSpan(n === 1 ? 'step' : 'steps');
    f.push(['Retreating', st(m.n_retreating)], ['Advancing', st(m.n_advancing)], ['Below limit', st(m.n_below)], ['Without a speed', st(m.n_without)], '-');
    const fl = P.floor && P.floor.value;
    f.push(['Limit', isNum(fl) ? fmt(fl * u.f, digitsFor(fl * u.f, u.cap)) + ' ' + unitSpan(u.text) : unitSpan('not known')]);
    if (isNum(m.speed_median)) f.push(['Median speed', fmt(m.speed_median * u.f, digitsFor((fl || Math.abs(m.speed_median)) * u.f, u.cap)) + ' ' + unitSpan(u.text)]);
  }
  const info = (P.notes || []).filter((n) => n.level !== 'warning').map((n) => n.text);
  setHTML($('overview-facts'), factRows(f) + (info.length ? '<div class="facts__rule"></div>' : '') + info.map((t) => '<div class="facts__head dcol__note">' + esc(t) + '</div>').join(''));
  $$('input', $('colour-by')).forEach(function (x) {
    x.checked = x.value === S.colour;
    show(x.parentNode, !P.domains || ['speed', 'each'].indexOf(x.value) >= 0);
    if (x.value === 'each') setText(x.nextElementSibling, P.domains ? 'Each domain' : 'Each edge');
  });
  $('show-unmeasured').checked = S.showUnmeasured; $('dim-image').checked = S.dim;
}
/* The server's sentence is in px per frame; with a calibration it is said again in nm/s. */
function calibratedSentence() {
  const P = S.P, m = P.summary || {}, u = speedUnit();
  if (P.domains) {
    const d = P.domains.summary, first = P.used_frames.length;
    return 'The coverage rises from ' + percent(d.coverage_first) + ' to ' + percent(d.coverage_last) + ' in ' + fmt(first) + ' frames.' + (isNum(d.front_speed) ? ' The fronts advance at ' + sig(d.front_speed * u.f) + ' ' + u.text + ' on average.' : '');
  }
  /* the server writes the sentence with {0}, {1} for its speeds (px per frame in `values`) and {unit}: said again in the units in force */
  if (typeof m.template === 'string' && Array.isArray(m.values)) {
    return m.template.replace(/\{(\d+)\}/g, (q, k) => (isNum(m.values[+k]) ? sig(m.values[+k] * u.f, (m.digits || [])[+k] || 2) : DASH)).replace(/\{unit\}/g, u.text);
  }
  return m.sentence || '';
}
/* Percentile of values with weights (p 0 to 100). */
function weightedPercentile(v, w, p) {
  const k = v.map((x, i) => i).filter((i) => isNum(v[i]) && w[i] > 0).sort((a, b) => v[a] - v[b]);
  if (!k.length) return NaN;
  const tot = k.reduce((z, i) => z + w[i], 0);
  let c = 0;
  for (const i of k) { c += w[i]; if (c >= tot * p / 100) return v[i]; }
  return v[k[k.length - 1]];
}
/* Steps whose speed means something, weighted by length x frames seen: long, well-followed steps decide the scales,
 * not short pieces the follower took across other edges. */
function trustedSteps() {
  return S.P.steps.filter((q) => isNum(q.speed) && q.sense !== 'no speed' && judged(q).q !== 'Poor')
    .map((q) => ({ s: q, w: Math.max(1, q.length || 1) * Math.max(1, q.n || 1) }));
}
function drawHistogram() {
  const P = S.P, u = speedUnit(), dom = !!P.domains;
  let v;
  if (dom) { const fr = resultFrame(S.frame); v = fr && fr.v ? Array.from(fr.v).filter(isNum).map((x) => x * u.f) : []; } else v = P.steps.filter((s) => isNum(s.speed)).map((s) => s.speed * u.f);
  setText($('plot-speeds-title'), dom ? 'Front speed along the outlines' : 'Step speeds');
  if (!v.length) { setText($('plot-speeds-note'), dom ? 'no speeds in this frame' : 'no step has a speed'); surface($('plot-speeds-canvas'), $('plot-speeds-box')); return; }
  const fl = !dom && P.floor && isNum(P.floor.value) ? P.floor.value * u.f : 0;
  /* lines: the 2nd to 98th percentile of the trusted steps weighted by length x frames; domains: 5th to 95th.
   * A few fast or badly followed steps would squeeze the rest into one bar; they are counted in the note. */
  let lo, hi;
  if (dom) { lo = Math.min(percentile(v, 5), 0, -fl * 1.2); hi = Math.max(percentile(v, 95), 0, fl * 1.2); } else {
    /* the quartiles (weighted by length x frames) and three times their distance beyond: robust against the long tails */
    const T = trustedSteps(), tv = T.map((q) => q.s.speed * u.f), tw = T.map((q) => q.w);
    const q1 = T.length ? weightedPercentile(tv, tw, 25) : percentile(v, 25), q3 = T.length ? weightedPercentile(tv, tw, 75) : percentile(v, 75), iqr = Math.max(q3 - q1, fl);
    lo = Math.min(Math.max(q1 - 3 * iqr, Math.min.apply(null, v)), 0, -fl * 3);
    hi = Math.max(Math.min(q3 + 3 * iqr, Math.max.apply(null, v)), 0, fl * 3);
  }
  if (!(hi - lo > 0)) hi = lo + 1;
  const st = nice125((hi - lo) / 24), a = Math.floor(lo / st + 1e-9), b = Math.ceil(hi / st - 1e-9), n = new Array(b - a).fill(0);
  let off = 0;
  v.forEach((x) => { const k = Math.floor(x / st + 1e-9) - a; if (k >= 0 && k < n.length) n[k]++; else off++; });
  const share = dom, total = v.length, top = Math.max.apply(null, n) * (share ? 100 / total : 1), t = tenFor((b - a) * st);
  const p = new Plot('plot-speeds', { x: [a * st * t.f, b * st * t.f], y: [0, top * 1.12], xTitle: 'Speed (' + withTen(t, u.text) + ')', yTitle: share ? 'Share (%)' : 'Steps', left: 40, yTicks: niceTicks(0, top * 1.12, 4).filter((q) => share || q === Math.round(q)) });
  setText($('plot-speeds-note'), (dom ? 'frame ' + S.frame : plural(total, 'step') + ' with a speed') + (off ? ', ' + off + ' off the scale' : ''));
  if (!p.ok) return;
  const c = p.ctx, vm = scaleMax().shown;
  if (fl) { c.fillStyle = tok('plot-band'); c.fillRect(p.X(-fl * t.f), p.y0, p.X(fl * t.f) - p.X(-fl * t.f), p.y1 - p.y0); }
  n.forEach(function (q, i) {
    if (!q) return;
    const x0 = p.X((a + i) * st * t.f), x1 = p.X((a + i + 1) * st * t.f), y = p.Y(q * (share ? 100 / total : 1));
    c.fillStyle = polar((a + i + 0.5) * st / vm); c.fillRect(x0 + 0.5, y, Math.max(0.5, x1 - x0 - 1), p.y1 - y);
  });
  p.rule(0, false);
  if (fl) { const left = p.X(-fl * t.f) - p.x0 > 70; p.text(left ? p.X(-fl * t.f) - 5 : p.X(fl * t.f) + 5, p.y0 + 14, 'below limit', left ? 'right' : 'left'); }
  p.done();
}

/* ---- Steps ------------------------------------------------------------------- */
const rowOf = (id) => (id && stepRows.map ? stepRows.map.get(id) : null);
const stepRows = { made: null, map: null };
function columnDigits(list, get, f, cap) { const e = list.map((s) => get(s)).filter((x) => isNum(x) && x > 0).map((x) => x * f); return e.length ? digitsFor(median(e), cap) : Math.min(cap, 4); }
function stepColumns() {
  const P = S.P, u = speedUnit(), l = lengthUnit(Math.max.apply(null, P.steps.map((s) => s.length || 0).concat(1)));
  return { u: u, l: l, d: columnDigits(P.steps, (s) => s.se, u.f, u.cap) };
}
function renderSteps() {
  const P = S.P, c = stepColumns(), key = P.id + '|' + c.u.text + c.u.f + c.l.text + c.l.f;
  const head = (k, t) => setText($('steps-table').querySelector('th[data-col="' + k + '"] .th__sort'), t);
  head('speed', 'Speed (' + c.u.text + ')'); head('length', 'Length (' + c.l.text + ')');
  if (stepRows.made !== key) {
    stepRows.made = key; stepRows.map = new Map();
    const body = $('steps-body'), part = doc.createDocumentFragment();
    body.textContent = '';
    P.steps.forEach(function (s) {
      const tr = fromTemplate('tpl-step-row'), cell = (k) => tr.querySelector('[data-col="' + k + '"]');
      tr.dataset.step = s.id;
      setAttr(tr, 'aria-selected', s.id === S.sel);
      cell('id').textContent = s.id; cell('heading').textContent = isNum(s.heading) ? String(Math.round(s.heading) % 360) : DASH;
      const none = !isNum(s.speed), below = s.sense === 'below limit';
      if (below) cell('speed').innerHTML = '<span class="dim">below limit</span>'; else cell('speed').textContent = none ? DASH : fmt(s.speed * c.u.f, c.d);
      cell('se').textContent = none ? DASH : smallError(s.se * c.u.f, c.d);
      cell('frames').textContent = s.first + DASH + s.last; cell('n').textContent = fmt(s.n); cell('length').textContent = fmt(s.length * c.l.f, c.l.digits);
      const jq = judged(s);
      cell('quality').innerHTML = esc(jq.q) + (jq.short ? ' <span class="dim">· ' + esc(lowerFirst(jq.short)) + '</span>' : '');
      if (jq.long) cell('quality').title = jq.q + ' · ' + lowerFirst(jq.long);
      if (none) tr.classList.add('is-muted');
      stepRows.map.set(s.id, tr); part.appendChild(tr);
    });
    body.appendChild(part);
    stepRows.order = '';
  }
  sortSteps(); rovingRow(); renderStepsFoot();
}
/* Quality and its reason as the page says them: speeds in the units in force with U+2212, the share of frames
 * counted over the frames used (the server counts every frame of the range, also those left out).
 * Returns { q, long, short }: the word, the reason in full, and the reason short enough for a table cell. */
function judged(s) {
  const u = speedUnit(), key = S.P.id + '|' + u.f + '|' + u.text;
  if (!judged.cache || judged.cache.key !== key) judged.cache = { key: key, m: new Map() };
  let j = judged.cache.m.get(s.id);
  if (j) return j;
  const d = isNum(s.se) ? clamp(digitsFor(s.se * u.f, u.cap), 0, u.cap) : u.cap;
  const sp = (v) => (isNum(v) ? (v > 0 && Number(fmt(v * u.f, d).replace(MINUS, '-')) !== 0 ? '+' : '') + fmt(v * u.f, d) : DASH);
  const notes = [], long = [], short = [];
  { let depth = 0, cur = ''; const r = String(s.reason || '');      // split at '; ' outside brackets
    for (let i = 0; i < r.length; i++) { const ch = r[i]; if (ch === '(') depth++; else if (ch === ')') depth = Math.max(0, depth - 1);
      if (!depth && ch === ';' && r[i + 1] === ' ') { notes.push(cur); cur = ''; i++; } else cur += ch; }
    if (cur) notes.push(cur); }
  notes.forEach(function (n) {
    let m = /^does not move evenly: .* up to frame (\d+), .* after$/.exec(n);
    if (m && isNum(s.speed_early) && isNum(s.speed_late)) {
      long.push('does not move evenly: ' + sp(s.speed_early) + ' ' + u.text + ' up to frame ' + m[1] + ', ' + sp(s.speed_late) + ' after');
      short.push(sp(s.speed_early) + ' → ' + sp(s.speed_late) + ' at frame ' + m[1]);
      return;
    }
    m = /^seen in only (\d+) % of frames (\d+) to (\d+)$/.exec(n);
    if (m) {
      const f = S.P.used_frames, a = +m[2], b = +m[3], all = lowerBound(f, b + 1) - lowerBound(f, a), share = all > 0 ? Math.min(1, s.n / all) : 1;
      if (share >= 0.7) return;                       // seen in nearly every frame that was used
      long.push('seen in only ' + percent(share) + ' of the ' + fmt(all) + ' frames used from ' + a + ' to ' + b);
      short.push('seen in ' + percent(share) + ' of its frames');
      return;
    }
    /* any other speed in px per frame, said in the units in force */
    const t = n.replace(/([+\-−]?\d*\.?\d+) px per frame/g, (q, v) => sp(Number(v.replace(MINUS, '-'))) + ' ' + u.text).replace(/(^|[\s(:])-(?=\d)/g, '$1' + MINUS);
    long.push(t); short.push(t.length > 44 ? t.replace(/\s*[(:].*$/, '') : t);   // the cell keeps the words; the numbers are in the tooltip
  });
  let q = s.quality || '';
  if (q === 'Check' && !long.length) q = 'Good';
  j = { q: q, long: q === 'Good' ? '' : long.join('; '), short: q === 'Good' ? '' : short.join('; ') };
  judged.cache.m.set(s.id, j);
  return j;
}
const SORT = { id: (s) => s.id, heading: (s) => s.heading, speed: (s) => s.speed, se: (s) => s.se, frames: (s) => s.first, n: (s) => s.n, length: (s) => s.length, quality: (s) => ['Good', 'Check', 'Poor'].indexOf(judged(s).q) };
function sortedSteps() {
  const g = SORT[S.sort.col] || SORT.id, d = S.sort.dir;
  return S.P.steps.slice().sort(function (a, b) { const x = g(a), y = g(b), nx = !isNum(x), ny = !isNum(y); return nx || ny ? nx - ny || a.id - b.id : d * (x - y) || a.id - b.id; });
}
function sortSteps() {
  const key = S.sort.col + S.sort.dir;
  $$('th[data-col]', $('steps-table')).forEach((th) => setAttr(th, 'aria-sort', th.dataset.col === S.sort.col ? (S.sort.dir > 0 ? 'ascending' : 'descending') : 'none'));
  if (stepRows.order === key) return;
  stepRows.order = key;
  const body = $('steps-body');
  sortedSteps().forEach((s) => body.appendChild(stepRows.map.get(s.id)));
}
function rovingRow() {
  if (!stepRows.map || !S.P || !S.P.steps.length) return;
  const on = rowOf(S.sel) || $('steps-body').firstElementChild;
  if (rovingRow.on && rovingRow.on !== on) rovingRow.on.tabIndex = -1;
  if (on) on.tabIndex = 0;
  rovingRow.on = on;
}
/* In one frame of the result: followed steps (distinct ids) and edges (those, plus pieces followed by none). */
function frameCounts(fr) {
  if (!fr) return { steps: 0, edges: 0 };
  const ids = new Set(); let loose = 0;
  fr.segs.forEach((g) => { if (g.edge) ids.add(g.edge); else loose++; });
  return { steps: ids.size, edges: ids.size + loose };
}
function renderStepsFoot() {
  if (!S.P || S.P.domains || !Array.isArray(S.P.steps)) return;
  const P = S.P, u = speedUnit(), here = frameCounts(resultFrame(S.frame)).steps, m = P.summary || {}, fl = P.floor && P.floor.value;
  const d = stepColumns().d, bits = [plural(P.steps.length, 'step') + ' in the movie, ' + fmt(here) + ' in this frame'];
  const med = isNum(m.speed_median) ? m.speed_median : median(P.steps.filter((s) => isNum(s.speed)).map((s) => s.speed));
  if (P.steps.some((s) => isNum(s.speed))) bits.push('median speed ' + fmt(med * u.f, d) + ' ' + u.text);
  if (isNum(fl)) bits.push('speeds below ' + fmt(fl * u.f, digitsFor(fl * u.f, u.cap)) + ' cannot be told from zero');
  setText($('steps-foot'), bits.join(DOT));
}

/* ---- Check line ---------------------------------------------------------------- */
function setDrawing(on) {
  if (on && (!resultHere() || isDomains() || S.readonly)) return;
  S.drawing = !!on; toggle($('well'), 'is-drawing', S.drawing);
  if (on && S.tab !== 'checkline') setTab('checkline');
  if (on) { pausePlay(); if (S.dockFolded) foldDock(false); }
  renderDockBar(); if (S.stage === 'analysis') drawStage();
}
let askNo = 0;
async function askKymograph(trainOnly) {
  if (!S.line || !S.P || S.readonly) return;
  const no = ++askNo, i = S.frame, s = S.view === 'prepared' ? [0, 0] : shiftOf(i, 'prepared'), held = S.line.slice();
  S.kymoBusy = true; S.kymoError = '';
  if (!trainOnly) renderCheckline();
  try {
    const k = await call('kymograph', { line: [held[0] + s[0], held[1] + s[1], held[2] + s[0], held[3] + s[1]], i: i, view: S.view, width: S.used.line_width || undefined });
    if (no !== askNo) return;
    k.held = held; k.view = S.view;
    k.tracks.forEach((t) => { t.f = f32(t.frame); t.at = f32(t.s); });
    if (k.image) {
      const img = new Image();
      await new Promise((ok) => { img.onload = ok; img.onerror = ok; img.src = 'data:' + k.image.type + ';base64,' + k.image.data; });
      if (no !== askNo) return;
      k.img = img.naturalWidth ? img : null;
    }
    S.kymo = k;
  } catch (e) { if (no !== askNo) return; if (!S.offline) S.kymoError = e.message; S.kymo = null; }
  S.kymoBusy = false;
  if (S.tab === 'checkline') { renderDock(); drawStage(); }
  saveView();
}
const refreshTrain = later(function () { if (S.tab === 'checkline' && resultHere() && S.kymo && S.kymo.train && S.kymo.train.i !== S.frame && !S.playing) askKymograph(true); }, 400);
/* The row the sentence speaks of: the selected step if it crosses, else the one followed longest. */
function leadRow() {
  const r = (S.kymo && S.kymo.rows) || [];
  return r.find((q) => q.step === S.sel) || r.slice().filter((q) => isNum(q.fitted)).sort((a, b) => b.frames - a.frames)[0] || null;
}
function renderCheckline() {
  const k = S.kymo, has = !!k, u = speedUnit();
  show($('checkline-empty'), !has); show($('plot-kymograph'), has);
  setText($('checkline-empty'), S.kymoError || (S.kymoBusy ? 'Reading the grey value along the line…' : S.readonly ? 'No line was saved with these results.' : 'Draw a line across the steps: press Draw a line, then drag on the image.'));
  $$('#dock-checkline > .dcol:not(:first-child)').forEach((c) => show(c, has));
  if (!has) return;
  const lead = leadRow(), steps = new Set(k.rows.map((r) => r.step)).size;
  setText($('plot-kymograph-title'), 'Grey value along A to B, frame by frame'); setText($('plot-kymograph-note'), plural(steps, 'step') + ' followed');
  if (!lead) { setText($('checkline-compare'), 'No followed step crosses this line.'); setHTML($('checkline-speeds'), ''); } else {
    const d = digitsFor((lead.fitted_se || lead.automatic_se || Math.abs(lead.automatic) / 10) * u.f, u.cap), w = (v) => fmt(v * u.f, d), pm = (v, e) => (isNum(v) ? w(v) + (isNum(e) ? ' ± ' + smallError(e * u.f, d) : '') : DASH);
    setHTML($('checkline-compare'), '<b>Step ' + lead.step + '</b>: ' + w(lead.automatic) + ' at this place against ' + (isNum(lead.fitted) ? w(lead.fitted) + ' ' + u.text + ' for the whole step' + (isNum(lead.apart_percent) ? ', ' + fmt(lead.apart_percent) + NNBSP + '% apart' : ', both below the limit') : 'no speed of the whole step') + '.');
    const f = [['Slope along the line', pm(lead.along, lead.along_se)], ['Across the step', '× ' + fmt(lead.cos, 3)], ['At this place', pm(lead.automatic, lead.automatic_se)]];
    if (isNum(lead.picture)) f.push(['From the picture alone', pm(lead.picture, lead.picture_se)]);
    f.push(['Whole step, fitted', pm(lead.fitted, lead.fitted_se)]);
    setHTML($('checkline-speeds'), factRows(f));
  }
  const t = k.train || {}, q = units(), l = lengthUnit(t.spacing_mean), f = [['Steps crossed', fmt(t.n || 0) + (t.n_bands ? ' ' + unitSpan('and ' + plural(t.n_bands, 'wide band')) : '')]];
  if (isNum(t.spacing_mean)) f.push(['Spacing', fmt(t.spacing_mean * l.f, q.nm ? l.digits : 1) + (isNum(t.spacing_sd) ? ' ± ' + fmt(t.spacing_sd * l.f, q.nm ? l.digits : 1) : '') + ' ' + unitSpan(l.text)]);
  if (isNum(t.spacing_mean) && q.nm) f.push(['Steps per µm', fmt(1000 / (t.spacing_mean * q.nm), 1)]);
  setHTML($('checkline-facts'), factRows(f));
  renderRate();
}
/* Rate of the surface; the step height is typed, so the page does this sum itself. */
function renderRate() {
  const k = S.kymo, r = k && k.rate, t = k && k.train, u = units(), h = S.used.step_height;
  /* the median of the fitted speeds of the trusted steps that cross the line: one badly followed step moves a mean anywhere */
  const fitted = ((k && k.rows) || []).filter((q) => { const st = stepById(q.step); return isNum(q.fitted) && st && st.sense !== 'no speed' && judged(st).q !== 'Poor'; }).map((q) => q.fitted);
  const v = fitted.length ? median(fitted) : r && isNum(r.speed) ? r.speed : null, sp = r && isNum(r.spacing) ? r.spacing : t && t.spacing_mean, nUsed = fitted.length || (r && r.n_steps);
  if (!isNum(v) || !isNum(sp) || !isNum(h) || !(sp > 0)) { setHTML($('checkline-rate'), factRows([['Rate of the surface', DASH]])); setText($('checkline-formula'), k && t && !(t.n > 1) ? 'A rate needs at least two steps on the line.' : ''); return; }
  const rate = Math.abs(v) * h / sp / (u.dt || 1), e = Math.floor(Math.log10(rate || 1) + 1e-9), unit = u.dt ? 'nm/s' : 'nm/frame';
  const num = e < -2 ? fmt(rate * Math.pow(10, -e), 1) + ' ' + unitSpan('× ' + tenTo(e) + ' ' + unit) : sig(rate, 2) + ' ' + unitSpan(unit);
  setHTML($('checkline-rate'), factRows([[v < 0 ? 'Surface retreats by' : 'Surface grows by', rate ? num : '0 ' + unitSpan(unit)]]));
  const su = speedUnit();
  const spacing = u.nm ? fmt(sp * u.nm, 1) : fmt(sp, 1), speed = u.nm ? fmt(Math.abs(v) * su.f, digitsFor(Math.abs(v) * su.f, su.cap)) : fmt(Math.abs(v) * su.f, digitsFor(Math.abs(v) * su.f, 4));
  setText($('checkline-formula'), 'speed × height ÷ spacing = ' + speed + ' × ' + plain(h) + ' ÷ ' + spacing + (nUsed ? (fitted.length ? ', median of ' : ', mean of ') + plural(nUsed, 'step') : ''));
}
function drawKymograph() {
  const k = S.kymo;
  if (!k) return;
  const u = timeUnit(), l = lengthUnit(k.length), fs = k.frames;
  const p = new Plot('plot-kymograph', { x: [fs[0] * u.f, Math.max(fs[0] + 1, fs[fs.length - 1]) * u.f], y: [0, k.length * l.f], xTitle: u.title, yTitle: 'Distance from A (' + l.text + ')', left: 48, right: 66 });
  if (!p.ok) return;
  const c = p.ctx, W = (p.x1 - p.x0) / Math.max(1, fs[fs.length - 1] - fs[0]);
  if (k.img) {
    c.imageSmoothingEnabled = true;
    /* one column per frame used; frames left out leave a gap */
    for (let i = 0; i < fs.length;) {
      let j = i; const st = fs.length > 1 ? Math.min(fs[1] - fs[0], fs[fs.length - 1] - fs[fs.length - 2]) : 1;
      while (j + 1 < fs.length && fs[j + 1] - fs[j] <= st) j++;
      const x0 = p.X(fs[i] * u.f) - (i ? W * st / 2 : 0), x1 = p.X(fs[j] * u.f) + (j < fs.length - 1 ? W * st / 2 : 0);
      c.drawImage(k.img, i, 0, j - i + 1, k.image.rows, x0, p.y0, Math.max(1, x1 - x0), p.y1 - p.y0);
      i = j + 1;
    }
  }
  const m = scaleMax().px, lead = leadRow();
  const path = (t, colour, width, alpha) => {
    c.strokeStyle = colour; c.lineWidth = width; c.lineJoin = 'round'; c.lineCap = 'butt'; c.globalAlpha = alpha || 1; c.beginPath();
    let pen = false, last = 0;
    for (let i = 0; i < t.f.length; i++) { const y = t.at[i]; if (y !== y) { pen = false; continue; } if (pen && t.f[i] - last > 12) pen = false; const X = p.X(t.f[i] * u.f), Y = p.Y(y * l.f); if (pen) c.lineTo(X, Y); else c.moveTo(X, Y); pen = true; last = t.f[i]; }
    c.stroke(); c.globalAlpha = 1;
  };
  const colourOf = (t, i) => { const s = stepById(t.step), r = k.rows[i], v = r && isNum(r.automatic) ? r.automatic : s && s.speed; return isNum(v) ? polar(v / m) : tok('overlay-unmeasured'); };
  const mine = (t) => S.sel ? t.step === S.sel : !!lead && t.step === lead.step;
  k.tracks.forEach((t, i) => { if (!mine(t)) { path(t, DARK, 3.2, 0.85); path(t, colourOf(t, i), 1.6); } });
  k.tracks.forEach((t, i) => { if (mine(t)) { path(t, DARK, 6.2); path(t, tok('overlay-halo'), 4.6); path(t, colourOf(t, i), 3); } });
  p.now(tok('overlay-tool'));
  p.done();
  const named = k.tracks.find(mine);
  if (named) { let y = NaN; for (let i = named.at.length - 1; i >= 0 && y !== y; i--) y = named.at[i]; p.text(p.x1 + 7, clamp(p.Y(y * l.f) + 4, p.y0 + 10, p.y1), 'step ' + named.step, 'left', tok('plot-ink'), 600); }
}
function pickTrack(frame, p, y) {
  const k = S.kymo, l = lengthUnit(k.length); let best = 9, id = 0;
  k.tracks.forEach(function (t) {
    const j = clamp(lowerBound(t.f, frame), 0, t.f.length - 1);
    if (Math.abs(t.f[j] - frame) > 12) return;
    const d = Math.abs(p.Y(t.at[j] * l.f) - y); if (d < best) { best = d; id = t.step; }
  });
  if (id) select(id);
}

/* ---- Directions ---------------------------------------------------------------- */
function headTexts(list) { const th = $$('th', $('families-table')); list.forEach((t, i) => { if (th[i]) setText(th[i], t); }); }
function renderDirections() {
  const P = S.P, u = speedUnit(), body = $('families-body'), key = [P.id, u.text, u.f, root.dataset.theme].join('|');
  if (P.domains) return renderFrontDirections(body, key, u);
  headTexts(['Family', 'Direction (°)', 'Steps', 'Mean ± s.d. (' + u.text + ')', 'Median', '']);
  if (body._key !== key) {
    body._key = key; body.textContent = '';
    const d = columnDigits(P.families, (f) => f.speed_sd, u.f, u.cap);
    P.families.forEach(function (f) {
      const tr = fromTemplate('tpl-family-row'), cell = (k) => tr.querySelector('[data-col="' + k + '"]'), inp = tr.querySelector('input');
      tr.dataset.family = f.family;
      tr.querySelector('.swatch').style.setProperty('--swatch', plotCat(f.family));
      inp.value = S.names[f.family] || ''; inp.placeholder = 'family ' + f.family; inp.setAttribute('aria-label', 'Name of family ' + f.family);
      inp.addEventListener('input', function () { S.names[f.family] = inp.value.trim(); if (!S.names[f.family]) delete S.names[f.family]; nameFamilies(); });
      inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') inp.blur(); });
      cell('heading').textContent = isNum(f.heading) ? Math.round(f.heading) % 360 + (isNum(f.heading_sd) ? ' ± ' + Math.round(f.heading_sd) : '') : DASH;
      cell('n').textContent = fmt(f.n); cell('speed').textContent = isNum(f.speed) ? fmt(f.speed * u.f, d) + (isNum(f.speed_sd) ? ' ± ' + smallError(f.speed_sd * u.f, d) : '') : DASH;
      cell('sd').textContent = isNum(f.speed_median) ? fmt(f.speed_median * u.f, d) : DASH;
      body.appendChild(tr);
    });
  }
  show($('ratio'), P.families.length > 1);
  nameFamilies();
  setText($('families-note'), P.families.length ? 'Steps are grouped by the direction their downhill side faces; 0° is right, 90° is up on screen. ± s.d. is over the steps of a family; the ratio is of the medians. Type a name to label one.' : 'No step was followed long enough to be grouped by direction.');
}
function nameFamilies() {
  const F = S.P.families;
  if (F.length > 1) {
    if (!F.some((f) => f.family === S.ratio[0]) || !F.some((f) => f.family === S.ratio[1])) { const by = F.slice().sort((a, b) => b.n - a.n); S.ratio = [by[0].family, by[1].family]; }
    ['ratio-a', 'ratio-b'].forEach(function (id, i) {
      const el = $(id), key = F.map((f) => familyName(f.family)).join('|');
      if (el._key !== key) { el._key = key; el.textContent = ''; F.forEach((f) => { const o = doc.createElement('option'); o.value = String(f.family); o.textContent = familyName(f.family); el.appendChild(o); }); }
      el.value = String(S.ratio[i]);
    });
    const a = F.find((f) => f.family === S.ratio[0]), b = F.find((f) => f.family === S.ratio[1]);
    let s = DASH;
    /* of the medians: a few badly followed steps pull a mean anywhere.  Error of a median about 1.25 s.d./sqrt(n). */
    const ma = isNum(a.speed_median) ? a.speed_median : a.speed, mb = isNum(b.speed_median) ? b.speed_median : b.speed;
    if (isNum(ma) && isNum(mb) && mb !== 0) {
      const r = ma / mb, e = a.n > 1 && b.n > 1 && isNum(a.speed_sd) && isNum(b.speed_sd) && ma ? Math.abs(r) * 1.2533 * Math.hypot(a.speed_sd / (Math.sqrt(a.n) * ma), b.speed_sd / (Math.sqrt(b.n) * mb)) : null;
      const d = clamp(digitsFor(isNum(e) ? e : Math.abs(r) / 10, 3), 1, 3);
      s = fmt(r, d) + (isNum(e) ? ' ± ' + fmt(e, d) : '');
    }
    setText($('ratio-value'), s);
  }
  if (S.colour === 'direction') renderLegend();
  if (S.movie && !S.readonly) { prefs.names = prefs.names || {}; if (Object.keys(S.names).length) prefs.names[S.movie.name] = S.names; else delete prefs.names[S.movie.name]; savePrefs(); }
  saveView();
}
function renderFrontDirections(body, key, u) {
  const D = S.P.domains, rows = D.by_direction || [];
  headTexts(['Front faces', 'Direction (°)', 'Outline', 'Mean speed (' + u.text + ')', 'Median', '']);
  if (body._key !== key) {
    body._key = key; body.textContent = '';
    const d = columnDigits(rows, (r) => (isNum(r.se) ? r.se : null), u.f, u.cap);
    rows.forEach(function (r) {
      const tr = fromTemplate('tpl-family-row'), cell = (k) => tr.querySelector('[data-col="' + k + '"]');
      cell('name').textContent = dirWords(r.direction);
      cell('heading').textContent = String(Math.round(r.direction)); cell('n').textContent = isNum(r.boundary_share) ? percent(r.boundary_share) : DASH;
      cell('speed').textContent = isNum(r.mean) ? fmt(r.mean * u.f, d) + (isNum(r.se) ? ' ± ' + smallError(r.se * u.f, d) : '') : DASH; cell('sd').textContent = isNum(r.median) ? fmt(r.median * u.f, d) : DASH;
      body.appendChild(tr);
    });
  }
  show($('ratio'), false);
  const bits = [];
  if (D.by_direction_reliable === false) bits.push('The picture moves and was not held still, so these speeds contain its movement. Choose Automatic under Hold the picture still.');
  if (isNum(D.one_sided_deg)) bits.push('Domains grow mainly ' + dirWords(D.one_sided_deg) + ' (' + Math.round(D.one_sided_deg) + '°).');
  bits.push('Speed of the outline against the direction its outer side faces; 0° is right, 90° is up on screen. Where the median is far below the mean, the fronts advance in bursts.');
  setText($('families-note'), bits.join(' '));
}
function drawPolar() {
  const P = S.P, u = speedUnit(), D = P.domains, s = surface($('plot-polar-canvas'), $('plot-polar-box'));
  const pts = D ? (D.by_direction || []).filter((r) => isNum(r.mean)).map((r) => ({ a: r.direction, v: Math.max(0, r.mean) * u.f, e: (r.se || 0) * u.f, m: Math.max(0, r.median || 0) * u.f }))
    : P.steps.filter((q) => isNum(q.speed) && isNum(q.heading)).map((q) => ({ a: q.heading, v: Math.abs(q.speed) * u.f, f: q.family, adv: q.speed > 0, id: q.id }));
  setText($('plot-polar-title'), D ? 'Front speed against direction' : 'Speed against direction');
  if (!s || !pts.length) { setText($('plot-polar-note'), ''); return; }
  let most;
  if (D) most = Math.max.apply(null, pts.map((p) => p.v + p.e));
  else { const T = trustedSteps(); most = Math.max(T.length ? weightedPercentile(T.map((q) => Math.abs(q.s.speed) * u.f), T.map((q) => q.w), 95) : percentile(pts.map((p) => p.v), 97), 1e-12); }
  const ring = nice125(most / 2.6 * 0.6), max = Math.max(ring * 2.2, most * 1.08), t = tenFor(max);
  setText($('plot-polar-note'), withTen(t, u.text));
  const c = s.ctx, cx = s.w / 2, cy = s.h / 2 + 1, Q = Math.min(s.w, s.h) / 2 - 17, rad = (a) => a * Math.PI / 180;
  if (Q < 20) return;
  const at = (a, r) => [cx + r * Math.cos(rad(a)), cy - r * Math.sin(rad(a))], circle = (x, y, r) => { c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI); };
  const text = (x, y, q, align, size) => { c.font = FONT(size || 12); c.textAlign = align; c.textBaseline = 'alphabetic'; c.fillStyle = tok('plot-text'); c.fillText(q, x, y); };
  c.setLineDash([]); c.fillStyle = tok('plot-bg'); circle(cx, cy, Q); c.fill();
  c.lineWidth = 1; c.strokeStyle = tok('plot-grid');
  const rings = []; for (let r = ring; r < max * 0.93; r += ring) rings.push(r);
  while (rings.length > 2) rings.splice(0, rings.length, ...rings.filter((r, i) => i % 2));
  rings.forEach((r) => { circle(cx, cy, Q * r / max); c.stroke(); });
  for (let a = 0; a < 360; a += 45) { const p = at(a, Q); c.beginPath(); c.moveTo(cx, cy); c.lineTo(p[0], p[1]); c.stroke(); }
  c.strokeStyle = tok('plot-frame'); circle(cx, cy, Q); c.stroke(); c.beginPath();
  for (let a = 0; a < 360; a += 15) { const p = at(a, Q), q = at(a, Q - (a % 45 ? 2.5 : 4)); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); }
  c.stroke();
  text(cx + Q + 4, cy + 4, '0°', 'left'); text(cx, cy - Q - 5, '90°', 'center'); text(cx - Q - 4, cy + 4, '180°', 'right'); text(cx, cy + Q + 14, '270°', 'center');
  if (D) {
    const loop = (get, close) => { c.beginPath(); pts.forEach((p, i) => { const q = at(p.a, Q * Math.min(get(p), max) / max); if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); }); if (close !== false) c.closePath(); };
    c.fillStyle = tok('plot-band'); c.beginPath();
    pts.forEach((p, i) => { const q = at(p.a, Q * Math.min(p.v + p.e, max) / max); if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); }); c.closePath();
    pts.slice().reverse().forEach((p, i) => { const q = at(p.a, Q * Math.max(0, p.v - p.e) / max); if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); }); c.closePath(); c.fill('evenodd');
    c.lineJoin = 'round'; c.strokeStyle = tok('plot-ink'); c.lineWidth = 1.6; loop((p) => p.v); c.stroke();
    c.strokeStyle = tok('plot-ink-2'); c.lineWidth = 1.3; c.setLineDash([4, 3]); loop((p) => p.m); c.stroke(); c.setLineDash([]);
    text(s.w - 2, s.h - 2, 'dashed: median', 'right', 11);
  } else {
    P.families.forEach(function (f) { const m = isNum(f.speed_median) ? f.speed_median : f.speed; if (!isNum(m) || !isNum(f.heading)) return; const p = at(f.heading, Q * Math.min(Math.abs(m) * u.f, max) / max); c.strokeStyle = plotCat(f.family); c.lineWidth = 2; c.beginPath(); c.moveTo(cx, cy); c.lineTo(p[0], p[1]); c.stroke(); });
    pts.forEach(function (p) {
      const q = at(p.a, Q * Math.min(p.v, max) / max), col = p.f ? plotCat(p.f) : tok('plot-ink-2');
      if (p.adv) { c.fillStyle = col; circle(q[0], q[1], 2.2); c.fill(); } else { c.fillStyle = tok('plot-bg'); circle(q[0], q[1], 2); c.fill(); c.strokeStyle = col; c.lineWidth = 1.2; c.stroke(); }
      if (p.id === S.sel) { c.strokeStyle = tok('plot-ink'); c.lineWidth = 1.2; circle(q[0], q[1], 5); c.stroke(); }
    });
  }
  let far = 22.5, best = -1;
  for (let i = 0; i < 8; i++) { const a = 22.5 + 45 * i, g = Math.min.apply(null, pts.map((p) => Math.abs(((p.a - a + 180) % 360 + 360) % 360 - 180))); const w = D ? -(pts.reduce((z, p) => z + (Math.abs(((p.a - a + 180) % 360 + 360) % 360 - 180) < 25 ? p.v : 0), 0)) : g; if (w > best || best === -1 && i === 0) { best = w; far = a; } }
  rings.forEach((r) => { const p = at(far, Q * r / max); text(p[0], p[1] + 4, plain(Number((r * t.f).toPrecision(3))), 'center', 11); });
}

/* ---- Coverage -------------------------------------------------------------------- */
function renderCoverage() {
  const D = S.P.domains, m = D.summary, L = D.line, A = D.avrami, t = units(), u = speedUnit(), f = [], per = t.dt ? '% per s' : '% per frame', k = 1 / (t.dt || 1);
  const when = (x) => (t.dt ? fmt(x * timeUnit().f, 1) + ' ' + unitSpan(/\((.*)\)/.exec(timeUnit().title)[1]) : unitSpan('frame') + ' ' + fmt(x));
  if (L) {
    const r = 100 * L.rate * k, d = digitsFor(isNum(L.se) ? 100 * L.se * k : Math.abs(r) / 10, 6);
    /* decimals to the first figure of the error (0.077 ± 0.0014 is written 0.077); the ± is in the CSV */
    f.push(['Line: rate', fmt(r, Math.max(0, d - 1)) + ' ' + unitSpan(per)], ['Line: misfit', fmt(100 * L.rms, 1) + ' ' + unitSpan('% of the view')]);
  }
  if (A) {
    f.push('-', ['Avrami: half at', isNum(A.half_time) ? when(A.half_time) : DASH]);
    if (isNum(A.n)) f.push(['Avrami: exponent n', A.pinned === false && isNum(A.n_low) ? fmt(A.n_low, 1) + DASH + fmt(A.n_high, 1) + ' ' + unitSpan('(best ' + fmt(A.n, 1) + ')') : fmt(A.n, 1) + (isNum(A.n_low) ? ' ' + unitSpan('(' + fmt(A.n_low, 1) + DASH + fmt(A.n_high, 1) + ')') : '')]);
    if (isNum(A.rms)) f.push(['Avrami: misfit', fmt(100 * A.rms, 1) + ' ' + unitSpan('% of the view')]);
  }
  f.push('-');
  if (isNum(m.front_speed)) { const p = speedPair(m.front_speed, m.front_speed_spread); f.push(['Front speed', p.v + ' ± ' + p.se + ' ' + unitSpan(u.text)]); }
  const l = lengthUnit(m.boundary_last);
  f.push(['Boundary length', fmt(m.boundary_first * l.f, l.digits) + ' → ' + fmt(m.boundary_last * l.f, l.digits) + ' ' + unitSpan(l.text)], ['Domains', fmt(m.domains_first) + ' → ' + fmt(m.domains_last)]);
  setHTML($('coverage-facts'), factRows(f));
  setText($('plot-coverage-note'), percent(m.coverage_first) + ' → ' + percent(m.coverage_last) + ', frames ' + S.P.used_frames[0] + DASH + S.P.used_frames[S.P.used_frames.length - 1]);
  setText($('plot-front-note'), isNum(m.front_speed) ? 'mean ' + sig(m.front_speed * u.f, 2) : '');
  setText($('plot-domains-note'), fmt(m.n_merged) + ' merged, ' + fmt(m.n_appeared) + ' new');
}
function seriesPlot(name, values, o) {
  const xs = S.P.used_frames.map((i) => i * timeUnit().f);
  const p = new Plot(name, Object.assign({ x: timeRange(), xTitle: timeUnit().title }, o));
  return p.ok ? { p: p, xs: xs, v: values } : null;
}
function drawCoverage() {
  const D = S.P.domains.series, pc = (a) => (a || []).map((v) => (isNum(v) ? 100 * v : null)), cov = pc(D.coverage), top = Math.min(100, Math.ceil(Math.max.apply(null, cov.filter(isNum).concat(5)) / 10 + 0.3) * 10);
  const s = seriesPlot('plot-coverage', cov, { y: [0, top], yTitle: 'Coverage (% of the view)' });
  if (!s) return;
  const p = s.p, c = p.ctx, line = pc(D.fit_line), av = pc(D.fit_avrami);
  p.line(s.xs, cov, tok('plot-ink-2'), 3.2); p.line(s.xs, line, tok('plot-ink'), 1.3, [5, 3]); p.line(s.xs, av, tok('plot-ink'), 1.3); p.now();
  const keys = [['measured', 3.2, [], 'plot-ink-2']]; if (line.some(isNum)) keys.push(['straight line', 1.3, [5, 3], 'plot-ink']); if (av.some(isNum)) keys.push(['Avrami', 1.3, [], 'plot-ink']);
  const last = cov.filter(isNum), falls = last[last.length - 1] < last[0], x = p.x1 - 108, y = falls ? p.y0 + 15 + 15 * (keys.length - 1) : p.y1 - 10;
  keys.forEach(function (k, i) {
    const yy = y - (keys.length - 1 - i) * 15;
    c.strokeStyle = tok(k[3]); c.lineWidth = k[1]; c.setLineDash(k[2]); c.beginPath(); c.moveTo(x, yy - 4); c.lineTo(x + 22, yy - 4); c.stroke(); c.setLineDash([]);
    p.text(x + 29, yy, k[0]);
  });
  p.done();
}
function drawFront() {
  const u = speedUnit(), v = S.P.domains.series.front_speed.map((x) => (isNum(x) ? x * u.f : null)), ok = v.filter(isNum);
  if (!ok.length) return;
  const lo = Math.min(0, percentile(ok, 0.5)), hi = Math.max(percentile(ok, 99.8), 1e-12) * 1.12, t = tenFor(hi - lo), w = v.map((x) => (isNum(x) ? x * t.f : null));
  const s = seriesPlot('plot-front', w, { y: [lo * t.f, hi * t.f], yTitle: 'Speed (' + withTen(t, t.e ? u.axis : u.text) + ')' });
  if (!s) return;
  const m = S.P.domains.summary.front_speed;
  if (lo < 0) s.p.rule(0, true); if (isNum(m)) s.p.rule(m * u.f * t.f, true);
  s.p.line(s.xs, w, tok('plot-ink'), 1.5); s.p.now(); s.p.done();
}
function drawCount() {
  const v = S.P.domains.series.n_domains, top = Math.max.apply(null, v.filter(isNum).concat(4)) * 1.1, s = seriesPlot('plot-domains', v, { y: [0, top], yTitle: 'Domains', left: 38, yTicks: niceTicks(0, top, 5).filter((q) => q === Math.round(q)) });
  if (!s) return;
  s.p.line(s.xs, v, tok('plot-ink'), 1.3); s.p.now(); s.p.done();
}

/* ---- Export ------------------------------------------------------------------------ */
function renderExport() {
  const P = S.P, body = $('export-body');
  if (body._key !== P.id) {
    body._key = P.id; body.textContent = '';
    (P.files || []).forEach(function (f) {
      const tr = fromTemplate('tpl-file-row'), b = tr.querySelector('.link');
      tr.dataset.file = f.name; tr.querySelector('[data-col="what"]').textContent = f.what + (f.name === 'points.csv' && pointsMB() ? ', about ' + sig(pointsMB(), 2) + ' MB' : ''); tr.querySelector('[data-col="name"]').textContent = f.name; tr.querySelector('[data-col="name"]').title = f.name;
      b.setAttribute('aria-label', 'Download ' + f.name);
      b.addEventListener('click', () => download(f.name));
      if (S.readonly && !(P.csv && P.csv[f.name] !== undefined) && f.name !== 'methods.txt') b.remove();
      body.appendChild(tr);
    });
  }
  show($('export-save'), !S.readonly);
  setText($('methods-text'), P.methods || '');
}
function saveBlob(name, blob) {
  const a = doc.createElement('a'), url = URL.createObjectURL(blob);
  a.href = url; a.download = name; doc.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
async function download(name) {
  if (S.readonly) {
    const text = S.P.csv && S.P.csv[name] !== undefined ? S.P.csv[name] : name === 'methods.txt' ? S.P.methods : null;
    if (text !== null) saveBlob(name, new Blob([text], { type: 'text/plain;charset=utf-8' }));
    return;
  }
  jobLine({ text: 'Writing ' + esc(name) + '…', value: null });
  try {
    const r = await fetch('/api/file?name=' + encodeURIComponent(name), { headers: headers() });
    if (!r.ok) { const b = await r.json().catch(() => null); throw new Error((b && b.error) || 'The file could not be made (' + r.status + ').'); }
    saveBlob(name, await r.blob());
    jobLine({ text: 'Downloaded ' + esc(name) });
  } catch (e) { jobLine({ mark: 'error', text: esc(e.message) }); }
}
const csvOf = (tab) => { const want = { steps: ['steps.csv'], directions: ['families.csv', 'front_speed_by_direction.csv'], coverage: ['domain_frames.csv'] }[tab] || [], have = (S.P.files || []).map((f) => f.name); const n = want.find((x) => have.indexOf(x) >= 0); return S.readonly && n && !(S.P.csv && S.P.csv[n] !== undefined) ? null : n; };
/* The table on screen as text, tab separated, with its header. */
function tableText() {
  let rows;
  if (S.tab === 'coverage') {
    const D = S.P.domains.series, u = speedUnit(), t = timeUnit(), names = [t.title, 'Coverage (%)', 'Straight line (%)', 'Avrami (%)', 'Boundary length (px)', 'Domains', 'Front speed (' + u.text + ')'], v = (x, f) => (isNum(x) ? String(Number((x * f).toPrecision(6))) : '');
    rows = [names].concat(S.P.used_frames.map((i, k) => [v(i, t.f), v(D.coverage[k], 100), v(D.fit_line[k], 100), v(D.fit_avrami[k], 100), v(D.boundary_px[k], 1), v(D.n_domains[k], 1), v(D.front_speed[k], u.f)]));
  } else if (S.tab === 'directions' && !S.P.domains) {
    const u = speedUnit();
    rows = [['Family', 'Direction (°)', 's.d. of direction (°)', 'Steps', 'Mean speed (' + u.text + ')', 's.d.']].concat(S.P.families.map((f) => [familyName(f.family), f.heading, f.heading_sd, f.n, isNum(f.speed) ? f.speed * u.f : '', isNum(f.speed_sd) ? f.speed_sd * u.f : ''].map((x) => (isNum(x) ? String(Number(x.toPrecision(5))) : String(x === null ? '' : x)))));
  } else {
    const table = S.tab === 'steps' ? $('steps-table') : $('families-table');
    rows = $$('tr', table).map((tr) => Array.from(tr.children).map((c) => c.textContent.trim()));
  }
  return { n: rows.length - 1, text: rows.map((r) => r.join('\t').replace(/−/g, '-').replace(/ /g, '')).join('\n') + '\n' };
}
async function copyText(text, done) {
  try { await navigator.clipboard.writeText(text); } catch (e) {
    const t = doc.createElement('textarea'); t.value = text; t.setAttribute('aria-hidden', 'true'); t.style.cssText = 'position:fixed;left:-99px;top:0;width:10px;height:10px';
    doc.body.appendChild(t); t.select(); let ok = false; try { ok = doc.execCommand('copy'); } catch (err) { ok = false; } t.remove();
    if (!ok) { jobLine({ mark: 'error', text: 'Not copied: the browser does not allow it. Use CSV instead.' }); return; }
  }
  jobLine({ text: done });
}

/* ======================================================================
 * 13  The inspector of the selected step (or domain)
 * ====================================================================== */
function renderInspector() {
  const dom = isDomains(), s = stepById(S.sel);
  setText($('sec-selected-name'), dom ? 'Selected domain' : 'Selected step');
  setText($('inspector-empty'), dom ? 'Click a domain on the image.' : 'Click a step on the image or a row of the table.');   // spec.md 5, as in analysis-lines-before
  show($('inspector-empty'), !s); show($('inspector'), !!s);
  if (!s) return;
  if (dom) inspectDomain(s); else inspectStep(s);
  drawInspector();
}
function inspectStep(s) {
  const u = speedUnit(), m = scaleMax().px, l = lengthUnit(s.length), has = isNum(s.speed), below = s.sense === 'below limit';
  setText($('inspector-name'), 'Step ' + s.id);
  setVar($('inspector-swatch'), '--swatch', has ? polar(s.speed / m) : tok('overlay-unmeasured'));
  setText($('inspector-sense'), s.sense || '');
  const p = has ? speedPair(s.speed, s.se) : null;
  setText($('inspector-speed'), !has ? 'no speed' : below ? 'below ' + fmt(s.limit * u.f, digitsFor(s.limit * u.f, u.cap)) : p.v + ' ± ' + p.se);
  setText($('inspector-unit'), has ? u.text : '');
  const f = [], rf = refitHere(), want = refitWanted();
  if (want) {
    const b = want.between, lim = isNum(s.limit) ? s.limit : 0;
    if (rf && isNum(rf.speed)) {
      const q = speedPair(rf.speed, rf.se), low = Math.abs(rf.speed) < Math.max(2 * (rf.se || 0), lim);
      f.push(['Frames ' + b[0] + DASH + b[1], (low ? 'below limit ' + unitSpan('(' + q.v + ' ± ' + q.se + ')') : q.v + ' ± ' + q.se) + ' ' + unitSpan(q.unit + (isNum(rf.n) ? ', ' + plural(rf.n, 'frame') : ''))]);
    } else f.push(['Frames ' + b[0] + DASH + b[1], unitSpan(S.refit && S.refit.error ? esc(S.refit.error) : 'fitting…')]);
  }
  if (isNum(s.heading)) f.push(['Direction', Math.round(s.heading) % 360 + '° ' + unitSpan('downhill, ' + dirWords(s.heading)) + (s.family ? ' ' + unitSpan('· ' + esc(familyName(s.family))) : '')]);
  else f.push(['Direction', unitSpan('closed outline')]);
  f.push(['Length', fmt(s.length * l.f, l.digits) + ' ' + unitSpan(l.text)]);
  f.push(['Seen in', plural(s.n, 'frame') + ' ' + unitSpan(s.first + DASH + s.last)]);
  if (s.steady === false && isNum(s.speed_early) && isNum(s.speed_late)) { const d = p ? p.d : 4; f.push(['Speed', fmt(s.speed_early * u.f, d) + ' → ' + fmt(s.speed_late * u.f, d) + ' ' + unitSpan('early, late')]); }
  const jq = judged(s);
  f.push(['Quality', esc(jq.q || DASH) + (jq.long ? ' <span class="why">· ' + esc(lowerFirst(jq.long)) + '</span>' : '')]);
  setHTML($('inspector-facts'), factRows(f));
  setText($('plot-position-title'), 'Position against time'); setText($('plot-along-title'), 'Speed along the step');
  setText($('plot-position-note'), rf && isNum(rf.speed) ? 'fitted ' + rf.between[0] + DASH + rf.between[1] + ': ' + speedPair(rf.speed, rf.se).v + ' ' + u.text
    : has ? 'fitted line ' + (below ? 'below the limit' : p.v + ' ' + u.text) : '');
}
function inspectDomain(s) {
  const t = units(), q = t.nm ? t.nm * t.nm : 1, rate = isNum(s.area_rate) ? s.area_rate : null, um = t.nm && s.area_max * q >= 1e5, f2 = um ? q / 1e6 : q, name = t.nm ? (um ? 'µm²' : 'nm²') : 'px²';
  const A = (v) => (isNum(v) ? fmt(v * f2, um ? 3 : 0) : DASH), per = t.dt ? ' per s' : ' per frame', r = rate === null ? null : rate * f2 / (t.dt || 1);
  setText($('inspector-name'), 'Domain ' + s.id);
  setVar($('inspector-swatch'), '--swatch', rate === null ? tok('overlay-unmeasured') : polar(rate > 0 ? 0.6 : rate < 0 ? -0.6 : 0));
  setText($('inspector-sense'), rate === null ? '' : rate > 0 ? 'growing' : rate < 0 ? 'shrinking' : 'still');
  setText($('inspector-speed'), r === null ? 'no rate' : (r > 0 ? '+' : '') + sig(r, 2)); setText($('inspector-unit'), r === null ? '' : name + per);
  setHTML($('inspector-facts'), factRows([['Area', A(s.area_first) + ' → ' + A(s.area_last) + ' ' + unitSpan(name)], ['Seen in', plural(s.n, 'frame') + ' ' + unitSpan(s.first + DASH + s.last)],
    ['Began', esc(s.began || DASH)], ['Ended', esc(s.ended || DASH)]].concat(s.touches_border ? [['Border', 'touches the edge of the view']] : [])));
  setText($('plot-position-title'), 'Area against time'); setText($('plot-along-title'), 'Front speed along the outline');
  setText($('plot-position-note'), '');
  S.areaUnit = { f: f2, text: name };
}
function drawInspector() {
  const s = stepById(S.sel);
  if (!s || $('inspector').hidden || $('sec-selected-body').hidden || S.stage !== 'analysis') return;
  if (isDomains()) drawArea(s); else drawPosition(s);
  drawAlong(s);
}
function drawPosition(s) {
  const q = s.series, l = lengthUnit(0), u = timeUnit(), rf = refitHere();
  if (rf && Array.isArray(rf.frame) && Array.isArray(rf.position) && Array.isArray(rf.fitted)) return drawRefit(rf, l, u);
  if (!q) { surface($('plot-position-canvas'), $('plot-position-box')); return; }
  const pos = q._pos || (q._pos = f32(q.pos)), used = S.P.used_frames, fitAt = (f) => q.y0 + q.v * (f - q.t0);
  const xs = [], ys = [], zero = fitAt(clamp(S.frame, q.a, q.b));
  for (let j = 0; j < pos.length; j++) if (pos[j] === pos[j]) { xs.push(used[q.k + j] * u.f); ys.push((pos[j] - zero) * l.f); }
  positionPlot(xs, ys, [[q.a * u.f, q.b * u.f], [(fitAt(q.a) - zero) * l.f, (fitAt(q.b) - zero) * l.f]], l, u);
}
/* Readings and the line fitted between two frames, as POST series gave them (its own zero). */
function drawRefit(rf, l, u) {
  const b = rf.between, xs = [], ys = [], fx = [], fy = [];
  let zero = null, best = Infinity;
  rf.frame.forEach((f, j) => { const d = Math.abs(f - clamp(S.frame, b[0], b[1])); if (isNum(rf.fitted[j]) && f >= b[0] && f <= b[1] && d < best) { best = d; zero = rf.fitted[j]; } });
  if (zero === null) zero = 0;
  rf.frame.forEach((f, j) => {
    if (isNum(rf.position[j])) { xs.push(f * u.f); ys.push((rf.position[j] - zero) * l.f); }
    if (isNum(rf.fitted[j]) && f >= b[0] && f <= b[1]) { fx.push(f * u.f); fy.push((rf.fitted[j] - zero) * l.f); }
  });
  positionPlot(xs, ys, [fx, fy], l, u, b);
}
function positionPlot(xs, ys, line, l, u, between) {
  const all = ys.concat(line[1]), lo = percentile(all, 0.3), hi = percentile(all, 99.7), st = l.f === 1 ? 0.5 : nice125((hi - lo) / 5 || l.f);
  const p = new Plot('plot-position', { x: timeRange(), y: [Math.floor(lo / st) * st - st / 2, Math.ceil(hi / st) * st + st / 2], xTitle: u.title, yTitle: 'Position (' + l.text + ')' });
  if (!p.ok) return;
  if (between) { const c = p.ctx; c.fillStyle = tok('plot-band'); c.fillRect(p.X(between[0] * u.f), p.y0, p.X(between[1] * u.f) - p.X(between[0] * u.f), p.y1 - p.y0); }
  p.dots(xs, ys, 1.1);
  p.line(line[0], line[1], tok('plot-ink'), 1.6);
  p.now(); p.done();
}
function drawArea(s) {
  const q = s.series, u = timeUnit(), a = S.areaUnit;
  if (!q) { surface($('plot-position-canvas'), $('plot-position-box')); return; }
  const v = q._pos || (q._pos = f32(q.area)), used = S.P.used_frames, xs = [], ys = [];
  for (let j = 0; j < v.length; j++) { xs.push(used[q.k + j] * u.f); ys.push(v[j] === v[j] ? v[j] * a.f : null); }
  const top = Math.max.apply(null, ys.filter(isNum).concat(1e-9)) * 1.1, p = new Plot('plot-position', { x: timeRange(), y: [0, top], xTitle: u.title, yTitle: 'Area (' + a.text + ')', left: top >= 1000 ? 52 : 44 });
  if (!p.ok) return;
  p.line(xs, ys, tok('plot-ink'), 1.5); p.now(); p.done();
}
function drawAlong(s) {
  const fr = resultFrame(S.frame), u = speedUnit(), xs = [], ys = [];
  let d = 0;
  if (fr) fr.segs.filter((g) => g.edge === s.id).forEach(function (g) {
    if (xs.length) { xs.push(d); ys.push(null); }
    for (let i = g.a; i < g.a + g.n; i++) { if (i > g.a) d += Math.hypot(fr.x[i] - fr.x[i - 1], fr.y[i] - fr.y[i - 1]); xs.push(d); ys.push(fr.v && fr.v[i] === fr.v[i] ? fr.v[i] * u.f : null); }
  });
  const ok = ys.filter(isNum), lag = S.P.used && S.P.used.lag;
  setText($('plot-along-note'), !xs.length ? 'not seen in frame ' + S.frame : !ok.length ? 'no speeds in frame ' + S.frame : '±' + lag + ' frames, at frame ' + S.frame);
  if (!xs.length || !d) { surface($('plot-along-canvas'), $('plot-along-box')); return; }
  const l = lengthUnit(d), lo = Math.min(0, percentile(ok, 1)), hi = Math.max(0, percentile(ok, 99)), span = hi - lo || scaleMax().shown, t = tenFor(span * 1.3);
  const p = new Plot('plot-along', { x: [0, d * l.f], y: [(lo - span * 0.15) * t.f, (hi + span * 0.15) * t.f], xTitle: (isDomains() ? 'Along the outline (' : 'Along the step (') + l.text + ')', yTitle: withTen(t, u.axis) });
  if (!p.ok) return;
  p.rule(0, true);
  p.line(xs.map((x) => x * l.f), ys.map((y) => (y === null ? null : y * t.f)), tok('plot-ink'), 1.4);
  p.done();
}
function positionText(s) {
  const q = s.series, pos = q._pos || (q._pos = f32(q.pos)), rows = ['Frame\tPosition (px)\tFitted line (px)'];
  for (let j = 0; j < pos.length; j++) if (pos[j] === pos[j]) { const f = S.P.used_frames[q.k + j]; rows.push(f + '\t' + pos[j].toFixed(4) + '\t' + (q.y0 + q.v * (f - q.t0)).toFixed(4)); }
  return { n: rows.length - 1, text: rows.join('\n') + '\n' };
}

/* ======================================================================
 * 14  Sections, stages, menus, tooltip, dialogs
 * ====================================================================== */
function foldSection(key, open, byUser) {
  const t = $('sec-' + key).querySelector('.section__toggle');
  if (!t) return;
  setAttr(t, 'aria-expanded', open); show($('sec-' + key + '-body'), open);
  if (byUser) { prefs.folds[key] = open; savePrefs(); }
  if (key === 'selected' && open) drawInspector();
  if (key === 'area') drawStage();
}
function openMore(key, open) {
  setAttr($('more-' + key + '-toggle'), 'aria-expanded', open); show($('more-' + key + '-body'), open);
  if (key === 'find') renderSections();
}
function setStage(stage, quiet) {
  if (S.stage !== stage) setDrawing(false);
  S.stage = stage;
  setAttr($('app'), 'data-stage', stage);
  /* focus never stays inside the panel that is put away ("Continue to analysis"): it goes to the new stage's tab */
  const away = doc.activeElement && doc.activeElement !== doc.body && $('panel-' + (stage === 'analysis' ? 'preprocess' : 'analysis')).contains(doc.activeElement);
  ['preprocess', 'analysis'].forEach(function (s) { const on = s === stage, t = $('tab-' + s); setAttr(t, 'aria-selected', on); t.tabIndex = on ? 0 : -1; show($('panel-' + s), on); });
  if (away) $('tab-' + stage).focus();
  if (quiet) return;
  renderDock(); renderInspector(); renderLegend(); renderFind(); drawStage(); sendSoon(0); saveView();
  if (stage === 'analysis' && S.tab === 'checkline' && S.line && !S.kymo && !S.readonly) askKymograph();
}
function setTheme(name) {
  root.dataset.theme = name; prefs.theme = name; savePrefs();
  $$('input[name="theme"]').forEach((x) => { x.checked = x.value === name; });
  redrawAll();
}
function redrawAll() {
  forgetColours(); renderLegend.last = ''; $('families-body')._key = '';
  drawStage(); paintTimeline(); renderLegend();
  if (resultHere()) { renderDock(); renderInspector(); }
}
/* Everything, from the state. */
function renderAll() {
  const kind = kindNow(), m = S.movie;
  setAttr($('app'), 'data-kind', kind);
  $$('[data-kind]').forEach((el) => { if (el.id !== 'app' && el.getAttribute('role') !== 'tabpanel' && !el.classList.contains('row')) show(el, el.dataset.kind.split(' ').indexOf(kind) >= 0); });
  setText($('movie-name'), m ? m.name : ''); setText($('movie-facts'), m ? fmt(m.width) + ' × ' + fmt(m.height) + ' px' + DOT + fmt(m.n_frames) + ' frames' : '');
  show($('movie-units'), !!m); show($('movie').querySelector('.movie__sep'), !!m);
  doc.title = m ? m.name + ' – EdgeTrack' : 'EdgeTrack';
  renderFrame(); renderRange(); paintTimeline();
  renderSettings(); renderFound(); renderFind(); renderRun(); renderNotes(); renderDock(); renderInspector(); renderLegend(); drawStage(); renderStageChips();
  $$('.timeline button, .timeline input, .timeline select').forEach((x) => { x.disabled = !m; });
}

/* ---- menus ---- */
let menuOpen = null;
function openMenu(menu, owner, x, y) {
  closeMenu();
  show(menu, true);
  const b = owner && x === undefined ? owner.getBoundingClientRect() : null;
  const w = menu.offsetWidth || 200, h = menu.offsetHeight || 100;
  menu.style.left = Math.round(clamp(b ? b.left : x, 4, Math.max(4, window.innerWidth - w - 8))) + 'px';
  menu.style.top = Math.round(clamp(b ? b.bottom + 4 : y, 4, Math.max(4, window.innerHeight - h - 8))) + 'px';
  if (owner && owner.hasAttribute('aria-expanded')) setAttr(owner, 'aria-expanded', true);
  menuOpen = { menu: menu, owner: owner };
  const first = menu.querySelector('button.menu__item:not([disabled])'); if (first) first.focus();
}
function closeMenu(back) {
  if (!menuOpen) return false;
  const m = menuOpen; menuOpen = null;
  show(m.menu, false);
  if (m.owner && m.owner.hasAttribute('aria-expanded')) setAttr(m.owner, 'aria-expanded', false);
  if (back && m.owner) m.owner.focus();
  return true;
}
function menuItem(label, key, run) {
  const b = fromTemplate('tpl-menu-item');
  b.querySelector('.menu__label').textContent = label; b.querySelector('.menu__key').textContent = key || '';
  b.addEventListener('click', () => { closeMenu(true); run(); });
  return b;
}
function showOpenMenu() {
  if (menuOpen && menuOpen.menu === $('open-menu')) { closeMenu(true); return; }
  const box = $('menu-recent'), list = S.recent.filter((p) => !S.movie || p !== S.movie.path);
  box.textContent = '';
  list.slice(0, 8).forEach((p) => { const b = menuItem(p.split(/[\\/]/).pop(), '', () => openPath(p)); b.title = p; box.appendChild(b); });
  show($('menu-recent-rule'), list.length > 0); show($('menu-recent-head'), list.length > 0);
  openMenu($('open-menu'), $('open-button'));
}
function stepMenu(id, x, y, place) {
  const m = $('context-menu'), dom = isDomains(), s = stepById(id);
  m.textContent = '';
  m.appendChild(menuItem('Select ' + (dom ? 'domain ' : 'step ') + id, '', () => select(id)));
  if (!dom && s && s.series) m.appendChild(menuItem('Copy its position against time', '', () => { const t = positionText(s); copyText(t.text, 'Copied ' + plural(t.n, 'row')); }));
  if (!dom && !S.readonly && place) m.appendChild(menuItem('Draw a line across it', 'L', () => lineAcross(id, place)));
  if (S.sel) { const r = doc.createElement('div'); r.className = 'menu__rule'; r.setAttribute('role', 'separator'); m.appendChild(r); m.appendChild(menuItem('Clear the selection', 'Esc', () => select(0))); }
  openMenu(m, $('stage'), x, y);
}
/* A check line across a step at a point of it: 60 px to either side along its normal, kept inside the image. */
function lineAcross(id, h) {
  const fr = resultFrame(S.frame), s = h.seg, a = Math.max(s.a, h.i - 6), b = Math.min(s.a + s.n - 1, h.i + 6), tx = fr.x[b] - fr.x[a], ty = fr.y[b] - fr.y[a], l = Math.hypot(tx, ty) || 1, nx = -ty / l, ny = tx / l;
  const sh = shiftOf(S.frame, 'prepared'), reach = function (dir) { let r = 60; while (r > 4) { const x = h.x + dir * nx * r, y = h.y + dir * ny * r; if (x >= 0 && y >= 0 && x <= S.movie.width - 1 && y <= S.movie.height - 1) break; r -= 1; } return r; };
  const p = reach(-1), q = reach(1);
  S.line = [h.x - nx * p - sh[0], h.y - ny * p - sh[1], h.x + nx * q - sh[0], h.y + ny * q - sh[1]];
  select(id); S.kymo = null; setTab('checkline'); if (S.dockFolded) foldDock(false); askKymograph();
}

/* ---- tooltip ---- */
let tipTimer = 0, tipFor = null, byKeyboard = false;
const tipOwner = (n) => (n && n.closest ? n.closest('[data-tip],[data-keys],[data-col][title]') : null);
function tipParts(el) {
  let text = el.dataset.tip || '', method = el.dataset.method || '', keys = el.dataset.keys || '';
  const row = el.classList.contains('row__label') ? el.parentNode : null;
  if (row) {
    const n = row.dataset.setting, rec = recommendation(n);
    if (rec && rec.why && ALWAYS_WHY.indexOf(n) < 0) text += ' Recommended ' + spoken(n, rec.value) + ': ' + lowerFirst(whyOf(n, rec));
    if (row.dataset.state === 'changed' && !S.readonly) keys = 'Double-click to reset' + (DETECT.indexOf(n) >= 0 ? ', hold to compare' : '');
  }
  return { text: text, method: method, keys: keys && !row ? 'Key: ' + keys : keys };
}
function showTip(el) {
  hideTip();
  if (!el.isConnected || (menuOpen && !menuOpen.menu.contains(el))) return;
  const t = tipParts(el), tip = $('tip');
  if (!t.text && !t.method && !t.keys) return;
  ['text', 'method', 'keys'].forEach((k) => { setText($('tip-' + k), t[k]); show($('tip-' + k), !!t[k]); });
  show(tip, true);
  const b = el.getBoundingClientRect(), w = tip.offsetWidth || 264, h = tip.offsetHeight || 60;
  const below = b.bottom + 8 + h < window.innerHeight;
  tip.style.left = Math.round(clamp(b.left, 4, Math.max(4, window.innerWidth - w - 8))) + 'px';
  tip.style.top = Math.round(below ? b.bottom + 8 : Math.max(4, b.top - h - 8)) + 'px';
  el.setAttribute('aria-describedby', 'tip'); tipFor = el;
}
function hideTip() {
  clearTimeout(tipTimer);
  if (!tipFor) return false;
  tipFor.removeAttribute('aria-describedby'); tipFor = null; show($('tip'), false);
  return true;
}
const HINTS = [
  ['#tl-first,#tl-last,#timeline-box,.tl__scrub', () => 'Drag the brackets on the timeline to change the frames in use'],
  ['#stage', () => (S.drawing ? 'Drag from A to B, across the steps' : boxMode() ? 'Drag to draw the area, or drag its sides' : overlayMode() === 'result' && !S.hover ? 'Click a ' + (isDomains() ? 'domain' : 'step') + ' to select it' + DOT + 'wheel zooms' + DOT + 'double click fits' : '')],
  ['#dock-resize', () => 'Drag to change the height of the results, double click for the usual height'],
  ['#plot-position,#plot-coverage,#plot-front,#plot-domains', () => 'Click to go to that frame'],
  ['#plot-kymograph', () => 'Click a line to select the step'],
];
function hintFor(node) {
  if (S.readonly && node && node.closest && node.closest('.timeline')) return setText($('status-hint'), '');
  for (const h of HINTS) if (node && node.closest && node.closest(h[0])) return setText($('status-hint'), h[1]());
  setText($('status-hint'), '');
}

/* ---- dialogs ---- */
let dialogBack = null;
function showDialog(d) { closeMenu(); hideTip(); dialogBack = doc.activeElement; if (!d.open) d.showModal(); }
function backOnClose(d) {
  d.addEventListener('close', () => {
    const back = dialogBack; dialogBack = null;
    if (!d.contains(doc.activeElement)) return;
    if (back && back !== doc.body && back.isConnected) back.focus();
    if (d.contains(doc.activeElement)) $('stage').focus();
  });
}
function shutDialog(d) { const back = dialogBack; if (d.open) d.close(); if (back && back !== doc.body && back.isConnected) back.focus(); if (d.contains(doc.activeElement)) $('stage').focus(); dialogBack = null; }
let chosen = null;
function openDialog(error) {
  if (S.readonly) return;
  $('open-notices').textContent = ''; chosen = null; setText($('open-file-name'), '');
  if (error) notice('open-notices', 'error', esc(error));
  showDialog($('open-dialog'));
  $('open-path').focus(); $('open-path').select();
}
async function opened(promise) {
  try {
    await promise;
    S.job = Object.assign({}, S.job, { busy: true, job: 'open', stage: 'Reading the movie', fraction: null, done: null, total: null, seconds_left: null, name: '', error: null });
    if ($('open-dialog').open) shutDialog($('open-dialog'));
    pausePlay(); showJob(S.job); renderFound(); renderRun(); poll(100);
    return true;
  } catch (e) { if (!$('open-dialog').open) openDialog(e.message); else notice('open-notices', 'error', esc(e.message)); return false; }
}
const openPath = (p) => opened(call('open', { path: p }));
const openDemo = () => opened(call('demo', {}));
const GOOD = /\.(tiff?|avi|mp4|mov|mkv|gif|npy|npz)$/i;
function upload(file) {
  if (!GOOD.test(file.name)) { const e = 'This file could not be read as a movie (' + file.name + '). Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files.'; if ($('open-dialog').open) notice('open-notices', 'error', esc(e)); else openDialog(e); return; }
  jobLine({ text: 'Copying ' + esc(file.name) + '…', value: null });
  $('open-ok').disabled = true;
  return opened(call('upload?name=' + encodeURIComponent(file.name), null, { method: 'POST', headers: headers({ 'Content-Type': 'application/octet-stream' }), body: file })).then(() => { $('open-ok').disabled = false; });
}
function submitOpen() {
  if (chosen) return upload(chosen);
  const p = $('open-path').value.trim().replace(/^["']|["']$/g, '');
  if (!p) return notice('open-notices', 'error', 'Type where the file is, or choose a file.');
  openPath(p);
}
/* Names of files and folders are offered while a path is typed. */
const offerPaths = later(async function () {
  const v = $('open-path').value, cut = Math.max(v.lastIndexOf('/'), v.lastIndexOf('\\')), dir = cut > 0 ? v.slice(0, cut) : cut === 0 ? '/' : S.startDir || '';
  if (offerPaths.dir === dir) return;
  offerPaths.dir = dir;
  try {
    const a = await call('ls?dir=' + encodeURIComponent(dir)), list = $('open-paths'); list.textContent = '';
    a.entries.slice(0, 400).forEach((e) => { const o = doc.createElement('option'); o.value = e.path + (e.type === 'dir' ? '/' : ''); if (e.size) o.textContent = e.size; list.appendChild(o); });
  } catch (e) { /* no suggestions then */ }
}, 150);

function saveDialog() {
  if (S.readonly || !S.P) return;
  $('save-notices').textContent = ''; $('save-folder').value = $('save-folder')._mine || S.saveDir;
  pointsCheck();
  showDialog($('save-dialog')); $('save-folder').focus();
}
/* The table of every point is large and slow to write: offered on its own, unticked, with its size. */
function pointsCheck() {
  let box = $('save-points');
  if (!box) {
    const lab = $('save-tables').closest('.check').cloneNode(true), inp = lab.querySelector('input');
    inp.id = 'save-points'; inp.name = 'points'; inp.checked = false;
    lab.querySelector('.check__text').firstChild.textContent = 'Speed of every point';
    $('save-tables').closest('.check').after(lab);
    box = inp;
  }
  const lab = box.closest('.check'), has = (S.P.files || []).some((f) => f.name === 'points.csv');
  show(lab, has);
  if (!has) { box.checked = false; return; }
  const mb = pointsMB();
  setText(lab.querySelector('.check__note'), 'points.csv, one row per point per frame' + (mb ? ': about ' + sig(mb, 2) + ' MB, ' + roughly(Math.max(2, mb * 0.15)) + ' to write' : ''));
}
/* about 165 bytes a row (measured on 37_cropped.mp4: 247 MB for 1.5 million points) */
function pointsMB() {
  const o = S.P && S.P.overlay;
  if (!o || !o.frames) return null;
  let n = 0; o.frames.forEach((f) => { n += f.n || 0; });
  return n ? n * 165 / 1e6 : null;
}
async function submitSave() {
  const q = { dir: $('save-folder').value.trim() }; ['tables', 'settings', 'page', 'methods'].forEach((k) => { q[k] = $('save-' + k).checked; });
  q.points = !!($('save-points') && $('save-points').checked && !$('save-points').closest('.check').hidden);
  if (!q.tables && !q.settings && !q.page && !q.methods) return notice('save-notices', 'error', 'Nothing is chosen. Tick at least one thing to save.');
  const b = $('save-ok'); b.disabled = true; b.textContent = 'Saving…';
  jobLine({ text: 'Saving in <b>' + esc(q.dir || S.saveDir || '') + '</b>…' + (q.points ? ' points.csv takes a while' : ''), value: null });
  try {
    if (toSend().length) await send();
    const a = await call('save', q);
    if (q.dir !== S.saveDir) $('save-folder')._mine = q.dir;
    shutDialog($('save-dialog'));
    jobLine({ text: 'Saved ' + plural(a.files.length, 'file') + ' in <b>' + esc(a.dir) + '</b>' });
  } catch (e) { $('save-notices').textContent = ''; notice('save-notices', 'error', esc(e.message)); jobLine({ mark: 'error', text: 'Not saved' }); }
  b.disabled = false; b.textContent = 'Save';
}
/* Help: two short texts in the same dialog. */
const HOW = {
  height: 'An edge is where the brightness steps from one terrace to the next. Its position is found to a fraction of a pixel.',
  lines: 'An edge is a thin bright or dark line. Its middle is found to a fraction of a pixel; a wide band is followed by its two rims.',
  domains: 'The image is cut at the threshold into domains and background. The outline of every domain is followed, and the covered area is counted.',
};
function textDialog(title, paragraphs) {
  let d = $('text-dialog');
  if (!d) {
    d = doc.createElement('dialog'); d.className = 'dialog'; d.id = 'text-dialog'; d.setAttribute('aria-labelledby', 'text-title');
    d.innerHTML = '<div class="dialog__head"><h2 class="dialog__title" id="text-title"></h2></div><div class="dialog__body" id="text-body"></div><div class="dialog__foot"><span class="dialog__spring"></span><button class="btn" type="button" id="text-close">Close</button></div>';
    doc.body.appendChild(d); $('text-close').addEventListener('click', () => shutDialog(d)); backOnClose(d);
  }
  setText($('text-title'), title); $('text-body').innerHTML = paragraphs.map((p) => '<p class="dialog__text">' + p + '</p>').join('');
  showDialog(d); $('text-close').focus();
}
function showHow() {
  const k = kindNow() || 'lines';
  textDialog('How the measurement works', [HOW[k],
    k === 'domains' ? 'Front speed is the growth of the area divided by the length of the outline, so it does not depend on following single points. Colours show the speed of each point of an outline over the frames before and after.'
      : 'Edges are followed from frame to frame. The speed of a step is the slope of its position against time over all the frames in which it is seen, with the standard error of that slope. Colours show the speed of each point over the frames before and after.',
    k === 'domains' ? 'Positive speeds: the domain grows. Negative: it shrinks.' : 'Positive speeds: the step advances over the lower terrace (growth). Negative: it retreats (dissolution). A speed below the limit cannot be told from zero.',
    'Every setting starts at the value recommended for this movie; the small notch marks it. A dot shows a setting that was changed, and the arrow takes it back.']);
}
const showAbout = () => textDialog('About EdgeTrack', ['EdgeTrack ' + esc(S.version || (S.P && S.P.made && S.P.made.version) || '') + '. It finds, follows and measures step edges in atomic force microscopy movies.',
  S.readonly ? 'This page holds saved results. It needs neither EdgeTrack nor a network.' : 'It runs on this computer only. Movies are read, never changed, and nothing is sent anywhere.']);

/* ======================================================================
 * 15  Wiring, keys, start
 * ====================================================================== */
/* One stop for Tab, arrows inside. */
function roving(box, items, activate) {
  box.addEventListener('keydown', function (e) {
    const d = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1 }[e.key], list = items().filter((x) => !x.hidden && !x.disabled);
    if (!d && e.key !== 'Home' && e.key !== 'End' || !list.length) return;
    const k = list.indexOf(doc.activeElement), n = e.key === 'Home' ? 0 : e.key === 'End' ? list.length - 1 : (k + d + list.length) % list.length;
    e.preventDefault(); e.stopPropagation(); list[n].focus(); activate(list[n]);
  });
}
function wire() {
  findRows();
  /* a segment keeps its name when its words are hidden (the saved page shows only the chosen one) */
  $$('.seg__input').forEach((x) => { const l = x.closest('label'); if (l && !x.hasAttribute('aria-label')) x.setAttribute('aria-label', l.textContent.trim()); });
  /* the dock's tab list always has a selected tab, also while the dock waits hidden for results */
  if (!$$('.dtab').some((b) => b.getAttribute('aria-selected') === 'true')) { setAttr($('dtab-overview'), 'aria-selected', true); $('dtab-overview').tabIndex = 0; }
  $('set-between-a') && [0, 1].forEach((i) => R.between.fields[i].setAttribute('inputmode', 'numeric'));
  /* top bar */
  ['preprocess', 'analysis'].forEach((s) => $('tab-' + s).addEventListener('click', () => setStage(s)));
  roving($('stages'), () => [$('tab-preprocess'), $('tab-analysis')], (b) => setStage(b.dataset.stage));
  $('open-button').addEventListener('click', showOpenMenu); $('save-button').addEventListener('click', saveDialog);
  $('help-button').addEventListener('click', () => { if (menuOpen && menuOpen.menu === $('help-menu')) closeMenu(true); else openMenu($('help-menu'), $('help-button')); });
  $('menu-open-file').addEventListener('click', () => { closeMenu(true); openDialog(); }); $('menu-open-demo').addEventListener('click', () => { closeMenu(true); openDemo(); });
  $('menu-how').addEventListener('click', () => { closeMenu(true); showHow(); }); $('menu-about').addEventListener('click', () => { closeMenu(true); showAbout(); });
  $$('input[name="theme"]').forEach((x) => x.addEventListener('change', () => { if (x.checked) setTheme(x.value); }));
  $('movie-units').addEventListener('click', () => { setStage('preprocess'); foldSection('size', true); const f = R.image_width.field; if (f.scrollIntoView) f.scrollIntoView({ block: 'center' }); f.focus(); });
  /* panel */
  $$('.section__toggle').forEach((t) => t.addEventListener('click', () => foldSection(t.closest('.section').dataset.section, t.getAttribute('aria-expanded') !== 'true', true)));
  $$('.section__reset').forEach((b) => b.addEventListener('click', () => resetSection(b.closest('.section').dataset.section)));
  ['measured', 'find'].forEach((k) => $('more-' + k + '-toggle').addEventListener('click', () => openMore(k, $('more-' + k + '-toggle').getAttribute('aria-expanded') !== 'true')));
  $('recipe').addEventListener('click', () => setStage('preprocess')); $('continue-button').addEventListener('click', () => setStage('analysis'));
  $('run-button').addEventListener('click', startRun); $('stop-button').addEventListener('click', stopJob); $('job-stop').addEventListener('click', stopJob);
  /* well */
  const st = $('stage');
  st.addEventListener('pointerdown', stageDown); st.addEventListener('pointermove', stageMove); st.addEventListener('pointerup', stageUp);
  st.addEventListener('pointercancel', () => { drag = null; S.boxDraft = null; S.lineDraft = false; toggle($('well'), 'is-panning', false); drawStage(); });
  st.addEventListener('pointerleave', () => { if (drag) return; S.pointer = null; hoverStep(0); readCursor(); });
  st.addEventListener('dblclick', () => { if (!S.drawing) zoomFit(); });
  st.addEventListener('wheel', function (e) { if (!S.movie) return; e.preventDefault(); const p = stagePoint(e), step = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY; zoomTo(placement().k * Math.exp(-clamp(step, -240, 240) * 0.0018), p[0], p[1]); readCursor(); }, { passive: false });
  st.addEventListener('contextmenu', function (e) { const p = stagePoint(e), h = hit(p[0], p[1]); if (!h) return; e.preventDefault(); stepMenu(h.id, e.clientX, e.clientY, h); });
  ['original', 'prepared'].forEach((v) => $('view-' + v).addEventListener('click', () => setView(v)));
  roving($('view-switch'), () => [$('view-original'), $('view-prepared')], (b) => setView(b.dataset.view));
  $('zoom-fit').addEventListener('click', zoomFit); $('zoom-actual').addEventListener('click', () => zoomTo(1)); $('zoom-in').addEventListener('click', () => zoomStep(1)); $('zoom-out').addEventListener('click', () => zoomStep(-1));
  /* timeline */
  $('frame').addEventListener('input', () => { pausePlay(); setFrame(+$('frame').value); });
  $('play-button').addEventListener('click', () => (S.playing ? pausePlay() : play()));
  $('play-rate').addEventListener('change', () => { prefs.rate = $('play-rate').value; savePrefs(); });
  const num = $('frame-number'), goTo = () => { if (!num._typing) return; num._typing = false; const q = numberIn(num.value), n = S.movie ? S.movie.n_frames - 1 : 0, bad = !q || q.v !== Math.round(q.v) || q.v < 0 || q.v > n; if (!bad) { pausePlay(); setFrame(q.v); } num.value = String(S.frame); };
  num.addEventListener('input', () => { num._typing = true; }); num.addEventListener('blur', goTo);
  num.addEventListener('keydown', function (e) { if (e.key === 'Enter') { goTo(); num.select(); } else if (e.key === 'Escape') { num._typing = false; num.value = String(S.frame); } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); num._typing = false; setFrame(S.frame + (e.key === 'ArrowUp' ? 1 : -1) * (e.shiftKey ? 10 : 1)); } });
  wireHandle('first'); wireHandle('last');
  /* dock */
  $$('.dtab').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
  roving($('dock-tabs'), () => $$('.dtab'), (b) => setTab(b.dataset.tab));
  $('dock-collapse').addEventListener('click', () => foldDock(!S.dockFolded));
  $('checkline-draw').addEventListener('click', () => setDrawing(!S.drawing));
  $('table-copy').addEventListener('click', () => { const t = tableText(); copyText(t.text, 'Copied ' + plural(t.n, 'row')); });
  $('table-csv').addEventListener('click', () => { const n = csvOf(S.tab); if (n) download(n); });
  $$('th[data-col]', $('steps-table')).forEach((th) => th.querySelector('button').addEventListener('click', function () { const c = th.dataset.col; S.sort = { col: c, dir: S.sort.col === c ? -S.sort.dir : 1 }; sortSteps(); saveView(); }));
  const body = $('steps-body'), rowAt = (e) => (e.target.closest ? e.target.closest('tr') : null);
  body.addEventListener('click', (e) => { const r = rowAt(e); if (r) { select(+r.dataset.step, true); bringFrame(+r.dataset.step); } });
  body.addEventListener('mouseover', (e) => { const r = rowAt(e); hoverStep(r ? +r.dataset.step : 0); }); body.addEventListener('mouseleave', () => hoverStep(0));
  body.addEventListener('keydown', function (e) {
    const r = rowAt(e), d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!r) return;
    if (d) { const n = d > 0 ? r.nextElementSibling : r.previousElementSibling; if (n) { select(+n.dataset.step); n.focus(); } } else if (e.key === 'Enter' || e.key === ' ') { select(+r.dataset.step, true); bringFrame(+r.dataset.step); } else return;
    e.preventDefault(); e.stopPropagation();
  });
  $$('input', $('colour-by')).forEach((x) => x.addEventListener('change', () => { if (x.checked) { S.colour = prefs.colour = x.value; S.overlay = 'result'; savePrefs(); drawStage(); renderLegend(); } }));
  $('show-unmeasured').addEventListener('change', function () { S.showUnmeasured = this.checked; prefs.unmeasured = this.checked; savePrefs(); drawStage(); renderLegend(); });
  $('dim-image').addEventListener('change', function () { S.dim = prefs.dim = this.checked; savePrefs(); drawStage(); });
  ['ratio-a', 'ratio-b'].forEach((id, i) => $(id).addEventListener('change', function () { S.ratio[i] = +this.value; nameFamilies(); }));
  ['plot-kymograph', 'plot-position', 'plot-coverage', 'plot-front', 'plot-domains'].forEach(wirePlot);
  $('export-save').addEventListener('click', saveDialog); $('methods-copy').addEventListener('click', () => copyText(S.P.methods || '', 'Copied the methods text'));
  wireResize();
  /* dialogs */
  const list = doc.createElement('datalist'); list.id = 'open-paths'; $('open-dialog').appendChild(list); $('open-path').setAttribute('list', 'open-paths');
  $('open-path').addEventListener('input', () => { chosen = null; setText($('open-file-name'), ''); offerPaths(); }); $('open-path').addEventListener('focus', offerPaths);
  $('open-choose').addEventListener('click', () => $('open-file').click());
  $('open-file').addEventListener('change', function () { chosen = this.files && this.files[0] || null; setText($('open-file-name'), chosen ? chosen.name : ''); this.value = ''; if (chosen) $('open-ok').focus(); });
  $('open-demo').addEventListener('click', openDemo); $('open-ok').addEventListener('click', submitOpen); $('save-ok').addEventListener('click', submitSave);
  $('open-cancel').addEventListener('click', () => shutDialog($('open-dialog'))); $('save-cancel').addEventListener('click', () => shutDialog($('save-dialog')));
  /* Esc closes a dialog without our help: focus still goes back to what opened it */
  backOnClose($('open-dialog')); backOnClose($('save-dialog'));
  $('open-form').addEventListener('submit', (e) => { e.preventDefault(); submitOpen(); }); $('save-form').addEventListener('submit', (e) => { e.preventDefault(); submitSave(); });
  ['open-path', 'save-folder'].forEach((id, i) => $(id).addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); if (i) submitSave(); else submitOpen(); } }));
  /* files dropped anywhere */
  doc.addEventListener('dragover', (e) => { if (S.readonly || !e.dataTransfer) return; e.preventDefault(); toggle($('well'), 'is-drop', true); });
  doc.addEventListener('dragleave', (e) => { if (!e.relatedTarget) toggle($('well'), 'is-drop', false); });
  doc.addEventListener('drop', (e) => { toggle($('well'), 'is-drop', false); if (S.readonly || !e.dataTransfer || !e.dataTransfer.files || !e.dataTransfer.files.length) return; e.preventDefault(); upload(e.dataTransfer.files[0]); });
  /* tooltips, hints, menus */
  doc.addEventListener('mouseover', function (e) { const o = tipOwner(e.target); if (o !== tipFor) { hideTip(); if (o) tipTimer = setTimeout(() => showTip(o), 500); } hintFor(e.target); });
  doc.addEventListener('mouseleave', () => { hideTip(); hintFor(null); });
  doc.addEventListener('focusin', function (e) { if (!byKeyboard) return; const o = tipOwner(e.target); if (o && o === e.target) showTip(o); else hideTip(); });
  doc.addEventListener('pointerdown', function (e) { byKeyboard = false; hideTip(); if (menuOpen && !menuOpen.menu.contains(e.target) && !(menuOpen.owner && menuOpen.owner.contains(e.target))) closeMenu(); }, true);
  doc.addEventListener('keydown', function (e) { shiftDown = e.shiftKey; if (e.key === 'Tab' || /^Arrow/.test(e.key)) byKeyboard = true; }, true);
  doc.addEventListener('keyup', (e) => { shiftDown = e.shiftKey; }, true);
  doc.addEventListener('pointermove', (e) => { shiftDown = !!e.shiftKey; }, true);
  $$('.menu').forEach((m) => m.addEventListener('keydown', function (e) {
    const items = $$('button.menu__item', m).filter((b) => !b.disabled), k = items.indexOf(doc.activeElement), d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (d) { e.preventDefault(); e.stopPropagation(); items[(k + d + items.length) % items.length].focus(); } else if (e.key === 'Tab') closeMenu(true);
  }));
  doc.addEventListener('keydown', keys);
  window.addEventListener('resize', perFrame(resized));
  if (typeof ResizeObserver === 'function') { const ro = new ResizeObserver(perFrame(resized)); ['well', 'timeline-box', 'dock-body', 'panel'].forEach((id) => ro.observe($(id))); }
  if (doc.fonts && doc.fonts.ready) doc.fonts.ready.then(() => redrawAll());
  window.addEventListener('pagehide', () => { /* the last view is written at once */ });
}
function resized() { drawStage(); paintTimeline(); renderLegend.last = ''; renderLegend(); if (resultHere()) { drawDockPlots(); drawInspector(); } }
/* A row of the table was clicked: go to a frame in which the step is seen. */
function bringFrame(id) {
  const s = stepById(id), fr = resultFrame(S.frame);
  if (!s || fr && fr.segs.some((g) => g.edge === id)) return;
  if (S.frame >= s.first && S.frame <= s.last && fr) {               // a gap: the nearest frame with it
    const l = S.P.used_frames, k = lowerBound(l, S.frame);
    for (let d = 1; d < 40; d++) for (const j of [k + d, k - d]) if (l[j] >= s.first && l[j] <= s.last) { const f = resultFrame(l[j]); if (f && f.segs.some((g) => g.edge === id)) return setFrame(l[j]); }
  }
  setFrame(S.frame < s.first ? s.first : s.last);
}
function wireResize() {
  const h = $('dock-resize');
  let from = null;
  const now = () => $('dock').getBoundingClientRect().height, set = (v) => { v = Math.round(clamp(v, 120, window.innerHeight * 0.6)); root.style.setProperty('--h-dock', v + 'px'); prefs.dockHeight = v; savePrefs(); resized(); };
  h.addEventListener('pointerdown', (e) => { if (e.button) return; from = { y: e.clientY, h: now() }; if (h.setPointerCapture && e.pointerId !== undefined) try { h.setPointerCapture(e.pointerId); } catch (err) { /* pointer gone */ } });
  h.addEventListener('pointermove', (e) => { if (from) { if (S.dockFolded) foldDock(false); set(from.h + from.y - e.clientY); } });
  ['pointerup', 'pointercancel'].forEach((t) => h.addEventListener(t, () => { from = null; }));
  h.addEventListener('dblclick', () => { root.style.removeProperty('--h-dock'); delete prefs.dockHeight; savePrefs(); resized(); });
  h.addEventListener('keydown', (e) => { const d = { ArrowUp: 16, ArrowDown: -16 }[e.key]; if (d) { e.preventDefault(); e.stopPropagation(); set(now() + d); } });
}
const typing = (el) => el && (el.tagName === 'TEXTAREA' || el.isContentEditable || el.tagName === 'INPUT' && !/^(checkbox|radio|range|button|file)$/.test(el.type));
function keys(e) {
  if (e.ctrlKey || e.metaKey) {
    const k = e.key.toLowerCase();
    if (e.altKey || e.shiftKey || S.readonly || k !== 'o' && k !== 's') return;
    e.preventDefault();
    if (doc.querySelector('dialog[open]')) return;
    if (k === 'o') openDialog(); else saveDialog();
    return;
  }
  if (doc.querySelector('dialog[open]') || e.altKey) return;
  if (e.key === 'Escape') {
    if (closeMenu(true) || hideTip()) return;
    if (S.drawing || S.lineDraft) { drag = null; S.lineDraft = false; S.line = S.kymo ? S.kymo.held : S.line; setDrawing(false); drawStage(); return; }
    if (S.boxDraft) { drag = null; S.boxDraft = null; renderSettings(); drawStage(); return; }
    if (S.sel) select(0);
    return;
  }
  const el = doc.activeElement;
  if (typing(el) || menuOpen || !S.movie) return;
  const pick = el && (el.tagName === 'SELECT' || el.type === 'radio' || el.type === 'range' && el.id !== 'frame');
  const press = el && (el.tagName === 'BUTTON' || el.type === 'checkbox');
  switch (e.key) {
    case ' ': if (press && el.id !== 'play-button' || pick && el.tagName === 'SELECT' || el && el.type === 'radio') return; if (S.playing) pausePlay(); else play(); break;
    case 'ArrowLeft': case 'ArrowRight': if (pick) return; pausePlay(); setFrame(S.frame + (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1)); break;
    case 'Home': case 'End': { if (pick) return; const l = playList(); pausePlay(); setFrame(e.key === 'Home' ? l[0] : l[l.length - 1]); break; }
    case '1': setStage('preprocess'); break;
    case '2': setStage('analysis'); break;
    case 'b': case 'B': setView(S.view === 'original' ? 'prepared' : 'original'); break;
    case 'f': case 'F': zoomFit(); break;
    case '+': case '=': zoomStep(1); break;
    case '-': zoomStep(-1); break;
    case 'l': case 'L': if (S.readonly || !S.P || isDomains()) return; if (S.stage !== 'analysis') setStage('analysis'); setDrawing(!S.drawing); break;
    default: return;
  }
  e.preventDefault();
}

/* ---- the saved page: the same interface, without a server -------------------- */
function startSaved(P) {
  S.readonly = true; S.version = P.made && P.made.version;
  S.movie = Object.assign({ id: 0, source: 'saved' }, P.movie); S.look = P.look || null;
  S.settings = P.settings || {}; S.used = Object.assign({}, P.used); S.changed = (P.changed || []).slice(); S.shift = P.shift; S.usedFrames = P.used_frames.length;
  UNIT_NAMES.forEach((n) => { if (P.settings && P.settings[n] !== undefined && P.settings[n] !== null) S.used[n] = P.settings[n]; });
  S.result = { id: P.id, kind: P.kind, up_to_date: true, changed_since: [], frames: P.used_frames.length, seconds: P.made && P.made.seconds };
  S.view = (P.images && P.images.view) || 'prepared'; S.names = {};
  $('app').classList.add('is-readonly');
  takeResult(P);
  if (P.kymograph) { const k = P.kymograph; k.held = k.line; k.tracks.forEach((t) => { t.f = f32(t.frame); t.at = f32(t.s); }); S.kymo = k; S.line = k.line; if (k.image) { const im = new Image(); im.onload = () => { k.img = im; drawKymograph(); }; im.src = 'data:' + k.image.type + ';base64,' + k.image.data; } }
  const day = P.made && P.made.finished ? new Date(P.made.finished) : null;
  const note = '<b>Saved results, read only.</b> ' + esc(P.movie.name) + (day && !isNaN(day) ? ', measured on ' + day.getDate() + ' ' + ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][day.getMonth()] + ' ' + day.getFullYear() : '') + ' with EdgeTrack ' + esc(String(S.version || '').replace(/^(\d+\.\d+)\.0$/, '$1')) + '.';
  ['preprocess', 'analysis'].forEach((s) => { $('readonly-note-' + s).innerHTML = note; show($('readonly-note-' + s), true); });
  $$('.panel input, .panel select, #set-line-width, #set-step-height').forEach((x) => { x.disabled = true; });
  S.frame = P.used_frames[Math.floor(P.used_frames.length / 2)];
  setStage('analysis', true); setFrame(S.frame); renderAll();
  jobLine({ text: S.result.seconds ? measuredText(S.result.frames, S.result.seconds) : '' });
}

async function startLive(app) {
  S.token = app.token || ''; S.version = app.version || ''; S.startDir = app.start_dir || '';
  jobLine({ text: 'Starting…' }); wellNote('Starting…'); renderAll(); wellNote('Starting…');
  let st;
  try { st = await call('state'); } catch (e) { wellNote(''); if (!S.offline) jobLine({ mark: 'error', text: esc(e.message) }); return; }
  await takeState(st);
  const j = S.job;
  if (j && j.busy) { showJob(j); poll(100); renderFound(); renderRun(); return; }
  if (!S.movie) { if (j && j.error) openDialog(j.error); else await openDemo(); return; }
  if (S.result && S.P) jobLine({ text: measuredText(S.result.frames, S.result.seconds) }); else if (S.look) jobEnded({ job: 'open' }, {});
  poll(4000);
}
function start() {
  const read = (id) => { const el = $(id); try { return el ? JSON.parse(el.textContent) : null; } catch (e) { return null; } };
  wire();
  if (prefs.theme) root.dataset.theme = prefs.theme;
  $$('input[name="theme"]').forEach((x) => { x.checked = x.value === (root.dataset.theme || 'dark'); });
  S.colour = prefs.colour || 'speed'; S.dim = !!prefs.dim; S.showUnmeasured = prefs.unmeasured !== false; S.dockFolded = !!prefs.dockFolded;
  if (prefs.rate) $('play-rate').value = prefs.rate;
  if (prefs.dockHeight) root.style.setProperty('--h-dock', prefs.dockHeight + 'px');
  foldSection('area', false);
  Object.keys(prefs.folds).forEach((k) => { if ($('sec-' + k)) foldSection(k, prefs.folds[k]); });
  if (prefs.ranOnce && !('follow' in prefs.folds)) foldSection('follow', false);
  const data = read('edgetrack-data'), app = read('edgetrack-app');
  if (data) startSaved(data);
  else if (app) startLive(app);
  else { jobLine({ mark: 'error', text: 'This page is opened by the program. Start EdgeTrack and use the address it shows.' }); renderAll(); }
}
window.EdgeTrack = { state: S, frames: Frames, setFrame: setFrame, select: select, placement: placement, resultFrame: resultFrame, frameCounts: frameCounts, shiftExtent: shiftExtent, judged: judged };
start();
}());

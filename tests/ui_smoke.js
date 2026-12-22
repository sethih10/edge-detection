/* Smoke test of the EdgeTrack 2 page (edgetrack/ui) without a browser.
 *
 *   NODE=$(ls -dt ~/.vscode-server/cli/servers/*\/server/node | head -1)
 *   $NODE tests/ui_smoke.js            all routes, about a minute
 *   $NODE tests/ui_smoke.js lines      only the routes whose name contains "lines"
 *
 * The page is assembled as edgetrack/viewer.py does it (style sheets and app.js
 * inside, the two data blocks before the script) and loaded into the harness of
 * _work/tools/pagedom.js.  A small fake server answers its fetch() calls with
 * answers recorded from the real server (tests/ui_fixtures/*.json.gz, made by
 * tests/ui_fixtures/record.py on trimmed parts of 37_cropped.mp4, 31.avi and
 * the synthetic demo).  Each route drives the page like a person and asserts on
 * what the screen says (page.outline()), on mechanical problems (page.audit())
 * and on the requests sent.
 *
 * The module also exports buildPage() and fakeServer() for drivers of
 * _work/tools/page_shot.js that picture the page.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const assert = require('assert');

const ROOT = path.resolve(__dirname, '..');
const UI = path.join(ROOT, 'edgetrack', 'ui');
const TOOLS = path.join(ROOT, '_work', 'tools');
const FIX = path.join(__dirname, 'ui_fixtures');

/* ---- the page, as the server serves it ------------------------------------------------ */
function buildPage(app, data) {
  let html = fs.readFileSync(path.join(UI, 'index.html'), 'utf8');
  const put = (tag, text) => { assert.ok(html.includes(tag), 'index.html has no ' + tag); html = html.replace(tag, () => text); };
  for (const css of ['tokens.css', 'fonts.css', 'app.css']) put('<link rel="stylesheet" href="' + css + '">', '<style>\n' + fs.readFileSync(path.join(UI, css), 'utf8') + '\n</style>');
  const js = (o) => (o ? JSON.stringify(o).replace(/</g, '\\u003c') : 'null');
  put('<script src="app.js"></script>', '<script id="edgetrack-app" type="application/json">' + js(app) + '</script>\n'
    + '<script id="edgetrack-data" type="application/json">' + js(data) + '</script>\n'
    + '<script>\n' + fs.readFileSync(path.join(UI, 'app.js'), 'utf8').replace(/<\/script/g, '<\\/script') + '\n</script>');
  return html;
}
const fixtures = {};
function fixture(name, file) {
  const f = file || path.join(FIX, name + '.json.gz');
  if (!fixtures[f]) fixtures[f] = JSON.parse(zlib.gunzipSync(fs.readFileSync(f)).toString('utf8'));
  return fixtures[f];
}
const clone = (o) => JSON.parse(JSON.stringify(o));

/* The saved page: the payload with pictures of the frames that were recorded. */
function savedPayload(rec) {
  const P = clone(rec.result), pics = rec.frames.prepared;
  const have = Object.keys(pics).map(Number).filter((i) => P.used_frames.includes(i)).sort((a, b) => a - b);
  P.images = { view: 'prepared', type: pics[have[0]].type, scale: 1.0, frames: have, data: have.map((i) => pics[i].data) };
  P.csv = {};
  Object.keys(rec.files || {}).forEach((n) => { P.csv[n] = rec.files[n]; });
  return P;
}

/* ---- a fake server ---------------------------------------------------------------------
 * movies: { path: fixture record }, start: the record open at the start (or null: nothing open).
 * o.runCalls: progress answers a run takes (3).  o.fail: { call: answer } to make calls fail. */
function fakeServer(movies, start, o) {
  o = o || {};
  const srv = { rec: start, phase: start ? 'look' : 'none', settings: null, version: 1, busy: null, polls: 0, log: [], stopped: false, error: null, fail: o.fail || {}, ranWith: null };
  const recOf = (p) => movies[p] || movies[Object.keys(movies).find((k) => path.basename(k) === path.basename(p || ''))] || null;
  function begin(rec) { srv.rec = rec; srv.settings = clone(rec.state_open.settings); srv.phase = 'look'; srv.ranWith = null; }
  if (start) begin(start);
  const rec = () => srv.rec;
  const recommended = () => { const r = {}; const L = rec().state_open.look.recommended; Object.keys(L).forEach((k) => { r[k] = L[k].value; }); return r; };
  const UNITS = ['pixel_size', 'unit', 'frame_interval', 'line_width', 'step_height'];
  function used() {
    const u = clone(rec().state_open.used), rr = recommended();
    Object.keys(srv.settings).forEach((k) => { if (srv.settings[k] !== null && srv.settings[k] !== undefined) u[k] = srv.settings[k]; else if (k in rr) u[k] = rr[k]; });
    ['pixel_size', 'unit', 'frame_interval'].forEach((k) => { delete u[k]; });   // as the real server: units live in `settings` only
    return u;
  }
  function changed(u) { const rr = recommended(); return Object.keys(rr).filter((k) => !UNITS.includes(k) && JSON.stringify(u[k]) !== JSON.stringify(rr[k])); }
  function settingsState() {
    const base = srv.phase === 'run' ? rec().state_run : rec().state_open, u = used();
    const out = { settings: clone(srv.settings), used: u, changed: changed(u), used_frames: base.used_frames, prepared_id: base.prepared_id + (changed(u).length ? 'x' : ''),
      shift: base.shift, estimate_seconds: base.estimate_seconds, result: null };
    if (srv.phase === 'run') {
      const r = clone(rec().state_run.result), ran = srv.ranWith || rec().state_run.used;
      r.changed_since = Object.keys(recommended()).filter((k) => !UNITS.includes(k) && JSON.stringify(u[k]) !== JSON.stringify(ran[k]));
      r.up_to_date = !r.changed_since.length;
      out.result = r;
    }
    return out;
  }
  function progress() {
    if (srv.busy) {
      srv.polls++;
      const p = clone(srv.busy === 'run' ? rec().progress_run : rec().progress_open);
      p.fraction = Math.min(0.95, srv.polls / (o.runCalls || 3));
      if (srv.polls >= (o.runCalls || 3)) {
        const job = srv.busy; srv.busy = null; srv.version++;
        if (job === 'run') { srv.phase = 'run'; srv.ranWith = used(); } else srv.phase = 'look';
        return Object.assign(clone(rec().progress_done), { job, version: srv.version, busy: false, stopped: false, error: srv.error });
      }
      return Object.assign(p, { version: srv.version });
    }
    return Object.assign(clone(rec() ? rec().progress_done : { busy: false, job: null }), { busy: false, job: srv.lastJob || (rec() ? 'open' : null), version: srv.version, stopped: srv.stopped, error: srv.error, has_result: srv.phase === 'run' });
  }
  function state() {
    if (!rec() || srv.phase === 'none') return { version: '2.0.0', start_dir: '/data/afm', movie: null, look: null, settings: {}, used: null, changed: [], used_frames: null, prepared_id: null, shift: null, estimate_seconds: null, result: null, job: progress(), save_dir: null, recent: [] };
    const base = clone(srv.phase === 'run' ? rec().state_run : rec().state_open);
    return Object.assign(base, settingsState(), { look: srv.busy === 'open' ? null : base.look, job: progress() });
  }
  function nearest(map, i) { const ks = Object.keys(map).map(Number); let best = ks[0]; ks.forEach((k) => { if (Math.abs(k - i) < Math.abs(best - i)) best = k; }); return map[best]; }
  const json = (j, status) => ({ status: status || 200, json: j });
  const err = (text, status, extra) => json(Object.assign({ error: text }, extra || {}), status || 400);
  srv.handle = function (url, init) {
    const u = new URL(url, 'http://127.0.0.1');
    const name = u.pathname.replace('/api/', '');
    let body = null;
    if (init && init.body && typeof init.body === 'string') { try { body = JSON.parse(init.body); } catch (e) { body = init.body; } }
    srv.log.push({ name, method: (init && init.method) || 'GET', query: Object.fromEntries(u.searchParams), body });
    const token = (init && init.headers && (init.headers['x-edgetrack-token'] || init.headers['X-EdgeTrack-Token'])) || u.searchParams.get('token');
    if (token !== 't0k3n') return err('wrong token', 403);
    if (srv.fail[name]) { const f = srv.fail[name]; if (typeof f === 'function') { const a = f(body, u); if (a) return a; } else return f; }
    const take = (s) => { if (s) Object.keys(s).forEach((k) => { srv.settings[k] = s[k]; }); };
    switch (name) {
      case 'state': return json(state());
      case 'progress': return json(progress());
      case 'ls': return json(rec() ? rec().ls : fixture('lines').ls);
      case 'open': case 'upload': case 'demo': {
        const r = name === 'demo' ? movies.demo : name === 'upload' ? recOf(u.searchParams.get('name') || '') : recOf(body.path);
        if (!r) { srv.error = name === 'open' ? 'There is no file at ' + body.path + '. Check the spelling, or choose the file instead.' : 'This file could not be read as a movie (' + (u.searchParams.get('name') || '') + '). Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files.'; srv.version++; srv.lastJob = 'open'; return json({ ok: true, job: 'open' }); }
        srv.error = null; begin(r); srv.busy = 'open'; srv.polls = 0; srv.lastJob = 'open';
        return json({ ok: true, job: 'open' });
      }
      case 'settings': take(body.settings); return json(Object.assign(settingsState(), { look_started: false }));
      case 'preview': {
        if (body.store !== false) take(body.settings);
        const rr = rec();
        let a = clone(nearest(rr.preview, body.i));
        const s = body.settings || {}, ch = rr.changed;
        if ((body.store !== false ? srv.settings[ch.name] : s[ch.name]) === ch.value) a = clone(ch.preview);
        a.i = body.i; a.seq = body.seq === undefined ? null : body.seq;
        if (a.frame) a.frame.i = body.i;
        a.settings = body.store === false ? null : settingsState();
        a.count_recommended = changed(used()).length ? nearest(rr.preview, body.i).count : a.count;
        return Object.assign(json(a), { delay: o.previewDelay || 0 });
      }
      case 'run': take(body && body.settings); srv.busy = 'run'; srv.polls = 0; srv.lastJob = 'run'; srv.stopped = false; return json({ ok: true, job: 'run' });
      case 'cancel': { const was = !!srv.busy; if (was) { srv.busy = null; srv.stopped = true; srv.version++; } return json({ ok: true, was_running: was }); }
      case 'result': return srv.phase === 'run' ? json(Object.assign(clone(rec().result), { settings: clone(srv.settings) })) : err('No result yet. Measure the movie first.');
      case 'series': return rec().series ? json(Object.assign(clone(rec().series), { step: body.step }, body.between ? { between: body.between } : {})) : err('This needs followed steps; a black and white movie has none.');
      case 'kymograph': return rec().kymograph ? json(Object.assign(clone(rec().kymograph), { line: body.line })) : err('This needs followed steps; a black and white movie has none.');
      case 'save': return json(Object.assign(clone(rec().save), body && body.dir ? { dir: body.dir } : {}));
      case 'file': { const t = rec().files[u.searchParams.get('name')]; return t === undefined ? err('No such file', 404) : { status: 200, text: t, headers: { 'content-type': 'text/csv' } }; }
      case 'frame': {
        const view = u.searchParams.get('view') || 'original', i = Number(u.searchParams.get('i'));
        const p = nearest(rec().frames[view] || rec().frames.original, i);
        return { status: 200, body: Buffer.from(p.data, 'base64'), headers: { 'content-type': p.type } };
      }
      default: return err('no such call', 404);
    }
  };
  srv.calls = (name) => srv.log.filter((e) => e.name === name);
  return srv;
}

/* ---- running the routes ------------------------------------------------------------- */
const BOXES = { '#well': [0, 40, 1080, 502], '#stage': [0, 40, 1080, 502], '#timeline-box': [164, 562, 900, 46], '.legend__bar': [944, 141, 8, 112],
  '.plot__box': [0, 0, 330, 150], '#plot-kymograph-box': [16, 690, 490, 160], '#plot-polar-box': [16, 690, 236, 180] };
function load(srv, opts) {
  const { loadPage } = require(path.join(TOOLS, 'pagedom.js'));
  opts = opts || {};
  const html = opts.html || buildPage(srv ? srv.rec ? srv.rec.app : { token: 't0k3n', start_dir: '/data/afm', version: '2.0.0' } : null, opts.data || null);
  const page = loadPage(html, Object.assign({ quiet: true, fetch: srv ? srv.handle : undefined, boxes: Object.assign({}, BOXES, opts.boxes || {}), url: 'http://127.0.0.1:8765/?token=t0k3n', dark: true }, opts.page || {}));
  return page;
}
async function settle(page, ms) {
  for (let k = 0; k < (ms || 2000) / 100; k++) { await page.settle(); page.tick(100); }
  await page.settle();
}
const has = (page, text) => assert.ok(page.outline().includes(text), 'the screen does not say "' + text + '":\n' + page.outline().slice(0, 6000));
const hasNot = (page, text) => assert.ok(!page.outline().includes(text), 'the screen should not say "' + text + '"');
function clean(page, allow) {
  const problems = page.audit().filter((p) => p.level === 'problem' && !(allow || []).some((a) => (p.text || p.message || JSON.stringify(p)).includes(a)));
  assert.deepStrictEqual(problems, [], 'audit:\n' + page.auditText());
  const thrown = page.errors.filter((e) => e.kind !== 'console.error' || !/not answering|nothing answers/.test(e.message));
  assert.deepStrictEqual(thrown.map((e) => e.message + '\n' + e.stack), [], 'errors');
}

module.exports = { buildPage, fakeServer, fixture, savedPayload, load, settle, BOXES, ROOT, TOOLS, FIX };

const routes = [];
const route = (name, fn) => routes.push({ name, fn });

/* ---- helpers for the routes ------------------------------------------------------------- */
const MOVIES = () => ({ '/data/afm/37_cropped.mp4': fixture('lines'), '/data/afm/31.avi': fixture('domains'), demo: fixture('height') });
async function opened(name, o) {
  const rec = fixture(name), srv = fakeServer(MOVIES(), rec, o), page = load(srv, o && o.load);
  await settle(page, 1500);
  return { rec, srv, page, user: page.user, E: page.window.EdgeTrack };
}
async function measured(name, o) {
  const t = await opened(name, o);
  t.user.click('#continue-button'); await settle(t.page, 800);
  t.user.click('#run-button'); await settle(t.page, 3000);
  assert.ok(t.E.state.P, 'no result after the run:\n' + t.page.outline().slice(0, 3000));
  return t;
}
const text = (page, id) => page.text('#' + id).replace(/\s+/g, ' ').trim();
const rowState = (page, name) => page.$('.row[data-setting="' + name + '"]').getAttribute('data-state');
const plainNum = (v, p) => String(Number(v.toPrecision(p)));
function commitField(user, sel, value) { user.type(sel, String(value), { clear: true }); user.key('Enter', { target: sel }); }
const posts = (srv, name) => srv.calls(name).filter((c) => c.method === 'POST');

/* ---- the routes ------------------------------------------------------------------------- */
route('lines: opening, first look, Preprocessing', async () => {
  const { rec, srv, page } = await opened('lines');
  const L = rec.state_open.look;
  has(page, '37_cropped.mp4');
  has(page, L.sentences[0]);
  has(page, 'recommended for this movie');
  assert.strictEqual(page.$('#set-first').value, String(L.first));
  assert.strictEqual(page.$('#set-last').value, String(L.last));
  assert.strictEqual(rowState(page, 'first'), 'auto');
  assert.ok(!page.isVisible('#dock'), 'the dock waits for results');
  assert.ok(srv.calls('state').length >= 1 && srv.calls('frame').length >= 1, 'state and a frame are asked for');
  assert.strictEqual(posts(srv, 'settings').length + posts(srv, 'run').length, 0, 'opening changes nothing on the server');
  srv.log.forEach((l) => assert.ok(l.name !== 'frame' || /^\d+$/.test(l.query.i) && l.query.v, 'frame address ' + JSON.stringify(l.query)));
  assert.ok(page.requests.every((r) => r.kind !== 'fetch' || r.headers['x-edgetrack-token'] === 't0k3n'), 'every call carries the token');
  has(page, 'First look done');
  clean(page);
});

route('lines: a setting departs from its recommendation and comes back', async () => {
  const { rec, srv, page, user } = await opened('lines');
  user.click('#continue-button'); await settle(page, 800);
  assert.strictEqual(page.window.EdgeTrack.state.stage, 'analysis');
  assert.ok(posts(srv, 'preview').length >= 1, 'Analysis shows the edges of the frame at once');
  has(page, 'in this frame');
  const ch = rec.changed;
  commitField(user, '#set-sensitivity', ch.value); await settle(page, 800);
  const last = posts(srv, 'preview').concat(posts(srv, 'settings')).pop();
  assert.strictEqual(last.body.settings.sensitivity, ch.value, 'the new value is sent');
  assert.strictEqual(rowState(page, 'sensitivity'), 'changed');
  assert.ok(text(page, 'hint-sensitivity').startsWith('Recommended ' + rec.state_open.look.recommended.sensitivity.value.toFixed(2)), text(page, 'hint-sensitivity'));
  assert.ok(/now finds \d+ edges? in this frame \(was \d+\)/.test(text(page, 'hint-sensitivity')), text(page, 'hint-sensitivity'));
  assert.ok(page.isVisible('#sec-find-reset'), 'Reset section appears');
  user.click('.row[data-setting="sensitivity"] .row__reset'); await settle(page, 800);
  const back = posts(srv, 'preview').concat(posts(srv, 'settings')).pop();
  assert.strictEqual(back.body.settings.sensitivity, null, 'reset sends null = follow the recommendation');
  assert.strictEqual(rowState(page, 'sensitivity'), 'auto');
  assert.ok(!page.isVisible('#sec-find-reset'));
  // a typed value that cannot be used
  user.type('#set-min-length', 'abc', { clear: true }); user.key('Enter', { target: '#set-min-length' }); await settle(page, 300);
  assert.ok(page.$('#set-min-length').closest('.field').classList.contains('is-invalid'), 'the field is marked');
  user.key('Escape', { target: '#set-min-length' }); await settle(page, 300);
  clean(page);
});

route('lines: live preview while a slider moves: one request at a time, the newest value last', async () => {
  const { srv, page, user } = await opened('lines', { previewDelay: 400 });
  user.click('#continue-button'); await settle(page, 1500);
  const before = posts(srv, 'preview').length;
  ['1.1', '1.2', '1.3', '1.4', '1.5'].forEach((v) => { user.setValue('#set-sensitivity-range', v); page.tick(40); });
  await page.settle(); page.tick(100); await page.settle();
  assert.ok(posts(srv, 'preview').length - before <= 1, 'at most one preview under way: ' + (posts(srv, 'preview').length - before));
  await settle(page, 2500);
  const sent = posts(srv, 'preview').slice(before);
  assert.ok(sent.length >= 1 && sent.length <= 3, 'previews sent: ' + sent.length);
  assert.strictEqual(sent[sent.length - 1].body.settings.sensitivity, 1.5, 'the newest value is sent last');
  const seq = sent[sent.length - 1].body.seq;
  assert.ok(typeof seq === 'number', 'previews carry seq');
  // an answer that the server marks stale is dropped and asked for again, without a tight loop
  srv.fail.preview = (b) => ({ status: 200, json: { i: b.i, seq: b.seq, stale: true, frame: null, settings: null } });
  const n0 = posts(srv, 'preview').length;
  user.setValue('#set-sensitivity-range', '1.6'); await settle(page, 1500);
  const again = posts(srv, 'preview').length - n0;
  assert.ok(again >= 2 && again <= 8, 'stale answers: asked again ' + again + ' times in 1.5 s');
  has(page, 'Looking for edges in this frame…');
  delete srv.fail.preview;
  await settle(page, 800);
  assert.ok(/^\d+ edges? in this frame$/.test(text(page, 'find-readout')), text(page, 'find-readout'));
  clean(page);
});

route('lines: run with progress and Stop, then a full run', async () => {
  const { srv, page, user } = await opened('lines', { runCalls: 6 });
  user.click('#continue-button'); await settle(page, 600);
  has(page, 'Measure the whole movie');
  user.click('#run-button'); await page.settle(); page.tick(700); await page.settle();
  assert.strictEqual(posts(srv, 'run').length, 1);
  assert.ok(page.isVisible('#run-progress'), 'progress replaces the button');
  has(page, 'Settings can be changed; they count for the next run.');
  assert.ok(page.isVisible('#job-stop'), 'Stop in the status line');
  user.click('#stop-button'); await settle(page, 1200);
  assert.strictEqual(posts(srv, 'cancel').length, 1);
  has(page, 'Stopped');
  assert.ok(!page.window.EdgeTrack.state.P, 'no result yet');
  user.click('#run-button'); await settle(page, 4000);
  assert.ok(page.isVisible('#dock'), 'results below the image');
  assert.strictEqual(srv.calls('result').length, 1, 'the result is fetched once');
  has(page, 'Results are up to date with these settings.');
  has(page, 'Measured');
  clean(page);
});

route('lines: steps table, selection, inspector, keys', async () => {
  const { rec, page, user, E } = await measured('lines');
  user.click('#dtab-steps'); await settle(page, 300);
  const rows = page.$$('#steps-body tr');
  assert.strictEqual(rows.length, rec.result.steps.length, 'every step of the movie is listed');
  const step = rec.result.steps.slice().sort((a, b) => b.n - a.n)[0];
  const row = rows.find((r) => r.dataset.step === String(step.id) || r.cells[0].textContent.trim() === String(step.id));
  user.click(row); await settle(page, 600);
  assert.strictEqual(E.state.sel, step.id);
  has(page, 'Step ' + step.id);
  assert.ok(page.isVisible('#plot-position-canvas'));
  assert.ok(page.canvasInfo('#plot-position-canvas').calls > 10, 'position against time is drawn');
  // sorting
  const head = page.$$('#steps-table thead th')[2];
  user.click(head.querySelector('button') || head); await settle(page, 200);
  assert.ok(page.$$('#steps-table thead th').some((th) => /ascending|descending/.test(th.getAttribute('aria-sort') || '')));
  // keys
  user.focus('#stage');
  const f0 = E.state.frame;
  user.key('ArrowRight'); await settle(page, 200);
  assert.notStrictEqual(E.state.frame, f0, 'Right moves the frame');
  user.key('b'); await settle(page, 200);
  assert.strictEqual(E.state.view, 'original');
  user.key('b'); await settle(page, 200);
  user.key(' '); await settle(page, 400);
  assert.strictEqual(page.$('#play-button').getAttribute('aria-pressed'), 'true');
  has(page, 'Pause');
  user.key(' '); await settle(page, 200);
  user.key('1'); await settle(page, 200);
  assert.strictEqual(E.state.stage, 'preprocess');
  assert.strictEqual(E.state.sel, step.id, 'the selection survives a change of stage');
  user.key('2'); await settle(page, 200);
  user.key('Escape'); await settle(page, 200);
  assert.strictEqual(E.state.sel, 0);
  has(page, 'Click a step on the image or a row of the table.');
  clean(page);
});

route('lines: results from earlier settings are marked, and clear when set back', async () => {
  const { rec, page, user } = await measured('lines');
  commitField(user, '#set-sensitivity', rec.changed.value); await settle(page, 800);
  assert.ok(page.$('#dock').classList.contains('is-stale'), 'the dock is marked');
  has(page, 'These results were made with earlier settings.');
  has(page, 'Sensitivity');
  assert.ok(page.$('#run-button').classList.contains('btn--primary'), 'Measure again is the primary button again');
  user.click('.row[data-setting="sensitivity"] .row__reset'); await settle(page, 800);
  assert.ok(!page.$('#dock').classList.contains('is-stale'), 'set back: up to date again');
  clean(page);
});

route('lines: check line, directions, overview, export', async () => {
  const { rec, srv, page, user, E } = await measured('lines');
  user.click('#dtab-checkline'); await settle(page, 300);
  has(page, 'Draw a line across the steps');
  user.click('#checkline-draw'); await settle(page, 100);
  const pl = E.placement(), W = rec.result.movie.width, H = rec.result.movie.height;
  const sx = (x) => pl.ox + (x + 0.5) * pl.k, sy = (y) => pl.oy + (y + 0.5) * pl.k;
  user.drag('#stage', [sx(0.2 * W), sy(0.2 * H)], [sx(0.6 * W), sy(0.6 * H)], 6); await settle(page, 1500);
  const k = posts(srv, 'kymograph');
  assert.strictEqual(k.length, 1, 'one kymograph asked for');
  assert.strictEqual(k[0].body.line.length, 4);
  assert.ok(Math.abs(k[0].body.line[0] - 0.2 * W) < 2, 'line in image px: ' + k[0].body.line);
  has(page, 'A to B');
  assert.ok(page.canvasInfo('#plot-kymograph-canvas').calls > 10, 'the kymograph is drawn');
  user.click('#dtab-directions'); await settle(page, 300);
  assert.strictEqual(page.$$('#families-body tr').length, rec.result.families.length);
  has(page, 'families');
  user.type('#families-body input', 'upper train'); user.key('Enter', { target: '#families-body input' }); await settle(page, 200);
  user.click('#dtab-overview'); await settle(page, 300);
  has(page, rec.result.summary.sentence.split('.')[0]);
  user.click('#colour-by input[value="direction"]', { force: true }); await settle(page, 300);
  has(page, 'upper train');
  user.click('#dtab-export'); await settle(page, 300);
  has(page, 'steps.csv');
  user.click('#export-save'); await settle(page, 300);
  assert.ok(page.$('#save-dialog').open, 'Save opens its dialog');
  assert.strictEqual(page.$('#save-folder').value, rec.state_run.save_dir, 'the folder proposed by the server');
  user.click('#save-ok'); await settle(page, 600);
  assert.strictEqual(posts(srv, 'save').length, 1);
  assert.strictEqual(posts(srv, 'save')[0].body.dir, rec.state_run.save_dir);
  has(page, 'Saved ' + rec.save.files.length + ' files in ' + rec.state_run.save_dir);
  clean(page);
});

route('lines: units everywhere once calibrated', async () => {
  const { srv, page, user, E } = await measured('lines');
  const W = E.state.movie.width;
  user.focus('#stage'); user.key('1'); await settle(page, 300);
  /* the fields show the values in force, read from `settings` (the server's `used` has no units) */
  commitField(user, '#set-image-width', '2 µm'); await settle(page, 400);
  assert.strictEqual(page.$('#set-image-width').value, '2000', 'image width shown in nm');
  assert.strictEqual(page.$('#set-pixel-size').value, plainNum(2000 / W, 4), 'pixel size shown');
  commitField(user, '#set-frame-interval', '1/8'); await settle(page, 400);
  assert.strictEqual(page.$('#set-frame-interval').value, '0.125', 'time per frame shown');
  has(page, plainNum(2000 / W, 3) + ' nm/px, 0.125 s/frame');
  /* emptying a field removes the calibration */
  commitField(user, '#set-pixel-size', ''); await settle(page, 400);
  assert.ok(posts(srv, 'settings').concat(posts(srv, 'preview')).some((c) => c.body.settings && c.body.settings.pixel_size === null), 'pixel size removed');
  assert.strictEqual(page.text('#movie-units'), 'px, 0.125 s/frame');
  assert.strictEqual(page.$('#set-image-width').value, '');
  commitField(user, '#set-pixel-size', '3.91'); await settle(page, 400);
  assert.strictEqual(page.$('#set-image-width').value, plainNum(3.91 * W, 6));
  const sent = posts(srv, 'settings').concat(posts(srv, 'preview')).map((c) => c.body.settings || {});
  assert.ok(sent.some((s) => s.pixel_size === 3.91) && sent.some((s) => s.frame_interval === 0.125), 'units sent');
  has(page, '3.91 nm/px');
  user.focus('#stage'); user.key('2'); await settle(page, 300);
  user.click('#dtab-steps'); await settle(page, 300);
  has(page, 'nm/s');
  assert.ok(!page.$('#dock').classList.contains('is-stale'), 'units never make results stale');
  clean(page);
});

route('lines: state kept across a reload', async () => {
  const { rec, page, user, E } = await measured('lines');
  user.click('#dtab-directions'); await settle(page, 300);
  const id = rec.result.steps[3].id;
  E.select(id); E.setFrame(rec.result.used_frames[5]); await settle(page, 600);
  const local = {}, session = {};
  for (const [store, out] of [[page.window.localStorage, local], [page.window.sessionStorage, session]]) for (let i = 0; i < store.length; i++) out[store.key(i)] = store.getItem(store.key(i));
  const srv2 = fakeServer(MOVIES(), rec); srv2.phase = 'run';
  const page2 = load(srv2, { page: { localStorage: local, sessionStorage: session } });
  await settle(page2, 2000);
  const E2 = page2.window.EdgeTrack;
  assert.strictEqual(E2.state.stage, 'analysis');
  assert.strictEqual(E2.state.tab, 'directions');
  assert.strictEqual(E2.state.sel, id);
  assert.strictEqual(E2.state.frame, rec.result.used_frames[5]);
  clean(page2);
});

route('domains: 31.avi opens as black and white, Coverage after a run', async () => {
  const { rec, page, user } = await opened('domains');
  has(page, 'Almost every pixel is black or white');
  assert.ok(page.$('#set-kind input[value="domains"]').checked, 'Black and white is chosen');
  assert.ok(!page.isVisible('.row[data-setting="step"]'), 'no "every n-th frame" for domains');
  assert.ok(page.isVisible('.row[data-setting="vote"]'));
  user.click('#continue-button'); await settle(page, 800);
  has(page, 'outlines in this frame');
  user.click('#run-button'); await settle(page, 3000);
  assert.strictEqual(page.$('.dtab[aria-selected="true"]').id, 'dtab-coverage', 'Coverage comes first');
  assert.ok(!page.isVisible('#dtab-steps') && !page.isVisible('#dtab-checkline'));
  has(page, 'Avrami');
  has(page, 'Click a domain on the image.');
  assert.ok(page.canvasInfo('#plot-coverage-canvas').calls > 10);
  user.click('#dtab-directions'); await settle(page, 300);
  assert.ok(page.canvasInfo('#plot-polar-canvas').calls > 10);
  has(page, 'median');
  clean(page);
});

route('height: no movie yet opens the demo', async () => {
  const srv = fakeServer(MOVIES(), null), page = load(srv);
  await settle(page, 3000);
  assert.strictEqual(posts(srv, 'demo').length, 1, 'the demo is asked for');
  has(page, 'afm_demo');
  has(page, 'Demo movie. Open your own with Ctrl O, or drop a file on the window.');
  has(page, 'Terraces differ in brightness');
  clean(page);
});

route('errors: a missing file, a lost server', async () => {
  const { srv, page, user } = await opened('lines');
  user.key('o', { ctrlKey: true, target: '#stage' }); await settle(page, 200);
  assert.ok(page.$('#open-dialog').open, 'Ctrl O opens the dialog');
  user.type('#open-path', '/data/x.mp4', { clear: true }); user.key('Enter', { target: '#open-path' }); await settle(page, 1500);
  assert.strictEqual(posts(srv, 'open').pop().body.path, '/data/x.mp4');
  has(page, 'There is no file at /data/x.mp4. Check the spelling, or choose the file instead.');
  has(page, '37_cropped.mp4');
  user.key('Escape'); await settle(page, 200);
  page.onFetch(() => Promise.reject(new TypeError('Failed to fetch')));
  await settle(page, 5000);
  has(page, 'EdgeTrack is not answering. Start it again in its window; this page reconnects by itself.');
  page.onFetch(srv.handle);
  await settle(page, 5000);
  hasNot(page, 'EdgeTrack is not answering');
  clean(page);
});

route('saved page: read only, results shown, still works', async () => {
  const rec = fixture('lines'), P = savedPayload(rec);
  const page = load(null, { html: buildPage(null, P) });
  await settle(page, 1500);
  assert.ok(page.$('#app').classList.contains('is-readonly'));
  assert.strictEqual(page.requests.filter((r) => r.kind === 'fetch').length, 0, 'no server');
  has(page, 'Saved results, read only.');
  assert.strictEqual(page.window.EdgeTrack.state.stage, 'analysis');
  assert.ok(page.$('#set-sensitivity').disabled);
  assert.ok(!page.$('input[name="theme"][value="light"]').disabled, 'theme still works');
  page.user.click('input[name="theme"][value="light"]', { force: true }); await settle(page, 200);
  assert.strictEqual(page.window.document.documentElement.dataset.theme, 'light');
  page.user.click('#dtab-steps'); await settle(page, 300);
  assert.strictEqual(page.$$('#steps-body tr').length, P.steps.length);
  page.user.click('#table-csv'); await settle(page, 300);
  assert.ok(page.downloads.length === 1 && /steps/.test(page.downloads[0].name), 'CSV from the page: ' + JSON.stringify(page.downloads.map((d) => d.name)));
  assert.ok(!page.isVisible('#checkline-draw'));
  clean(page);
});

route('height: every dock tab after a run on the synthetic movie', async () => {
  const { rec, page, user } = await measured('height');
  for (const t of ['overview', 'steps', 'checkline', 'directions', 'export']) {
    assert.ok(page.isVisible('#dtab-' + t), t + ' is offered');
    user.click('#dtab-' + t); await settle(page, 300);
    assert.strictEqual(page.$('.dtab[aria-selected="true"]').id, 'dtab-' + t);
    assert.ok(page.isVisible('#dock-' + t), t + ' panel shown');
  }
  assert.ok(!page.isVisible('#dtab-coverage'));
  assert.strictEqual(page.$$('#steps-body tr').length, rec.result.steps.length);
  assert.ok(page.$$('#export-body tr').length >= 4, 'export lists the files');
  clean(page);
});

route('domains: every dock tab, a domain selected on the image', async () => {
  const { rec, page, user, E } = await measured('domains');
  for (const t of ['overview', 'directions', 'export', 'coverage']) { user.click('#dtab-' + t); await settle(page, 300); assert.ok(page.isVisible('#dock-' + t), t); }
  const D = rec.result.domains.list.filter((d) => rec.result.used_frames.indexOf(d.first) <= 3 && d.n > 30)[0];
  assert.ok(D, 'a long-lived domain in the fixture');
  // click on the outline of that domain: a point of its outline in this frame
  const fr = E.state.P.overlay.frames.find((f) => f.i === E.state.frame);
  const raw = Buffer.from(fr.xy, 'base64'), xy = new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  const seg = fr.segs.find((g) => g[0] > 0);
  const cs = E.state.P.overlay.coord_scale, x = xy[seg[1]] / cs, y = xy[fr.n + seg[1]] / cs, pl = E.placement();
  const sh = E.state.P.shift && E.state.view === 'prepared' ? [E.state.P.shift.dx[E.state.frame], E.state.P.shift.dy[E.state.frame]] : [0, 0];
  user.click('#stage', { x: pl.ox + (x - sh[0] + 0.5) * pl.k, y: pl.oy + (y - sh[1] + 0.5) * pl.k }); await settle(page, 500);
  assert.strictEqual(E.state.sel, seg[0], 'the domain under the pointer is selected');
  has(page, 'Domain ' + seg[0]);
  clean(page);
});

route('stage: hover, zoom about the pointer, pan, fit, crop box', async () => {
  const { srv, page, user, E } = await opened('lines');
  const pl = E.placement();
  user.hover('#stage', pl.ox + 50 * pl.k, pl.oy + 40 * pl.k); await settle(page, 200);
  assert.ok(/^x, y\s*49\.5, 39\.5\s*px/.test(page.text('#cursor-readout')), 'cursor read-out: ' + page.text('#cursor-readout'));
  user.wheel('#stage', -240, pl.ox + 100 * pl.k, pl.oy + 100 * pl.k); await settle(page, 200);
  assert.ok(E.state.zoom && E.state.zoom.k > pl.k, 'wheel zooms in');
  const p2 = E.placement(), under = [(pl.ox + 100 * pl.k - p2.ox) / p2.k, (pl.oy + 100 * pl.k - p2.oy) / p2.k];
  assert.ok(Math.abs(under[0] - 100) < 1.5 && Math.abs(under[1] - 100) < 1.5, 'the point under the pointer stays: ' + under);
  const c0 = [E.state.zoom.cx, E.state.zoom.cy];
  user.drag('#stage', [400, 300], [300, 250], 5); await settle(page, 200);
  assert.ok(E.state.zoom.cx > c0[0] && E.state.zoom.cy > c0[1], 'drag pans');
  user.focus('#stage'); user.key('f'); await settle(page, 200);
  assert.strictEqual(E.state.zoom, null, 'F fits');
  // area to use: a box drawn on the image
  user.click('#sec-area-name .section__toggle, #sec-area .section__toggle'); await settle(page, 100);
  user.click('#set-crop input[value="box"]', { force: true }); await settle(page, 300);
  const q = E.placement();
  user.drag('#stage', [q.ox + 40 * q.k, q.oy + 30 * q.k], [q.ox + 200 * q.k, q.oy + 150 * q.k], 6); await settle(page, 600);
  const sent = srv.log.filter((l) => l.body && l.body.settings && l.body.settings.crop_box).pop();
  assert.ok(sent, 'the box is sent');
  const b = sent.body.settings.crop_box;
  assert.ok(Math.abs(b[0] - 40) <= 2 && Math.abs(b[1] - 30) <= 2 && Math.abs(b[2] - 160) <= 3 && Math.abs(b[3] - 120) <= 3, 'box in image px: ' + b);
  assert.strictEqual(page.$('#set-crop-w').value, String(b[2]));
  clean(page);
});

route('play: frames fetched ahead, memory bounded', async () => {
  const { srv, page, user, E } = await opened('lines');
  E.frames.BUDGET = 12 * 320 * 320 * 4;            // room for 12 pictures of this movie
  const l0 = srv.calls('frame').length;
  user.click('#play-button'); await page.settle(); page.tick(50); await page.settle();
  const asked = srv.calls('frame').slice(l0).map((c) => Number(c.query.i));
  const f = E.state.frame;
  assert.ok(asked.filter((i) => i > f).length >= 4, 'the next frames are asked for before they are shown: ' + asked);
  for (let k = 0; k < 20; k++) { await settle(page, 200); assert.ok(E.frames.cache.size <= E.frames.room(), 'cache within its budget: ' + E.frames.cache.size + ' of ' + E.frames.room()); }
  assert.ok(E.state.frame !== f, 'playing moves the frame');
  assert.strictEqual(E.frames.room(), 12);
  user.click('#play-button'); await settle(page, 200);
  assert.strictEqual(page.$('#play-button').getAttribute('aria-pressed'), 'false');
  clean(page);
});

route('settings: double click on a label resets, hold shows the recommendation, Tab order', async () => {
  const { rec, srv, page, user } = await opened('lines');
  user.click('#continue-button'); await settle(page, 600);
  commitField(user, '#set-sensitivity', rec.changed.value); await settle(page, 600);
  user.dblclick('#lbl-sensitivity'); await settle(page, 600);
  assert.strictEqual(rowState(page, 'sensitivity'), 'auto', 'double click resets');
  commitField(user, '#set-sensitivity', rec.changed.value); await settle(page, 600);
  const n0 = posts(srv, 'preview').length;
  page.window.document.getElementById('lbl-sensitivity').dispatchEvent(new page.window.PointerEvent('pointerdown', { bubbles: true, button: 0 }));
  await settle(page, 600);
  const tried = posts(srv, 'preview').slice(n0).find((c) => c.body.store === false);
  assert.ok(tried, 'holding a label tries the recommended value without storing it');
  assert.strictEqual(tried.body.settings.sensitivity, null);
  page.window.document.getElementById('lbl-sensitivity').dispatchEvent(new page.window.PointerEvent('pointerup', { bubbles: true, button: 0 }));
  await settle(page, 300);
  // Tab order: top bar, stage tabs, well, timeline, panel
  page.window.document.body.focus();
  const order = [];
  for (let k = 0; k < 40; k++) { user.key('Tab'); const a = page.window.document.activeElement; order.push(a.id || a.name || a.className); }
  const at = (id) => order.indexOf(id);
  assert.ok(at('open-button') >= 0 && at('open-button') < at('tab-analysis') && at('tab-analysis') < at('stage') && at('stage') < at('play-button') && at('play-button') < at('set-sensitivity'), 'tab order: ' + order.join(' '));
  assert.ok(at('tab-preprocess') < 0, 'a tab list is one stop');
  clean(page);
});

route('opening: upload a file, a file of the wrong type', async () => {
  const { srv, page, user } = await opened('lines');
  user.click('#open-button'); await settle(page, 200);
  const item = page.$$('[role="menuitem"]').find((m) => /Open a movie/.test(m.textContent));
  user.click(item); await settle(page, 200);
  assert.ok(page.$('#open-dialog').open);
  user.upload('#open-file', [{ name: 'notes.txt', text: 'hello' }]); await settle(page, 200);
  user.click('#open-ok'); await settle(page, 500);
  has(page, 'This file could not be read as a movie (notes.txt). Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files.');
  user.upload('#open-file', [{ name: '31.avi', bytes: Buffer.from('RIFF') }]); await settle(page, 200);
  user.click('#open-ok'); await settle(page, 3000);
  assert.strictEqual(posts(srv, 'upload').length, 1, 'the file is sent');
  assert.strictEqual(posts(srv, 'upload')[0].query.name, '31.avi');
  has(page, '31.avi');
  has(page, 'Almost every pixel is black or white');
  assert.ok(!page.$('#open-dialog').open, 'the dialog closes once the movie is open');
  clean(page);
});

/* ---- defects found by the review of 22 Dec (_work/review/ui) ---------------------------- */
const distinct = (fr) => { const ids = new Set(); let loose = 0; fr.segs.forEach((g) => { if (g.edge) ids.add(g.edge); else loose++; }); return { steps: ids.size, edges: ids.size + loose }; };

route('review: counts follow the frame; quality reasons in units; families by median', async () => {
  const { rec, page, user, E } = await measured('lines');
  /* the first frames have no point speeds (window cut short): after a run the page lands on one that has */
  assert.ok(Array.from(E.resultFrame(rec.result.used_frames[0]).v).every((x) => x !== x), 'no speeds in the first frame');
  assert.ok(Array.from(E.resultFrame(E.state.frame).v).some((x) => x === x), 'the page shows a frame with speeds, not ' + E.state.frame);
  user.click('#dtab-steps'); await settle(page, 300);
  const F = rec.result.used_frames, seen = new Set();
  for (const f of [F[2], F[20], F[F.length - 3]]) {
    E.setFrame(f); await settle(page, 200);
    const c = distinct(E.resultFrame(f));
    seen.add(c.steps);
    assert.ok(text(page, 'steps-foot').includes(c.steps + ' in this frame'), 'foot at frame ' + f + ': ' + text(page, 'steps-foot') + ' (want ' + c.steps + ')');
    assert.strictEqual(text(page, 'find-readout'), c.edges + ' ' + (c.edges === 1 ? 'edge' : 'edges') + ' in this frame', 'read-out at frame ' + f);
  }
  assert.ok(seen.size > 1, 'the fixture has different counts in different frames');
  /* reasons: U+2212, never a hyphen-minus before a number, never minus zero */
  const cells = page.$$('#steps-body td[data-col="quality"]').map((td) => td.textContent);
  const bad = cells.filter((t) => /(^|[\s(:])-\d/.test(t) || /−0\.0+(?![0-9]*[1-9])/.test(t));
  assert.deepStrictEqual(bad, [], 'hyphen-minus or minus zero in reasons');
  user.focus('#stage'); user.key('1'); await settle(page, 200);
  commitField(user, '#set-pixel-size', '3.91'); await settle(page, 300);
  commitField(user, '#set-frame-interval', '0.125'); await settle(page, 300);
  user.focus('#stage'); user.key('2'); await settle(page, 300);
  const uneven = rec.result.steps.find((q) => /does not move evenly: .* up to frame/.test(q.reason || ''));
  if (uneven) {
    const j = E.judged(uneven);
    assert.ok(/nm\/s up to frame \d+/.test(j.long) && !/px per frame/.test(j.long), 'reason in nm/s: ' + j.long);
  }
  /* the Overview sentence: the server's speeds converted, not computed again */
  user.click('#dtab-overview'); await settle(page, 300);
  const m = rec.result.summary, f = 3.91 / 0.125;
  const want = m.template.replace(/\{(\d+)\}/g, (q, k) => { const v = m.values[+k] * f, d = Math.max(0, m.digits[+k] - 1 - Math.floor(Math.log10(Math.abs(v)))); return v.toFixed(d); }).replace('{unit}', 'nm/s');
  assert.strictEqual(text(page, 'overview-sentence'), want);
  /* Directions: the median beside the mean */
  user.click('#dtab-directions'); await settle(page, 300);
  const fam = rec.result.families.find((q) => q.n > 1);
  const tr = page.$('#families-body tr[data-family="' + fam.family + '"]');
  assert.ok(/±/.test(tr.querySelector('[data-col="speed"]').textContent), 'mean ± s.d.');
  const med = Number(tr.querySelector('[data-col="sd"]').textContent.replace('−', '-').replace(/\s/g, ''));
  assert.ok(Math.abs(med - fam.speed_median * f) < 0.01 * Math.abs(fam.speed_median * f) + 0.06, 'median column: ' + med);
  has(page, 'Median');
  clean(page);
});

route('review: fit between two frames refits the selected step at once', async () => {
  const { rec, srv, page, user, E } = await measured('lines');
  const step = rec.result.steps.filter((q) => q.sense !== 'no speed').sort((a, b) => b.n - a.n)[0];
  E.select(step.id); await settle(page, 300);
  const F = rec.result.used_frames;
  const n0 = posts(srv, 'series').length;
  if (!page.isVisible('#set-between-a')) { user.click('#sec-follow .section__toggle'); await settle(page, 200); }
  user.type('#set-between-a', String(F[5]), { clear: true }); user.type('#set-between-b', String(F[30]), { clear: true }); user.key('Enter', { target: '#set-between-b' });
  await settle(page, 800);
  const calls = posts(srv, 'series');
  assert.ok(calls.length > n0, 'POST series is sent');
  assert.deepStrictEqual(calls[calls.length - 1].body.between, [F[5], F[30]]);
  assert.strictEqual(calls[calls.length - 1].body.step, step.id);
  has(page, 'Frames ' + F[5] + '–' + F[30]);
  assert.ok(text(page, 'plot-position-note').startsWith('fitted ' + F[5] + '–' + F[30]), text(page, 'plot-position-note'));
  clean(page);
});

route('review: save offers the table of every point separately, unticked, with its size', async () => {
  const { srv, page, user } = await measured('lines');
  user.click('#save-button'); await settle(page, 200);
  assert.ok(page.$('#save-dialog').open, 'the save dialog is open');
  assert.strictEqual(page.$('#save-points').checked, false, 'points.csv is not ticked by default');
  const note = page.$('#save-points').closest('.check').textContent;
  assert.ok(/points\.csv.*about [\d.]+ MB/.test(note), note);
  user.click('#save-ok'); await settle(page, 500);
  assert.strictEqual(posts(srv, 'save').slice(-1)[0].body.points, false);
  clean(page);
});

route('review: held still, the well holds every frame; front speed has its unit', async () => {
  const { rec, page, user, E } = await measured('domains');
  const pl = E.placement(), sh = rec.state_run.shift, F = rec.result.used_frames, w = E.state.movie.width, h = E.state.movie.height;
  for (const i of F) {
    const x0 = pl.ox - sh.dx[i] * pl.k, y0 = pl.oy - sh.dy[i] * pl.k;
    assert.ok(x0 >= -0.5 && y0 >= -0.5 && x0 + w * pl.k <= pl.W + 0.5 && y0 + h * pl.k <= pl.H + 0.5, 'frame ' + i + ' outside the well: ' + [x0, y0, pl.W, pl.H]);
  }
  user.click('#view-original'); await settle(page, 200);
  const p2 = E.placement();
  assert.deepStrictEqual([p2.ox, p2.oy, p2.k], [pl.ox, pl.oy, pl.k], 'flipping the view does not move the picture');
  user.click('#dtab-coverage'); await settle(page, 300);
  assert.ok(/Front speed\s*[\d.]+ ± [\d.<]+ px per frame/.test(text(page, 'coverage-facts')), text(page, 'coverage-facts'));
  /* both small plots start at 0 and say so */
  for (const id of ['#plot-front-canvas', '#plot-domains-canvas']) {
    const t = page.canvasInfo(id).texts.map(String);
    assert.ok(t.some((q) => /^0(\.0+)?$/.test(q)), id + ' has a 0 on its y axis: ' + JSON.stringify(t));
  }
  clean(page);
});

if (require.main === module) {
  (async () => {
    const only = process.argv[2];
    let failed = 0, n = 0;
    for (const r of routes) {
      if (only && !r.name.includes(only)) continue;
      n++;
      const t = Date.now();
      try { await r.fn(); console.log('ok    ' + r.name + '  (' + ((Date.now() - t) / 1000).toFixed(1) + ' s)'); }
      catch (e) { failed++; console.log('FAIL  ' + r.name + '\n' + String(e && e.stack || e).split('\n').slice(0, 30).join('\n')); }
    }
    console.log(failed ? failed + ' of ' + n + ' routes failed' : 'all ' + n + ' routes passed');
    process.exit(failed ? 1 : 0);
  })();
}

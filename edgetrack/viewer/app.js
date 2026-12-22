/* EdgeTrack viewer. Plain script, no dependencies.
   Data model (see viewer.py): meta, images[], frames[{segs, pts, nxt}], tracks[].
   Internally everything stays in pixels and frames; units are applied on display. */
(function () {
  'use strict';

  // ------------------------------------------------------------------ helpers
  var $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function finite(v) { return typeof v === 'number' && isFinite(v); }
  function cssVar(name, fallback) {
    try {
      var v = getComputedStyle(document.documentElement).getPropertyValue(name);
      return v && v.trim() ? v.trim() : fallback;
    } catch (e) { return fallback; }
  }
  // numbers for people: 3 significant figures, a real minus sign, no digit soup
  function num(v, sig) {
    if (!finite(v)) return '–';
    sig = sig || 3;
    var a = Math.abs(v), s;
    if (a === 0) return '0';
    if (a >= 1e6 || a < 1e-3) s = v.toExponential(sig - 1).replace('e+', 'e');
    else if (a >= 1000) s = Math.round(v).toLocaleString('en-US');
    else s = String(Number(v.toPrecision(sig)));
    return s.replace(/-/g, '−');
  }
  function signed(v, sig) {
    if (!finite(v)) return '–';
    var s = num(v, sig);
    return (v > 0 && s !== '0') ? '+' + s : s;
  }
  function bytes(b64) {
    var bin = atob(b64), n = bin.length, u = new Uint8Array(n);
    for (var i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  function niceStep(span, target) {
    var raw = span / Math.max(target, 1);
    if (!(raw > 0) || !isFinite(raw)) return 1;
    var e = Math.pow(10, Math.floor(Math.log10(raw)));
    var m = raw / e;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * e;
  }
  // axis ticks at round values; always at least three so the scale can be read
  function ticks(lo, hi, target) {
    function build(step) {
      var out = [], t = Math.ceil(lo / step - 1e-9) * step;
      for (var i = 0; i < 60 && t <= hi + step * 1e-9; i++, t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
      return out;
    }
    var step = niceStep(hi - lo, target), values = build(step);
    for (var tries = 0; values.length < 3 && tries < 3; tries++) {
      target *= 2;
      step = niceStep(hi - lo, target);
      values = build(step);
    }
    return { values: values, step: step };
  }
  function tickLabel(v, step) {
    var d = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    return v.toFixed(d).replace('-', '−');
  }
  function asciiUnit(u) { return String(u).replace(/[µμ]/g, 'u').replace(/Å/g, 'A').replace(/[^\w]+/g, ''); }

  // ------------------------------------------------------------------ state
  var APP = null;
  try { APP = JSON.parse($('edgetrack-app').textContent || 'null'); } catch (e) { APP = null; }

  var D = null; // decoded dataset
  var S = {
    frame: 0, playing: false, fps: 15, lastTick: 0,
    sel: 0, hover: 0, probe: null, profileHover: -1,
    colorMode: 'speed',
    show: { arrows: true, trail: true, labels: false, dim: true },
    look: 'grey', lineW: 2, vmaxUser: null,
    units: { px: null, lu: 'nm', dt: null, tu: 's' }, fileUnits: null,
    smooth: 1, tab: 'edge', sort: 'id', speedTable: false,
    view: { k: 1, ox: 0, oy: 0, fit: true }
  };
  var ID_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
  var PLAIN = '#f0b429', UNMEASURED = '#6f7985';
  var RETREAT = [47, 127, 230], MID = [242, 242, 242], ADVANCE = [239, 79, 74];
  var BINS = 20, GAMMA = 0.7; // gamma < 1 gives slow edges a visible tint
  var SPEED_LUT = (function () {
    var out = [];
    for (var i = 0; i <= 2 * BINS; i++) {
      var t = i / BINS - 1, a = Math.pow(Math.abs(t), GAMMA), end = t < 0 ? RETREAT : ADVANCE;
      out.push('rgb(' + [0, 1, 2].map(function (c) { return Math.round(MID[c] + (end[c] - MID[c]) * a); }).join(',') + ')');
    }
    return out;
  })();

  function units() {
    var px = S.units.px > 0 ? S.units.px : null, dt = S.units.dt > 0 ? S.units.dt : null;
    var lu = px ? (S.units.lu || 'nm') : 'px', tu = dt ? (S.units.tu || 's') : 'frame';
    return { L: px || 1, lu: lu, T: dt || 1, tu: tu, V: (px || 1) / (dt || 1), vu: lu + '/' + tu, hasT: !!dt, hasL: !!px };
  }
  function vmax() { return S.vmaxUser > 0 ? S.vmaxUser : (D ? D.meta.vmax : 1); }

  // ------------------------------------------------------------------ data
  var blobUrls = [];
  function decode(payload) {
    var m = payload.meta, T = m.n_frames, cs = m.coord_scale;
    var frames = payload.frames.map(function (fr) {
      var segs = fr.segs.map(function (a) { return { track: a[0], start: a[1], count: a[2], closed: !!a[3] }; });
      var n = 0;
      segs.forEach(function (s) { n = Math.max(n, s.start + s.count); });
      var x = new Float32Array(n), y = new Float32Array(n), v = new Float32Array(n), ps = new Int32Array(n);
      var nxt = new Int32Array(n).fill(-1);
      if (n) {
        var b = bytes(fr.pts), raw = new Int16Array(b.buffer, b.byteOffset, 3 * n);
        for (var i = 0; i < n; i++) {
          x[i] = raw[i] / cs; y[i] = raw[n + i] / cs;
          var q = raw[2 * n + i];
          v[i] = q === m.v_nan ? NaN : q / m.v_scale;
        }
        if (fr.nxt) {
          var nb = bytes(fr.nxt);
          nxt = new Int32Array(nb.buffer, nb.byteOffset, n);
        }
        segs.forEach(function (s, k) { for (var j = s.start; j < s.start + s.count; j++) ps[j] = k; });
      }
      return { segs: segs, x: x, y: y, v: v, nxt: nxt, ps: ps, n: n, rev: null };
    });
    var byId = {};
    var tracks = payload.tracks.map(function (t) {
      var at = new Int32Array(T).fill(-1);
      t.f.forEach(function (f, i) { at[f] = i; });
      var sum = 0, cnt = 0, maxAbs = 0, maxAt = t.first, sumLen = 0, absSum = 0, absCnt = 0;
      var dSum = 0, dCnt = 0, dClear = 0;
      for (var i = 0; i < t.f.length; i++) {
        sumLen += t.len[i] || 0;
        if (finite(t.v[i])) {
          sum += t.v[i]; cnt++;
          if (Math.abs(t.v[i]) > maxAbs) { maxAbs = Math.abs(t.v[i]); maxAt = t.f[i]; }
        }
        if (finite(t.vabs[i])) { absSum += t.vabs[i]; absCnt++; }
        if (finite(t.drift[i])) { dSum += t.drift[i]; dCnt++; if (t.drift[i] > driftFloor(t, i)) dClear++; }
      }
      t.at = at;
      t.closed = t.kind !== 'step';
      t.meanV = cnt ? sum / cnt : NaN;
      // typical speed regardless of sign: mean over frames of the mean |speed| along the edge
      t.meanAbs = absCnt ? absSum / absCnt : NaN;
      t.maxAbs = cnt ? maxAbs : NaN;
      t.maxAt = maxAt;
      t.meanLen = t.f.length ? sumLen / t.f.length : 0;
      t.meanDrift = dCnt ? dSum / dCnt : NaN;
      t.drifts = t.closed && dCnt > 0 && dClear / dCnt > 0.5; // drift stands clear of its noise
      t.pace = Math.max(Math.abs(t.meanV) || 0, t.drifts ? t.meanDrift : 0);
      byId[t.id] = t;
      return t;
    });
    blobUrls.forEach(function (u) { try { URL.revokeObjectURL(u); } catch (e) { /* ignore */ } });
    blobUrls = [];
    var images = payload.images.map(function (b64) {
      var img = new Image(), fellBack = false;
      img.onload = requestDraw;
      // some hosts refuse blob: images; an inline data URL always works
      img.onerror = function () { if (!fellBack) { fellBack = true; img.src = 'data:image/jpeg;base64,' + b64; } };
      try {
        var url = URL.createObjectURL(new Blob([bytes(b64)], { type: 'image/jpeg' }));
        blobUrls.push(url);
        img.src = url;
      } catch (e) { fellBack = true; img.src = 'data:image/jpeg;base64,' + b64; }
      return img;
    });
    return { meta: m, T: T, W: m.width, H: m.height, frames: frames, tracks: tracks, byId: byId, images: images };
  }
  // a drift smaller than this is within its own uncertainty
  function driftFloor(t, i) {
    var sd = finite(t.sd[i]) ? t.sd[i] : 0;
    return Math.max(0.02, 3 * sd * Math.sqrt(2 / Math.max(t.len[i] || 1, 1)));
  }

  // ------------------------------------------------------------------ stage
  var view = $('view'), stage = $('stage'), ctx = view.getContext('2d');
  var cw = 0, ch = 0, drawQueued = false;
  var lutCache = [];

  function X(x) { return S.view.ox + (x + 0.5) * S.view.k; }
  function Y(y) { return S.view.oy + (y + 0.5) * S.view.k; }

  function resizeStage() {
    var r = stage.getBoundingClientRect();
    var w = Math.max(50, Math.round(r.width)), h = Math.max(50, Math.round(r.height));
    var dpr = window.devicePixelRatio || 1;
    if (w !== cw || h !== ch || view.width !== Math.round(w * dpr)) {
      cw = w; ch = h;
      view.width = Math.round(w * dpr); view.height = Math.round(h * dpr);
    }
    if (S.view.fit) fitView(); else requestDraw();
  }
  function fitView() {
    if (!D) return;
    // keep the image clear of the read-outs in the corners when there is room
    var side = 24, top = ch > 420 ? 50 : 24, bottom = ch > 420 ? 92 : 24;
    var k = Math.min((cw - 2 * side) / D.W, (ch - top - bottom) / D.H);
    if (!(k > 0)) k = 1;
    S.view.k = k;
    S.view.ox = (cw - D.W * k) / 2;
    S.view.oy = top + (ch - top - bottom - D.H * k) / 2;
    S.view.fit = true;
    requestDraw();
  }
  function zoomAt(factor, sx, sy) {
    var k0 = S.view.k, k1 = clamp(k0 * factor, 0.1, 64);
    S.view.ox = sx - (sx - S.view.ox) * (k1 / k0);
    S.view.oy = sy - (sy - S.view.oy) * (k1 / k0);
    S.view.k = k1; S.view.fit = false;
    requestDraw();
  }
  function requestDraw() {
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(function () { drawQueued = false; draw(); });
  }

  function goldImage(f) {
    for (var i = 0; i < lutCache.length; i++) if (lutCache[i].f === f) return lutCache[i].c;
    var img = D.images[f];
    if (!img || !img.complete || !img.naturalWidth) return null;
    var c = document.createElement('canvas');
    c.width = D.W; c.height = D.H;
    var g = c.getContext('2d');
    g.drawImage(img, 0, 0, D.W, D.H);
    var im = g.getImageData(0, 0, D.W, D.H), d = im.data;
    for (var p = 0; p < d.length; p += 4) {
      var t = d[p] / 255;
      d[p] = clamp(2 * t, 0, 1) * 255;
      d[p + 1] = clamp(2 * t - 0.5, 0, 1) * 255;
      d[p + 2] = clamp(2 * t - 1, 0, 1) * 255;
    }
    g.putImageData(im, 0, 0);
    lutCache.push({ f: f, c: c });
    if (lutCache.length > 24) lutCache.shift();
    return c;
  }

  function segPath(fr, s) {
    var i0 = s.start, n = s.count;
    ctx.moveTo(X(fr.x[i0]), Y(fr.y[i0]));
    for (var i = 1; i < n; i++) ctx.lineTo(X(fr.x[i0 + i]), Y(fr.y[i0 + i]));
    if (s.closed) ctx.closePath();
  }
  function speedBin(v) {
    if (v !== v) return -1;
    return Math.round((clamp(v / vmax(), -1, 1) + 1) * BINS);
  }
  function strokeBySpeed(fr, segs, width, alpha) {
    var bins = {}, s, i, a, b, key;
    for (var q = 0; q < segs.length; q++) {
      s = segs[q];
      var last = s.closed ? s.count : s.count - 1;
      for (i = 0; i < last; i++) {
        a = s.start + i; b = s.start + (i + 1) % s.count;
        var va = fr.v[a], vb = fr.v[b];
        key = speedBin(va === va ? (vb === vb ? (va + vb) / 2 : va) : vb);
        (bins[key] || (bins[key] = [])).push(X(fr.x[a]), Y(fr.y[a]), X(fr.x[b]), Y(fr.y[b]));
      }
    }
    ctx.lineWidth = width; ctx.globalAlpha = alpha;
    for (key in bins) {
      var arr = bins[key];
      ctx.strokeStyle = key < 0 ? UNMEASURED : SPEED_LUT[key];
      ctx.beginPath();
      for (i = 0; i < arr.length; i += 4) { ctx.moveTo(arr[i], arr[i + 1]); ctx.lineTo(arr[i + 2], arr[i + 3]); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  function idColor(id) { return ID_COLORS[(id - 1) % ID_COLORS.length]; }
  function strokeSegs(fr, segs, width, alpha) {
    if (!segs.length) return;
    if (S.colorMode === 'speed') { strokeBySpeed(fr, segs, width, alpha); return; }
    ctx.lineWidth = width; ctx.globalAlpha = alpha;
    for (var q = 0; q < segs.length; q++) {
      ctx.strokeStyle = S.colorMode === 'identity' ? idColor(segs[q].track) : PLAIN;
      ctx.beginPath(); segPath(fr, segs[q]); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  function normalAt(fr, s, i) {
    var a = i - 1, b = i + 1, lo = s.start, hi = s.start + s.count - 1;
    if (s.closed) { if (a < lo) a = hi; if (b > hi) b = lo; } else { a = Math.max(a, lo); b = Math.min(b, hi); }
    var tx = fr.x[b] - fr.x[a], ty = fr.y[b] - fr.y[a], L = Math.sqrt(tx * tx + ty * ty) || 1;
    return [-ty / L, tx / L];
  }
  function arrow(x0, y0, x1, y1) {
    var dx = x1 - x0, dy = y1 - y0, L = Math.sqrt(dx * dx + dy * dy);
    if (L < 3) return;
    var ux = dx / L, uy = dy / L, h = Math.min(5, L * 0.5);
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
    ctx.moveTo(x1 - ux * h - uy * h * 0.6, y1 - uy * h + ux * h * 0.6);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 - ux * h + uy * h * 0.6, y1 - uy * h - ux * h * 0.6);
  }

  function draw() {
    var dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    if (!D) return;
    var f = S.frame, fr = D.frames[f], k = S.view.k, i, s;
    // image
    if (S.look !== 'off') {
      var src = S.look === 'gold' ? goldImage(f) : D.images[f];
      if (src && (src.getContext || (src.complete && src.naturalWidth))) {
        ctx.imageSmoothingEnabled = k < 2;
        ctx.drawImage(src, S.view.ox, S.view.oy, D.W * k, D.H * k);
      }
    }
    ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.lineWidth = 1;
    ctx.strokeRect(S.view.ox - 0.5, S.view.oy - 0.5, D.W * k + 1, D.H * k + 1);
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';

    var selSegs = [], otherSegs = [], hoverSegs = [];
    for (i = 0; i < fr.segs.length; i++) {
      s = fr.segs[i];
      if (s.track === S.sel) selSegs.push(s); else otherSegs.push(s);
      if (s.track === S.hover && s.track !== S.sel) hoverSegs.push(s);
    }
    // fade the others only while the selected edge is actually on screen
    var w = S.lineW, dim = selSegs.length && S.show.dim ? 0.38 : 1;

    // trail of earlier positions of the selected edge
    var tr = S.sel ? D.byId[S.sel] : null;
    if (tr && S.show.trail && f > tr.first) {
      var span = f - tr.first, step = Math.max(1, Math.ceil(span / 16));
      ctx.lineWidth = 1; ctx.strokeStyle = PLAIN;
      for (var g = f - step; g >= tr.first; g -= step) {
        var pf = D.frames[g];
        ctx.globalAlpha = 0.12 + 0.5 * (1 - (f - g) / (span + step));
        ctx.beginPath();
        for (i = 0; i < pf.segs.length; i++) if (pf.segs[i].track === S.sel) segPath(pf, pf.segs[i]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // casing, then colour
    ctx.strokeStyle = 'rgba(0,0,0,.6)'; ctx.lineWidth = w + 2; ctx.globalAlpha = dim;
    ctx.beginPath(); for (i = 0; i < otherSegs.length; i++) segPath(fr, otherSegs[i]); ctx.stroke();
    ctx.globalAlpha = 1;
    strokeSegs(fr, otherSegs, w, dim);
    if (hoverSegs.length) {
      ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.lineWidth = w + 4;
      ctx.beginPath(); for (i = 0; i < hoverSegs.length; i++) segPath(fr, hoverSegs[i]); ctx.stroke();
      strokeSegs(fr, hoverSegs, w + 0.5, 1);
    }
    if (selSegs.length) {
      ctx.strokeStyle = 'rgba(255,255,255,.95)'; ctx.lineWidth = w + 5.5;
      ctx.beginPath(); for (i = 0; i < selSegs.length; i++) segPath(fr, selSegs[i]); ctx.stroke();
      ctx.strokeStyle = 'rgba(0,0,0,.75)'; ctx.lineWidth = w + 3;
      ctx.beginPath(); for (i = 0; i < selSegs.length; i++) segPath(fr, selSegs[i]); ctx.stroke();
      strokeSegs(fr, selSegs, w + 1, 1);
    }

    // motion arrows on the selected edge
    if (selSegs.length && S.show.arrows) {
      var every = Math.max(1, Math.round(20 / (k * D.meta.stride)));
      var gain = 26 / vmax();
      for (var pass = 0; pass < 2; pass++) {
        ctx.strokeStyle = pass ? '#ffffff' : 'rgba(0,0,0,.7)';
        ctx.lineWidth = pass ? 1.5 : 3.5;
        ctx.beginPath();
        for (i = 0; i < selSegs.length; i++) {
          s = selSegs[i];
          for (var j = s.start + Math.floor(every / 2); j < s.start + s.count; j += every) {
            var v = fr.v[j];
            if (v !== v) continue;
            var n = normalAt(fr, s, j), len = clamp(v * gain, -40, 40);
            arrow(X(fr.x[j]), Y(fr.y[j]), X(fr.x[j]) + n[0] * len, Y(fr.y[j]) + n[1] * len);
          }
        }
        ctx.stroke();
      }
    }

    // edge numbers
    if (S.show.labels) {
      ctx.font = '500 11px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      var seen = {};
      for (i = 0; i < fr.segs.length; i++) {
        s = fr.segs[i];
        if (seen[s.track]) continue;
        seen[s.track] = 1;
        var mid = s.start + (s.count >> 1), txt = String(s.track), tw = ctx.measureText(txt).width + 8;
        var lx = X(fr.x[mid]), ly = Y(fr.y[mid]) - 12;
        ctx.fillStyle = 'rgba(7,9,11,.85)';
        ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
        ctx.fillStyle = s.track === S.sel ? PLAIN : '#e9edf1';
        ctx.fillText(txt, lx, ly);
      }
    }

    // markers: profile hover and probe
    if (S.profileHover >= 0 && S.profileHover < fr.n) marker(fr, S.profileHover, 4, '#ffffff');
    if (S.probe && S.probe.chain[f] >= 0) {
      var pi = S.probe.chain[f];
      ctx.strokeStyle = 'rgba(0,0,0,.8)'; ctx.lineWidth = 4.5;
      ctx.beginPath(); ctx.arc(X(fr.x[pi]), Y(fr.y[pi]), 7, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = '#ff9a5c'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(X(fr.x[pi]), Y(fr.y[pi]), 7, 0, Math.PI * 2); ctx.stroke();
    }
    updateScalebar();
  }
  function marker(fr, i, r, color) {
    ctx.fillStyle = 'rgba(0,0,0,.8)';
    ctx.beginPath(); ctx.arc(X(fr.x[i]), Y(fr.y[i]), r + 2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(X(fr.x[i]), Y(fr.y[i]), r, 0, Math.PI * 2); ctx.fill();
  }

  function updateScalebar() {
    var u = units(), k = S.view.k;
    var target = clamp(cw * 0.18, 50, 180);       // screen px
    var real = target / k * u.L;                  // in length units
    var e = Math.pow(10, Math.floor(Math.log10(real))), m = real / e;
    var nice = (m >= 5 ? 5 : m >= 2 ? 2 : 1) * e;
    $('scalebar-rule').style.width = Math.max(8, Math.round(nice / u.L * k)) + 'px';
    $('scalebar-label').textContent = num(nice, 3) + ' ' + u.lu;
  }

  // nearest edge to a screen position, measured to the drawn line (not only its vertices)
  function hitTest(sx, sy, radius) {
    if (!D) return null;
    var fr = D.frames[S.frame], best = radius * radius, hit = -1;
    for (var q = 0; q < fr.segs.length; q++) {
      var s = fr.segs[q], last = s.closed ? s.count : s.count - 1;
      if (s.count === 1) last = 1;
      for (var i = 0; i < last; i++) {
        var a = s.start + i, b = s.start + (i + 1) % s.count;
        var ax = X(fr.x[a]), ay = Y(fr.y[a]), bx = X(fr.x[b]), by = Y(fr.y[b]);
        var dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
        var t = L2 > 0 ? clamp(((sx - ax) * dx + (sy - ay) * dy) / L2, 0, 1) : 0;
        var px = ax + t * dx - sx, py = ay + t * dy - sy, d = px * px + py * py;
        if (d < best) { best = d; hit = t < 0.5 ? a : b; }
      }
    }
    if (hit < 0) return null;
    return { i: hit, track: fr.segs[fr.ps[hit]].track };
  }

  // ------------------------------------------------------------------ probe
  function reverseMap(f) {
    var fr = D.frames[f];
    if (!fr.rev) {
      var rev = new Int32Array(D.frames[f + 1].n).fill(-1);
      for (var i = 0; i < fr.n; i++) { var j = fr.nxt[i]; if (j >= 0 && j < rev.length && rev[j] < 0) rev[j] = i; }
      fr.rev = rev;
    }
    return fr.rev;
  }
  function trackOf(f, i) { var fr = D.frames[f]; return fr.segs[fr.ps[i]].track; }
  function hop(f, i, tid, table, target) {
    var fr = D.frames[f], s = fr.segs[fr.ps[i]];
    for (var d = 0; d <= 4; d++) {
      for (var sg = 1; sg >= -1; sg -= 2) {
        var k = i + sg * d;
        if (k < s.start || k >= s.start + s.count) continue;
        var j = table[k];
        if (j >= 0 && j < D.frames[target].n && trackOf(target, j) === tid) return j;
        if (d === 0) break;
      }
    }
    return -1;
  }
  function buildProbe(frame, idx) {
    var T = D.T, chain = new Int32Array(T).fill(-1), tid = trackOf(frame, idx), i, f, j, from = frame, to = frame;
    chain[frame] = idx;
    for (i = idx, f = frame; f < T - 1; f++) {
      j = hop(f, i, tid, D.frames[f].nxt, f + 1);
      if (j < 0) break;
      chain[f + 1] = j; i = j; to = f + 1;
    }
    for (i = idx, f = frame; f > 0; f--) {
      j = hop(f, i, tid, reverseMap(f - 1), f - 1);
      if (j < 0) break;
      chain[f - 1] = j; i = j; from = f - 1;
    }
    return { track: tid, chain: chain, from: from, to: to };
  }
  function probeSpeed(f) {
    var i = S.probe ? S.probe.chain[f] : -1;
    if (i < 0) return NaN;
    var fr = D.frames[f], s = fr.segs[fr.ps[i]], sum = 0, n = 0;
    for (var k = Math.max(s.start, i - 2); k <= Math.min(s.start + s.count - 1, i + 2); k++) {
      if (fr.v[k] === fr.v[k]) { sum += fr.v[k]; n++; }
    }
    return n ? sum / n : NaN;
  }

  // ------------------------------------------------------------------ charts
  function Chart(canvas, tip, onPick, onHover) {
    this.c = canvas; this.tip = tip; this.cfg = null; this.hover = -1;
    this.onPick = onPick; this.onHover = onHover; this.geom = null;
    var self = this;
    canvas.addEventListener('pointermove', function (ev) { self.move(ev); });
    canvas.addEventListener('pointerleave', function () { self.leave(); });
    canvas.addEventListener('click', function (ev) {
      self.move(ev);
      if (self.hover >= 0 && self.onPick) self.onPick(self.hover, self.cfg);
    });
  }
  Chart.prototype.set = function (cfg) { this.cfg = cfg; if (this.hover >= (cfg ? cfg.x.length : 0)) this.hover = -1; this.draw(); };
  Chart.prototype.nearest = function (ev) {
    var g = this.geom, cfg = this.cfg;
    if (!g || !cfg || !cfg.x.length) return -1;
    var r = this.c.getBoundingClientRect(), px = ev.clientX - r.left;
    var xv = g.x0 + (px - g.L) / Math.max(g.pw, 1) * (g.x1 - g.x0), best = -1, bd = Infinity;
    for (var i = 0; i < cfg.x.length; i++) {
      if (cfg.skip && cfg.skip[i]) continue;
      var d = Math.abs(cfg.x[i] - xv);
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  };
  Chart.prototype.move = function (ev) {
    var i = this.nearest(ev);
    if (i === this.hover) return;
    this.hover = i; this.draw();
    if (this.onHover) this.onHover(i, this.cfg);
  };
  Chart.prototype.leave = function () {
    if (this.hover < 0) return;
    this.hover = -1; this.draw();
    if (this.onHover) this.onHover(-1, this.cfg);
  };
  Chart.prototype.draw = function () {
    var c = this.c, cfg = this.cfg, r = c.getBoundingClientRect();
    var w = Math.round(r.width), h = Math.round(r.height), dpr = window.devicePixelRatio || 1;
    if (!(w > 0 && h > 0)) return; // hidden: drawn again when it becomes visible
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    var g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    var ink2 = cssVar('--ink-2', '#5a636e'), grid = cssVar('--grid', '#e7e7e7'), axis = cssVar('--axis', '#c2c2c2');
    var surface = cssVar('--panel', '#ffffff');
    g.font = '11px "IBM Plex Mono", ui-monospace, monospace';
    this.tip.hidden = true;
    this.geom = null;
    if (!cfg || !cfg.x.length) {
      g.fillStyle = ink2; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(cfg && cfg.empty ? cfg.empty : 'Nothing to show for this frame', w / 2, h / 2);
      return;
    }
    // the y range follows the lines; the spread band is clipped to it, so a few
    // wild frames cannot flatten the curve the reader came for
    var i, k, s, lo = Infinity, hi = -Infinity;
    for (k = 0; k < cfg.series.length; k++) {
      s = cfg.series[k];
      for (i = 0; i < s.y.length; i++) if (finite(s.y[i])) { if (s.y[i] < lo) lo = s.y[i]; if (s.y[i] > hi) hi = s.y[i]; }
    }
    if (cfg.zero && isFinite(lo)) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) { var padv = Math.abs(hi) * 0.1 || 1; lo -= padv; hi += padv; }
    var padY = (hi - lo) * (cfg.series.some(function (q) { return q.lo; }) ? 0.22 : 0.08); lo -= padY; hi += padY;
    var x0 = cfg.x[0], x1 = cfg.x[cfg.x.length - 1];
    if (cfg.xDomain) { x0 = cfg.xDomain[0]; x1 = cfg.xDomain[1]; }
    if (x1 - x0 < 1e-9) { x0 -= 0.5; x1 += 0.5; }
    var yt = ticks(lo, hi, 4), maxLab = 0;
    for (i = 0; i < yt.values.length; i++) maxLab = Math.max(maxLab, g.measureText(tickLabel(yt.values[i], yt.step)).width);
    var L = Math.ceil(maxLab) + 12, R = 12, T = 8, B = 34, pw = Math.max(w - L - R, 10), ph = Math.max(h - T - B, 10);
    function px(v) { return L + (v - x0) / (x1 - x0) * pw; }
    function py(v) { return T + (1 - (v - lo) / (hi - lo)) * ph; }
    this.geom = { L: L, pw: pw, x0: x0, x1: x1 };

    // grid and axes
    g.lineWidth = 1; g.textBaseline = 'middle'; g.textAlign = 'right';
    for (i = 0; i < yt.values.length; i++) {
      var yy = Math.round(py(yt.values[i])) + 0.5;
      g.strokeStyle = (cfg.zero && yt.values[i] === 0) ? axis : grid;
      g.beginPath(); g.moveTo(L, yy); g.lineTo(L + pw, yy); g.stroke();
      g.fillStyle = ink2; g.fillText(tickLabel(yt.values[i], yt.step), L - 6, yy);
    }
    var xt = ticks(x0, x1, Math.max(2, Math.floor(pw / 64)));
    g.textAlign = 'center'; g.textBaseline = 'top';
    for (i = 0; i < xt.values.length; i++) {
      var xx = Math.round(px(xt.values[i])) + 0.5;
      g.strokeStyle = axis; g.beginPath(); g.moveTo(xx, T + ph); g.lineTo(xx, T + ph + 4); g.stroke();
      g.fillStyle = ink2; g.fillText(tickLabel(xt.values[i], xt.step), xx, T + ph + 6);
    }
    g.strokeStyle = axis; g.beginPath(); g.moveTo(L, T + ph + 0.5); g.lineTo(L + pw, T + ph + 0.5); g.stroke();
    g.textAlign = 'right'; g.fillStyle = ink2;
    g.fillText(cfg.xLabel || '', L + pw, T + ph + 19);

    g.save();
    g.beginPath(); g.rect(L, T, pw, ph); g.clip();
    var brk = cfg.breakBefore || [];
    // spread bands
    for (k = 0; k < cfg.series.length; k++) {
      s = cfg.series[k];
      if (!s.lo) continue;
      g.fillStyle = s.color; g.globalAlpha = 0.13;
      var start = -1;
      for (i = 0; i <= s.y.length; i++) {
        var ok = i < s.y.length && finite(s.lo[i]) && finite(s.hi[i]);
        if (start >= 0 && (!ok || brk[i])) {
          g.beginPath();
          for (var a = start; a < i; a++) g.lineTo(px(cfg.x[a]), py(s.hi[a]));
          for (a = i - 1; a >= start; a--) g.lineTo(px(cfg.x[a]), py(s.lo[a]));
          g.closePath(); g.fill();
          start = -1;
        }
        if (ok && start < 0) start = i;
      }
      g.globalAlpha = 1;
    }
    // lines (broken wherever data are missing)
    g.lineJoin = 'round'; g.lineCap = 'round';
    for (k = 0; k < cfg.series.length; k++) {
      s = cfg.series[k];
      g.strokeStyle = s.color; g.lineWidth = 2;
      g.beginPath();
      var pen = false, alone = [];
      for (i = 0; i < s.y.length; i++) {
        if (!finite(s.y[i])) { pen = false; continue; }
        if (brk[i]) pen = false;
        if (pen) g.lineTo(px(cfg.x[i]), py(s.y[i]));
        else {
          g.moveTo(px(cfg.x[i]), py(s.y[i]));
          if (i + 1 >= s.y.length || !finite(s.y[i + 1]) || brk[i + 1]) alone.push(i);
        }
        pen = true;
      }
      g.stroke();
      g.fillStyle = s.color;
      for (i = 0; i < alone.length; i++) { g.beginPath(); g.arc(px(cfg.x[alone[i]]), py(s.y[alone[i]]), 2, 0, Math.PI * 2); g.fill(); }
    }
    g.restore();

    function dots(idx) {
      for (var q = 0; q < cfg.series.length; q++) {
        var sr = cfg.series[q];
        if (!finite(sr.y[idx])) continue;
        g.fillStyle = surface; g.beginPath(); g.arc(px(cfg.x[idx]), py(sr.y[idx]), 6, 0, Math.PI * 2); g.fill();
        g.fillStyle = sr.color; g.beginPath(); g.arc(px(cfg.x[idx]), py(sr.y[idx]), 4, 0, Math.PI * 2); g.fill();
      }
    }
    // reference line: the current frame (or the probe position)
    if (finite(cfg.cursor) && cfg.cursor >= x0 && cfg.cursor <= x1) {
      var cx = Math.round(px(cfg.cursor)) + 0.5;
      g.strokeStyle = ink2; g.lineWidth = 1.5; g.setLineDash([6, 4]);
      g.beginPath(); g.moveTo(cx, T); g.lineTo(cx, T + ph); g.stroke();
      g.setLineDash([]);
      if (cfg.cursorIndex >= 0) dots(cfg.cursorIndex);
      if (cfg.cursorLabel) {
        g.fillStyle = ink2; g.textBaseline = 'top';
        var right = cx + 6 + g.measureText(cfg.cursorLabel).width < L + pw;
        g.textAlign = right ? 'left' : 'right';
        g.fillText(cfg.cursorLabel, cx + (right ? 6 : -6), T);
      }
    }
    // hover crosshair and tooltip
    if (this.hover >= 0 && this.hover < cfg.x.length) {
      var hx = Math.round(px(cfg.x[this.hover])) + 0.5;
      g.strokeStyle = ink2; g.lineWidth = 1;
      g.beginPath(); g.moveTo(hx, T); g.lineTo(hx, T + ph); g.stroke();
      dots(this.hover);
      var tip = this.tip;
      clear(tip);
      tip.appendChild(el('div', 'tip-head', cfg.tipHead ? cfg.tipHead(this.hover) : ''));
      for (k = 0; k < cfg.series.length; k++) {
        s = cfg.series[k];
        var row = el('div', 'tip-row'), key = el('span', 'tip-key');
        key.style.color = s.color;
        row.appendChild(key);
        row.appendChild(el('span', 'tip-val', cfg.fmt ? cfg.fmt(s.y[this.hover]) : num(s.y[this.hover])));
        row.appendChild(el('span', 'tip-name', s.name));
        tip.appendChild(row);
      }
      tip.hidden = false;
      // place it beside the crosshair, on whichever side has room, never over it
      var tw = tip.offsetWidth || 200;
      var left = hx + 12 + tw <= w ? hx + 12 : hx - 12 - tw;
      tip.style.left = clamp(left, 0, Math.max(0, w - tw)) + 'px';
      tip.style.top = '4px';
    }
  };

  function movingMean(arr, win) {
    if (win <= 1) return arr.slice();
    var h = (win - 1) >> 1, out = new Array(arr.length);
    for (var i = 0; i < arr.length; i++) {
      var sum = 0, n = 0;
      for (var j = Math.max(0, i - h); j <= Math.min(arr.length - 1, i + h); j++) if (finite(arr[j])) { sum += arr[j]; n++; }
      out[i] = finite(arr[i]) && n ? sum / n : NaN;
    }
    return out;
  }

  function seek(f) { setPlaying(false); setFrame(f); }
  var chartSpeed = new Chart($('chart-speed'), $('chart-speed-tip'), function (i, cfg) { seek(cfg.frames[i]); });
  var chartSize = new Chart($('chart-size'), $('chart-size-tip'), function (i, cfg) { seek(cfg.frames[i]); });
  var chartProfile = new Chart($('chart-profile'), $('chart-profile-tip'),
    function (i, cfg) { if (cfg.points[i] >= 0) setProbe(S.frame, cfg.points[i]); },
    function (i, cfg) { S.profileHover = i >= 0 && cfg ? cfg.points[i] : -1; requestDraw(); });
  var charts = [chartSpeed, chartSize, chartProfile];

  // ------------------------------------------------------------------ panel
  var KIND = { step: 'step edge', island: 'island outline', pit: 'pit outline' };
  function kindAt(tr, i) {
    var c = tr.kinds ? tr.kinds.charAt(i) : '';
    return c === 'i' ? 'island' : c === 'p' ? 'pit' : c === 's' ? 'step' : tr.kind;
  }
  function motionWords(kind, v) {
    if (!finite(v)) return ['not measured in this frame', ''];
    if (Math.abs(v) < 0.02) return ['hardly moving', ''];
    if (kind === 'island') return v > 0 ? ['island growing', 'advance'] : ['island shrinking', 'retreat'];
    if (kind === 'pit') return v > 0 ? ['pit filling in', 'advance'] : ['pit opening up', 'retreat'];
    return v > 0 ? ['bright side advancing', 'advance'] : ['bright side retreating', 'retreat'];
  }
  function tile(label, value, unit, sub, dotClass, heading, hint) {
    var t = el('div', 'tile');
    if (hint) t.title = hint;
    t.appendChild(el('div', 'tile-label', label));
    var v = el('div', 'tile-value');
    v.appendChild(el('span', null, value));
    if (unit) v.appendChild(el('span', 'tile-unit', unit));
    t.appendChild(v);
    var sb = el('div', 'tile-sub');
    if (dotClass) sb.appendChild(el('span', 'dot ' + dotClass));
    if (finite(heading)) sb.appendChild(compass(heading));
    sb.appendChild(el('span', null, sub || ''));
    t.appendChild(sb);
    return t;
  }
  function compass(deg) {
    var ns = 'http://www.w3.org/2000/svg';
    var svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 16 16'); svg.setAttribute('class', 'compass'); svg.setAttribute('aria-hidden', 'true');
    var p = document.createElementNS(ns, 'path');
    p.setAttribute('d', 'M2.5 8h10M9 4.5 12.5 8 9 11.5');
    p.setAttribute('fill', 'none'); p.setAttribute('stroke', 'currentColor'); p.setAttribute('stroke-width', '1.8');
    p.setAttribute('stroke-linecap', 'round'); p.setAttribute('stroke-linejoin', 'round');
    p.setAttribute('transform', 'rotate(' + (-deg) + ' 8 8)');
    svg.appendChild(p);
    return svg;
  }
  function headingWords(deg) {
    if (!finite(deg)) return '';
    var names = ['right', 'up-right', 'up', 'up-left', 'left', 'down-left', 'down', 'down-right'];
    return 'towards ' + names[Math.round(deg / 45) % 8];
  }
  function degrees(deg) { return (Math.round(deg) % 360) + '°'; }
  function edgeLink(id) {
    var b = el('button', 'link', 'Edge ' + id);
    b.type = 'button';
    b.addEventListener('click', function () { select(id, true); setTab('edge'); });
    return b;
  }
  function frameLink(f) {
    var b = el('button', 'link', 'frame ' + f);
    b.type = 'button';
    b.addEventListener('click', function () { seek(f); });
    return b;
  }
  function storyLine(parts) {
    var li = el('li'), span = el('span');
    parts.forEach(function (p) { span.appendChild(typeof p === 'string' ? document.createTextNode(p) : p); });
    li.appendChild(span);
    return li;
  }

  function renderOverview() {
    var box = $('overview-tiles'), u = units();
    clear(box);
    if (!D) return;
    var none = D.tracks.length === 0;
    $('empty-title').textContent = none ? 'No edges were found' : 'Click an edge in the image';
    $('empty-text').textContent = none
      ? 'Nothing in this movie stood out from the noise as an edge that lasts. In the Analysis tab, raise Sensitivity or lower "Shortest edge to keep", then run again.'
      : 'Every coloured line is one tracked edge. Click it to see how fast it moves, in which direction, and how that changes over the movie.';
    if (none) return;
    var speeds = D.tracks.map(function (t) { return t.meanAbs; }).filter(finite).sort(function (a, b) { return a - b; });
    var med = speeds.length ? speeds[speeds.length >> 1] : NaN;
    box.appendChild(tile('Edges tracked', String(D.tracks.length), '', 'across ' + D.T + ' frames'));
    box.appendChild(tile('Typical speed', num(med * u.V), u.vu, 'median over edges'));
    // the fastest edge that lasted long enough to mean something
    var minLife = Math.min(10, Math.ceil(D.T / 2));
    var lasting = D.tracks.filter(function (t) { return t.f.length >= minLife; });
    var fast = (lasting.length ? lasting : D.tracks).slice().sort(function (a, b) { return b.pace - a.pace; })[0];
    var ft = el('div', 'tile');
    ft.appendChild(el('div', 'tile-label', 'Fastest'));
    var fv = el('div', 'tile-value');
    fv.appendChild(edgeLink(fast.id));
    ft.appendChild(fv);
    ft.appendChild(el('div', 'tile-sub', num(fast.pace * u.V) + ' ' + u.vu + (fast.drifts && fast.meanDrift >= Math.abs(fast.meanV) ? ' drift' : '')));
    box.appendChild(ft);
  }

  function renderQuality() {
    var q = $('quality-note'), c = D && D.meta.info ? D.meta.info.edge_clarity : null;
    var faint = finite(c) && c < 4 && D.tracks.length > 0;
    q.hidden = !faint;
    if (faint) q.textContent = 'The edges in this movie are faint compared with the noise (about ' + num(c, 2) + '× the noise level). Expect gaps in the edges and noisier speeds; more smoothing in the Analysis tab can help.';
  }

  function renderSelection() {
    var tr = S.sel && D ? D.byId[S.sel] : null;
    $('edge-empty').hidden = !!tr;
    $('edge-detail').hidden = !tr;
    var bar = $('lifespan-bar');
    renderQuality();
    if (!tr) {
      bar.style.width = '0';
      renderOverview();
      renderList();
      return;
    }
    var span = Math.max(D.T - 1, 1);
    bar.style.left = (tr.first / span * 100) + '%';
    bar.style.width = Math.max((tr.last - tr.first) / span * 100, 0.6) + '%';
    $('edge-title').textContent = 'Edge ' + tr.id;
    $('edge-kind').textContent = KIND[tr.kind] || 'edge';

    var story = $('edge-story');
    clear(story);
    var b = tr.began, e = tr.ended;
    if (b[0] === 'start') story.appendChild(storyLine(['Already there in the first frame']));
    else if (b[0] === 'born') story.appendChild(storyLine(['Appeared in ', frameLink(tr.first)]));
    else if (b[0] === 'entered') story.appendChild(storyLine(['Came into view in ', frameLink(tr.first)]));
    else if (b[0] === 'split') story.appendChild(storyLine(['Split off from ', edgeLink(b[1]), ' in ', frameLink(tr.first)]));
    D.tracks.forEach(function (o) {
      if (o.id === tr.id) return;
      if (o.began[0] === 'split' && o.began[1] === tr.id) story.appendChild(storyLine([edgeLink(o.id), ' split off from it in ', frameLink(o.first)]));
      if (o.ended[0] === 'merged' && o.ended[1] === tr.id) story.appendChild(storyLine([edgeLink(o.id), ' merged into it after ', frameLink(o.last)]));
    });
    if (e[0] === 'end') story.appendChild(storyLine(['Still there in the last frame']));
    else if (e[0] === 'vanished') story.appendChild(storyLine(['Vanished after ', frameLink(tr.last)]));
    else if (e[0] === 'left') story.appendChild(storyLine(['Left the view after ', frameLink(tr.last)]));
    else if (e[0] === 'merged') story.appendChild(storyLine(['Merged into ', edgeLink(e[1]), ' after ', frameLink(tr.last)]));

    renderTimeCharts();
    renderFrame();
    renderList();
  }

  function timeAxis(tr) {
    var u = units();
    return {
      x: tr.f.map(function (f) { return f * u.T; }),
      breakBefore: tr.f.map(function (f, i) { return i > 0 && f - tr.f[i - 1] > 1; }),
      label: u.hasT ? 'time, ' + u.tu : 'frame',
      domain: [tr.first * u.T, Math.max(tr.last, tr.first + 1) * u.T],
      head: function (i) { return 'Frame ' + tr.f[i] + (u.hasT ? ' · ' + num(tr.f[i] * u.T, 4) + ' ' + u.tu : ''); }
    };
  }
  function probeOn(tr) { return !!(S.probe && tr && S.probe.track === tr.id); }

  function renderTimeCharts() {
    var tr = S.sel && D ? D.byId[S.sel] : null;
    if (!tr) return;
    var u = units(), ax = timeAxis(tr), c1 = cssVar('--series-1', '#257de0'), c2 = cssVar('--series-2', '#f47230');
    var what = tr.closed ? 'Outline speed' : 'Speed';
    var mean = movingMean(tr.v.map(function (v) { return finite(v) ? v * u.V : NaN; }), S.smooth);
    var sd = tr.sd.map(function (v) { return finite(v) ? v * u.V : NaN; });
    var series = [{
      name: tr.closed ? 'whole outline' : 'whole edge', color: c1, y: mean,
      lo: mean.map(function (m, i) { return finite(m) && finite(sd[i]) ? m - sd[i] : NaN; }),
      hi: mean.map(function (m, i) { return finite(m) && finite(sd[i]) ? m + sd[i] : NaN; })
    }];
    var probing = probeOn(tr);
    if (probing) {
      series.push({ name: 'at the probe', color: c2, y: movingMean(tr.f.map(function (f) { var v = probeSpeed(f); return finite(v) ? v * u.V : NaN; }), S.smooth) });
    }
    $('chart-speed-title').textContent = what + ' over time, ' + u.vu;
    var lg = $('speed-legend');
    clear(lg);
    function key(color, text, band) {
      var sp = el('span'), i = el('i');
      i.style.borderColor = color;
      if (band) { i.style.borderTopWidth = '8px'; i.style.opacity = '0.3'; }
      sp.appendChild(i); sp.appendChild(document.createTextNode(text));
      lg.appendChild(sp);
    }
    key(c1, tr.closed ? 'mean over the outline' : 'mean over the edge');
    key(c1, 'how much it varies along the edge (±1 SD), not an error bar', true);
    if (probing) key(c2, 'at the probe');
    chartSpeed.set({
      x: ax.x, frames: tr.f, series: series, zero: true, xLabel: ax.label, xDomain: ax.domain, breakBefore: ax.breakBefore,
      cursor: S.frame * u.T, cursorIndex: tr.at[S.frame], tipHead: ax.head,
      fmt: function (v) { return signed(v) + ' ' + u.vu; }
    });

    var sizeY = tr.closed
      ? tr.area.map(function (v) { return finite(v) ? v * u.L * u.L : NaN; })
      : tr.len.map(function (v) { return finite(v) ? v * u.L : NaN; });
    var sizeUnit = tr.closed ? u.lu + '²' : u.lu;
    $('chart-size-title').textContent = (tr.closed ? 'Enclosed area over time, ' : 'Length over time, ') + sizeUnit;
    chartSize.set({
      x: ax.x, frames: tr.f, series: [{ name: tr.closed ? 'area' : 'length', color: c1, y: sizeY }],
      xLabel: ax.label, xDomain: ax.domain, breakBefore: ax.breakBefore,
      cursor: S.frame * u.T, cursorIndex: tr.at[S.frame], tipHead: ax.head,
      fmt: function (v) { return num(v, 4) + ' ' + sizeUnit; }
    });
    renderSpeedTable();
    renderProbeHint();
  }

  function renderProbeHint() {
    var tr = S.sel && D ? D.byId[S.sel] : null, hint = $('probe-hint');
    if (!tr) return;
    if (!probeOn(tr)) {
      hint.textContent = 'Click a point on the selected edge to pin a probe that travels with that point, and chart the speed there as well.';
    } else if (S.probe.chain[S.frame] < 0) {
      hint.textContent = 'The probe could only be followed from frame ' + S.probe.from + ' to ' + S.probe.to + ', so it is not shown in this frame. Press Esc to remove it.';
    } else {
      hint.textContent = 'The orange ring is the probe. It rides along with that point of the edge (frames ' + S.probe.from + ' to ' + S.probe.to + '). Press Esc or click empty space to remove it.';
    }
  }

  function renderSpeedTable() {
    var box = $('speed-table'), show = S.speedTable;
    $('speed-table-toggle').setAttribute('aria-pressed', show ? 'true' : 'false');
    $('speed-table-toggle').textContent = show ? 'Chart' : 'Table';
    box.hidden = !show;
    $('chart-speed-box').hidden = show;
    clear(box);
    var tr = S.sel && D ? D.byId[S.sel] : null;
    if (!show || !tr) return;
    var u = units(), probing = probeOn(tr);
    var table = el('table'), head = el('tr');
    ['Frame'].concat(u.hasT ? ['Time, ' + u.tu] : [], ['Mean speed, ' + u.vu, 'Varies by (SD)'], probing ? ['At the probe'] : [])
      .forEach(function (h) { head.appendChild(el('th', null, h)); });
    var thead = el('thead'); thead.appendChild(head); table.appendChild(thead);
    var body = el('tbody');
    tr.f.forEach(function (f, i) {
      var row = el('tr');
      row.appendChild(el('td', null, String(f)));
      if (u.hasT) row.appendChild(el('td', null, num(f * u.T, 4)));
      row.appendChild(el('td', null, finite(tr.v[i]) ? signed(tr.v[i] * u.V) : '–'));
      row.appendChild(el('td', null, finite(tr.sd[i]) ? num(tr.sd[i] * u.V) : '–'));
      if (probing) { var pv = probeSpeed(f); row.appendChild(el('td', null, finite(pv) ? signed(pv * u.V) : '–')); }
      body.appendChild(row);
    });
    table.appendChild(body);
    box.appendChild(table);
  }

  function renderFrame() {
    if (!D) return;
    var u = units(), f = S.frame;
    $('hud-frame-no').textContent = 'Frame ' + f + ' / ' + (D.T - 1);
    $('hud-time').textContent = u.hasT ? 't = ' + num(f * u.T, 4) + ' ' + u.tu : '';
    var tr = S.sel ? D.byId[S.sel] : null;
    if (!tr) return;
    var i = tr.at[f], here = i >= 0, tiles = $('edge-tiles');
    clear(tiles);
    $('edge-absent').hidden = here;
    if (!here) {
      var target = f < tr.first ? tr.first : f > tr.last ? tr.last : nearestPresent(tr, f);
      $('edge-absent-text').textContent = 'Not visible in frame ' + f + '. It exists in frames ' + tr.first + ' to ' + tr.last + '.';
      $('edge-absent-go').textContent = 'Go to frame ' + target;
      $('edge-absent-go').onclick = function () { seek(target); };
    }
    var kind = here ? kindAt(tr, i) : tr.kind, closed = kind !== 'step';
    var v = here ? tr.v[i] : NaN, words = motionWords(kind, v), away = 'not in this frame';
    tiles.appendChild(tile(closed ? 'Outline speed' : 'Speed', signed(v * u.V), u.vu, here ? words[0] : away, words[1], NaN,
      closed ? 'How fast the outline advances, averaged around the shape. Positive: the bright side gains ground (an island grows, a pit fills in)' : 'How fast the edge moves at right angles to itself, averaged along it'));
    if (closed) {
      var drift = here ? tr.drift[i] : NaN;
      var drifting = finite(drift) && drift > driftFloor(tr, i) && finite(tr.dhead[i]);
      tiles.appendChild(tile('Drift', finite(drift) ? num(drift * u.V) : '–', u.vu,
        !here ? away : drifting ? 'sliding ' + headingWords(tr.dhead[i]) : 'no clear drift', '', drifting ? tr.dhead[i] : NaN,
        'How fast the shape as a whole slides across the image'));
      tiles.appendChild(tile('Area', here ? num(tr.area[i] * u.L * u.L, 4) : '–', u.lu + '²', here ? 'inside the outline' : away));
      tiles.appendChild(tile('Perimeter', here ? num(tr.len[i] * u.L, 4) : '–', u.lu, here ? 'length of the outline' : away));
    } else {
      var head = here ? tr.head[i] : NaN;
      tiles.appendChild(tile('Heading', finite(head) ? degrees(head) : '–', '', !here ? away : finite(head) ? headingWords(head) : 'no single direction', '', head,
        'Direction of travel on screen: 0° is right, 90° is up'));
      tiles.appendChild(tile('Length', here ? num(tr.len[i] * u.L, 4) : '–', u.lu, !here ? away : tr.pieces && tr.pieces[i] > 1 ? 'in ' + tr.pieces[i] + ' pieces' : 'along the edge'));
      tiles.appendChild(tile('Net advance', here ? signed(netAdvance(tr, i) * u.L) : '–', u.lu, here ? 'since frame ' + tr.first : away, '', NaN,
        'The speed added up over time: how far the edge has moved forward (+) or back (−) since it was first seen'));
    }
    tiles.appendChild(tile('Step contrast', here ? num(tr.con[i]) : '–', '', here ? 'brightness jump, image units' : away));
    tiles.appendChild(tile('Edge width', here && finite(tr.wid[i]) ? num(tr.wid[i] * u.L) : '–', u.lu, here ? 'blur of the step' : away));

    var life = $('edge-life');
    clear(life);
    life.appendChild(document.createTextNode('Over its whole life: mean '));
    life.appendChild(el('b', null, signed(tr.meanV * u.V) + ' ' + u.vu));
    if (tr.drifts) life.appendChild(document.createTextNode(', drifting at ' + num(tr.meanDrift * u.V) + ' ' + u.vu));
    life.appendChild(document.createTextNode(', fastest ' + num(tr.maxAbs * u.V) + ' ' + u.vu + ' in '));
    life.appendChild(frameLink(tr.maxAt));
    life.appendChild(document.createTextNode('.'));

    // move the frame cursor in the time charts without rebuilding them
    [chartSpeed, chartSize].forEach(function (c) {
      if (c.cfg) { c.cfg.cursor = f * u.T; c.cfg.cursorIndex = i; c.draw(); }
    });
    renderProfile();
    renderProbeHint();
  }
  // speed integrated over time (trapezoid rule over the measured frames), as in the saved tables
  function netAdvance(tr, i) {
    var sum = 0, pv = NaN, pf = 0;
    for (var q = 0; q <= i; q++) {
      var v = tr.v[q];
      if (!finite(v)) continue;
      if (finite(pv)) sum += 0.5 * (pv + v) * (tr.f[q] - pf);
      pv = v; pf = tr.f[q];
    }
    return sum;
  }
  function nearestPresent(tr, f) {
    var best = tr.first, bd = Infinity;
    for (var i = 0; i < tr.f.length; i++) { var d = Math.abs(tr.f[i] - f); if (d < bd) { bd = d; best = tr.f[i]; } }
    return best;
  }

  function renderProfile() {
    var tr = S.sel && D ? D.byId[S.sel] : null;
    if (!tr) return;
    var u = units(), fr = D.frames[S.frame], xs = [], ys = [], pts = [], skip = [], dist = 0, cursor = NaN, cursorIndex = -1;
    var probeIdx = probeOn(tr) ? S.probe.chain[S.frame] : -1;
    for (var q = 0; q < fr.segs.length; q++) {
      var s = fr.segs[q];
      if (s.track !== tr.id) continue;
      if (xs.length) { xs.push(dist * u.L); ys.push(NaN); pts.push(-1); skip.push(true); }
      for (var i = s.start; i < s.start + s.count; i++) {
        if (i > s.start) dist += Math.sqrt(Math.pow(fr.x[i] - fr.x[i - 1], 2) + Math.pow(fr.y[i] - fr.y[i - 1], 2));
        if (i === probeIdx) { cursor = dist * u.L; cursorIndex = xs.length; }
        xs.push(dist * u.L); ys.push(fr.v[i] === fr.v[i] ? fr.v[i] * u.V : NaN); pts.push(i); skip.push(false);
      }
    }
    $('chart-profile-title').textContent = 'Speed along the edge in this frame, ' + u.vu;
    chartProfile.set({
      x: xs, points: pts, skip: skip, series: [{ name: 'speed', color: cssVar('--series-1', '#257de0'), y: ys }],
      zero: true, xLabel: 'distance along the edge, ' + u.lu, cursor: cursor, cursorIndex: cursorIndex,
      cursorLabel: finite(cursor) ? 'probe' : '',
      empty: 'The edge is not visible in this frame',
      tipHead: function (k) { return num(xs[k], 4) + ' ' + u.lu + ' along the edge'; },
      fmt: function (v) { return signed(v) + ' ' + u.vu; }
    });
    // keep the marker on the image in step with the chart's hover
    S.profileHover = chartProfile.hover >= 0 && chartProfile.hover < pts.length ? pts[chartProfile.hover] : -1;
  }

  // ------------------------------------------------------------------ list
  function renderList() {
    var list = $('edge-list'), u = units();
    clear(list);
    if (!D) return;
    $('edge-count').textContent = String(D.tracks.length);
    $('list-speed-unit').textContent = 'Mean speed, ' + u.vu;
    var rows = D.tracks.slice();
    if (S.sort === 'speed') rows.sort(function (a, b) { return b.pace - a.pace; });
    else if (S.sort === 'life') rows.sort(function (a, b) { return b.f.length - a.f.length; });
    else if (S.sort === 'length') rows.sort(function (a, b) { return b.meanLen - a.meanLen; });
    var span = Math.max(D.T - 1, 1);
    if (!rows.length) list.appendChild(el('p', 'hint', 'No edges were found in this movie.'));
    rows.forEach(function (t) {
      var row = el('button', 'edge-row');
      row.type = 'button';
      if (t.id === S.sel) row.setAttribute('aria-current', 'true');
      var id = el('span', 'edge-id'), name = el('b');
      if (S.colorMode === 'identity') { var sw = el('i', 'swatch'); sw.style.background = idColor(t.id); name.appendChild(sw); }
      name.appendChild(document.createTextNode('Edge ' + t.id));
      id.appendChild(name);
      id.appendChild(el('span', null, t.kind + ', ' + t.f.length + (t.f.length === 1 ? ' frame' : ' frames')));
      var track = el('span', 'span-track'), barEl = el('span', 'span-bar');
      barEl.style.left = (t.first / span * 100) + '%';
      barEl.style.width = ((t.last - t.first) / span * 100) + '%';
      track.appendChild(barEl);
      var sp = el('span', 'edge-speed'), main = el('span', 'edge-speed-main'), w = motionWords(t.kind, t.meanV);
      if (w[1]) main.appendChild(el('span', 'dot ' + w[1]));
      main.appendChild(el('span', null, signed(t.meanV * u.V)));
      sp.appendChild(main);
      if (t.closed) sp.appendChild(el('span', 'edge-speed-sub', t.drifts ? 'outline · drift ' + num(t.meanDrift * u.V, 2) : 'outline'));
      row.appendChild(id); row.appendChild(track); row.appendChild(sp);
      row.title = 'Edge ' + t.id + ': visible in frames ' + t.first + ' to ' + t.last;
      row.addEventListener('click', function () { select(t.id, true); setTab('edge'); });
      row.addEventListener('pointerenter', function () { S.hover = t.id; requestDraw(); });
      row.addEventListener('pointerleave', function () { S.hover = 0; requestDraw(); });
      list.appendChild(row);
    });
  }

  // ------------------------------------------------------------------ actions
  function setFrame(f) {
    if (!D) return;
    f = clamp(Math.round(f), 0, D.T - 1);
    S.frame = f;
    $('frame-slider').value = String(f);
    $('stage-tip').hidden = true; // it described the previous frame
    renderFrame();
    requestDraw();
  }
  function select(id, seekTo) {
    if (!D) return;
    var tr = id ? D.byId[id] : null;
    S.sel = tr ? id : 0;
    S.hover = 0;
    if (!S.probe || S.probe.track !== S.sel) S.probe = null;
    S.profileHover = -1;
    if (tr && seekTo && tr.at[S.frame] < 0) {
      S.frame = S.frame < tr.first ? tr.first : S.frame > tr.last ? tr.last : nearestPresent(tr, S.frame);
      $('frame-slider').value = String(S.frame);
    }
    renderSelection();
    if (!tr) renderFrame();
    requestDraw();
  }
  function setProbe(frame, idx) {
    var p = buildProbe(frame, idx);
    if (p.track !== S.sel) select(p.track, false);
    S.probe = p;
    renderTimeCharts(); renderProfile(); requestDraw();
  }
  function clearProbe() { S.probe = null; renderTimeCharts(); renderProfile(); requestDraw(); }
  function setTab(name) {
    S.tab = name;
    ['edge', 'all', 'run'].forEach(function (t) {
      $('tab-' + t).setAttribute('aria-selected', t === name ? 'true' : 'false');
      $('panel-' + t).hidden = t !== name;
    });
    if (name === 'edge') charts.forEach(function (c) { c.draw(); });
  }
  function setPlaying(on) {
    on = !!on && !!D && D.T > 1;
    if (on === S.playing) return;
    S.playing = on;
    $('play-glyph').setAttribute('d', on ? 'M4 2.8h3v10.4H4zM9 2.8h3v10.4H9z' : 'M4.5 2.8v10.4L13 8z');
    $('btn-play').setAttribute('aria-label', on ? 'Pause' : 'Play');
    if (on) { S.lastTick = 0; requestAnimationFrame(tick); }
  }
  function tick(ts) {
    if (!S.playing || !D) return;
    var every = 1000 / S.fps;
    if (!S.lastTick) S.lastTick = ts - every;
    if (ts - S.lastTick >= every) {
      // keep the average rate honest instead of rounding every frame up to a screen refresh
      S.lastTick = ts - S.lastTick > 3 * every ? ts : S.lastTick + every;
      setFrame((S.frame + 1) % D.T);
    }
    requestAnimationFrame(tick);
  }
  function refreshUnits() {
    var u = units(), top = num(vmax() * u.V);
    $('legend-title').textContent = 'Speed, ' + u.vu;
    $('legend-min').textContent = '−' + top + ' or less';
    $('legend-max').textContent = '+' + top + ' or more';
    $('color-range-unit').textContent = u.vu;
    $('color-range').value = String(Number((vmax() * u.V).toPrecision(4)));
    $('legend-speed').hidden = S.colorMode !== 'speed';
    $('units-summary').textContent = 'Units: ' + (u.hasL ? num(S.units.px, 4) + ' ' + u.lu + '/px' : 'pixels') + ', ' + (u.hasT ? num(S.units.dt, 4) + ' ' + u.tu + '/frame' : 'frames');
    renderSelection();
    renderFrame();
    requestDraw();
  }

  // ------------------------------------------------------------------ export
  function cell(v, sep) {
    if (v === null || v === undefined || (typeof v === 'number' && !isFinite(v))) return '';
    var s = String(v);
    if (sep === '\t') return s.replace(/[\t\n]/g, ' ');
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function toText(table, sep) {
    return table.map(function (r) { return r.map(function (v) { return cell(v, sep); }).join(sep); }).join('\n') + '\n';
  }
  function r4(v) { return finite(v) ? Number(v.toPrecision(5)) : null; }
  // column names follow the saved CSV tables: plain names in px and frames,
  // a unit suffix once a calibration is set
  function names() {
    var u = units(), lu = asciiUnit(u.lu), tu = asciiUnit(u.tu), cal = u.hasL || u.hasT;
    var per = '_' + lu + '_per_' + tu;
    return {
      u: u,
      speed: cal ? 'speed' + per : 'speed_px_per_frame',
      rate: function (base) { return cal ? base + per : base; },
      len: function (base) { return base + '_' + lu; },
      area: 'area_' + lu + '2', time: 'time_' + tu
    };
  }
  function edgeTable(tr) {
    var n = names(), u = n.u, probing = probeOn(tr);
    var header = ['edge', 'frame'].concat(u.hasT ? [n.time] : [], [
      'kind', n.speed, n.rate('speed_sd'), n.len('length'), n.len('x'), n.len('y'),
      'heading_deg', 'contrast', n.len('width'), n.area, n.rate('uniform_speed'), n.rate('drift_speed'), 'drift_heading_deg'
    ], probing ? [n.rate('speed_at_probe')] : []);
    var rows = tr.f.map(function (f, i) {
      var sc = function (a, k) { return finite(a[i]) ? r4(a[i] * k) : null; };
      var row = [tr.id, f];
      if (u.hasT) row.push(r4(f * u.T));
      row.push(kindAt(tr, i), sc(tr.v, u.V), sc(tr.sd, u.V), sc(tr.len, u.L), sc(tr.cx, u.L), sc(tr.cy, u.L),
        sc(tr.head, 1), sc(tr.con, 1), sc(tr.wid, u.L), sc(tr.area, u.L * u.L), sc(tr.grow, u.V), sc(tr.drift, u.V), sc(tr.dhead, 1));
      if (probing) { var pv = probeSpeed(f); row.push(finite(pv) ? r4(pv * u.V) : null); }
      return row;
    });
    return [header].concat(rows);
  }
  var BEGAN = { start: 'present at start', born: 'appeared', entered: 'entered view', split: 'split from edge ' };
  var ENDED = { end: 'present at end', vanished: 'vanished', left: 'left view', merged: 'merged into edge ' };
  function allTable() {
    var n = names(), u = n.u;
    var header = ['edge', 'kind', 'first_frame', 'last_frame', 'frames_seen', 'began', 'ended',
      'mean_' + n.speed, n.rate('mean_abs_speed'), n.rate('max_abs_speed'), n.rate('mean_drift_speed'), n.len('mean_length')];
    var rows = D.tracks.map(function (t) {
      return [t.id, t.kind, t.first, t.last, t.f.length,
        BEGAN[t.began[0]] + (t.began[1] || ''), ENDED[t.ended[0]] + (t.ended[1] || ''),
        r4(t.meanV * u.V), r4(t.meanAbs * u.V), r4(t.maxAbs * u.V), r4(t.meanDrift * u.V), r4(t.meanLen * u.L)];
    });
    return [header].concat(rows);
  }
  function note(id, text) {
    var n = $(id);
    n.textContent = text;
    setTimeout(function () { if (n.textContent === text) n.textContent = ''; }, 6000);
  }
  // some page hosts do not let a page start a download and offer their own way of saving a file
  var hostSave = null;
  try {
    if (window.claude && typeof window.claude.use === 'function') {
      window.claude.use('downloads').then(function (d) { hostSave = d || null; }, function () { /* not offered */ });
    }
  } catch (e) { /* not offered */ }
  function download(name, table, noteId) {
    // the byte-order mark makes Excel read the file as UTF-8
    var text = '\ufeff' + toText(table, ',');
    if (hostSave) {
      hostSave.save({ filename: name, data: text }).then(
        function () { note(noteId, 'Saved ' + name + '.'); },
        function (err) { note(noteId, err && err.code === 'declined' ? 'Nothing was saved.' : 'The file could not be saved here. Use Copy instead.'); });
      return;
    }
    try {
      var a = el('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }));
      a.download = name;
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
      note(noteId, 'Download started: ' + name + '. If nothing arrives, use Copy.');
    } catch (e) { note(noteId, 'Downloads are blocked here. Use Copy instead.'); }
  }
  // tab-separated text pastes straight into spreadsheet columns
  function copy(table, noteId) {
    var text = toText(table, '\t');
    var done = function () { note(noteId, 'Copied. Paste it into a spreadsheet.'); };
    var manual = function () {
      var box = $('copy-fallback'), area = $('copy-text');
      try {
        area.value = text; box.hidden = false; area.focus(); area.select();
        if (document.execCommand && document.execCommand('copy')) { box.hidden = true; done(); return; }
      } catch (e) { /* fall through to copying by hand */ }
      note(noteId, 'Copying is blocked here. The table is shown below: select it and copy by hand.');
    };
    try { navigator.clipboard.writeText(text).then(done, manual); } catch (e) { manual(); }
  }
  function baseName() { return (D.meta.name || 'movie').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_'); }

  // ------------------------------------------------------------------ prefs
  function unitsKey() { return 'edgetrack:units:' + D.meta.name + ':' + D.W + 'x' + D.H + 'x' + D.T; }
  function savePrefs() {
    try {
      localStorage.setItem('edgetrack:prefs', JSON.stringify({
        colorMode: S.colorMode, show: S.show, look: S.look, lineW: S.lineW, fps: S.fps, smooth: S.smooth
      }));
    } catch (e) { /* storage may be unavailable */ }
  }
  // a calibration typed in by hand is remembered for this movie, but only for as
  // long as the file itself carries the same calibration it had at that moment
  function saveUnits() {
    try { if (D) localStorage.setItem(unitsKey(), JSON.stringify({ units: S.units, file: S.fileUnits })); } catch (e) { /* ignore */ }
  }
  function loadPrefs() {
    try {
      var p = JSON.parse(localStorage.getItem('edgetrack:prefs') || 'null');
      if (p) {
        if (['speed', 'identity', 'plain'].indexOf(p.colorMode) >= 0) S.colorMode = p.colorMode;
        if (p.show) ['arrows', 'trail', 'labels', 'dim'].forEach(function (k) { if (typeof p.show[k] === 'boolean') S.show[k] = p.show[k]; });
        if (['grey', 'gold', 'off'].indexOf(p.look) >= 0) S.look = p.look;
        if (p.lineW >= 1 && p.lineW <= 4) S.lineW = p.lineW;
        if ([4, 8, 15, 30].indexOf(p.fps) >= 0) S.fps = p.fps;
        if ([1, 3, 5, 9].indexOf(p.smooth) >= 0) S.smooth = p.smooth;
      }
    } catch (e) { /* ignore */ }
  }
  function ensureOption(select, value) {
    if (!value) return;
    var kids = select.children || [];
    for (var i = 0; i < kids.length; i++) if (kids[i].value === value) return;
    var o = el('option', null, value);
    o.value = value;
    select.appendChild(o);
  }
  function syncControls() {
    $('color-' + S.colorMode).checked = true;
    $('show-arrows').checked = S.show.arrows; $('show-trail').checked = S.show.trail;
    $('show-labels').checked = S.show.labels; $('show-dim').checked = S.show.dim;
    $('image-look').value = S.look; $('line-weight').value = String(S.lineW);
    $('play-speed').value = String(S.fps); $('smooth-' + S.smooth).checked = true;
    $('unit-pixel').value = S.units.px > 0 ? String(S.units.px) : '';
    $('unit-frame').value = S.units.dt > 0 ? String(S.units.dt) : '';
    ensureOption($('unit-length'), S.units.lu); ensureOption($('unit-time'), S.units.tu);
    $('unit-length').value = S.units.lu; $('unit-time').value = S.units.tu;
  }

  // ------------------------------------------------------------------ load
  var SETTING_IDS = { sensitivity: 'set-sensitivity', sigma: 'set-sigma', min_length: 'set-min-length', max_speed: 'set-max-speed', lag: 'set-lag', min_lifetime: 'set-min-lifetime', level: 'set-level', scan: 'set-scan' };
  var DEFAULTS = { sensitivity: 1, sigma: null, min_length: 12, max_speed: 6, lag: 1, min_lifetime: 3, level: 'none', scan: 'none' };
  function putValue(id, value) {
    var c = $(id);
    // a slider would silently clamp a value outside its range: widen it first
    if (c.type === 'range' && finite(Number(value))) {
      if (Number(value) < Number(c.min)) c.min = String(value);
      if (Number(value) > Number(c.max)) c.max = String(value);
    }
    c.value = String(value);
  }
  function showSettings(st, used) {
    Object.keys(SETTING_IDS).forEach(function (k) { if (st[k] !== undefined && st[k] !== null) putValue(SETTING_IDS[k], st[k]); });
    // smoothing: null means "chosen automatically"; show the value that was used
    var auto = st.sigma === null || st.sigma === undefined;
    $('set-sigma-auto').checked = auto;
    if (auto && used > 0) putValue('set-sigma', used);
    refreshOutputs();
  }
  function readSettings() {
    var out = {};
    Object.keys(SETTING_IDS).forEach(function (k) {
      var v = $(SETTING_IDS[k]).value;
      out[k] = (k === 'level' || k === 'scan') ? v : Number(v);
    });
    if ($('set-sigma-auto').checked) out.sigma = null;
    return out;
  }
  function refreshOutputs() {
    var auto = $('set-sigma-auto').checked;
    $('set-sigma').disabled = auto || !APP;
    $('out-sensitivity').textContent = '×' + num(Number($('set-sensitivity').value), 3);
    $('out-sigma').textContent = num(Number($('set-sigma').value), 3) + ' px' + (auto ? ' (automatic)' : '');
    $('out-min-length').textContent = $('set-min-length').value + ' px';
    $('out-max-speed').textContent = $('set-max-speed').value + ' px/frame';
    var lag = Number($('set-lag').value);
    $('out-lag').textContent = 't − ' + lag + ' and t + ' + lag;
    var ml = Number($('set-min-lifetime').value);
    $('out-min-lifetime').textContent = ml + (ml === 1 ? ' frame' : ' frames');
  }
  function renderFacts() {
    var dl = $('run-facts'), m = D.meta, info = m.info || {}, st = m.settings || {};
    clear(dl);
    function fact(k, v) { dl.appendChild(el('dt', null, k)); dl.appendChild(el('dd', null, v)); }
    fact('Movie', m.name);
    fact('Size', m.width + ' × ' + m.height + ' px, ' + m.n_frames + ' frames');
    fact('Edges tracked', String(D.tracks.length));
    if (finite(info.edge_clarity)) {
      var c = info.edge_clarity;
      fact('Edge clarity', num(c, 2) + '× the noise, ' + (c >= 8 ? 'clear' : c >= 4 ? 'fair' : 'faint: expect gaps'));
    }
    if (finite(info.sigma_used)) fact('Smoothing used', num(info.sigma_used) + ' px');
    if (info.level_used && info.level_used !== 'none') fact('Levelling used', info.level_used);
    if (st.temporal_sigma > 0) fact('Frame averaging', num(st.temporal_sigma) + ' frames');
    if (finite(st.gap)) fact('Gaps bridged up to', num(st.gap) + ' px');
    if (m.stride > 1) fact('Display', 'every ' + m.stride + ' px along each edge');
    if (m.image_scale < 1) fact('Image shown at', Math.round(m.image_scale * 100) + '% size (edges are full resolution)');
    if (finite(info.seconds)) fact('Analysis took', num(info.seconds) + ' s');
  }

  function load(payload) {
    setPlaying(false);
    var before = D ? D.meta : null, keep = null;
    var next = payload.meta;
    // re-running the same movie: stay on the same frame, view and tab
    if (before && before.name === next.name && before.width === next.width && before.height === next.height && before.n_frames === next.n_frames) {
      keep = { frame: S.frame, view: { k: S.view.k, ox: S.view.ox, oy: S.view.oy, fit: S.view.fit }, tab: S.tab, units: S.units };
    }
    D = decode(payload);
    lutCache = [];
    var m = D.meta;
    document.title = m.name + ' · edge tracker';
    $('movie-name').textContent = m.name;
    $('movie-name').title = m.name;
    S.fileUnits = { px: m.pixel_size || null, lu: m.unit || 'nm', dt: m.frame_interval || null, tu: m.time_unit || 's' };
    S.units = { px: S.fileUnits.px, lu: S.fileUnits.lu, dt: S.fileUnits.dt, tu: S.fileUnits.tu };
    if (keep) S.units = keep.units;
    else {
      try {
        var saved = JSON.parse(localStorage.getItem(unitsKey()) || 'null');
        if (saved && saved.units && JSON.stringify(saved.file) === JSON.stringify(S.fileUnits)) {
          S.units = { px: saved.units.px > 0 ? saved.units.px : null, lu: String(saved.units.lu || 'nm'), dt: saved.units.dt > 0 ? saved.units.dt : null, tu: String(saved.units.tu || 's') };
        }
      } catch (e) { /* ignore */ }
    }
    S.frame = keep ? clamp(keep.frame, 0, D.T - 1) : 0;
    S.sel = 0; S.hover = 0; S.probe = null; S.profileHover = -1; S.vmaxUser = null;
    $('frame-slider').max = String(D.T - 1);
    $('frame-slider').value = String(S.frame);
    $('welcome').hidden = true; $('veil').hidden = true;
    $('save-note').textContent = ''; $('run-note').textContent = '';
    $('legend-ramp').style.background = 'linear-gradient(90deg,' + SPEED_LUT.join(',') + ')';
    syncControls();
    showSettings(m.settings || DEFAULTS, m.info ? m.info.sigma_used : 0);
    renderFacts();
    if (keep) { S.view = keep.view; }
    else S.view.fit = true;
    resizeStage();
    // open on something worth looking at: the most prominent edge
    var best = null, score = -1;
    D.tracks.forEach(function (t) { var sc = t.f.length * Math.sqrt(t.meanLen + 1); if (sc > score) { score = sc; best = t; } });
    S.sel = best && !keep ? best.id : 0;
    refreshUnits();
    setTab(keep ? keep.tab : 'edge');
  }

  // ------------------------------------------------------------------ live mode
  function friendly(msg) {
    return /failed to fetch|networkerror|load failed/i.test(String(msg))
      ? 'Lost contact with EdgeTrack. Is the terminal where you started it still open?'
      : String(msg);
  }
  function api(path, opts) {
    opts = opts || {};
    opts.headers = opts.headers || {};
    opts.headers['X-EdgeTrack-Token'] = APP.token;
    return fetch(path, opts).then(function (r) {
      return r.json().then(function (j) {
        if (!r.ok) throw new Error(j && j.error ? j.error : 'The request failed (' + r.status + ')');
        return j;
      });
    });
  }
  var polling = false;
  function setBusy(on) {
    ['run-go', 'save-go', 'btn-open', 'welcome-open', 'welcome-demo'].forEach(function (id) { $(id).disabled = !!on; });
  }
  function busy(title, frac, text) {
    $('welcome').hidden = true;
    $('veil').hidden = false;
    $('veil-card').className = 'veil-card' + (frac === null ? ' nobar' : '');
    $('veil-ok').hidden = true;
    $('veil-title').textContent = title;
    $('veil-bar').style.width = Math.round(clamp(frac || 0, 0, 1) * 100) + '%';
    $('veil-note').textContent = text || '';
  }
  function message(title, text) {
    polling = false;
    setBusy(false);
    busy(title, null, friendly(text));
    $('veil-ok').hidden = false;
    $('veil-ok').focus();
  }
  function dismiss() {
    $('veil').hidden = true;
    if (!D && APP) $('welcome').hidden = false;
  }
  function failed(msg) { message('That did not work', msg); }
  function poll() {
    if (polling) return;
    polling = true;
    setBusy(true);
    (function step() {
      api('/api/progress').then(function (p) {
        if (p.busy) { busy(p.stage || 'Working', p.fraction, 'This usually takes a few seconds.'); setTimeout(step, 300); return; }
        polling = false;
        setBusy(false);
        if (p.error) {
          // keep whatever result is still valid on screen behind the message
          if (p.has_result && !D) api('/api/result').then(function (payload) { load(payload); failed(p.error); }, function () { failed(p.error); });
          else failed(p.error);
          return;
        }
        if (!p.has_result) { dismiss(); return; }
        busy('Loading the result', 1, '');
        api('/api/result').then(function (payload) { load(payload); if (p.save_dir) $('save-dir').value = p.save_dir; }, function (e) { failed(e.message); });
      }, function (e) { failed(e.message); });
    })();
  }
  function start(path, body) {
    busy('Starting', 0, '');
    setBusy(true);
    api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) })
      .then(poll, function (e) { failed(e.message); });
  }
  var MOVIE_FILE = /\.(tiff?|npy|npz|mp4|avi|mov|mkv|gif|webm)$/i;
  function browse(dir) {
    var list = $('open-list');
    api('/api/ls?dir=' + encodeURIComponent(dir || '')).then(function (r) {
      $('open-path').value = r.dir;
      clear(list);
      if (r.parent) list.appendChild(entry('.. (up one folder)', 'is-dir', '', function () { browse(r.parent); }));
      r.entries.forEach(function (it) {
        list.appendChild(entry(it.name + (it.type === 'dir' ? '/' : ''), it.type === 'dir' ? 'is-dir' : 'is-movie', it.size || '',
          it.type === 'dir' ? function () { browse(it.path); } : function () { openMovie(it.path); }));
      });
      if (!r.entries.length) list.appendChild(el('div', 'hint pad', 'No movies or folders here.'));
      $('open-note').textContent = '';
    }, function (e) { $('open-note').textContent = friendly(e.message); });
  }
  function entry(name, cls, size, fn) {
    var b = el('button', cls);
    b.type = 'button';
    b.appendChild(el('b', null, name));
    b.appendChild(el('small', null, size));
    b.addEventListener('click', fn);
    return b;
  }
  function openMovie(path) { closeOpen(); start('/api/open', { path: path }); }
  function closeOpen() { $('open').hidden = true; }

  // ------------------------------------------------------------------ wiring
  function on(id, type, fn) { $(id).addEventListener(type, fn); }

  ['speed', 'identity', 'plain'].forEach(function (m) {
    on('color-' + m, 'change', function () { S.colorMode = m; $('legend-speed').hidden = m !== 'speed'; renderList(); requestDraw(); savePrefs(); });
  });
  [['show-arrows', 'arrows'], ['show-trail', 'trail'], ['show-labels', 'labels'], ['show-dim', 'dim']].forEach(function (p) {
    on(p[0], 'change', function () { S.show[p[1]] = $(p[0]).checked; requestDraw(); savePrefs(); });
  });
  on('image-look', 'change', function () { S.look = $('image-look').value; requestDraw(); savePrefs(); });
  on('line-weight', 'input', function () { S.lineW = Number($('line-weight').value) || 2; requestDraw(); savePrefs(); });
  on('color-range', 'change', function () {
    var v = Number($('color-range').value);
    S.vmaxUser = v > 0 ? v / units().V : null;
    refreshUnits();
  });
  on('color-range-auto', 'click', function () { S.vmaxUser = null; refreshUnits(); });
  function unitsChanged() {
    var px = Number($('unit-pixel').value), dt = Number($('unit-frame').value);
    S.units = { px: px > 0 ? px : null, lu: $('unit-length').value || 'nm', dt: dt > 0 ? dt : null, tu: $('unit-time').value || 's' };
    saveUnits();
    refreshUnits();
  }
  ['unit-pixel', 'unit-frame', 'unit-length', 'unit-time'].forEach(function (id) { on(id, 'change', unitsChanged); });
  on('unit-reset', 'click', function () { $('unit-pixel').value = ''; $('unit-frame').value = ''; unitsChanged(); });

  on('btn-play', 'click', function () { setPlaying(!S.playing); });
  on('btn-prev', 'click', function () { seek(S.frame - 1); });
  on('btn-next', 'click', function () { seek(S.frame + 1); });
  on('frame-slider', 'input', function () { seek(Number($('frame-slider').value)); });
  on('play-speed', 'change', function () { S.fps = Number($('play-speed').value) || 15; savePrefs(); });
  on('zoom-in', 'click', function () { zoomAt(1.5, cw / 2, ch / 2); });
  on('zoom-out', 'click', function () { zoomAt(1 / 1.5, cw / 2, ch / 2); });
  on('zoom-fit', 'click', fitView);

  ['edge', 'all', 'run'].forEach(function (t) { on('tab-' + t, 'click', function () { setTab(t); }); });
  on('edge-clear', 'click', function () { select(0); });
  [1, 3, 5, 9].forEach(function (n) { on('smooth-' + n, 'change', function () { S.smooth = n; renderTimeCharts(); savePrefs(); }); });
  on('speed-table-toggle', 'click', function () { S.speedTable = !S.speedTable; renderSpeedTable(); if (!S.speedTable) chartSpeed.draw(); });
  on('sort-edges', 'change', function () { S.sort = $('sort-edges').value; renderList(); });
  on('edge-csv', 'click', function () { var t = D && D.byId[S.sel]; if (t) download(baseName() + '_edge' + t.id + '.csv', edgeTable(t), 'export-note'); });
  on('edge-copy', 'click', function () { var t = D && D.byId[S.sel]; if (t) copy(edgeTable(t), 'export-note'); });
  on('all-csv', 'click', function () { if (D) download(baseName() + '_edges.csv', allTable(), 'all-note'); });
  on('all-copy', 'click', function () { if (D) copy(allTable(), 'all-note'); });
  on('copy-close', 'click', function () { $('copy-fallback').hidden = true; });

  var helpOpener = null;
  function closeHelp() { $('help').hidden = true; if (helpOpener && helpOpener.focus) helpOpener.focus(); }
  on('btn-help', 'click', function () { helpOpener = $('btn-help'); $('help').hidden = false; $('help-close').focus(); });
  on('help-close', 'click', closeHelp);
  on('help', 'click', function (ev) { if (ev.target === $('help')) closeHelp(); });
  on('veil-ok', 'click', dismiss);

  // stage pointer handling: hover, click to select / probe, drag to pan
  var ptr = { down: false, moved: false, x: 0, y: 0, ox: 0, oy: 0 };
  var swallowClick = false; // the click that closed a popover should do nothing else
  function narrow() { return (window.innerWidth || 1200) <= 900; }
  function local(ev) { var r = stage.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; }
  function endDrag() { ptr.down = false; stage.classList.remove('grabbing'); }
  stage.addEventListener('pointerdown', function (ev) {
    if (ev.target !== view || ev.button > 0) return;
    var p = local(ev);
    ptr = { down: true, moved: false, x: p[0], y: p[1], ox: S.view.ox, oy: S.view.oy };
    try { view.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
  });
  stage.addEventListener('pointermove', function (ev) {
    var p = local(ev), tip = $('stage-tip');
    if (ptr.down && ev.buttons === 0) endDrag(); // the button was released somewhere we did not see
    if (ptr.down) {
      if (!ptr.moved && Math.abs(p[0] - ptr.x) + Math.abs(p[1] - ptr.y) < 5) return;
      ptr.moved = true;
      stage.classList.add('grabbing');
      S.view.ox = ptr.ox + p[0] - ptr.x; S.view.oy = ptr.oy + p[1] - ptr.y; S.view.fit = false;
      tip.hidden = true;
      requestDraw();
      return;
    }
    if (ev.target !== view || !D) { tip.hidden = true; return; }
    var hit = hitTest(p[0], p[1], 12), id = hit ? hit.track : 0;
    stage.classList.toggle('pointing', !!hit);
    if (id !== S.hover) { S.hover = id; requestDraw(); }
    if (!hit) { tip.hidden = true; return; }
    var tr = D.byId[id], u = units(), v = D.frames[S.frame].v[hit.i];
    clear(tip);
    tip.appendChild(el('div', 'tip-head', 'Edge ' + id + ' · ' + (KIND[tr.kind] || 'edge')));
    var row = el('div', 'tip-row');
    row.appendChild(el('span', 'tip-val', finite(v) ? signed(v * u.V) + ' ' + u.vu : 'not measured'));
    row.appendChild(el('span', 'tip-name', 'at this point'));
    tip.appendChild(row);
    tip.appendChild(el('div', 'tip-name', id === S.sel ? 'Click to put a probe here' : 'Click to select'));
    tip.hidden = false;
    // beside the pointer, on whichever side has room, so it never covers the edge
    var tw = tip.offsetWidth || 190;
    tip.style.left = Math.max(4, p[0] + 16 + tw <= cw ? p[0] + 16 : p[0] - 16 - tw) + 'px';
    tip.style.top = clamp(p[1] - 58, 6, Math.max(6, ch - 80)) + 'px';
  });
  function release(ev) {
    if (!ptr.down) return;
    var was = ptr;
    endDrag();
    if (swallowClick) { swallowClick = false; return; }
    if (was.moved || !D) return;
    var p = local(ev), hit = hitTest(p[0], p[1], 12);
    if (!hit) { if (S.probe) clearProbe(); else if (S.sel) select(0); return; }
    if (hit.track === S.sel) setProbe(S.frame, hit.i);
    else { select(hit.track, false); setTab('edge'); }
  }
  stage.addEventListener('pointerup', release);
  stage.addEventListener('pointercancel', endDrag);
  stage.addEventListener('pointerleave', function () {
    $('stage-tip').hidden = true;
    if (S.hover) { S.hover = 0; requestDraw(); }
  });
  stage.addEventListener('wheel', function (ev) {
    if (!D) return;
    // on a stacked (narrow) page the wheel must keep scrolling the page
    if (narrow() && !ev.ctrlKey && !ev.metaKey) return;
    ev.preventDefault();
    var p = local(ev);
    zoomAt(Math.exp(-ev.deltaY * (ev.deltaMode === 1 ? 0.05 : 0.0018)), p[0], p[1]);
  }, { passive: false });

  var POPS = ['pop-display', 'pop-units'];
  function openPop() {
    for (var i = 0; i < POPS.length; i++) if ($(POPS[i]).hasAttribute('open')) return $(POPS[i]);
    return null;
  }
  document.addEventListener('keydown', function (ev) {
    var t = ev.target, tag = t && t.tagName ? t.tagName.toLowerCase() : '';
    var typing = tag === 'textarea' || (tag === 'input' && ['text', 'number', 'search'].indexOf(t.type) >= 0);
    if (ev.key === 'Escape') {
      if (!$('help').hidden) { closeHelp(); return; }
      if (!$('open').hidden) { closeOpen(); return; }
      if (!$('copy-fallback').hidden) { $('copy-fallback').hidden = true; return; }
      var pop = openPop();
      if (pop) { pop.removeAttribute('open'); return; }
      if (typing) { if (t.blur) t.blur(); return; }
      if (S.probe) clearProbe(); else if (S.sel) select(0);
      return;
    }
    if (ev.ctrlKey || ev.metaKey || ev.altKey || !D) return;
    if (!$('help').hidden || !$('open').hidden || !$('veil').hidden) return;
    // leave the keys alone whenever a form control or an open menu has the focus
    var isFrameSlider = t && t.id === 'frame-slider';
    if (typing || tag === 'select' || tag === 'summary' || (tag === 'input' && !isFrameSlider)) return;
    var inPop = openPop();
    if (inPop && inPop.contains(t)) return;
    if (ev.key === ' ' || ev.code === 'Space') {
      if (tag === 'button') return;
      ev.preventDefault(); setPlaying(!S.playing);
    } else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
      ev.preventDefault();
      seek(S.frame + (ev.key === 'ArrowLeft' ? -1 : 1) * (ev.shiftKey ? 10 : 1));
    } else if (ev.key === 'Home') { ev.preventDefault(); seek(0); }
    else if (ev.key === 'End') { ev.preventDefault(); seek(D.T - 1); }
  });
  document.addEventListener('pointerdown', function (ev) {
    POPS.forEach(function (id) {
      var d = $(id);
      if (d.hasAttribute('open') && !d.contains(ev.target)) {
        d.removeAttribute('open');
        if (stage.contains(ev.target)) swallowClick = true;
      }
    });
  });

  // analysis tab
  function settingTouched() { refreshOutputs(); if (APP && D) $('run-note').textContent = 'Changed. Press Run again to apply.'; }
  Object.keys(SETTING_IDS).forEach(function (k) { on(SETTING_IDS[k], 'input', settingTouched); });
  on('set-sigma-auto', 'change', settingTouched);
  on('run-defaults', 'click', function () { showSettings(DEFAULTS, D && D.meta.info ? D.meta.info.sigma_used : 0); settingTouched(); });
  on('run-form', 'submit', function (ev) {
    ev.preventDefault();
    if (APP) start('/api/analyze', { settings: readSettings() });
  });
  if (APP) {
    $('run-intro').textContent = 'Change a setting and run again. It takes a few seconds, and the result replaces the one on screen.';
    $('btn-open').hidden = false;
    $('save-card').hidden = false;
    var openOpener = null;
    var openDialog = function (ev) {
      openOpener = ev && ev.target ? ev.target : null;
      $('open').hidden = false;
      browse($('open-path').value || APP.start_dir || '');
      $('open-path').focus();
    };
    var go = function () {
      var path = $('open-path').value.trim();
      if (MOVIE_FILE.test(path)) openMovie(path); else browse(path);
    };
    on('btn-open', 'click', openDialog);
    on('welcome-open', 'click', openDialog);
    on('welcome-demo', 'click', function () { start('/api/demo'); });
    on('open-close', 'click', function () { closeOpen(); if (openOpener && openOpener.focus) openOpener.focus(); });
    on('open', 'click', function (ev) { if (ev.target === $('open')) closeOpen(); });
    on('open-go', 'click', go);
    on('open-path', 'keydown', function (ev) { if (ev.key === 'Enter') { ev.preventDefault(); go(); } });
    on('open-upload', 'click', function () { $('open-file').click(); });
    on('open-file', 'change', function () {
      var file = $('open-file').files && $('open-file').files[0];
      if (!file) return;
      closeOpen();
      busy('Uploading ' + file.name, null, 'Large movies take a while to send. Opening it by its path on the EdgeTrack computer is faster.');
      setBusy(true);
      fetch('/api/upload?name=' + encodeURIComponent(file.name), { method: 'POST', headers: { 'X-EdgeTrack-Token': APP.token }, body: file })
        .then(function (r) { return r.json().then(function (j) { if (!r.ok) throw new Error(j.error || 'Upload failed'); poll(); }); })
        .catch(function (e) { failed(e.message); });
      $('open-file').value = ''; // so the same file can be chosen again
    });
    on('save-go', 'click', function () {
      $('save-note').textContent = 'Saving…';
      api('/api/save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dir: $('save-dir').value, units: S.units }) })
        .then(function (r) { $('save-note').textContent = 'Saved ' + r.files.length + ' files to ' + r.dir; }, function (e) { $('save-note').textContent = friendly(e.message); });
    });
  } else {
    // a saved viewer only reports its settings
    Object.keys(SETTING_IDS).forEach(function (k) { $(SETTING_IDS[k]).disabled = true; });
    $('set-sigma-auto').disabled = true;
    $('run-actions').hidden = true;
    $('run-intro').textContent = 'These are the settings this file was analysed with. To try other settings, start the app with "python3 -m edgetrack app" and open the movie there.';
  }

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(resizeStage).observe(stage);
    // charts redraw whenever their own box changes size (breakpoint, zoom, tab shown)
    var chartWatch = new ResizeObserver(function () { charts.forEach(function (c) { c.draw(); }); });
    ['chart-speed-box', 'chart-size-box', 'chart-profile-box'].forEach(function (id) { chartWatch.observe($(id)); });
  }
  window.addEventListener('resize', function () { resizeStage(); charts.forEach(function (c) { c.draw(); }); });

  // ------------------------------------------------------------------ boot
  loadPrefs();
  var embedded = null;
  try { embedded = JSON.parse($('edgetrack-data').textContent || 'null'); } catch (e) { embedded = null; }
  resizeStage();
  if (embedded) load(embedded);
  else if (APP) {
    $('welcome').hidden = false;
    api('/api/progress').then(function (p) { if (p.busy || p.has_result || p.error) { $('welcome').hidden = true; poll(); } }, function () { /* stay on welcome */ });
  } else {
    busy('No data in this file', null, 'Create a viewer with: python3 -m edgetrack run your_movie.tif');
  }

  window.EdgeTrack = { load: load, state: S, select: select, setFrame: setFrame, setProbe: setProbe, data: function () { return D; }, num: num, signed: signed, ticks: ticks };
})();

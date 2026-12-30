/*
 * segment.js — FemurMask v1.1.0
 *
 * Выделение силуэта ЦЕЛОЙ бедренной кости взрослого человека на однородном
 * контрастном фоне (светлая кость на тёмном или тёмная на светлом).
 * Только классическая обработка изображений: модель фона по краю кадра,
 * цветовое расстояние, порог Оцу, морфология, связные компоненты, PCA.
 * Без ИИ/нейросетей, без зависимостей, без сети, без DOM.
 *
 * Экспорт: globalThis.FemurMask и module.exports (один и тот же объект).
 *
 *   FemurMask.extract(image, {threshold:null|0..255, flipX:false, flipY:false})
 *   FemurMask.analyzeMask(mask, width, height, {flipX, flipY, validate:true})
 *   FemurMask.rasterizePolygon(points | [polygons], width, height)
 *
 * Конвенции координат (подробно — README.md):
 *   пиксель (i, j) занимает квадрат [i, i+1) x [j, j+1); его центр (i+0.5, j+0.5);
 *   ось y фотографии направлена вниз.
 *   Каноническая система: ось кости вертикальна (PCA-ось силуэта),
 *   проксимальный конец (головка) сверху, головка направлена ВПРАВО (+X),
 *   как передняя проекция правой бедренной кости.
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (root) root.FemurMask = api;
  if (typeof module === 'object' && module && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const VERSION = '1.1.0';
  const BINS = 80;                          // число срезов профиля front
  const MAX_EDGE = 1600;                    // максимум длинной стороны входа
  const MIN_EDGE = 32;                      // минимум короткой стороны
  const ZONE = 0.2;                         // концевая зона (эпифиз), доля длины
  const SHAFT_FROM = 0.3, SHAFT_TO = 0.7;   // диафиз, доли длины
  const LIM = {
    minHeightPx: 100,     // абсолютный минимум длины кости, px
    minHeightFrac: 0.15,  // минимум длины относительно длинной стороны кадра
    elongMaxMin: 2.8,     // длина / полная ширина: меньше — «клякса»
    elongMaxMax: 12,
    elongShaftMin: 6,     // длина / ширина диафиза
    elongShaftMax: 30,    // больше — стержень/линейка
    endWide: 1.7,         // более широкий конец >= 1.7 ширины диафиза
    endNarrow: 1.3,       // более узкий конец >= 1.3 ширины диафиза
    fillMax: 0.8          // площадь / (длина * ширина): больше — прямоугольник
  };

  // ------------------------------------------------------------ утилиты

  function fail(msg) { throw new Error(msg); }

  function round3(v) { return Math.round(v * 1000) / 1000 + 0; }

  function isPixelArray(d) {
    const t = Object.prototype.toString.call(d);
    return t === '[object Uint8ClampedArray]' || t === '[object Uint8Array]';
  }

  function median(arr) {
    const a = Float64Array.from(arr);
    const m = a.length;
    if (!m) return 0;
    a.sort();
    return m % 2 ? a[(m - 1) >> 1] : 0.5 * (a[m / 2 - 1] + a[m / 2]);
  }

  function mad(arr, med) {
    const a = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) a[i] = Math.abs(arr[i] - med);
    return median(a);
  }

  function clampIndex(n, off) {
    const a = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const j = i + off;
      a[i] = j < 0 ? 0 : (j >= n ? n - 1 : j);
    }
    return a;
  }

  // ------------------------------------------------------------ проверки входа

  function checkImage(image) {
    if (!image || typeof image !== 'object') {
      fail('Нет изображения: ожидается объект {width, height, data}.');
    }
    const w = image.width, h = image.height, data = image.data;
    if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0) {
      fail('Некорректные размеры изображения: width и height должны быть целыми > 0.');
    }
    if (!isPixelArray(data)) fail('image.data должен быть Uint8ClampedArray в формате RGBA.');
    if (data.length !== w * h * 4) {
      fail('Длина image.data (' + data.length + ') не равна width*height*4 (' + (w * h * 4) + ').');
    }
    if (Math.max(w, h) > MAX_EDGE) {
      fail('Изображение слишком большое: ' + w + '×' + h + '; длинная сторона должна быть ≤ ' + MAX_EDGE + ' px.');
    }
    if (Math.min(w, h) < MIN_EDGE) {
      fail('Изображение слишком маленькое: ' + w + '×' + h + '; короткая сторона должна быть ≥ ' + MIN_EDGE + ' px.');
    }
  }

  function readOptions(o, allowValidate) {
    if (o === undefined || o === null) o = {};
    if (typeof o !== 'object') fail('Параметры должны быть объектом.');
    let t = o.threshold === undefined ? null : o.threshold;
    if (t !== null && !(typeof t === 'number' && isFinite(t) && t >= 0 && t <= 255)) {
      fail('threshold должен быть null (авто) или числом от 0 до 255.');
    }
    ['flipX', 'flipY'].forEach(function (k) {
      if (o[k] !== undefined && typeof o[k] !== 'boolean') fail(k + ' должен быть boolean.');
    });
    if (allowValidate && o.validate !== undefined && typeof o.validate !== 'boolean') {
      fail('validate должен быть boolean.');
    }
    return {
      threshold: t,
      flipX: o.flipX === true,
      flipY: o.flipY === true,
      validate: allowValidate ? o.validate !== false : true
    };
  }

  // ------------------------------------------------------------ предобработка

  /** Биномиальное сглаживание 5x5 (разделимое [1 4 6 4 1]/16) каналов R,G,B. */
  function blurRGB(data, w, h) {
    const n = w * h, tmp = new Float32Array(n);
    const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    const xa = clampIndex(w, -2), xb = clampIndex(w, -1), xc = clampIndex(w, 1), xd = clampIndex(w, 2);
    const ya = clampIndex(h, -2), yb = clampIndex(h, -1), yc = clampIndex(h, 1), yd = clampIndex(h, 2);
    for (let c = 0; c < 3; c++) {
      const o = out[c];
      for (let y = 0; y < h; y++) {
        const r = y * w;
        for (let x = 0; x < w; x++) {
          tmp[r + x] = (data[(r + xa[x]) * 4 + c] + data[(r + xd[x]) * 4 + c] +
            4 * (data[(r + xb[x]) * 4 + c] + data[(r + xc[x]) * 4 + c]) +
            6 * data[(r + x) * 4 + c]) * 0.0625;
        }
      }
      for (let y = 0; y < h; y++) {
        const r = y * w, ra = ya[y] * w, rb = yb[y] * w, rc = yc[y] * w, rd = yd[y] * w;
        for (let x = 0; x < w; x++) {
          o[r + x] = (tmp[ra + x] + tmp[rd + x] + 4 * (tmp[rb + x] + tmp[rc + x]) + 6 * tmp[r + x]) * 0.0625;
        }
      }
    }
    return out;
  }

  function solve3(M, b) {
    const det = function (m) {
      return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    };
    const d = det(M);
    if (!isFinite(d) || Math.abs(d) < 1e-12 * Math.pow(Math.abs(M[0][0]) + 1, 3)) return null;
    const res = [];
    for (let k = 0; k < 3; k++) {
      const Mk = M.map(function (row, i) { return row.map(function (v, j) { return j === k ? b[i] : v; }); });
      res.push(det(Mk) / d);
    }
    return res;
  }

  /** МНК-плоскость c = a + b*x + c*y по инлаерам для каждого канала. */
  function fitPlane(xs, ys, vals, inl) {
    let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
    const rhs = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let j = 0; j < xs.length; j++) {
      if (!inl[j]) continue;
      const x = xs[j], y = ys[j];
      n++; sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y;
      for (let c = 0; c < 3; c++) {
        const v = vals[c][j];
        rhs[c][0] += v; rhs[c][1] += v * x; rhs[c][2] += v * y;
      }
    }
    if (n < 12) return null;
    const M = [[n, sx, sy], [sx, sxx, sxy], [sy, sxy, syy]];
    const out = [];
    for (let c = 0; c < 3; c++) {
      const s = solve3(M, rhs[c]);
      if (!s) return null;
      out.push(s);
    }
    return out;
  }

  /**
   * Робастная модель фона по рамке кадра: плоскость (линейный градиент освещения)
   * по каждому каналу с итеративным отбрасыванием выбросов (линейка у края и т.п.).
   */
  function fitBackground(ch, w, h) {
    const ring = Math.max(2, Math.round(0.01 * Math.min(w, h)));
    const ringCount = w * h - Math.max(0, w - 2 * ring) * Math.max(0, h - 2 * ring);
    const step = Math.max(1, Math.floor(ringCount / 40000));
    const xs = [], ys = [], vals = [[], [], []];
    let k = 0;
    for (let y = 0; y < h; y++) {
      const inner = y >= ring && y < h - ring;
      for (let x = 0; x < w; x++) {
        if (inner && x === ring) { x = w - ring - 1; continue; }
        if ((k++ % step) !== 0) continue;
        const i = y * w + x;
        xs.push((x + 0.5) / w - 0.5);
        ys.push((y + 0.5) / h - 0.5);
        vals[0].push(ch[0][i]); vals[1].push(ch[1][i]); vals[2].push(ch[2][i]);
      }
    }
    const m = xs.length;
    let coef = [0, 1, 2].map(function (c) { return [median(vals[c]), 0, 0]; });
    const res = new Float64Array(m), inl = new Uint8Array(m);
    const residuals = function () {
      for (let j = 0; j < m; j++) {
        let s = 0;
        for (let c = 0; c < 3; c++) {
          const cf = coef[c];
          const d = vals[c][j] - (cf[0] + cf[1] * xs[j] + cf[2] * ys[j]);
          s += d * d;
        }
        res[j] = Math.sqrt(s / 3);
      }
    };
    for (let it = 0; it < 4; it++) {
      residuals();
      const med = median(res), sig = Math.max(0.5, 1.4826 * mad(res, med));
      const cut = med + 3.5 * sig + 2;
      for (let j = 0; j < m; j++) inl[j] = res[j] <= cut ? 1 : 0;
      const f = fitPlane(xs, ys, vals, inl);
      if (f) coef = f;
    }
    residuals();
    const med0 = median(res), cut0 = med0 + 3.5 * Math.max(0.5, 1.4826 * mad(res, med0)) + 2;
    const inRes = [];
    for (let j = 0; j < m; j++) if (res[j] <= cut0) inRes.push(res[j]);
    const med = median(inRes);
    return {
      coef: coef, ring: ring, med: med,
      sig: Math.max(0.5, 1.4826 * mad(inRes, med)),
      inlierFrac: inRes.length / m
    };
  }

  /** Цветовое расстояние до модели фона: sqrt((dR²+dG²+dB²)/3), шкала 0..255. */
  function distanceMap(ch, w, h, coef) {
    const D = new Float32Array(w * h);
    const R = ch[0], G = ch[1], B = ch[2];
    const cr = coef[0], cg = coef[1], cb = coef[2];
    for (let y = 0; y < h; y++) {
      const yn = (y + 0.5) / h - 0.5;
      const r0 = cr[0] + cr[2] * yn, g0 = cg[0] + cg[2] * yn, b0 = cb[0] + cb[2] * yn;
      for (let x = 0; x < w; x++) {
        const xn = (x + 0.5) / w - 0.5, i = y * w + x;
        const dr = R[i] - (r0 + cr[1] * xn), dg = G[i] - (g0 + cg[1] * xn), db = B[i] - (b0 + cb[1] * xn);
        D[i] = Math.sqrt((dr * dr + dg * dg + db * db) / 3);
      }
    }
    return D;
  }

  function histogram(D) {
    const H = new Float64Array(256);
    for (let i = 0; i < D.length; i++) {
      const v = D[i] | 0;
      H[v > 255 ? 255 : v]++;
    }
    return H;
  }

  function histPercentile(H, q) {
    let total = 0;
    for (let t = 0; t < 256; t++) total += H[t];
    let acc = 0;
    for (let t = 0; t < 256; t++) { acc += H[t]; if (acc >= q * total) return t; }
    return 255;
  }

  /** Порог Оцу; передний план: D > результат. */
  function otsu(H) {
    let total = 0, sum = 0;
    for (let t = 0; t < 256; t++) { total += H[t]; sum += t * H[t]; }
    let w0 = 0, s0 = 0, best = -1, bestT = 0;
    for (let t = 0; t < 255; t++) {
      w0 += H[t]; s0 += t * H[t];
      if (!w0) continue;
      const w1 = total - w0;
      if (!w1) break;
      const d = s0 / w0 - (sum - s0) / w1;
      const between = w0 * w1 * d * d;
      if (between > best) { best = between; bestT = t; }
    }
    return bestT + 1;
  }

  // ------------------------------------------------------------ морфология

  /** Бинарная дилатация/эрозия квадратом (2r+1)² за O(N) скользящими суммами. */
  function morph(src, w, h, r, erode) {
    const tmp = new Uint8Array(w * h), dst = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const o = y * w;
      let s = 0;
      for (let x = 0; x <= Math.min(r, w - 1); x++) s += src[o + x];
      for (let x = 0; x < w; x++) {
        const cnt = Math.min(w - 1, x + r) - Math.max(0, x - r) + 1;
        tmp[o + x] = erode ? (s === cnt ? 1 : 0) : (s > 0 ? 1 : 0);
        if (x + r + 1 < w) s += src[o + x + r + 1];
        if (x - r >= 0) s -= src[o + x - r];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = 0; y <= Math.min(r, h - 1); y++) s += tmp[y * w + x];
      for (let y = 0; y < h; y++) {
        const cnt = Math.min(h - 1, y + r) - Math.max(0, y - r) + 1;
        dst[y * w + x] = erode ? (s === cnt ? 1 : 0) : (s > 0 ? 1 : 0);
        if (y + r + 1 < h) s += tmp[(y + r + 1) * w + x];
        if (y - r >= 0) s -= tmp[(y - r) * w + x];
      }
    }
    return dst;
  }

  /** Связные компоненты (8-связность). */
  function label(B, w, h) {
    const n = w * h, lab = new Int32Array(n), stack = new Int32Array(n);
    const comps = [];
    let id = 0;
    for (let s = 0; s < n; s++) {
      if (!B[s] || lab[s]) continue;
      id++;
      let sp = 0, area = 0, minx = w, maxx = -1, miny = h, maxy = -1;
      stack[sp++] = s; lab[s] = id;
      while (sp) {
        const p = stack[--sp], x = p % w, y = (p - x) / w;
        area++;
        if (x < minx) minx = x; if (x > maxx) maxx = x;
        if (y < miny) miny = y; if (y > maxy) maxy = y;
        const y0 = y > 0 ? y - 1 : 0, y1 = y < h - 1 ? y + 1 : h - 1;
        const x0 = x > 0 ? x - 1 : 0, x1 = x < w - 1 ? x + 1 : w - 1;
        for (let yy = y0; yy <= y1; yy++) {
          for (let xx = x0; xx <= x1; xx++) {
            const q = yy * w + xx;
            if (B[q] && !lab[q]) { lab[q] = id; stack[sp++] = q; }
          }
        }
      }
      comps.push({
        id: id, area: area, minx: minx, maxx: maxx, miny: miny, maxy: maxy,
        touch: minx === 0 || miny === 0 || maxx === w - 1 || maxy === h - 1
      });
    }
    return { lab: lab, comps: comps };
  }

  /** Заливка дыр внутри маски (в пределах рамки bb, расширенной на 1 px). */
  function fillHoles(mask, w, h, bb) {
    const x0 = Math.max(0, bb.minx - 1), x1 = Math.min(w - 1, bb.maxx + 1);
    const y0 = Math.max(0, bb.miny - 1), y1 = Math.min(h - 1, bb.maxy + 1);
    const rw = x1 - x0 + 1, rh = y1 - y0 + 1;
    const out = new Uint8Array(rw * rh), stack = new Int32Array(rw * rh);
    let sp = 0;
    const seed = function (x, y) {
      const q = (y - y0) * rw + (x - x0);
      if (!out[q] && !mask[y * w + x]) { out[q] = 1; stack[sp++] = q; }
    };
    for (let x = x0; x <= x1; x++) { seed(x, y0); seed(x, y1); }
    for (let y = y0; y <= y1; y++) { seed(x0, y); seed(x1, y); }
    while (sp) {
      const q = stack[--sp], lx = q % rw, ly = (q - lx) / rw;
      if (lx > 0) seed(x0 + lx - 1, y0 + ly);
      if (lx < rw - 1) seed(x0 + lx + 1, y0 + ly);
      if (ly > 0) seed(x0 + lx, y0 + ly - 1);
      if (ly < rh - 1) seed(x0 + lx, y0 + ly + 1);
    }
    let filled = 0;
    for (let ly = 0; ly < rh; ly++) {
      for (let lx = 0; lx < rw; lx++) {
        const i = (y0 + ly) * w + x0 + lx;
        if (!mask[i] && !out[ly * rw + lx]) { mask[i] = 1; filled++; }
      }
    }
    return filled;
  }

  // ------------------------------------------------------------ геометрия силуэта

  function collectPoints(test, w, bb) {
    let n = 0;
    for (let y = bb.miny; y <= bb.maxy; y++) {
      for (let x = bb.minx; x <= bb.maxx; x++) if (test(y * w + x)) n++;
    }
    const xs = new Int32Array(n), ys = new Int32Array(n);
    let k = 0;
    for (let y = bb.miny; y <= bb.maxy; y++) {
      for (let x = bb.minx; x <= bb.maxx; x++) {
        if (test(y * w + x)) { xs[k] = x; ys[k] = y; k++; }
      }
    }
    return { xs: xs, ys: ys, n: n };
  }

  function bboxOf(mask, w, h) {
    let minx = w, maxx = -1, miny = h, maxy = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[y * w + x]) {
          if (x < minx) minx = x; if (x > maxx) maxx = x;
          if (y < miny) miny = y; if (y > maxy) maxy = y;
        }
      }
    }
    return { minx: minx, maxx: maxx, miny: miny, maxy: maxy };
  }

  /**
   * PCA по центрам пикселей. Главная ось e1 = собственный вектор ковариации
   * с наибольшим собственным числом; знак: e1y > 0 (или e1y = 0 и e1x > 0).
   */
  function pca(pts) {
    const n = pts.n, xs = pts.xs, ys = pts.ys;
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; }
    const mx = sx / n, my = sy / n;
    let sxx = 0, syy = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx, dy = ys[i] - my;
      sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    sxx /= n; syy /= n; sxy /= n;
    const halfDiff = 0.5 * (sxx - syy);
    const disc = Math.hypot(halfDiff, sxy);
    const halfTr = 0.5 * (sxx + syy);
    const l1 = halfTr + disc, l2 = Math.max(0, halfTr - disc);
    let ex, ey;
    if (disc === 0) { ex = 1; ey = 0; }
    else if (halfDiff >= 0) { ex = halfDiff + disc; ey = sxy; }
    else { ex = sxy; ey = disc - halfDiff; }
    const nn = Math.hypot(ex, ey);
    ex /= nn; ey /= nn;
    if (ey < 0 || (ey === 0 && ex < 0)) { ex = -ex; ey = -ey; }
    return { cx: mx + 0.5, cy: my + 0.5, ex: ex, ey: ey, l1: l1, l2: l2 };
  }

  /**
   * Профиль в системе A: X = A0*dx + A1*dy, Y = A2*dx + A3*dy, d = центр пикселя − центроид.
   * BINS равных срезов по Y на [Ymin−0.5, Ymax+0.5]; в срезе lo = min X − 0.5, hi = max X + 0.5.
   * Пустые срезы (возможны только при очень мелких объектах) — линейная интерполяция.
   */
  function profile(pts, g, A) {
    const n = pts.n, xs = pts.xs, ys = pts.ys;
    const X = new Float64Array(n), Y = new Float64Array(n);
    let ymin = Infinity, ymax = -Infinity, xmin = Infinity, xmax = -Infinity;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] + 0.5 - g.cx, dy = ys[i] + 0.5 - g.cy;
      const u = A[0] * dx + A[1] * dy, v = A[2] * dx + A[3] * dy;
      X[i] = u; Y[i] = v;
      if (v < ymin) ymin = v; if (v > ymax) ymax = v;
      if (u < xmin) xmin = u; if (u > xmax) xmax = u;
    }
    const len = ymax - ymin + 1, y0 = ymin - 0.5, bh = len / BINS;
    const lo = new Float64Array(BINS).fill(Infinity), hi = new Float64Array(BINS).fill(-Infinity);
    const cnt = new Int32Array(BINS);
    for (let i = 0; i < n; i++) {
      let k = Math.floor((Y[i] - y0) / bh);
      if (k < 0) k = 0; else if (k >= BINS) k = BINS - 1;
      cnt[k]++;
      if (X[i] < lo[k]) lo[k] = X[i];
      if (X[i] > hi[k]) hi[k] = X[i];
    }
    let empty = 0, first = -1, last = -1;
    for (let k = 0; k < BINS; k++) {
      if (cnt[k]) { lo[k] -= 0.5; hi[k] += 0.5; if (first < 0) first = k; last = k; } else empty++;
    }
    if (empty) {
      for (let k = 0; k < first; k++) { lo[k] = lo[first]; hi[k] = hi[first]; }
      for (let k = last + 1; k < BINS; k++) { lo[k] = lo[last]; hi[k] = hi[last]; }
      let prev = first;
      for (let k = first + 1; k <= last; k++) {
        if (!cnt[k]) continue;
        for (let j = prev + 1; j < k; j++) {
          const t = (j - prev) / (k - prev);
          lo[j] = lo[prev] + (lo[k] - lo[prev]) * t;
          hi[j] = hi[prev] + (hi[k] - hi[prev]) * t;
        }
        prev = k;
      }
    }
    return { X: X, Y: Y, n: n, lo: lo, hi: hi, cnt: cnt, y0: y0, len: len, bh: bh, xmin: xmin, xmax: xmax, empty: empty };
  }

  /** Линия диафиза: МНК середин срезов 30–70 % длины; ширина диафиза — медиана. */
  function shaftLine(prof) {
    const k0 = Math.floor(SHAFT_FROM * BINS), k1 = Math.ceil(SHAFT_TO * BINS);
    let sy = 0, sm = 0, syy = 0, sym = 0, c = 0;
    const wd = [];
    for (let k = k0; k < k1; k++) {
      const yc = prof.y0 + (k + 0.5) * prof.bh, mid = 0.5 * (prof.lo[k] + prof.hi[k]);
      sy += yc; sm += mid; syy += yc * yc; sym += yc * mid; c++;
      wd.push(prof.hi[k] - prof.lo[k]);
    }
    const vy = syy - sy * sy / c;
    const b = vy > 1e-9 ? (sym - sy * sm / c) / vy : 0;
    return { a: (sm - b * sy) / c, b: b, width: median(wd) };
  }

  /** Признаки формы, не зависящие от выбора концов и зеркала. */
  function features(prof) {
    const s = shaftLine(prof), zt = Math.round(ZONE * BINS);
    let endA = 0, endB = 0;
    for (let k = 0; k < zt; k++) {
      endA = Math.max(endA, prof.hi[k] - prof.lo[k]);
      endB = Math.max(endB, prof.hi[BINS - 1 - k] - prof.lo[BINS - 1 - k]);
    }
    const width = prof.xmax - prof.xmin + 1;
    return {
      len: prof.len, width: width, shaftW: s.width, endA: endA, endB: endB,
      elongMax: prof.len / width, elongShaft: prof.len / s.width,
      fill: prof.n / (prof.len * width)
    };
  }

  function isRulerLike(f) {
    return f.fill > LIM.fillMax && f.elongMax >= LIM.elongMaxMin && Math.max(f.endA, f.endB) < 1.35 * f.shaftW;
  }

  /** null, если форма правдоподобна для целой бедренной кости; иначе текст ошибки. */
  function femurProblem(f, longEdge) {
    const minLen = Math.max(LIM.minHeightPx, Math.round(LIM.minHeightFrac * (longEdge || 0)));
    const ratio = ' (длина/ширина ≈ ' + f.elongMax.toFixed(1) + ', длина/диафиз ≈ ' + f.elongShaft.toFixed(1) + ')';
    if (f.len < minLen) {
      return 'Объект слишком мал: длина ' + Math.round(f.len) + ' px, нужно ≥ ' + minLen + ' px.';
    }
    if (f.elongMax < LIM.elongMaxMin || f.elongShaft < LIM.elongShaftMin) {
      return 'Форма слишком округлая или короткая для бедренной кости' + ratio + '.';
    }
    if (f.elongMax > LIM.elongMaxMax || f.elongShaft > LIM.elongShaftMax) {
      return 'Объект слишком узкий и вытянутый' + ratio + ': похоже на линейку или стержень.';
    }
    if (f.fill > LIM.fillMax) {
      return 'Объект почти прямоугольный (заполнение ' + f.fill.toFixed(2) + '): похоже на линейку, а не на кость.';
    }
    const wide = Math.max(f.endA, f.endB) / f.shaftW, narrow = Math.min(f.endA, f.endB) / f.shaftW;
    if (wide < LIM.endWide || narrow < LIM.endNarrow) {
      return 'Концы объекта не расширены (эпифизы ' + wide.toFixed(2) + '/' + narrow.toFixed(2) +
        ' ширины диафиза): форма не похожа на бедренную кость.';
    }
    return null;
  }

  /**
   * Концевая зона: асимметрия относительно продолженной линии диафиза.
   * head > 0 — выступ (головка) в сторону +X; score — сила асимметрии.
   */
  function endZone(prof, s, top) {
    const zt = Math.round(ZONE * BINS);
    const kA = top ? 0 : BINS - zt, kB = top ? zt : BINS;
    let ep = -Infinity, en = -Infinity;
    for (let k = kA; k < kB; k++) {
      const m = s.a + s.b * (prof.y0 + (k + 0.5) * prof.bh);
      ep = Math.max(ep, prof.hi[k] - m);
      en = Math.max(en, m - prof.lo[k]);
    }
    const floor = 0.25 * s.width;
    ep = Math.max(ep, floor); en = Math.max(en, floor);
    const lim = ZONE * prof.len, X = prof.X, Y = prof.Y;
    let sum = 0, c = 0;
    for (let i = 0; i < prof.n; i++) {
      const t = Y[i] - prof.y0;
      if (top ? t < lim : t > prof.len - lim) { sum += X[i] - (s.a + s.b * Y[i]); c++; }
    }
    const off = c ? sum / (c * s.width) : 0;
    const lr = Math.log(ep / en);
    return { head: lr + off, score: Math.abs(lr) + Math.abs(off) };
  }

  /** Выбор проксимального конца (более асимметричный) и стороны головки. */
  function decide(prof) {
    const s = shaftLine(prof);
    const top = endZone(prof, s, true), bot = endZone(prof, s, false);
    const swap = bot.score > top.score;
    const head = swap ? -bot.head : top.head;   // поворот на 180° меняет знак X
    return { swap: swap, head: head, endsConf: Math.abs(top.score - bot.score), headConf: Math.abs(head) };
  }

  /** Общий анализ готовой маски: ориентация, профиль, ось. */
  function analyzeCore(mask, w, h, bb, opts, flags, longEdge) {
    if (bb.maxx < 0) fail('Маска пуста: нет пикселей объекта.');
    const pts = collectPoints(function (i) { return mask[i] === 1; }, w, bb);
    if (pts.n < 50) fail('Маска слишком мала для анализа (< 50 пикселей).');
    const g = pca(pts);
    let ex = g.ex, ey = g.ey;
    const prov = profile(pts, g, [ey, -ex, ex, ey]);
    const f = features(prov);
    if (opts.validate) {
      const why = femurProblem(f, longEdge);
      if (why) fail(why);
    }
    const d = decide(prov);
    if (d.swap) { ex = -ex; ey = -ey; }
    const autoReflected = d.head < 0;
    const sx = (autoReflected ? -1 : 1) * (opts.flipX ? -1 : 1);
    const sy = opts.flipY ? -1 : 1;
    const A = [sx * ey, -sx * ex, sy * ex, sy * ey];
    const prof = profile(pts, g, A);

    let gsum = 0;
    for (let k = 0; k < BINS; k++) gsum += prof.lo[k] + prof.hi[k];
    const gm = gsum / (2 * BINS);
    const front = [];
    let gap = false;
    for (let k = 0; k < BINS; k++) {
      front.push([round3(prof.lo[k] - gm), round3(prof.hi[k] - gm)]);
      if (k && (prof.lo[k] > prof.hi[k - 1] || prof.hi[k] < prof.lo[k - 1])) gap = true;
    }
    const yA = prof.y0, yB = prof.y0 + prof.len;
    const axis = [
      [round3(g.cx + A[2] * yA), round3(g.cy + A[3] * yA)],
      [round3(g.cx + A[2] * yB), round3(g.cy + A[3] * yB)]
    ];
    const det = A[0] * A[3] - A[1] * A[2];
    const R = det < 0 ? [-A[0], -A[1], A[2], A[3]] : A;
    const reflected = det < 0;

    if (d.endsConf < 0.25) flags.push('orientation_uncertain');
    if (d.headConf < 0.2) flags.push('head_side_uncertain');
    if (autoReflected) flags.push('auto_reflected');
    if (opts.flipX) flags.push('manual_flip_x');
    if (opts.flipY) flags.push('manual_flip_y');
    if (reflected) flags.push('reflected');
    if (prof.empty) flags.push('interpolated_bins');
    if (gap) flags.push('profile_gap');
    if (longEdge && prof.len < 0.35 * longEdge) flags.push('small_object');

    return {
      front: front,
      heightPx: round3(prof.len),
      axis: axis,
      area: pts.n,
      orientation: {
        rotationDeg: Math.round(Math.atan2(R[2], R[0]) * 18000 / Math.PI) / 100,
        reflected: reflected,
        autoReflected: autoReflected,
        flipX: opts.flipX,
        flipY: opts.flipY,
        center: [round3(g.cx), round3(g.cy)],
        matrix: [[A[0], A[1]], [A[2], A[3]]],
        frontOffsetX: round3(gm),
        binStartY: round3(prof.y0),
        binHeight: round3(prof.bh),
        confidence: { ends: round3(d.endsConf), headSide: round3(d.headConf) }
      },
      metrics: {
        shaftWidthPx: round3(f.shaftW),
        maxWidthPx: round3(f.width),
        lengthToWidth: round3(f.elongMax),
        lengthToShaft: round3(f.elongShaft),
        endToShaft: [round3(Math.max(f.endA, f.endB) / f.shaftW), round3(Math.min(f.endA, f.endB) / f.shaftW)],
        fill: round3(f.fill)
      }
    };
  }

  // ------------------------------------------------------------ публичный API

  /**
   * Выделение силуэта бедренной кости на фотографии.
   * @param {{width:number,height:number,data:Uint8ClampedArray}} image RGBA
   * @param {{threshold?:number|null, flipX?:boolean, flipY?:boolean}} [options]
   */
  function extract(image, options) {
    checkImage(image);
    const opts = readOptions(options, false);
    const w = image.width, h = image.height, n = w * h, longEdge = Math.max(w, h);
    const flags = [];

    const ch = blurRGB(image.data, w, h);
    const bg = fitBackground(ch, w, h);
    // On a neutral background a broad lighting gradient can be brighter than the bone.
    // In that case subtract the shared brightness component before thresholding.
    const mode = options?.mode ?? 'auto';
    if (!['auto','color','distance'].includes(mode)) fail('Неизвестный режим выделения.');
    const chroma = new Float32Array(n);
    let border = 0, neutral = 0, contrast = 0;
    const rim = new Float64Array(256);
    for (let i=0; i<n; i++) {
      const r=ch[0][i], g=ch[1][i], b=ch[2][i];
      const spread = Math.max(r,g,b) - Math.min(r,g,b);
      chroma[i] = spread;
      if (spread > 30) contrast++;
      if (i<w*bg.ring || i>=n-w*bg.ring || i%w<bg.ring || i%w>=w-bg.ring) {
        border++;
        rim[Math.floor((r+g+b)/3)]++;
        if (spread<11) neutral++;
      }
    }
    const byColor = mode==='color' || (mode==='auto' && neutral/border>0.96 &&
      contrast/n>0.03 && contrast/n<0.56 && histPercentile(rim, .9)-histPercentile(rim, .1)>35);
    if (byColor) flags.push('neutral_background');
    if (!byColor && (bg.inlierFrac < 0.5 || bg.sig > 25)) {
      fail('Фон по краям кадра неоднороден: нужен однородный контрастный фон вокруг всей кости.');
    }
    const D = byColor ? chroma : distanceMap(ch, w, h, bg.coef);
    const noiseFloor = byColor ? 11 : bg.med + 6 * bg.sig + 2;
    const H = histogram(D);

    let T;
    if (opts.threshold === null) {
      if (histPercentile(H, 0.999) < Math.max(noiseFloor, 12)) {
        fail('Объект не найден: изображение пустое или без контраста с фоном.');
      }
      const tO = otsu(H) * (byColor ? 0.55 : 1);
      T = Math.max(tO, noiseFloor);
      flags.push('auto_threshold');
      if (tO < noiseFloor) flags.push('threshold_raised_to_noise');
    } else {
      T = opts.threshold;
      flags.push('manual_threshold');
    }

    let B = new Uint8Array(n), fg = 0;
    for (let i = 0; i < n; i++) if (D[i] > T) { B[i] = 1; fg++; }
    if (!fg) fail('Объект не найден: нет пикселей, отличающихся от фона сильнее порога ' + T.toFixed(1) + '.');
    if (fg > 0.6 * n) {
      fail('Объект занимает ' + Math.round(100 * fg / n) + '% кадра: фон не определяется (кадр заполнен или порог слишком мал).');
    }
    let ringFg = 0, ringN = 0;
    for (let y = 0; y < h; y++) {
      const inner = y >= bg.ring && y < h - bg.ring;
      for (let x = 0; x < w; x++) {
        if (inner && x === bg.ring) { x = w - bg.ring - 1; continue; }
        ringN++; ringFg += B[y * w + x];
      }
    }
    if (ringFg > 0.5 * ringN) fail('Край кадра занят объектом: фон не определяется.');

    B = morph(morph(B, w, h, 1, true), w, h, 1, false);                  // открытие 3x3
    const rc = Math.max(1, Math.round(longEdge / 600));
    B = morph(morph(B, w, h, rc, false), w, h, rc, true);                // закрытие

    const L = label(B, w, h), lab = L.lab;
    const minArea = Math.max(150, Math.round(0.0005 * n));
    const bigAll = L.comps.filter(function (c) { return c.area >= minArea; });
    if (!bigAll.length) fail('Объект не найден: после удаления шума не осталось крупных областей.');
    const big = bigAll.sort(function (a, b) { return b.area - a.area; }).slice(0, 12);
    const ev = big.map(function (c) {
      const pts = collectPoints(function (i) { return lab[i] === c.id; }, w, c);
      const g = pca(pts);
      const f = features(profile(pts, g, [g.ey, -g.ex, g.ex, g.ey]));
      return { c: c, f: f, femur: femurProblem(f, longEdge) === null, ruler: isRulerLike(f) };
    });

    const cropped = 'Кость касается края изображения (обрезана или фон неоднороден): нужен полный снимок с полями вокруг кости.';
    const candidates = ev.filter(e => e.femur && !e.c.touch);
    const index = options?.index ?? 0;
    if (!Number.isInteger(index) || index<0 || (index && index>=candidates.length)) {
      fail('Выберите существующий объект.');
    }
    if (candidates.length>1) flags.push('multiple_candidates');
    const chosen = candidates[index];
    const nonRuler = ev.filter(function (e) { return !e.ruler; });
    if (!chosen) {
      if (!nonRuler.length) fail('Найден только прямоугольный объект (вероятно, линейка); бедренная кость не найдена.');
      const main = nonRuler[0];
      if (main.c.touch) fail(cropped);
      fail(femurProblem(main.f, longEdge) || 'Бедренная кость не найдена.');
    }
    if (nonRuler[0] !== chosen && nonRuler[0].c.touch && nonRuler[0].c.area > chosen.c.area) fail(cropped);

    const c = chosen.c, mask = new Uint8Array(n);
    for (let y = c.miny; y <= c.maxy; y++) {
      for (let x = c.minx; x <= c.maxx; x++) if (lab[y * w + x] === c.id) mask[y * w + x] = 1;
    }
    const filled = fillHoles(mask, w, h, c);

    // Диагностика сегментации
    if (ev.some(function (e) { return e !== chosen && e.ruler; })) flags.push('ruler_removed');
    if (ev.some(function (e) { return e !== chosen && !e.ruler; })) flags.push('extra_objects_removed');
    if (L.comps.length > bigAll.length) flags.push('specks_removed');
    if (filled) flags.push('holes_filled');
    const margin = 3 * bg.ring;
    if (c.minx < margin || c.miny < margin || c.maxx >= w - margin || c.maxy >= h - margin) flags.push('near_border');

    let objLum = 0, cnt = 0;
    const DH = new Float64Array(256);
    for (let y = c.miny; y <= c.maxy; y++) {
      for (let x = c.minx; x <= c.maxx; x++) {
        const i = y * w + x;
        if (!mask[i]) continue;
        objLum += 0.299 * ch[0][i] + 0.587 * ch[1][i] + 0.114 * ch[2][i];
        cnt++;
        const v = D[i] | 0; DH[v > 255 ? 255 : v]++;
      }
    }
    objLum /= cnt;
    const lumAt = function (xn, yn) {
      let s = 0;
      const wts = [0.299, 0.587, 0.114];
      for (let k = 0; k < 3; k++) s += wts[k] * (bg.coef[k][0] + bg.coef[k][1] * xn + bg.coef[k][2] * yn);
      return s;
    };
    const bgLum = lumAt(0, 0);
    flags.push(objLum >= bgLum ? 'light_on_dark' : 'dark_on_light');
    if (Math.abs(objLum - bgLum) < 15) flags.push('weak_luminance_contrast');
    const corners = [lumAt(-0.5, -0.5), lumAt(0.5, -0.5), lumAt(-0.5, 0.5), lumAt(0.5, 0.5)];
    if (Math.max.apply(null, corners) - Math.min.apply(null, corners) > 25) flags.push('uneven_lighting');
    if (bg.sig > 4) flags.push('noisy_background');
    const objContrast = histPercentile(DH, 0.5);
    if (objContrast < Math.max(25, 1.5 * T)) flags.push('low_contrast');

    const r = analyzeCore(mask, w, h, c, opts, flags, longEdge);
    return {
      mask: mask,
      candidates: candidates.map(e => [e.c.minx,e.c.miny,e.c.maxx+1,e.c.maxy+1]),
      selected: index,
      front: r.front,
      heightPx: r.heightPx,
      axis: r.axis,
      threshold: Math.round(T * 10) / 10,
      flags: flags,
      area: r.area,
      orientation: r.orientation,
      metrics: r.metrics
    };
  }

  /**
   * Тот же анализ (ориентация, front, ось) для готовой бинарной маски —
   * для приведения обучающих геометрий к точно той же конвенции.
   */
  function analyzeMask(mask, width, height, options) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      fail('Некорректные размеры маски: width и height должны быть целыми > 0.');
    }
    if (!mask || typeof mask.length !== 'number' || mask.length !== width * height) {
      fail('Длина маски должна быть равна width*height.');
    }
    const opts = readOptions(options, true);
    const n = width * height, m = new Uint8Array(n);
    for (let i = 0; i < n; i++) m[i] = mask[i] ? 1 : 0;
    const flags = ['mask_input'];
    const r = analyzeCore(m, width, height, bboxOf(m, width, height), opts, flags, 0);
    return {
      mask: m, front: r.front, heightPx: r.heightPx, axis: r.axis, threshold: null,
      flags: flags, area: r.area, orientation: r.orientation, metrics: r.metrics
    };
  }

  function toXY(p) {
    if (Array.isArray(p) && p.length >= 2) return p;
    if (p && typeof p === 'object' && 'x' in p && 'y' in p) return [p.x, p.y];
    return null;
  }

  /**
   * Растеризация многоугольника(ов): пиксель (i,j) = 1, если его центр (i+0.5, j+0.5)
   * внутри многоугольника по правилу чёт-нечет. Массив многоугольников объединяется (OR) —
   * удобно для проекций треугольников 3D-сетки.
   */
  function rasterizePolygon(polys, width, height) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      fail('Некорректные размеры растра.');
    }
    if (!Array.isArray(polys) || !polys.length) fail('Многоугольник должен быть непустым массивом точек [x, y].');
    const p0 = polys[0];
    const multi = Array.isArray(p0) && p0.length > 0 && typeof p0[0] === 'object' && p0[0] !== null;
    const list = multi ? polys : [polys];
    const out = new Uint8Array(width * height);
    list.forEach(function (poly) {
      if (!Array.isArray(poly) || poly.length < 3) fail('Многоугольник должен содержать ≥ 3 точек.');
      const m = poly.length, px = new Float64Array(m), py = new Float64Array(m);
      let ymin = Infinity, ymax = -Infinity;
      for (let i = 0; i < m; i++) {
        const q = toXY(poly[i]);
        if (!q || !isFinite(q[0]) || !isFinite(q[1])) fail('Некорректная точка многоугольника: ожидается [x, y].');
        px[i] = q[0]; py[i] = q[1];
        if (py[i] < ymin) ymin = py[i];
        if (py[i] > ymax) ymax = py[i];
      }
      const j0 = Math.max(0, Math.floor(ymin) - 1), j1 = Math.min(height - 1, Math.ceil(ymax));
      const xsInt = [];
      for (let row = j0; row <= j1; row++) {
        const yc = row + 0.5;
        xsInt.length = 0;
        for (let i = 0, j = m - 1; i < m; j = i++) {
          if ((py[i] > yc) !== (py[j] > yc)) xsInt.push(px[i] + (yc - py[i]) * (px[j] - px[i]) / (py[j] - py[i]));
        }
        xsInt.sort(function (a, b) { return a - b; });
        for (let k = 0; k + 1 < xsInt.length; k += 2) {
          const xa = xsInt[k], xb = xsInt[k + 1];
          const i0 = Math.max(0, Math.floor(xa) - 1), i1 = Math.min(width - 1, Math.ceil(xb));
          for (let col = i0; col <= i1; col++) {
            const c = col + 0.5;
            if (c >= xa && c < xb) out[row * width + col] = 1;
          }
        }
      }
    });
    return out;
  }

  return Object.freeze({
    version: VERSION,
    BINS: BINS,
    MAX_EDGE: MAX_EDGE,
    LIMITS: Object.freeze(Object.assign({}, LIM)),
    extract: extract,
    analyzeMask: analyzeMask,
    rasterizePolygon: rasterizePolygon
  });
});

'use strict';
/*
 * test-segment.js — исполняемые тесты FemurMask (только встроенные модули Node).
 * Запуск: node test-segment.js
 * Синтетические сцены: силуэт бедренной кости (объединение примитивов или многоугольник),
 * однородный фон, градиент освещения, виньетирование, шум, линейка.
 */
const assert = require('assert');
const FM = require('./segment.js');

// ------------------------------------------------------------ мини-раннер
const tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

// ------------------------------------------------------------ синтетика
function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { return (r() + r() + r() + r() - 2) * Math.sqrt(3); }

function inCircle(u, v, cx, cy, r) { return (u - cx) * (u - cx) + (v - cy) * (v - cy) <= r * r; }
function inCapsule(u, v, ax, ay, bx, by, r) {
  const dx = bx - ax, dy = by - ay;
  let t = ((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy);
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const px = ax + t * dx - u, py = ay + t * dy - v;
  return px * px + py * py <= r * r;
}
/** Модель правой бедренной кости, передняя проекция; длина ≈ 1; v вниз, головка при u > 0. */
const HEAD = [0.090, 0.055];
function femurInside(u, v) {
  if (v < -0.01 || v > 1.01 || u < -0.12 || u > 0.16) return false;
  if (inCircle(u, v, HEAD[0], HEAD[1], 0.050)) return true;                 // головка
  if (inCapsule(u, v, HEAD[0], HEAD[1], 0.0, 0.115, 0.032)) return true;    // шейка
  if (inCircle(u, v, -0.032, 0.075, 0.036)) return true;                    // большой вертел
  if (inCapsule(u, v, -0.032, 0.075, -0.008, 0.17, 0.032)) return true;
  if (inCircle(u, v, 0.035, 0.175, 0.018)) return true;                     // малый вертел
  if (v >= 0.08 && v <= 0.85 && Math.abs(u) <= 0.034) return true;          // диафиз
  if (v >= 0.70 && v <= 0.93 && Math.abs(u) <= 0.034 + 0.051 * Math.pow((v - 0.70) / 0.23, 1.6)) return true;
  if (inCircle(u, v, 0.043, 0.945, 0.047)) return true;                     // медиальный мыщелок
  if (inCircle(u, v, -0.040, 0.940, 0.045)) return true;                    // латеральный мыщелок
  return false;
}
/** Та же кость в виде многоугольника (для проверки конвенции обучающих геометрий). */
const FEMUR_POLY = [
  [0.09, 0.005], [0.125, 0.02], [0.14, 0.055], [0.125, 0.09], [0.09, 0.105], [0.06, 0.115],
  [0.035, 0.14], [0.05, 0.17], [0.035, 0.2], [0.034, 0.4], [0.034, 0.7], [0.05, 0.8],
  [0.075, 0.88], [0.09, 0.93], [0.085, 0.975], [0.05, 0.992], [0.02, 0.98], [0.0, 0.955],
  [-0.02, 0.978], [-0.05, 0.985], [-0.08, 0.965], [-0.085, 0.92], [-0.07, 0.86], [-0.045, 0.79],
  [-0.034, 0.7], [-0.034, 0.4], [-0.036, 0.2], [-0.05, 0.14], [-0.068, 0.08], [-0.06, 0.045],
  [-0.035, 0.04], [-0.01, 0.06], [0.02, 0.07], [0.05, 0.03]
];

/** Поза кости в кадре: поворот по часовой стрелке (экран), масштаб L px, зеркало. */
function pose(o) {
  const th = o.angle * Math.PI / 180, c = Math.cos(th), s = Math.sin(th);
  const L = o.L, sU = o.sU || 1, sV = o.sV || 1, m = o.mirror ? -1 : 1;
  return {
    inside: function (px, py) {
      const dx = px - o.cx, dy = py - o.cy;
      return femurInside(m * (dx * c + dy * s) / (L * sU), (-dx * s + dy * c) / (L * sV) + 0.5);
    },
    toImage: function (u, v) {
      const uu = m * u * L * sU, vv = (v - 0.5) * L * sV;
      return [o.cx + uu * c - vv * s, o.cy + uu * s + vv * c];
    }
  };
}
function pointInPoly(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if ((yi > y) !== (yj > y) && x < xi + (y - yi) * (xj - xi) / (yj - yi)) inside = !inside;
  }
  return inside;
}

const LIGHT_BG = [236, 234, 228], DARK_BONE = [140, 112, 80];
const DARK_BG = [28, 30, 36], LIGHT_BONE = [222, 210, 182];

function textured(col, fn) {
  return {
    color: function (px, py) {
      if (!fn(px, py)) return null;
      const k = 0.9 + 0.1 * Math.sin(px * 0.05) * Math.cos(py * 0.043);
      return [col[0] * k, col[1] * k, col[2] * k];
    }
  };
}
function ruler(cx, cy, len, wid, angle) {
  const t = angle * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
  return {
    color: function (px, py) {
      const dx = px - cx, dy = py - cy, a = dx * c + dy * s, b = -dx * s + dy * c;
      if (Math.abs(a) > len / 2 || Math.abs(b) > wid / 2) return null;
      if (b < -wid / 2 + wid * 0.35 && ((a + len / 2) % 10) < 1.5) return [25, 25, 25];
      return [235, 205, 40];
    }
  };
}
/** objects[0] формирует эталонную маску gt. */
function makeImage(o) {
  const w = o.w, h = o.h, data = new Uint8ClampedArray(w * h * 4), gt = new Uint8Array(w * h);
  const r = rng(o.seed || 7), bg = o.bg, noise = o.noise || 0, grad = o.gradient || 0, vig = o.vignette || 0;
  const objs = o.objects || [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, px = x + 0.5, py = y + 0.5;
      let col = null;
      for (let j = 0; j < objs.length; j++) {
        col = objs[j].color(px, py);
        if (col) { if (j === 0) gt[i] = 1; break; }
      }
      if (!col) {
        const nx = px / w - 0.5, ny = py / h - 0.5;
        const k = (1 + grad * (nx + 0.5 * ny)) * (1 - vig * 2 * (nx * nx + ny * ny));
        col = [bg[0] * k, bg[1] * k, bg[2] * k];
      }
      for (let c = 0; c < 3; c++) data[i * 4 + c] = col[c] + (noise ? noise * gauss(r) : 0);
      data[i * 4 + 3] = 255;
    }
  }
  return { image: { width: w, height: h, data: data }, gt: gt };
}
/** Сцена с синтетической костью. */
function scene(o) {
  const w = o.w || 1000, h = o.h || 700;
  const p = pose({
    L: o.L || 560, angle: o.angle || 0, mirror: !!o.mirror,
    cx: o.cx === undefined ? w / 2 : o.cx, cy: o.cy === undefined ? h / 2 : o.cy, sU: o.sU, sV: o.sV
  });
  const dark = o.dark === true;
  const objects = [textured(dark ? LIGHT_BONE : DARK_BONE, p.inside)].concat(o.extra || []);
  const res = makeImage({
    w: w, h: h, bg: dark ? DARK_BG : LIGHT_BG, objects: objects,
    noise: o.noise, gradient: o.gradient, vignette: o.vignette, seed: o.seed
  });
  res.pose = p;
  return res;
}

// ------------------------------------------------------------ проверки
function iou(a, b) {
  let inter = 0, uni = 0;
  for (let i = 0; i < a.length; i++) { if (a[i] && b[i]) inter++; if (a[i] || b[i]) uni++; }
  return uni ? inter / uni : 0;
}
function frontDiff(f1, f2) {
  let s = 0, mx = 0;
  for (let k = 0; k < 80; k++) {
    for (let j = 0; j < 2; j++) { const d = Math.abs(f1[k][j] - f2[k][j]); s += d; if (d > mx) mx = d; }
  }
  return { mean: s / 160, max: mx };
}
function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
function expectThrow(fn, re) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  assert.ok(err instanceof Error, 'ожидалась ошибка Error');
  assert.ok(/[А-Яа-яЁё]/.test(err.message), 'сообщение должно быть на русском: ' + err.message);
  if (re) assert.ok(re.test(err.message), 'сообщение «' + err.message + '» не соответствует ' + re);
  return err.message;
}
function checkResultShape(r, w, h) {
  assert.ok(r.mask instanceof Uint8Array && r.mask.length === w * h, 'mask: Uint8Array w*h');
  let sum = 0;
  for (let i = 0; i < r.mask.length; i++) { assert.ok(r.mask[i] === 0 || r.mask[i] === 1); sum += r.mask[i]; }
  assert.strictEqual(r.area, sum, 'area = сумма маски');
  assert.ok(Array.isArray(r.front) && r.front.length === 80, 'front: 80 пар');
  let g = 0;
  r.front.forEach(function (p, k) {
    assert.ok(Array.isArray(p) && p.length === 2 && isFinite(p[0]) && isFinite(p[1]), 'пара ' + k);
    assert.ok(p[1] - p[0] >= 1, 'ширина среза ' + k + ' >= 1 px');
    if (k) assert.ok(p[0] <= r.front[k - 1][1] && p[1] >= r.front[k - 1][0], 'непрерывность срезов ' + k);
    g += p[0] + p[1];
  });
  assert.ok(Math.abs(g / 160) < 0.01, 'front центрирован по общему среднему');
  assert.ok(Math.abs(dist(r.axis[0], r.axis[1]) - r.heightPx) < 0.01, '|axis| = heightPx');
  assert.ok(Array.isArray(r.flags) && r.flags.every(function (f) { return typeof f === 'string' && /^[a-z_]+$/.test(f); }));
  assert.ok(typeof r.threshold === 'number');
}
/** Головка в канонической системе справа: верхняя зона выступает вправо сильнее, чем влево. */
function headIsRight(front) {
  const mid = []; for (let k = 24; k < 56; k++) mid.push((front[k][0] + front[k][1]) / 2);
  const c = mid.reduce(function (a, b) { return a + b; }, 0) / mid.length;
  let right = 0, left = 0;
  for (let k = 0; k < 16; k++) { right = Math.max(right, front[k][1] - c); left = Math.max(left, c - front[k][0]); }
  return right > 1.3 * left;
}
/** Длина эталонной маски вдоль оси результата (проверка, что концы не потеряны). */
function gtExtentAlongAxis(gt, w, r) {
  const A = r.orientation.matrix, c = r.orientation.center;
  let ymin = Infinity, ymax = -Infinity;
  for (let i = 0; i < gt.length; i++) {
    if (!gt[i]) continue;
    const x = (i % w) + 0.5 - c[0], y = Math.floor(i / w) + 0.5 - c[1];
    const v = A[1][0] * x + A[1][1] * y;
    if (v < ymin) ymin = v; if (v > ymax) ymax = v;
  }
  return ymax - ymin + 1;
}

// ------------------------------------------------------------ тесты
let REF = null; // эталон: кость L=560, без поворота

test('экспорт: globalThis.FemurMask === module.exports', function () {
  assert.strictEqual(globalThis.FemurMask, FM);
  assert.strictEqual(typeof FM.extract, 'function');
  assert.strictEqual(typeof FM.analyzeMask, 'function');
  assert.strictEqual(typeof FM.rasterizePolygon, 'function');
  assert.strictEqual(FM.BINS, 80);
});

test('тёмная кость на светлом фоне, головка вправо по горизонтали', function () {
  const s = scene({ angle: 90, noise: 3 });
  const r = FM.extract(s.image);
  checkResultShape(r, 1000, 700);
  assert.ok(iou(r.mask, s.gt) > 0.97, 'IoU ' + iou(r.mask, s.gt));
  assert.ok(r.flags.includes('dark_on_light') && r.flags.includes('auto_threshold'), r.flags.join());
  assert.strictEqual(r.orientation.reflected, false);
  assert.ok(headIsRight(r.front), 'головка справа');
  const head = s.pose.toImage(HEAD[0], HEAD[1]);
  assert.ok(dist(r.axis[0], head) < dist(r.axis[1], head), 'axis[0] — проксимальный конец');
  const ref = FM.analyzeMask(s.gt, 1000, 700);
  assert.ok(Math.abs(r.heightPx - ref.heightPx) / ref.heightPx < 0.01, 'heightPx ' + r.heightPx + ' vs ' + ref.heightPx);
  assert.ok(frontDiff(r.front, ref.front).mean < 1.2, 'front vs эталон ' + JSON.stringify(frontDiff(r.front, ref.front)));
  REF = r;
});

test('светлая кость на тёмном, поворот 37°, зеркальная (левая), градиент, виньетка, шум', function () {
  const s = scene({ angle: 37, mirror: true, dark: true, noise: 7, gradient: 0.15, vignette: 0.1, seed: 11 });
  const r = FM.extract(s.image);
  checkResultShape(r, 1000, 700);
  assert.ok(iou(r.mask, s.gt) > 0.96, 'IoU ' + iou(r.mask, s.gt));
  assert.ok(r.flags.includes('light_on_dark'), r.flags.join());
  assert.ok(r.orientation.reflected && r.orientation.autoReflected && r.flags.includes('reflected'));
  assert.ok(headIsRight(r.front));
  const d = frontDiff(r.front, REF.front);
  assert.ok(d.mean < 2.0 && d.max < 8, 'инвариантность front: ' + JSON.stringify(d));
  assert.ok(Math.abs(r.heightPx - REF.heightPx) / REF.heightPx < 0.015);
});

test('головка внизу (поворот 200°): ось от головки к мыщелкам', function () {
  const s = scene({ angle: 200, noise: 5, seed: 5 });
  const r = FM.extract(s.image);
  const head = s.pose.toImage(HEAD[0], HEAD[1]);
  assert.ok(dist(r.axis[0], head) < dist(r.axis[1], head));
  assert.strictEqual(r.orientation.reflected, false);
  assert.ok(frontDiff(r.front, REF.front).mean < 2.0);
});

test('концы не обрезаны: heightPx совпадает с длиной эталона вдоль оси', function () {
  const s = scene({ angle: -63, dark: true, noise: 4, seed: 3 });
  const r = FM.extract(s.image);
  const ext = gtExtentAlongAxis(s.gt, 1000, r);
  assert.ok(Math.abs(r.heightPx - ext) <= Math.max(3, 0.006 * ext), r.heightPx + ' vs ' + ext);
  assert.ok(r.front[0][1] - r.front[0][0] >= 1 && r.front[79][1] - r.front[79][0] >= 1);
});

test('линейка рядом (тёмный фон): кость выбрана, линейка отброшена', function () {
  const s = scene({ angle: 80, dark: true, noise: 4, cy: 300, extra: [ruler(500, 620, 700, 50, 0)] });
  const r = FM.extract(s.image);
  assert.ok(iou(r.mask, s.gt) > 0.96, 'IoU ' + iou(r.mask, s.gt));
  assert.ok(r.flags.includes('ruler_removed'), r.flags.join());
});

test('линейка больше кости по площади и касается края — всё равно выбрана кость', function () {
  const s = scene({ w: 1200, h: 800, angle: 95, L: 520, noise: 3, cy: 330,
    extra: [ruler(600, 765, 1150, 70, 0)] });
  const r = FM.extract(s.image);
  assert.ok(iou(r.mask, s.gt) > 0.96, 'IoU ' + iou(r.mask, s.gt));
  assert.ok(r.flags.includes('ruler_removed'));
});

test('пустое изображение (однородное + шум) → ошибка', function () {
  const blank = makeImage({ w: 800, h: 600, bg: [120, 120, 120], noise: 6 });
  expectThrow(function () { FM.extract(blank.image); }, /не найден|пуст/);
  const black = makeImage({ w: 800, h: 600, bg: [0, 0, 0] });
  expectThrow(function () { FM.extract(black.image); }, /не найден|пуст/);
});

test('заполненный кадр / текстура вместо фона → ошибка', function () {
  const w = 600, h = 400, data = new Uint8ClampedArray(w * h * 4), r = rng(9);
  for (let i = 0; i < data.length; i++) data[i] = (i & 3) === 3 ? 255 : r() * 256;
  expectThrow(function () { FM.extract({ width: w, height: h, data: data }); }, /неоднород|фон/);
  const big = makeImage({ w: 800, h: 600, bg: LIGHT_BG, objects: [textured(DARK_BONE, function (x, y) {
    return Math.pow((x - 400) / 395, 2) + Math.pow((y - 300) / 295, 2) <= 1; })] });
  expectThrow(function () { FM.extract(big.image); }, /кадра|фон/);
});

test('обрезанная кость (касается края) → ошибка', function () {
  const s = scene({ angle: 90, cx: 220, noise: 3 });
  expectThrow(function () { FM.extract(s.image); }, /кра/);
  const s2 = scene({ angle: 0, L: 760, cy: 330, extra: [ruler(850, 350, 400, 40, 90)] });
  expectThrow(function () { FM.extract(s2.image); }, /кра/);
});

test('клякса, сплющенная/растянутая кость, только линейка → ошибки', function () {
  const blob = makeImage({ w: 800, h: 600, bg: LIGHT_BG, objects: [textured(DARK_BONE, function (x, y) {
    return Math.pow((x - 400) / 150, 2) + Math.pow((y - 300) / 100, 2) <= 1; })] });
  expectThrow(function () { FM.extract(blob.image); }, /округл|коротк/);
  const squashed = scene({ angle: 0, sV: 0.35, L: 560 });
  expectThrow(function () { FM.extract(squashed.image); }, /округл|коротк/);
  const stretched = scene({ w: 1500, h: 400, angle: 90, L: 520, sV: 2.6, sU: 0.9 });
  expectThrow(function () { FM.extract(stretched.image); }, /вытянут|узк/);
  const rulerOnly = makeImage({ w: 1000, h: 600, bg: DARK_BG, objects: [ruler(500, 300, 800, 60, 20)] });
  expectThrow(function () { FM.extract(rulerOnly.image); }, /линейк/);
});

test('ручные исправления flipX / flipY', function () {
  const s = scene({ angle: 120, noise: 3, seed: 21 });
  const r0 = FM.extract(s.image);
  const rx = FM.extract(s.image, { flipX: true });
  const ry = FM.extract(s.image, { flipY: true });
  for (let k = 0; k < 80; k++) {
    assert.ok(Math.abs(rx.front[k][0] + r0.front[k][1]) < 0.003 && Math.abs(rx.front[k][1] + r0.front[k][0]) < 0.003);
  }
  assert.strictEqual(rx.orientation.reflected, !r0.orientation.reflected);
  assert.ok(rx.flags.includes('manual_flip_x') && !headIsRight(rx.front));
  const rev = r0.front.slice().reverse();
  const d = frontDiff(ry.front, rev);
  assert.ok(d.mean < 0.3 && d.max < 3, 'flipY разворачивает front: ' + JSON.stringify(d));
  assert.ok(dist(ry.axis[0], r0.axis[1]) < 0.01 && dist(ry.axis[1], r0.axis[0]) < 0.01, 'flipY меняет концы оси');
  assert.strictEqual(ry.orientation.reflected, !r0.orientation.reflected);
  const rxy = FM.extract(s.image, { flipX: true, flipY: true });
  assert.strictEqual(rxy.orientation.reflected, r0.orientation.reflected, 'flipX+flipY = поворот 180°');
  assert.strictEqual(r0.area, rx.area);
});

test('ручной порог и проверка параметров', function () {
  const s = scene({ angle: 30, noise: 3 });
  const r = FM.extract(s.image, { threshold: 40 });
  assert.strictEqual(r.threshold, 40);
  assert.ok(r.flags.includes('manual_threshold'));
  assert.ok(iou(r.mask, s.gt) > 0.96);
  expectThrow(function () { FM.extract(s.image, { threshold: 300 }); }, /threshold/);
  expectThrow(function () { FM.extract(s.image, { threshold: 'abc' }); }, /threshold/);
  expectThrow(function () { FM.extract(s.image, { flipX: 'yes' }); }, /flipX/);
  expectThrow(function () { FM.extract(s.image, { threshold: 254 }); }, /не найден|порог/);
});

test('некорректный вход → понятные ошибки', function () {
  expectThrow(function () { FM.extract(null); }, /изображени/);
  expectThrow(function () { FM.extract({ width: 10.5, height: 10, data: new Uint8ClampedArray(4) }); }, /размер/);
  expectThrow(function () { FM.extract({ width: 100, height: 100, data: new Uint8ClampedArray(10) }); }, /Длина/);
  expectThrow(function () { FM.extract({ width: 100, height: 100, data: new Array(40000) }); }, /Uint8ClampedArray/);
  expectThrow(function () { FM.extract({ width: 1700, height: 40, data: new Uint8ClampedArray(1700 * 40 * 4) }); }, /большое/);
  expectThrow(function () { FM.extract({ width: 20, height: 20, data: new Uint8ClampedArray(1600) }); }, /маленькое/);
  expectThrow(function () { FM.analyzeMask(new Uint8Array(10), 5, 5); }, /Длина маски/);
  expectThrow(function () { FM.analyzeMask(new Uint8Array(100), 10, 10); }, /пуст/);
});

test('конвенция обучающих геометрий: многоугольник → rasterizePolygon → analyzeMask = extract', function () {
  const w = 1000, h = 900;
  const p = pose({ L: 700, angle: 63, mirror: false, cx: 500, cy: 450 });
  const polyImg = FEMUR_POLY.map(function (q) { return p.toImage(q[0], q[1]); });
  const s = makeImage({ w: w, h: h, bg: DARK_BG, noise: 4, objects: [textured(LIGHT_BONE, function (x, y) {
    return pointInPoly(polyImg, x, y); })] });
  const ras = FM.rasterizePolygon(polyImg, w, h);
  for (let i = 0; i < ras.length; i++) assert.strictEqual(ras[i], s.gt[i], 'растр совпадает с правилом центра пикселя');
  const a = FM.analyzeMask(ras, w, h);
  const b = FM.extract(s.image);
  const d = frontDiff(a.front, b.front);
  assert.ok(d.mean < 1.0, 'extract vs analyzeMask: ' + JSON.stringify(d));
  assert.ok(Math.abs(a.heightPx - b.heightPx) < 3);
  // Та же геометрия в другой позе и в зеркале — тот же канонический профиль.
  const p2 = pose({ L: 700, angle: -150, mirror: true, cx: 450, cy: 470 });
  const a2 = FM.analyzeMask(FM.rasterizePolygon(FEMUR_POLY.map(function (q) { return p2.toImage(q[0], q[1]); }), w, h), w, h);
  assert.ok(frontDiff(a.front, a2.front).mean < 1.0 && a2.orientation.reflected);
  // Список многоугольников (например, проекции треугольников 3D-сетки) объединяется по OR;
  // точки можно задавать и как {x, y}.
  const tA = [[100.2, 100.7], [300.1, 140.3], [150.9, 260.4]];
  const tB = [{ x: 200.5, y: 120.5 }, { x: 420.25, y: 300.75 }, { x: 180, y: 330.1 }];
  const ra = FM.rasterizePolygon(tA, w, h), rb = FM.rasterizePolygon(tB, w, h);
  const rab = FM.rasterizePolygon([tA, tB], w, h);
  let any = 0;
  for (let i = 0; i < rab.length; i++) { assert.strictEqual(rab[i], ra[i] | rb[i]); any += rab[i]; }
  assert.ok(any > 1000);
});

test('PCA-ось vs ось диафиза (информативно) и детерминизм', function () {
  const s = scene({ angle: 0, noise: 2 });
  const r1 = FM.extract(s.image), r2 = FM.extract(s.image);
  assert.deepStrictEqual(r1.front, r2.front);
  assert.deepStrictEqual(r1.axis, r2.axis);
  // Диафиз модели строго вертикален; rotationDeg = отклонение PCA-оси силуэта от оси диафиза.
  assert.ok(Math.abs(r1.orientation.rotationDeg) < 10);
  console.log('    PCA-ось силуэта отклонена от оси диафиза на ' + r1.orientation.rotationDeg.toFixed(2) + '°');
});

test('производительность: 1600×1200', function () {
  const s = scene({ w: 1600, h: 1200, L: 1100, angle: 15, dark: true, noise: 5, extra: [ruler(1400, 600, 900, 60, 90)] });
  const t0 = Date.now();
  const r = FM.extract(s.image);
  const dt = Date.now() - t0;
  console.log('    время extract 1600×1200: ' + dt + ' мс, флаги: ' + r.flags.join(', '));
  assert.ok(iou(r.mask, s.gt) > 0.97);
  assert.ok(dt < 5000);
});

// ------------------------------------------------------------ запуск
(function run() {
  let failed = 0;
  const t0 = Date.now();
  tests.forEach(function (t) {
    try { t.fn(); console.log('✓ ' + t.name); } catch (e) {
      failed++;
      console.log('✗ ' + t.name + '\n    ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join('\n    ') : e));
    }
  });
  console.log('\n' + (tests.length - failed) + '/' + tests.length + ' тестов пройдено за ' + (Date.now() - t0) + ' мс');
  if (failed) process.exitCode = 1;
})();

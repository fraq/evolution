(() => {
  'use strict';

  const byId = (id) => document.getElementById(id);
  const number = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const mm = (value) => Number.isFinite(value) ? `${number.format(value)} мм` : '—';
  const NS = 'http://www.w3.org/2000/svg';
  const palette = { front: '#356d68', truth: '#24434a', prediction: '#0b8d7b', baseline: '#ac5536' };
  const plotSize = { width: 244, height: 400, inset: 20, baseline: 366 };
  const viewSize = { width: 280, height: 410 };
  const initialView = { yaw: 0.55, pitch: -0.10 };
  const profiles = ['front', 'truth', 'pred', 'base'];
  const casePicker = byId('case');
  const canvas = byId('mesh');
  const context = canvas.getContext('2d');
  let activeCase;
  let mesh;
  let yaw = initialView.yaw;
  let pitch = initialView.pitch;
  let drag;
  let pendingFrame = false;

  function validCase(sample) {
    return sample && sample.id != null && Number.isFinite(sample.length) && sample.length > 0 &&
      profiles.every((key) => Array.isArray(sample[key]) && sample[key].length === 80 &&
        sample[key].every((row) => Array.isArray(row) && row.length === 2 && row.every(Number.isFinite)));
  }

  function svg(parent, name, attributes, text) {
    const node = document.createElementNS(NS, name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  function outline(sample) {
    const rows = profiles.flatMap((name) => sample[name]).flat();
    const left = Math.min(...rows);
    const right = Math.max(...rows);
    const range = Math.max(right - left, 1);
    const scale = Math.min((plotSize.baseline - plotSize.inset) / sample.length, 164 / range);
    const x = (value) => 132 + (value - (left + right) / 2) * scale;
    const y = (fraction) => plotSize.inset + fraction * sample.length * scale;
    return { x, y, left, right };
  }

  function paintGrid(plot, geometry, length) {
    const { x, y, left, right } = geometry;
    const axisStart = 39;
    const axisEnd = 218;
    const base = y(1) + 10;
    svg(plot, 'path', { d: `M${axisStart} ${y(0)}V${base}H${axisEnd}`, class: 'axis', fill: 'none' });
    const step = length >= 250 ? 100 : length >= 100 ? 50 : 20;
    for (let distance = 0; distance <= length; distance += step) {
      const level = y(distance / length);
      svg(plot, 'line', { x1: axisStart, y1: level, x2: axisEnd, y2: level, class: 'gridline' });
      svg(plot, 'text', { x: 32, y: level + 3, 'text-anchor': 'end' }, distance);
    }
    const widthStep = right - left > 95 ? 40 : right - left > 45 ? 20 : 10;
    for (let value = Math.ceil(left / widthStep) * widthStep; value <= right; value += widthStep) {
      const abscissa = x(value);
      svg(plot, 'line', { x1: abscissa, y1: y(0), x2: abscissa, y2: base, class: 'gridline' });
      svg(plot, 'text', { x: abscissa, y: base + 14, 'text-anchor': 'middle' }, value);
    }
    svg(plot, 'text', { x: axisEnd, y: base + 14, 'text-anchor': 'end' }, 'мм');
  }

  function contour(plot, profile, geometry, style) {
    const { x, y } = geometry;
    const edge = (row, index, side) => `${x(row[side]).toFixed(2)},${y((index + 0.5) / profile.length).toFixed(2)}`;
    const first = profile.map((row, i) => edge(row, i, 0));
    const second = profile.map((row, i) => edge(row, i, 1)).reverse();
    svg(plot, 'path', { d: `M${first.concat(second).join('L')}Z`, class: 'outline', ...style });
  }

  function paintPlots() {
    const sample = activeCase;
    const metrics = outline(sample);
    const front = byId('front-plot');
    const side = byId('side-plot');
    front.replaceChildren();
    side.replaceChildren();
    paintGrid(front, metrics, sample.length);
    paintGrid(side, metrics, sample.length);
    contour(front, sample.front, metrics, { fill: '#356d681e', stroke: palette.front, 'stroke-width': 1.65 });
    contour(side, sample.truth, metrics, { fill: '#24434a17', stroke: palette.truth, 'stroke-width': 2.45 });
    if (byId('base-visible').checked) {
      contour(side, sample.base, metrics, { fill: 'none', stroke: palette.baseline, 'stroke-width': 1.65, 'stroke-dasharray': '4 3' });
    }
    if (byId('pred-visible').checked) {
      contour(side, sample.pred, metrics, { fill: 'none', stroke: palette.prediction, 'stroke-width': 1.65 });
    }
  }

  function updateError(name) {
    const error = [0, 0];
    activeCase.truth.forEach((row, i) => {
      error[0] += Math.abs(row[0] - activeCase[name][i][0]);
      error[1] += Math.abs(row[1] - activeCase[name][i][1]);
    });
    const [left, right] = error.map((total) => total / activeCase.truth.length);
    byId(`mae-${name}`).textContent = number.format((left + right) / 2);
    byId(`mae-${name}-left`).textContent = number.format(left);
    byId(`mae-${name}-right`).textContent = number.format(right);
  }

  function makeMesh(sample) {
    const sides = 32;
    const xCenter = (Math.min(...sample.front.flat()) + Math.max(...sample.front.flat())) / 2;
    const zCenter = (Math.min(...sample.pred.flat()) + Math.max(...sample.pred.flat())) / 2;
    const vertices = sample.front.map((row, i) => {
      const [left, right] = row;
      const [back, front] = sample.pred[i];
      const cx = (left + right) / 2 - xCenter;
      const cz = (back + front) / 2 - zCenter;
      const rx = Math.abs(right - left) / 2;
      const rz = Math.abs(front - back) / 2;
      const y = ((i + 0.5) / sample.front.length - 0.5) * sample.length;
      return Array.from({ length: sides }, (_, j) => {
        const angle = j * Math.PI * 2 / sides;
        return [cx + rx * Math.cos(angle), y, cz + rz * Math.sin(angle)];
      });
    }).flat();
    const faces = [];
    for (let i = 1; i < sample.front.length; i++) {
      for (let j = 0; j < sides; j++) {
        const next = (j + 1) % sides;
        faces.push([(i - 1) * sides + j, i * sides + j, i * sides + next, (i - 1) * sides + next]);
      }
    }
    faces.push(Array.from({ length: sides }, (_, j) => j));
    faces.push(Array.from({ length: sides }, (_, j) => vertices.length - 1 - j));
    const radius = Math.max(...vertices.map((vertex) => Math.hypot(...vertex)));
    return { vertices, faces, scale: (viewSize.height - 68) / (radius * 2) };
  }

  function drawMesh() {
    pendingFrame = false;
    if (!mesh || !context) return;
    const { width, height } = viewSize;
    context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    context.clearRect(0, 0, width, height);
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    const points = mesh.vertices.map(([x, y, z]) => {
      const depth = z * cosYaw - x * sinYaw;
      return [x * cosYaw + z * sinYaw, y * cosPitch - depth * sinPitch, y * sinPitch + depth * cosPitch];
    });
    const visible = [];
    mesh.faces.forEach((face) => {
      const corners = face.map((index) => points[index]);
      const first = corners[0];
      const second = corners[1];
      const last = corners[corners.length - 1];
      const [ux, uy, uz] = second.map((value, i) => value - first[i]);
      const [vx, vy, vz] = last.map((value, i) => value - first[i]);
      const normal = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      if (normal[2] <= 0) return;
      const lit = Math.max(0, (normal[0] * -0.52 - normal[1] * 0.39 + normal[2] * 0.76) / Math.hypot(...normal));
      const depth = corners.reduce((sum, point) => sum + point[2], 0) / corners.length;
      visible.push({ corners, lit, depth });
    });
    visible.sort((a, b) => a.depth - b.depth);
    context.lineWidth = 0.65;
    context.lineJoin = 'round';
    visible.forEach(({ corners, lit }) => {
      const color = `rgb(${95 + 154 * lit}, ${110 + 128 * lit}, ${96 + 112 * lit})`;
      context.beginPath();
      corners.forEach(([x, y], i) => {
        const screenX = width / 2 + x * mesh.scale;
        const screenY = height / 2 + y * mesh.scale;
        if (i === 0) context.moveTo(screenX, screenY);
        else context.lineTo(screenX, screenY);
      });
      context.closePath();
      context.fillStyle = color;
      context.strokeStyle = color;
      context.fill();
      context.stroke();
    });
  }

  function scheduleMesh() {
    if (pendingFrame) return;
    pendingFrame = true;
    requestAnimationFrame(drawMesh);
  }

  function rotate(dx, dy) {
    yaw += dx;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + dy));
    scheduleMesh();
  }

  const cases = typeof experiment === 'object' && Array.isArray(experiment?.cases) ? experiment.cases.filter(validCase) : [];
  if (!cases.length) {
    byId('status').hidden = false;
    byId('status').textContent = 'Данные эксперимента пока недоступны.';
    return;
  }

  cases.forEach((sample, i) => casePicker.append(new Option(String(sample.id), String(i))));

  function selectCase() {
    activeCase = cases[Number(casePicker.value)];
    byId('femur').textContent = mm(activeCase.length);
    byId('tibia').textContent = mm(activeCase.tibia);
    byId('tibia-pred').textContent = mm(activeCase.tibiaPred);
    updateError('pred');
    updateError('base');
    paintPlots();
    const score = overlap[activeCase.id];
    const fmt = x => x.toFixed(3).replace('.', ',');
    byId('iou').textContent = 'По форме ' + fmt(score.pred) + ' · по длине ' + fmt(score.base);
    mesh = makeMesh(activeCase);
    scheduleMesh();
  }

  byId('export-obj').addEventListener('click', () => {
    const lines = ['# mm, elliptical reconstruction; M.C.M. Fischer VSD doi:10.5281/zenodo.8316730',
      '# https://creativecommons.org/licenses/by-nc-sa/4.0/'];
    for (const [x,y,z] of mesh.vertices) lines.push('v ' + [x,z,-y].join(' '));
    for (const f of mesh.faces) lines.push('f ' + f.map(i => i+1).join(' '));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')+'\n'], {type:'text/plain'}));
    a.download = 'femur-' + activeCase.id + '.obj';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
  casePicker.addEventListener('change', selectCase);
  byId('pred-visible').addEventListener('change', paintPlots);
  byId('base-visible').addEventListener('change', paintPlots);
  byId('reset-view').addEventListener('click', () => {
    yaw = initialView.yaw;
    pitch = initialView.pitch;
    scheduleMesh();
  });
  canvas.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || drag) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
    canvas.dataset.dragging = '';
  });
  canvas.addEventListener('pointermove', (event) => {
    if (drag?.id !== event.pointerId) return;
    rotate(0.013 * (event.clientX - drag.x), 0.013 * (event.clientY - drag.y));
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  canvas.addEventListener('lostpointercapture', (event) => {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    delete canvas.dataset.dragging;
  });
  canvas.addEventListener('keydown', (event) => {
    const directions = { ArrowLeft: [-0.16, 0], ArrowRight: [0.16, 0], ArrowUp: [0, -0.14], ArrowDown: [0, 0.14] };
    const delta = directions[event.key];
    if (!delta) return;
    event.preventDefault();
    rotate(...delta);
  });
  byId('experiment-content').hidden = false;
  selectCase();
})();

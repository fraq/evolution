/* An orthographic walking cycle. The anatomy is a side-view schematic. */
(() => {
  'use strict';

  const STANCE_END = 0.62;
  const TURN = 2 * Math.PI;
  const VIEW_WIDTH = 400;
  const VIEW_HEIGHT = 460;
  const LEG_PIXELS = 183;
  const GROUND = 413;
  const HIP_X = 182;

  const wrap = (phase) => phase - Math.floor(phase);
  const point = (x, y) => ({ x, y });
  const ease = (value) => value * value * (3 - 2 * value);
  const mix = (start, end, amount) => start + (end - start) * amount;

  const FOOT_PITCH = [
    [0, -0.29], [0.105, 0], [0.43, 0], [STANCE_END, 0.8],
    [0.732, 0.21], [0.84, -0.12], [0.95, -0.33], [1, -0.29],
  ];

  function footPitch(phase) {
    for (let i = 1; i < FOOT_PITCH.length; i++) {
      const [end, finish] = FOOT_PITCH[i];
      if (phase <= end) {
        const [start, begin] = FOOT_PITCH[i - 1];
        return mix(begin, finish, ease((phase - start) / (end - start)));
      }
    }
    return FOOT_PITCH[0][1];
  }

  function rotate(x, y, angle) {
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return point(x * cosine - y * sine, x * sine + y * cosine);
  }

  /**
   * femur and tibia are finite positive lengths in the same units. Phase 0 is
   * initial heel contact, 0.62 is toe-off, and 1 begins the next cycle. Phases
   * wrap modulo one. A point has {x, y}, with forward to the right and down
   * positive. Points and groundY use the supplied units and the hip is (0, 0).
   * footAngle is in radians, positive for toes down. Heel and toe describe the
   * sole contact points. The other leg uses phase + 0.5 and shares groundY.
   * Invalid lengths or a nonfinite phase throw RangeError.
   */
  function legPose(femur, tibia, phase) {
    const length = femur + tibia;
    if (!Number.isFinite(length) || !Number.isFinite(phase) || !(femur > 0) || !(tibia > 0)) {
      throw new RangeError('Expected positive finite lengths and a finite phase.');
    }
    const p = wrap(phase);
    const upper = femur / length;
    const lower = tibia / length;
    const room = 2 * Math.min(upper, lower);
    const stride = 0.245 * Math.sqrt(room);
    const footAngle = footPitch(p);
    const heelLocal = rotate(-0.057 * room, 0.055 * room, footAngle);
    const toeLocal = rotate(0.137 * room, 0.055 * room, footAngle);
    const stance = p < STANCE_END;
    const swing = stance ? 0 : (p - STANCE_END) / (1 - STANCE_END);
    const swingArch = Math.sin(Math.PI * swing);
    const clearance = 0.128 * room * swingArch * swingArch * (1.45 - swing);
    const ground = 1 + room * (0.004 - 0.018 * Math.cos(2 * TURN * p));
    const stanceSpeed = -2 * stride / STANCE_END;
    const returnCurve = ease(swing);
    const returnTangent = swing * (1 - swing) * (1 - 2 * swing);
    const ankleX = stance
      ? stride + stanceSpeed * p
      : mix(-stride, stride, returnCurve) + stanceSpeed * (1 - STANCE_END) * returnTangent;
    const ankleY = ground - Math.max(heelLocal.y, toeLocal.y) - clearance;
    const distance = Math.hypot(ankleX, ankleY);
    const along = (distance * distance + (upper - lower) * (upper + lower)) / (2 * distance);
    const ahead = Math.sqrt(Math.max(0, (upper - along) * (upper + along)));
    const dx = ankleX / distance;
    const dy = ankleY / distance;

    return {
      phase: p,
      stance,
      hip: point(0, 0),
      knee: point(length * (dx * along + dy * ahead), length * (dy * along - dx * ahead)),
      ankle: point(length * ankleX, length * ankleY),
      heel: point(length * (ankleX + heelLocal.x), length * (ankleY + heelLocal.y)),
      toe: point(length * (ankleX + toeLocal.x), length * (ankleY + toeLocal.y)),
      groundY: length * ground,
      footAngle,
    };
  }

  const INK = {
    bone: '#f4e3bf',
    boneShade: '#ab9676',
    boneLight: '#fff3d4',
    far: '#829e96',
    farShade: '#456b67',
    socket: '#203b3d',
    seam: '#b7a688',
    femur: '#ffad70',
    tibia: '#69ded0',
  };

  function path(ctx, fill, stroke, width, trace) {
    ctx.beginPath();
    trace(ctx);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.lineWidth = width;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }

  function line(ctx, color, width, points) {
    path(ctx, null, color, width, (c) => {
      c.moveTo(points[0].x, points[0].y);
      for (let i = 1; i < points.length; i++) c.lineTo(points[i].x, points[i].y);
    });
  }

  function ellipse(ctx, x, y, rx, ry, angle, fill, stroke = null, width = 1) {
    path(ctx, fill, stroke, width, (c) => c.ellipse(x, y, rx, ry, angle, 0, TURN));
  }

  function longBone(ctx, start, end, proximal, shaft, distal, color, shade, arch) {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const length = Math.hypot(dx, dy);
    if (length < 0.4) return;
    ctx.save();
    ctx.translate(start.x, start.y);
    ctx.rotate(Math.atan2(dy, dx) - Math.PI / 2);
    const w = Math.min(1, length / 24);
    const top = proximal * w;
    const mid = shaft * w;
    const bottom = distal * w;
    const bow = arch * w;
    path(ctx, color, shade, 0.72, (c) => {
      c.moveTo(-top * 0.88, 1);
      c.bezierCurveTo(-top * 1.4, -top * 0.76, top * 0.83, -top * 0.83, top, 1);
      c.bezierCurveTo(top, length * 0.15, mid + bow, length * 0.32, mid + bow, length * 0.52);
      c.bezierCurveTo(mid + bow, length * 0.78, bottom * 0.64, length * 0.88, bottom, length - 1);
      c.bezierCurveTo(bottom * 1.26, length + bottom * 0.8, -bottom * 1.15, length + bottom * 0.84, -bottom, length - 1);
      c.bezierCurveTo(-bottom * 0.77, length * 0.88, -mid + bow, length * 0.69, -mid + bow, length * 0.52);
      c.bezierCurveTo(-mid + bow, length * 0.30, -top * 0.66, length * 0.14, -top * 0.88, 1);
      c.closePath();
    });
    ctx.globalAlpha *= 0.44;
    path(ctx, null, INK.boneLight, Math.max(0.55, mid * 0.36), (c) => {
      c.moveTo(top * 0.48, length * 0.14);
      c.bezierCurveTo(mid + bow - 0.6, length * 0.38, mid + bow - 0.5, length * 0.65, bottom * 0.37, length * 0.87);
    });
    ctx.restore();
  }

  function drawFoot(ctx, ankle, pitch, width, far) {
    if (width < 2) return;
    ctx.save();
    ctx.translate(ankle.x, ankle.y);
    ctx.rotate(pitch);
    ctx.scale(width / LEG_PIXELS, width / LEG_PIXELS);
    const color = far ? INK.far : INK.bone;
    const shade = far ? INK.farShade : INK.boneShade;
    path(ctx, color, shade, 0.85, (c) => {
      c.moveTo(-3.2, -2.2);
      c.quadraticCurveTo(-9.8, 0.6, -10.35, 7.6);
      c.quadraticCurveTo(-10.8, 10.1, -7.3, 10.05);
      c.quadraticCurveTo(-0.3, 9.5, 3.9, 6.7);
      c.quadraticCurveTo(6.8, 3.7, 3.8, -0.9);
      c.closePath();
    });
    ellipse(ctx, 4.5, 3.2, 4.2, 2.8, 0.48, color, shade, 0.75);
    ellipse(ctx, 8.6, 4.2, 3.0, 2.35, 0.44, color, shade, 0.7);
    longBone(ctx, point(10.3, 4.1), point(18.9, 7.45), 1.8, 0.83, 1.55, color, shade, 0);
    longBone(ctx, point(10.0, 6.2), point(17.7, 8.35), 1.45, 0.62, 1.12, color, shade, 0);
    longBone(ctx, point(19.2, 7.8), point(24.1, 8.65), 1.45, 0.72, 1.15, color, shade, 0);
    ctx.restore();
  }

  function drawLeg(ctx, origin, scale, pose, footWidth, far) {
    const map = (joint) => point(origin.x + joint.x * scale, origin.y + joint.y * scale);
    const hip = map(pose.hip);
    const knee = map(pose.knee);
    const ankle = map(pose.ankle);
    const thigh = far ? INK.far : INK.femur;
    const shin = far ? '#6d948b' : INK.tibia;
    const upperShade = far ? INK.farShade : '#b56b4d';
    const lowerShade = far ? INK.farShade : '#338f87';
    const dx = ankle.x - knee.x;
    const dy = ankle.y - knee.y;
    const length = Math.hypot(dx, dy);
    const normal = point(-dy / length, dx / length);
    const offset = (start, amount, inset) => point(start.x + normal.x * amount + dx * inset, start.y + normal.y * amount + dy * inset);
    if (length > 8) {
      longBone(ctx, offset(knee, 4.8, 0.075), offset(ankle, 3, -0.06), 1.65, 1, 1.65, far ? INK.farShade : '#4da79a', lowerShade, -0.5);
    }
    drawFoot(ctx, ankle, pose.footAngle, footWidth, far);
    longBone(ctx, knee, ankle, 4.9, 2.7, 3.1, shin, lowerShade, -0.8);
    longBone(ctx, hip, knee, 5.9, 3.5, 5.3, thigh, upperShade, -1.7);
    ellipse(ctx, knee.x + 3.25, knee.y - 0.7, 2.6, 4.15, 0.16, far ? INK.far : '#ffe0b6', upperShade, 0.65);
    ellipse(ctx, ankle.x - 0.4, ankle.y, 2.5, 2.0, -0.4, shin, lowerShade, 0.55);
  }

  function drawPelvis(ctx) {
    path(ctx, INK.bone, INK.boneShade, 0.95, (c) => {
      c.moveTo(-12.2, -19.8);
      c.bezierCurveTo(-22.8, -23.9, -31.6, -18.4, -28.1, -13.1);
      c.bezierCurveTo(-25.8, -7.5, -20.6, -6.2, -18.2, -1.5);
      c.bezierCurveTo(-15.9, 2.2, -18.1, 7.1, -13.7, 11.5);
      c.bezierCurveTo(-9.1, 15.9, -0.3, 14.8, 5.4, 12.6);
      c.quadraticCurveTo(12.8, 9.4, 13.2, 5.6);
      c.quadraticCurveTo(10.9, 4.0, 5.4, 5.7);
      c.bezierCurveTo(1.0, 7.5, -3.2, 6.1, -3.1, 2.5);
      c.quadraticCurveTo(1.3, 0.1, 5.6, -6.1);
      c.bezierCurveTo(8.7, -11.2, 3.7, -14.6, -1.4, -14.5);
      c.quadraticCurveTo(-8.4, -15.0, -12.2, -19.8);
      c.closePath();
    });
    path(ctx, null, INK.boneShade, 0.91, (c) => {
      c.moveTo(-25.8, -15.5);
      c.bezierCurveTo(-17.7, -18.4, -17.9, -8.7, -9.0, -8.9);
      c.quadraticCurveTo(-1.6, -8.9, 2.2, -10.6);
    });
    path(ctx, INK.socket, INK.boneShade, 0.7, (c) => {
      c.moveTo(-12.4, 4.8);
      c.quadraticCurveTo(-9.6, 2.0, -6.1, 6.8);
      c.quadraticCurveTo(-3.0, 9.8, 2.0, 8.6);
      c.quadraticCurveTo(-1.7, 12.7, -7.6, 11.0);
      c.quadraticCurveTo(-12.7, 9.4, -12.4, 4.8);
    });
    ellipse(ctx, 0, 0, 5.3, 4.7, -0.4, '#ceb38d', INK.boneShade, 0.75);
    ellipse(ctx, 0, -0.2, 3.95, 3.65, -0.4, INK.femur, '#f4c18c', 0.55);
  }

  function drawSpine(ctx) {
    const spine = [
      [-12, -16], [-15, -23], [-16, -30], [-17, -37], [-18, -44], [-19, -51],
      [-19, -58], [-19, -65], [-18, -72], [-17, -79], [-15, -86], [-13, -93],
      [-11, -100], [-9, -107], [-7, -113], [-5, -119], [-3, -125], [-1, -131],
    ];
    path(ctx, null, '#7b8d7e', 8, (c) => {
      c.moveTo(spine[0][0], spine[0][1]);
      for (let i = 1; i < spine.length; i++) c.lineTo(spine[i][0], spine[i][1]);
    });
    spine.forEach(([x, y], i) => {
      const size = i > 14 ? 3.5 : i < 5 ? 5 : 4.3;
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(i < 4 ? -0.28 : 0.14);
      path(ctx, i % 2 ? '#dfcba6' : INK.bone, INK.boneShade, 0.65, (c) => {
        c.moveTo(-size, -2.3);
        c.quadraticCurveTo(-0.5, -3.5, size - 0.4, -2.6);
        c.lineTo(size + 0.1, 1.9);
        c.quadraticCurveTo(1.7, 3.2, -1.7, 2.1);
        c.lineTo(-size - 3.1, 3.1);
        c.lineTo(-size, 0.0);
        c.closePath();
      });
      ctx.restore();
    });
  }

  function drawThorax(ctx) {
    path(ctx, '#607f7440', null, 0, (c) => {
      c.moveTo(-13, -104);
      c.bezierCurveTo(9, -112, 28, -97, 30, -84);
      c.bezierCurveTo(34, -71, 23, -54, 2, -46);
      c.bezierCurveTo(-9, -44, -15, -50, -19, -58);
      c.bezierCurveTo(-24, -77, -22, -94, -13, -104);
      c.closePath();
    });
    for (let i = 0; i < 9; i++) {
      const backX = -13.4 - i * 0.76;
      const backY = -105 + i * 5.8;
      const frontX = 12.5 + 2.9 * i - 0.26 * i * i;
      const frontY = -95 + i * 4.25 + 0.1 * i * i;
      const drawRib = (c) => {
        c.moveTo(backX, backY);
        c.bezierCurveTo(backX + 6.4, backY - 5.5, frontX + 8.7 + i * 0.27, frontY + 10, frontX, frontY);
      };
      path(ctx, null, '#927e62', i < 7 ? 3.75 : 3.2, drawRib);
      path(ctx, null, i > 5 ? '#d2bd98' : '#e5d3af', i < 7 ? 2.55 : 2.05, drawRib);
    }
    path(ctx, null, '#d6c3a0', 3.75, (c) => {
      c.moveTo(12.5, -95);
      c.bezierCurveTo(23.3, -84.5, 26.4, -76.7, 23.6, -66.5);
      c.quadraticCurveTo(22.5, -61.9, 24.7, -58.6);
    });
    path(ctx, '#c6b28e', INK.boneShade, 0.7, (c) => {
      c.moveTo(-13.5, -105.8);
      c.quadraticCurveTo(-4.3, -105.7, 2.4, -96.3);
      c.quadraticCurveTo(-3.0, -91.5, -9.3, -80.3);
      c.quadraticCurveTo(-16.1, -87.1, -15.5, -101.5);
      c.closePath();
    });
    path(ctx, null, INK.boneLight, 3.05, (c) => {
      c.moveTo(-8.0, -103.8);
      c.quadraticCurveTo(2.8, -112.0, 15.7, -101.4);
    });
  }

  function drawSkull(ctx, phase) {
    ctx.save();
    ctx.translate(0.5, -134);
    ctx.rotate(-0.08 + 0.028 * Math.cos(TURN * phase));
    path(ctx, INK.bone, INK.boneShade, 1.0, (c) => {
      c.moveTo(-8.8, 0);
      c.bezierCurveTo(-20.0, -4.5, -24.4, -17.1, -19.8, -28.7);
      c.bezierCurveTo(-15.8, -39.4, -7.3, -42.1, 2.6, -41.0);
      c.bezierCurveTo(14.2, -40.0, 21.3, -32.9, 21.1, -23.1);
      c.quadraticCurveTo(23.8, -18.9, 24.7, -16.7);
      c.quadraticCurveTo(25.0, -15.2, 20.7, -14.8);
      c.lineTo(22.7, -11.5);
      c.quadraticCurveTo(22.8, -9.6, 19.2, -9.0);
      c.quadraticCurveTo(18.3, -5.8, 13.3, -6.1);
      c.quadraticCurveTo(4.0, -6.7, -0.2, -2.6);
      c.quadraticCurveTo(-3.1, 1.2, -8.8, 0);
      c.closePath();
    });
    path(ctx, INK.bone, INK.boneShade, 0.95, (c) => {
      c.moveTo(1.4, -13.5);
      c.quadraticCurveTo(-2.2, -10.0, -1.4, -2.2);
      c.quadraticCurveTo(-0.6, 3.6, 13.1, 4.6);
      c.quadraticCurveTo(20.3, 4.7, 21.3, 0.2);
      c.quadraticCurveTo(21.3, -4.6, 16.9, -4.8);
      c.lineTo(10.1, -4.5);
      c.quadraticCurveTo(5.2, -4.8, 5.1, -12.0);
      c.closePath();
    });
    path(ctx, INK.socket, INK.boneShade, 0.65, (c) => {
      c.moveTo(10.4, -21.2);
      c.quadraticCurveTo(14.8, -25.1, 20.0, -22.4);
      c.quadraticCurveTo(22.1, -20.0, 18.7, -17.0);
      c.quadraticCurveTo(14.0, -14.8, 10.8, -17.3);
      c.quadraticCurveTo(9.4, -18.6, 10.4, -21.2);
    });
    path(ctx, INK.socket, null, 0, (c) => {
      c.moveTo(21.3, -15.4);
      c.quadraticCurveTo(17.0, -14.5, 18.2, -11.8);
      c.quadraticCurveTo(20.0, -10.6, 22.0, -12.9);
      c.closePath();
    });
    ellipse(ctx, -2, -14.9, 3.0, 2.5, -0.3, '#947e63');
    ellipse(ctx, -1.8, -14.9, 1.35, 1.15, -0.3, INK.socket);
    path(ctx, null, INK.seam, 0.8, (c) => {
      c.moveTo(-8.3, -37.5);
      c.lineTo(-6.5, -33.2);
      c.lineTo(-8.8, -30.4);
      c.lineTo(-7.3, -26.5);
      c.lineTo(-10.0, -24.4);
      c.lineTo(-8.4, -22.9);
      c.moveTo(5.1, -13.5);
      c.quadraticCurveTo(8.8, -15.6, 13.8, -14.5);
      c.moveTo(10.8, -5.5);
      c.lineTo(19.1, -6.2);
      for (let i = 0; i < 4; i++) {
        c.moveTo(12.0 + 1.8 * i, -7.2);
        c.lineTo(12.2 + 1.8 * i, -3.9);
      }
    });
    path(ctx, null, INK.boneLight, 1.15, (c) => {
      c.moveTo(-18, -25.9);
      c.bezierCurveTo(-15.5, -35.6, -7.8, -40.0, 1.5, -39.2);
    });
    ctx.restore();
  }

  function drawArm(ctx, phase, far) {
    const p = wrap(phase);
    const swing = Math.cos(TURN * (p - 0.04));
    const angle = -0.11 - 0.48 * swing;
    const foreAngle = angle + 0.38 - 0.16 * swing;
    const shoulder = point(far ? -4 : 0, far ? -102 : -100);
    const elbow = point(shoulder.x + Math.sin(angle) * 47, shoulder.y + Math.cos(angle) * 47);
    const wrist = point(elbow.x + Math.sin(foreAngle) * 42, elbow.y + Math.cos(foreAngle) * 42);
    const wristOffset = rotate(2.3, 0, -foreAngle);
    const color = far ? INK.far : INK.bone;
    const shade = far ? INK.farShade : INK.boneShade;
    longBone(ctx, shoulder, elbow, 4.25, 2.4, 3.1, color, shade, 1);
    longBone(ctx, elbow, wrist, 2.6, 1.52, 1.98, color, shade, -0.6);
    longBone(ctx, point(elbow.x + wristOffset.x, elbow.y + wristOffset.y + 1), point(wrist.x + wristOffset.x, wrist.y + wristOffset.y), 1.53, 1.23, 2.06, far ? '#789389' : '#d7c19a', shade, -0.2);
    ctx.save();
    ctx.translate(wrist.x, wrist.y);
    ctx.rotate(-foreAngle - 0.15);
    for (let i = 0; i < 3; i++) {
      const fingerX = -2.2 + i * 2.4;
      const knuckleY = 7.7 + i * 0.65;
      line(ctx, shade, 1.9, [point(i * 0.9 - 0.7, 1.2), point(fingerX, knuckleY), point(fingerX - 0.1, knuckleY + 3.4), point(fingerX + 0.9, knuckleY + 5.2)]);
      line(ctx, color, 1.1, [point(i * 0.9 - 0.7, 1.2), point(fingerX, knuckleY), point(fingerX - 0.1, knuckleY + 3.4), point(fingerX + 0.9, knuckleY + 5.2)]);
    }
    line(ctx, color, 1.35, [point(2, 2.0), point(4.8, 5.9), point(4.1, 8.2)]);
    ctx.restore();
  }

  function drawGround(ctx, phase, near, far, scale) {
    path(ctx, null, '#76a69a40', 1, (c) => {
      c.moveTo(45, GROUND + 0.5);
      c.lineTo(355, GROUND + 0.5);
    });
    const z = wrap(phase * 2) * 16;
    for (let x = 56 - z; x < 355; x += 16) {
      if (x >= 45) line(ctx, '#76a69a3c', 0.9, [point(x, GROUND + 4), point(x - 2, GROUND + 7)]);
    }
    for (const pose of [far, near]) {
      if (!pose.stance) continue;
      const contact = pose.footAngle > 0.05 ? pose.toe : pose.footAngle < -0.05 ? pose.heel : pose.ankle;
      const center = HIP_X + contact.x * scale;
      ellipse(ctx, center, GROUND + 0.35, 17.5, 2.3, 0, '#9de3c522');
      ellipse(ctx, center, GROUND + 0.2, 8.2, 1.03, 0, '#a7e9cc4d');
    }
  }

  /** Draw the supplied phase into a 2D canvas using its current backing size. */
  function drawMotion(canvas, femur, tibia, phase) {
    const near = legPose(femur, tibia, phase);
    const far = legPose(femur, tibia, near.phase + 0.5);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const fit = Math.min(canvas.width / VIEW_WIDTH, canvas.height / VIEW_HEIGHT);
    const length = femur + tibia;
    const scale = LEG_PIXELS / length;
    const footWidth = LEG_PIXELS * 2 * Math.min(femur, tibia) / length;
    const origin = point(HIP_X, GROUND - near.groundY * scale);
    const bodyLean = 0.085 + 0.045 * Math.sin(TURN * near.phase);

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.translate((canvas.width - VIEW_WIDTH * fit) / 2, (canvas.height - VIEW_HEIGHT * fit) / 2);
    ctx.scale(fit, fit);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    drawGround(ctx, near.phase, near, far, scale);
    drawLeg(ctx, origin, scale, far, footWidth, true);

    ctx.save();
    ctx.translate(origin.x, origin.y);
    ctx.rotate(bodyLean);
    drawArm(ctx, far.phase, true);
    drawSpine(ctx);
    drawThorax(ctx);
    drawSkull(ctx, near.phase);
    ctx.restore();

    drawLeg(ctx, origin, scale, near, footWidth, false);
    ctx.save();
    ctx.translate(origin.x, origin.y);
    ctx.rotate(bodyLean);
    drawPelvis(ctx);
    drawArm(ctx, near.phase, false);
    ctx.restore();
    ctx.restore();
  }

  window.legPose = legPose;
  window.drawMotion = drawMotion;
})();

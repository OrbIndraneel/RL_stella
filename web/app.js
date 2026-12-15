// RL_stella 3D Lunar Spacecraft Showcase, Craters, Landmarks & Fault-Aware Control Visualizer
(() => {
  const CHANNELS = ["x", "y", "vx", "vy", "θ", "ω", "fuel"];

  let payload = null;
  let activeEp = null;
  let ghostEp = null;
  let curIdx = 0;
  let playing = true;
  let lastTick = performance.now();

  // 3D Orbit Camera state
  let camYaw = 0.52;
  let camPitch = 0.28;
  let camDist = 34;
  let isDragging = false;
  let lastMX = 0;
  let lastMY = 0;

  // Crash blast & lunar dust particle state
  let blastParticles = [];
  let dustParticles = [];
  let blastTime = 0;
  let blastTriggeredForKey = null;

  const sceneCanvas = document.getElementById("sceneCanvas");
  const ctx = sceneCanvas.getContext("2d");
  const scoreCanvas = document.getElementById("scoreCanvas");
  const sctx = scoreCanvas.getContext("2d");

  const siteSelect = document.getElementById("siteSelect");
  const armSelect = document.getElementById("armSelect");
  const faultSelect = document.getElementById("faultSelect");
  const stageSelect = document.getElementById("stageSelect");
  const speedSelect = document.getElementById("speedSelect");
  const playBtn = document.getElementById("playBtn");
  const replayBtn = document.getElementById("replayBtn");
  const camBtn = document.getElementById("camBtn");
  const followToggle = document.getElementById("followToggle");
  const ghostToggle = document.getElementById("ghostToggle");
  const gearToggle = document.getElementById("gearToggle");
  const scrubber = document.getElementById("scrubber");

  // ---------- 3D Math Helpers ----------
  function rotY(p, a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c];
  }
  function rotX(p, a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c];
  }
  function rotZ(p, a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]];
  }

  function project(p, target, w, h, shakeX = 0, shakeY = 0) {
    let v = [p[0] - target[0], p[1] - target[1], p[2] - target[2]];
    v = rotY(v, camYaw);
    v = rotX(v, camPitch);
    const zCam = v[2] + camDist;
    if (zCam < 0.8) return null;
    const fov = Math.min(w, h) * 1.18;
    return {
      x: w * 0.5 + (v[0] * fov) / zCam + shakeX,
      y: h * 0.56 - (v[1] * fov) / zCam + shakeY,
      z: zCam,
      scale: fov / zCam,
    };
  }

  function shadeHex(hex, factor) {
    const n = parseInt(hex.replace("#", ""), 16);
    const r = Math.min(255, Math.max(0, Math.round(((n >> 16) & 255) * factor)));
    const g = Math.min(255, Math.max(0, Math.round(((n >> 8) & 255) * factor)));
    const b = Math.min(255, Math.max(0, Math.round((n & 255) * factor)));
    return `rgb(${r},${g},${b})`;
  }

  // ---------- Lunar Terrain Height Lookup ----------
  function terrainHeightAt(x, z = 0) {
    const ter = payload?.terrain;
    if (!ter || !ter.xs || !ter.xs.length) return 0;
    const xs = ter.xs;
    const ys = ter.ys;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    const step = xs[1] - xs[0];
    const idx = Math.min(xs.length - 2, Math.max(0, Math.floor((x - xs[0]) / step)));
    const frac = (x - xs[idx]) / step;
    let h = ys[idx] * (1 - frac) + ys[idx + 1] * frac;

    // Subtle 3D crater bowl & ridge relief off the z=0 centerline
    if (Math.abs(z) > 0.05) {
      h += 0.25 * Math.sin(z * 0.28 + x * 0.14);
      for (const c of ter.craters || []) {
        const dist = Math.hypot(x - c.cx, z - c.cz);
        if (dist < c.radius * 1.45) {
          const u = dist / c.radius;
          if (u < 1.0) h -= c.depth * (1.0 - u * u);
          h += c.rim_height * Math.exp(-((u - 1.05) ** 2) / 0.055);
        }
      }
      // Keep pads flat in Z too
      for (const site of Object.values(ter.sites || {})) {
        const d = Math.hypot(x - site.target_x, z);
        if (d < site.pad_half_width + 0.5) return site.pad_y;
      }
    }
    return h;
  }

  // ---------- Blast & Lunar Dust Particles ----------
  function spawnBlast(impactX, impactY) {
    blastParticles = [];
    blastTime = 0.001;
    for (let i = 0; i < 52; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 2.0 + Math.random() * 9.5;
      const isDebris = i % 3 === 0;
      blastParticles.push({
        x: impactX,
        y: impactY + 0.5,
        z: 0,
        vx: Math.cos(ang) * spd,
        vy: 3.5 + Math.random() * 9.5,
        vz: Math.sin(ang) * spd,
        size: isDebris ? 0.24 : 0.45 + Math.random() * 0.55,
        kind: isDebris ? "debris" : (i % 2 === 0 ? "fire" : "smoke"),
      });
    }
  }

  function stepParticles(dt, frame, isTerminalCrash) {
    if (blastTime > 0) {
      blastTime += dt;
      for (const p of blastParticles) {
        p.vy -= 9.5 * dt;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        const gy = terrainHeightAt(p.x, p.z);
        if (p.y < gy + 0.08) {
          p.y = gy + 0.08;
          p.vy = -p.vy * 0.35;
          p.vx *= 0.72;
          p.vz *= 0.72;
        }
      }
    }

    // Lunar regolith dust kick-up when plume approaches surface
    const gy = terrainHeightAt(frame.x, 0);
    const agl = frame.y - gy;
    if (!isTerminalCrash && playing && frame.thrust > 0.1 && agl < 5.0 && agl > 0.05) {
      for (let i = 0; i < 2; i++) {
        const ang = Math.random() * Math.PI * 2;
        const spd = 2.5 + Math.random() * 4.0 * frame.thrust;
        dustParticles.push({
          x: frame.x + (Math.random() - 0.5) * 0.6,
          y: gy + 0.12,
          z: (Math.random() - 0.5) * 0.6,
          vx: Math.cos(ang) * spd,
          vy: 0.4 + Math.random() * 1.2,
          vz: Math.sin(ang) * spd,
          life: 1.0,
        });
      }
    }
    for (const dp of dustParticles) {
      dp.x += dp.vx * dt;
      dp.y += dp.vy * dt;
      dp.z += dp.vz * dt;
      dp.vy -= 1.2 * dt;
      dp.life -= dt * 1.4;
    }
    dustParticles = dustParticles.filter(p => p.life > 0);
  }

  // ---------- 3D Lunar Surface, Craters, Landmarks & Pads ----------
  function buildLunarEnvironment(drawItems, target, w, h, shakeX, shakeY, activeSiteId, animTime) {
    const ter = payload?.terrain;
    if (!ter) return;

    const frame = activeEp.frames[curIdx];
    const centerX = Math.round(frame.x / 2) * 2;
    const xMin = Math.max(-38, centerX - 24);
    const xMax = Math.min(38, centerX + 24);
    const dx = 2.0, dz = 3.0;

    // 1. Shaded 3D Lunar Regolith Mesh
    for (let x = xMin; x < xMax; x += dx) {
      for (let z = -12; z < 12; z += dz) {
        const p1 = [x, terrainHeightAt(x, z), z];
        const p2 = [x + dx, terrainHeightAt(x + dx, z), z];
        const p3 = [x + dx, terrainHeightAt(x + dx, z + dz), z + dz];
        const p4 = [x, terrainHeightAt(x, z + dz), z + dz];
        const proj = [p1, p2, p3, p4].map(p => project(p, target, w, h, shakeX, shakeY));
        if (proj.some(p => !p)) continue;

        const avgZ = proj.reduce((s, p) => s + p.z, 0) / 4;
        const slopeX = (p2[1] - p1[1]) / dx;
        const light = Math.max(0.45, Math.min(1.12, 0.78 - slopeX * 0.35 + ((p1[1] + p3[1]) * 0.03)));
        drawItems.push({
          kind: "poly",
          z: avgZ + 0.5,
          proj,
          color: shadeHex("#64748b", light),
          stroke: "rgba(148, 163, 184, 0.16)",
          alpha: 0.96,
        });
      }
    }

    // 2. Crater Rim Rings for crisp 3D Crater Definition
    for (const c of ter.craters || []) {
      if (Math.abs(c.cx - centerX) > 28) continue;
      for (let k = 0; k < 16; k++) {
        const a1 = (k / 16) * Math.PI * 2;
        const a2 = ((k + 1) / 16) * Math.PI * 2;
        const p1 = [c.cx + c.radius * Math.cos(a1), terrainHeightAt(c.cx + c.radius * Math.cos(a1), c.cz + c.radius * Math.sin(a1)) + 0.04, c.cz + c.radius * Math.sin(a1)];
        const p2 = [c.cx + c.radius * Math.cos(a2), terrainHeightAt(c.cx + c.radius * Math.cos(a2), c.cz + c.radius * Math.sin(a2)) + 0.04, c.cz + c.radius * Math.sin(a2)];
        const pa = project(p1, target, w, h, shakeX, shakeY);
        const pb = project(p2, target, w, h, shakeX, shakeY);
        if (pa && pb) {
          drawItems.push({ kind: "line", z: (pa.z + pb.z) / 2, pa, pb, color: "rgba(203, 213, 225, 0.45)", w: 1.5 });
        }
      }
    }

    // 3. Landing Pads & Site-Specific 3D Landmarks
    for (const site of Object.values(ter.sites || {})) {
      if (Math.abs(site.target_x - centerX) > 30) continue;
      const sx = site.target_x, sy = site.pad_y + 0.04, hw = site.pad_half_width;
      const isTarget = site.site_id === activeSiteId;

      const padPts = [
        [sx - hw, sy, -hw], [sx + hw, sy, -hw],
        [sx + hw, sy, hw], [sx - hw, sy, hw],
      ].map(p => project(p, target, w, h, shakeX, shakeY));
      if (padPts.every(Boolean)) {
        const avgZ = padPts.reduce((s, p) => s + p.z, 0) / 4;
        drawItems.push({
          kind: "poly",
          z: avgZ - 0.1,
          proj: padPts,
          color: isTarget ? "rgba(56, 189, 248, 0.28)" : "rgba(148, 163, 184, 0.16)",
          stroke: isTarget ? "#38bdf8" : "#94a3b8",
          alpha: 1.0,
        });
      }

      // Corner beacons
      for (const [bx, bz] of [[sx - hw, -hw], [sx + hw, -hw], [sx + hw, hw], [sx - hw, hw]]) {
        const pa = project([bx, sy, bz], target, w, h, shakeX, shakeY);
        const pb = project([bx, sy + 0.55, bz], target, w, h, shakeX, shakeY);
        if (pa && pb) {
          const blink = isTarget && Math.sin(animTime * 5) > 0;
          drawItems.push({ kind: "line", z: pa.z, pa, pb, color: blink ? "#38bdf8" : "#64748b", w: 2.2 });
        }
      }

      // Distinct 3D Terrestrial-style Lunar Landmarks beside each pad
      if (site.landmark === "science_station") {
        // Mare Plain: Lunar Habitat / Science Module + Solar Array
        const lx = sx + 4.4, lz = -3.4, ly = terrainHeightAt(lx, lz);
        const top = [[lx - 0.9, ly + 1.4, lz - 0.7], [lx + 0.9, ly + 1.4, lz - 0.7], [lx + 0.9, ly + 1.4, lz + 0.7], [lx - 0.9, ly + 1.4, lz + 0.7]].map(p => project(p, target, w, h, shakeX, shakeY));
        const front = [[lx - 0.9, ly, lz + 0.7], [lx + 0.9, ly, lz + 0.7], [lx + 0.9, ly + 1.4, lz + 0.7], [lx - 0.9, ly + 1.4, lz + 0.7]].map(p => project(p, target, w, h, shakeX, shakeY));
        if (top.every(Boolean)) drawItems.push({ kind: "poly", z: top[0].z, proj: top, color: "#e2e8f0", stroke: "#64748b", alpha: 1 });
        if (front.every(Boolean)) drawItems.push({ kind: "poly", z: front[0].z, proj: front, color: "#cbd5e1", stroke: "#475569", alpha: 1 });
        const ma = project([lx, ly + 1.4, lz], target, w, h, shakeX, shakeY);
        const mb = project([lx, ly + 2.8, lz], target, w, h, shakeX, shakeY);
        if (ma && mb) drawItems.push({ kind: "line", z: ma.z, pa: ma, pb: mb, color: "#38bdf8", w: 2.2 });
      } else if (site.landmark === "boulder_outpost") {
        // Crater Rim Outpost: Basalt Boulder Field Hazards
        for (const [rx, rz, rr] of [[sx + 3.8, 2.5, 0.75], [sx - 4.0, -2.8, 0.95], [sx + 4.6, -2.2, 0.6]]) {
          const ry = terrainHeightAt(rx, rz);
          const pts = [[rx - rr, ry, rz], [rx, ry + rr * 1.2, rz - rr * 0.4], [rx + rr, ry, rz + rr * 0.5], [rx, ry, rz + rr]].map(p => project(p, target, w, h, shakeX, shakeY));
          if (pts.every(Boolean)) drawItems.push({ kind: "poly", z: pts[0].z, proj: pts, color: "#475569", stroke: "#94a3b8", alpha: 1 });
        }
      } else if (site.landmark === "relay_tower") {
        // Rille Valley Floor: Tall Comms Relay Tower
        const tx = sx - 4.2, tz = -3.2, ty = terrainHeightAt(tx, tz);
        const b1 = project([tx - 0.5, ty, tz - 0.5], target, w, h, shakeX, shakeY);
        const b2 = project([tx + 0.5, ty, tz + 0.5], target, w, h, shakeX, shakeY);
        const top = project([tx, ty + 4.4, tz], target, w, h, shakeX, shakeY);
        if (b1 && top) drawItems.push({ kind: "line", z: top.z, pa: b1, pb: top, color: "#cbd5e1", w: 2.4 });
        if (b2 && top) drawItems.push({ kind: "line", z: top.z, pa: b2, pb: top, color: "#94a3b8", w: 2.4 });
        if (top) {
          const strobe = Math.sin(animTime * 6) > 0 ? "#ef4444" : "#f59e0b";
          drawItems.push({ kind: "beacon", z: top.z - 0.05, p: top, color: strobe, r: 4.5 });
        }
      } else if (site.landmark === "polar_drill") {
        // Polar Basin: Regolith Drill Rig & Dual Strobe Pylons
        const dxp = sx + 4.0, dzp = 3.0, dyp = terrainHeightAt(dxp, dzp);
        const pa = project([dxp, dyp, dzp], target, w, h, shakeX, shakeY);
        const pb = project([dxp, dyp + 2.8, dzp], target, w, h, shakeX, shakeY);
        const pc = project([dxp - 0.8, dyp, dzp], target, w, h, shakeX, shakeY);
        if (pa && pb) drawItems.push({ kind: "line", z: pa.z, pa, pb, color: "#f59e0b", w: 3.0 });
        if (pc && pb) drawItems.push({ kind: "line", z: pc.z, pa: pc, pb, color: "#94a3b8", w: 2.0 });
      }
    }
  }

  // ---------- 3D Spacecraft Model (Satellite Bus + Dish + Solar Wings + 4-Leg Landing Gear) ----------
  function buildSpacecraftPrimitives(frame, isTerminalCrash, gearDeployed) {
    const polys = [];
    const lines = [];

    const gy = terrainHeightAt(frame.x, 0);
    const gearComp = isTerminalCrash ? 0.55 : (frame.y - gy <= 0.15 ? 0.32 : 0.0);
    const scPos = [frame.x, frame.y + 1.85 - gearComp, 0];

    function toWorld(local) {
      const r = rotZ(local, frame.theta);
      return [r[0] + scPos[0], r[1] + scPos[1], r[2] + scPos[2]];
    }

    // Octagonal Gold-MLI Bus
    const rBus = 1.05, hBot = -0.75, hTop = 0.85, sides = 8;
    const botPts = [], topPts = [];
    for (let i = 0; i < sides; i++) {
      const ang = (i / sides) * Math.PI * 2 + Math.PI / 8;
      botPts.push(toWorld([rBus * Math.cos(ang), hBot, rBus * Math.sin(ang)]));
      topPts.push(toWorld([rBus * Math.cos(ang), hTop, rBus * Math.sin(ang)]));
    }
    for (let i = 0; i < sides; i++) {
      const j = (i + 1) % sides;
      const light = 0.62 + 0.38 * Math.cos((i / sides) * Math.PI * 2 - 0.55);
      const baseHex = isTerminalCrash ? "#8d4925" : "#d4a024";
      polys.push({
        pts: [botPts[i], botPts[j], topPts[j], topPts[i]],
        color: shadeHex(baseHex, light),
        stroke: "#6d4c0e",
      });
    }
    polys.push({ pts: topPts, color: "#cfd8dc", stroke: "#607d8b" });
    polys.push({ pts: [...botPts].reverse(), color: "#455a64", stroke: "#263238" });

    // Top Dish Antenna
    const dishPts = [];
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * Math.PI * 2;
      dishPts.push(toWorld([0.52 * Math.cos(ang), 1.32, 0.52 * Math.sin(ang)]));
    }
    polys.push({ pts: dishPts, color: "#eceff1", stroke: "#78909c" });
    lines.push({ a: toWorld([0, 0.85, 0]), b: toWorld([0, 1.32, 0]), color: "#90a4ae", w: 2.5 });
    lines.push({ a: toWorld([0, 1.32, 0]), b: toWorld([0, 1.65, 0]), color: frame.detected ? "#f59e0b" : "#38bdf8", w: 2.2 });

    // Twin Solar Array Wings
    for (const ws of [{ x0: -1.15, x1: -3.55 }, { x0: 1.15, x1: 3.55 }]) {
      const p1 = toWorld([ws.x0, 0.25, -0.58]);
      const p2 = toWorld([ws.x1, 0.25, -0.58]);
      const p3 = toWorld([ws.x1, 0.25, 0.58]);
      const p4 = toWorld([ws.x0, 0.25, 0.58]);
      polys.push({ pts: [p1, p2, p3, p4], color: "#1565c0", stroke: "#90caf9" });
      lines.push({ a: toWorld([ws.x0 * 0.85, 0.25, 0]), b: toWorld([ws.x1, 0.25, 0]), color: "#bbdefb", w: 1.5 });
      const xm = (ws.x0 + ws.x1) * 0.5;
      lines.push({ a: toWorld([xm, 0.25, -0.58]), b: toWorld([xm, 0.25, 0.58]), color: "#64b5f6", w: 1.2 });
    }

    // Engine Nozzle + Flame + RCS
    const nozTop = [], nozBot = [];
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2;
      nozTop.push(toWorld([0.32 * Math.cos(ang), -0.75, 0.32 * Math.sin(ang)]));
      nozBot.push(toWorld([0.52 * Math.cos(ang), -1.22, 0.52 * Math.sin(ang)]));
    }
    for (let i = 0; i < 6; i++) {
      const j = (i + 1) % 6;
      polys.push({ pts: [nozTop[i], nozTop[j], nozBot[j], nozBot[i]], color: "#455a64", stroke: "#263238" });
    }

    if (!isTerminalCrash && frame.thrust > 0.04) {
      const flameLen = 1.0 + frame.thrust * 2.9 + 0.3 * Math.sin(frame.t * 2.1);
      const tip = toWorld([0, -1.22 - flameLen, 0]);
      for (let i = 0; i < 6; i++) {
        const j = (i + 1) % 6;
        polys.push({
          pts: [nozBot[i], nozBot[j], tip],
          color: i % 2 === 0 ? "#fb923c" : "#fde047",
          stroke: null,
          alpha: 0.78,
        });
      }
    }

    if (!isTerminalCrash && Math.abs(frame.torque) > 0.08) {
      const dir = frame.torque > 0 ? 1 : -1;
      lines.push({
        a: toWorld([dir * 1.06, 0.65, 0]),
        b: toWorld([dir * (1.55 + Math.abs(frame.torque) * 0.6), 0.65, 0]),
        color: "#bae6fd",
        w: 3.0,
      });
    }

    // Four Articulated Landing Gear Struts & Footpads
    const legAngles = [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75];
    const deploy = gearDeployed ? 1.0 : 0.14;
    for (let li = 0; li < legAngles.length; li++) {
      const a = legAngles[li];
      const ca = Math.cos(a), sa = Math.sin(a);
      const buckle = isTerminalCrash ? (li % 2 === 0 ? 0.55 : -0.3) : 0;
      const hip = toWorld([0.92 * ca, -0.55, 0.92 * sa]);
      const mid = toWorld([1.35 * ca, -0.85, 1.35 * sa]);
      const fx = (0.95 + 1.08 * deploy + buckle) * ca;
      const fy = -0.65 - 1.18 * deploy + gearComp;
      const fz = (0.95 + 1.08 * deploy + buckle) * sa;
      const foot = toWorld([fx, fy, fz]);

      lines.push({ a: hip, b: foot, color: isTerminalCrash ? "#fca5a5" : "#cfd8dc", w: 3.2 });
      lines.push({ a: mid, b: foot, color: "#90a4ae", w: 2.0 });

      const padPts = [];
      for (let k = 0; k < 6; k++) {
        const pa = (k / 6) * Math.PI * 2;
        padPts.push(toWorld([fx + 0.28 * Math.cos(pa), fy, fz + 0.28 * Math.sin(pa)]));
      }
      polys.push({
        pts: padPts,
        color: isTerminalCrash ? "#ef4444" : "#b0bec5",
        stroke: "#37474f",
      });
    }

    return { polys, lines };
  }

  function drawScene(animNow) {
    const dpr = window.devicePixelRatio || 1;
    const rect = sceneCanvas.getBoundingClientRect();
    if (sceneCanvas.width !== Math.round(rect.width * dpr) || sceneCanvas.height !== Math.round(rect.height * dpr)) {
      sceneCanvas.width = Math.round(rect.width * dpr);
      sceneCanvas.height = Math.round(rect.height * dpr);
    }
    const w = sceneCanvas.width, h = sceneCanvas.height;
    ctx.clearRect(0, 0, w, h);

    // Deep lunar space sky + distant crescent Earth
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#02040a");
    grad.addColorStop(1, "#0b1120");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "rgba(255,255,255,0.55)";
    for (let i = 0; i < 65; i++) {
      const sx = ((i * 197) % 1000) / 1000 * w;
      const sy = ((i * 313) % 580) / 1000 * h;
      ctx.fillRect(sx, sy, 1.4 * dpr, 1.4 * dpr);
    }

    // Distant Earth in upper right lunar sky
    const ex = w * 0.86, ey = h * 0.16, er = 22 * dpr;
    const earthGrad = ctx.createRadialGradient(ex - 6 * dpr, ey - 6 * dpr, 3 * dpr, ex, ey, er);
    earthGrad.addColorStop(0, "#60a5fa");
    earthGrad.addColorStop(0.6, "#1d4ed8");
    earthGrad.addColorStop(1, "#0b132b");
    ctx.fillStyle = earthGrad;
    ctx.beginPath();
    ctx.arc(ex, ey, er, 0, Math.PI * 2);
    ctx.fill();

    if (!activeEp || !activeEp.frames.length) return;
    const frame = activeEp.frames[curIdx];
    const isLast = curIdx === activeEp.frames.length - 1;
    const outcome = activeEp.verdict.outcome;
    const isTerminalCrash = isLast && (outcome === "crashed" || outcome === "out_of_bounds");

    let shakeX = 0, shakeY = 0;
    if (isTerminalCrash && blastTime > 0 && blastTime < 0.7) {
      const mag = (1 - blastTime / 0.7) * 9 * dpr;
      shakeX = (Math.random() - 0.5) * mag;
      shakeY = (Math.random() - 0.5) * mag;
    }

    const activeSite = payload.terrain?.sites?.[siteSelect.value];
    const siteX = activeSite ? activeSite.target_x : 0;
    const siteY = activeSite ? activeSite.pad_y : 0;
    const target = followToggle.checked
      ? [frame.x * 0.75 + siteX * 0.25, Math.max(siteY + 2.0, frame.y * 0.55), 0]
      : [siteX, siteY + 6.0, 0];

    const drawItems = [];

    // Lunar surface, craters, pads, and site landmarks
    buildLunarEnvironment(drawItems, target, w, h, shakeX, shakeY, siteSelect.value, animNow / 1000);

    // Spacecraft geometry
    const { polys, lines } = buildSpacecraftPrimitives(frame, isTerminalCrash, gearToggle.checked);
    for (const poly of polys) {
      const proj = poly.pts.map(p => project(p, target, w, h, shakeX, shakeY));
      if (proj.some(p => !p)) continue;
      const avgZ = proj.reduce((s, p) => s + p.z, 0) / proj.length;
      drawItems.push({ kind: "poly", z: avgZ, proj, color: poly.color, stroke: poly.stroke, alpha: poly.alpha ?? 1 });
    }
    for (const ln of lines) {
      const pa = project(ln.a, target, w, h, shakeX, shakeY);
      const pb = project(ln.b, target, w, h, shakeX, shakeY);
      if (!pa || !pb) continue;
      drawItems.push({ kind: "line", z: (pa.z + pb.z) / 2, pa, pb, color: ln.color, w: ln.w });
    }

    // Lunar dust particles
    for (const dp of dustParticles) {
      const pp = project([dp.x, dp.y, dp.z], target, w, h, shakeX, shakeY);
      if (!pp) continue;
      drawItems.push({ kind: "particle", z: pp.z, pp, size: 0.38, color: "#94a3b8", fade: Math.max(0, dp.life * 0.45) });
    }

    // Blast particles
    if (isTerminalCrash && blastTime > 0 && blastTime < 2.8) {
      const fade = Math.max(0, 1 - blastTime / 2.8);
      for (const bp of blastParticles) {
        const pp = project([bp.x, bp.y, bp.z], target, w, h, shakeX, shakeY);
        if (!pp) continue;
        const col = bp.kind === "fire" ? "#fb923c" : (bp.kind === "smoke" ? "#64748b" : "#cbd5e1");
        drawItems.push({ kind: "particle", z: pp.z, pp, size: bp.size, color: col, fade });
      }
    }

    drawItems.sort((a, b) => b.z - a.z);

    for (const item of drawItems) {
      if (item.kind === "poly") {
        ctx.save();
        ctx.globalAlpha = item.alpha;
        ctx.fillStyle = item.color;
        ctx.beginPath();
        ctx.moveTo(item.proj[0].x, item.proj[0].y);
        for (let i = 1; i < item.proj.length; i++) ctx.lineTo(item.proj[i].x, item.proj[i].y);
        ctx.closePath();
        ctx.fill();
        if (item.stroke) {
          ctx.strokeStyle = item.stroke;
          ctx.lineWidth = 1 * dpr;
          ctx.stroke();
        }
        ctx.restore();
      } else if (item.kind === "line") {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = item.w * dpr;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(item.pa.x, item.pa.y); ctx.lineTo(item.pb.x, item.pb.y); ctx.stroke();
      } else if (item.kind === "beacon") {
        ctx.fillStyle = item.color;
        ctx.beginPath();
        ctx.arc(item.p.x, item.p.y, item.r * dpr, 0, Math.PI * 2);
        ctx.fill();
      } else if (item.kind === "particle") {
        const rad = Math.max(2, item.size * item.pp.scale * 0.36);
        ctx.save();
        ctx.globalAlpha = item.fade;
        ctx.fillStyle = item.color;
        ctx.beginPath();
        ctx.arc(item.pp.x, item.pp.y, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // Draw trajectories on top of terrain mesh for crystal visibility
    if (ghostToggle.checked && ghostEp && armSelect.value !== "A0") {
      ctx.strokeStyle = "rgba(239, 68, 68, 0.45)";
      ctx.lineWidth = 1.6 * dpr;
      ctx.setLineDash([4 * dpr, 4 * dpr]);
      ctx.beginPath();
      let started = false;
      for (const gf of ghostEp.frames) {
        const gp = project([gf.x, gf.y, 0], target, w, h, shakeX, shakeY);
        if (gp) {
          if (!started) { ctx.moveTo(gp.x, gp.y); started = true; }
          else ctx.lineTo(gp.x, gp.y);
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.lineWidth = 2.2 * dpr;
    for (let i = 1; i <= curIdx; i++) {
      const a = project([activeEp.frames[i - 1].x, activeEp.frames[i - 1].y, 0], target, w, h, shakeX, shakeY);
      const b = project([activeEp.frames[i].x, activeEp.frames[i].y, 0], target, w, h, shakeX, shakeY);
      if (a && b) {
        ctx.strokeStyle = activeEp.frames[i].detected
          ? "#f59e0b"
          : (activeEp.frames[i].fault_active ? "#ef4444" : "#38bdf8");
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }

    // Ground impact shockwave ring
    if (isTerminalCrash && blastTime > 0) {
      const ringR = Math.min(11, 0.8 + blastTime * 11.0);
      const ringAlpha = Math.max(0, 1 - blastTime / 1.4);
      if (ringAlpha > 0) {
        ctx.strokeStyle = `rgba(251, 146, 60, ${ringAlpha.toFixed(2)})`;
        ctx.lineWidth = 3 * dpr;
        ctx.beginPath();
        let ok = true;
        for (let k = 0; k <= 24; k++) {
          const ang = (k / 24) * Math.PI * 2;
          const rx = frame.x + ringR * Math.cos(ang);
          const rz = ringR * Math.sin(ang);
          const rp = project([rx, terrainHeightAt(rx, rz) + 0.12, rz], target, w, h, shakeX, shakeY);
          if (!rp) { ok = false; break; }
          if (k === 0) ctx.moveTo(rp.x, rp.y); else ctx.lineTo(rp.x, rp.y);
        }
        if (ok) ctx.stroke();
      }
    }
  }

  function drawScoreChart() {
    const dpr = window.devicePixelRatio || 1;
    const rect = scoreCanvas.getBoundingClientRect();
    if (scoreCanvas.width !== Math.round(rect.width * dpr) || scoreCanvas.height !== Math.round(rect.height * dpr)) {
      scoreCanvas.width = Math.round(rect.width * dpr);
      scoreCanvas.height = Math.round(rect.height * dpr);
    }
    const w = scoreCanvas.width, h = scoreCanvas.height;
    sctx.clearRect(0, 0, w, h);
    sctx.fillStyle = "#060a14";
    sctx.fillRect(0, 0, w, h);

    if (!activeEp || !activeEp.frames.length) return;
    const frames = activeEp.frames;
    const n = Math.max(1, frames.length - 1);
    const thresh = activeEp.det_threshold || 0.68;
    const maxScore = Math.max(thresh * 1.6, ...frames.map(f => f.det_score), 1.5);
    const toY = v => h - 10 * dpr - (Math.min(maxScore, v) / maxScore) * (h - 24 * dpr);

    sctx.fillStyle = "rgba(239, 68, 68, 0.16)";
    for (let i = 0; i < frames.length; i++) {
      if (frames[i].fault_active) {
        sctx.fillRect((i / n) * w, 0, Math.max(2, w / n), h);
      }
    }

    const ty = toY(thresh);
    sctx.setLineDash([4 * dpr, 3 * dpr]);
    sctx.strokeStyle = "#ef4444";
    sctx.lineWidth = 1.2 * dpr;
    sctx.beginPath(); sctx.moveTo(0, ty); sctx.lineTo(w, ty); sctx.stroke();
    sctx.setLineDash([]);

    sctx.strokeStyle = "#38bdf8";
    sctx.lineWidth = 1.8 * dpr;
    sctx.beginPath();
    for (let i = 0; i <= curIdx; i++) {
      const px = (i / n) * w;
      const py = toY(frames[i].det_score);
      if (i === 0) sctx.moveTo(px, py); else sctx.lineTo(px, py);
    }
    sctx.stroke();

    sctx.fillStyle = "#8fa3c4";
    sctx.font = `${11 * dpr}px monospace`;
    sctx.fillText(`Score s_t vs Threshold (${thresh.toFixed(2)})`, 6 * dpr, 13 * dpr);
  }

  function updateHUD() {
    if (!activeEp) return;
    const frames = activeEp.frames;
    const f = frames[curIdx];
    const isLast = curIdx === frames.length - 1;
    const verdict = activeEp.verdict;
    const isCrash = verdict.outcome === "crashed" || verdict.outcome === "out_of_bounds";

    const key = `${stageSelect.value}-${siteSelect.value}-${armSelect.value}-${faultSelect.value}`;
    if (isLast && isCrash && blastTriggeredForKey !== key) {
      blastTriggeredForKey = key;
      spawnBlast(f.x, f.y);
    } else if (!isLast) {
      blastTriggeredForKey = null;
      blastTime = 0;
    }

    const site = payload.terrain?.sites?.[siteSelect.value];
    if (site) {
      document.getElementById("siteBanner").innerHTML = `${site.name} <span class="muted">— ${site.description}</span>`;
    }

    const gy = terrainHeightAt(f.x, 0);
    const agl = Math.max(0, f.y - gy);
    const dx = site ? f.x - site.target_x : f.x;

    document.getElementById("stepLabel").textContent = `Step ${f.t} / ${activeEp.n_steps}`;
    document.getElementById("rewardLabel").textContent = `Cum Reward: ${f.cum_reward.toFixed(1)}`;
    scrubber.max = frames.length - 1;
    scrubber.value = curIdx;

    document.getElementById("valAlt").textContent = `${agl.toFixed(2)} m`;
    document.getElementById("valX").textContent = `${dx.toFixed(2)} m`;
    document.getElementById("valVy").textContent = `${f.vy.toFixed(2)} m/s`;
    document.getElementById("valVx").textContent = `${f.vx.toFixed(2)} m/s`;
    document.getElementById("valTheta").textContent = `${f.theta.toFixed(3)} rad`;
    document.getElementById("valThrust").textContent = `${Math.round(f.thrust * 100)}%`;
    document.getElementById("valFuel").textContent = `${f.fuel.toFixed(1)}%`;
    document.getElementById("valImpact").textContent = isLast ? `${activeEp.impact_velocity.toFixed(2)} m/s` : "—";

    document.getElementById("rawY").textContent = `${f.raw_y.toFixed(2)} m`;
    document.getElementById("estY").textContent = `${f.est_y.toFixed(2)} m`;

    const gearEl = document.getElementById("gearStatus");
    if (!gearToggle.checked) {
      gearEl.textContent = "GEAR STOWED";
      gearEl.className = "mono status-warn";
    } else if (isLast && isCrash) {
      gearEl.textContent = "BUCKLED ON IMPACT";
      gearEl.className = "mono status-err";
    } else if (isLast && verdict.outcome === "soft_landing") {
      gearEl.textContent = "TOUCHDOWN LOCKED";
      gearEl.className = "mono status-ok";
    } else {
      gearEl.textContent = "GEAR DEPLOYED";
      gearEl.className = "mono status-ok";
    }

    const badge = document.getElementById("statusBadge");
    const overlay = document.getElementById("verdictOverlay");
    const pBox = document.getElementById("penaltyBox");
    const pBadge = document.getElementById("penaltyBadge");

    if (isLast) {
      badge.textContent = verdict.headline;
      badge.className = isCrash ? "badge err" : "badge ok";
      overlay.classList.remove("hidden", "ok");
      if (!isCrash) overlay.classList.add("ok");
      document.getElementById("verdictHeadline").textContent = verdict.headline;
      document.getElementById("verdictReasons").innerHTML = verdict.reasons.map(r => `<li>${r}</li>`).join("");

      pBox.className = `penalty-box ${isCrash ? "crashed" : "landed"}`;
      pBadge.textContent = isCrash ? "PENALTY" : "BONUS";
      document.getElementById("penaltyTitle").textContent = verdict.headline;
      document.getElementById("penaltyList").innerHTML = verdict.reasons.map(r => `<li>${r}</li>`).join("");
    } else {
      badge.textContent = "IN FLIGHT";
      badge.className = "badge";
      overlay.classList.add("hidden");
      pBox.className = "penalty-box";
      pBadge.textContent = "IN FLIGHT";
      document.getElementById("penaltyTitle").textContent = "Flight envelope active...";
      document.getElementById("penaltyList").innerHTML = `<li>Target pad |&Delta;x| &le; 2.50 m, |v| &le; 1.50 m/s, |&theta;| &le; 0.25 rad, slope &le; 0.22</li>`;
    }

    const gateEl = document.getElementById("gateStatus");
    if (f.detected) {
      gateEl.textContent = "FAULT GATED";
      gateEl.className = "mono status-warn";
    } else if (f.fault_active) {
      gateEl.textContent = "FAULT UNDETECTED";
      gateEl.className = "mono status-err";
    } else {
      gateEl.textContent = "NOMINAL";
      gateEl.className = "mono status-ok";
    }

    document.getElementById("channelFlags").innerHTML = CHANNELS.map((ch, idx) => {
      const pred = f.pred_mask[idx] === 1;
      const gt = f.true_mask[idx] === 1;
      const cls = pred ? "ch-cell pred" : (gt ? "ch-cell gt" : "ch-cell");
      return `<div class="${cls}">${ch}</div>`;
    }).join("");
  }

  function loadSelection(resetStep = true) {
    if (!payload) return;
    const stage = stageSelect.value;
    const site = siteSelect.value;
    const arm = armSelect.value;
    const fault = faultSelect.value;
    activeEp = payload.rollouts[stage]?.[site]?.[arm]?.[fault];
    ghostEp = payload.rollouts[stage]?.[site]?.["A0"]?.[fault];
    if (resetStep) {
      curIdx = 0;
      blastTime = 0;
      dustParticles = [];
      blastTriggeredForKey = null;
    }
    drawScoreChart();
    drawScene(performance.now());
    updateHUD();
  }

  function renderBenchmarks() {
    if (!payload) return;
    const tbody = document.querySelector("#episodeMatrixTable tbody");
    const rows = [];
    for (const [stage, sites] of Object.entries(payload.rollouts)) {
      for (const [siteId, arms] of Object.entries(sites)) {
        for (const [arm, faults] of Object.entries(arms)) {
          for (const [ft, ep] of Object.entries(faults)) {
            const v = ep.verdict;
            const badge = v.outcome === "soft_landing" ? "status-ok" : "status-err";
            rows.push(`<tr data-stage="${stage}" data-site="${siteId}" data-arm="${arm}" data-fault="${ft}">
              <td class="mono">${stage}</td>
              <td class="mono">${siteId}</td>
              <td class="mono">${arm}</td>
              <td class="mono">${ft}</td>
              <td class="${badge}">${v.outcome}</td>
              <td class="mono">${v.penalty >= 0 ? "+" : ""}${v.penalty.toFixed(0)}</td>
              <td class="mono">${ep.impact_velocity.toFixed(2)} m/s</td>
              <td class="mono">${ep.n_steps}</td>
            </tr>`);
          }
        }
      }
    }
    tbody.innerHTML = rows.join("");
    tbody.querySelectorAll("tr").forEach(tr => {
      tr.addEventListener("click", () => {
        stageSelect.value = tr.dataset.stage;
        siteSelect.value = tr.dataset.site;
        armSelect.value = tr.dataset.arm;
        faultSelect.value = tr.dataset.fault;
        document.querySelector('[data-tab="flight"]').click();
        playing = true;
        playBtn.textContent = "Pause";
        loadSelection(true);
      });
    });

    const sumWrap = document.getElementById("kaggleSummaries");
    const statusEl = document.getElementById("kaggleSummaryStatus");
    const sums = payload.summaries || {};
    const blocks = [];

    if (sums.telemetry && sums.telemetry.length) {
      for (const t of sums.telemetry) {
        const agg = t.aggregate || {};
        blocks.push(`<div class="summary-block">
          <h3>Telemetry: ${t.model} (${t.n_channels} channels)</h3>
          <div class="mono">PA-F1: ${(agg.pa_f1?.mean ?? 0).toFixed(3)} | Strict F1: ${(agg.strict_f1?.mean ?? 0).toFixed(3)} | Event F1: ${(agg.event_f1?.mean ?? 0).toFixed(3)}</div>
          <div class="muted">${t.source}</div>
        </div>`);
      }
    }
    if (sums.fault_aware && sums.fault_aware.arm_summary) {
      const lines = Object.entries(sums.fault_aware.arm_summary)
        .map(([arm, st]) => `${arm}: ${(st.success_rate.mean * 100).toFixed(1)}% [${(st.success_rate.ci_low * 100).toFixed(1)}%, ${(st.success_rate.ci_high * 100).toFixed(1)}%]`)
        .join("<br/>");
      blocks.push(`<div class="summary-block">
        <h3>Fault-Aware Ablation Matrix</h3>
        <div class="mono">${lines}</div>
        <div class="muted">${sums.fault_aware.source}</div>
      </div>`);
    }
    if (!blocks.length) {
      statusEl.textContent = "No full Kaggle metrics pulled yet";
      blocks.push(`<div class="summary-block">
        <h3>Waiting for Kaggle Outputs</h3>
        <p>Run Kaggle jobs via <span class="mono">tools/kaggle_run.py</span>, then run <span class="mono">python tools/export_web_data.py</span> to display full SMAP/MSL and 5-seed ablation CIs here.</p>
      </div>`);
    } else {
      statusEl.textContent = "Loaded from outputs/";
    }
    sumWrap.innerHTML = blocks.join("");
  }

  function animate(now) {
    const dt = Math.min(0.05, (now - lastTick) / 1000);
    const speed = parseFloat(speedSelect.value || "1");
    const stepMs = 48 / speed;

    if (playing && activeEp && now - lastTick >= stepMs) {
      lastTick = now;
      if (curIdx < activeEp.frames.length - 1) {
        curIdx++;
        drawScoreChart();
        updateHUD();
      } else {
        playing = false;
        playBtn.textContent = "Play";
      }
    }
    if (activeEp && activeEp.frames.length) {
      const frame = activeEp.frames[curIdx];
      const isLast = curIdx === activeEp.frames.length - 1;
      const isTerminalCrash = isLast && (activeEp.verdict.outcome === "crashed" || activeEp.verdict.outcome === "out_of_bounds");
      stepParticles(dt, frame, isTerminalCrash);
    }
    drawScene(now);
    requestAnimationFrame(animate);
  }

  // ---------- Event Wiring ----------
  document.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      drawScene(performance.now());
      drawScoreChart();
    });
  });

  [siteSelect, armSelect, faultSelect, stageSelect].forEach(el => {
    el.addEventListener("change", () => {
      playing = true;
      playBtn.textContent = "Pause";
      loadSelection(true);
    });
  });
  [followToggle, ghostToggle, gearToggle].forEach(el => {
    el.addEventListener("change", () => { drawScene(performance.now()); updateHUD(); });
  });
  playBtn.addEventListener("click", () => {
    if (activeEp && curIdx >= activeEp.frames.length - 1) {
      curIdx = 0; blastTime = 0; dustParticles = []; blastTriggeredForKey = null;
    }
    playing = !playing;
    playBtn.textContent = playing ? "Pause" : "Play";
  });
  replayBtn.addEventListener("click", () => {
    curIdx = 0; blastTime = 0; dustParticles = []; blastTriggeredForKey = null;
    playing = true;
    playBtn.textContent = "Pause";
    drawScoreChart(); updateHUD();
  });
  camBtn.addEventListener("click", () => { camYaw = 0.52; camPitch = 0.28; camDist = 34; drawScene(performance.now()); });
  scrubber.addEventListener("input", e => {
    curIdx = parseInt(e.target.value, 10);
    playing = false;
    playBtn.textContent = "Play";
    drawScoreChart(); updateHUD();
  });

  sceneCanvas.addEventListener("mousedown", e => { isDragging = true; lastMX = e.clientX; lastMY = e.clientY; });
  window.addEventListener("mouseup", () => { isDragging = false; });
  window.addEventListener("mousemove", e => {
    if (!isDragging) return;
    camYaw += (e.clientX - lastMX) * 0.008;
    camPitch = Math.max(-0.12, Math.min(1.25, camPitch + (e.clientY - lastMY) * 0.008));
    lastMX = e.clientX; lastMY = e.clientY;
  });
  sceneCanvas.addEventListener("wheel", e => {
    e.preventDefault();
    camDist = Math.max(12, Math.min(68, camDist + e.deltaY * 0.03));
  }, { passive: false });

  fetch("data/rollouts.json")
    .then(r => r.json())
    .then(data => {
      payload = data;
      document.getElementById("policySourceBadge").textContent = `Policy: ${data.policy_source}`;
      loadSelection(true);
      renderBenchmarks();
      requestAnimationFrame(animate);
    })
    .catch(err => {
      document.getElementById("policySourceBadge").textContent = "Error loading web/data/rollouts.json";
      console.error(err);
    });
})();

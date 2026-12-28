// RL_stella 3D Lunar Spacecraft Showcase — Realistic Moon Surface, Craters & Distinct Landing Pads
(() => {
  const CHANNELS = ["x", "y", "vx", "vy", "θ", "ω", "fuel"];

  let payload = null;
  let activeEp = null;
  let ghostEp = null;
  let curIdx = 0;
  let playing = true;
  let lastTick = performance.now();

  // 3D Orbit Camera state (positive camPitch = elevated above lunar surface looking down)
  let camYaw = 0.38;
  let camPitch = 0.36;
  let camDist = 18;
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
    v = rotX(v, -camPitch);
    const zCam = v[2] + camDist;
    if (zCam < 0.8) return null;
    const fov = Math.min(w, h) * 1.2;
    return {
      x: w * 0.5 + (v[0] * fov) / zCam + shakeX,
      y: h * 0.56 - (v[1] * fov) / zCam + shakeY,
      z: zCam,
      scale: fov / zCam,
    };
  }

  function shadeRgb(r, g, b, factor) {
    const cr = Math.min(255, Math.max(0, Math.round(r * factor)));
    const cg = Math.min(255, Math.max(0, Math.round(g * factor)));
    const cb = Math.min(255, Math.max(0, Math.round(b * factor)));
    return `rgb(${cr},${cg},${cb})`;
  }

  function shadeHex(hex, factor) {
    const n = parseInt(hex.replace("#", ""), 16);
    return shadeRgb((n >> 16) & 255, (n >> 8) & 255, n & 255, factor);
  }

  // ---------- Lunar Terrain Height Lookup ----------
  function terrainHeightAt(x, z = 0) {
    const ter = payload?.terrain;
    if (!ter || !ter.xs || !ter.xs.length) return 0;
    const xs = ter.xs;
    const ys = ter.ys;
    let h = 0;
    if (x <= xs[0]) h = ys[0];
    else if (x >= xs[xs.length - 1]) h = ys[xs.length - 1];
    else {
      const step = xs[1] - xs[0];
      const idx = Math.min(xs.length - 2, Math.max(0, Math.floor((x - xs[0]) / step)));
      const frac = (x - xs[idx]) / step;
      h = ys[idx] * (1 - frac) + ys[idx + 1] * frac;
    }

    if (Math.abs(z) > 0.05) {
      // Natural uneven rocky regolith bumps across the entire Moon surface
      h += 0.44 * Math.sin(z * 0.35 + x * 0.22)
        + 0.22 * Math.cos(x * 0.72 - z * 0.55)
        + 0.10 * Math.sin(x * 2.1 + z * 1.7);
      for (const c of ter.craters || []) {
        const dist = Math.hypot(x - c.cx, z - c.cz);
        if (dist < c.radius * 1.45) {
          const u = dist / c.radius;
          if (u < 1.0) h -= c.depth * (1.0 - u * u);
          h += c.rim_height * Math.exp(-((u - 1.05) ** 2) / 0.055);
        }
      }
    }
    return h;
  }

  // ---------- Blast & Lunar Dust Particles ----------
  function spawnBlast(impactX, impactY) {
    blastParticles = [];
    blastTime = 0.001;
    for (let i = 0; i < 56; i++) {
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

    const gy = terrainHeightAt(frame.x, 0);
    const agl = frame.y - gy;
    if (!isTerminalCrash && playing && frame.thrust > 0.1 && agl < 5.0 && agl > 0.05) {
      for (let i = 0; i < 3; i++) {
        const ang = Math.random() * Math.PI * 2;
        const spd = 2.5 + Math.random() * 4.5 * frame.thrust;
        dustParticles.push({
          x: frame.x + (Math.random() - 0.5) * 0.6,
          y: gy + 0.12,
          z: (Math.random() - 0.5) * 0.6,
          vx: Math.cos(ang) * spd,
          vy: 0.35 + Math.random() * 1.1,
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

  // ---------- 3D Pad & Landmark Helpers ----------
  function addCircleRing(drawItems, cx, cy, cz, radius, segs, color, lineW, target, w, h, shakeX, shakeY) {
    for (let k = 0; k < segs; k++) {
      const a1 = (k / segs) * Math.PI * 2;
      const a2 = ((k + 1) / segs) * Math.PI * 2;
      const pa = project([cx + radius * Math.cos(a1), cy, cz + radius * Math.sin(a1)], target, w, h, shakeX, shakeY);
      const pb = project([cx + radius * Math.cos(a2), cy, cz + radius * Math.sin(a2)], target, w, h, shakeX, shakeY);
      if (pa && pb) drawItems.push({ kind: "line", z: (pa.z + pb.z) / 2 - 0.12, pa, pb, color, w: lineW });
    }
  }

  function add3DExtrudedPolygon(drawItems, ringXZ, yBot, yTop, topCol, sideHex, strokeCol, target, w, h, shakeX, shakeY) {
    const n = ringXZ.length;
    const topPts = ringXZ.map(([x, z]) => project([x, yTop, z], target, w, h, shakeX, shakeY));
    const botPts = ringXZ.map(([x, z]) => project([x, yBot, z], target, w, h, shakeX, shakeY));
    if (topPts.some(p => !p) || botPts.some(p => !p)) return;

    const topZ = topPts.reduce((s, p) => s + p.z, 0) / n;
    drawItems.push({ kind: "poly", z: topZ - 0.08, proj: topPts, color: topCol, stroke: strokeCol, alpha: 1 });

    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const sideProj = [botPts[i], botPts[j], topPts[j], topPts[i]];
      const sz = sideProj.reduce((s, p) => s + p.z, 0) / 4;
      const light = 0.55 + 0.35 * Math.cos((i / n) * Math.PI * 2 - 0.8);
      drawItems.push({ kind: "poly", z: sz - 0.05, proj: sideProj, color: shadeHex(sideHex, light), stroke: strokeCol, alpha: 1 });
    }
  }

  function addBoulder(drawItems, bx, bz, rad, target, w, h, shakeX, shakeY) {
    const by = terrainHeightAt(bx, bz) - 0.05;
    const base = [
      [bx - rad, by, bz - rad * 0.4],
      [bx + rad * 0.8, by, bz - rad * 0.7],
      [bx + rad, by, bz + rad * 0.6],
      [bx - rad * 0.5, by, bz + rad],
    ];
    const apex = [bx + rad * 0.1, by + rad * 1.15, bz];
    const faces = [
      [base[0], base[1], apex, 0.95],
      [base[1], base[2], apex, 0.70],
      [base[2], base[3], apex, 0.50],
      [base[3], base[0], apex, 0.82],
    ];
    for (const [p1, p2, p3, light] of faces) {
      const proj = [p1, p2, p3].map(p => project(p, target, w, h, shakeX, shakeY));
      if (proj.some(p => !p)) continue;
      const zAvg = proj.reduce((s, p) => s + p.z, 0) / 3;
      drawItems.push({ kind: "poly", z: zAvg, proj, color: shadeRgb(118, 122, 130, light), stroke: "rgba(30,41,59,0.5)", alpha: 1 });
    }
  }

  function addTerrainLine(drawItems, x1, z1, x2, z2, steps, color, lineW, target, w, h, shakeX, shakeY) {
    for (let i = 0; i < steps; i++) {
      const t1 = i / steps, t2 = (i + 1) / steps;
      const ax = x1 + (x2 - x1) * t1, az = z1 + (z2 - z1) * t1;
      const bx = x1 + (x2 - x1) * t2, bz = z1 + (z2 - z1) * t2;
      const pa = project([ax, terrainHeightAt(ax, az) + 0.05, az], target, w, h, shakeX, shakeY);
      const pb = project([bx, terrainHeightAt(bx, bz) + 0.05, bz], target, w, h, shakeX, shakeY);
      if (pa && pb) drawItems.push({ kind: "line", z: (pa.z + pb.z) / 2 - 0.12, pa, pb, color, w: lineW });
    }
  }

  function buildDistinctLandingPad(drawItems, site, isTarget, animTime, target, w, h, shakeX, shakeY) {
    const sx = site.target_x, hw = site.pad_half_width;
    const accent = isTarget ? "#38bdf8" : "#94a3b8";

    // Terrain-hugging target perimeter (no plain flat artificial pad — follows every bump and dip!)
    const segs = 20;
    for (let k = 0; k < segs; k++) {
      const a1 = (k / segs) * Math.PI * 2;
      const a2 = ((k + 1) / segs) * Math.PI * 2;
      const x1 = sx + hw * Math.cos(a1), z1 = hw * Math.sin(a1);
      const x2 = sx + hw * Math.cos(a2), z2 = hw * Math.sin(a2);
      const pa = project([x1, terrainHeightAt(x1, z1) + 0.06, z1], target, w, h, shakeX, shakeY);
      const pb = project([x2, terrainHeightAt(x2, z2) + 0.06, z2], target, w, h, shakeX, shakeY);
      if (pa && pb) drawItems.push({ kind: "line", z: (pa.z + pb.z) / 2 - 0.14, pa, pb, color: accent, w: isTarget ? 2.2 : 1.3 });
    }

    // Terrain-conforming laser crosshair right on the uneven lunar dirt
    addTerrainLine(drawItems, sx - hw * 0.75, 0, sx + hw * 0.75, 0, 8, isTarget ? "rgba(56,189,248,0.85)" : "rgba(148,163,184,0.4)", 1.6, target, w, h, shakeX, shakeY);
    addTerrainLine(drawItems, sx, -hw * 0.75, sx, hw * 0.75, 8, isTarget ? "rgba(56,189,248,0.85)" : "rgba(148,163,184,0.4)", 1.6, target, w, h, shakeX, shakeY);

    // Rocks & pebbles scattered directly around the rugged landing zone ("ubad-khabad")
    const rockOffsets = [
      [-1.9, 1.5, 0.24], [1.6, -1.7, 0.28], [-2.1, -1.4, 0.22], [2.2, 1.3, 0.26],
      [-3.0, 0.7, 0.42], [2.9, -0.9, 0.38], [0.9, 2.7, 0.35], [-1.1, -2.8, 0.36],
    ];
    for (const [rx, rz, rr] of rockOffsets) {
      addBoulder(drawItems, sx + rx, rz, rr, target, w, h, shakeX, shakeY);
    }

    // Site-specific 3D landmarks anchored onto the uneven surface
    if (site.site_id === "mare_alpha") {
      const lx = sx + 4.8, lz = -3.6, ly = terrainHeightAt(lx, lz);
      const hab = [[lx - 1.1, lz - 0.8], [lx + 1.1, lz - 0.8], [lx + 1.1, lz + 0.8], [lx - 1.1, lz + 0.8]];
      add3DExtrudedPolygon(drawItems, hab, ly - 0.2, ly + 1.4, "#e2e8f0", "#cbd5e1", "#64748b", target, w, h, shakeX, shakeY);
      const wing = [[lx + 1.1, lz - 0.45], [lx + 2.8, lz - 0.45], [lx + 2.8, lz + 0.45], [lx + 1.1, lz + 0.45]];
      add3DExtrudedPolygon(drawItems, wing, ly + 1.1, ly + 1.17, "#1d4ed8", "#1e3a8a", "#93c5fd", target, w, h, shakeX, shakeY);
    } else if (site.site_id === "crater_beta") {
      addBoulder(drawItems, sx + 4.1, 2.6, 0.95, target, w, h, shakeX, shakeY);
      addBoulder(drawItems, sx - 4.2, -2.9, 1.15, target, w, h, shakeX, shakeY);
      addBoulder(drawItems, sx + 4.9, -2.3, 0.75, target, w, h, shakeX, shakeY);
    } else if (site.site_id === "valley_gamma") {
      const tx = sx - 4.5, tz = -3.4, ty = terrainHeightAt(tx, tz);
      const top = project([tx, ty + 4.8, tz], target, w, h, shakeX, shakeY);
      for (const [ox, oz] of [[-0.55, -0.55], [0.55, -0.55], [0.55, 0.55], [-0.55, 0.55]]) {
        const bp = project([tx + ox, ty - 0.2, tz + oz], target, w, h, shakeX, shakeY);
        if (bp && top) drawItems.push({ kind: "line", z: top.z, pa: bp, pb: top, color: "#cbd5e1", w: 2.0 });
      }
      if (top) {
        const strobe = Math.sin(animTime * 6) > 0 ? "#ef4444" : "#f59e0b";
        drawItems.push({ kind: "beacon", z: top.z - 0.08, p: top, color: strobe, r: 4.5 });
      }
    } else if (site.site_id === "polar_delta") {
      const dxp = sx + 4.2, dzp = 3.1, dyp = terrainHeightAt(dxp, dzp);
      const rigBase = [[dxp - 0.6, dzp - 0.6], [dxp + 0.6, dzp - 0.6], [dxp + 0.6, dzp + 0.6], [dxp - 0.6, dzp + 0.6]];
      add3DExtrudedPolygon(drawItems, rigBase, dyp - 0.2, dyp + 0.8, "#f59e0b", "#b45309", "#fde68a", target, w, h, shakeX, shakeY);
      const pa = project([dxp, dyp + 0.8, dzp], target, w, h, shakeX, shakeY);
      const pb = project([dxp, dyp + 3.4, dzp], target, w, h, shakeX, shakeY);
      if (pa && pb) drawItems.push({ kind: "line", z: pa.z, pa, pb, color: "#cbd5e1", w: 3.0 });
    }

    // Four ground-planted strobe stakes following exact soil height
    for (let b = 0; b < 4; b++) {
      const a = (b / 4) * Math.PI * 2 + Math.PI / 4;
      const bx = sx + hw * 1.04 * Math.cos(a), bz = hw * 1.04 * Math.sin(a);
      const by = terrainHeightAt(bx, bz);
      const pTop = project([bx, by + 0.55, bz], target, w, h, shakeX, shakeY);
      const pBase = project([bx, by - 0.05, bz], target, w, h, shakeX, shakeY);
      if (pTop && pBase) {
        drawItems.push({ kind: "line", z: pBase.z - 0.1, pa: pBase, pb: pTop, color: "#94a3b8", w: 2.2 });
        const lit = isTarget && Math.sin(animTime * 5 + b) > -0.2;
        drawItems.push({ kind: "beacon", z: pTop.z - 0.12, p: pTop, color: lit ? accent : "#475569", r: isTarget ? 3.8 : 2.4 });
      }
    }
  }

  // ---------- 3D Lunar Surface, Craters, Rocks & Pads ----------
  function addMeshPatch(drawItems, x0, x1, dx, z0, z1, dz, target, w, h, shakeX, shakeY, skipCenter) {
    for (let x = x0; x < x1; x += dx) {
      for (let z = z0; z < z1; z += dz) {
        if (skipCenter && Math.abs(x + dx * 0.5 - skipCenter) < 18 && Math.abs(z + dz * 0.5) < 11) continue;
        const w1 = [x, terrainHeightAt(x, z), z];
        const w2 = [x + dx, terrainHeightAt(x + dx, z), z];
        const w3 = [x + dx, terrainHeightAt(x + dx, z + dz), z + dz];
        const w4 = [x, terrainHeightAt(x, z + dz), z + dz];
        const p1 = project(w1, target, w, h, shakeX, shakeY);
        const p2 = project(w2, target, w, h, shakeX, shakeY);
        const p3 = project(w3, target, w, h, shakeX, shakeY);
        const p4 = project(w4, target, w, h, shakeX, shakeY);
        if (!p1 || !p2 || !p3 || !p4) continue;
        // Skip foreground terrain slivers too close to camera lens so they never clip over the lander
        if (Math.min(p1.z, p2.z, p3.z, p4.z) < 5.0) continue;
        for (const [wa, wb, wc, pa, pb, pc] of [[w1, w2, w3, p1, p2, p3], [w1, w3, w4, p1, p3, p4]]) {
          const sx = (wb[1] - wa[1]) / dx;
          const sz = (wc[1] - wb[1]) / dz;
          const light = Math.max(0.22, Math.min(1.25, 0.72 - sx * 0.48 - sz * 0.24 + (wa[1] + wc[1]) * 0.03));
          drawItems.push({
            kind: "poly",
            z: (pa.z + pb.z + pc.z) / 3 + 0.6,
            proj: [pa, pb, pc],
            color: shadeRgb(138, 141, 148, light),
            stroke: shadeRgb(118, 122, 130, light * 0.94),
            alpha: 1.0,
          });
        }
      }
    }
  }

  function buildLunarEnvironment(drawItems, target, w, h, shakeX, shakeY, activeSiteId, animTime) {
    const ter = payload?.terrain;
    if (!ter) return;

    const frame = activeEp.frames[curIdx];
    const centerX = Math.round(frame.x / 1.5) * 1.5;
    const maxW = ter.xs ? ter.xs[ter.xs.length - 1] : 75;

    // Near high-detail mesh + wide coarse outer horizon mesh
    addMeshPatch(drawItems, Math.max(-maxW, centerX - 18), Math.min(maxW, centerX + 18), 1.4, -10.8, 10.8, 1.8, target, w, h, shakeX, shakeY, null);
    addMeshPatch(drawItems, Math.max(-maxW, centerX - 48), Math.min(maxW, centerX + 48), 4.0, -24.0, 24.0, 4.8, target, w, h, shakeX, shakeY, centerX);

    for (const c of ter.craters || []) {
      if (Math.abs(c.cx - centerX) > 46) continue;
      addCircleRing(drawItems, c.cx, terrainHeightAt(c.cx + c.radius, c.cz) + 0.06, c.cz, c.radius, 18, "rgba(226, 232, 240, 0.32)", 1.3, target, w, h, shakeX, shakeY);
      addBoulder(drawItems, c.cx - c.radius * 0.85, c.cz + c.radius * 0.55, 0.52, target, w, h, shakeX, shakeY);
      addBoulder(drawItems, c.cx + c.radius * 0.75, c.cz - c.radius * 0.65, 0.44, target, w, h, shakeX, shakeY);
    }

    for (const site of Object.values(ter.sites || {})) {
      if (Math.abs(site.target_x - centerX) > 48) continue;
      buildDistinctLandingPad(drawItems, site, site.site_id === activeSiteId, animTime, target, w, h, shakeX, shakeY);
    }
  }

  // ---------- 3D Spacecraft Model (Satellite Bus + Dish + Solar Wings + 4-Leg Landing Gear) ----------
  function buildSpacecraftPrimitives(frame, isTerminalCrash, gearDeployed) {
    const polys = [];
    const lines = [];

    const gy = terrainHeightAt(frame.x, 0);
    const agl = Math.max(0, frame.y - gy);
    const gearComp = isTerminalCrash ? 0.45 : (agl <= 0.20 ? 0.26 : 0.0);
    const scPos = [frame.x, frame.y + 1.85 - gearComp, 0];

    function toWorld(local) {
      const r = rotZ(local, frame.theta);
      return [r[0] + scPos[0], r[1] + scPos[1], r[2] + scPos[2]];
    }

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

    const dishPts = [];
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * Math.PI * 2;
      dishPts.push(toWorld([0.52 * Math.cos(ang), 1.32, 0.52 * Math.sin(ang)]));
    }
    polys.push({ pts: dishPts, color: "#eceff1", stroke: "#78909c" });
    lines.push({ a: toWorld([0, 0.85, 0]), b: toWorld([0, 1.32, 0]), color: "#90a4ae", w: 2.5 });
    lines.push({ a: toWorld([0, 1.32, 0]), b: toWorld([0, 1.65, 0]), color: frame.detected ? "#f59e0b" : "#38bdf8", w: 2.2 });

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

    const legAngles = [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75];
    const deploy = gearDeployed ? 1.0 : 0.14;
    const contactBlend = gearDeployed ? Math.max(0, Math.min(1, 1.0 - agl / 0.8)) : 0.0;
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

      // Per-leg telescopic ground contact on uneven ("ubad-khabad") lunar soil
      if (contactBlend > 0.01) {
        const soilY = terrainHeightAt(foot[0], foot[2]) + 0.03;
        const delta = Math.max(-0.95, Math.min(0.65, soilY - foot[1]));
        foot[1] += delta * contactBlend;
      }

      // Telescopic upper strut + shock absorber piston
      const knee = [
        hip[0] * 0.55 + foot[0] * 0.45,
        hip[1] * 0.55 + foot[1] * 0.45,
        hip[2] * 0.55 + foot[2] * 0.45,
      ];
      lines.push({ a: hip, b: knee, color: isTerminalCrash ? "#fca5a5" : "#e2e8f0", w: 3.6 });
      lines.push({ a: knee, b: foot, color: isTerminalCrash ? "#f87171" : "#94a3b8", w: 2.3 });
      lines.push({ a: mid, b: knee, color: "#64748b", w: 1.9 });

      // Terrain-tilted footpad sitting flush on uneven slope
      const slopeX = (terrainHeightAt(foot[0] + 0.25, foot[2]) - terrainHeightAt(foot[0] - 0.25, foot[2])) / 0.5;
      const slopeZ = (terrainHeightAt(foot[0], foot[2] + 0.25) - terrainHeightAt(foot[0], foot[2] - 0.25)) / 0.5;
      const padPts = [];
      for (let k = 0; k < 6; k++) {
        const pa = (k / 6) * Math.PI * 2;
        const ox = 0.30 * Math.cos(pa);
        const oz = 0.30 * Math.sin(pa);
        const oy = contactBlend * (ox * slopeX + oz * slopeZ);
        padPts.push([foot[0] + ox, foot[1] + oy, foot[2] + oz]);
      }
      polys.push({
        pts: padPts,
        color: isTerminalCrash ? "#ef4444" : "#cbd5e1",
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

    // Pitch-black airless lunar vacuum sky
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#010205");
    grad.addColorStop(1, "#090d16");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Crisp stars
    ctx.fillStyle = "rgba(255,255,255,0.65)";
    for (let i = 0; i < 80; i++) {
      const sx = ((i * 197) % 1000) / 1000 * w;
      const sy = ((i * 313) % 560) / 1000 * h;
      const sz = (i % 4 === 0 ? 1.8 : 1.1) * dpr;
      ctx.fillRect(sx, sy, sz, sz);
    }

    // Subtle distant Sun glow (left sky) matching lunar surface lighting direction
    const sunX = w * 0.14, sunY = h * 0.14;
    const sunGrad = ctx.createRadialGradient(sunX, sunY, 2 * dpr, sunX, sunY, 45 * dpr);
    sunGrad.addColorStop(0, "rgba(255,252,230,0.95)");
    sunGrad.addColorStop(0.18, "rgba(255,245,200,0.32)");
    sunGrad.addColorStop(1, "rgba(255,245,200,0)");
    ctx.fillStyle = sunGrad;
    ctx.beginPath();
    ctx.arc(sunX, sunY, 45 * dpr, 0, Math.PI * 2);
    ctx.fill();

    // Detailed Earthrise in right lunar sky (blue globe + cloud swirl + crescent shadow)
    const ex = w * 0.86, ey = h * 0.17, er = 24 * dpr;
    const earthGrad = ctx.createRadialGradient(ex - 7 * dpr, ey - 5 * dpr, 3 * dpr, ex, ey, er);
    earthGrad.addColorStop(0, "#93c5fd");
    earthGrad.addColorStop(0.55, "#2563eb");
    earthGrad.addColorStop(1, "#060d1f");
    ctx.fillStyle = earthGrad;
    ctx.beginPath();
    ctx.arc(ex, ey, er, 0, Math.PI * 2);
    ctx.fill();
    // Cloud bands
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    ctx.arc(ex - 3 * dpr, ey - 2 * dpr, er * 0.62, -0.7, 0.9);
    ctx.stroke();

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
      ? [frame.x * 0.72 + siteX * 0.28, Math.max(siteY + 1.8, frame.y * 0.52), 0]
      : [siteX, siteY + 4.5, 0];

    const drawItems = [];

    // Lunar surface, craters, and distinct 3D landing pads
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

    for (const dp of dustParticles) {
      const pp = project([dp.x, dp.y, dp.z], target, w, h, shakeX, shakeY);
      if (!pp) continue;
      drawItems.push({ kind: "particle", z: pp.z, pp, size: 0.38, color: "#cbd5e1", fade: Math.max(0, dp.life * 0.45) });
    }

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
  camBtn.addEventListener("click", () => { camYaw = 0.38; camPitch = 0.36; camDist = 18; drawScene(performance.now()); });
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
    camPitch = Math.max(0.10, Math.min(1.15, camPitch + (e.clientY - lastMY) * 0.008));
    lastMX = e.clientX; lastMY = e.clientY;
  });
  sceneCanvas.addEventListener("wheel", e => {
    e.preventDefault();
    camDist = Math.max(12, Math.min(95, camDist + e.deltaY * 0.03));
  }, { passive: false });

  fetch("data/rollouts.json?v=6")
    .then(r => r.json())
    .then(data => {
      payload = data;
      document.getElementById("policySourceBadge").textContent = `Policy: ${data.policy_source}`;
      const params = new URLSearchParams(window.location.search);
      if (params.has("site")) siteSelect.value = params.get("site");
      if (params.has("arm")) armSelect.value = params.get("arm");
      if (params.has("fault")) faultSelect.value = params.get("fault");
      if (params.has("stage")) stageSelect.value = params.get("stage");
      if (params.has("yaw")) camYaw = parseFloat(params.get("yaw"));
      if (params.has("pitch")) camPitch = parseFloat(params.get("pitch"));
      if (params.has("dist")) camDist = parseFloat(params.get("dist"));
      loadSelection(true);
      if (params.get("frame") === "end" && activeEp?.frames?.length) {
        curIdx = activeEp.frames.length - 1;
        playing = false;
        playBtn.textContent = "Play";
        const f = activeEp.frames[curIdx];
        if (activeEp.verdict.outcome === "crashed" || activeEp.verdict.outcome === "out_of_bounds") {
          blastTriggeredForKey = `${stageSelect.value}-${siteSelect.value}-${armSelect.value}-${faultSelect.value}`;
          spawnBlast(f.x, f.y);
          for (let i = 0; i < 12; i++) stepParticles(0.03, f, true);
        }
        drawScoreChart();
        drawScene(performance.now());
        updateHUD();
      }
      renderBenchmarks();
      requestAnimationFrame(animate);
    })
    .catch(err => {
      document.getElementById("policySourceBadge").textContent = "Error loading web/data/rollouts.json";
      console.error(err);
    });
})();

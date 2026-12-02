// Slingshot Courier physics, a line-for-line port of cleanjepa/envs/slingshot.py (step, gravity,
// success). Layout sampling uses its own seeded generator with the same placement rules.
// Works in the browser (global `SlingshotPhysics`) and in Node (module.exports) for parity tests.
(function (root) {
  "use strict";

  const C = {
    THRUST: 0.0015,
    MAX_SPEED: 0.04,
    WALL: 0.03,
    SHIP_RADIUS: 0.025,
    GRAVITY: 0.6,
    START_SPEED: 0.008,
    TARGET_RADIUS: 0.05,
    SUCCESS_DISTANCE: 0.04,
    SUCCESS_SPEED: 0.004,
    FRAMESKIP: 5,
    MAX_PLANETS: 2,
    MAX_ASTEROIDS: 5,
    NUM_STARS: 28,
    BUDGET_STEPS: 200, // 40 macro steps, the same budget as recipes/eval_slingshot.py
  };

  // mulberry32: a small deterministic generator, so a mission number always gives the same layout.
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function place(rand, placed, radius, margin) {
    const lo = C.WALL + radius;
    let x = 0.5, y = 0.5;
    for (let i = 0; i < 64; i++) {
      x = lo + rand() * (1 - 2 * lo);
      y = lo + rand() * (1 - 2 * lo);
      let ok = true;
      for (const o of placed) {
        if (o.r > 0 && Math.hypot(x - o.x, y - o.y) < o.r + radius + margin) { ok = false; break; }
      }
      if (ok) break;
    }
    return { x, y };
  }

  function sampleLayout(level, seed) {
    const rand = rng(seed);
    const target = place(rand, [], C.TARGET_RADIUS, 0);
    const placed = [{ x: target.x, y: target.y, r: C.TARGET_RADIUS }];
    const planets = [];
    const nPlanets = level >= 2 ? 1 + (rand() < 0.5 ? 1 : 0) : 0;
    for (let i = 0; i < nPlanets; i++) {
      const r = 0.06 + 0.04 * rand();
      const p = place(rand, placed, r, 0.08);
      planets.push({ x: p.x, y: p.y, r });
      placed.push({ x: p.x, y: p.y, r });
    }
    const asteroids = [];
    const nAst = level >= 3 ? 3 + Math.floor(rand() * (C.MAX_ASTEROIDS - 2)) : 0;
    for (let i = 0; i < nAst; i++) {
      const r = 0.03 + 0.02 * rand();
      const p = place(rand, placed, r, 0.06);
      asteroids.push({ x: p.x, y: p.y, r, spin: rand() * Math.PI * 2 });
      placed.push({ x: p.x, y: p.y, r });
    }
    const stars = [];
    for (let i = 0; i < C.NUM_STARS; i++) stars.push({ x: rand(), y: rand(), phase: rand() * 6.283 });
    const blockers = planets.concat(asteroids).concat([{ x: target.x, y: target.y, r: 0.3 - C.SHIP_RADIUS }]);
    const start = place(rand, blockers, C.SHIP_RADIUS, 0.05);
    const angle = rand() * Math.PI * 2;
    const speed = rand() * C.START_SPEED;
    return {
      level, seed, target, planets, asteroids, stars,
      start: { x: start.x, y: start.y, vx: speed * Math.cos(angle), vy: speed * Math.sin(angle) },
    };
  }

  function gravity(x, y, planets) {
    let gx = 0, gy = 0;
    for (const p of planets) {
      const dx = p.x - x, dy = p.y - y;
      const gm = C.GRAVITY * C.THRUST * p.r * p.r;
      const denom = Math.pow(Math.max(dx * dx + dy * dy + p.r * p.r, 1e-8), 1.5);
      gx += (gm / denom) * dx;
      gy += (gm / denom) * dy;
    }
    return [gx, gy];
  }

  // One physics step. state: {x, y, vx, vy, crashed}; ax, ay: thrust, clipped to the unit disc.
  function step(state, layout, ax, ay) {
    if (state.crashed) return { x: state.x, y: state.y, vx: 0, vy: 0, crashed: true };
    const n = Math.max(Math.hypot(ax, ay), 1);
    ax /= n; ay /= n;
    const g = gravity(state.x, state.y, layout.planets);
    let vx = state.vx + C.THRUST * ax + g[0];
    let vy = state.vy + C.THRUST * ay + g[1];
    const s = Math.max(Math.hypot(vx, vy), C.MAX_SPEED) / C.MAX_SPEED;
    vx /= s; vy /= s;
    let x = state.x + vx, y = state.y + vy;
    if (x < C.WALL || x > 1 - C.WALL) { vx = 0; x = Math.min(Math.max(x, C.WALL), 1 - C.WALL); }
    if (y < C.WALL || y > 1 - C.WALL) { vy = 0; y = Math.min(Math.max(y, C.WALL), 1 - C.WALL); }
    let crashed = false;
    for (const o of layout.planets.concat(layout.asteroids)) {
      if (o.r > 0 && Math.hypot(x - o.x, y - o.y) < o.r + 0.5 * C.SHIP_RADIUS) crashed = true;
    }
    if (crashed) return { x, y, vx: 0, vy: 0, crashed: true };
    return { x, y, vx, vy, crashed: false };
  }

  function isSuccess(state, layout) {
    return !state.crashed &&
      Math.hypot(state.x - layout.target.x, state.y - layout.target.y) < C.SUCCESS_DISTANCE &&
      Math.hypot(state.vx, state.vy) < C.SUCCESS_SPEED;
  }

  const api = { C, rng, sampleLayout, gravity, step, isSuccess };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SlingshotPhysics = api;
})(typeof self !== "undefined" ? self : this);

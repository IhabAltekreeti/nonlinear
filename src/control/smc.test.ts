import test from 'node:test';
import assert from 'node:assert/strict';
import {
  calculateSlidingSurface,
  calculateConsensusCoupling,
  calculateDragCompensation,
  smoothSat,
  calculateSMC,
  calculateSuperTwistingSMC,
  updateNonlinearDisturbanceObserver,
  calculatePD,
  calculateAgentRepulsion,
  calculateObstacleRepulsion,
  calculateLyapunov,
  calculateChatteringStep,
  runHeadlessSwarmBenchmark,
  vecLength,
  vecClamp,
} from './smc.ts';

test('Sliding surface calculation s = de + lambda * e + consensus', () => {
  const e = { x: 5, y: -3 };
  const de = { x: 2, y: 1 };
  const lambda = 2.0;
  const s = calculateSlidingSurface(e, de, lambda, { x: 1.5, y: -0.5 });
  assert.equal(s.x, 2 + 2.0 * 5 + 1.5);
  assert.equal(s.y, 1 + 2.0 * -3 - 0.5);
});

test('Laplacian consensus coupling couples nearby agents only within commRadius', () => {
  const positions = [
    { x: 0, y: 0 },
    { x: 100, y: 0 },
    { x: 400, y: 0 }, // outside 220m range
  ];
  const errors = [
    { x: 10, y: 0 },
    { x: 4, y: -2 },
    { x: 100, y: 100 },
  ];
  const active = [true, true, true];
  const c = calculateConsensusCoupling(0, positions, errors, active, 220, 0.5);
  assert.equal(c.x, 0.5 * (10 - 4)); // 3
  assert.equal(c.y, 0.5 * (0 - -2)); // 1
});

test('smoothSat evaluates sign and tanh correctly', () => {
  assert.equal(smoothSat(10, 15, 'sign'), 1);
  assert.equal(smoothSat(-10, 15, 'sign'), -1);
  assert.equal(smoothSat(0, 15, 'sign'), 0);

  const tanhVal = smoothSat(0, 15, 'tanh');
  assert.equal(tanhVal, 0);

  const tanhHigh = smoothSat(15, 15, 'tanh');
  assert.ok(Math.abs(tanhHigh - Math.tanh(1)) < 0.0001);
});

test('calculateSMC computes robust discontinuous, drag-compensated, and NDO control', () => {
  const e = { x: 10, y: 0 };
  const de = { x: 0, y: 0 };
  const s = calculateSlidingSurface(e, de, 2.0); // s.x = 20
  const uSign = calculateSMC(e, de, s, 2.0, 100, 15, 'sign', 350);
  assert.equal(uSign.x, -100);
  assert.equal(uSign.y, 0);

  const dragComp = calculateDragCompensation({ x: 100, y: 0 }, 0.0075); // 75
  const uComp = calculateSMC(e, de, s, 2.0, 100, 15, 'tanh', 350, dragComp, { x: 20, y: 0 });
  assert.ok(uComp.x < 0);
  assert.ok(Math.abs(uComp.x) <= 350);
});

test('2nd-Order Super-Twisting SMC integrates z_state smoothly and clamps effort', () => {
  const de = { x: 0, y: 0 };
  const s = { x: 16, y: 0 };
  const z0 = { x: 0, y: 0 };
  const step1 = calculateSuperTwistingSMC(de, s, z0, 0.016, 2.0, 25, 120, 350);
  // sqrt(16) = 4 -> -25*4 = -100, nextZx = -120 * 0.016 = -1.92
  assert.ok(step1.u.x < -100);
  assert.ok(step1.nextZ.x < 0);
  assert.equal(step1.u.y, 0);
});

test('Nonlinear Disturbance Observer converges toward constant matched disturbance', () => {
  let v = { x: 0, y: 0 };
  let zObs = { x: 0, y: 0 };
  const dt = 0.016;
  const trueDist = { x: 45, y: -30 };
  let dHat = { x: 0, y: 0 };

  for (let k = 0; k < 180; k++) {
    const u = { x: 0, y: 0 };
    const obs = updateNonlinearDisturbanceObserver(v, u, { x: 0, y: 0 }, 0.0075, zObs, dt, 6.0, 200);
    zObs = obs.nextZObs;
    dHat = obs.dHat;
    const spd = vecLength(v);
    const ax = u.x + trueDist.x - 0.0075 * spd * v.x;
    const ay = u.y + trueDist.y - 0.0075 * spd * v.y;
    v = { x: v.x + ax * dt, y: v.y + ay * dt };
  }

  assert.ok(Math.abs(dHat.x - trueDist.x) < 2.0, `Expected dHat.x ~ 45, got ${dHat.x}`);
  assert.ok(Math.abs(dHat.y - trueDist.y) < 2.0, `Expected dHat.y ~ -30, got ${dHat.y}`);
});

test('calculatePD computes proportional derivative effort', () => {
  const e = { x: 5, y: -2 };
  const de = { x: 1, y: 0 };
  const u = calculatePD(e, de, 4.0, 2.0, 350);
  assert.equal(u.x, -22);
  assert.equal(u.y, 8);
});

test('Nonlinear APF agent collision repulsion activates only within safe distance', () => {
  const posA = { x: 100, y: 100 };
  const posBFar = { x: 200, y: 100 };
  const fZero = calculateAgentRepulsion(posA, posBFar, 65);
  assert.equal(fZero.x, 0);
  assert.equal(fZero.y, 0);

  const posBClose = { x: 130, y: 100 };
  const fRep = calculateAgentRepulsion(posA, posBClose, 65);
  assert.ok(fRep.x < 0, 'Agent A should be pushed to the left away from B');
  assert.equal(fRep.y, 0);
});

test('Nonlinear APF obstacle repulsion includes tangential vortex curl matrix', () => {
  const pos = { x: 300, y: 250 };
  const obsPos = { x: 300, y: 300 }; // radial vector points -Y
  const obsRadius = 40;
  const buffer = 30;
  const fRadial = calculateObstacleRepulsion(pos, obsPos, obsRadius, buffer, 18000, 0);
  assert.ok(fRadial.y < 0);
  assert.equal(fRadial.x, 0);

  const fVortex = calculateObstacleRepulsion(pos, obsPos, obsRadius, buffer, 18000, 0.25);
  assert.ok(fVortex.y < 0);
  assert.ok(fVortex.x > 0, 'Vortex matrix [0 -1; 1 0] rotates -Y radial vector into +X tangential glide');
});

test('Lyapunov function V(t) and Chattering step are valid', () => {
  assert.equal(calculateLyapunov({ x: 0, y: 0 }, { x: 0, y: 0 }), 0);
  const v = calculateLyapunov({ x: 4, y: 3 }, { x: 2, y: 1 }, 0.1);
  assert.equal(v, 12.75);

  const chat = calculateChatteringStep({ x: 175, y: 0 }, { x: -175, y: 0 }, 350);
  assert.equal(chat, 1.0);
});

test('Headless swarm benchmark shows STA-SMC reduces chattering vs sign and improves tracking vs PD', () => {
  const resPd = runHeadlessSwarmBenchmark('pd');
  const resSign = runHeadlessSwarmBenchmark('smc_sign');
  const resTanh = runHeadlessSwarmBenchmark('smc_tanh');
  const resSta = runHeadlessSwarmBenchmark('sta_smc');

  assert.ok(resSta.meanErrorM < resPd.meanErrorM, 'STA-SMC must outperform PD on mean error');
  assert.ok(resTanh.chatteringIndex < resSign.chatteringIndex, 'tanh must reduce chattering vs sign');
  assert.ok(resSta.chatteringIndex < resSign.chatteringIndex, 'STA-SMC must drastically reduce chattering vs sign');
  assert.ok(resSta.iae < resPd.iae, 'STA-SMC must achieve lower IAE than PD');
});

test('vecClamp restricts max magnitude', () => {
  const v = { x: 300, y: 400 };
  const clamped = vecClamp(v, 250);
  assert.equal(vecLength(clamped), 250);
  assert.equal(clamped.x, 150);
  assert.equal(clamped.y, 200);
});

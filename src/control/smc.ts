export interface Vector2D {
  x: number;
  y: number;
}

export function vecLength(v: Vector2D): number {
  return Math.hypot(v.x, v.y);
}

export function vecSub(a: Vector2D, b: Vector2D): Vector2D {
  return { x: a.x - b.x, y: a.y - b.y };
}

export function vecAdd(a: Vector2D, b: Vector2D): Vector2D {
  return { x: a.x + b.x, y: a.y + b.y };
}

export function vecScale(v: Vector2D, s: number): Vector2D {
  return { x: v.x * s, y: v.y * s };
}

export function vecClamp(v: Vector2D, maxLen: number): Vector2D {
  const len = vecLength(v);
  if (len > maxLen && len > 0) {
    const factor = maxLen / len;
    return { x: v.x * factor, y: v.y * factor };
  }
  return { x: v.x, y: v.y };
}

/**
 * Laplacian Consensus Coupling Term:
 * gamma * sum_{j != i} a_ij * (e_i - e_j), where a_ij = 1 if ||p_i - p_j|| <= R_comm
 */
export function calculateConsensusCoupling(
  agentIdx: number,
  positions: Vector2D[],
  errors: Vector2D[],
  activeMask: boolean[],
  commRadius: number = 220,
  gamma: number = 0.45
): Vector2D {
  if (gamma <= 0) return { x: 0, y: 0 };
  const pI = positions[agentIdx];
  const eI = errors[agentIdx];
  let cx = 0;
  let cy = 0;
  for (let j = 0; j < positions.length; j++) {
    if (j === agentIdx || !activeMask[j]) continue;
    const dist = Math.hypot(pI.x - positions[j].x, pI.y - positions[j].y);
    if (dist <= commRadius) {
      cx += eI.x - errors[j].x;
      cy += eI.y - errors[j].y;
    }
  }
  return { x: gamma * cx, y: gamma * cy };
}

/**
 * Sliding Surface:
 * s_i = de_i + lambda * e_i + consensusTerm
 */
export function calculateSlidingSurface(
  e: Vector2D,
  de: Vector2D,
  lambda: number = 2.0,
  consensus: Vector2D = { x: 0, y: 0 }
): Vector2D {
  return {
    x: de.x + lambda * e.x + consensus.x,
    y: de.y + lambda * e.y + consensus.y,
  };
}

/**
 * Smoothing function: sign(s) vs tanh(s / phi)
 */
export function smoothSat(val: number, phi: number, mode: 'sign' | 'tanh'): number {
  if (mode === 'sign') {
    if (Math.abs(val) < 0.0001) return 0;
    return Math.sign(val);
  }
  return Math.tanh(val / Math.max(phi, 0.001));
}

/**
 * Aerodynamic Quadratic Drag Compensation (Feedback Linearization):
 * + c_d * ||v_i|| * v_i
 */
export function calculateDragCompensation(v: Vector2D, dragCoeff: number): Vector2D {
  const speed = vecLength(v);
  return {
    x: dragCoeff * speed * v.x,
    y: dragCoeff * speed * v.y,
  };
}

/**
 * 1st-Order Nonlinear Sliding Mode Control (SMC) Law:
 * u_smc = -lambda * de_i + c_d * ||v_i|| * v_i - d_hat - K_smc * sat(s_i / phi)
 */
export function calculateSMC(
  e: Vector2D,
  de: Vector2D,
  s: Vector2D,
  lambda: number,
  K_smc: number,
  phi: number,
  smoothingMode: 'sign' | 'tanh',
  maxEffort: number = 350,
  dragComp: Vector2D = { x: 0, y: 0 },
  distEst: Vector2D = { x: 0, y: 0 }
): Vector2D {
  let ux = -lambda * de.x + dragComp.x - distEst.x - K_smc * smoothSat(s.x, phi, smoothingMode);
  let uy = -lambda * de.y + dragComp.y - distEst.y - K_smc * smoothSat(s.y, phi, smoothingMode);
  if (Math.abs(ux) < 1e-9) ux = 0;
  if (Math.abs(uy) < 1e-9) uy = 0;
  return vecClamp({ x: ux, y: uy }, maxEffort);
}

/**
 * 2nd-Order Super-Twisting Sliding Mode Control (STA-SMC):
 * u_sta = -lambda * de_i + c_d * ||v_i|| * v_i - d_hat - k1 * |s_i|^(1/2) * sign(s_i) + z_i
 * dz_i/dt = -k2 * sign(s_i)
 * Continuous control signal with finite-time convergence and zero steady-state boundary bias.
 */
export function calculateSuperTwistingSMC(
  de: Vector2D,
  s: Vector2D,
  zState: Vector2D,
  dt: number,
  lambda: number,
  k1: number,
  k2: number,
  maxEffort: number = 350,
  dragComp: Vector2D = { x: 0, y: 0 },
  distEst: Vector2D = { x: 0, y: 0 }
): { u: Vector2D; nextZ: Vector2D } {
  // Smooth micro-deadzone (eps = 0.05) avoids numerical zero-crossing jitter in Euler step
  const sgnX = Math.abs(s.x) < 0.05 ? s.x / 0.05 : Math.sign(s.x);
  const sgnY = Math.abs(s.y) < 0.05 ? s.y / 0.05 : Math.sign(s.y);

  const zLimit = maxEffort * 0.75;
  const nextZx = Math.max(-zLimit, Math.min(zLimit, zState.x - k2 * sgnX * dt));
  const nextZy = Math.max(-zLimit, Math.min(zLimit, zState.y - k2 * sgnY * dt));

  let ux =
    -lambda * de.x +
    dragComp.x -
    distEst.x -
    k1 * Math.sqrt(Math.abs(s.x)) * sgnX +
    nextZx;
  let uy =
    -lambda * de.y +
    dragComp.y -
    distEst.y -
    k1 * Math.sqrt(Math.abs(s.y)) * sgnY +
    nextZy;

  if (Math.abs(ux) < 1e-9) ux = 0;
  if (Math.abs(uy) < 1e-9) uy = 0;

  return {
    u: vecClamp({ x: ux, y: uy }, maxEffort),
    nextZ: { x: nextZx, y: nextZy },
  };
}

/**
 * Nonlinear Disturbance Observer (NDO):
 * d_hat = z_d + L_obs * v
 * dz_d/dt = -L_obs * (u + F_rep - c_d * ||v|| * v + d_hat)
 */
export function updateNonlinearDisturbanceObserver(
  v: Vector2D,
  uApplied: Vector2D,
  fRep: Vector2D,
  dragCoeff: number,
  zObs: Vector2D,
  dt: number,
  Lobs: number = 4.5,
  maxDistBound: number = 220
): { dHat: Vector2D; nextZObs: Vector2D } {
  const speed = vecLength(v);
  const dragX = -dragCoeff * speed * v.x;
  const dragY = -dragCoeff * speed * v.y;

  const rawDHatX = zObs.x + Lobs * v.x;
  const rawDHatY = zObs.y + Lobs * v.y;
  const dHat = vecClamp({ x: rawDHatX, y: rawDHatY }, maxDistBound);

  const dzX = -Lobs * (uApplied.x + fRep.x + dragX + dHat.x);
  const dzY = -Lobs * (uApplied.y + fRep.y + dragY + dHat.y);

  const nextZObs = vecClamp(
    {
      x: zObs.x + dzX * dt,
      y: zObs.y + dzY * dt,
    },
    maxDistBound + Lobs * 350
  );

  return { dHat, nextZObs };
}

/**
 * Classical Linear PD Control Law:
 * u_pd = -Kp * e_i - Kd * de_i
 */
export function calculatePD(
  e: Vector2D,
  de: Vector2D,
  Kp: number = 4.0,
  Kd: number = 3.0,
  maxEffort: number = 350
): Vector2D {
  const ux = -Kp * e.x - Kd * de.x;
  const uy = -Kp * e.y - Kd * de.y;
  return vecClamp({ x: ux, y: uy }, maxEffort);
}

/**
 * Nonlinear APF: Inter-agent collision avoidance
 * Force pushes posA away from posB if distance < safeDistance
 */
export function calculateAgentRepulsion(
  posA: Vector2D,
  posB: Vector2D,
  safeDist: number = 65,
  kRep: number = 4000
): Vector2D {
  const diff = vecSub(posA, posB);
  const dist = vecLength(diff);
  if (dist < 0.001 || dist >= safeDist) {
    return { x: 0, y: 0 };
  }
  const repFactor = kRep * (1 / dist - 1 / safeDist) * (1 / (dist * dist));
  const normX = diff.x / dist;
  const normY = diff.y / dist;
  return {
    x: normX * Math.min(repFactor, 900),
    y: normY * Math.min(repFactor, 900),
  };
}

/**
 * Nonlinear APF: SAM Radar Obstacle Repulsion + Tangential Vortex Matrix
 * F_total = F_radial + kappa_tan * [0 -1; 1 0] * F_radial
 */
export function calculateObstacleRepulsion(
  pos: Vector2D,
  obsPos: Vector2D,
  obsRadius: number,
  buffer: number = 45,
  kObs: number = 18000,
  kappaTan: number = 0
): Vector2D {
  const diff = vecSub(pos, obsPos);
  const dist = vecLength(diff);
  const influenceDist = obsRadius + buffer;
  if (dist >= influenceDist || dist < 0.001) {
    return { x: 0, y: 0 };
  }
  const normX = diff.x / dist;
  const normY = diff.y / dist;

  let radX = 0;
  let radY = 0;
  if (dist < obsRadius) {
    const penFactor = Math.min(1800, 850 * (1 + (obsRadius - dist) / obsRadius));
    radX = normX * penFactor;
    radY = normY * penFactor;
  } else {
    const dEdge = Math.max(dist - obsRadius, 1);
    const repFactor = Math.min(1500, kObs * (1 / dEdge - 1 / buffer) * (1 / (dEdge * dEdge)));
    radX = normX * repFactor;
    radY = normY * repFactor;
  }

  // Tangential curl term: kappa_tan * [0 -1; 1 0] * F_rad = kappa_tan * [-radY, radX]
  return {
    x: radX - kappaTan * radY,
    y: radY + kappaTan * radX,
  };
}

/**
 * Lyapunov Function V(t) = 0.5 * (s_x^2 + s_y^2 + gamma * (e_x^2 + e_y^2))
 */
export function calculateLyapunov(s: Vector2D, e: Vector2D, gamma: number = 0.1): number {
  const sNormSq = s.x * s.x + s.y * s.y;
  const eNormSq = e.x * e.x + e.y * e.y;
  return 0.5 * (sNormSq + gamma * eNormSq);
}

/**
 * Normalized Chattering Index increment: ||u_k - u_{k-1}|| / u_max
 */
export function calculateChatteringStep(
  uCurr: Vector2D,
  uPrev: Vector2D,
  uMax: number = 350
): number {
  if (uMax <= 0) return 0;
  return Math.hypot(uCurr.x - uPrev.x, uCurr.y - uPrev.y) / uMax;
}

export type BenchmarkControllerMode = 'pd' | 'smc_sign' | 'smc_tanh' | 'sta_smc';

export interface BenchmarkResult {
  mode: BenchmarkControllerMode;
  meanErrorM: number;
  iae: number;
  ise: number;
  chatteringIndex: number;
  meanEffort: number;
  settlingTimeS: number;
  lyapunovFinal: number;
}

/**
 * Deterministic 10-second multi-agent benchmark for comparing PD vs 1st-Order SMC vs Super-Twisting SMC
 * under multi-frequency wind gusts + EW jammer disturbances.
 */
export function runHeadlessSwarmBenchmark(mode: BenchmarkControllerMode): BenchmarkResult {
  const N = 8;
  const dt = 1 / 60;
  const steps = 600; // 10 seconds
  const pxPerMeter = 15.0;
  const lambda = 2.0;
  const gamma = 0.45;
  const kSmc = 170.0;
  const phi = 18.0;
  const k1Sta = 26.0;
  const k2Sta = 140.0;
  const kpPd = 3.6;
  const kdPd = 2.4;
  const maxEffort = 350.0;
  const maxSpeed = 230.0;
  const drag = 0.0075;

  const pos: Vector2D[] = [];
  const vel: Vector2D[] = [];
  const zSta: Vector2D[] = [];
  const zObs: Vector2D[] = [];
  const uPrev: Vector2D[] = [];
  const activeMask = new Array(N).fill(true);

  for (let i = 0; i < N; i++) {
    const ang = (i / N) * Math.PI * 2;
    pos.push({ x: Math.cos(ang) * 240, y: Math.sin(ang) * 240 });
    vel.push({ x: 0, y: 0 });
    zSta.push({ x: 0, y: 0 });
    zObs.push({ x: 0, y: 0 });
    uPrev.push({ x: 0, y: 0 });
  }

  let totalErrSum = 0;
  let iae = 0;
  let ise = 0;
  let totalEffortSum = 0;
  let chatteringSum = 0;
  let settlingTimeS = 10.0;
  let settledFrames = 0;
  let lastLyap = 0;

  for (let step = 0; step < steps; step++) {
    const t = step * dt;
    // Target moves smoothly through jammer region (t = 3.5..6.5)
    const leaderX = 40 * t;
    const leaderY = 35 * Math.sin(0.6 * t);
    const leaderVx = 40;
    const leaderVy = 35 * 0.6 * Math.cos(0.6 * t);

    const windScale = 4.0 * 12.0;
    const windX = windScale * Math.sin(1.8 * t);
    const windY = windScale * Math.cos(1.2 * t);

    const errors: Vector2D[] = [];
    const desErrors: Vector2D[] = [];
    for (let i = 0; i < N; i++) {
      const rot = 0.28 * t + (i / N) * Math.PI * 2;
      const offX = Math.cos(rot) * 135;
      const offY = Math.sin(rot) * 135;
      const offVx = -Math.sin(rot) * 135 * 0.28;
      const offVy = Math.cos(rot) * 135 * 0.28;
      errors.push({ x: pos[i].x - (leaderX + offX), y: pos[i].y - (leaderY + offY) });
      desErrors.push({ x: vel[i].x - (leaderVx + offVx), y: vel[i].y - (leaderVy + offVy) });
    }

    let stepErrM = 0;
    let stepLyap = 0;
    for (let i = 0; i < N; i++) {
      const e = errors[i];
      const de = desErrors[i];
      const cons = calculateConsensusCoupling(i, pos, errors, activeMask, 220, gamma);
      const s = calculateSlidingSurface(e, de, lambda, cons);
      const dragComp = calculateDragCompensation(vel[i], drag);

      // EW Jammer pulse between t = 3.5s and t = 6.5s
      let jamX = 0;
      let jamY = 0;
      if (t >= 3.5 && t <= 6.5) {
        const amp = 135;
        jamX = amp * (Math.sin(10.2 * t + i) + 0.7 * Math.cos(18.5 * t));
        jamY = amp * (Math.cos(8.6 * t + i * 1.5) + 0.7 * Math.sin(19.2 * t));
      }

      // Observer
      const obsOut = updateNonlinearDisturbanceObserver(
        vel[i],
        uPrev[i],
        { x: 0, y: 0 },
        drag,
        zObs[i],
        dt,
        4.0,
        180
      );
      zObs[i] = obsOut.nextZObs;

      let u: Vector2D;
      if (mode === 'pd') {
        u = calculatePD(e, de, kpPd, kdPd, maxEffort);
      } else if (mode === 'smc_sign') {
        u = calculateSMC(e, de, s, lambda, kSmc, phi, 'sign', maxEffort, dragComp, { x: 0, y: 0 });
      } else if (mode === 'smc_tanh') {
        u = calculateSMC(e, de, s, lambda, kSmc, phi, 'tanh', maxEffort, dragComp, obsOut.dHat);
      } else {
        const sta = calculateSuperTwistingSMC(
          de,
          s,
          zSta[i],
          dt,
          lambda,
          k1Sta,
          k2Sta,
          maxEffort,
          dragComp,
          obsOut.dHat
        );
        u = sta.u;
        zSta[i] = sta.nextZ;
      }

      const chat = calculateChatteringStep(u, uPrev[i], maxEffort);
      chatteringSum += chat;
      uPrev[i] = u;
      totalEffortSum += vecLength(u);

      const spd = vecLength(vel[i]);
      const ax = u.x + windX + jamX - drag * spd * vel[i].x;
      const ay = u.y + windY + jamY - drag * spd * vel[i].y;
      vel[i] = vecClamp({ x: vel[i].x + ax * dt, y: vel[i].y + ay * dt }, maxSpeed);
      pos[i] = { x: pos[i].x + vel[i].x * dt, y: pos[i].y + vel[i].y * dt };

      const errM = vecLength(e) / pxPerMeter;
      stepErrM += errM;
      stepLyap += calculateLyapunov(s, e, 0.08);
    }

    const avgErrM = stepErrM / N;
    totalErrSum += avgErrM;
    iae += avgErrM * dt;
    ise += avgErrM * avgErrM * dt;
    lastLyap = stepLyap / N;

    if (avgErrM < 1.2) {
      settledFrames++;
      if (settledFrames === 20 && settlingTimeS === 10.0) {
        settlingTimeS = t;
      }
    } else {
      settledFrames = 0;
    }
  }

  return {
    mode,
    meanErrorM: totalErrSum / steps,
    iae,
    ise,
    chatteringIndex: chatteringSum / (steps * N),
    meanEffort: totalEffortSum / (steps * N),
    settlingTimeS,
    lyapunovFinal: lastLyap,
  };
}

import { describe, expect, it } from 'vitest';
import { getBuiltInCaseById } from '../../data/cases';
import {
  buildRealClinicalCaseFromAssets,
  REAL_CASE_SUMMARIES,
  type RealCaseJson,
} from '../realCaseLoader';
import {
  captureRoadmapMask,
  computeNodeFlowFactors,
  computeOptimalTorqueForBranch,
  computeReperfusionAndMTICI,
  evalFord2005Waveform,
  getGraphDescendants,
  getPathFromRoot,
  setDsaPostProcessing,
} from '../hemodynamics';
import {
  advanceActiveDevice,
  deployOrRetractStentriever,
  evalDirectionalWallBulgeMm,
  infuseIntraArterialVerapamil,
  rotateActiveDeviceTorque,
  setActiveDevice,
  stepSimulationPhysics,
  toggleAspirationMode,
  toggleAspirationPump,
  toggleBgcBalloon,
  toggleStentPushFluff,
  type SimulationInputs,
} from '../catheterPhysics';
import { createCathLabAudio } from '../cathLabAudio';
import { stepAutopilotThrombectomy, triggerComplicationDrill } from '../thrombectomyEngine';
import { computeProficiencyBreakdown, createInitialSimulationState } from '../metricsEngine';
import { initPhysicsWasm, isPhysicsWasmReady } from '../wasmPhysicsBridge';
import {
  formatHapticsCommand,
  isWebSerialSupported,
  parseDiyRigLine,
  SerialLineBuffer,
} from '../webSerialRig';
import type { ClinicalCase, SimulationState, VascularGraph } from '../../types/simulation';

// Dynamic Node built-ins (browser tsconfig ships no @types/node)
const nodeFs: { readFileSync: (p: URL, enc?: string) => any } = await import('node:fs' as string);
const nodeZlib: { gunzipSync: (b: Uint8Array) => Uint8Array } = await import('node:zlib' as string);
const REAL_CASES_DIR = new URL('../../../public/real-cases/', import.meta.url);

function loadRealTopCoWCase(caseId: string): ClinicalCase {
  const json = JSON.parse(
    nodeFs.readFileSync(new URL(`${caseId}.case.json`, REAL_CASES_DIR), 'utf8')
  ) as RealCaseJson;
  const vol = new Uint8Array(
    nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.volFile, REAL_CASES_DIR)))
  );
  const mask = new Uint8Array(
    nodeZlib.gunzipSync(nodeFs.readFileSync(new URL(json.volume.maskFile, REAL_CASES_DIR)))
  );
  return buildRealClinicalCaseFromAssets(json, vol, mask);
}

const IDLE_INPUTS: SimulationInputs = {
  advanceSpeedMmPerSec: 0,
  torqueSpeedDegPerSec: 0,
  injectingContrast: false,
  contrastRateMlPerSec: 5.5,
  fluoroPedalDown: false,
};

function runAutopilotToCompletion(
  initialState: SimulationState,
  graph: VascularGraph,
  maxSteps = 1400,
  dtSec = 0.05
): { state: SimulationState; done: boolean; steps: number; peakShiftMm: number } {
  let state: SimulationState = { ...initialState, autopilotActive: true };
  let done = false;
  let steps = 0;
  let peakShiftMm = 0;

  for (; steps < maxSteps; steps++) {
    const auto = stepAutopilotThrombectomy(state, graph, dtSec);
    if (auto.statePatch) {
      state = { ...state, ...auto.statePatch };
    }
    state = stepSimulationPhysics(state, graph, dtSec, auto.inputs);
    if ((state.deformation?.maxShiftMm ?? 0) > peakShiftMm) {
      peakShiftMm = state.deformation!.maxShiftMm;
    }
    if (auto.done) {
      done = true;
      break;
    }
  }

  return { state, done, steps, peakShiftMm };
}

describe('NeuroVIST v2 Rust/WASM Endovascular Physics, Hemodynamics & Thrombectomy Engine', () => {
  it('initializes the real compiled Rust/WASM physics kernel and exposes v2 DSA post-processing', async () => {
    const ok = await initPhysicsWasm();
    expect(ok).toBe(true);
    expect(isPhysicsWasmReady()).toBe(true);

    const rm1 = getBuiltInCaseById('rm1');
    let state = createInitialSimulationState(rm1);
    // Pure hospital X-ray default: 3D Vessel Overlay starts OFF on fluoroscopy monitors
    expect(state.show3DOverlayOnFluoro).toBe(false);
    expect(state.deformation?.wasmActive).toBe(true);
    expect(state.deformation?.positions.length).toBe(rm1.graph.orderedNodeIds.length * 3);
    expect(state.deformation?.wallStrain.length).toBe(rm1.graph.orderedNodeIds.length);
    expect(state.particles?.count).toBeGreaterThan(1000);
    expect(state.particles?.data.length).toBe((state.particles?.count ?? 0) * 6);

    // Verify setDsaPostProcessing clamps & updates pixelShiftX/Y and landmarkMix
    state = setDsaPostProcessing(state, { pixelShiftX: 1.5, pixelShiftY: -2.0, landmarkMix: 0.18 });
    expect(state.contrast.pixelShiftX).toBe(1.5);
    expect(state.contrast.pixelShiftY).toBe(-2.0);
    expect(state.contrast.landmarkMix).toBeCloseTo(0.18, 4);
    state = setDsaPostProcessing(state, { pixelShiftX: 10, landmarkMix: 0.9 });
    expect(state.contrast.pixelShiftX).toBe(4);
    expect(state.contrast.landmarkMix).toBe(0.25);
  });

  it('produces Ford (2005) 7-harmonic 72 BPM pulsatility, 2-layer contrast, 3-phase angiography & live particle advection', async () => {
    await initPhysicsWasm();
    // 1. Verify exact Ford (2005) cardiac waveform landmarks
    const period = 60 / 72;
    const diast = evalFord2005Waveform(0, 72).flowFactor;
    const syst = evalFord2005Waveform(0.27 * period, 72).flowFactor;
    const notch = evalFord2005Waveform(0.5 * period, 72).flowFactor;
    expect(diast).toBeGreaterThan(0.6);
    expect(diast).toBeLessThan(0.7);
    expect(syst).toBeGreaterThan(1.6);
    expect(syst).toBeLessThan(1.72);
    expect(notch).toBeGreaterThan(0.95);
    expect(notch).toBeLessThan(1.05);

    // 2. Run 1.5s forceful contrast injection + 4.0s washout in rm1
    const rm1 = getBuiltInCaseById('rm1');
    let state = createInitialSimulationState(rm1);
    const p0x = state.particles!.data[0];
    const p0y = state.particles!.data[1];
    const p0z = state.particles!.data[2];

    let sawReflux = false;
    let sawArterial = false;
    const flowSamples: number[] = [];

    for (let i = 0; i < 30; i++) {
      state = stepSimulationPhysics(state, rm1.graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 6.5,
        fluoroPedalDown: true,
        dsaTriggered: i === 0,
      });
      if ((state.contrast.refluxIntensity ?? 0) > 0.1) sawReflux = true;
      if (state.contrast.angiographicPhase === 'arterial') sawArterial = true;
      flowSamples.push(state.deformation!.cardiacFlowFactor);
    }

    expect(sawReflux).toBe(true);
    expect(sawArterial).toBe(true);
    expect(Math.max(...flowSamples) - Math.min(...flowSamples)).toBeGreaterThan(0.8);
    expect(state.contrast.nodeCoreConcentration?.length).toBe(rm1.graph.orderedNodeIds.length);
    expect(state.contrast.nodeWallConcentration?.length).toBe(rm1.graph.orderedNodeIds.length);

    // Verify particles actually advected smoothly inside deformed vessels (no NaN)
    const p1x = state.particles!.data[0];
    const p1y = state.particles!.data[1];
    const p1z = state.particles!.data[2];
    expect(Math.hypot(p1x - p0x, p1y - p0y, p1z - p0z)).toBeGreaterThan(0.05);
    expect(Number.isFinite(p1x) && Number.isFinite(p1y) && Number.isFinite(p1z)).toBe(true);
    expect(state.particles!.count).toBeGreaterThan(1400);

    // Verify strictly 0.0 venous phase at t = 2.0s (Arterial Phase)
    for (let i = 0; i < 10; i++) {
      state = stepSimulationPhysics(state, rm1.graph, 0.05, IDLE_INPUTS);
    }
    const maxVenAt2s = Math.max(...Object.values(state.contrast.venousPhaseByTerritory ?? {}));
    expect(maxVenAt2s).toBe(0);

    // Continue 3.6s post-injection (t = 5.6s) -> verify patent ipsilateral ACA capillary blush & venous drainage,
    // occluded R-MCA blush void, and contralateral hemisphere <= 0.25x ipsilateral venous drainage!
    let peakAcaBlush = 0;
    let peakIpsiVenous = 0;
    let contraVenousAtPeak = 0;
    for (let i = 0; i < 72; i++) {
      state = stepSimulationPhysics(state, rm1.graph, 0.05, IDLE_INPUTS);
      peakAcaBlush = Math.max(peakAcaBlush, state.contrast.capillaryBlush.right_aca ?? 0);
      const ipsiV = state.contrast.venousPhaseByTerritory?.right_aca ?? 0;
      if (ipsiV > peakIpsiVenous) {
        peakIpsiVenous = ipsiV;
        contraVenousAtPeak = Math.max(
          state.contrast.venousPhaseByTerritory?.left_mca ?? 0,
          state.contrast.venousPhaseByTerritory?.left_aca ?? 0
        );
      }
    }
    expect(peakAcaBlush).toBeGreaterThan(0.12);
    expect(peakIpsiVenous).toBeGreaterThan(0.08);
    expect(contraVenousAtPeak).toBeLessThanOrEqual(peakIpsiVenous * 0.25 + 1e-4);
    expect(state.contrast.capillaryBlush.right_mca).toBeLessThan(0.05);

    // Starting a fresh DSA run must strictly reset venousPhaseByTerritory back to 0.0
    state = stepSimulationPhysics(state, rm1.graph, 0.05, {
      ...IDLE_INPUTS,
      injectingContrast: true,
      contrastRateMlPerSec: 6.0,
      fluoroPedalDown: true,
      dsaTriggered: true,
    });
    const maxVenFreshDsa = Math.max(...Object.values(state.contrast.venousPhaseByTerritory ?? {}));
    expect(maxVenFreshDsa).toBe(0);
  });

  it('produces realistic arterial straightening & M1 traction shift (2.5-5.5 mm), PERFORATOR_STRETCH alert & clean viscoelastic recoil', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    // Rest state with no distal catheter shift starts strictly at 0.00 mm
    expect(state.deformation?.maxShiftMm).toBe(0);

    // Run autopilot up to active stentriever retrieval (Phase 7) and track peak vessel shift!
    let peakShiftDuringRetrieval = 0;
    let peakStraightening = 0;
    let enteredRetrieval = false;

    for (let i = 0; i < 900; i++) {
      const auto = stepAutopilotThrombectomy(state, graph, 0.05);
      if (auto.statePatch) state = { ...state, ...auto.statePatch };
      state = stepSimulationPhysics(state, graph, 0.05, auto.inputs);
      peakStraightening = Math.max(peakStraightening, state.deformation?.straighteningMm ?? 0);
      if (state.thrombus.status === 'retrieving') {
        enteredRetrieval = true;
        peakShiftDuringRetrieval = Math.max(
          peakShiftDuringRetrieval,
          state.deformation?.maxShiftMm ?? 0
        );
      }
      if (enteredRetrieval && state.thrombus.status === 'extracted') {
        break;
      }
    }

    expect(enteredRetrieval).toBe(true);
    expect(peakShiftDuringRetrieval).toBeGreaterThanOrEqual(2.5);
    expect(peakShiftDuringRetrieval).toBeLessThanOrEqual(6.0);
    expect(peakStraightening).toBeGreaterThan(1.5);

    // Retract catheters out of intracranial bends & step 0.6s -> verify smooth elastic recoil!
    state = {
      ...state,
      coaxial: {
        ...state.coaxial,
        devices: {
          ...state.coaxial.devices,
          aspiration: { ...state.coaxial.devices.aspiration, inserted: false, pathNodeIds: [] },
          bgc: { ...state.coaxial.devices.bgc, inserted: false, pathNodeIds: [] },
          microcatheter: { ...state.coaxial.devices.microcatheter, inserted: false, pathNodeIds: [] },
          stentriever: { ...state.coaxial.devices.stentriever, inserted: false, pathNodeIds: [] },
          microwire: { ...state.coaxial.devices.microwire, inserted: false, pathNodeIds: [] },
        },
      },
    };
    for (let i = 0; i < 16; i++) {
      state = stepSimulationPhysics(state, graph, 0.04, IDLE_INPUTS);
    }
    expect(state.deformation!.maxShiftMm).toBeLessThan(0.5);
  });

  it('produces transient retrograde ECA contrast reflux on high-rate ICA injection and parses Chrome WebSerial DIY rig packets', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    const ecaNodes = graph.orderedNodeIds.filter((id) => graph.nodes[id].territory === 'right_eca');
    expect(ecaNodes.length).toBeGreaterThan(0);

    let peakEcaConc = 0;
    for (let i = 0; i < 32; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 6.5,
        fluoroPedalDown: true,
        dsaTriggered: i === 0,
      });
      for (const eid of ecaNodes) {
        peakEcaConc = Math.max(peakEcaConc, state.contrast.nodeConcentration[eid] ?? 0);
      }
    }
    expect(state.contrast.refluxIntensity ?? 0).toBeGreaterThan(0.1);
    expect(peakEcaConc).toBeGreaterThan(0.08);

    // WebSerial DIY rig contract verification (graceful in Node + line-buffered JSON RX/TX)
    expect(isWebSerialSupported()).toBe(false);
    expect(parseDiyRigLine('partial_garbage_first_line')).toBeNull();
    expect(parseDiyRigLine('{"unrelated":123}')).toBeNull();

    const parsed = parseDiyRigLine(
      '{"wire_mm":1.25,"deg":-15,"mc_mm":0.5,"syr_ml":0.2,"fluoro":true,"dsa":false,"bgc":true,"asp":1}\n'
    );
    expect(parsed).toEqual({
      wire_mm: 1.25,
      deg: -15,
      mc_mm: 0.5,
      syr_ml: 0.2,
      fluoro: true,
      dsa: false,
      bgc: true,
      asp: true,
    });

    const buf = new SerialLineBuffer();
    expect(buf.pushChunk('truncated{"wire_mm":0.1}\n{"wire_mm":0.4,"deg":2,"mc_mm":0,"syr_ml":0,"flu')).toEqual([]);
    const packets = buf.pushChunk('oro":true,"dsa":false}\n{"wire_mm":-0.8,"deg":0,"mc_mm":0,"syr_ml":0,"fluoro":false,"dsa":true}\n');
    expect(packets).toHaveLength(2);
    expect(packets[0].wire_mm).toBeCloseTo(0.4, 4);
    expect(packets[0].fluoro).toBe(true);
    expect(packets[1].dsa).toBe(true);

    expect(formatHapticsCommand(2.44, false)).toBe('{"brake_force_n":2.4,"wall_buzz":false}\n');
    expect(formatHapticsCommand(32, true)).toBe('{"brake_force_n":25,"wall_buzz":true}\n');
  });

  it('steers microwire J-tip into distinct branches at a real 3D bifurcation using torque', () => {
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    const clotPath = getPathFromRoot(graph, rm1.initialClotNodeId);
    const wireStartArc = state.coaxial.devices.microwire.insertionMm;

    let bifIndex = -1;
    for (let i = 0; i < clotPath.length - 1; i++) {
      const n = graph.nodes[clotPath[i]];
      if (n && n.arcLengthFromRoot > wireStartArc + 1 && n.childrenIds.length >= 2) {
        bifIndex = i;
        break;
      }
    }
    expect(bifIndex).toBeGreaterThan(-1);

    const bifNode = graph.nodes[clotPath[bifIndex]];
    const branchAId = bifNode.childrenIds[0];
    const branchBId = bifNode.childrenIds[1];

    let guard = 0;
    while (state.coaxial.devices.microwire.insertionMm < bifNode.arcLengthFromRoot - 1.5 && guard < 300) {
      const wire = state.coaxial.devices.microwire;
      const idx = clotPath.indexOf(wire.pathNodeIds[wire.pathNodeIds.length - 1]);
      if (idx >= 0 && idx < bifIndex) {
        const curr = graph.nodes[clotPath[idx]];
        if (curr.childrenIds.length >= 2) {
          const opt = computeOptimalTorqueForBranch(graph, curr, clotPath[idx + 1]);
          state = rotateActiveDeviceTorque(state, graph, opt - wire.torqueDeg);
        }
      }
      const remaining = bifNode.arcLengthFromRoot - 1.0 - wire.insertionMm;
      state = advanceActiveDevice(state, graph, Math.min(2.0, Math.max(0.4, remaining)), 0.05);
      guard++;
    }

    expect(state.coaxial.upcomingBifurcation).not.toBeNull();

    const torqueA = computeOptimalTorqueForBranch(graph, bifNode, branchAId);
    state = rotateActiveDeviceTorque(
      state,
      graph,
      torqueA - state.coaxial.devices.microwire.torqueDeg
    );
    expect(state.coaxial.upcomingBifurcation?.selectedBranchName).toBe(
      graph.nodes[branchAId].segmentName
    );

    let stateA = state;
    for (let k = 0; k < 6; k++) {
      stateA = advanceActiveDevice(stateA, graph, 1.5, 0.05);
    }
    expect(stateA.coaxial.devices.microwire.pathNodeIds).toContain(branchAId);
    expect(stateA.coaxial.devices.microwire.pathNodeIds).not.toContain(branchBId);

    let stateB = stateA;
    while (stateB.coaxial.devices.microwire.insertionMm > bifNode.arcLengthFromRoot - 1.0) {
      stateB = advanceActiveDevice(stateB, graph, -1.5, 0.05);
    }
    expect(stateB.coaxial.devices.microwire.pathNodeIds).not.toContain(branchAId);

    const torqueB = computeOptimalTorqueForBranch(graph, bifNode, branchBId);
    stateB = rotateActiveDeviceTorque(
      stateB,
      graph,
      torqueB - stateB.coaxial.devices.microwire.torqueDeg
    );
    for (let k = 0; k < 6; k++) {
      stateB = advanceActiveDevice(stateB, graph, 1.5, 0.05);
    }
    expect(stateB.coaxial.devices.microwire.pathNodeIds).toContain(branchBId);
    expect(stateB.coaxial.devices.microwire.pathNodeIds).not.toContain(branchAId);
  });

  it('enforces coaxial tracking, unsupported microcatheter warnings, BGC interlock, and stentriever unsheathing', () => {
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    state = setActiveDevice(state, 'bgc');
    state = toggleBgcBalloon(state);
    expect(state.coaxial.bgcBalloonInflated).toBe(true);
    const bgcStart = state.coaxial.devices.bgc.insertionMm;
    state = advanceActiveDevice(state, graph, 5.0, 0.05);
    expect(state.coaxial.devices.bgc.insertionMm).toBeCloseTo(bgcStart, 2);
    expect(state.metrics.warnings.some((w) => w.code === 'BGC_MOVED_INFLATED')).toBe(true);
    state = toggleBgcBalloon(state);

    state = setActiveDevice(state, 'microcatheter');
    const wireArc = state.coaxial.devices.microwire.insertionMm;
    let stepGuard = 0;
    while (state.coaxial.devices.microcatheter.insertionMm <= wireArc + 5.0 && stepGuard < 40) {
      state = advanceActiveDevice(state, graph, 1.5, 0.05);
      stepGuard++;
    }
    expect(state.metrics.warnings.some((w) => w.code === 'UNSUPPORTED_MICROCATHETER')).toBe(true);

    const mcBeforeDeploy = state.coaxial.devices.microcatheter.insertionMm;
    state = deployOrRetractStentriever(state, graph, 1.0);
    expect(state.coaxial.devices.stentriever.inserted).toBe(true);
    expect(state.coaxial.microwireWithdrawnForStent).toBe(true);
    expect(state.coaxial.stentrieverDeployed).toBeCloseTo(1.0, 2);
    expect(state.coaxial.devices.stentriever.insertionMm).toBeCloseTo(mcBeforeDeploy, 1);
    expect(state.coaxial.devices.microcatheter.insertionMm).toBeLessThan(mcBeforeDeploy - 12);

    const stentArcBeforePush = state.coaxial.devices.stentriever.insertionMm;
    state = advanceActiveDevice(state, graph, 4.0, 0.05);
    expect(state.coaxial.devices.stentriever.insertionMm).toBeCloseTo(stentArcBeforePush, 2);
    expect(state.metrics.warnings.some((w) => w.code === 'STENT_PUSHED_DEPLOYED')).toBe(true);
  });

  it('simulates contrast bolus cutoff sign before extraction and full reperfusion + mTICI 3 after extraction', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    expect(state.metrics.mticiGrade).toBe('0');
    expect(state.metrics.reperfusionPercent).toBeLessThan(5);

    const clotPath = getPathFromRoot(graph, rm1.initialClotNodeId);
    const proximalNodeId = clotPath[Math.max(0, clotPath.length - 3)];
    const distalIds = getGraphDescendants(graph, rm1.initialClotNodeId);
    const distalMidNodeId = distalIds[Math.floor(distalIds.length * 0.4)];

    for (let i = 0; i < 44; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 6.5,
        fluoroPedalDown: true,
        dsaTriggered: i === 0,
      });
    }

    expect(state.contrast.nodeConcentration[proximalNodeId]).toBeGreaterThan(0.4);
    expect(state.contrast.nodeConcentration[distalMidNodeId]).toBeLessThan(0.18);

    const roadmapped = captureRoadmapMask(state.contrast);
    expect(roadmapped.roadmapCaptured).toBe(true);
    expect(roadmapped.roadmapConcentrations[proximalNodeId]).toBeGreaterThan(0.4);

    const arrestedFlow = computeNodeFlowFactors(
      graph,
      state.thrombus,
      true,
      state.coaxial.devices.bgc.tipNodeId,
      true
    );
    expect(arrestedFlow[proximalNodeId]).toBeLessThanOrEqual(0.06);

    state = {
      ...state,
      thrombus: {
        ...state.thrombus,
        status: 'extracted',
        extractionProgress: 1,
        distalEmboliNodeIds: [],
      },
    };

    for (let i = 0; i < 44; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 6.5,
        fluoroPedalDown: true,
        dsaTriggered: i === 0,
      });
    }

    expect(state.contrast.nodeFlowFactor[distalMidNodeId]).toBeGreaterThan(0.8);
    expect(state.contrast.nodeConcentration[distalMidNodeId]).toBeGreaterThan(0.35);
    expect(state.metrics.reperfusionPercent).toBeGreaterThanOrEqual(99);
    expect(state.metrics.mticiGrade).toBe('3');

    const targetIds = graph.orderedNodeIds.filter((id) => graph.nodes[id].isTargetTerritory);
    const makePartialFlow = (fraction: number): Record<string, number> => {
      const f: Record<string, number> = {};
      const cutoff = Math.round(targetIds.length * fraction);
      targetIds.forEach((id, i) => {
        f[id] = i < cutoff ? 1.0 : 0.05;
      });
      return f;
    };
    const occlClot = { ...state.thrombus, status: 'occluding' as const, engagement: 0, extractionProgress: 0 };
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(0.0)).mticiGrade).toBe('0');
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(0.1)).mticiGrade).toBe('1');
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(0.35)).mticiGrade).toBe('2a');
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(0.72)).mticiGrade).toBe('2b');
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(0.95)).mticiGrade).toBe('2c');
    expect(computeReperfusionAndMTICI(graph, occlClot, makePartialFlow(1.0)).mticiGrade).toBe('3');
  });

  it('completes full live Autopilot Thrombectomy achieving mTICI 3 on ALL 4 synthetic + ALL 3 real TopCoW cases', async () => {
    await initPhysicsWasm();

    // 1. All 4 synthetic training cases
    const syntheticIds = ['rm1', 'lm2_tortuous', 'basilar_top', 'carotid_t'] as const;
    for (const caseId of syntheticIds) {
      const clinicalCase = getBuiltInCaseById(caseId);
      const initial = createInitialSimulationState(clinicalCase);
      const { state, done, peakShiftMm } = runAutopilotToCompletion(
        initial,
        clinicalCase.graph,
        1400,
        0.05
      );

      expect(done, `Autopilot did not finish on synthetic ${caseId} (phase: ${state.autopilotPhase})`).toBe(true);
      expect(state.metrics.mticiGrade).toBe('3');
      expect(state.metrics.controlDsaPerformed).toBe(true);
      expect(state.metrics.passesAttempted).toBe(1);
      expect(state.metrics.overallScore).toBeGreaterThanOrEqual(85);
      expect(peakShiftMm).toBeGreaterThan(1.0);
      expect(state.vasospasm?.active).toBe(false);
      expect(state.perforation?.active).toBe(false);
      expect(state.coaxial.ophthalmicLedgeSnagged).toBe(false);

      const breakdown = computeProficiencyBreakdown(state.metrics);
      expect(breakdown.categories.every((c) => c.passed)).toBe(true);
    }

    // 2. All 3 real clinical TopCoW 2024 patient cases (CT #004, CT #003, MR #008)
    for (const summary of REAL_CASE_SUMMARIES) {
      const realCase = loadRealTopCoWCase(summary.id);
      const initial = createInitialSimulationState(realCase);
      const { state, done, peakShiftMm } = runAutopilotToCompletion(
        initial,
        realCase.graph,
        1600,
        0.05
      );

      expect(done, `Autopilot did not finish on real ${summary.id} (phase: ${state.autopilotPhase})`).toBe(true);
      expect(state.metrics.mticiGrade).toBe('3');
      expect(state.metrics.controlDsaPerformed).toBe(true);
      expect(state.metrics.passesAttempted).toBe(1);
      expect(state.deformation?.wasmActive).toBe(true);
      expect(peakShiftMm).toBeGreaterThan(1.0);
      expect(state.vasospasm?.active).toBe(false);
      expect(state.perforation?.active).toBe(false);
      expect(state.coaxial.ophthalmicLedgeSnagged).toBe(false);
    }
  });

  it('supports ADAPT direct aspiration corking (-28 inHg) and clean clot extraction without stentriever', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    const clotPath = getPathFromRoot(graph, rm1.initialClotNodeId);
    const clotProxArc = graph.nodes[rm1.initialClotNodeId].arcLengthFromRoot;

    let guard = 0;
    while (state.coaxial.devices.microwire.insertionMm < clotProxArc + 2 && guard < 400) {
      const wire = state.coaxial.devices.microwire;
      for (let i = 0; i < clotPath.length - 1; i++) {
        const node = graph.nodes[clotPath[i]];
        const distAhead = node.arcLengthFromRoot - wire.insertionMm;
        if (distAhead >= -0.5 && distAhead <= 10 && node.childrenIds.length >= 2) {
          const opt = computeOptimalTorqueForBranch(graph, node, clotPath[i + 1]);
          state = rotateActiveDeviceTorque(state, graph, opt - wire.torqueDeg);
          break;
        }
      }
      state = advanceActiveDevice(state, graph, 2.0, 0.05);
      guard++;
    }

    state = setActiveDevice(state, 'aspiration');
    guard = 0;
    while (state.coaxial.devices.aspiration.insertionMm < clotProxArc - 2.0 && guard < 400) {
      state = advanceActiveDevice(state, graph, 2.0, 0.05);
      guard++;
    }
    expect(clotProxArc - state.coaxial.devices.aspiration.insertionMm).toBeLessThanOrEqual(6.0);

    state = toggleAspirationPump(state);
    for (let i = 0; i < 65; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, IDLE_INPUTS);
    }
    expect(state.coaxial.vacuumInHg).toBeLessThanOrEqual(-27.0);
    expect(state.thrombus.status).toBe('engaged');
    expect(state.coaxial.stentrieverDeployed).toBe(0);

    for (let i = 0; i < 140 && state.thrombus.status !== 'extracted'; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -8.0,
        fluoroPedalDown: true,
      });
    }

    expect(state.thrombus.status).toBe('extracted');
    expect(state.metrics.passesAttempted).toBe(1);
    expect(state.metrics.mticiGrade).toBe('3');
  });

  it('triggers realistic clot fragmentation and distal embolization if retrieved recklessly without protection', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    for (let i = 0; i < 600; i++) {
      const auto = stepAutopilotThrombectomy(state, graph, 0.05);
      if (auto.phaseLabel.startsWith('7/8')) break;
      if (auto.statePatch) state = { ...state, ...auto.statePatch };
      state = stepSimulationPhysics(state, graph, 0.05, auto.inputs);
    }

    expect(state.coaxial.stentrieverDeployed).toBeGreaterThan(0.9);
    expect(state.coaxial.stentIntegration).toBeGreaterThan(0.9);

    state = {
      ...state,
      coaxial: {
        ...state.coaxial,
        activeDevice: 'stentriever',
        bgcBalloonInflated: false,
        aspirationPumpOn: false,
      },
    };

    let peakRecklessShift = 0;
    for (let i = 0; i < 240 && state.thrombus.extractionProgress < 0.99; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -18.0,
        fluoroPedalDown: true,
      });
      peakRecklessShift = Math.max(peakRecklessShift, state.deformation?.maxShiftMm ?? 0);
    }

    expect(state.thrombus.distalEmboliNodeIds.length).toBeGreaterThan(0);
    expect(state.thrombus.status).toBe('fragmented');
    expect(state.metrics.warnings.some((w) => w.code === 'FAST_RETRIEVAL')).toBe(true);
    expect(state.metrics.warnings.some((w) => w.code === 'DISTAL_EMBOLIZATION')).toBe(true);
    expect(
      state.metrics.warnings.some((w) => w.code === 'PERFORATOR_STRETCH'),
      `Expected PERFORATOR_STRETCH warning; peakRecklessShift was ${peakRecklessShift.toFixed(2)} mm`
    ).toBe(true);
    expect(state.metrics.reperfusionPercent).toBeLessThan(99);
  });

  it('v5 hemodynamics: pulsatile contrast beading, M1 stump stasis, delayed M4 pial collaterals & BGC flow-arrest stagnation', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    let state = createInitialSimulationState(rm1);

    const injId = state.coaxial.devices.bgc.tipNodeId;
    const clotPath = getPathFromRoot(graph, rm1.initialClotNodeId);
    const stumpId = clotPath[clotPath.length - 2]; // immediate proximal R-M1 stump
    const acaNodes = graph.orderedNodeIds.filter((id) => graph.nodes[id].territory === 'right_aca');
    const acaMidId = acaNodes[Math.floor(acaNodes.length * 0.5)];
    const distalIds = getGraphDescendants(graph, rm1.initialClotNodeId);
    // Find distalmost cortical twig inside occluded R-MCA territory
    let distalLeafId = distalIds[distalIds.length - 1];
    let maxArc = -1;
    for (const id of distalIds) {
      if (graph.nodes[id].arcLengthFromRoot > maxArc) {
        maxArc = graph.nodes[id].arcLengthFromRoot;
        distalLeafId = id;
      }
    }

    // 1. Inject 6.0 mL/s for 1.8s -> verify cardiac-frequency density modulation ("beading") at injection site
    let minInj = 1;
    let maxInj = 0;
    for (let i = 0; i < 36; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 6.0,
        fluoroPedalDown: true,
        dsaTriggered: i === 0,
      });
      if (i >= 8) {
        const c = state.contrast.nodeConcentration[injId] ?? 0;
        minInj = Math.min(minInj, c);
        maxInj = Math.max(maxInj, c);
      }
    }
    expect(maxInj - minInj).toBeGreaterThanOrEqual(0.14);

    // 2. Wash out for 2.2s (t = 4.0s):
    //    - Proximal occluded R-M1 stump retains hanging stasis contrast higher than patent ACA!
    //    - Distalmost occluded M4 twig shows delayed ASITN Grade 2-3 retrograde pial collaterals (0.14..0.38)!
    //    - Baseline mTICI MUST remain strictly '0' (pial collaterals never corrupt mTICI grading!)
    let peakPialCol = 0;
    for (let i = 0; i < 44; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, IDLE_INPUTS);
      peakPialCol = Math.max(peakPialCol, state.contrast.nodeConcentration[distalLeafId] ?? 0);
    }
    expect(state.contrast.nodeConcentration[stumpId]).toBeGreaterThan(
      (state.contrast.nodeConcentration[acaMidId] ?? 0) + 0.05
    );
    expect(peakPialCol).toBeGreaterThanOrEqual(0.14);
    expect(peakPialCol).toBeLessThanOrEqual(0.4);
    expect(state.metrics.mticiGrade).toBe('0');

    // 2.5 Siemens Peak Opacification (Max-Hold) for ClearRoadmap:
    //     Even at t = 4.0s after proximal ICA washed out, captureRoadmapMask() MUST preserve full crisp
    //     peak opacification along the proximal ICA -> Siphon -> M1 trunk!
    expect(state.contrast.nodeConcentration[injId] ?? 0).toBeLessThan(0.25);
    const lateRoadmap = captureRoadmapMask(state.contrast);
    expect(lateRoadmap.roadmapCaptured).toBe(true);
    expect(lateRoadmap.roadmapConcentrations[injId] ?? 0).toBeGreaterThan(0.65);
    expect(lateRoadmap.roadmapConcentrations[stumpId] ?? 0).toBeGreaterThan(0.5);

    // 3. BGC Flow-Arrest Stagnation: inflate BGC, inject brief puff, wait 1.5s -> contrast hangs stagnant!
    state = toggleBgcBalloon(state);
    for (let i = 0; i < 16; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, {
        ...IDLE_INPUTS,
        injectingContrast: true,
        contrastRateMlPerSec: 5.5,
        fluoroPedalDown: true,
      });
    }
    const afterPuff = state.contrast.nodeConcentration[injId] ?? 0;
    for (let i = 0; i < 30; i++) {
      state = stepSimulationPhysics(state, graph, 0.05, IDLE_INPUTS);
    }
    const afterStag = state.contrast.nodeConcentration[injId] ?? 0;
    expect(afterPuff).toBeGreaterThan(0.6);
    expect(afterStag).toBeGreaterThan(afterPuff * 0.55);
  });

  it('v6 Tier 1: procedural WebAudio cath-lab soundscape safe lifecycle, Active Push-and-Fluff, and sharp-bend BEND_SHEAR_OFF vs SAVE/Fluff protection', async () => {
    await initPhysicsWasm();

    // 1. Procedural WebAudio Cath-Lab Soundscape: safe autoplay-free lifecycle in Node & browser
    const rm1 = getBuiltInCaseById('rm1');
    const audio = createCathLabAudio();
    expect(audio.enabled).toBe(false);

    let audioSim = createInitialSimulationState(rm1);
    audio.unlock();
    audio.setEnabled(true);
    expect(audio.enabled).toBe(true);

    // Step across R-wave crossing, fluoro pedal, DSA shutter, free-flow & corked aspiration vacuum
    audioSim = {
      ...audioSim,
      fluoroPedalDown: true,
      fluoroMode: 'dsa',
      contrast: { ...audioSim.contrast, dsaActive: true },
      coaxial: { ...audioSim.coaxial, aspirationPumpOn: true, vacuumInHg: -17.5 },
      deformation: { ...audioSim.deformation!, cardiacPhase: 0.02 },
    };
    expect(() => audio.update(audioSim, 100)).not.toThrow();
    audioSim = {
      ...audioSim,
      coaxial: { ...audioSim.coaxial, vacuumInHg: -28.4, maxWallStress: 0.78 },
      deformation: { ...audioSim.deformation!, cardiacPhase: 0.12 },
    };
    expect(() => audio.update(audioSim, 520)).not.toThrow();
    expect(() => audio.playEventCue('milestone')).not.toThrow();
    expect(() => audio.playEventCue('warning')).not.toThrow();
    expect(() => audio.playEventCue('critical')).not.toThrow();
    audio.setEnabled(false);
    expect(audio.enabled).toBe(false);
    expect(() => audio.dispose()).not.toThrow();

    // 2. Active Push-and-Fluff: rejected when undeployed; boosts firm-clot integration +35% & WASM wallStrain; resets on resheathe
    const carotidT = getBuiltInCaseById('carotid_t'); // firm_calcified thrombus
    let baseState = createInitialSimulationState(carotidT);
    // Cannot engage Push-and-Fluff before stentriever is deployed
    const blockedFluff = toggleStentPushFluff(baseState);
    expect(blockedFluff.coaxial.stentPushFluff).toBe(false);
    expect(blockedFluff.coaxial.stentRadialBoost).toBe(1.0);

    // Advance autopilot up to stentriever fully deployed (start of integration wait)
    for (let i = 0; i < 600; i++) {
      const auto = stepAutopilotThrombectomy(baseState, carotidT.graph, 0.05);
      if (baseState.coaxial.stentrieverDeployed >= 0.99) break;
      if (auto.statePatch) baseState = { ...baseState, ...auto.statePatch };
      baseState = stepSimulationPhysics(baseState, carotidT.graph, 0.05, auto.inputs);
    }
    expect(baseState.coaxial.stentrieverDeployed).toBeGreaterThanOrEqual(0.99);

    // Compare 1.5s of integration WITHOUT vs WITH Push-and-Fluff on the same firm_calcified thrombus
    let noFluff: SimulationState = {
      ...baseState,
      coaxial: { ...baseState.coaxial, stentIntegration: 0 },
      thrombus: { ...baseState.thrombus, status: 'occluding', engagement: 0 },
    };
    let withFluff = toggleStentPushFluff(noFluff);
    expect(withFluff.coaxial.stentPushFluff).toBe(true);
    expect(withFluff.coaxial.stentRadialBoost).toBeCloseTo(1.35, 2);
    expect(withFluff.metrics.warnings.some((w) => w.code === 'PUSH_AND_FLUFF')).toBe(true);

    for (let i = 0; i < 30; i++) {
      noFluff = stepSimulationPhysics(noFluff, carotidT.graph, 0.05, IDLE_INPUTS);
      withFluff = stepSimulationPhysics(withFluff, carotidT.graph, 0.05, IDLE_INPUTS);
    }
    expect(withFluff.coaxial.stentIntegration).toBeGreaterThan(noFluff.coaxial.stentIntegration * 1.3);

    const anchorIdx = carotidT.graph.orderedNodeIds.indexOf(carotidT.initialClotNodeId);
    expect(anchorIdx).toBeGreaterThanOrEqual(0);
    expect(withFluff.deformation!.wallStrain[anchorIdx]).toBeGreaterThan(
      noFluff.deformation!.wallStrain[anchorIdx] + 0.1
    );

    // Resheathing cleanly resets Push-and-Fluff
    const resheathed = deployOrRetractStentriever(withFluff, carotidT.graph, 0);
    expect(resheathed.coaxial.stentPushFluff).toBe(false);
    expect(resheathed.coaxial.stentRadialBoost).toBe(1.0);

    // 3. Sharp-Bend Clot "Shear-Off" (BEND_SHEAR_OFF) when unshielded vs protected by Push-and-Fluff / SAVE!
    const rm1Graph = rm1.graph;
    let readyState = createInitialSimulationState(rm1);
    for (let i = 0; i < 600; i++) {
      const auto = stepAutopilotThrombectomy(readyState, rm1Graph, 0.05);
      if (auto.phaseLabel.startsWith('7/8')) break;
      if (auto.statePatch) readyState = { ...readyState, ...auto.statePatch };
      readyState = stepSimulationPhysics(readyState, rm1Graph, 0.05, auto.inputs);
    }
    expect(readyState.coaxial.stentrieverDeployed).toBeGreaterThan(0.9);
    expect(readyState.coaxial.stentIntegration).toBeGreaterThan(0.9);

    // Park 6F aspiration > 35 mm proximal (unshielded bare stentriever pull across ICA-T/M1 bend!)
    const bgcStart = readyState.coaxial.devices.bgc;
    const unshieldedBase: SimulationState = {
      ...readyState,
      coaxial: {
        ...readyState.coaxial,
        activeDevice: 'stentriever',
        bgcBalloonInflated: true,
        aspirationPumpOn: false,
        devices: {
          ...readyState.coaxial.devices,
          aspiration: {
            ...readyState.coaxial.devices.aspiration,
            insertionMm: bgcStart.insertionMm,
            tipNodeId: bgcStart.tipNodeId,
            tipPosition: { ...bgcStart.tipPosition },
            pathNodeIds: [...bgcStart.pathNodeIds],
          },
        },
      },
    };

    // 3a. Unshielded bare pull at -14.0 mm/s across sharp ICA-T/M1 bend -> MUST trigger BEND_SHEAR_OFF!
    let sheared = unshieldedBase;
    for (let i = 0; i < 120; i++) {
      sheared = stepSimulationPhysics(sheared, rm1Graph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -14.0,
        fluoroPedalDown: true,
      });
      if (sheared.metrics.warnings.some((w) => w.code === 'BEND_SHEAR_OFF')) break;
    }
    expect(sheared.metrics.warnings.some((w) => w.code === 'BEND_SHEAR_OFF')).toBe(true);
    expect(sheared.thrombus.status).toBe('occluding');
    expect(sheared.thrombus.engagement).toBeCloseTo(0.15, 2);
    expect(sheared.metrics.passesAttempted).toBe(1);

    // 3b. Engaging Active Push-and-Fluff (+35% radial flare) + controlled -9.5 mm/s pull prevents shear-off -> clean mTICI 3!
    let fluffedPull = toggleStentPushFluff(unshieldedBase);
    expect(fluffedPull.coaxial.stentPushFluff).toBe(true);
    for (let i = 0; i < 450 && fluffedPull.thrombus.status !== 'extracted'; i++) {
      fluffedPull = stepSimulationPhysics(fluffedPull, rm1Graph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -9.5,
        fluoroPedalDown: true,
      });
    }
    expect(fluffedPull.metrics.warnings.some((w) => w.code === 'BEND_SHEAR_OFF')).toBe(false);
    expect(fluffedPull.thrombus.status).toBe('extracted');
    expect(fluffedPull.coaxial.stentPushFluff).toBe(false);
    expect(fluffedPull.metrics.mticiGrade).toBe('3');

    // 3c. SAVE-protected pull (6F aspiration docked at clot face + vacuum ON) also extracts cleanly with zero BEND_SHEAR_OFF!
    let savePull: SimulationState = {
      ...readyState,
      coaxial: {
        ...readyState.coaxial,
        activeDevice: 'stentriever',
        bgcBalloonInflated: true,
        aspirationPumpOn: true,
      },
    };
    for (let i = 0; i < 200 && savePull.thrombus.status !== 'extracted'; i++) {
      savePull = stepSimulationPhysics(savePull, rm1Graph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -9.0,
        fluoroPedalDown: true,
      });
    }
    expect(savePull.metrics.warnings.some((w) => w.code === 'BEND_SHEAR_OFF')).toBe(false);
    expect(savePull.thrombus.status).toBe('extracted');
    expect(savePull.metrics.mticiGrade).toBe('3');
  });

  it('v7 Tier 4 (#15 & #16): Cyclic 2 Hz RapidPulse unlocks firm-clot rim-lock & Local 3D Clot-Face Micro-CFD 1/d^2 sink decay + 35-deg bevel alignment', async () => {
    await initPhysicsWasm();

    // ------------------------------------------------------------------------
    // Part A (#15): Static vs Cyclic 2 Hz Porous Clot Ingestion on firm_calcified Carotid-T clot
    // ------------------------------------------------------------------------
    const carotidT = getBuiltInCaseById('carotid_t');
    const cGraph = carotidT.graph;
    let state = createInitialSimulationState(carotidT);
    expect(state.coaxial.aspirationMode).toBe('static');
    expect(state.microCfd?.active).toBe(false);

    const cClotPath = getPathFromRoot(cGraph, carotidT.initialClotNodeId);
    const cClotProxArc = cGraph.nodes[carotidT.initialClotNodeId].arcLengthFromRoot;

    // Track wire & 6F aspiration right up to the proximal firm_calcified clot face (~1.0 mm gap)
    let guard = 0;
    while (state.coaxial.devices.microwire.insertionMm < cClotProxArc + 2 && guard < 400) {
      const wire = state.coaxial.devices.microwire;
      for (let i = 0; i < cClotPath.length - 1; i++) {
        const node = cGraph.nodes[cClotPath[i]];
        const distAhead = node.arcLengthFromRoot - wire.insertionMm;
        if (distAhead >= -0.5 && distAhead <= 10 && node.childrenIds.length >= 2) {
          const opt = computeOptimalTorqueForBranch(cGraph, node, cClotPath[i + 1]);
          state = rotateActiveDeviceTorque(state, cGraph, opt - wire.torqueDeg);
          break;
        }
      }
      state = advanceActiveDevice(state, cGraph, 2.0, 0.05);
      guard++;
    }

    state = setActiveDevice(state, 'aspiration');
    guard = 0;
    while (state.coaxial.devices.aspiration.insertionMm < cClotProxArc - 1.2 && guard < 400) {
      state = advanceActiveDevice(state, cGraph, 1.5, 0.05);
      guard++;
    }

    // Align 35° bevel to optimal orientation for maximum suction capture
    let bestDeg = 0;
    let bestAlign = 0;
    for (let deg = 0; deg < 360; deg += 10) {
      const probe = rotateActiveDeviceTorque(
        state,
        cGraph,
        deg - state.coaxial.devices.aspiration.torqueDeg
      );
      if ((probe.coaxial.aspirationBevelAlign ?? 0) > bestAlign) {
        bestAlign = probe.coaxial.aspirationBevelAlign ?? 0;
        bestDeg = deg;
      }
    }
    state = rotateActiveDeviceTorque(
      state,
      cGraph,
      bestDeg - state.coaxial.devices.aspiration.torqueDeg
    );
    expect(state.coaxial.aspirationBevelAlign ?? 0).toBeGreaterThan(0.95);

    // Activate STATIC aspiration -> firm_calcified clot MUST hit frictional rim-lock (~0.42) & emit RIM_LOCKED!
    state = toggleAspirationPump(state);
    for (let i = 0; i < 70; i++) {
      state = stepSimulationPhysics(state, cGraph, 0.05, IDLE_INPUTS);
    }
    expect(state.coaxial.vacuumInHg).toBeLessThanOrEqual(-27.5);
    expect(state.coaxial.aspirationRimLocked).toBe(true);
    expect(state.coaxial.clotIngestionFrac ?? 0).toBeGreaterThanOrEqual(0.36);
    expect(state.coaxial.clotIngestionFrac ?? 0).toBeLessThanOrEqual(0.48);
    expect(state.thrombus.status).toBe('occluding');
    expect(state.metrics.warnings.some((w) => w.code === 'RIM_LOCKED')).toBe(true);

    // Switch to CYCLIC 2 Hz RapidPulse aspiration -> oscillates vacuum, unlocks rim-lock & corks cleanly!
    state = toggleAspirationMode(state);
    expect(state.coaxial.aspirationMode).toBe('cyclic');
    expect(state.metrics.warnings.some((w) => w.code === 'CYCLIC_ASPIRATION')).toBe(true);

    const audio = createCathLabAudio();
    audio.setEnabled(true);
    let minVac = 0;
    let maxVac = -30;
    for (let i = 0; i < 70; i++) {
      state = stepSimulationPhysics(state, cGraph, 0.05, IDLE_INPUTS);
      if (i >= 6) {
        minVac = Math.min(minVac, state.coaxial.vacuumInHg);
        maxVac = Math.max(maxVac, state.coaxial.vacuumInHg);
      }
      expect(() => audio.update(state, i * 50)).not.toThrow();
    }
    audio.dispose();

    // Verify 2 Hz cyclic vacuum oscillation swing (-18 <-> -28.6 inHg)
    expect(maxVac - minVac).toBeGreaterThanOrEqual(6.0);
    expect(state.coaxial.aspirationRimLocked).toBe(false);
    expect(state.coaxial.clotIngestionFrac ?? 0).toBeGreaterThanOrEqual(0.9);
    expect(state.thrombus.status).toBe('engaged');

    // Retract 6F aspiration under cyclic vacuum -> clean complete extraction (mTICI 3)!
    for (let i = 0; i < 160 && state.thrombus.status !== 'extracted'; i++) {
      state = stepSimulationPhysics(state, cGraph, 0.05, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: -8.5,
        fluoroPedalDown: true,
      });
    }
    expect(state.thrombus.status).toBe('extracted');
    expect(state.metrics.mticiGrade).toBe('3');

    // ------------------------------------------------------------------------
    // Part B (#16): Local 3D Clot-Face Micro-CFD Wake, 1/d^2 Sink Decay & 35° Bevel Alignment
    // ------------------------------------------------------------------------
    const rm1 = getBuiltInCaseById('rm1');
    const rGraph = rm1.graph;
    let mState = createInitialSimulationState(rm1);
    expect(mState.microCfd?.active).toBe(false);

    const rClotPath = getPathFromRoot(rGraph, rm1.initialClotNodeId);
    const rClotProxArc = rGraph.nodes[rm1.initialClotNodeId].arcLengthFromRoot;

    guard = 0;
    while (mState.coaxial.devices.microwire.insertionMm < rClotProxArc + 2 && guard < 400) {
      const wire = mState.coaxial.devices.microwire;
      for (let i = 0; i < rClotPath.length - 1; i++) {
        const node = rGraph.nodes[rClotPath[i]];
        const distAhead = node.arcLengthFromRoot - wire.insertionMm;
        if (distAhead >= -0.5 && distAhead <= 10 && node.childrenIds.length >= 2) {
          const opt = computeOptimalTorqueForBranch(rGraph, node, rClotPath[i + 1]);
          mState = rotateActiveDeviceTorque(mState, rGraph, opt - wire.torqueDeg);
          break;
        }
      }
      mState = advanceActiveDevice(mState, rGraph, 2.0, 0.05);
      guard++;
    }

    mState = setActiveDevice(mState, 'aspiration');
    guard = 0;
    while (mState.coaxial.devices.aspiration.insertionMm < rClotProxArc - 1.2 && guard < 400) {
      mState = advanceActiveDevice(mState, rGraph, 1.5, 0.05);
      guard++;
    }

    // Align bevel optimally
    let rBestDeg = 0;
    let rBestAlign = 0;
    for (let deg = 0; deg < 360; deg += 10) {
      const probe = rotateActiveDeviceTorque(
        mState,
        rGraph,
        deg - mState.coaxial.devices.aspiration.torqueDeg
      );
      if ((probe.coaxial.aspirationBevelAlign ?? 0) > rBestAlign) {
        rBestAlign = probe.coaxial.aspirationBevelAlign ?? 0;
        rBestDeg = deg;
      }
    }
    mState = rotateActiveDeviceTorque(
      mState,
      rGraph,
      rBestDeg - mState.coaxial.devices.aspiration.torqueDeg
    );
    mState = toggleAspirationPump(mState);

    for (let i = 0; i < 16; i++) {
      mState = stepSimulationPhysics(mState, rGraph, 0.05, IDLE_INPUTS);
    }

    const cfdAligned = mState.microCfd!;
    expect(cfdAligned.active).toBe(true);
    expect(cfdAligned.wakeCount).toBe(512);
    expect(cfdAligned.wakeData.length).toBe(512 * 7);
    expect(cfdAligned.tipToClotMm).toBeLessThanOrEqual(2.2);
    expect(cfdAligned.captureEfficiency).toBeGreaterThan(0.85);
    expect(cfdAligned.suctionForceN).toBeGreaterThan(0.16);

    let maxSpeedNorm = 0;
    for (let i = 0; i < cfdAligned.wakeCount; i++) {
      const b = i * 7;
      for (let k = 0; k < 7; k++) {
        expect(Number.isFinite(cfdAligned.wakeData[b + k])).toBe(true);
      }
      maxSpeedNorm = Math.max(maxSpeedNorm, cfdAligned.wakeData[b + 6]);
    }
    expect(maxSpeedNorm).toBeGreaterThan(0.35);

    // Rotate 35° bevel 180 deg away (facing outer wall) -> capture efficiency plunges & wall bypass spikes!
    let mMisaligned = rotateActiveDeviceTorque(mState, rGraph, 180);
    mMisaligned = stepSimulationPhysics(mMisaligned, rGraph, 0.05, IDLE_INPUTS);
    expect(mMisaligned.microCfd!.captureEfficiency).toBeLessThan(cfdAligned.captureEfficiency * 0.5);
    expect(mMisaligned.microCfd!.wallBypassFrac).toBeGreaterThan(cfdAligned.wallBypassFrac + 0.3);

    // Retract 6F catheter ~5.5 mm away from clot face (keeping aligned bevel) -> 1/d^2 sink decay drops capture < 0.25!
    let mFar = mState;
    for (let i = 0; i < 6; i++) {
      mFar = advanceActiveDevice(mFar, rGraph, -1.0, 0.05);
    }
    mFar = stepSimulationPhysics(mFar, rGraph, 0.05, IDLE_INPUTS);
    expect(mFar.microCfd!.tipToClotMm).toBeGreaterThanOrEqual(5.2);
    expect(mFar.microCfd!.captureEfficiency).toBeLessThan(0.25);
  });

  it('v8 complications & rescue: ophthalmic ledge snag/clearance, mechanical vasospasm + IA Verapamil, vessel perforation Cushing reflex + BGC tamponade & crisis/gantry audio', async () => {
    await initPhysicsWasm();
    const rm1 = getBuiltInCaseById('rm1');
    const graph = rm1.graph;
    const clotPath = getPathFromRoot(graph, rm1.initialClotNodeId);

    // ------------------------------------------------------------------------
    // (a) Ophthalmic Artery Ledge Snag & Bridging / 35° Bevel Clearance
    // ------------------------------------------------------------------------
    let ledgeState = createInitialSimulationState(rm1);
    expect(ledgeState.vasospasm?.active).toBe(false);
    expect(ledgeState.perforation?.active).toBe(false);
    expect(ledgeState.dynaCt?.spinMode).toBe('idle');

    // Find ophthalmic/siphon node along clot path
    const ledgeNodeId = clotPath.find((id) =>
      /(ophthalmic|supraclinoid|siphon)/i.test(graph.nodes[id].segmentName)
    );
    expect(ledgeNodeId).toBeDefined();
    const ledgeArc = graph.nodes[ledgeNodeId!].arcLengthFromRoot;

    // Advance wire across the ledge (keep microcatheter parked proximally so it does NOT bridge!)
    let guard = 0;
    while (ledgeState.coaxial.devices.microwire.insertionMm < ledgeArc + 14 && guard < 300) {
      const wire = ledgeState.coaxial.devices.microwire;
      for (let i = 0; i < clotPath.length - 1; i++) {
        const node = graph.nodes[clotPath[i]];
        const distAhead = node.arcLengthFromRoot - wire.insertionMm;
        if (distAhead >= -0.5 && distAhead <= 10 && node.childrenIds.length >= 2) {
          const opt = computeOptimalTorqueForBranch(graph, node, clotPath[i + 1]);
          ledgeState = rotateActiveDeviceTorque(ledgeState, graph, opt - wire.torqueDeg);
          break;
        }
      }
      ledgeState = advanceActiveDevice(ledgeState, graph, 2.0, 0.05);
      guard++;
    }

    // Select 6F Aspiration, misalign 35° bevel (< 0.78), and advance up to ophthalmic ledge
    ledgeState = setActiveDevice(ledgeState, 'aspiration');
    let worstDeg = 0;
    let worstAlign = 1;
    for (let deg = 0; deg < 360; deg += 15) {
      const probe = rotateActiveDeviceTorque(
        ledgeState,
        graph,
        deg - ledgeState.coaxial.devices.aspiration.torqueDeg
      );
      if ((probe.coaxial.aspirationBevelAlign ?? 1) < worstAlign) {
        worstAlign = probe.coaxial.aspirationBevelAlign ?? 1;
        worstDeg = deg;
      }
    }
    ledgeState = rotateActiveDeviceTorque(
      ledgeState,
      graph,
      worstDeg - ledgeState.coaxial.devices.aspiration.torqueDeg
    );
    expect(ledgeState.coaxial.aspirationBevelAlign ?? 1).toBeLessThan(0.5);

    // Pull microcatheter slightly behind aspiration so microcatheter is definitely not bridging
    guard = 0;
    while (!ledgeState.coaxial.ophthalmicLedgeSnagged && guard < 180) {
      ledgeState = advanceActiveDevice(ledgeState, graph, 2.0, 0.05);
      guard++;
    }
    expect(ledgeState.coaxial.ophthalmicLedgeSnagged).toBe(true);
    expect(ledgeState.metrics.warnings.some((w) => w.code === 'OPHTHALMIC_LEDGE')).toBe(true);

    // Measure damped advance speed while snagged (~8%)
    const beforeSnaggedIns = ledgeState.coaxial.devices.aspiration.insertionMm;
    const snaggedStep = advanceActiveDevice(ledgeState, graph, 2.0, 0.05);
    const snaggedDelta = snaggedStep.coaxial.devices.aspiration.insertionMm - beforeSnaggedIns;
    expect(snaggedDelta).toBeLessThan(0.35);

    // Clearance path 1: aligning 35° bevel (>= 0.78) clears the ophthalmic ledge & restores full tracking!
    let bevelCleared = rotateActiveDeviceTorque(ledgeState, graph, 180);
    expect(bevelCleared.coaxial.aspirationBevelAlign ?? 0).toBeGreaterThanOrEqual(0.85);
    expect(bevelCleared.coaxial.ophthalmicLedgeSnagged).toBe(false);
    const beforeClearIns = bevelCleared.coaxial.devices.aspiration.insertionMm;
    bevelCleared = advanceActiveDevice(bevelCleared, graph, 2.0, 0.05);
    expect(bevelCleared.coaxial.devices.aspiration.insertionMm - beforeClearIns).toBeGreaterThan(1.2);

    // Clearance path 2: advancing Microcatheter (3) > 4 mm ahead of snagged 6F Asp also clears the ledge!
    let microCleared = setActiveDevice(ledgeState, 'microcatheter');
    const aspIns = microCleared.coaxial.devices.aspiration.insertionMm;
    guard = 0;
    while (microCleared.coaxial.devices.microcatheter.insertionMm < aspIns + 6.0 && guard < 80) {
      microCleared = advanceActiveDevice(microCleared, graph, 2.0, 0.05);
      guard++;
    }
    expect(microCleared.coaxial.ophthalmicLedgeSnagged).toBe(false);

    // ------------------------------------------------------------------------
    // (b) Mechanical Vasospasm Constriction + IA Verapamil Full Relaxation
    // ------------------------------------------------------------------------
    let spasmState = createInitialSimulationState(rm1);
    // Mark clot extracted so patent M1/ICA flow is 1.0 before vasospasm
    spasmState = {
      ...spasmState,
      thrombus: { ...spasmState.thrombus, status: 'extracted', extractionProgress: 1 },
    };
    spasmState = stepSimulationPhysics(spasmState, graph, 0.05, IDLE_INPUTS);

    spasmState = triggerComplicationDrill(spasmState, graph, 'vasospasm');
    expect(spasmState.vasospasm?.active).toBe(true);
    expect(spasmState.vasospasm?.severity).toBeGreaterThanOrEqual(0.45);
    expect((spasmState.vasospasm?.affectedNodeIds.length ?? 0)).toBeGreaterThanOrEqual(3);
    expect(spasmState.metrics.warnings.some((w) => w.code === 'VASOSPASM')).toBe(true);

    // Step physics and verify Poiseuille (1 - severity)^2.6 flow drop along affected segment
    spasmState = stepSimulationPhysics(spasmState, graph, 0.05, IDLE_INPUTS);
    const spasmNodeId = spasmState.vasospasm!.affectedNodeIds[0];
    const flowDuringSpasm = spasmState.contrast.nodeFlowFactor[spasmNodeId] ?? 1;
    expect(flowDuringSpasm).toBeLessThan(0.45);

    // Infuse 5 mg IA Verapamil and step 6.5 seconds -> full resolution & restored flow!
    const infused = infuseIntraArterialVerapamil(spasmState);
    expect(infused.event.code).toBe('VERAPAMIL_INFUSED');
    spasmState = infused.state;
    expect(spasmState.vasospasm?.verapamilDoseMg).toBe(5);
    expect(spasmState.vasospasm?.verapamilActiveSec).toBeCloseTo(7.0, 2);

    for (let i = 0; i < 130; i++) {
      spasmState = stepSimulationPhysics(spasmState, graph, 0.05, IDLE_INPUTS);
    }
    expect(spasmState.vasospasm?.active).toBe(false);
    expect(spasmState.vasospasm?.severity).toBe(0);
    expect(spasmState.metrics.warnings.some((w) => w.code === 'VASOSPASM_RESOLVED')).toBe(true);
    expect(spasmState.contrast.nodeFlowFactor[spasmNodeId] ?? 0).toBeGreaterThan(0.85);

    // ------------------------------------------------------------------------
    // (c) Iatrogenic Vessel Perforation, Cushing Reflex & BGC Balloon Tamponade + Audio
    // ------------------------------------------------------------------------
    let perfState = createInitialSimulationState(rm1);
    perfState = triggerComplicationDrill(perfState, graph, 'perforation');
    expect(perfState.perforation?.active).toBe(true);
    expect(perfState.perforation?.sealed).toBe(false);
    expect(perfState.perforation?.position).not.toBeNull();
    expect(perfState.metrics.warnings.some((w) => w.code === 'VESSEL_PERFORATION')).toBe(true);

    // Step 4.5s WITHOUT BGC flow arrest -> extravasation & ICP climb, authentic Cushing reflex (BP ↑, HR ↓)!
    const audio = createCathLabAudio();
    audio.setEnabled(true);
    for (let i = 0; i < 90; i++) {
      perfState = stepSimulationPhysics(perfState, graph, 0.05, IDLE_INPUTS);
      expect(() =>
        audio.update(
          { ...perfState, dynaCt: { spinMode: i > 70 ? 'dynact' : 'idle', spinProgress: 0.5, completed: false } },
          i * 50
        )
      ).not.toThrow();
    }
    audio.dispose();

    const bleedUnarrested = perfState.perforation!.extravasationMl;
    expect(bleedUnarrested).toBeGreaterThan(2.5);
    expect(perfState.perforation!.plumeIntensity).toBeGreaterThan(0.35);
    expect(perfState.perforation!.icpMmHg).toBeGreaterThan(24);
    expect(perfState.perforation!.systolicBp).toBeGreaterThan(158);
    expect(perfState.perforation!.diastolicBp).toBeGreaterThan(86);
    expect(perfState.perforation!.heartRateBpm).toBeLessThan(62);

    // Inflate FlowGate2 BGC (B) for emergency balloon tamponade -> bleed damped 85% & seals in ~5.5s!
    perfState = toggleBgcBalloon(perfState);
    expect(perfState.coaxial.bgcBalloonInflated).toBe(true);

    const bleedAtInflate = perfState.perforation!.extravasationMl;
    for (let i = 0; i < 120; i++) {
      perfState = stepSimulationPhysics(perfState, graph, 0.05, IDLE_INPUTS);
    }
    expect(perfState.perforation!.sealed).toBe(true);
    expect(perfState.perforation!.tamponadeProgress).toBe(1);
    expect(perfState.perforation!.plumeIntensity).toBe(0);
    // Bleed volume added during 5.5s tamponade should be dramatically damped (< 0.65 mL vs ~3.0 mL unarrested!)
    expect(perfState.perforation!.extravasationMl - bleedAtInflate).toBeLessThan(0.65);
    expect(perfState.metrics.warnings.some((w) => w.code === 'PERFORATION_SEALED')).toBe(true);
  });

  it('v9 endoluminal wire biomechanics: mathematical zero wall escape across 360° & all zones (synthetic + TopCoW), compliant wall tenting + lateral shift vs rigid petrous, and elastic recoil', async () => {
    await initPhysicsWasm();

    // Helper: computes exact minimum radial distance from any 3D point `pt` to the live deformed vascular centerline
    // and returns the closest centerline point, unit radial direction, and interpolated live vessel radius.
    const measureDistanceToLiveCenterline = (
      graph: VascularGraph,
      deformedPos: Float32Array,
      pt: { x: number; y: number; z: number }
    ): {
      distMm: number;
      closestCenter: { x: number; y: number; z: number };
      radialDir: { x: number; y: number; z: number };
      radiusMm: number;
    } => {
      const idxMap = new Map<string, number>();
      for (let i = 0; i < graph.orderedNodeIds.length; i++) {
        idxMap.set(graph.orderedNodeIds[i], i);
      }
      let bestDist2 = Infinity;
      let bestCenter = { x: 0, y: 0, z: 0 };
      let bestRadius = 1.0;

      for (let i = 0; i < graph.orderedNodeIds.length; i++) {
        const id = graph.orderedNodeIds[i];
        const node = graph.nodes[id];
        const pId = node.parentId;
        if (!pId || !graph.nodes[pId]) continue;
        const pi = idxMap.get(pId);
        if (pi === undefined) continue;

        const ax = deformedPos[pi * 3];
        const ay = deformedPos[pi * 3 + 1];
        const az = deformedPos[pi * 3 + 2];
        const bx = deformedPos[i * 3];
        const by = deformedPos[i * 3 + 1];
        const bz = deformedPos[i * 3 + 2];
        const abx = bx - ax;
        const aby = by - ay;
        const abz = bz - az;
        const abLen2 = abx * abx + aby * aby + abz * abz;
        const t =
          abLen2 > 1e-8
            ? Math.max(
                0,
                Math.min(1, ((pt.x - ax) * abx + (pt.y - ay) * aby + (pt.z - az) * abz) / abLen2)
              )
            : 0;
        const cx = ax + abx * t;
        const cy = ay + aby * t;
        const cz = az + abz * t;
        const dx = pt.x - cx;
        const dy = pt.y - cy;
        const dz = pt.z - cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestDist2) {
          bestDist2 = d2;
          bestCenter = { x: cx, y: cy, z: cz };
          bestRadius = graph.nodes[pId].radius * (1 - t) + node.radius * t;
        }
      }

      const distMm = Math.sqrt(bestDist2);
      const radialDir =
        distMm > 1e-5
          ? {
              x: (pt.x - bestCenter.x) / distMm,
              y: (pt.y - bestCenter.y) / distMm,
              z: (pt.z - bestCenter.z) / distMm,
            }
          : { x: 1, y: 0, z: 0 };
      return { distMm, closestCenter: bestCenter, radialDir, radiusMm: bestRadius };
    };

    const assertZeroWallEscapeAcross360 = (
      baseState: SimulationState,
      graph: VascularGraph,
      label: string
    ) => {
      for (let deg = 0; deg < 360; deg += 30) {
        let s = rotateActiveDeviceTorque(
          baseState,
          graph,
          deg - baseState.coaxial.devices.microwire.torqueDeg
        );
        // Step physics with gentle forward pressure to exercise live wall tenting + folding
        for (let k = 0; k < 4; k++) {
          s = stepSimulationPhysics(s, graph, 0.04, {
            ...IDLE_INPUTS,
            advanceSpeedMmPerSec: k < 2 ? 4.0 : 0,
          });
        }
        const wire = s.coaxial.devices.microwire;
        const defPos = s.deformation!.positions;
        const contacts = s.deformation!.wallContacts;
        expect(wire.jTipPoints?.length, `${label} @${deg}° missing jTipPoints`).toBe(10);

        // Verify 0.000 mm seam between wire shaft tip and jTipPoints[0]
        const j0 = wire.jTipPoints![0];
        expect(
          Math.hypot(j0.x - wire.tipPosition.x, j0.y - wire.tipPosition.y, j0.z - wire.tipPosition.z)
        ).toBeLessThan(1e-3);

        // Check EVERY point in microwire.curvePoints AND microwire.jTipPoints!
        const allPts = [
          ...wire.curvePoints.map((p) => p.position),
          ...wire.jTipPoints!,
        ];
        for (let idx = 0; idx < allPts.length; idx++) {
          const pt = allPts[idx];
          const m = measureDistanceToLiveCenterline(graph, defPos, pt);
          const dirBulge = evalDirectionalWallBulgeMm(m.closestCenter, m.radialDir, contacts);
          const allowed = Math.max(0.06, m.radiusMm + dirBulge - 0.22) + 0.05;
          expect(
            m.distMm,
            `${label} @${deg}° pt[${idx}] escaped lumen: dist=${m.distMm.toFixed(3)} mm > allowed=${allowed.toFixed(3)} mm (r=${m.radiusMm.toFixed(2)}, bulge=${dirBulge.toFixed(2)})`
          ).toBeLessThanOrEqual(allowed);
        }
      }
    };

    const advanceWireToArc = (
      initial: SimulationState,
      graph: VascularGraph,
      targetPath: string[],
      targetArcMm: number
    ): SimulationState => {
      let s = initial;
      let guard = 0;
      while (s.coaxial.devices.microwire.insertionMm < targetArcMm && guard < 450) {
        const wire = s.coaxial.devices.microwire;
        for (let i = 0; i < targetPath.length - 1; i++) {
          const node = graph.nodes[targetPath[i]];
          const distAhead = node.arcLengthFromRoot - wire.insertionMm;
          if (distAhead >= -0.5 && distAhead <= 10 && node.childrenIds.length >= 2) {
            const opt = computeOptimalTorqueForBranch(graph, node, targetPath[i + 1]);
            s = rotateActiveDeviceTorque(s, graph, opt - wire.torqueDeg);
            break;
          }
        }
        s = advanceActiveDevice(s, graph, 2.0, 0.05);
        guard++;
      }
      return s;
    };

    // 1. Synthetic R-M1 (Cervical, Petrous, Cavernous Siphon, Supraclinoid, M1)
    const rm1 = getBuiltInCaseById('rm1');
    const rm1Path = getPathFromRoot(rm1.graph, rm1.initialClotNodeId);
    const rm1Init = createInitialSimulationState(rm1);

    // 1a. Cervical ICA: zero escape across all 360°
    assertZeroWallEscapeAcross360(rm1Init, rm1.graph, 'rm1-cervical');

    // 1b. Cavernous siphon & M1: zero escape across all 360°
    const siphonNode = rm1Path
      .map((id) => rm1.graph.nodes[id])
      .find((n) => /cavernous|siphon/i.test(n.segmentName));
    expect(siphonNode).toBeDefined();
    const atSiphon = advanceWireToArc(rm1Init, rm1.graph, rm1Path, siphonNode!.arcLengthFromRoot);
    assertZeroWallEscapeAcross360(atSiphon, rm1.graph, 'rm1-siphon');

    const m1Node = rm1Path
      .map((id) => rm1.graph.nodes[id])
      .find((n) => /\bM1\b/i.test(n.segmentName));
    expect(m1Node).toBeDefined();
    const atM1 = advanceWireToArc(rm1Init, rm1.graph, rm1Path, m1Node!.arcLengthFromRoot);
    assertZeroWallEscapeAcross360(atM1, rm1.graph, 'rm1-m1');

    // 1c. Tight M2 bend (`lm2_tortuous`): zero escape across all 360°
    const lm2 = getBuiltInCaseById('lm2_tortuous');
    const lm2Path = getPathFromRoot(lm2.graph, lm2.initialClotNodeId);
    const lm2M2Node = lm2Path
      .map((id) => lm2.graph.nodes[id])
      .find((n) => /\bM2\b/i.test(n.segmentName));
    expect(lm2M2Node).toBeDefined();
    const atM2 = advanceWireToArc(
      createInitialSimulationState(lm2),
      lm2.graph,
      lm2Path,
      lm2M2Node!.arcLengthFromRoot
    );
    assertZeroWallEscapeAcross360(atM2, lm2.graph, 'lm2-m2');

    // 1d. Real clinical TopCoW CTA #004: zero escape across all 360° near intracranial occlusion
    const topcow004 = loadRealTopCoWCase(REAL_CASE_SUMMARIES[0].id);
    const tcPath = getPathFromRoot(topcow004.graph, topcow004.initialClotNodeId);
    const tcClotArc = topcow004.graph.nodes[topcow004.initialClotNodeId].arcLengthFromRoot;
    const atTcM1 = advanceWireToArc(
      createInitialSimulationState(topcow004),
      topcow004.graph,
      tcPath,
      Math.max(20, tcClotArc - 6)
    );
    assertZeroWallEscapeAcross360(atTcM1, topcow004.graph, 'topcow004-m1');

    // 2. Compliant Supraclinoid/M1 Wall Tenting (> 0.15 mm) + Whole-Vessel Lateral Shift (> 0.25 mm)
    //    vs Rigid Bony Petrous Canal (bulge < 0.10 mm, shift < 0.20 mm) & Clean Elastic Recoil!
    let m1Push = createInitialSimulationState(rm1);
    m1Push = advanceWireToArc(m1Push, rm1.graph, rm1Path, m1Node!.arcLengthFromRoot - 2);
    // Find the torque angle producing strongest outer-wall press
    let peakPressDeg = 0;
    let peakContact = 0;
    for (let deg = 0; deg < 360; deg += 30) {
      const probe = rotateActiveDeviceTorque(
        m1Push,
        rm1.graph,
        deg - m1Push.coaxial.devices.microwire.torqueDeg
      );
      if ((probe.coaxial.devices.microwire.jTipWallContact ?? 0) > peakContact) {
        peakContact = probe.coaxial.devices.microwire.jTipWallContact ?? 0;
        peakPressDeg = deg;
      }
    }
    m1Push = rotateActiveDeviceTorque(
      m1Push,
      rm1.graph,
      peakPressDeg - m1Push.coaxial.devices.microwire.torqueDeg
    );

    const m1Idx = rm1.graph.orderedNodeIds.indexOf(m1Push.coaxial.devices.microwire.tipNodeId);
    let peakM1Bulge = 0;
    let peakM1Shift = 0;
    let sawWireContact = false;
    for (let k = 0; k < 18; k++) {
      m1Push = stepSimulationPhysics(m1Push, rm1.graph, 0.04, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: k < 8 ? 5.0 : 0.0,
      });
      peakM1Bulge = Math.max(peakM1Bulge, m1Push.deformation?.maxWallBulgeMm ?? 0);
      if ((m1Push.deformation?.wallContacts ?? []).some((c) => c.deviceId === 'microwire')) {
        sawWireContact = true;
      }
      if (m1Idx >= 0) {
        const rest = rm1.graph.nodes[rm1.graph.orderedNodeIds[m1Idx]].position;
        const pos = m1Push.deformation!.positions;
        const shift = Math.hypot(
          pos[m1Idx * 3] - rest.x,
          pos[m1Idx * 3 + 1] - rest.y,
          pos[m1Idx * 3 + 2] - rest.z
        );
        peakM1Shift = Math.max(peakM1Shift, shift);
      }
    }
    expect(sawWireContact).toBe(true);
    expect(peakM1Bulge).toBeGreaterThan(0.15);
    expect(peakM1Shift).toBeGreaterThan(0.25);

    // 3. Rotating J-tip 180° away + gentle retraction cleanly recoils wall bulge back toward 0!
    let recoilState = rotateActiveDeviceTorque(m1Push, rm1.graph, 180);
    for (let k = 0; k < 24; k++) {
      recoilState = stepSimulationPhysics(recoilState, rm1.graph, 0.04, {
        ...IDLE_INPUTS,
        advanceSpeedMmPerSec: k < 6 ? -4.0 : 0,
      });
    }
    const wireBulgeAfterRecoil = (recoilState.deformation?.wallContacts ?? [])
      .filter((c) => c.deviceId === 'microwire')
      .reduce((m, c) => Math.max(m, c.bulgeMm), 0);
    expect(wireBulgeAfterRecoil).toBeLessThan(0.02);
    expect(recoilState.deformation?.maxWallBulgeMm ?? 0).toBeLessThan(peakM1Bulge * 0.45);

    // 4. Bony Petrous ICA remains rigid: bulge < 0.10 mm & local shift < 0.20 mm!
    const petrousNode = rm1Path
      .map((id) => rm1.graph.nodes[id])
      .find((n) => /petrous/i.test(n.segmentName));
    expect(petrousNode).toBeDefined();
    let petrousPush = createInitialSimulationState(rm1);
    petrousPush = advanceWireToArc(petrousPush, rm1.graph, rm1Path, petrousNode!.arcLengthFromRoot);
    const petrousIdx = rm1.graph.orderedNodeIds.indexOf(petrousNode!.id);
    let peakPetrousBulge = 0;
    let peakPetrousShift = 0;
    for (let deg = 0; deg < 360; deg += 90) {
      petrousPush = rotateActiveDeviceTorque(
        petrousPush,
        rm1.graph,
        deg - petrousPush.coaxial.devices.microwire.torqueDeg
      );
      for (let k = 0; k < 8; k++) {
        petrousPush = stepSimulationPhysics(petrousPush, rm1.graph, 0.04, {
          ...IDLE_INPUTS,
          advanceSpeedMmPerSec: k < 3 ? 2.5 : 0,
        });
        const wireContacts = (petrousPush.deformation?.wallContacts ?? []).filter(
          (c) => c.deviceId === 'microwire'
        );
        for (const c of wireContacts) {
          peakPetrousBulge = Math.max(peakPetrousBulge, c.bulgeMm);
        }
        if (petrousIdx >= 0) {
          const pos = petrousPush.deformation!.positions;
          const shift = Math.hypot(
            pos[petrousIdx * 3] - petrousNode!.position.x,
            pos[petrousIdx * 3 + 1] - petrousNode!.position.y,
            pos[petrousIdx * 3 + 2] - petrousNode!.position.z
          );
          peakPetrousShift = Math.max(peakPetrousShift, shift);
        }
      }
    }
    expect(peakPetrousBulge).toBeLessThan(0.1);
    expect(peakPetrousShift).toBeLessThan(0.2);
  });
});

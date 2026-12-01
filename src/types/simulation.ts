/**
 * NeuroVIST Core Domain Types & Shared Interfaces
 *
 * COORDINATE SYSTEM CONVENTION (DICOM LPS, units in millimeters):
 *   +X = Patient LEFT  (appears on VIEWER'S RIGHT in standard AP 0° view)
 *   -X = Patient RIGHT (appears on VIEWER'S LEFT  in standard AP 0° view)
 *   +Y = Patient POSTERIOR (occiput; appears on VIEWER'S RIGHT in Left Lateral LAO +90° view)
 *   -Y = Patient ANTERIOR  (nose/face; appears on VIEWER'S LEFT in Left Lateral LAO +90° view)
 *   +Z = Patient SUPERIOR  (vertex; UP on both AP and Lateral monitors)
 *   -Z = Patient INFERIOR  (aortic arch / neck; DOWN on monitors)
 *   Origin (0, 0, 0) ≈ Sella turcica / Circle of Willis center.
 */

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export type VesselTerritory =
  | 'aorta'
  | 'right_ica'
  | 'left_ica'
  | 'right_eca'
  | 'left_eca'
  | 'right_mca'
  | 'left_mca'
  | 'right_aca'
  | 'left_aca'
  | 'posterior';

export interface VesselNode {
  id: string;
  position: Vec3; // mm in LPS
  radius: number; // lumen radius in mm (e.g., 1.2 - 3.5 mm)
  parentId: string | null;
  childrenIds: string[];
  segmentName: string; // e.g., "R-ICA Cavernous", "R-MCA M1", "R-MCA M2 Superior"
  territory: VesselTerritory;
  arcLengthFromRoot: number; // cumulative mm along path from root node
  tangent: Vec3; // unit forward direction toward distal branches
  curvature: number; // local curvature (1/mm), drives catheter friction/stiffness
  isTargetTerritory?: boolean; // downstream territory used to grade mTICI reperfusion
  calcification?: number; // 0..1 stenotic plaque rigidity
}

export interface VenousSinusPath {
  id: string;
  name: string;
  points: Vec3[];
  radii: number[];
  territory: VesselTerritory;
}

export interface VascularGraph {
  id: string;
  rootNodeId: string;
  nodes: Record<string, VesselNode>;
  orderedNodeIds: string[]; // topological BFS order from root
  boundsMin: Vec3;
  boundsMax: Vec3;
  recommendedAccessNodeId: string; // default guide catheter starting node
  archType: 'Type I' | 'Type II' | 'Type III' | 'Bovine' | 'Custom';
  /** Optional 3D cerebral venous sinuses & cortical veins for authentic tri-phasic DSA drainage */
  venousSinuses?: VenousSinusPath[];
}

export type ThrombusFirmness = 'soft' | 'mixed' | 'firm_calcified';

export interface ThrombusState {
  id: string;
  anchorNodeId: string; // proximal center node where thrombus sits
  coveredNodeIds: string[]; // contiguous vessel nodes blocked by thrombus
  lengthMm: number; // typically 8..22 mm
  firmness: ThrombusFirmness;
  /** 0 = intact occlusive clot, 1 = completely retrieved/removed */
  extractionProgress: number;
  /** 0 = unengaged, 1 = fully integrated into stentriever or corked in aspiration catheter */
  engagement: number;
  /** Current world position of clot center while being dragged out */
  currentPosition: Vec3;
  /** Current node ID while being dragged proximally */
  currentNodeId: string;
  /** Active (still blocking vessel) vs removed into guide catheter */
  status: 'occluding' | 'engaged' | 'retrieving' | 'extracted' | 'fragmented';
  /** Secondary distal emboli created if operator retrieves recklessly without flow arrest */
  distalEmboliNodeIds: string[];
}

export type ImagingModality = 'CTA' | 'TOF-MRA' | '3DRA' | '2D-ANGIO';

export interface MedicalVolume {
  id: string;
  modality: ImagingModality;
  patientLabel: string;
  dims: [number, number, number]; // [nx, ny, nz]
  spacing: [number, number, number]; // [dx, dy, dz] in mm
  origin: Vec3; // LPS mm coordinate of voxel (0, 0, 0)
  /** Raw Hounsfield Units (CTA) or signal intensity (MRA) in flat Z-major order: idx = x + y*nx + z*nx*ny */
  data: Int16Array;
  minVal: number;
  maxVal: number;
  defaultWindow: number;
  defaultLevel: number;
  vesselThresholdDefault: number;
  /** Optional 2D source image data URL if imported from a 2D CTA/Angio PNG/JPEG */
  source2DImageUrl?: string;
  /** True when loaded from a real clinical CT/MR patient dataset (e.g., TopCoW 2024) */
  isRealScan?: boolean;
  /** Source dataset attribution label */
  datasetSource?: string;
  /** Original clinical scanner matrix dimensions prior to browser resampling */
  originalDims?: [number, number, number];
  /** Original clinical voxel spacing in mm prior to browser resampling */
  originalSpacing?: [number, number, number];
  /** Optional expert multi-class Circle of Willis segmentation mask aligned to volume.dims (0=bg, 1..15 TopCoW classes) */
  segmentationMask?: Uint8Array;
}

export interface ClinicalCase {
  id: string;
  title: string;
  subtitle: string;
  patientAge: number;
  patientSex: 'M' | 'F';
  nihss: number;
  onsetMinutes: number;
  aspectsScore: number;
  occlusionLabel: string;
  archType: 'Type I' | 'Type II' | 'Type III' | 'Bovine' | 'Custom';
  difficulty: 'Standard' | 'Challenging' | 'Complex';
  clinicalSummary: string;
  modality: ImagingModality;
  recommendedPlaneA: CArmAngles;
  recommendedPlaneB: CArmAngles;
  initialClotNodeId: string;
  initialClotLengthMm: number;
  initialClotFirmness: ThrombusFirmness;
  graph: VascularGraph;
  volume: MedicalVolume;
  isCustomImport?: boolean;
  /** True for real-world anonymized clinical datasets (e.g., TopCoW 2024 CTA / TOF-MRA) */
  isRealData?: boolean;
  datasetSource?: string;
  datasetLicense?: string;
  datasetUrl?: string;
  anatomyVariantNote?: string;
}

export interface CArmAngles {
  /** Left/Right Anterior Oblique in degrees (-90 RAO .. +90 LAO). 0 = true AP, +90 = Left Lateral */
  laoRao: number;
  /** Cranial/Caudal tilt in degrees (-45 CAUD .. +45 CRAN) */
  cranCaud: number;
  /** Field of View in cm (32, 22, 16, 11) */
  fovCm: number;
  /** Table pan offsets in mm in detector coordinates */
  panX: number;
  panY: number;
  /** Collimation shutter closure 0 (wide open) to 0.42 (tightly collimated) */
  collimationX: number;
  collimationY: number;
}

export type FluoroMode = 'fluoro' | 'dsa' | 'roadmap';

export type DeviceId = 'bgc' | 'aspiration' | 'microcatheter' | 'microwire' | 'stentriever';

export interface DeviceCurvePoint {
  position: Vec3;
  nodeId: string;
  radiusMm: number;
  wallContact: number; // 0..1 proximity/pressure against vessel wall
}

export interface DeviceState {
  id: DeviceId;
  name: string;
  shortName: string;
  modelName: string; // e.g., "FlowGate2 8F", "SOFIA Plus 6F", "Phenom 21", "Synchro-2 0.014", "Solitaire X 4x20"
  outerDiameterMm: number;
  color: string; // 3D Vascular Twin tint
  /** Insertion length in mm along current tracked path from vascular root */
  insertionMm: number;
  /** Active tracked ordered sequence of node IDs from root to tip */
  pathNodeIds: string[];
  /** Current distal tip 3D position */
  tipPosition: Vec3;
  /** Current distal tip node ID */
  tipNodeId: string;
  /** Sub-segment interpolation 0..1 from tipNodeId toward next node */
  tipSubT: number;
  /** 3D sampled centerline points of the device currently inside the vasculature */
  curvePoints: DeviceCurvePoint[];
  /** Wire torque rotation angle in degrees (0..360), steers J-tip at bifurcations */
  torqueDeg: number;
  /** v9: Actual distal tip torque angle after cumulative Capstan torsional lag across bends */
  distalTorqueDeg?: number;
  /** v9: Physics-solved, lumen-constrained, elastically deflected 3D LPS J-tip curve (shared by 3D Twin & Biplane Fluoro) */
  jTipPoints?: Vec3[];
  /** v9: Distal J-tip radial contact intensity against the inner arterial wall (0..1) */
  jTipWallContact?: number;
  /** v9: Elastic folding / protective knuckle deflection of the soft nitinol J-tip (0..1) */
  jTipDeflection?: number;
  /** True when the device is currently inserted into the patient */
  inserted: boolean;
  /** Local tip force resistance (0..25 N, VIST HapticRealism range) */
  tipForceN: number;
  /** True when over-pushed against wall/occlusion causing prolapse/buckling */
  buckling: boolean;
}

export interface CoaxialSystemState {
  activeDevice: DeviceId;
  devices: Record<DeviceId, DeviceState>;
  /** 8F Balloon Guide Catheter proximal occlusion balloon inflated */
  bgcBalloonInflated: boolean;
  /** Aspiration pump active on 6F intermediate/aspiration catheter */
  aspirationPumpOn: boolean;
  /** Tier 4 (#15): Static (-28 inHg) vs Cyclic RapidPulse/ALGO (1-3 Hz -18..-28 inHg) vacuum mode */
  aspirationMode?: 'static' | 'cyclic';
  /** Current vacuum gauge reading in inHg (0 to -29) */
  vacuumInHg: number;
  /** Tier 4 (#15): Porous viscoelastic clot ingestion progress into 6F catheter mouth (0..1) */
  clotIngestionFrac?: number;
  /** Tier 4 (#15): True when a firm fibrin clot stalls at the 6F rim under static suction */
  aspirationRimLocked?: boolean;
  /** Tier 4 (#16): 35° angled aspiration bevel alignment toward proximal clot meniscus (0..1) */
  aspirationBevelAlign?: number;
  /** v8: True when large-bore 6F aspiration tip snags on the ophthalmic siphon ostium ledge */
  ophthalmicLedgeSnagged?: boolean;
  /** Stentriever deployed fraction: 0 = sheathed inside microcatheter, 1 = fully unsheathed across clot */
  stentrieverDeployed: number;
  /** 0..1 clot integration timer while stentriever is open across thrombus */
  stentIntegration: number;
  /** Tier 1: Active Push-and-Fluff axial compression active (boosts radial bite +35% at +20% wall strain) */
  stentPushFluff?: boolean;
  /** Tier 1: Effective stentriever radial expansion multiplier (1.0 baseline, ~1.35 Push-and-Fluff) */
  stentRadialBoost?: number;
  /** True once wire is withdrawn so stentriever can be loaded into microcatheter */
  microwireWithdrawnForStent: boolean;
  /** Total haptic resistance felt by operator on active device (Newtons, 0..25 N) */
  hapticForceN: number;
  /** Maximum vessel wall stress 0..1 across all devices */
  maxWallStress: number;
  /** Live human-readable bifurcation hint when tip is approaching a junction */
  upcomingBifurcation: {
    parentName: string;
    selectedBranchName: string;
    alternativeBranchName: string;
    alignmentScore: number; // -1..1
  } | null;
}

export interface ContrastInjectionState {
  injecting: boolean;
  rateMlPerSec: number; // 2..8 mL/s
  sourceDevice: 'bgc' | 'aspiration' | 'microcatheter';
  /** Per-node iodine contrast concentration 0..1 */
  nodeConcentration: Record<string, number>;
  /** Per-node blood flow velocity multiplier 0..1 (0 = occluded/arrested, 1 = normal flow) */
  nodeFlowFactor: Record<string, number>;
  /** Parenchymal capillary blush intensity 0..1 by territory */
  capillaryBlush: Record<VesselTerritory, number>;
  /** Peak vessel opacification snapshot captured for Roadmap overlay */
  roadmapConcentrations: Record<string, number>;
  /** v5: Per-node Peak Opacification (Max-Hold) tracked across each DSA run for Siemens ClearRoadmap */
  peakNodeConcentration?: Record<string, number>;
  roadmapCaptured: boolean;
  /** Time since last DSA acquisition started (seconds) */
  dsaElapsedSec: number;
  dsaActive: boolean;
  /** v2: Two-layer parabolic Poiseuille bolus concentrations (fast core 1.5u & slow endothelial wall 0.5u) */
  nodeCoreConcentration?: Float32Array;
  nodeWallConcentration?: Float32Array;
  /** v2: Cortical vein & dural venous sinus drainage intensity 0..1 per territory (3.2–9.0s venous phase) */
  venousPhaseByTerritory?: Record<VesselTerritory, number>;
  /** v2: Active retrograde contrast reflux into proximal ICA/ECA during forceful injection (0..1) */
  refluxIntensity?: number;
  /** v2: Dominant angiographic timing phase */
  angiographicPhase?: 'idle' | 'arterial' | 'capillary' | 'venous';
  /** v2: Clinical DSA Pixel-Shift mask registration offset in detector pixels (-4..+4) */
  pixelShiftX?: number;
  pixelShiftY?: number;
  /** v2: Clinical DSA Landmarking anatomical bone mix (0..0.25) */
  landmarkMix?: number;
}

export interface FluidParticleBuffer {
  /** Number of active particles in data */
  count: number;
  /** Stride-6 packed Float32Array: [x, y, z, kind (0=RBC,1=Contrast,2=Embolus), alpha, speedMmPerSec] */
  data: Float32Array;
}

/** Tier 4 (#16): Hybrid 1D Tree <-> Local 3D Clot-Face Micro-CFD Wake state */
export interface MicroCfdState {
  active: boolean;
  /** Distance from 6F aspiration bevel tip to proximal clot face (mm) */
  tipToClotMm: number;
  /** Effective 1/d^2 sink-flow capture efficiency x bevel alignment (0..1) */
  captureEfficiency: number;
  /** Local 3D hydrodynamic suction force acting on the thrombus face (Newtons) */
  suctionForceN: number;
  /** Eccentric off-axis wall bypass leakage fraction (0..1) */
  wallBypassFrac: number;
  /** Proximal meniscus pulsatile vortex swirl intensity (0..1) */
  vortexIntensity: number;
  /** Active 3D wake tracer count (up to 512) */
  wakeCount: number;
  /** Stride-7 packed Float32Array: [x, y, z, vx, vy, vz, speedNorm] in LPS mm */
  wakeData: Float32Array;
}

/** v8: Catheter-induced mechanical vasospasm & IA Verapamil rescue state */
export interface VasospasmState {
  active: boolean;
  /** Fractional lumen constriction 0..0.62 (vascular resistance surges as (1 - s)^-4) */
  severity: number;
  /** Primary affected vessel segment label */
  segmentName: string;
  /** Affected node IDs where live vessel caliber is constricted */
  affectedNodeIds: string[];
  /** Remaining IA Verapamil infusion relaxation time in seconds (0 = inactive) */
  verapamilActiveSec: number;
  /** Cumulative IA Verapamil dose administered (mg) */
  verapamilDoseMg: number;
}

/** v8: Iatrogenic vessel perforation, SAH extravasation & balloon tamponade rescue */
export interface PerforationState {
  active: boolean;
  /** True once sustained BGC flow arrest / tamponade seals the arterial rent */
  sealed: boolean;
  /** Perforation site 3D LPS coordinates in mm */
  position: Vec3 | null;
  nodeId: string | null;
  segmentName: string;
  /** Cumulative subarachnoid hemorrhage / extravasated blood+contrast volume (mL) */
  extravasationMl: number;
  /** Instantaneous pulsatile contrast extravasation plume intensity (0..1) */
  plumeIntensity: number;
  /** Intracranial pressure in mmHg (baseline 12 -> up to 44 during active bleed) */
  icpMmHg: number;
  /** Continuous BGC balloon tamponade hemostasis progress (0..1; seals at 1.0) */
  tamponadeProgress: number;
  /** Live Cushing reflex vitals modulation */
  heartRateBpm: number;
  systolicBp: number;
  diastolicBp: number;
}

/** v8: Pre-Op Patient-Specific Vascular Twin Clinical Anatomy Intelligence */
export interface PreOpAnatomySummary {
  archType: 'Type I' | 'Type II' | 'Type III';
  siphonTortuosityGrade: 'Grade I' | 'Grade II' | 'Grade III' | 'Grade IV';
  siphonTortuosityIndex: number;
  targetCaliberMm: number;
  clotToBifurcationMm: number;
  recommendedPlaneA: { laoRaoDeg: number; cranCaudDeg: number; label: string };
  recommendedStrategy:
    | 'Solumbra (Stentriever + 6F Asp)'
    | 'ADAPT Direct Aspiration'
    | 'SAVE + Push-and-Fluff';
  difficultyNote: string;
}

/** v8: Cranial Entrance Peak Skin Dose (PSD) ALARA Heatmap (*Siemens CAREguard*) */
export interface SkinDoseMapState {
  cols: number;
  rows: number;
  /** Entrance skin dose grid in mGy (length = cols * rows) */
  gridMgy: Float32Array;
  /** Peak Skin Dose (PSD) in mGy */
  peakSkinDoseMgy: number;
  hotspotLaoRaoDeg: number;
  hotspotCranCaudDeg: number;
  /** Calm ALARA guidance when PSD rises near deterministic thresholds */
  alaraAdvice: string | null;
}

/** v8: In-room 200-deg 3DRA working-angle spin & Table-Side DynaCT check state */
export interface DynaCtState {
  spinMode: 'idle' | '3dra' | 'dynact';
  spinProgress: number;
  completed: boolean;
}

/** v9: Localized directional arterial wall tenting/bulging from wire J-tip or catheter wall contact */
export interface WallBulgeContact {
  /** 3D LPS contact center on the live deformed vessel (mm) */
  position: Vec3;
  /** Unit outward radial direction in LPS along which the vessel wall bulges */
  normal: Vec3;
  /** Outward radial wall bulge amplitude in mm (0..1.15 mm depending on vessel compliance & zone) */
  bulgeMm: number;
  /** Smooth spatial/axial influence radius in mm (typically 4.5..8.5 mm) */
  radiusOfInfluenceMm: number;
  /** Normalized local endothelial tenting strain 0..1 */
  strain: number;
  /** Closest vascular graph node ID */
  nodeId: string;
  /** Source device exerting wall contact force */
  deviceId: DeviceId;
}

export interface ArterialDeformationState {
  /** Live displaced 3D LPS positions aligned with graph.orderedNodeIds (length = N * 3) */
  positions: Float32Array;
  /** Normalized per-node wall strain / traction stress 0..1 (length = N) */
  wallStrain: Float32Array;
  /** Maximum vessel displacement ("vessel shift") across all intracranial nodes in mm */
  maxShiftMm: number;
  /** Peak vessel straightening displacement in carotid siphon / M1 in mm */
  straighteningMm: number;
  /** 7-harmonic Ford (2005) 72 BPM cardiac cycle phase 0..1 */
  cardiacPhase: number;
  /** Instantaneous pulsatile blood velocity multiplier (~0.62..1.66) */
  cardiacFlowFactor: number;
  /** True when Rust/WASM XPBD Cosserat kernel is actively driving physics */
  wasmActive: boolean;
  /** v9: Live localized directional wall tenting/bulging contacts from wire J-tip & catheters */
  wallContacts?: WallBulgeContact[];
  /** v9: Peak localized outward radial arterial wall bulge in mm */
  maxWallBulgeMm?: number;
}

export type MTICIGrade = '0' | '1' | '2a' | '2b' | '2c' | '3';

export interface SafetyWarning {
  id: string;
  timestampSec: number;
  severity: 'info' | 'warning' | 'critical';
  code: string;
  message: string;
}

export interface ProctorStep {
  id: string;
  title: string;
  detail: string;
  completed: boolean;
  active: boolean;
}

export interface ProcedureMetrics {
  procedureElapsedSec: number;
  fluoroTimeSec: number;
  dsaRunsCount: number;
  dapMgyCm2: number; // Dose Area Product in mGy·cm²
  contrastUsedMl: number;
  peakForceN: number;
  wallTraumaEvents: number;
  passesAttempted: number;
  reperfusionPercent: number; // 0..100% of target territory perfused
  mticiGrade: MTICIGrade;
  controlDsaPerformed: boolean;
  warnings: SafetyWarning[];
  proctorSteps: ProctorStep[];
  overallScore: number; // 0..100 proficiency score
}

export interface SimulationState {
  caseId: string;
  running: boolean;
  fluoroPedalDown: boolean;
  fluoroMode: FluoroMode;
  show3DOverlayOnFluoro: boolean;
  showVesselLabels: boolean;
  proctorEnabled: boolean;
  /** Tier 1: Fellowship Blind Exam Mode (hides 3D Twin, Proctor, Guidance Strip, Auto Demo, live mTICI) */
  examMode?: boolean;
  autopilotActive: boolean;
  autopilotPhase: string;
  planeA: CArmAngles;
  planeB: CArmAngles;
  coaxial: CoaxialSystemState;
  thrombus: ThrombusState;
  contrast: ContrastInjectionState;
  metrics: ProcedureMetrics;
  /** v2: Coupled deformable artery state (straightening, M1/M2 traction shift, cardiac pulsation) */
  deformation?: ArterialDeformationState;
  /** v2: Live Lagrangian RBC / Iodine Contrast / Micro-Emboli GPU particle stream */
  particles?: FluidParticleBuffer;
  /** Tier 4 (#16): Local 3D clot-face micro-CFD sink-flow & wake tracer state */
  microCfd?: MicroCfdState;
  /** v8: Dynamic catheter-induced mechanical vasospasm & IA Verapamil rescue */
  vasospasm?: VasospasmState;
  /** v8: Iatrogenic vessel perforation, SAH extravasation & balloon tamponade rescue */
  perforation?: PerforationState;
  /** v8: Cranial entrance Peak Skin Dose (PSD) ALARA heatmap state */
  skinDose?: SkinDoseMapState;
  /** v8: In-room 3DRA spin & Table-Side DynaCT state */
  dynaCt?: DynaCtState;
}

export interface DsaCineFrameMeta {
  index: number;
  elapsedSec: number;
  phase: 'mask' | 'arterial' | 'capillary' | 'venous';
  hasRoadmapSnapshot: boolean;
}

export interface IflowRoiCurve {
  id: 'roi1' | 'roi2';
  label: string;
  /** Normalized monitor coordinates (0..1) */
  nx: number;
  ny: number;
  ttpSec: number;
  peakDensity: number;
  /** Sampled [elapsedSec, normalizedDensity 0..1] pairs */
  samples: Array<{ t: number; v: number }>;
}

export interface IflowAnalysisSummary {
  roi1: IflowRoiCurve;
  roi2: IflowRoiCurve;
  /** Cerebral Circulation Time (roi2.ttpSec - roi1.ttpSec) in seconds */
  cctSec: number;
  maxTimeSec: number;
}

export interface ProcedureTimelineSample {
  tSec: number;
  tipForceN: number;
  vesselShiftMm: number;
  reperfusionPercent: number;
  fluoroOn: boolean;
  eventCode?: string;
}

export interface ProcedureReportData {
  timeline: ProcedureTimelineSample[];
  baselineDsaDataUrl: string | null;
  controlDsaDataUrl: string | null;
  examModeUsed: boolean;
}

export interface SegmentationSettings {
  thresholdHu: number;
  skullStripEnabled: boolean;
  minBranchRadiusMm: number;
  smoothingIterations: number;
}

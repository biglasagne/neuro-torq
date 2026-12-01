/* tslint:disable */
/* eslint-disable */

/**
 * Main zero-allocation-per-frame NeuroVIST v2-v7 Rust/WASM biomechanics & hemodynamics kernel.
 * All arrays are index-aligned with `VascularGraph.orderedNodeIds` (0..N-1).
 */
export class NeuroVistKernel {
    free(): void;
    [Symbol.dispose](): void;
    angiographic_phase_code(): number;
    bevel_align(): number;
    cap_blush_ptr(): number;
    capture_efficiency(): number;
    cardiac_flow_factor(): number;
    cardiac_phase(): number;
    clot_ingestion_frac(): number;
    clot_wall_traction_n(): number;
    core_conc_ptr(): number;
    flow_factor_ptr(): number;
    max_shift_mm(): number;
    micro_cfd_active(): boolean;
    micro_cfd_wake_count(): number;
    micro_cfd_wake_ptr(): number;
    /**
     * Constructs a new physics kernel bound to a patient's `VascularGraph`.
     */
    constructor(positions_mm: Float32Array | number[], radii_mm: Float32Array | number[], parents: Int32Array | number[], zones: Uint8Array | number[], calcifications: Float32Array | number[], territories: Uint8Array | number[], is_target: Uint8Array | number[], clot_phenotype: number, clot_length_mm: number);
    num_nodes(): number;
    particle_count(): number;
    particles_ptr(): number;
    pore_fluid_expelled(): number;
    reflux_intensity(): number;
    /**
     * Resets capillary & venous compartments cleanly at the onset of a fresh DSA acquisition run.
     */
    reset_contrast_run(): void;
    /**
     * Resets vessel deformation, contrast fields, micro-CFD, porous thrombus state, and particles back to baseline rest state.
     */
    reset(): void;
    rim_locked(): boolean;
    /**
     * Synchronizes one endovascular device rod (0=bgc, 1=asp, 2=mc, 3=wire, 4=stent) to its tracked vessel path.
     */
    set_device_path(device_id: number, inserted: boolean, vessel_path_indices: Uint16Array | number[], torque_deg: number): void;
    /**
     * Spawns visible Lagrangian micro-embolus fragments (`kind = 2`) at a vessel node.
     */
    spawn_micro_emboli(node_idx: number, count: number): void;
    /**
     * Advances the unified coupled physics kernel by one frame `dt_sec`:
     * - XPBD Cosserat rods + deformable spring-tethered cerebral arteries
     * - Ford (2005) 7-harmonic 72 BPM pulsatile O(N) Poiseuille hydraulic network
     * - 2-layer parabolic TVD contrast transport + retrograde reflux + 3-phase angiography
     * - Up to 3,072 Lagrangian particles packed in stride-6 LPS mm coordinates
     */
    step(dt_sec: number, clot_core_nodes: Uint16Array | number[], clot_active: boolean, clot_anchor_idx: number, clot_retrieving: boolean, pull_speed_mm_s: number, emboli_nodes: Uint16Array | number[], injecting: boolean, injection_node_idx: number, injection_rate_ml_s: number, bgc_inflated: boolean, bgc_tip_node_idx: number, aspiration_on: boolean, aspiration_tip_node_idx: number, vacuum_inhg: number, corking_frac: number, stent_deployed: number, stent_radial_boost: number, aspiration_cyclic: boolean, aspiration_torque_deg: number, tip_to_clot_mm_hint: number): void;
    straightening_mm(): number;
    suction_force_n(): number;
    tip_to_clot_mm(): number;
    total_conc_ptr(): number;
    venous_phase_ptr(): number;
    vessel_positions_ptr(): number;
    vortex_intensity(): number;
    wall_bypass_frac(): number;
    wall_conc_ptr(): number;
    wall_strain_ptr(): number;
}

/**
 * Expose WASM linear memory so TypeScript can construct zero-copy Float32Array views cleanly.
 */
export function wasm_memory(): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_neurovistkernel_free: (a: number, b: number) => void;
    readonly neurovistkernel_angiographic_phase_code: (a: number) => number;
    readonly neurovistkernel_bevel_align: (a: number) => number;
    readonly neurovistkernel_cap_blush_ptr: (a: number) => number;
    readonly neurovistkernel_capture_efficiency: (a: number) => number;
    readonly neurovistkernel_cardiac_flow_factor: (a: number) => number;
    readonly neurovistkernel_cardiac_phase: (a: number) => number;
    readonly neurovistkernel_clot_ingestion_frac: (a: number) => number;
    readonly neurovistkernel_clot_wall_traction_n: (a: number) => number;
    readonly neurovistkernel_core_conc_ptr: (a: number) => number;
    readonly neurovistkernel_flow_factor_ptr: (a: number) => number;
    readonly neurovistkernel_max_shift_mm: (a: number) => number;
    readonly neurovistkernel_micro_cfd_active: (a: number) => number;
    readonly neurovistkernel_micro_cfd_wake_count: (a: number) => number;
    readonly neurovistkernel_micro_cfd_wake_ptr: (a: number) => number;
    readonly neurovistkernel_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number) => number;
    readonly neurovistkernel_num_nodes: (a: number) => number;
    readonly neurovistkernel_particle_count: (a: number) => number;
    readonly neurovistkernel_particles_ptr: (a: number) => number;
    readonly neurovistkernel_pore_fluid_expelled: (a: number) => number;
    readonly neurovistkernel_reflux_intensity: (a: number) => number;
    readonly neurovistkernel_reset: (a: number) => void;
    readonly neurovistkernel_reset_contrast_run: (a: number) => void;
    readonly neurovistkernel_rim_locked: (a: number) => number;
    readonly neurovistkernel_set_device_path: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly neurovistkernel_spawn_micro_emboli: (a: number, b: number, c: number) => void;
    readonly neurovistkernel_step: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number, t: number, u: number, v: number, w: number, x: number) => void;
    readonly neurovistkernel_straightening_mm: (a: number) => number;
    readonly neurovistkernel_suction_force_n: (a: number) => number;
    readonly neurovistkernel_tip_to_clot_mm: (a: number) => number;
    readonly neurovistkernel_total_conc_ptr: (a: number) => number;
    readonly neurovistkernel_venous_phase_ptr: (a: number) => number;
    readonly neurovistkernel_vessel_positions_ptr: (a: number) => number;
    readonly neurovistkernel_vortex_intensity: (a: number) => number;
    readonly neurovistkernel_wall_bypass_frac: (a: number) => number;
    readonly neurovistkernel_wall_conc_ptr: (a: number) => number;
    readonly neurovistkernel_wall_strain_ptr: (a: number) => number;
    readonly wasm_memory: () => any;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

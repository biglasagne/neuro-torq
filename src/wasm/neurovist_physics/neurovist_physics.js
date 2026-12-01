/* @ts-self-types="./neurovist_physics.d.ts" */

/**
 * Main zero-allocation-per-frame NeuroVIST v2-v7 Rust/WASM biomechanics & hemodynamics kernel.
 * All arrays are index-aligned with `VascularGraph.orderedNodeIds` (0..N-1).
 */
export class NeuroVistKernel {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        NeuroVistKernelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_neurovistkernel_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    angiographic_phase_code() {
        const ret = wasm.neurovistkernel_angiographic_phase_code(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    bevel_align() {
        const ret = wasm.neurovistkernel_bevel_align(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    cap_blush_ptr() {
        const ret = wasm.neurovistkernel_cap_blush_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    capture_efficiency() {
        const ret = wasm.neurovistkernel_capture_efficiency(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    cardiac_flow_factor() {
        const ret = wasm.neurovistkernel_cardiac_flow_factor(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    cardiac_phase() {
        const ret = wasm.neurovistkernel_cardiac_phase(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    clot_ingestion_frac() {
        const ret = wasm.neurovistkernel_clot_ingestion_frac(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    clot_wall_traction_n() {
        const ret = wasm.neurovistkernel_clot_wall_traction_n(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    core_conc_ptr() {
        const ret = wasm.neurovistkernel_core_conc_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    flow_factor_ptr() {
        const ret = wasm.neurovistkernel_flow_factor_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    max_shift_mm() {
        const ret = wasm.neurovistkernel_max_shift_mm(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {boolean}
     */
    micro_cfd_active() {
        const ret = wasm.neurovistkernel_micro_cfd_active(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    micro_cfd_wake_count() {
        const ret = wasm.neurovistkernel_micro_cfd_wake_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    micro_cfd_wake_ptr() {
        const ret = wasm.neurovistkernel_micro_cfd_wake_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Constructs a new physics kernel bound to a patient's `VascularGraph`.
     * @param {Float32Array | number[]} positions_mm
     * @param {Float32Array | number[]} radii_mm
     * @param {Int32Array | number[]} parents
     * @param {Uint8Array | number[]} zones
     * @param {Float32Array | number[]} calcifications
     * @param {Uint8Array | number[]} territories
     * @param {Uint8Array | number[]} is_target
     * @param {number} clot_phenotype
     * @param {number} clot_length_mm
     */
    constructor(positions_mm, radii_mm, parents, zones, calcifications, territories, is_target, clot_phenotype, clot_length_mm) {
        const val8 = +clot_phenotype;
        const val9 = +clot_length_mm;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passArrayF32ToWasm0(positions_mm, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(radii_mm, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(parents, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray8ToWasm0(zones, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArrayF32ToWasm0(calcifications, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
            ptr5 = passArray8ToWasm0(territories, wasm.__wbindgen_malloc);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passArray8ToWasm0(is_target, wasm.__wbindgen_malloc);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.neurovistkernel_new(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, val8, val9);
        this.__wbg_ptr = ret;
        NeuroVistKernelFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    num_nodes() {
        const ret = wasm.neurovistkernel_num_nodes(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    particle_count() {
        const ret = wasm.neurovistkernel_particle_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    particles_ptr() {
        const ret = wasm.neurovistkernel_particles_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    pore_fluid_expelled() {
        const ret = wasm.neurovistkernel_pore_fluid_expelled(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    reflux_intensity() {
        const ret = wasm.neurovistkernel_reflux_intensity(this.__wbg_ptr);
        return ret;
    }
    /**
     * Resets capillary & venous compartments cleanly at the onset of a fresh DSA acquisition run.
     */
    reset_contrast_run() {
        wasm.neurovistkernel_reset_contrast_run(this.__wbg_ptr);
    }
    /**
     * Resets vessel deformation, contrast fields, micro-CFD, porous thrombus state, and particles back to baseline rest state.
     */
    reset() {
        wasm.neurovistkernel_reset(this.__wbg_ptr);
    }
    /**
     * @returns {boolean}
     */
    rim_locked() {
        const ret = wasm.neurovistkernel_rim_locked(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Synchronizes one endovascular device rod (0=bgc, 1=asp, 2=mc, 3=wire, 4=stent) to its tracked vessel path.
     * @param {number} device_id
     * @param {boolean} inserted
     * @param {Uint16Array | number[]} vessel_path_indices
     * @param {number} torque_deg
     */
    set_device_path(device_id, inserted, vessel_path_indices, torque_deg) {
        const val2 = +device_id;
        const val3 = +inserted;
        const val4 = +torque_deg;
        const ptr0 = passArray16ToWasm0(vessel_path_indices, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.neurovistkernel_set_device_path(this.__wbg_ptr, val2, val3, ptr0, len0, val4);
    }
    /**
     * Spawns visible Lagrangian micro-embolus fragments (`kind = 2`) at a vessel node.
     * @param {number} node_idx
     * @param {number} count
     */
    spawn_micro_emboli(node_idx, count) {
        wasm.neurovistkernel_spawn_micro_emboli(this.__wbg_ptr, node_idx, count);
    }
    /**
     * Advances the unified coupled physics kernel by one frame `dt_sec`:
     * - XPBD Cosserat rods + deformable spring-tethered cerebral arteries
     * - Ford (2005) 7-harmonic 72 BPM pulsatile O(N) Poiseuille hydraulic network
     * - 2-layer parabolic TVD contrast transport + retrograde reflux + 3-phase angiography
     * - Up to 3,072 Lagrangian particles packed in stride-6 LPS mm coordinates
     * @param {number} dt_sec
     * @param {Uint16Array | number[]} clot_core_nodes
     * @param {boolean} clot_active
     * @param {number} clot_anchor_idx
     * @param {boolean} clot_retrieving
     * @param {number} pull_speed_mm_s
     * @param {Uint16Array | number[]} emboli_nodes
     * @param {boolean} injecting
     * @param {number} injection_node_idx
     * @param {number} injection_rate_ml_s
     * @param {boolean} bgc_inflated
     * @param {number} bgc_tip_node_idx
     * @param {boolean} aspiration_on
     * @param {number} aspiration_tip_node_idx
     * @param {number} vacuum_inhg
     * @param {number} corking_frac
     * @param {number} stent_deployed
     * @param {number} stent_radial_boost
     * @param {boolean} aspiration_cyclic
     * @param {number} aspiration_torque_deg
     * @param {number} tip_to_clot_mm_hint
     */
    step(dt_sec, clot_core_nodes, clot_active, clot_anchor_idx, clot_retrieving, pull_speed_mm_s, emboli_nodes, injecting, injection_node_idx, injection_rate_ml_s, bgc_inflated, bgc_tip_node_idx, aspiration_on, aspiration_tip_node_idx, vacuum_inhg, corking_frac, stent_deployed, stent_radial_boost, aspiration_cyclic, aspiration_torque_deg, tip_to_clot_mm_hint) {
        const val3 = +dt_sec;
        const val4 = +clot_active;
        const val5 = +clot_anchor_idx;
        const val6 = +clot_retrieving;
        const val7 = +pull_speed_mm_s;
        const val8 = +injecting;
        const val9 = +injection_node_idx;
        const val10 = +injection_rate_ml_s;
        const val11 = +bgc_inflated;
        const val12 = +bgc_tip_node_idx;
        const val13 = +aspiration_on;
        const val14 = +aspiration_tip_node_idx;
        const val15 = +vacuum_inhg;
        const val16 = +corking_frac;
        const val17 = +stent_deployed;
        const val18 = +stent_radial_boost;
        const val19 = +aspiration_cyclic;
        const val20 = +aspiration_torque_deg;
        const val21 = +tip_to_clot_mm_hint;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray16ToWasm0(clot_core_nodes, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray16ToWasm0(emboli_nodes, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 2, 2); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 2, 2); }
            throw e;
        }
        wasm.neurovistkernel_step(this.__wbg_ptr, val3, ptr0, len0, val4, val5, val6, val7, ptr1, len1, val8, val9, val10, val11, val12, val13, val14, val15, val16, val17, val18, val19, val20, val21);
    }
    /**
     * @returns {number}
     */
    straightening_mm() {
        const ret = wasm.neurovistkernel_straightening_mm(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    suction_force_n() {
        const ret = wasm.neurovistkernel_suction_force_n(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    tip_to_clot_mm() {
        const ret = wasm.neurovistkernel_tip_to_clot_mm(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    total_conc_ptr() {
        const ret = wasm.neurovistkernel_total_conc_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    venous_phase_ptr() {
        const ret = wasm.neurovistkernel_venous_phase_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    vessel_positions_ptr() {
        const ret = wasm.neurovistkernel_vessel_positions_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    vortex_intensity() {
        const ret = wasm.neurovistkernel_vortex_intensity(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    wall_bypass_frac() {
        const ret = wasm.neurovistkernel_wall_bypass_frac(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    wall_conc_ptr() {
        const ret = wasm.neurovistkernel_wall_conc_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    wall_strain_ptr() {
        const ret = wasm.neurovistkernel_wall_strain_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) NeuroVistKernel.prototype[Symbol.dispose] = NeuroVistKernel.prototype.free;

/**
 * Expose WASM linear memory so TypeScript can construct zero-copy Float32Array views cleanly.
 * @returns {any}
 */
export function wasm_memory() {
    const ret = wasm.wasm_memory();
    return ret;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_memory_17a1178bc3328ea3: function() {
            const ret = wasm.memory;
            return ret;
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./neurovist_physics_bg.js": import0,
    };
}

const NeuroVistKernelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_neurovistkernel_free(ptr, 1));

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat32ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('neurovist_physics_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };

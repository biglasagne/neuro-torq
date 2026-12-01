pub mod hemodynamics;
pub mod math;
pub mod micro_cfd;
pub mod particles;
pub mod thrombus;
pub mod xpbd_rods;

use wasm_bindgen::prelude::*;

use crate::hemodynamics::{eval_ford2005_waveform, HemoStepParams, HemodynamicSolver};
use crate::math::Vec3;
use crate::micro_cfd::MicroCfdSolver;
use crate::particles::ParticleSystem;
use crate::thrombus::{ClotPhenotype, ViscoelasticThrombus};
use crate::xpbd_rods::{
    step_coupled_xpbd_biomechanics, ClotTractionLoad, CosseratRod, DeformableVesselTree,
    DEVICE_SPECS,
};

/// Main zero-allocation-per-frame NeuroVIST v2-v7 Rust/WASM biomechanics & hemodynamics kernel.
/// All arrays are index-aligned with `VascularGraph.orderedNodeIds` (0..N-1).
#[wasm_bindgen]
pub struct NeuroVistKernel {
    vessels: DeformableVesselTree,
    rods: [CosseratRod; 5],
    hemo: HemodynamicSolver,
    particles: ParticleSystem,
    thrombus: ViscoelasticThrombus,
    micro_cfd: MicroCfdSolver,
    composite_ei_scratch: Vec<f64>,
    last_emboli_count: usize,
}

#[wasm_bindgen]
impl NeuroVistKernel {
    /// Constructs a new physics kernel bound to a patient's `VascularGraph`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        positions_mm: &[f32],
        radii_mm: &[f32],
        parents: &[i32],
        zones: &[u8],
        calcifications: &[f32],
        territories: &[u8],
        is_target: &[u8],
        clot_phenotype: u8,
        clot_length_mm: f32,
    ) -> Self {
        let vessels = DeformableVesselTree::new(
            positions_mm,
            radii_mm,
            parents,
            zones,
            calcifications,
            territories,
            is_target,
        );
        let rods = [
            CosseratRod::new(DEVICE_SPECS[0]),
            CosseratRod::new(DEVICE_SPECS[1]),
            CosseratRod::new(DEVICE_SPECS[2]),
            CosseratRod::new(DEVICE_SPECS[3]),
            CosseratRod::new(DEVICE_SPECS[4]),
        ];
        let hemo = HemodynamicSolver::new(&vessels);
        let particles = ParticleSystem::new(&vessels);
        let thrombus = ViscoelasticThrombus::new(
            ClotPhenotype::from_u8(clot_phenotype),
            clot_length_mm as f64,
        );
        let micro_cfd = MicroCfdSolver::new();
        let n = vessels.num_nodes;
        Self {
            vessels,
            rods,
            hemo,
            particles,
            thrombus,
            micro_cfd,
            composite_ei_scratch: vec![0.0; n],
            last_emboli_count: 0,
        }
    }

    /// Resets vessel deformation, contrast fields, micro-CFD, porous thrombus state, and particles back to baseline rest state.
    pub fn reset(&mut self) {
        self.vessels.reset_deformation();
        self.hemo.reset();
        self.thrombus.reset_porous();
        self.micro_cfd.reset();
        self.particles.seed_initial_rbcs(&self.vessels);
        for rod in &mut self.rods {
            rod.inserted = false;
            rod.active_nodes = 0;
            rod.path_vessel_nodes.clear();
        }
        self.last_emboli_count = 0;
    }

    /// Resets capillary & venous compartments cleanly at the onset of a fresh DSA acquisition run.
    pub fn reset_contrast_run(&mut self) {
        self.hemo.reset_contrast_run();
    }

    /// Synchronizes one endovascular device rod (0=bgc, 1=asp, 2=mc, 3=wire, 4=stent) to its tracked vessel path.
    pub fn set_device_path(
        &mut self,
        device_id: u8,
        inserted: bool,
        vessel_path_indices: &[u16],
        torque_deg: f32,
    ) {
        let idx = device_id as usize;
        if idx >= 5 {
            return;
        }
        if !inserted || vessel_path_indices.len() < 2 {
            self.rods[idx].inserted = false;
            self.rods[idx].active_nodes = 0;
            self.rods[idx].path_vessel_nodes.clear();
            return;
        }
        self.rods[idx].sync_from_vessel_path(
            vessel_path_indices,
            &self.vessels,
            (torque_deg as f64).to_radians(),
        );
    }

    /// Spawns visible Lagrangian micro-embolus fragments (`kind = 2`) at a vessel node.
    pub fn spawn_micro_emboli(&mut self, node_idx: u32, count: u32) {
        if (node_idx as usize) < self.vessels.num_nodes {
            self.particles
                .spawn_micro_emboli(node_idx as usize, count.min(24) as usize);
        }
    }

    /// Advances the unified coupled physics kernel by one frame `dt_sec`:
    /// - XPBD Cosserat rods + deformable spring-tethered cerebral arteries
    /// - Ford (2005) 7-harmonic 72 BPM pulsatile O(N) Poiseuille hydraulic network
    /// - 2-layer parabolic TVD contrast transport + retrograde reflux + 3-phase angiography
    /// - Up to 3,072 Lagrangian particles packed in stride-6 LPS mm coordinates
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt_sec: f32,
        clot_core_nodes: &[u16],
        clot_active: bool,
        clot_anchor_idx: u32,
        clot_retrieving: bool,
        pull_speed_mm_s: f32,
        emboli_nodes: &[u16],
        injecting: bool,
        injection_node_idx: u32,
        injection_rate_ml_s: f32,
        bgc_inflated: bool,
        bgc_tip_node_idx: u32,
        aspiration_on: bool,
        aspiration_tip_node_idx: u32,
        vacuum_inhg: f32,
        corking_frac: f32,
        stent_deployed: f32,
        stent_radial_boost: f32,
        aspiration_cyclic: bool,
        aspiration_torque_deg: f32,
        tip_to_clot_mm_hint: f32,
    ) {
        let dt = (dt_sec as f64).clamp(1e-4, 0.05);

        // Spawn Lagrangian micro-embolus particles automatically whenever a new distal embolus appears
        if emboli_nodes.len() > self.last_emboli_count {
            for &emb_node in &emboli_nodes[self.last_emboli_count..] {
                self.particles.spawn_micro_emboli(emb_node as usize, 10);
            }
        }
        self.last_emboli_count = emboli_nodes.len();

        // 1. Evaluate 7-harmonic Ford (2005) 72 BPM cardiac waveform
        self.hemo.cardiac_time += dt;
        let (tau, phi) = eval_ford2005_waveform(self.hemo.cardiac_time, self.hemo.heart_rate_bpm);
        self.hemo.cardiac_phase = tau as f32;
        self.hemo.cardiac_flow_factor = phi as f32;

        // 2. Update live radial systolic arterial compliance (3-6% physiological systolic expansion)
        let pulse_norm = ((phi - 0.65) / 1.01).clamp(0.0, 1.0);
        for i in 0..self.vessels.num_nodes {
            let r0 = self.vessels.rest_radius[i];
            let compliance = if self.hemo.primary_blocked_mask[i] != 0 {
                0.012
            } else {
                0.045 * (1.0 - 0.6 * self.vessels.calcification[i])
            };
            self.vessels.live_radius[i] = r0 * (1.0 + compliance * pulse_norm);
        }

        // 3. Evaluate SLS viscoelastic clot traction force & proximal pull vector
        let anchor_idx = (clot_anchor_idx as usize).min(self.vessels.num_nodes.saturating_sub(1));
        let vessel_diam_mm = self.vessels.rest_radius[anchor_idx] * 2.0e3;
        let local_vel = self.hemo.edge_vel_ms[anchor_idx];
        let radial_boost = (stent_radial_boost as f64).clamp(1.0, 1.6);
        let traction_n = self.thrombus.step(
            vessel_diam_mm,
            stent_deployed as f64,
            radial_boost,
            clot_retrieving,
            pull_speed_mm_s as f64,
            local_vel,
            bgc_inflated,
            aspiration_on,
            dt,
        );

        // Pull vector points proximally along vessel toward parent + subtly medially toward ICA terminus
        let pull_dir = if clot_retrieving && traction_n > 1e-3 {
            let p_idx = self.vessels.parent[anchor_idx];
            let base_dir = if p_idx >= 0 && (p_idx as usize) < self.vessels.num_nodes {
                (self.vessels.rest_pos[p_idx as usize] - self.vessels.rest_pos[anchor_idx])
                    .normalize_or(Vec3::new(0.0, 0.0, -1.0))
            } else {
                Vec3::new(0.0, 0.0, -1.0)
            };
            // Blend 75% proximal along trunk + 25% medial/inferior pull across M1/M2 bend
            let medial = Vec3::new(-self.vessels.rest_pos[anchor_idx].x.signum() * 0.6, 0.0, -0.8)
                .normalize_or(base_dir);
            (base_dir.scale(0.72) + medial.scale(0.28)).normalize_or(base_dir)
        } else {
            Vec3::ZERO
        };

        let traction = ClotTractionLoad {
            active: clot_retrieving && traction_n > 1e-3,
            anchor_node_idx: anchor_idx,
            force_n: traction_n,
            pull_dir,
        };

        // 4. Coupled XPBD Cosserat Rods + Deformable Cerebral Arteries (6 substeps, SI f64)
        step_coupled_xpbd_biomechanics(
            &mut self.rods,
            &mut self.vessels,
            &traction,
            dt,
            &mut self.composite_ei_scratch,
        );

        // Tier 1: Active Push-and-Fluff radial strut flare (+35% radial force -> +18% local hoop wall strain)
        if clot_active && stent_deployed > 0.5 && radial_boost > 1.05 {
            let fluff_frac = ((radial_boost - 1.0) / 0.35).clamp(0.0, 1.2) as f32;
            let boost_node = |vessels: &mut DeformableVesselTree, idx: usize| {
                if idx < vessels.num_nodes {
                    vessels.live_radius[idx] *= 1.0 + 0.09 * fluff_frac as f64;
                    vessels.wall_strain[idx] =
                        (vessels.wall_strain[idx] * (1.0 + 0.18 * fluff_frac) + 0.16 * fluff_frac)
                            .clamp(0.0, 1.0);
                }
            };
            boost_node(&mut self.vessels, anchor_idx);
            for &ci in clot_core_nodes {
                boost_node(&mut self.vessels, ci as usize);
            }
        }

        self.vessels.export_positions_f32();

        // 5. Pulsatile O(N) Poiseuille Hydraulic Network + 2-Layer TVD Contrast + 3-Phase Angiography
        self.hemo.update_catheter_occupancy(&self.rods);
        self.hemo.update_occlusion_masks(
            &self.vessels,
            clot_core_nodes,
            clot_active,
            emboli_nodes,
            bgc_inflated,
            bgc_tip_node_idx as usize,
        );

        let hemo_params = HemoStepParams {
            injecting,
            injection_node_idx: injection_node_idx as usize,
            injection_rate_ml_s: injection_rate_ml_s as f64,
            bgc_inflated,
            bgc_tip_node_idx: bgc_tip_node_idx as usize,
            aspiration_on,
            aspiration_tip_node_idx: aspiration_tip_node_idx as usize,
            vacuum_inhg: vacuum_inhg as f64,
            corking_frac: corking_frac as f64,
            stent_deployed: stent_deployed as f64,
        };

        self.hemo
            .solve_poiseuille_tree(&self.vessels, &hemo_params, phi);
        self.hemo
            .step_contrast_and_three_phase(&self.vessels, &hemo_params, dt);

        // 6. Lagrangian Fluid & Micro-Embolus Particles inside live deformed vessels
        self.particles.step(
            &self.vessels,
            &self.hemo,
            injecting,
            injection_node_idx as usize,
            injection_rate_ml_s as f64,
            aspiration_on,
            aspiration_tip_node_idx as usize,
            vacuum_inhg as f64,
            dt,
        );

        // 7. Tier 4 (#16): Local 3D Clot-Face Micro-CFD Wake (512 tracers, 1/(d^2+r_id^2) sink + 35° bevel)
        let asp_inserted = self.rods[1].inserted || aspiration_on || tip_to_clot_mm_hint >= 0.0;
        self.micro_cfd.step(
            &self.vessels,
            &self.hemo,
            clot_active,
            anchor_idx,
            asp_inserted,
            aspiration_tip_node_idx as usize,
            aspiration_torque_deg as f64,
            tip_to_clot_mm_hint as f64,
            aspiration_on,
            vacuum_inhg as f64,
            bgc_inflated,
            dt,
        );

        // 8. Tier 4 (#15): Radial-Axial Porous Compressible Viscoelastic Clot Ingestion (Static vs Cyclic 2 Hz)
        if clot_active && stent_deployed < 0.35 {
            self.thrombus.step_porous_ingestion(
                aspiration_on,
                aspiration_cyclic,
                vacuum_inhg as f64,
                self.micro_cfd.suction_force_n,
                self.micro_cfd.capture_efficiency,
                self.micro_cfd.tip_to_clot_mm,
                dt,
            );
        } else if !clot_active {
            self.thrombus.reset_porous();
        }
    }

    // ------------------------------------------------------------------------
    // Zero-Copy Linear Memory Accessors & Scalar Telemetry Getters
    // ------------------------------------------------------------------------

    pub fn num_nodes(&self) -> usize {
        self.vessels.num_nodes
    }

    pub fn vessel_positions_ptr(&self) -> *const f32 {
        self.vessels.positions_mm_f32.as_ptr()
    }

    pub fn wall_strain_ptr(&self) -> *const f32 {
        self.vessels.wall_strain.as_ptr()
    }

    pub fn core_conc_ptr(&self) -> *const f32 {
        self.hemo.c_core.as_ptr()
    }

    pub fn wall_conc_ptr(&self) -> *const f32 {
        self.hemo.c_wall.as_ptr()
    }

    pub fn total_conc_ptr(&self) -> *const f32 {
        self.hemo.c_total.as_ptr()
    }

    pub fn flow_factor_ptr(&self) -> *const f32 {
        self.hemo.node_flow_factor.as_ptr()
    }

    pub fn cap_blush_ptr(&self) -> *const f32 {
        self.hemo.cap_blush.as_ptr()
    }

    pub fn venous_phase_ptr(&self) -> *const f32 {
        self.hemo.venous_phase.as_ptr()
    }

    pub fn particles_ptr(&self) -> *const f32 {
        self.particles.gpu_data.as_ptr()
    }

    pub fn particle_count(&self) -> usize {
        self.particles.active_count
    }

    pub fn max_shift_mm(&self) -> f32 {
        self.vessels.max_shift_mm
    }

    pub fn straightening_mm(&self) -> f32 {
        self.vessels.straightening_mm
    }

    pub fn cardiac_phase(&self) -> f32 {
        self.hemo.cardiac_phase
    }

    pub fn cardiac_flow_factor(&self) -> f32 {
        self.hemo.cardiac_flow_factor
    }

    pub fn reflux_intensity(&self) -> f32 {
        self.hemo.reflux_intensity
    }

    pub fn angiographic_phase_code(&self) -> u8 {
        self.hemo.angiographic_phase_code
    }

    pub fn clot_wall_traction_n(&self) -> f32 {
        self.thrombus.wall_traction_n as f32
    }

    // ------------------------------------------------------------------------
    // Tier 4 (#15 & #16): Porous Clot Ingestion & Local 3D Micro-CFD Accessors
    // ------------------------------------------------------------------------

    pub fn micro_cfd_wake_ptr(&self) -> *const f32 {
        self.micro_cfd.wake_data.as_ptr()
    }

    pub fn micro_cfd_wake_count(&self) -> usize {
        self.micro_cfd.wake_count
    }

    pub fn micro_cfd_active(&self) -> bool {
        self.micro_cfd.active
    }

    pub fn tip_to_clot_mm(&self) -> f32 {
        self.micro_cfd.tip_to_clot_mm as f32
    }

    pub fn capture_efficiency(&self) -> f32 {
        self.micro_cfd.capture_efficiency as f32
    }

    pub fn suction_force_n(&self) -> f32 {
        self.micro_cfd.suction_force_n as f32
    }

    pub fn wall_bypass_frac(&self) -> f32 {
        self.micro_cfd.wall_bypass_frac as f32
    }

    pub fn vortex_intensity(&self) -> f32 {
        self.micro_cfd.vortex_intensity as f32
    }

    pub fn bevel_align(&self) -> f32 {
        self.micro_cfd.bevel_align as f32
    }

    pub fn clot_ingestion_frac(&self) -> f32 {
        self.thrombus.ingestion_frac as f32
    }

    pub fn rim_locked(&self) -> bool {
        self.thrombus.rim_locked
    }

    pub fn pore_fluid_expelled(&self) -> f32 {
        self.thrombus.pore_fluid_expelled as f32
    }
}

/// Expose WASM linear memory so TypeScript can construct zero-copy Float32Array views cleanly.
#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

// ============================================================================
// Native Rust Unit Tests (Section 7 Physical Benchmarks)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hemodynamics::annular_r_eff4;
    use crate::thrombus::compute_adapt_suction;
    use crate::xpbd_rods::VesselZone;

    /// Builds a realistic anatomically zoned ICA (Cervical -> Petrous -> Cavernous Siphon -> Supraclinoid -> M1 -> M2 + ACA)
    fn build_synthetic_ica_mca_tree() -> (
        Vec<f32>,
        Vec<f32>,
        Vec<i32>,
        Vec<u8>,
        Vec<f32>,
        Vec<u8>,
        Vec<u8>,
        usize, // petrous_idx
        usize, // siphon_apex_idx
        usize, // m1_mid_idx
    ) {
        let mut pos = Vec::new();
        let mut rad = Vec::new();
        let mut par = Vec::new();
        let mut zone = Vec::new();
        let mut calc = Vec::new();
        let mut terr = Vec::new();
        let mut targ = Vec::new();

        let mut push_node = |x: f32, y: f32, z: f32, r: f32, p: i32, z_id: VesselZone, t_id: u8, is_t: u8| -> usize {
            let idx = rad.len();
            pos.extend_from_slice(&[x, y, z]);
            rad.push(r);
            par.push(p);
            zone.push(z_id as u8);
            calc.push(0.0);
            terr.push(t_id);
            targ.push(is_t);
            idx
        };

        // 0..7: Cervical ICA ascending straight (-18, 0, -90 -> -55)
        let mut prev = -1i32;
        for i in 0..8 {
            prev = push_node(-18.0, 0.0, -90.0 + i as f32 * 4.5, 2.4, prev, VesselZone::CervicalIca, 1, 0) as i32;
        }
        // 8..11: Petrous ICA in temporal bone canal (turns slightly anterior/medial)
        let mut petrous_idx = 0;
        for i in 0..4 {
            let idx = push_node(-17.0 + i as f32 * 0.8, -i as f32 * 2.0, -52.0 + i as f32 * 2.5, 2.1, prev, VesselZone::PetrousIca, 1, 0);
            if i == 2 { petrous_idx = idx; }
            prev = idx as i32;
        }
        // 12..21: Cavernous ICA Siphon (sharp 180-deg anterior genu S-curve of R ~ 7.5mm!)
        let mut siphon_apex_idx = 0;
        let genu_cx = -13.0_f32;
        let genu_cy = -8.0_f32;
        let genu_cz = -35.0_f32;
        let genu_r = 7.5_f32;
        for i in 0..10 {
            let ang = -core::f32::consts::FRAC_PI_2 + (i as f32 / 9.0) * core::f32::consts::PI;
            let y = genu_cy - genu_r * ang.cos(); // sweeps strongly anterior (-Y) at ang=0!
            let z = genu_cz + genu_r * ang.sin();
            let idx = push_node(genu_cx, y, z, 2.0, prev, VesselZone::CavernousSiphon, 1, 0);
            if i == 5 { siphon_apex_idx = idx; }
            prev = idx as i32;
        }
        // 22..25: Supraclinoid ICA -> Terminus
        for i in 0..4 {
            prev = push_node(-13.0, -6.0 + i as f32 * 1.5, -25.0 + i as f32 * 3.0, 1.8, prev, VesselZone::SupraclinoidIca, 1, 0) as i32;
        }
        let terminus = prev;

        // ACA branch off terminus (patent collateral branch, territory 7 = right_aca)
        let mut aca_prev = terminus;
        for i in 1..9 {
            aca_prev = push_node(-13.0 + i as f32 * 2.0, -4.0 - i as f32 * 2.2, -16.0 + i as f32 * 2.5, 1.15, aca_prev, VesselZone::AcaPosterior, 7, 0) as i32;
        }

        // MCA M1 horizontal branch (-X lateral) -> territory 5 = right_mca, target = 1
        let mut mca_prev = terminus;
        let mut m1_mid_idx = 0;
        for i in 1..11 {
            let idx = push_node(-13.0 - i as f32 * 2.6, -2.0 + (i as f32 * 0.25).sin() * 2.5, -15.0 + i as f32 * 0.6, 1.35, mca_prev, VesselZone::McaM1, 5, 1);
            if i == 5 { m1_mid_idx = idx; }
            mca_prev = idx as i32;
        }
        let m1_bif = mca_prev;
        // M2 Superior & Inferior branches
        let mut sup = m1_bif;
        let mut inf = m1_bif;
        for i in 1..9 {
            sup = push_node(-39.0 - i as f32 * 1.6, 0.0 + i as f32 * 1.5, -9.0 + i as f32 * 2.6, 0.95, sup, VesselZone::McaM2M3, 5, 1) as i32;
            inf = push_node(-39.0 - i as f32 * 1.5, 2.0 + i as f32 * 2.2, -10.0 - i as f32 * 1.2, 0.90, inf, VesselZone::McaM2M3, 5, 1) as i32;
        }

        (pos, rad, par, zone, calc, terr, targ, petrous_idx, siphon_apex_idx, m1_mid_idx)
    }

    #[test]
    fn test_ford_2005_pulsatile_waveform_landmarks() {
        let (_, phi_diast) = eval_ford2005_waveform(0.0, 72.0);
        let (_, phi_syst) = eval_ford2005_waveform(0.27 * (60.0 / 72.0), 72.0);
        let (_, phi_notch) = eval_ford2005_waveform(0.50 * (60.0 / 72.0), 72.0);

        assert!((phi_diast - 0.653).abs() < 0.03, "diastole was {phi_diast}");
        assert!((phi_syst - 1.661).abs() < 0.04, "systole was {phi_syst}");
        assert!((phi_notch - 0.995).abs() < 0.04, "dicrotic notch was {phi_notch}");

        // Cycle mean over 1000 samples must be 1.000
        let period = 60.0 / 72.0;
        let mean: f64 = (0..1000)
            .map(|i| eval_ford2005_waveform((i as f64 / 1000.0) * period, 72.0).1)
            .sum::<f64>()
            / 1000.0;
        assert!((mean - 1.0).abs() < 0.005, "cycle mean was {mean}");
    }

    #[test]
    fn test_annular_poiseuille_catheter_blockage_and_adapt_suction() {
        // SOFIA Plus 6F (OD 2.1mm -> ri = 1.05mm) inside 4.0mm ICA (ro = 2.0mm): ~9.1x resistance increase
        let r0: f64 = 2.0e-3;
        let ri: f64 = 1.05e-3;
        let res_ratio_ica = r0.powi(4) / annular_r_eff4(r0, ri);
        assert!(res_ratio_ica > 8.0 && res_ratio_ica < 10.5, "ICA resistance ratio: {res_ratio_ica}");

        // Inside 2.6mm M1 (ro = 1.3mm): ~116.6x resistance increase (wedged!)
        let r_m1: f64 = 1.3e-3;
        let res_ratio_m1 = r_m1.powi(4) / annular_r_eff4(r_m1, ri);
        assert!(res_ratio_m1 > 95.0 && res_ratio_m1 < 140.0, "M1 resistance ratio: {res_ratio_m1}");

        // ADAPT SOFIA Plus 6F (ID = 1.778mm) at -28 inHg corked (gap = 0): F_vac = 0.2354 N +/- 0.005 N
        let (f_cork, seal, q_cork) = compute_adapt_suction(-28.0, 0.0, 1.778);
        assert!((f_cork - 0.2354).abs() < 0.005, "corked suction force was {f_cork}");
        assert!(seal > 0.99);
        assert!(q_cork < 10.0, "corked canister flow should drop <10 mL/min, got {q_cork}");

        let (_, _, q_free) = compute_adapt_suction(-28.0, 8.0, 1.778);
        assert!(q_free > 240.0 && q_free < 320.0, "free aspiration flow was {q_free} mL/min");
    }

    #[test]
    fn test_carotid_siphon_differential_straightening_and_petrous_rigidity() {
        let (pos, rad, par, zone, calc, terr, targ, petrous_idx, siphon_idx, _m1_idx) =
            build_synthetic_ica_mca_tree();
        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 14.0);
        let siphon_path: Vec<u16> = (0..=25).collect();

        // 1. Advancing 0.014" Synchro-2 microwire alone must barely disturb cavernous siphon (< 0.35 mm)
        kernel.set_device_path(3, true, &siphon_path, 0.0);
        for _ in 0..45 {
            kernel.step(0.016, &[], false, 28, false, 0.0, &[], false, 4, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let wire_siphon_disp_mm = kernel.vessels.pos[siphon_idx].dist(kernel.vessels.rest_pos[siphon_idx]) * 1e3;
        assert!(
            wire_siphon_disp_mm < 0.35,
            "Synchro-2 wire should not straighten siphon, got {wire_siphon_disp_mm:.3} mm"
        );

        // 2. Advancing 6F SOFIA Plus through the cavernous siphon visibly straightens it (1.8-6.0 mm)
        //    while bony Petrous ICA moves < 0.2 mm!
        kernel.set_device_path(1, true, &siphon_path, 0.0);
        for _ in 0..60 {
            kernel.step(0.016, &[], false, 28, false, 0.0, &[], false, 4, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let sofia_siphon_disp_mm = kernel.straightening_mm();
        let petrous_disp_mm = kernel.vessels.pos[petrous_idx].dist(kernel.vessels.rest_pos[petrous_idx]) * 1e3;
        assert!(
            sofia_siphon_disp_mm >= 2.5 && sofia_siphon_disp_mm <= 4.8,
            "SOFIA 6F siphon straightening expected 2.5..4.8 mm, got {sofia_siphon_disp_mm:.2} mm"
        );
        assert!(
            petrous_disp_mm < 0.25,
            "Petrous bony canal should remain rigid (<0.25 mm), got {petrous_disp_mm:.3} mm"
        );
    }

    #[test]
    fn test_m1_stentriever_traction_shift_and_viscoelastic_snapback() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        // Test standard mixed clot (like TopCoW CT #004) at textbook 8.5 mm/s pull -> 3.0..5.2 mm shift!
        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 14.0);
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16, (m1_idx + 2) as u16];

        for _ in 0..50 {
            kernel.step(0.016, &clot_nodes, true, m1_idx as u32, true, 8.5, &[], false, 4, 0.0, true, 4, true, 24, -28.0, 0.5, 1.0, 1.0, false, 58.0, -1.0);
        }
        let peak_m1_shift_mm = kernel.vessels.pos[m1_idx].dist(kernel.vessels.rest_pos[m1_idx]) * 1e3;
        assert!(
            peak_m1_shift_mm >= 3.0 && peak_m1_shift_mm <= 5.5,
            "M1 traction shift expected 3.0..5.5 mm, got {peak_m1_shift_mm:.2} mm"
        );

        // Release traction (clot breaks free!) -> >90% viscoelastic recoil within 0.30s!
        for _ in 0..20 {
            kernel.step(0.016, &[], false, m1_idx as u32, false, 0.0, &[], false, 4, 0.0, false, 4, false, 24, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let post_recoil_mm = kernel.vessels.pos[m1_idx].dist(kernel.vessels.rest_pos[m1_idx]) * 1e3;
        assert!(
            post_recoil_mm < peak_m1_shift_mm * 0.15,
            "M1 did not recoil cleanly: peak={peak_m1_shift_mm:.2} mm, after 0.32s={post_recoil_mm:.2} mm"
        );
    }

    #[test]
    fn test_retrograde_eca_contrast_reflux_on_high_rate_ica_injection() {
        let (mut pos, mut rad, mut par, mut zone, mut calc, mut terr, mut targ, _, _, m1_idx) =
            build_synthetic_ica_mca_tree();
        // Attach a realistic R-ECA branch (territory 3) off cervical bifurcation node 2
        let mut eca_prev = 2i32;
        let mut eca_mid_idx = 0usize;
        for i in 1..7 {
            let idx = rad.len();
            pos.extend_from_slice(&[-20.0 - i as f32 * 1.2, -2.0 - i as f32 * 2.5, -81.0 + i as f32 * 4.5]);
            rad.push(1.4);
            par.push(eca_prev);
            zone.push(VesselZone::CervicalIca as u8);
            calc.push(0.0);
            terr.push(3); // right_eca
            targ.push(0);
            if i == 3 { eca_mid_idx = idx; }
            eca_prev = idx as i32;
        }

        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 14.0);
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16];

        // Inject 6.5 mL/s from cervical ICA node 6 (~18mm above CCA bifurcation) with M1 occluded
        let mut peak_eca = 0.0_f32;
        for _ in 0..30 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], true, 6, 6.5, false, 6, false, 6, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
            peak_eca = peak_eca.max(kernel.hemo.c_total[eca_mid_idx]);
        }
        assert!(
            peak_eca > 0.12 && peak_eca < 0.75,
            "Expected subtle transient retrograde R-ECA reflux puff (0.12..0.75), got {peak_eca:.3}"
        );
    }

    #[test]
    fn test_v5_pulsatile_beading_m1_stasis_pial_collaterals_and_aspiration_reversal() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 14.0);
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16, (m1_idx + 2) as u16];
        let stump_idx = m1_idx - 1; // proximal R-M1 stump immediately upstream of clot
        let aca_mid_idx = 29;       // patent R-ACA branch
        let m2_distal_leaf = rad.len() - 1; // distalmost cortical twig inside occluded MCA territory

        // 1. Pulsatile systolic-diastolic contrast mixing ("beading"): sample injection node across >1 cardiac cycle
        let mut min_inj_c = 1.0_f32;
        let mut max_inj_c = 0.0_f32;
        for step in 0..34 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], true, 6, 6.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
            if step >= 8 {
                let c = kernel.hemo.c_core[6];
                min_inj_c = min_inj_c.min(c);
                max_inj_c = max_inj_c.max(c);
            }
        }
        assert!(
            max_inj_c - min_inj_c >= 0.16,
            "Expected systolic-diastolic contrast beading modulation >= 0.16, got min={min_inj_c:.3}, max={max_inj_c:.3}"
        );

        // 2. Stop injection & wash out for 2.2s (t = 3.9s):
        //    - Proximal M1 stump MUST retain higher "hanging contrast" stasis than patent fast-clearing ACA!
        //    - Distalmost occluded cortical twig MUST show delayed retrograde pial collateral filling (0.12..0.38)!
        let mut peak_pial_col = 0.0_f32;
        for _ in 0..44 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 6, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
            peak_pial_col = peak_pial_col.max(kernel.hemo.c_total[m2_distal_leaf]);
        }
        let stump_c = kernel.hemo.c_total[stump_idx];
        let aca_c = kernel.hemo.c_total[aca_mid_idx];
        assert!(
            stump_c > aca_c + 0.05,
            "Occluded proximal M1 stump ({stump_c:.3}) should retain more hanging stasis contrast than patent ACA ({aca_c:.3})"
        );
        assert!(
            peak_pial_col >= 0.12 && peak_pial_col <= 0.42,
            "Expected delayed ASITN Grade 2-3 pial collateral filling (0.12..0.42), got {peak_pial_col:.3}"
        );

        // 3. BGC flow arrest + 6F Aspiration (-28 inHg) produces true retrograde velocity (edge_vel_ms < 0)
        //    immediately distal to the aspiration tip!
        let asp_tip = 23usize;
        kernel.step(0.05, &[], false, m1_idx as u32, false, 0.0, &[], false, 4, 0.0, true, 4, true, asp_tip as u32, -28.0, 0.2, 0.0, 1.0, false, 58.0, -1.0);
        assert!(
            kernel.hemo.edge_vel_ms[asp_tip + 1] < -0.10,
            "Expected retrograde aspiration flow reversal (vel < -0.10 m/s), got {:.3}",
            kernel.hemo.edge_vel_ms[asp_tip + 1]
        );
    }

    #[test]
    fn test_three_phase_angiography_reflux_and_particles() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 14.0);
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16];

        // Inject 6.5 mL/s for 1.5s + 0.5s (t = 2.0s Arterial Phase):
        // Venous drainage MUST remain strictly 0.0 throughout the Arterial Phase (t < 3.4s)!
        let mut saw_reflux = false;
        for _ in 0..30 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], true, 6, 6.5, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
            if kernel.reflux_intensity() > 0.12 {
                saw_reflux = true;
            }
        }
        assert!(saw_reflux, "Forceful 6.5 mL/s injection with M1 occlusion must produce retrograde reflux");
        assert!(kernel.particle_count() > 1400, "Contrast particles should spawn during injection");

        // At t = 2.0s (Arterial Phase), ALL venous territories must still be strictly 0.0!
        for _ in 0..10 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 6, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let max_ven_at_2s = kernel.hemo.venous_phase.iter().copied().fold(0.0_f32, f32::max);
        assert_eq!(max_ven_at_2s, 0.0, "Venous phase must be strictly 0.0 during Arterial Phase (t=2.0s), got {max_ven_at_2s}");

        // Advance 1.1s (t = 3.1s: capillary blush peak; venous still strictly 0.0!)
        for _ in 0..22 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 6, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let aca_blush = kernel.hemo.cap_blush[7];
        let mca_blush = kernel.hemo.cap_blush[5];
        assert!(aca_blush > 0.15, "Patent ACA territory should show capillary blush, got {aca_blush}");
        assert!(mca_blush < 0.03, "Occluded MCA territory must show capillary blush void, got {mca_blush}");
        let max_ven_at_31s = kernel.hemo.venous_phase.iter().copied().fold(0.0_f32, f32::max);
        assert_eq!(max_ven_at_31s, 0.0, "Venous phase must still be 0.0 at t=3.1s, got {max_ven_at_31s}");

        // Advance another 2.2s (t = 5.3s: ipsilateral cortical venous & SSS drainage phase!)
        for _ in 0..44 {
            kernel.step(0.05, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 6, 0.0, false, 4, false, 4, 0.0, 0.0, 0.0, 1.0, false, 58.0, -1.0);
        }
        let ipsi_aca_venous = kernel.hemo.venous_phase[7];
        let contra_mca_venous = kernel.hemo.venous_phase[6];
        assert!(ipsi_aca_venous > 0.12, "Ipsilateral venous drainage should peak around 4.8-6.0s, got {ipsi_aca_venous}");
        assert!(
            contra_mca_venous <= ipsi_aca_venous * 0.25 + 1e-4,
            "Contralateral venous ({contra_mca_venous}) must be <= 0.25x ipsilateral ({ipsi_aca_venous})"
        );
    }

    #[test]
    fn test_push_and_fluff_radial_force_and_wall_strain() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16, (m1_idx + 2) as u16];

        let mut base_kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 2, 14.0);
        let mut fluff_kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 2, 14.0);

        for _ in 0..35 {
            base_kernel.step(0.016, &clot_nodes, true, m1_idx as u32, true, 8.5, &[], false, 4, 0.0, true, 4, true, 24, -28.0, 0.5, 1.0, 1.0, false, 58.0, -1.0);
            fluff_kernel.step(0.016, &clot_nodes, true, m1_idx as u32, true, 8.5, &[], false, 4, 0.0, true, 4, true, 24, -28.0, 0.5, 1.0, 1.35, false, 58.0, -1.0);
        }

        assert!(
            fluff_kernel.clot_wall_traction_n() > base_kernel.clot_wall_traction_n() * 1.05,
            "Push-and-Fluff (+35% radial strut load) should raise radial clot traction: base={:.3}, fluff={:.3}",
            base_kernel.clot_wall_traction_n(),
            fluff_kernel.clot_wall_traction_n()
        );
        assert!(
            fluff_kernel.vessels.wall_strain[m1_idx] > base_kernel.vessels.wall_strain[m1_idx] + 0.12,
            "Push-and-Fluff should raise local M1 hoop wall strain: base={:.3}, fluff={:.3}",
            base_kernel.vessels.wall_strain[m1_idx],
            fluff_kernel.vessels.wall_strain[m1_idx]
        );
    }

    #[test]
    fn test_v7_cyclic_aspiration_unlocks_firm_clot_rim_lock() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16, (m1_idx + 2) as u16];
        let asp_tip = (m1_idx - 1) as u32;

        // Firm/calcified thrombus (phenotype = 2) under STATIC -28.6 inHg suction at 1.2 mm gap
        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 2, 14.0);
        for _ in 0..80 {
            kernel.step(
                0.05,
                &clot_nodes,
                true,
                m1_idx as u32,
                false,
                0.0,
                &[],
                false,
                4,
                0.0,
                false,
                4,
                true,
                asp_tip,
                -28.6,
                0.7,
                0.0,
                1.0,
                false,
                64.0,
                1.2,
            );
        }
        assert!(
            kernel.rim_locked(),
            "Firm calcified clot must hit frictional rim-lock under static vacuum"
        );
        let static_ing = kernel.clot_ingestion_frac();
        assert!(
            static_ing >= 0.36 && static_ing <= 0.48,
            "Static firm-clot ingestion should stall around 0.38..0.46, got {static_ing:.3}"
        );

        // Switch to CYCLIC 2 Hz RapidPulse (-18.0 <-> -28.6 inHg) -> viscoelastic creep unlocks rim-lock to 1.0!
        for step in 0..90 {
            let t = step as f32 * 0.05;
            let wave = 0.5 * (1.0 - (core::f32::consts::TAU * 2.0 * t).cos());
            let vac = -18.0 - 10.6 * wave;
            kernel.step(
                0.05,
                &clot_nodes,
                true,
                m1_idx as u32,
                false,
                0.0,
                &[],
                false,
                4,
                0.0,
                false,
                4,
                true,
                asp_tip,
                vac,
                0.85,
                0.0,
                1.0,
                true,
                64.0,
                1.2,
            );
        }
        assert!(
            !kernel.rim_locked(),
            "Cyclic 2 Hz aspiration should unlock firm-clot rim-lock"
        );
        assert!(
            kernel.clot_ingestion_frac() >= 0.95,
            "Cyclic 2 Hz aspiration should drive ingestion_frac >= 0.95, got {:.3}",
            kernel.clot_ingestion_frac()
        );
        assert!(
            kernel.pore_fluid_expelled() > 0.70,
            "Cyclic aspiration should expel pore fluid (>0.70), got {:.3}",
            kernel.pore_fluid_expelled()
        );
    }

    #[test]
    fn test_v7_micro_cfd_sink_decay_bevel_alignment_and_wake_tracers() {
        let (pos, rad, par, zone, calc, terr, targ, _, _, m1_idx) = build_synthetic_ica_mca_tree();
        let clot_nodes = [m1_idx as u16, (m1_idx + 1) as u16];
        let asp_tip = (m1_idx - 1) as u32;

        let mut kernel = NeuroVistKernel::new(&pos, &rad, &par, &zone, &calc, &terr, &targ, 1, 12.0);
        // Find optimal bevel torque for this M1 node
        let mut best_deg = 0.0_f32;
        let mut best_align = 0.0_f32;
        for deg in (0..360).step_by(10) {
            let a = MicroCfdSolver::compute_bevel_alignment(&kernel.vessels, m1_idx, asp_tip as usize, deg as f64) as f32;
            if a > best_align {
                best_align = a;
                best_deg = deg as f32;
            }
        }
        let worst_deg = (best_deg + 180.0) % 360.0;

        // 1. Close gap (1.5 mm) + aligned bevel -> high capture efficiency (> 0.85) & strong suction force
        for _ in 0..10 {
            kernel.step(0.016, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 4, 0.0, false, 4, true, asp_tip, -28.0, 0.8, 0.0, 1.0, false, best_deg, 1.5);
        }
        let eff_close_aligned = kernel.capture_efficiency();
        let force_close_aligned = kernel.suction_force_n();
        let bypass_aligned = kernel.wall_bypass_frac();
        assert!(kernel.micro_cfd_active(), "Micro-CFD must be active at 1.5 mm gap");
        assert_eq!(kernel.micro_cfd_wake_count(), 512, "Must maintain 512 active 3D wake tracers");
        assert!(
            eff_close_aligned > 0.85,
            "Aligned 1.5 mm capture efficiency should exceed 0.85, got {eff_close_aligned:.3}"
        );
        assert!(force_close_aligned > 0.18, "Close aligned suction force should exceed 0.18 N, got {force_close_aligned:.3}");

        // Verify all 512 stride-7 tracers are finite with realistic non-zero 3D velocities
        let mut max_speed_norm = 0.0_f32;
        for i in 0..512 {
            let base = i * 7;
            for k in 0..7 {
                assert!(kernel.micro_cfd.wake_data[base + k].is_finite(), "NaN/Inf in micro-CFD tracer {i}[{k}]");
            }
            max_speed_norm = max_speed_norm.max(kernel.micro_cfd.wake_data[base + 6]);
        }
        assert!(max_speed_norm > 0.35, "Expected brisk sink/vortex wake speeds (>0.35), got {max_speed_norm:.3}");

        // 2. Rotate bevel 180 deg away (facing outer wall) at same 1.5 mm gap -> capture drops & wall bypass spikes!
        kernel.step(0.016, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 4, 0.0, false, 4, true, asp_tip, -28.0, 0.8, 0.0, 1.0, false, worst_deg, 1.5);
        let eff_misaligned = kernel.capture_efficiency();
        let bypass_misaligned = kernel.wall_bypass_frac();
        assert!(
            eff_misaligned < eff_close_aligned * 0.50,
            "Wall-facing bevel should cut capture efficiency >50%: aligned={eff_close_aligned:.3}, misaligned={eff_misaligned:.3}"
        );
        assert!(
            bypass_misaligned > bypass_aligned + 0.35,
            "Wall-facing bevel should increase eccentric wall bypass: aligned={bypass_aligned:.3}, misaligned={bypass_misaligned:.3}"
        );

        // 3. Pull back to 6.0 mm gap (even with optimal bevel!) -> 1/d^2 sink decay plunges capture < 0.25!
        kernel.step(0.016, &clot_nodes, true, m1_idx as u32, false, 0.0, &[], false, 4, 0.0, false, 4, true, asp_tip, -28.0, 0.1, 0.0, 1.0, false, best_deg, 6.0);
        let eff_far = kernel.capture_efficiency();
        assert!(
            eff_far < 0.25,
            "Capture efficiency at 6.0 mm gap must drop < 0.25 due to 3D sink decay, got {eff_far:.3}"
        );
    }
}

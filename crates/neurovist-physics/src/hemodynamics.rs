use crate::xpbd_rods::{CosseratRod, DeformableVesselTree};

pub const NUM_TERRITORIES: usize = 10;

/// Ford et al. (2005, Physiol. Meas.) 7-harmonic normalized ICA volumetric waveform coefficients.
const FORD_A: [f64; 7] = [
    -0.152001, -0.111619, 0.043304, 0.028871, 0.002098, -0.027237, -0.000557,
];
const FORD_B: [f64; 7] = [
    0.129013, -0.031435, -0.086106, 0.028263, 0.010177, 0.012160, 0.004821,
];

/// Evaluates the 7-harmonic Ford et al. (2005) 72 BPM pulsatile cardiac waveform.
/// Returns (cardiac_phase in [0,1), flow_multiplier ~ [0.653 .. 1.661], cycle mean = 1.000).
#[inline]
pub fn eval_ford2005_waveform(time_sec: f64, heart_rate_bpm: f64) -> (f64, f64) {
    let period = 60.0 / heart_rate_bpm.clamp(40.0, 140.0);
    let tau = (time_sec.rem_euclid(period)) / period;
    let mut sum = 0.0;
    let two_pi_tau = core::f64::consts::TAU * tau;
    for k in 0..7 {
        let angle = ((k + 1) as f64) * two_pi_tau;
        sum += FORD_A[k] * angle.cos() + FORD_B[k] * angle.sin();
    }
    let phi = (1.0 + 1.60 * sum).clamp(0.45, 2.0);
    (tau, phi)
}

/// Exact concentric-annulus Poiseuille fourth-power effective radius (r_eff^4).
#[inline]
pub fn annular_r_eff4(r_outer: f64, r_inner: f64) -> f64 {
    let ro4 = r_outer.powi(4);
    if r_inner <= 1e-7 {
        return ro4;
    }
    if r_inner >= 0.985 * r_outer {
        return 1e-6 * ro4;
    }
    let ri2 = r_inner * r_inner;
    let ro2 = r_outer * r_outer;
    let diff = ro2 - ri2;
    let ln_ratio = (r_outer / r_inner).ln().max(1e-6);
    (ro4 - ri2 * ri2 - (diff * diff) / ln_ratio).max(1e-6 * ro4)
}

/// Arrhenius log-mixing viscosity for blood (3.5 mPa*s) + Omnipaque-300 contrast (8.0 mPa*s).
#[inline]
pub fn arrhenius_viscosity(contrast_frac: f64) -> f64 {
    const MU_BLOOD: f64 = 3.5e-3;
    const MU_CONTRAST: f64 = 8.0e-3;
    let c = contrast_frac.clamp(0.0, 1.0);
    MU_BLOOD * (c * (MU_CONTRAST / MU_BLOOD).ln()).exp()
}

/// Smooth Hermite step from 0 to 1 over [edge0, edge1].
#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Minmod TVD slope limiter for oscillation-free 2nd-order upwind contrast advection.
#[inline]
fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// Inputs passed per frame to the hemodynamic & contrast solver.
#[derive(Clone, Copy, Debug)]
pub struct HemoStepParams {
    pub injecting: bool,
    pub injection_node_idx: usize,
    pub injection_rate_ml_s: f64,
    pub bgc_inflated: bool,
    pub bgc_tip_node_idx: usize,
    pub aspiration_on: bool,
    pub aspiration_tip_node_idx: usize,
    pub vacuum_inhg: f64, // 0 .. -29
    pub corking_frac: f64, // 0 .. 1
    pub stent_deployed: f64, // 0 .. 1
}

/// Pulsatile Poiseuille tree solver + 2-layer parabolic TVD contrast PDE + 3-phase angiography.
pub struct HemodynamicSolver {
    pub cardiac_time: f64,
    pub heart_rate_bpm: f64,
    pub cardiac_phase: f32,
    pub cardiac_flow_factor: f32,

    // Exact O(N) tree network buffers
    pub pressure_pa: Vec<f64>,
    pub edge_conductance: Vec<f64>,
    pub edge_flow_m3s: Vec<f64>,
    pub edge_vel_ms: Vec<f64>,
    pub baseline_edge_flow: Vec<f64>,
    pub term_conductance: Vec<f64>,
    pub alpha_tree: Vec<f64>,
    pub beta_tree: Vec<f64>,
    pub node_catheter_r: Vec<f64>,

    // Occlusion masks updated each frame
    pub clot_core_mask: Vec<u8>,
    pub primary_blocked_mask: Vec<u8>,
    pub embolus_blocked_mask: Vec<u8>,
    pub bgc_arrest_mask: Vec<u8>,
    pub stump_proximal_mask: Vec<u8>,
    pub stump_dist_to_clot_mm: Vec<f64>,
    pub downstream_dist_mm: Vec<f64>,
    pub branch_vel_disp: Vec<f64>, // 0.86..1.14 organic microvascular transit dispersion
    pub asp_suction_mask: Vec<u8>, // nodes within ~32mm distal to active 6F aspiration tip

    // 2-Layer parabolic contrast PDE (0..1)
    pub c_core: Vec<f32>,
    pub c_wall: Vec<f32>,
    pub c_total: Vec<f32>,
    pub node_flow_factor: Vec<f32>,

    // 3-Phase cerebral angiography compartments (10 VesselTerritory indices)
    pub cap_stage1: [f64; NUM_TERRITORIES],
    pub cap_stage2: [f64; NUM_TERRITORIES],
    pub cap_blush: [f32; NUM_TERRITORIES],
    pub cort_vein: [f64; NUM_TERRITORIES],
    pub dural_sinus: f64,
    pub venous_phase: [f32; NUM_TERRITORIES],
    pub reflux_intensity: f32,
    pub angiographic_phase_code: u8, // 0=idle, 1=arterial, 2=capillary, 3=venous
    /// Elapsed time (s) since current contrast bolus / DSA run began (gates strict venous onset >= 3.4s)
    pub bolus_age_sec: f64,
    pub bolus_active: bool,
    pub bolus_peak_arterial: f64,
    pub last_inj_territory: u8,
    prev_injecting: bool,

    // Scratch buffers (zero allocation per step)
    scratch_core: Vec<f32>,
    scratch_wall: Vec<f32>,
}

impl HemodynamicSolver {
    pub fn new(vessels: &DeformableVesselTree) -> Self {
        let n = vessels.num_nodes;
        // Deterministic organic per-branch microvascular transit dispersion (0.86..1.14x)
        let mut branch_vel_disp = vec![1.0_f64; n];
        for &u16_idx in &vessels.bfs_order {
            let u = u16_idx as usize;
            let p = vessels.parent[u];
            if p >= 0 && (p as usize) < n {
                let pu = p as usize;
                let sibs = vessels.children_of(pu);
                if sibs.len() >= 2 {
                    // Hash node index & radius cleanly into [-1, +1] for realistic cortical branch heterogeneity
                    let h = ((u as u64).wrapping_mul(2654435761) ^ ((pu as u64).wrapping_mul(2246822519))) & 0xFFFF;
                    let u01 = (h as f64) / 65535.0;
                    let delta = (u01 * 2.0 - 1.0) * 0.14;
                    let rad_bias = ((vessels.rest_radius[u] - 0.85e-3) / 1.5e-3).clamp(-0.04, 0.04);
                    branch_vel_disp[u] = (branch_vel_disp[pu] * (1.0 + delta) + rad_bias).clamp(0.86, 1.14);
                } else {
                    branch_vel_disp[u] = branch_vel_disp[pu];
                }
            }
        }

        let mut solver = Self {
            cardiac_time: 0.0,
            heart_rate_bpm: 72.0,
            cardiac_phase: 0.0,
            cardiac_flow_factor: 1.0,
            pressure_pa: vec![12_265.0; n],
            edge_conductance: vec![1e-10; n],
            edge_flow_m3s: vec![0.0; n],
            edge_vel_ms: vec![0.0; n],
            baseline_edge_flow: vec![1e-7; n],
            term_conductance: vec![0.0; n],
            alpha_tree: vec![0.0; n],
            beta_tree: vec![0.0; n],
            node_catheter_r: vec![0.0; n],
            clot_core_mask: vec![0; n],
            primary_blocked_mask: vec![0; n],
            embolus_blocked_mask: vec![0; n],
            bgc_arrest_mask: vec![0; n],
            stump_proximal_mask: vec![0; n],
            stump_dist_to_clot_mm: vec![999.0; n],
            downstream_dist_mm: vec![0.0; n],
            branch_vel_disp,
            asp_suction_mask: vec![0; n],
            c_core: vec![0.0; n],
            c_wall: vec![0.0; n],
            c_total: vec![0.0; n],
            node_flow_factor: vec![1.0; n],
            cap_stage1: [0.0; NUM_TERRITORIES],
            cap_stage2: [0.0; NUM_TERRITORIES],
            cap_blush: [0.0; NUM_TERRITORIES],
            cort_vein: [0.0; NUM_TERRITORIES],
            dural_sinus: 0.0,
            venous_phase: [0.0; NUM_TERRITORIES],
            reflux_intensity: 0.0,
            angiographic_phase_code: 0,
            bolus_age_sec: 0.0,
            bolus_active: false,
            bolus_peak_arterial: 0.0,
            last_inj_territory: 1,
            prev_injecting: false,
            scratch_core: vec![0.0; n],
            scratch_wall: vec![0.0; n],
        };
        solver.calibrate_windkessel_terminals(vessels);
        solver
    }

    /// Calibrates Murray's Law terminal resistances R_term ~ r^-3 per territory so baseline unoccluded
    /// flows match Zarrinkoob (2015) human PC-MRI benchmarks (ICA ~257 mL/min, MCA ~146 mL/min, ACA ~82 mL/min, BA ~145 mL/min).
    fn calibrate_windkessel_terminals(&mut self, vessels: &DeformableVesselTree) {
        let n = vessels.num_nodes;
        self.term_conductance.fill(0.0);

        // Target baseline volumetric flows (m^3/s) per territory at deltaP = 84 mmHg (11,199 Pa)
        // 1 mL/min = 1.6667e-8 m^3/s
        let target_flow_m3s = |terr: u8| -> f64 {
            match terr {
                0 => 100.0 * 1.6667e-8, // aorta side branches
                1 | 2 => 65.0 * 1.6667e-8, // ICA collateral leaves (ophthalmic/pcom)
                3 | 4 => 95.0 * 1.6667e-8, // ECA
                5 | 6 => 146.0 * 1.6667e-8, // R-MCA / L-MCA
                7 | 8 => 82.0 * 1.6667e-8, // R-ACA / L-ACA
                _ => 145.0 * 1.6667e-8, // Posterior (Basilar/PCA)
            }
        };

        let mut terr_r3_sum = [0.0_f64; NUM_TERRITORIES];
        for i in 0..n {
            if vessels.children_of(i).is_empty() {
                let t = (vessels.territory[i] as usize).min(NUM_TERRITORIES - 1);
                terr_r3_sum[t] += vessels.rest_radius[i].powi(3);
            }
        }

        const DELTA_P_NOMINAL: f64 = 11_199.0; // 92 mmHg MAP - 8 mmHg P_ven
        for i in 0..n {
            if vessels.children_of(i).is_empty() {
                let t = (vessels.territory[i] as usize).min(NUM_TERRITORIES - 1);
                let denom = terr_r3_sum[t].max(1e-12);
                let leaf_q = target_flow_m3s(t as u8) * (vessels.rest_radius[i].powi(3) / denom);
                self.term_conductance[i] = leaf_q / DELTA_P_NOMINAL;
            }
        }

        // Solve once cleanly unoccluded at Phi = 1.0 to record baseline edge flows for flow-factor normalization
        let neutral = HemoStepParams {
            injecting: false,
            injection_node_idx: 0,
            injection_rate_ml_s: 0.0,
            bgc_inflated: false,
            bgc_tip_node_idx: 0,
            aspiration_on: false,
            aspiration_tip_node_idx: 0,
            vacuum_inhg: 0.0,
            corking_frac: 0.0,
            stent_deployed: 0.0,
        };
        self.solve_poiseuille_tree(vessels, &neutral, 1.0);
        for i in 0..n {
            self.baseline_edge_flow[i] = self.edge_flow_m3s[i].abs().max(1e-10);
        }
    }

    /// Clears transient bolus/capillary/venous compartments cleanly when starting a fresh DSA run.
    pub fn reset_contrast_run(&mut self) {
        self.cap_stage1 = [0.0; NUM_TERRITORIES];
        self.cap_stage2 = [0.0; NUM_TERRITORIES];
        self.cap_blush = [0.0; NUM_TERRITORIES];
        self.cort_vein = [0.0; NUM_TERRITORIES];
        self.dural_sinus = 0.0;
        self.venous_phase = [0.0; NUM_TERRITORIES];
        self.bolus_age_sec = 0.0;
        self.bolus_active = false;
        self.bolus_peak_arterial = 0.0;
        self.prev_injecting = false;
    }

    pub fn reset(&mut self) {
        self.cardiac_time = 0.0;
        self.cardiac_phase = 0.0;
        self.cardiac_flow_factor = 1.0;
        self.c_core.fill(0.0);
        self.c_wall.fill(0.0);
        self.c_total.fill(0.0);
        self.node_flow_factor.fill(1.0);
        self.reflux_intensity = 0.0;
        self.angiographic_phase_code = 0;
        self.reset_contrast_run();
    }

    /// Populates catheter occupancy radii per vessel node for exact concentric-annulus Poiseuille blockage.
    pub fn update_catheter_occupancy(&mut self, rods: &[CosseratRod; 5]) {
        self.node_catheter_r.fill(0.0);
        for rod in rods {
            if !rod.inserted || rod.active_nodes < 2 {
                continue;
            }
            for &vn in &rod.path_vessel_nodes {
                let idx = vn as usize;
                if idx < self.node_catheter_r.len() {
                    if rod.spec.outer_radius_m > self.node_catheter_r[idx] {
                        self.node_catheter_r[idx] = rod.spec.outer_radius_m;
                    }
                }
            }
        }
    }

    /// Updates occlusion & BGC flow-arrest masks via BFS propagation in O(N).
    pub fn update_occlusion_masks(
        &mut self,
        vessels: &DeformableVesselTree,
        clot_core_nodes: &[u16],
        clot_active: bool,
        emboli_nodes: &[u16],
        bgc_inflated: bool,
        bgc_tip_node: usize,
    ) {
        let n = vessels.num_nodes;
        self.clot_core_mask.fill(0);
        self.primary_blocked_mask.fill(0);
        self.embolus_blocked_mask.fill(0);
        self.bgc_arrest_mask.fill(0);
        self.stump_proximal_mask.fill(0);
        self.stump_dist_to_clot_mm.fill(999.0);
        self.downstream_dist_mm.fill(0.0);

        if clot_active {
            for &id in clot_core_nodes {
                let idx = id as usize;
                if idx < n {
                    self.clot_core_mask[idx] = 1;
                    self.primary_blocked_mask[idx] = 1;
                }
            }
        }
        for &id in emboli_nodes {
            let idx = id as usize;
            if idx < n {
                self.embolus_blocked_mask[idx] = 1;
            }
        }
        if bgc_inflated && bgc_tip_node < n {
            self.bgc_arrest_mask[bgc_tip_node] = 1;
        }

        // Single topological BFS pass propagates downstream occlusion & distance in O(N)
        for &u16_idx in &vessels.bfs_order {
            let u = u16_idx as usize;
            let p = vessels.parent[u];
            if p < 0 || (p as usize) >= n {
                continue;
            }
            let pu = p as usize;
            let seg_mm = vessels.rest_edge_len[u] * 1e3;
            if self.primary_blocked_mask[pu] != 0 && self.primary_blocked_mask[u] == 0 {
                self.primary_blocked_mask[u] = 1;
                self.downstream_dist_mm[u] = self.downstream_dist_mm[pu] + seg_mm;
            }
            if self.embolus_blocked_mask[pu] != 0 && self.embolus_blocked_mask[u] == 0 {
                self.embolus_blocked_mask[u] = 1;
                self.downstream_dist_mm[u] = self.downstream_dist_mm[pu] + seg_mm;
            }
            if self.bgc_arrest_mask[pu] != 0 {
                self.bgc_arrest_mask[u] = 1;
            }
        }

        // Identify blind-ending proximal occlusion stump (<= 22 mm upstream of active clot on occluded branch)
        // Stops cleanly before any bifurcation that feeds a patent sibling branch (e.g., preserves fast ACA washout!)
        if clot_active && !clot_core_nodes.is_empty() {
            let mut cur = clot_core_nodes[0] as usize;
            let mut dist_up_mm = 0.0_f64;
            for _ in 0..14 {
                if cur >= n {
                    break;
                }
                let p = vessels.parent[cur];
                if p < 0 || (p as usize) >= n {
                    break;
                }
                let pu = p as usize;
                dist_up_mm += vessels.rest_edge_len[cur] * 1e3;
                if dist_up_mm > 22.0 {
                    break;
                }
                // Check whether ALL children of `pu` are occluded/stump (true blind cul-de-sac!)
                let all_children_occluded = vessels.children_of(pu).iter().all(|&ch| {
                    let ci = ch as usize;
                    self.primary_blocked_mask[ci] != 0 || self.stump_proximal_mask[ci] != 0
                });
                if !all_children_occluded {
                    // Mark immediate 1-node ostium transition gently if within 4mm, then stop at patent junction
                    if dist_up_mm <= 4.0 {
                        self.stump_proximal_mask[pu] = 1;
                        self.stump_dist_to_clot_mm[pu] = dist_up_mm;
                    }
                    break;
                }
                self.stump_proximal_mask[pu] = 1;
                self.stump_dist_to_clot_mm[pu] = dist_up_mm;
                cur = pu;
            }
        }
    }

    /// Exact non-iterative O(N) Hagen-Poiseuille tree solver:
    /// Handles systolic/diastolic pulsatility, catheter annulus blockage, Arrhenius viscosity,
    /// clot/BGC resistance, syringe injection volumetric source (producing diastolic retrograde reflux!),
    /// and aspiration negative-pressure vacuum sink (producing BGC flow reversal!).
    pub fn solve_poiseuille_tree(
        &mut self,
        vessels: &DeformableVesselTree,
        params: &HemoStepParams,
        q_pulse: f64,
    ) {
        let n = vessels.num_nodes;
        const P_VEN: f64 = 1_066.5; // 8 mmHg
        const P_MAP: f64 = 12_265.0; // 92 mmHg
        let p_root = P_VEN + (P_MAP - P_VEN) * q_pulse;

        // 1. Edge conductances G_e = pi * r_eff^4 / (8 * mu_eff * L_e * M_clot * M_bgc)
        for i in 0..n {
            let p = vessels.parent[i];
            if p < 0 || (p as usize) >= n {
                self.edge_conductance[i] = 0.0;
                continue;
            }
            let r_o = vessels.live_radius[i].max(0.25e-3);
            let r_i = self.node_catheter_r[i];
            let r_eff4 = annular_r_eff4(r_o, r_i);
            let mu = arrhenius_viscosity(self.c_total[i] as f64);
            let len = vessels.rest_edge_len[i].max(0.4e-3);

            let mut m_clot = 1.0_f64;
            if self.clot_core_mask[i] != 0 {
                // Deploying stentriever opens a temporary bypass channel (Chueh 2013)
                m_clot = if params.stent_deployed > 0.5 { 8.0 } else { 1.0e4 };
            } else if self.embolus_blocked_mask[i] != 0 && self.downstream_dist_mm[i] < 0.5 {
                m_clot = 1.0e4;
            }

            let m_bgc = if params.bgc_inflated && i == params.bgc_tip_node_idx {
                5.0e4
            } else {
                1.0
            };

            let stenosis_mult = 1.0 + vessels.calcification[i] * 0.45;
            let res = (8.0 * mu * len) / (core::f64::consts::PI * r_eff4)
                * m_clot
                * m_bgc
                * stenosis_mult;
            self.edge_conductance[i] = 1.0 / res.max(1e3);
        }

        // Aspiration catheter conductance to vacuum reservoir (SOFIA Plus ID = 1.78mm, L = 1.31m)
        let asp_vac_pa = params.vacuum_inhg.abs() * 3386.39; // 28 inHg = 94.82 kPa
        let p_vac = P_VEN - asp_vac_pa;
        let g_asp_base = if params.aspiration_on && asp_vac_pa > 100.0 {
            let r_id = 0.889e-3_f64;
            let g_tube = core::f64::consts::PI * r_id.powi(4) / (8.0 * 3.5e-3 * 1.31);
            g_tube * (1.0 - params.corking_frac.clamp(0.0, 0.96))
        } else {
            0.0
        };

        // Syringe injection volumetric source (+Q_inj in m^3/s, 1 mL/s = 1e-6 m^3/s)
        let q_inj_m3s = if params.injecting {
            params.injection_rate_ml_s.clamp(0.5, 10.0) * 1.0e-6
        } else {
            0.0
        };

        // 2. Post-order bottom-up elimination: P_u = alpha_u * P_parent + beta_u
        self.alpha_tree.fill(0.0);
        self.beta_tree.fill(0.0);

        for &u16_idx in &vessels.rev_bfs_order {
            let u = u16_idx as usize;
            let g_par = self.edge_conductance[u];
            let g_term = self.term_conductance[u];
            let g_asp = if params.aspiration_on && u == params.aspiration_tip_node_idx {
                g_asp_base
            } else {
                0.0
            };
            let s_inj = if params.injecting && u == params.injection_node_idx {
                q_inj_m3s
            } else {
                0.0
            };

            let mut denom = g_par + g_term + g_asp;
            let mut rhs = g_term * P_VEN + g_asp * p_vac + s_inj;

            for &ch16 in vessels.children_of(u) {
                let c = ch16 as usize;
                let g_c = self.edge_conductance[c];
                denom += g_c * (1.0 - self.alpha_tree[c]);
                rhs += g_c * self.beta_tree[c];
            }

            if denom > 1e-24 {
                self.alpha_tree[u] = g_par / denom;
                self.beta_tree[u] = rhs / denom;
            }
        }

        // 3. Pre-order top-down back-substitution: exact nodal pressures & signed edge flows
        for &u16_idx in &vessels.bfs_order {
            let u = u16_idx as usize;
            let p = vessels.parent[u];
            if p < 0 || (p as usize) >= n {
                self.pressure_pa[u] = p_root;
                self.edge_flow_m3s[u] = 0.0;
                self.edge_vel_ms[u] = 0.0;
            } else {
                let pu = p as usize;
                let p_u = self.alpha_tree[u] * self.pressure_pa[pu] + self.beta_tree[u];
                self.pressure_pa[u] = p_u;
                let q_e = self.edge_conductance[u] * (self.pressure_pa[pu] - p_u);
                self.edge_flow_m3s[u] = q_e;

                let r_o = vessels.live_radius[u].max(0.25e-3);
                let r_i = self.node_catheter_r[u].min(r_o * 0.92);
                let area_open = core::f64::consts::PI * (r_o * r_o - r_i * r_i).max(1e-8);
                // Clamp velocity to realistic physiological/jet bounds [-1.8, +2.2] m/s
                self.edge_vel_ms[u] = (q_e / area_open).clamp(-1.8, 2.2);
            }
        }

        // 3.5 Tag active 6F aspiration vacuum suction zone (~34mm distal to aspiration catheter mouth)
        //     and apply physical retrograde flow reversal when vacuum < -10 inHg!
        self.asp_suction_mask.fill(0);
        if params.aspiration_on && params.vacuum_inhg < -10.0 && params.aspiration_tip_node_idx < n {
            let vac_frac = ((-params.vacuum_inhg - 10.0) / 18.5).clamp(0.15, 1.0);
            let mut stack: Vec<(usize, f64)> = Vec::with_capacity(24);
            self.asp_suction_mask[params.aspiration_tip_node_idx] = 1;
            for &ch16 in vessels.children_of(params.aspiration_tip_node_idx) {
                let ci = ch16 as usize;
                stack.push((ci, vessels.rest_edge_len[ci] * 1e3));
            }
            while let Some((node_u, dist_mm)) = stack.pop() {
                if dist_mm > 34.0 || self.clot_core_mask[node_u] != 0 {
                    continue;
                }
                self.asp_suction_mask[node_u] = 1;
                // Under BGC flow arrest + aspiration, distal lumen reverses cleanly toward 6F mouth (-0.18..-0.45 m/s);
                // without BGC, vacuum still pulls nearby distal blood/fragments retrogradely within ~18mm!
                let falloff = (1.0 - dist_mm / 38.0).clamp(0.15, 1.0);
                let rev_vel = if params.bgc_inflated {
                    -0.38 * vac_frac * falloff
                } else {
                    -0.20 * vac_frac * falloff
                };
                if params.bgc_inflated || dist_mm <= 20.0 {
                    self.edge_vel_ms[node_u] = self.edge_vel_ms[node_u].min(rev_vel);
                }
                for &ch16 in vessels.children_of(node_u) {
                    let ci = ch16 as usize;
                    stack.push((ci, dist_mm + vessels.rest_edge_len[ci] * 1e3));
                }
            }
        }

        // 4. Compute normalized display/clinical nodeFlowFactor [0..1] (with faint pial collateral trickle)
        let mut max_down_mm = 1.0_f64;
        for &d in &self.downstream_dist_mm {
            if d > max_down_mm {
                max_down_mm = d;
            }
        }

        for i in 0..n {
            if self.primary_blocked_mask[i] != 0 || self.embolus_blocked_mask[i] != 0 {
                if self.clot_core_mask[i] != 0
                    || (self.embolus_blocked_mask[i] != 0 && self.downstream_dist_mm[i] < 0.5)
                {
                    self.node_flow_factor[i] = 0.015;
                } else {
                    let d_norm = (self.downstream_dist_mm[i] / max_down_mm.max(25.0)).clamp(0.0, 1.0);
                    let is_leaf = vessels.children_of(i).is_empty();
                    let pial = if is_leaf {
                        0.09 + 0.03 * d_norm
                    } else {
                        0.02 + 0.075 * d_norm
                    };
                    self.node_flow_factor[i] = pial.clamp(0.02, 0.12) as f32;
                }
                continue;
            }

            if self.bgc_arrest_mask[i] != 0 {
                self.node_flow_factor[i] = if params.aspiration_on { 0.02 } else { 0.05 };
                continue;
            }

            let ratio = if vessels.parent[i] < 0 {
                1.0
            } else {
                (self.edge_flow_m3s[i].abs() / (self.baseline_edge_flow[i] * q_pulse.max(0.45)))
                    .clamp(0.0, 1.2)
            };
            let stenosis_drag = (1.0 - vessels.calcification[i] * 0.22).clamp(0.72, 1.0);
            // Keep unobstructed patent vessels cleanly in [0.75..1.0] for accurate mTICI & visualization
            let f = if ratio > 0.25 {
                (0.75 + 0.25 * ratio.min(1.0)) * stenosis_drag
            } else {
                ratio * stenosis_drag
            };
            self.node_flow_factor[i] = f.clamp(0.0, 1.0) as f32;
        }
    }

    /// Steps 2-layer parabolic TVD contrast advection-dispersion (1.5u core + 0.5u wall)
    /// + automatic retrograde reflux + 3-phase arterial/capillary/venous angiography ODEs.
    pub fn step_contrast_and_three_phase(
        &mut self,
        vessels: &DeformableVesselTree,
        params: &HemoStepParams,
        dt: f64,
    ) {
        let n = vessels.num_nodes;
        if n == 0 {
            return;
        }
        let inj_idx = params.injection_node_idx.min(n - 1);

        // Compute retrograde reflux intensity from exact signed hydraulic edge flow proximal to tip!
        let mut reflux_target = 0.0_f64;
        if params.injecting && vessels.parent[inj_idx] >= 0 {
            let q_prox = self.edge_flow_m3s[inj_idx];
            let in_diastole = (self.cardiac_flow_factor as f64) < 1.08;
            if q_prox < 0.0 {
                // Exact hydraulic flow reversal upstream of catheter tip!
                let base_q = self.baseline_edge_flow[inj_idx].max(1e-7);
                reflux_target = ((-q_prox) / (base_q * 0.78)).clamp(0.24, 1.0);
            } else if params.injection_rate_ml_s >= 5.2 && in_diastole {
                // Transient diastolic reflux puff when forceful syringe (>=5.2 mL/s) approaches ICA capacity
                reflux_target = ((params.injection_rate_ml_s - 4.6) * 0.22).clamp(0.15, 0.72);
            } else if params.injection_rate_ml_s >= 6.0 {
                reflux_target = ((params.injection_rate_ml_s - 5.2) * 0.16).clamp(0.12, 0.45);
            }
        }
        let reflux_blend = (dt * 8.0).clamp(0.0, 1.0);
        self.reflux_intensity =
            (self.reflux_intensity as f64 + (reflux_target - self.reflux_intensity as f64) * reflux_blend)
                .clamp(0.0, 1.0) as f32;

        // Track bolus onset timer BEFORE advection so delayed pial collaterals & venous phase stay synchronized
        if params.injecting {
            self.last_inj_territory = vessels.territory[inj_idx];
            if !self.prev_injecting && (!self.bolus_active || self.bolus_age_sec > 7.5) {
                self.bolus_age_sec = 0.0;
                self.bolus_active = true;
                self.bolus_peak_arterial = 0.0;
                self.cort_vein = [0.0; NUM_TERRITORIES];
                self.dural_sinus = 0.0;
                self.venous_phase = [0.0; NUM_TERRITORIES];
            }
        }
        self.prev_injecting = params.injecting;
        if self.bolus_active {
            self.bolus_age_sec += dt;
        }

        // 1. True Pulsatile Systolic-Diastolic Contrast Mixing Ratio (Cardiac Bolus Waves / "Beading")
        //    Systole surges native blood -> transiently dilutes bolus (~0.56); Diastole -> dense black packet (~0.94)!
        //    Under inflated BGC balloon flow arrest, native blood drops to ~8% -> nearly pure undiluted contrast (~0.96).
        let sub_steps = ((0.65 * dt / 0.0022).ceil() as usize).clamp(3, 8);
        let sub_dt = dt / (sub_steps as f64);
        let phi_card = self.cardiac_flow_factor as f64;
        let pulse_norm = ((phi_card - 0.65) / 1.01).clamp(0.0, 1.0);
        let target_inj_c = if params.injecting {
            let q_inj = params.injection_rate_ml_s.clamp(0.5, 10.0) * 1.0e-6;
            let q_base = self.baseline_edge_flow[inj_idx].clamp(3.0e-6, 6.2e-6);
            let bgc_scale = if params.bgc_inflated { 0.08 } else { 1.0 };
            // Modulate systolic blood surge vs diastolic lull so cardiac waves ("beading") clearly travel up ICA->M4
            let syst_diast_ratio = 0.34 + 0.92 * pulse_norm;
            let q_blood = (q_base * phi_card * syst_diast_ratio * bgc_scale).max(0.0);
            let turb = 1.0 + 0.025 * (self.cardiac_time * 31.0).sin() * (self.cardiac_time * 17.0 + 0.7).cos();
            ((q_inj / (q_inj + 0.55 * q_blood).max(1e-9)) * turb).clamp(0.35, 0.98)
        } else {
            0.0
        };

        // Precompute maximum downstream distance in occluded territory for ASITN Grade 2-3 leptomeningeal collaterals
        let mut max_down_mm = 0.0_f64;
        for &d in &self.downstream_dist_mm {
            if d > max_down_mm {
                max_down_mm = d;
            }
        }
        let col_thresh_mm = if max_down_mm >= 42.0 {
            36.0
        } else {
            (max_down_mm * 0.62).max(16.0)
        };
        let asp_vac_frac = if params.aspiration_on && params.vacuum_inhg < -10.0 {
            ((-params.vacuum_inhg - 10.0) / 18.5).clamp(0.15, 1.0)
        } else {
            0.0
        };

        self.scratch_core.resize(n, 0.0);
        self.scratch_wall.resize(n, 0.0);

        for _ in 0..sub_steps {
            // 1. Syringe injection source + exact hydraulic retrograde reflux spill into proximal parent/ECA
            if params.injecting {
                let blend = (22.0 * sub_dt).clamp(0.0, 1.0);
                let c0 = self.c_core[inj_idx] as f64;
                let w0 = self.c_wall[inj_idx] as f64;
                self.c_core[inj_idx] = (c0 + (target_inj_c - c0) * blend) as f32;
                self.c_wall[inj_idx] = (w0 + (target_inj_c * 0.92 - w0) * (blend * 0.72)) as f32;

                // Retrograde reflux advects contrast upstream down proximal cervical ICA to CCA bifurcation,
                // feeding a subtle pulsatile diastolic puff (~0.25-0.55) into ipsilateral R-ECA / L-ECA!
                let mut cur = inj_idx;
                let mut dist_back_mm = 0.0_f64;
                let base_reflux = self.reflux_intensity as f64;
                if base_reflux > 0.08 {
                    let rb = (10.0 * sub_dt).clamp(0.0, 1.0);
                    let diast_gate = if phi_card < 1.12 { 1.0 } else { 0.42 };
                    let inj_t = vessels.territory[inj_idx];
                    let target_eca_t: Option<u8> = match inj_t {
                        1 | 5 | 7 => Some(3), // right ICA/MCA/ACA -> right_eca
                        2 | 6 | 8 => Some(4), // left ICA/MCA/ACA -> left_eca
                        _ => None,
                    };
                    for hop in 0..16 {
                        let par = vessels.parent[cur];
                        if par < 0 || (par as usize) >= n {
                            break;
                        }
                        let pu = par as usize;
                        dist_back_mm += vessels.rest_edge_len[cur] * 1e3;
                        if dist_back_mm > 48.0 {
                            break;
                        }
                        let atten = (-dist_back_mm / 28.0).exp();
                        let max_cap = if hop < 2 { 0.72 } else { 0.50 };
                        let r_target = (target_inj_c * base_reflux * 0.62 * diast_gate * atten).min(max_cap);
                        if r_target < 0.05 {
                            break;
                        }
                        let pc = self.c_core[pu] as f64;
                        let pw = self.c_wall[pu] as f64;
                        if r_target > pc {
                            self.c_core[pu] = (pc + (r_target - pc) * rb) as f32;
                        }
                        if r_target * 0.85 > pw {
                            self.c_wall[pu] = (pw + (r_target * 0.85 - pw) * rb) as f32;
                        }
                        if let Some(eca_t) = target_eca_t {
                            for &sib16 in vessels.children_of(pu) {
                                let sib = sib16 as usize;
                                if sib != cur && vessels.territory[sib] == eca_t {
                                    let eca_puff = (r_target * 0.88).min(0.48);
                                    let sc = self.c_core[sib] as f64;
                                    let sw = self.c_wall[sib] as f64;
                                    if eca_puff > sc {
                                        self.c_core[sib] = (sc + (eca_puff - sc) * rb) as f32;
                                    }
                                    if eca_puff * 0.82 > sw {
                                        self.c_wall[sib] = (sw + (eca_puff * 0.82 - sw) * rb) as f32;
                                    }
                                }
                            }
                        }
                        cur = pu;
                    }
                }
            }

            self.scratch_core.copy_from_slice(&self.c_core);
            self.scratch_wall.copy_from_slice(&self.c_wall);

            // 2. Topological 2-layer TVD upwind advection + Dean core/wall exchange
            for &u16_idx in &vessels.bfs_order {
                let u = u16_idx as usize;
                if params.injecting && u == inj_idx {
                    continue;
                }

                let c_u = self.c_core[u] as f64;
                let w_u = self.c_wall[u] as f64;
                let p = vessels.parent[u];

                // Sharp cutoff meniscus at thrombus / embolus core with 72 BPM systolic-diastolic pendulum!
                if self.clot_core_mask[u] != 0
                    || (self.embolus_blocked_mask[u] != 0 && self.downstream_dist_mm[u] < 0.5)
                {
                    let p_conc = if p >= 0 { self.c_core[p as usize] as f64 } else { 0.0 };
                    // Meniscus gently oscillates against the proximal clot face with each heartbeat
                    let meniscus_frac = 0.08 + 0.10 * pulse_norm;
                    let meniscus = (p_conc * meniscus_frac).min(0.15);
                    let b = (6.0 * sub_dt).clamp(0.0, 1.0);
                    self.scratch_core[u] = (c_u + (meniscus - c_u) * b) as f32;
                    self.scratch_wall[u] = (w_u + (meniscus * 0.85 - w_u) * b) as f32;
                    continue;
                }

                // Occluded distal territory: ASITN Grade 2-3 Delayed Retrograde Pial Leptomeningeal Collaterals!
                // Distalmost cortical twigs (downstream_dist_mm >= 36mm) back-fill from periphery inward
                // starting at bolus_age >= 2.1s, peaking 0.16-0.34 around 3.4-5.0s, clearing slowly through 7.5s.
                if self.primary_blocked_mask[u] != 0 || self.embolus_blocked_mask[u] != 0 {
                    let down_mm = self.downstream_dist_mm[u];
                    let is_pial_twig = self.primary_blocked_mask[u] != 0
                        && max_down_mm >= 20.0
                        && down_mm >= col_thresh_mm;
                    if is_pial_twig && self.bolus_active && self.bolus_peak_arterial > 0.25 {
                        let periph_depth = ((down_mm - col_thresh_mm)
                            / (max_down_mm - col_thresh_mm).max(8.0))
                        .clamp(0.0, 1.0);
                        // Retrograde propagation: distalmost M4 leaves fill first (2.1s), inward M3 later (~3.1s)
                        let t_onset = 2.1 + (1.0 - periph_depth) * 1.05;
                        let rise = smoothstep(t_onset, t_onset + 1.45, self.bolus_age_sec);
                        let fall = 1.0 - smoothstep(4.8, 7.6, self.bolus_age_sec);
                        let peak_amp = (0.19 + 0.14 * periph_depth) * self.bolus_peak_arterial.clamp(0.0, 1.0);
                        let col_target = peak_amp * rise * fall;
                        let rate = if col_target > c_u { 1.4 } else { 0.55 };
                        let b = (rate * sub_dt).clamp(0.0, 1.0);
                        self.scratch_core[u] = (c_u + (col_target - c_u) * b) as f32;
                        self.scratch_wall[u] = (w_u + (col_target * 0.92 - w_u) * b) as f32;
                    } else {
                        let decay = (-0.95 * sub_dt).exp();
                        self.scratch_core[u] = (c_u * decay) as f32;
                        self.scratch_wall[u] = (w_u * decay) as f32;
                    }
                    continue;
                }

                if p < 0 || (p as usize) >= n {
                    let decay = (-3.5 * sub_dt).exp();
                    self.scratch_core[u] = (c_u * decay) as f32;
                    self.scratch_wall[u] = (w_u * decay) as f32;
                    continue;
                }

                let pu = p as usize;
                let ds = vessels.rest_edge_len[u].max(0.8e-3);
                let r_u = vessels.live_radius[u].max(0.3e-3);

                // Combine real Poiseuille velocity + organic per-branch microvascular transit dispersion (0.86..1.14x)
                let mut u_bar = self.edge_vel_ms[u];
                let f_norm = self.node_flow_factor[u] as f64;
                let is_bgc_arrest = params.bgc_inflated && self.bgc_arrest_mask[u] != 0;
                let is_stump = self.stump_proximal_mask[u] != 0;
                let is_suction = self.asp_suction_mask[u] != 0 && asp_vac_frac > 0.0;

                if params.injecting && !is_suction && u_bar.abs() < 0.16 {
                    let syringe_fill = 0.14 + 0.022 * params.injection_rate_ml_s;
                    if u_bar >= 0.0 {
                        u_bar = u_bar.max(syringe_fill);
                    }
                } else if !is_bgc_arrest && !is_suction && u_bar.abs() < 0.02 && f_norm > 0.35 {
                    u_bar = 0.24 * f_norm * phi_card;
                }

                // Apply organic per-branch velocity dispersion so distal M3/M4 & A2/A3 twigs fill asymmetrically
                u_bar *= self.branch_vel_disp[u];

                // Under BGC flow arrest (without injection or aspiration), flow velocity stagnates near zero
                if is_bgc_arrest && !params.injecting && !is_suction {
                    u_bar *= 0.15;
                }

                let u_signed = u_bar.clamp(-0.68, 0.76);
                let u_abs = u_signed.abs();

                let alpha_core = ((1.50 * u_abs * sub_dt) / ds).clamp(0.0, 0.86);
                let alpha_wall = ((0.50 * u_abs * sub_dt) / ds).clamp(0.0, 0.75);

                // Select upwind & TVD neighbor according to flow sign (supports true retrograde reflux & vacuum reversal!)
                let (c_up, w_up, c_up2) = if u_signed >= 0.0 {
                    let gp = vessels.parent[pu];
                    let c_gp = if gp >= 0 { self.c_core[gp as usize] as f64 } else { 0.0 };
                    (self.c_core[pu] as f64, self.c_wall[pu] as f64, c_gp)
                } else {
                    // Retrograde flow (ECA reflux OR 6F aspiration vacuum reversal!)
                    let chs = vessels.children_of(u);
                    if !chs.is_empty() {
                        let c0 = chs[0] as usize;
                        // During 6F aspiration vacuum reversal, preserve full contrast streaming back into catheter!
                        let dil = if is_suction { 0.96 } else if chs.len() >= 2 { 0.58 } else { 0.84 };
                        (
                            (self.c_core[c0] as f64) * dil,
                            (self.c_wall[c0] as f64) * dil,
                            (self.c_core[c0] as f64) * dil,
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                };

                let slope = minmod(c_u - c_up, c_up - c_up2);
                let c_face = (c_up + 0.5 * (1.0 - alpha_core) * slope).clamp(0.0, 1.0);

                let dean_factor = 1.0 + 2.5 * (r_u * vessels.rest_curvature[u]).sqrt();
                let d_eff = 0.35 * u_abs * r_u * dean_factor;
                let k_ex = (d_eff / (r_u * r_u)).clamp(0.6, 7.5);
                let ex = k_ex * (c_u - w_u) * sub_dt;

                // Stasis & Stagnation physics:
                // - Blind proximal occlusion stump: 3.2x slower washout ("hanging contrast") + 72 BPM meniscus pendulum!
                // - Inflated BGC arrest zone: stagnant puff hangs in place until deflated or aspirated!
                let mut eff_alpha_c = alpha_core;
                let mut eff_alpha_w = alpha_wall;
                if is_stump && !params.injecting && !is_suction && c_face < c_u {
                    eff_alpha_c *= 0.28;
                    eff_alpha_w *= 0.28;
                }

                let mut washout = if params.injecting {
                    0.035
                } else if is_bgc_arrest && !is_suction {
                    0.035 // BGC flow arrest stagnation!
                } else if f_norm < 0.15 {
                    0.16
                } else {
                    0.28 * f_norm
                };
                if is_stump && !params.injecting && !is_suction {
                    washout /= 3.2; // 3.2x slower proximal occlusion stump washout!
                }

                let mut next_c = c_u + eff_alpha_c * (c_face - c_u) - ex - washout * c_u * sub_dt;
                let mut next_w = w_u + eff_alpha_w * (w_up - w_u) + ex - washout * 0.7 * w_u * sub_dt;

                // Active 6F aspiration mouth vacuum sink removes aspirated contrast straight out of lumen
                if asp_vac_frac > 0.0 && u == params.aspiration_tip_node_idx && !params.injecting {
                    let sink = (-3.6 * asp_vac_frac * sub_dt).exp();
                    next_c *= sink;
                    next_w *= sink;
                }

                // Normal antegrade washout clearing (drastically reduced in blind stump & BGC arrest!)
                if !params.injecting && !is_bgc_arrest && !is_suction && c_up < 0.025 && f_norm >= 0.35 {
                    let clear_rate = if is_stump { 1.25 / 3.2 } else { 1.25 };
                    next_c *= (-clear_rate * f_norm * sub_dt).exp();
                    next_w *= (-(clear_rate * 0.6) * f_norm * sub_dt).exp();
                }

                // Subtle 72 BPM meniscus pendulum oscillation near the occluded clot face
                if is_stump && !params.injecting && self.stump_dist_to_clot_mm[u] <= 8.0 && next_c > 0.08 {
                    let pend = 1.0 + 0.045 * (pulse_norm - 0.5) * sub_dt * 10.0;
                    next_c *= pend;
                }

                self.scratch_core[u] = next_c.clamp(0.0, 1.0) as f32;
                self.scratch_wall[u] = next_w.clamp(0.0, 1.0) as f32;
            }

            for i in 0..n {
                let cc = if self.scratch_core[i] < 0.002 { 0.0 } else { self.scratch_core[i] };
                let cw = if self.scratch_wall[i] < 0.002 { 0.0 } else { self.scratch_wall[i] };
                self.c_core[i] = cc;
                self.c_wall[i] = cw;
                self.c_total[i] = (0.52 * cc + 0.48 * cw).clamp(0.0, 1.0);
            }
        }

        // 3. 3-Phase Cerebral Angiography Cascade with strict physiological transit timing:
        //    - Arterial Phase (0.0 - 2.5s): venous_phase strictly 0.0!
        //    - Capillary Parenchymal Blush (2.0 - 5.5s, peak ~2.8 - 3.6s, wedge void in occluded territory!)
        //    - Cortical Venous & Dural Sinus Drainage (strictly 0.0 for t < 3.4s, ramping smoothly t >= 3.5-4.2s,
        //      peaking 4.8-6.2s, with strong ipsilateral drainage and minimal contralateral <= 0.22x!)
        let mut art_sum = [0.0_f64; NUM_TERRITORIES];
        let mut art_cnt = [0_u32; NUM_TERRITORIES];
        let mut peak_arterial = 0.0_f64;

        for i in 0..n {
            let ct = self.c_total[i] as f64;
            if ct > peak_arterial && self.primary_blocked_mask[i] == 0 {
                peak_arterial = ct;
            }
            if vessels.children_of(i).is_empty() || vessels.rest_radius[i] <= 1.35e-3 {
                let t = (vessels.territory[i] as usize).min(NUM_TERRITORIES - 1);
                let f = self.node_flow_factor[i] as f64;
                let perfused_efflux = if f > 0.22 { ct * f } else { 0.0 };
                art_sum[t] += perfused_efflux;
                art_cnt[t] += 1;
            }
        }
        if peak_arterial > self.bolus_peak_arterial {
            self.bolus_peak_arterial = peak_arterial;
        }

        // Determine ipsilateral vs contralateral hemispheric weighting from injection site
        // Territory map: 0=aorta, 1=r_ica, 2=l_ica, 3=r_eca, 4=l_eca, 5=r_mca, 6=l_mca, 7=r_aca, 8=l_aca, 9=posterior
        let inj_is_right = matches!(self.last_inj_territory, 1 | 3 | 5 | 7);
        let inj_is_left = matches!(self.last_inj_territory, 2 | 4 | 6 | 8);
        let inj_is_post = self.last_inj_territory == 9;

        const TAU_CAP: f64 = 1.25;
        const TAU_VEN1: f64 = 1.45;
        const TAU_VEN2: f64 = 1.95;

        // Smooth microvascular transit dead-time gates
        let cap_gate = if self.bolus_active {
            smoothstep(1.3, 2.3, self.bolus_age_sec)
        } else {
            0.0
        };
        let ven_gate = if self.bolus_active && self.bolus_age_sec >= 3.45 {
            smoothstep(3.45, 4.35, self.bolus_age_sec)
        } else {
            0.0
        };

        let mut ven_inflow_sss = 0.0_f64;
        let mut max_cap = 0.0_f64;
        let mut max_ven = 0.0_f64;
        let mut ipsi_ven_peak = 0.0_f64;

        for t in 0..NUM_TERRITORIES {
            let j_art = if art_cnt[t] > 0 {
                (art_sum[t] / (art_cnt[t] as f64)) * 2.5
            } else {
                0.0
            };

            // Two-stage Erlang capillary blush (MTT ~2.5s, peaks 2.8-3.6s)
            let b1 = self.cap_stage1[t];
            let b2 = self.cap_stage2[t];
            let db1 = j_art - b1 / TAU_CAP;
            let db2 = (b1 - b2) / TAU_CAP;
            self.cap_stage1[t] = (b1 + db1 * dt).max(0.0);
            self.cap_stage2[t] = (b2 + db2 * dt).max(0.0);

            let blush = (self.cap_stage2[t] * 1.35 * cap_gate).clamp(0.0, 0.95);
            self.cap_blush[t] = if blush < 0.002 { 0.0 } else { blush as f32 };
            if blush > max_cap {
                max_cap = blush;
            }

            // Cortical venous drainage stays strictly silent until microvascular transit completes (t >= 3.45s)
            if ven_gate > 0.0 {
                let vc = self.cort_vein[t];
                let dvc = (self.cap_stage2[t] * ven_gate) / TAU_CAP - vc / TAU_VEN1;
                self.cort_vein[t] = (vc + dvc * dt).max(0.0);
                if matches!(t, 5 | 6 | 7 | 8 | 9) {
                    ven_inflow_sss += (self.cort_vein[t] / TAU_VEN1) * 0.65;
                }
            } else {
                self.cort_vein[t] = 0.0;
            }
        }

        if ven_gate > 0.0 {
            let dsss = ven_inflow_sss - self.dural_sinus / TAU_VEN2;
            self.dural_sinus = (self.dural_sinus + dsss * dt).max(0.0);
        } else {
            self.dural_sinus = 0.0;
        }
        let sss_vis = (self.dural_sinus * 1.85 * ven_gate).clamp(0.0, 0.92);

        // First compute raw ipsilateral drainage values
        let mut raw_ven = [0.0_f64; NUM_TERRITORIES];
        for t in 0..NUM_TERRITORIES {
            if ven_gate <= 0.0 {
                raw_ven[t] = 0.0;
                continue;
            }
            let is_right_t = matches!(t, 1 | 3 | 5 | 7);
            let is_left_t = matches!(t, 2 | 4 | 6 | 8);
            let is_post_t = t == 9;

            let hemi_weight = if inj_is_right {
                if is_right_t { 1.0 } else if is_post_t { 0.25 } else { 0.18 }
            } else if inj_is_left {
                if is_left_t { 1.0 } else if is_post_t { 0.25 } else { 0.18 }
            } else if inj_is_post {
                if is_post_t { 1.0 } else { 0.30 }
            } else {
                1.0
            };

            let v_val = (self.cort_vein[t] * 1.45 + sss_vis * 0.42 * hemi_weight) * hemi_weight;
            raw_ven[t] = v_val.clamp(0.0, 0.92);

            if (inj_is_right && is_right_t)
                || (inj_is_left && is_left_t)
                || (inj_is_post && is_post_t)
                || (!inj_is_right && !inj_is_left && !inj_is_post)
            {
                if raw_ven[t] > ipsi_ven_peak {
                    ipsi_ven_peak = raw_ven[t];
                }
            }
        }

        // Enforce strict contralateral <= 0.22x ipsilateral drainage cap
        for t in 0..NUM_TERRITORIES {
            let mut v_tot = raw_ven[t];
            let is_contra = (inj_is_right && matches!(t, 2 | 4 | 6 | 8))
                || (inj_is_left && matches!(t, 1 | 3 | 5 | 7));
            if is_contra {
                v_tot = v_tot.min(ipsi_ven_peak * 0.22);
            }
            self.venous_phase[t] = if v_tot < 0.002 { 0.0 } else { v_tot as f32 };
            if v_tot > max_ven {
                max_ven = v_tot;
            }
        }

        if self.bolus_active && !params.injecting && peak_arterial < 0.01 && max_cap < 0.01 && max_ven < 0.01 && self.bolus_age_sec > 5.0 {
            self.bolus_active = false;
            self.bolus_age_sec = 0.0;
        }

        // Determine dominant angiographic phase
        self.angiographic_phase_code = if peak_arterial > 0.22 && (params.injecting || self.bolus_age_sec < 2.6 || peak_arterial >= max_cap * 0.95) {
            1 // arterial
        } else if max_ven >= 0.08 && self.bolus_age_sec >= 4.0 && max_ven >= max_cap * 0.75 {
            3 // venous
        } else if max_cap >= 0.08 {
            2 // capillary
        } else if max_ven >= 0.05 {
            3 // late venous
        } else if peak_arterial > 0.05 {
            1 // arterial washout
        } else {
            0 // idle
        };
    }
}

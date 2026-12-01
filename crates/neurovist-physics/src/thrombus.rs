/// Composition-dependent Standard Linear Solid (SLS) viscoelastic thrombus model,
/// Katz (2020) stentriever radial force integration, Hu & Stiefel (2016) ADAPT suction,
/// and Gunning (2018) stick-slip traction force mechanics.

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClotPhenotype {
    Soft = 0,          // RBC-rich (>40% RBC)
    Mixed = 1,         // Intermediate
    FirmCalcified = 2, // Fibrin-rich / calcified
}

impl ClotPhenotype {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Soft,
            1 => Self::Mixed,
            _ => Self::FirmCalcified,
        }
    }

    /// Returns (E0_pa, tau_relax_s, mu_static, mu_dynamic, g_c_jm2, stretch_frag)
    /// Grounded in Chueh (2011), Gunning (2018), Johnson (2020), Fereidoonnezhad (2021).
    pub fn params(self) -> (f64, f64, f64, f64, f64, f64) {
        match self {
            Self::Soft => (25.0e3, 1.8, 0.21, 0.14, 1.5, 1.38),
            Self::Mixed => (140.0e3, 4.5, 0.28, 0.20, 5.0, 1.65),
            Self::FirmCalcified => (1800.0e3, 16.0, 0.55, 0.40, 22.0, 2.40),
        }
    }
}

/// Diameter-dependent self-expanding Nitinol stentriever radial outward force density f_r(D_v) [N/m].
/// Grounded in Machi (2017) and Katz (2020): higher radial force in narrower M2 than M1.
#[inline]
pub fn stentriever_radial_force_density_nm(vessel_diam_mm: f64) -> f64 {
    const F_NOM_N_PER_MM: f64 = 0.055;
    const D_STENT_MM: f64 = 4.0;
    let oversize_factor = ((D_STENT_MM - vessel_diam_mm) / (0.5 * D_STENT_MM)).clamp(0.20, 1.85);
    (F_NOM_N_PER_MM * oversize_factor) * 1000.0 // N/m
}

/// Exact ADAPT catheter tip suction force [N] & free aspiration flow [mL/min] (Hu & Stiefel 2016).
/// At -28 inHg (94.82 kPa) on SOFIA Plus 6F (ID = 1.778 mm, A_tip = 2.483 mm^2):
/// F_vac_max = 0.2354 N (24.0 gf), Q_free ~= 265-304 mL/min.
#[inline]
pub fn compute_adapt_suction(
    vacuum_inhg: f64,
    gap_mm: f64,
    catheter_id_mm: f64,
) -> (f64, f64, f64) {
    let delta_p_pa = vacuum_inhg.abs().clamp(0.0, 29.5) * 3386.389;
    let r_id_m = 0.5 * catheter_id_mm.clamp(0.5, 2.5) * 1e-3;
    let area_m2 = core::f64::consts::PI * r_id_m * r_id_m;
    let gap = gap_mm.max(0.0);
    let eta_seal = 1.0 / (1.0 + (gap / 0.85).powi(3));
    let force_n = delta_p_pa * area_m2 * eta_seal;

    // Poiseuille free canister flow up 131 cm SOFIA Plus shaft (mu_blood = 3.5 mPa*s)
    let q_free_m3s = (delta_p_pa * core::f64::consts::PI * r_id_m.powi(4))
        / (8.0 * 3.5e-3 * 1.31);
    let q_ml_min = q_free_m3s * 6.0e7 * (1.0 - 0.98 * eta_seal);
    (force_n, eta_seal, q_ml_min)
}

/// Multi-node Standard Linear Solid (SLS) viscoelastic & compressible porous thrombus state.
pub struct ViscoelasticThrombus {
    pub phenotype: ClotPhenotype,
    pub length_m: f64,
    pub axial_stretch: f64,
    pub maxwell_stress_pa: f64,
    pub integration_xi: f64,
    pub wall_traction_n: f64,
    pub fragmentation_hazard: f64,
    // Tier 4 (#15): Radial-axial porous compressible viscoelastic ingestion state
    pub pore_fluid_expelled: f64,
    pub ingestion_frac: f64,
    pub stick_slip_fatigue: f64,
    pub rim_locked: bool,
    pub cyclic_phase: f64,
    last_vac_inhg: f64,
}

impl ViscoelasticThrombus {
    pub fn new(phenotype: ClotPhenotype, length_mm: f64) -> Self {
        Self {
            phenotype,
            length_m: length_mm.clamp(4.0, 30.0) * 1e-3,
            axial_stretch: 1.0,
            maxwell_stress_pa: 0.0,
            integration_xi: 0.0,
            wall_traction_n: 0.0,
            fragmentation_hazard: 0.0,
            pore_fluid_expelled: 0.0,
            ingestion_frac: 0.0,
            stick_slip_fatigue: 0.0,
            rim_locked: false,
            cyclic_phase: 0.0,
            last_vac_inhg: 0.0,
        }
    }

    pub fn reset_porous(&mut self) {
        self.pore_fluid_expelled = 0.0;
        self.ingestion_frac = 0.0;
        self.stick_slip_fatigue = 0.0;
        self.rim_locked = false;
        self.cyclic_phase = 0.0;
        self.last_vac_inhg = 0.0;
    }

    /// Tier 4 (#15): Advances porous compressible viscoelastic clot ingestion into the 6F catheter lumen.
    /// - Static (-28 inHg) ingests soft & mixed clots cleanly, while firm/calcified fibrin clots hit
    ///   frictional rim-lock near `ingestion_frac ~= 0.42` (`rim_locked = true`).
    /// - Cyclic 2.0 Hz RapidPulse/ALGO (-18 <-> -28.6 inHg) drives pore-fluid expulsion + stick-slip
    ///   fatigue debonding at the catheter rim, unlocking rim-locked clots cleanly to `ingestion_frac = 1.0`!
    #[allow(clippy::too_many_arguments)]
    pub fn step_porous_ingestion(
        &mut self,
        aspiration_on: bool,
        aspiration_cyclic: bool,
        vacuum_inhg: f64,
        suction_force_n: f64,
        capture_efficiency: f64,
        tip_to_clot_mm: f64,
        dt: f64,
    ) -> (f64, bool) {
        if !aspiration_on || tip_to_clot_mm > 8.5 {
            self.rim_locked = false;
            self.ingestion_frac *= (-1.8 * dt).exp();
            if self.ingestion_frac < 1e-3 {
                self.ingestion_frac = 0.0;
            }
            self.pore_fluid_expelled *= (-0.9 * dt).exp();
            self.stick_slip_fatigue *= (-0.6 * dt).exp();
            self.last_vac_inhg = vacuum_inhg;
            return (self.ingestion_frac, self.rim_locked);
        }

        if aspiration_cyclic {
            self.cyclic_phase = (self.cyclic_phase + dt * 2.0) % 1.0;
        }
        let dp_rate = (vacuum_inhg - self.last_vac_inhg).abs() / dt.max(1e-3);
        self.last_vac_inhg = vacuum_inhg;

        // Effective hydrodynamic drive combining 3D micro-CFD suction force & aperture capture efficiency
        let force_norm = (suction_force_n / 0.14).clamp(0.0, 1.5);
        let vac_norm = (vacuum_inhg.abs() / 26.0).clamp(0.0, 1.15);
        let drive = (0.62 * force_norm + 0.38 * vac_norm * capture_efficiency.max(0.25)).clamp(0.0, 1.4);

        if drive < 0.15 {
            self.rim_locked = false;
            return (self.ingestion_frac, self.rim_locked);
        }

        // Cyclic 2 Hz RapidPulse excitation: pressure cycling expels interstitial fluid & fatigues rim bond
        let cyclic_pulse_boost = if aspiration_cyclic {
            let dp_factor = (dp_rate / 18.0).clamp(0.45, 1.35);
            self.stick_slip_fatigue = (self.stick_slip_fatigue + dt * 0.56 * drive * dp_factor).clamp(0.0, 1.0);
            1.0 + 0.55 * self.stick_slip_fatigue
        } else {
            self.stick_slip_fatigue = (self.stick_slip_fatigue - dt * 0.25).max(0.0);
            1.0
        };

        match self.phenotype {
            ClotPhenotype::Soft => {
                self.rim_locked = false;
                self.pore_fluid_expelled = (self.pore_fluid_expelled + dt * 0.72 * drive).clamp(0.0, 1.0);
                let rate = 0.64 * drive * cyclic_pulse_boost;
                self.ingestion_frac = (self.ingestion_frac + dt * rate).clamp(0.0, 1.0);
            }
            ClotPhenotype::Mixed => {
                self.rim_locked = false;
                self.pore_fluid_expelled =
                    (self.pore_fluid_expelled + dt * 0.48 * drive * cyclic_pulse_boost).clamp(0.0, 1.0);
                let rate = 0.48 * drive * cyclic_pulse_boost;
                self.ingestion_frac = (self.ingestion_frac + dt * rate).clamp(0.0, 1.0);
            }
            ClotPhenotype::FirmCalcified => {
                if !aspiration_cyclic {
                    // Dense fibrin-rich thrombus hits frictional rim-lock at ~0.42 under steady static vacuum
                    let static_cap = (0.40 + 0.05 * capture_efficiency).clamp(0.38, 0.46);
                    self.pore_fluid_expelled =
                        (self.pore_fluid_expelled + dt * 0.22 * drive).clamp(0.0, 0.42);
                    if self.ingestion_frac < static_cap {
                        self.ingestion_frac = (self.ingestion_frac + dt * 0.34 * drive).min(static_cap);
                    }
                    self.rim_locked = self.ingestion_frac >= 0.36;
                } else {
                    // Cyclic 2 Hz RapidPulse viscoelastic creep + pore-fluid expulsion unlocks rim-lock!
                    self.pore_fluid_expelled =
                        (self.pore_fluid_expelled + dt * 0.58 * drive).clamp(0.0, 1.0);
                    let debond_gain = 0.42 + 0.78 * self.stick_slip_fatigue;
                    let rate = 0.48 * drive * debond_gain;
                    self.ingestion_frac = (self.ingestion_frac + dt * rate).clamp(0.0, 1.0);
                    if self.stick_slip_fatigue > 0.22 || self.ingestion_frac > 0.52 {
                        self.rim_locked = false;
                    }
                }
            }
        }

        (self.ingestion_frac, self.rim_locked)
    }

    /// Computes endothelial static friction wall traction force [N] and evolves SLS stretch.
    /// `stent_radial_boost` defaults to `1.0` and rises to `1.35` when Active Push-and-Fluff is engaged.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        vessel_diam_mm: f64,
        stent_deployed: f64,
        stent_radial_boost: f64,
        retrieving: bool,
        pull_speed_mm_s: f64,
        local_flow_vel_ms: f64,
        bgc_inflated: bool,
        aspiration_on: bool,
        dt: f64,
    ) -> f64 {
        let (e0, tau_c, mu_s, mu_d, _g_c, stretch_frag) = self.phenotype.params();
        let radial_boost = stent_radial_boost.clamp(1.0, 1.6);
        let f_r = if stent_deployed > 0.3 {
            stentriever_radial_force_density_nm(vessel_diam_mm) * stent_deployed * radial_boost
        } else {
            0.0
        };

        // Endothelial contact normal load + stentriever outward hoop load (Machi 2017, Gunning 2018)
        let d_m = vessel_diam_mm.clamp(1.0, 5.0) * 1e-3;
        let radial_preload_nm = 2500.0 * core::f64::consts::PI * d_m; // ~2.5 kPa clot interference fit
        let f_wall_static = mu_s * (radial_preload_nm + f_r) * self.length_m;
        let f_wall_kinetic = mu_d * (radial_preload_nm + f_r) * self.length_m;

        if retrieving && pull_speed_mm_s > 0.2 {
            // Stick-slip + curved M1/M2 Capstan drag (Machi 2017: 0.9-1.8 N during tortuous M1 retrieval;
            // Gunning 2018: fibrin-rich / calcified clots exhibit higher endothelial traction vs soft RBC clots)
            let speed_scale = (pull_speed_mm_s / 8.5).clamp(0.45, 2.5);
            let bend_capstan_n = match self.phenotype {
                ClotPhenotype::Soft => 0.30,
                ClotPhenotype::Mixed => 0.48,
                ClotPhenotype::FirmCalcified => 0.56,
            };
            let base_fric = (0.45 * f_wall_static + 0.55 * f_wall_kinetic) * 1.85 + bend_capstan_n;
            // Rate-dependent viscoelastic shear surge above controlled pull (>10 mm/s) -> crosses 4.6 mm perforator alert!
            let fast_surge = (speed_scale - 1.10).max(0.0).powi(2) * 0.75;
            let target_traction = base_fric * (0.64 + 0.42 * speed_scale + fast_surge);
            let clamped_traction = target_traction.clamp(0.65, 3.8);
            self.wall_traction_n += (clamped_traction - self.wall_traction_n) * (dt * 16.0).clamp(0.0, 1.0);

            // Evolve SLS axial elongation eps = (lambda - 1) under traction stress
            let area_m2 = core::f64::consts::PI * (0.5 * d_m).powi(2);
            let applied_stress = self.wall_traction_n / area_m2.max(1e-7);
            let target_eps = (applied_stress / (e0 * 1.4)).clamp(0.0, stretch_frag - 0.85);
            let cur_eps = self.axial_stretch - 1.0;
            let next_eps = cur_eps + (target_eps - cur_eps) * (dt / tau_c.min(3.0)).clamp(0.0, 1.0);
            self.axial_stretch = 1.0 + next_eps;
            self.maxwell_stress_pa = applied_stress;

            // BGC flow reversal embolic protection factor (Chueh 2013: 82% reduction when u < -0.10 m/s)
            let psi_flow = if bgc_inflated && aspiration_on && local_flow_vel_ms < -0.05 {
                0.18
            } else if bgc_inflated {
                0.42
            } else {
                1.0 + 1.4 * (local_flow_vel_ms.max(0.0) / 0.50)
            };
            let stretch_ratio = self.axial_stretch / stretch_frag;
            self.fragmentation_hazard =
                ((stretch_ratio - 0.65).max(0.0).powi(2) * speed_scale * psi_flow).clamp(0.0, 5.0);
        } else {
            // Rapid viscoelastic relaxation on release -> triggers clean vessel snap-back!
            self.wall_traction_n *= (-22.0 * dt).exp();
            if self.wall_traction_n < 1e-3 {
                self.wall_traction_n = 0.0;
            }
            self.axial_stretch = 1.0 + (self.axial_stretch - 1.0) * (-3.5 * dt).exp();
            self.maxwell_stress_pa *= (-4.0 * dt).exp();
            self.fragmentation_hazard = 0.0;
        }

        self.wall_traction_n
    }
}

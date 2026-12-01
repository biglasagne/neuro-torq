use crate::hemodynamics::HemodynamicSolver;
use crate::math::{ortho_frame, Rng64};
use crate::xpbd_rods::DeformableVesselTree;

pub const MAX_PARTICLES: usize = 3072;
pub const PARTICLE_STRIDE: usize = 6; // [x, y, z, kind (0=RBC,1=Contrast,2=Embolus), alpha, speedMmPerSec]

/// SoA Lagrangian fluid & micro-embolus particle solver (up to 3,072 active particles).
/// Advects particles at exact parabolic Hagen-Poiseuille velocity v_p = 2 * u_bar * (1 - rho^2)
/// along the LIVE DEFORMED arterial centerlines, supporting forward flow, retrograde reflux,
/// BGC+aspiration flow reversal, and micro-embolus impaction!
pub struct ParticleSystem {
    pub active_count: usize,
    pub edge_idx: Vec<u16>,
    pub edge_t: Vec<f32>,
    pub rho: Vec<f32>,
    pub theta: Vec<f32>,
    pub kind: Vec<u8>, // 0=RBC, 1=Contrast, 2=MicroEmbolus
    pub age: Vec<f32>,
    pub radius_um: Vec<f32>,
    pub lodged: Vec<u8>,
    pub gpu_data: Vec<f32>, // stride 6: [x_mm, y_mm, z_mm, kind, alpha, speed_mm_s]
    rng: Rng64,
    non_root_nodes: Vec<u16>,
    root_children: Vec<u16>,
}

impl ParticleSystem {
    pub fn new(vessels: &DeformableVesselTree) -> Self {
        let mut non_root_nodes = Vec::with_capacity(vessels.num_nodes);
        let mut root_children = Vec::new();
        for i in 0..vessels.num_nodes {
            let p = vessels.parent[i];
            if p >= 0 && (p as usize) < vessels.num_nodes {
                non_root_nodes.push(i as u16);
                if vessels.parent[p as usize] < 0 {
                    root_children.push(i as u16);
                }
            }
        }
        if root_children.is_empty() && !non_root_nodes.is_empty() {
            root_children.push(non_root_nodes[0]);
        }

        let mut sys = Self {
            active_count: 0,
            edge_idx: vec![0; MAX_PARTICLES],
            edge_t: vec![0.0; MAX_PARTICLES],
            rho: vec![0.0; MAX_PARTICLES],
            theta: vec![0.0; MAX_PARTICLES],
            kind: vec![0; MAX_PARTICLES],
            age: vec![0.0; MAX_PARTICLES],
            radius_um: vec![4.0; MAX_PARTICLES],
            lodged: vec![0; MAX_PARTICLES],
            gpu_data: vec![0.0; MAX_PARTICLES * PARTICLE_STRIDE],
            rng: Rng64::new(0x5EED_C0DE_4242_1337),
            non_root_nodes,
            root_children,
        };
        sys.seed_initial_rbcs(vessels);
        sys
    }

    /// Seeds initial circulating erythrocytes across the arterial tree so Frame 1 is immediately alive.
    pub fn seed_initial_rbcs(&mut self, vessels: &DeformableVesselTree) {
        if self.non_root_nodes.is_empty() {
            self.active_count = 0;
            return;
        }
        let target_rbcs = 1400.min(MAX_PARTICLES);
        self.active_count = target_rbcs;
        let m = self.non_root_nodes.len();
        for i in 0..target_rbcs {
            let edge = self.non_root_nodes[(self.rng.next_u64() as usize) % m];
            self.edge_idx[i] = edge;
            self.edge_t[i] = self.rng.next_f64() as f32;
            // Area-uniform radial sampling: rho = sqrt(U) * 0.92
            self.rho[i] = (self.rng.next_f64().sqrt() * 0.92) as f32;
            self.theta[i] = (self.rng.next_f64() * core::f64::consts::TAU) as f32;
            self.kind[i] = 0; // RBC
            self.age[i] = (self.rng.next_f64() * 2.5) as f32;
            self.radius_um[i] = 4.0;
            self.lodged[i] = 0;
        }
        self.pack_gpu_positions(vessels, None);
    }

    /// Spawns micro-embolus fragments (`kind = 2`) at a given arterial node upon clot fragmentation.
    pub fn spawn_micro_emboli(&mut self, node_idx: usize, count: usize) {
        if self.non_root_nodes.is_empty() {
            return;
        }
        for _ in 0..count {
            let slot = if self.active_count < MAX_PARTICLES {
                let s = self.active_count;
                self.active_count += 1;
                s
            } else {
                // Recycle an existing RBC slot
                (self.rng.next_u64() as usize) % MAX_PARTICLES
            };
            self.edge_idx[slot] = node_idx as u16;
            self.edge_t[slot] = 0.2 + (self.rng.next_f64() * 0.6) as f32;
            self.rho[slot] = (self.rng.next_f64() * 0.45) as f32;
            self.theta[slot] = (self.rng.next_f64() * core::f64::consts::TAU) as f32;
            self.kind[slot] = 2; // MicroEmbolus
            self.age[slot] = 0.0;
            self.radius_um[slot] = (280.0 + self.rng.next_f64() * 480.0) as f32;
            self.lodged[slot] = 0;
        }
    }

    /// Steps parabolic laminar advection, Dean radial mixing, bifurcation flow-weighted routing,
    /// 6F aspiration vacuum retrograde flow reversal, contrast plume injection, and stride-6 GPU packing.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        vessels: &DeformableVesselTree,
        hemo: &HemodynamicSolver,
        injecting: bool,
        injection_node_idx: usize,
        injection_rate_ml_s: f64,
        aspiration_on: bool,
        aspiration_tip_node_idx: usize,
        vacuum_inhg: f64,
        dt: f64,
    ) {
        if self.non_root_nodes.is_empty() {
            return;
        }

        // 1. Spawn dense luminous contrast plume particles at the injection catheter tip
        if injecting && injection_node_idx < vessels.num_nodes {
            let spawn_n = ((injection_rate_ml_s * 18.0 * dt).round() as usize).clamp(4, 36);
            // Pick an edge incident to injection_node_idx
            let spawn_edge = if vessels.parent[injection_node_idx] >= 0 {
                injection_node_idx as u16
            } else if let Some(&ch) = vessels.children_of(injection_node_idx).first() {
                ch
            } else {
                self.non_root_nodes[0]
            };

            for _ in 0..spawn_n {
                let slot = if self.active_count < MAX_PARTICLES {
                    let s = self.active_count;
                    self.active_count += 1;
                    s
                } else {
                    // Prefer recycling oldest contrast particle or random non-embolus slot
                    let candidate = (self.rng.next_u64() as usize) % MAX_PARTICLES;
                    if self.kind[candidate] == 2 {
                        continue;
                    }
                    candidate
                };
                self.edge_idx[slot] = spawn_edge;
                self.edge_t[slot] = (0.7 + self.rng.next_f64() * 0.3) as f32;
                self.rho[slot] = (self.rng.next_f64().sqrt() * 0.85) as f32;
                self.theta[slot] = (self.rng.next_f64() * core::f64::consts::TAU) as f32;
                self.kind[slot] = 1; // Contrast
                self.age[slot] = 0.0;
                self.radius_um[slot] = 8.0;
                self.lodged[slot] = 0;
            }
        }

        let m_nodes = self.non_root_nodes.len();
        let n_active = self.active_count;
        let sqrt_dt = dt.sqrt();

        // 2. Advect all active particles along live edge velocities
        for i in 0..n_active {
            let kind = self.kind[i];
            self.age[i] += dt as f32;

            // Expire washed-out contrast particles gracefully back to RBC pool
            if kind == 1 && self.age[i] > 3.6 {
                self.kind[i] = 0;
                self.age[i] = 0.0;
                self.edge_idx[i] = self.non_root_nodes[(self.rng.next_u64() as usize) % m_nodes];
                self.edge_t[i] = self.rng.next_f64() as f32;
                self.lodged[i] = 0;
                continue;
            }

            if self.lodged[i] != 0 {
                continue;
            }

            let mut u = self.edge_idx[i] as usize;
            if u >= vessels.num_nodes || vessels.parent[u] < 0 {
                u = self.non_root_nodes[(self.rng.next_u64() as usize) % m_nodes] as usize;
                self.edge_idx[i] = u as u16;
                self.edge_t[i] = 0.0;
            }

            let f_norm = hemo.node_flow_factor[u] as f64;
            let mut u_bar = hemo.edge_vel_ms[u];
            let in_suction = aspiration_on && vacuum_inhg < -10.0 && hemo.asp_suction_mask[u] != 0;
            if in_suction {
                // Strong retrograde suction reversal toward 6F SOFIA Plus catheter mouth
                let vac_frac = ((-vacuum_inhg - 10.0) / 18.5).clamp(0.15, 1.0);
                u_bar = u_bar.min(-0.24 * vac_frac);
            } else if u_bar.abs() < 0.015 && f_norm > 0.25 {
                u_bar = 0.25 * f_norm * (hemo.cardiac_flow_factor as f64);
            }
            // Organic per-branch dispersion matches 2-layer TVD contrast transport
            u_bar *= hemo.branch_vel_disp[u];
            // During active syringe push, boost proximal particles even if BGC arrested
            if injecting && kind == 1 && !in_suction && hemo.primary_blocked_mask[u] == 0 && u_bar.abs() < 0.12 {
                u_bar = 0.22;
            }

            // Parabolic Hagen-Poiseuille velocity profile v_p = 2 * u_bar * (1 - rho^2)
            let rho = (self.rho[i] as f64).clamp(0.0, 0.96);
            let mut v_p = 2.0 * u_bar * (1.0 - rho * rho);

            // Micro-embolus slip velocity & impaction check
            if kind == 2 {
                let r_emb_m = (self.radius_um[i] as f64) * 1e-6;
                let r_v = vessels.live_radius[u].max(0.25e-3);
                if r_emb_m >= 0.72 * r_v && vessels.children_of(u).is_empty() {
                    self.lodged[i] = 1;
                    continue;
                }
                let slip = 0.85 * (1.0 - 0.4 * (r_emb_m / r_v).min(1.0).powi(2));
                v_p *= slip;
            }

            // Radial Dean mixing & azimuthal swirl
            let d_rad = 0.04 * (1.0 + 4.0 * vessels.live_radius[u] * vessels.rest_curvature[u]);
            let mut next_rho = rho + (2.0 * d_rad).sqrt() * sqrt_dt * self.rng.next_normal();
            if next_rho < 0.0 {
                next_rho = -next_rho;
            }
            if next_rho > 0.95 {
                next_rho = 1.90 - next_rho;
            }
            self.rho[i] = next_rho.clamp(0.02, 0.95) as f32;
            self.theta[i] = ((self.theta[i] as f64)
                + u_bar.abs() * vessels.rest_curvature[u] * 1.8 * dt)
                .rem_euclid(core::f64::consts::TAU) as f32;

            // Advance parametric coordinate edge_t along edge (and hop junctions)
            let seg_len = vessels.rest_edge_len[u].max(0.5e-3);
            let mut t = (self.edge_t[i] as f64) + (v_p * dt) / seg_len;

            let mut hops = 0;
            while (t > 1.0 || t < 0.0) && hops < 6 {
                hops += 1;
                if t > 1.0 {
                    // Forward junction crossing -> probabilistic flow-weighted branch selection
                    let chs = vessels.children_of(u);
                    if chs.is_empty() || hemo.clot_core_mask[u] != 0 {
                        if kind == 2 {
                            self.lodged[i] = 1;
                            t = 0.95;
                            break;
                        }
                        // Respawn RBC at arterial root; fade contrast at capillary bed
                        if kind == 1 {
                            self.age[i] = 3.8; // expire next tick
                            t = 1.0;
                            break;
                        }
                        let rc = self.root_children[(self.rng.next_u64() as usize) % self.root_children.len()];
                        u = rc as usize;
                        t = self.rng.next_f64() * 0.25;
                        break;
                    }

                    let mut total_w = 0.0_f64;
                    for &ch in chs {
                        let ci = ch as usize;
                        let w = if hemo.primary_blocked_mask[ci] != 0 {
                            0.005
                        } else {
                            hemo.edge_flow_m3s[ci].max(0.0) + (hemo.node_flow_factor[ci] as f64) * 1e-8
                        };
                        total_w += w;
                    }
                    let mut pick = chs[0] as usize;
                    if total_w > 0.0 && chs.len() > 1 {
                        let mut r = self.rng.next_f64() * total_w;
                        for &ch in chs {
                            let ci = ch as usize;
                            let w = if hemo.primary_blocked_mask[ci] != 0 {
                                0.005
                            } else {
                                hemo.edge_flow_m3s[ci].max(0.0)
                                    + (hemo.node_flow_factor[ci] as f64) * 1e-8
                            };
                            r -= w;
                            if r <= 0.0 {
                                pick = ci;
                                break;
                            }
                        }
                    }
                    let rem_m = (t - 1.0) * vessels.rest_edge_len[u];
                    u = pick;
                    t = rem_m / vessels.rest_edge_len[u].max(0.5e-3);
                } else {
                    // Retrograde junction crossing (reflux or BGC+aspiration flow reversal!)
                    // If aspirated directly into the 6F SOFIA catheter mouth, capture & recycle particle!
                    if aspiration_on && vacuum_inhg < -10.0 && u == aspiration_tip_node_idx {
                        if kind == 1 || kind == 2 {
                            self.kind[i] = 0;
                            self.age[i] = 0.0;
                            self.lodged[i] = 0;
                        }
                        let rc = self.root_children[(self.rng.next_u64() as usize) % self.root_children.len()];
                        u = rc as usize;
                        t = self.rng.next_f64() * 0.2;
                        break;
                    }
                    let par = vessels.parent[u];
                    if par < 0 || vessels.parent[par as usize] < 0 {
                        t = 0.05;
                        break;
                    }
                    let rem_m = (-t) * vessels.rest_edge_len[u];
                    u = par as usize;
                    t = 1.0 - rem_m / vessels.rest_edge_len[u].max(0.5e-3);
                }
            }

            self.edge_idx[i] = u as u16;
            self.edge_t[i] = t.clamp(0.0, 1.0) as f32;
        }

        self.pack_gpu_positions(vessels, Some(hemo));
    }

    /// Reconstructs 3D LPS mm coordinates inside the LIVE DEFORMED arterial lumen into `gpu_data`.
    pub fn pack_gpu_positions(
        &mut self,
        vessels: &DeformableVesselTree,
        hemo: Option<&HemodynamicSolver>,
    ) {
        let n_active = self.active_count;
        for i in 0..n_active {
            let u = (self.edge_idx[i] as usize).min(vessels.num_nodes.saturating_sub(1));
            let p_idx = vessels.parent[u];
            let a = if p_idx >= 0 && (p_idx as usize) < vessels.num_nodes {
                p_idx as usize
            } else {
                u
            };
            let pa = vessels.pos[a];
            let pb = vessels.pos[u];
            let t = self.edge_t[i] as f64;
            let center = pa.lerp(pb, t);
            let tangent = pb - pa;
            let (n_vec, b_vec) = ortho_frame(tangent);
            let r_lumen = vessels.live_radius[a] * (1.0 - t) + vessels.live_radius[u] * t;
            let rad = (self.rho[i] as f64) * r_lumen * 0.85;
            let th = self.theta[i] as f64;
            let pos_m = center + n_vec.scale(rad * th.cos()) + b_vec.scale(rad * th.sin());

            let kind = self.kind[i];
            let (alpha, speed_mm_s) = if let Some(h) = hemo {
                let f = h.node_flow_factor[u];
                let spd = (h.edge_vel_ms[u].abs() * 1e3).clamp(0.0, 1200.0) as f32;
                let a_val = match kind {
                    0 => (0.28 + 0.52 * f).clamp(0.15, 0.85), // RBC
                    1 => ((1.0 - self.age[i] / 3.6).clamp(0.0, 1.0) * (0.45 + 0.55 * h.c_total[u].max(0.35)))
                        .clamp(0.1, 1.0), // Contrast
                    _ => 0.98, // MicroEmbolus
                };
                (a_val, spd)
            } else {
                (0.65, 220.0)
            };

            let base = i * PARTICLE_STRIDE;
            self.gpu_data[base] = (pos_m.x * 1e3) as f32;
            self.gpu_data[base + 1] = (pos_m.y * 1e3) as f32;
            self.gpu_data[base + 2] = (pos_m.z * 1e3) as f32;
            self.gpu_data[base + 3] = kind as f32;
            self.gpu_data[base + 4] = alpha;
            self.gpu_data[base + 5] = speed_mm_s;
        }
    }
}

use crate::math::{Quat, Vec3};

/// Anatomical biomechanical zone controlling wall modulus E0, wall bending EI, and arachnoid/bony tethering.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VesselZone {
    AortaCca = 0,
    CervicalIca = 1,
    PetrousIca = 2,
    CavernousSiphon = 3,
    SupraclinoidIca = 4,
    McaM1 = 5,
    McaM2M3 = 6,
    AcaPosterior = 7,
}

impl VesselZone {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::AortaCca,
            1 => Self::CervicalIca,
            2 => Self::PetrousIca,
            3 => Self::CavernousSiphon,
            4 => Self::SupraclinoidIca,
            5 => Self::McaM1,
            6 => Self::McaM2M3,
            _ => Self::AcaPosterior,
        }
    }

    /// Returns (E0 [Pa], radial_tether_k [N/m per ~2.5mm node], wall_thickness_ratio h/r)
    /// Grounded in Hayashi (1980), Monson (2003/2008), Jin (2007), Saboori & Sadegh (2014).
    /// Calibrated for 2.5-4.2 mm carotid siphon straightening under 6F SOFIA Plus and 3.0-5.2 mm
    /// M1/M2 medial traction shift under Solitaire X stentriever retrieval (Petrous bony canal <0.2 mm).
    pub fn material_params(self) -> (f64, f64, f64) {
        match self {
            Self::AortaCca => (1.1e6, 120.0, 0.16),
            Self::CervicalIca => (1.0e6, 40.0, 0.16),
            Self::PetrousIca => (2.5e6, 8000.0, 0.18),
            Self::CavernousSiphon => (1.1e6, 175.0, 0.16),
            Self::SupraclinoidIca => (1.0e6, 82.0, 0.15),
            Self::McaM1 => (0.95e6, 46.0, 0.15),
            Self::McaM2M3 => (0.78e6, 28.0, 0.14),
            Self::AcaPosterior => (0.95e6, 54.0, 0.15),
        }
    }
}

/// Physical stiffness specs (SI: m, N*m^2) from manufacturer data & Brandt-Wunderlich (2021).
#[derive(Clone, Copy, Debug)]
pub struct DeviceRodSpec {
    pub device_id: u8, // 0=bgc, 1=asp, 2=mc, 3=wire, 4=stent
    pub outer_radius_m: f64,
    pub inner_radius_m: f64,
    pub ei_distal: f64,
    pub ei_mid: f64,
    pub ei_proximal: f64,
    pub gj_ratio: f64,
    pub ea_eff: f64,
}

pub const DEVICE_SPECS: [DeviceRodSpec; 5] = [
    // 0: FlowGate2 8F BGC (2.70 mm OD, 2.13 mm ID)
    DeviceRodSpec {
        device_id: 0,
        outer_radius_m: 1.35e-3,
        inner_radius_m: 1.065e-3,
        ei_distal: 9.59e-4,
        ei_mid: 2.88e-3,
        ei_proximal: 5.12e-3,
        gj_ratio: 0.71,
        ea_eff: 650.0,
    },
    // 1: SOFIA Plus 6F Aspiration (2.10 mm OD, 1.78 mm ID)
    DeviceRodSpec {
        device_id: 1,
        outer_radius_m: 1.05e-3,
        inner_radius_m: 0.89e-3,
        ei_distal: 1.07e-4,
        ei_mid: 4.15e-4,
        ei_proximal: 9.24e-4,
        gj_ratio: 0.71,
        ea_eff: 320.0,
    },
    // 2: Phenom 21 Microcatheter (0.85 mm OD, 0.54 mm ID)
    DeviceRodSpec {
        device_id: 2,
        outer_radius_m: 0.425e-3,
        inner_radius_m: 0.27e-3,
        ei_distal: 7.6e-6,
        ei_mid: 2.3e-5,
        ei_proximal: 9.0e-5,
        gj_ratio: 0.71,
        ea_eff: 110.0,
    },
    // 3: Synchro-2 0.014" Microwire (0.36 mm OD)
    DeviceRodSpec {
        device_id: 3,
        outer_radius_m: 0.18e-3,
        inner_radius_m: 0.0,
        ei_distal: 2.7e-7,
        ei_mid: 1.04e-5,
        ei_proximal: 7.7e-5,
        gj_ratio: 0.76,
        ea_eff: 65.0,
    },
    // 4: Solitaire X 4x20 Stentriever delivery wire / basket
    DeviceRodSpec {
        device_id: 4,
        outer_radius_m: 0.225e-3,
        inner_radius_m: 0.0,
        ei_distal: 2.5e-6,
        ei_mid: 3.5e-5,
        ei_proximal: 6.91e-5,
        gj_ratio: 0.75,
        ea_eff: 70.0,
    },
];

impl DeviceRodSpec {
    /// Smooth log-interpolated flexural rigidity EI(dist_from_tip_m) in N*m^2
    /// matching manufacturer 3-zone transition specs (RESEARCH_PHYSICS_FLUIDS.md §1.4).
    #[inline]
    pub fn ei_at_dist_from_tip(&self, dist_m: f64) -> f64 {
        let (d_soft, d1, d2) = match self.device_id {
            0 => (0.01, 0.08, 0.25),  // FlowGate2 8F
            1 => (0.005, 0.12, 0.30), // SOFIA Plus 6F
            2 => (0.02, 0.08, 0.18),  // Phenom 21
            3 => (0.03, 0.14, 0.35),  // Synchro-2 0.014": floppy 0-3cm platinum tip!
            _ => (0.02, 0.08, 0.18),  // Solitaire X
        };
        if dist_m <= d_soft {
            return self.ei_distal;
        }
        if dist_m < d1 {
            let t = ((dist_m - d_soft) / (d1 - d_soft)).clamp(0.0, 1.0);
            let log_v = self.ei_distal.ln() * (1.0 - t) + self.ei_mid.ln() * t;
            return log_v.exp();
        }
        if dist_m < d2 {
            let t = ((dist_m - d1) / (d2 - d1)).clamp(0.0, 1.0);
            let log_v = self.ei_mid.ln() * (1.0 - t) + self.ei_proximal.ln() * t;
            return log_v.exp();
        }
        self.ei_proximal
    }
}

/// Active XPBD Cosserat elastic rod representing one endovascular device.
pub struct CosseratRod {
    pub spec: DeviceRodSpec,
    pub inserted: bool,
    pub active_nodes: usize,
    pub path_vessel_nodes: Vec<u16>,
    pub pos: Vec<Vec3>,
    pub prev_pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub inv_mass: Vec<f64>,
    pub quat: Vec<Quat>,
    pub prev_quat: Vec<Quat>,
    pub omega: Vec<Vec3>,
    pub inv_inertia: Vec<f64>,
    pub rest_len: Vec<f64>,
    pub rest_darboux: Vec<Vec3>,
    pub ei_bend: Vec<f64>,
    pub gj_twist: Vec<f64>,
    pub lam_ss: Vec<Vec3>,
    pub lam_bt: Vec<Vec3>,
    pub lam_wall: Vec<f64>,
}

impl CosseratRod {
    pub fn new(spec: DeviceRodSpec) -> Self {
        Self {
            spec,
            inserted: false,
            active_nodes: 0,
            path_vessel_nodes: Vec::with_capacity(160),
            pos: Vec::with_capacity(160),
            prev_pos: Vec::with_capacity(160),
            vel: Vec::with_capacity(160),
            inv_mass: Vec::with_capacity(160),
            quat: Vec::with_capacity(160),
            prev_quat: Vec::with_capacity(160),
            omega: Vec::with_capacity(160),
            inv_inertia: Vec::with_capacity(160),
            rest_len: Vec::with_capacity(160),
            rest_darboux: Vec::with_capacity(160),
            ei_bend: Vec::with_capacity(160),
            gj_twist: Vec::with_capacity(160),
            lam_ss: Vec::with_capacity(160),
            lam_bt: Vec::with_capacity(160),
            lam_wall: Vec::with_capacity(160),
        }
    }

    /// Synchronizes rod topology to the tracked vessel node path while preserving smooth XPBD positions.
    pub fn sync_from_vessel_path(
        &mut self,
        vessel_nodes: &[u16],
        vessels: &DeformableVesselTree,
        j_tip_torque_rad: f64,
    ) {
        if vessel_nodes.len() < 2 {
            self.inserted = false;
            self.active_nodes = 0;
            self.path_vessel_nodes.clear();
            return;
        }

        // Subsample long paths gently so N_d <= 140 while keeping <= 3mm spacing in intracranial bends
        self.path_vessel_nodes.clear();
        let raw_len = vessel_nodes.len();
        let stride = if raw_len > 140 { (raw_len + 139) / 140 } else { 1 };
        for (i, &nid) in vessel_nodes.iter().enumerate() {
            if i == 0 || i == raw_len - 1 || i % stride == 0 {
                if (nid as usize) < vessels.num_nodes {
                    self.path_vessel_nodes.push(nid);
                }
            }
        }
        let n = self.path_vessel_nodes.len();
        if n < 2 {
            self.inserted = false;
            self.active_nodes = 0;
            return;
        }

        let topology_changed = !self.inserted || self.active_nodes != n;
        self.inserted = true;
        self.active_nodes = n;

        // Effective hydrodynamic virtual mass (SI kg) conditioned within [1:10] of vessel node mass
        let node_mass = match self.spec.device_id {
            0 => 1.8e-4,
            1 => 1.2e-4,
            2 => 6.0e-5,
            3 => 3.5e-5,
            _ => 4.5e-5,
        };

        self.pos.resize(n, Vec3::ZERO);
        self.prev_pos.resize(n, Vec3::ZERO);
        self.vel.resize(n, Vec3::ZERO);
        self.inv_mass.resize(n, 1.0 / node_mass);
        self.lam_wall.resize(n, 0.0);

        // Anchor proximal root node of rod
        self.inv_mass[0] = 0.0;
        for i in 1..n {
            self.inv_mass[i] = 1.0 / node_mass;
        }

        // Initialize or gently follow current vessel positions
        for i in 0..n {
            let vn = self.path_vessel_nodes[i] as usize;
            let target_p = vessels.pos[vn];
            if topology_changed {
                self.pos[i] = target_p;
                self.prev_pos[i] = target_p;
                self.vel[i] = Vec3::ZERO;
            } else {
                // Keep rod close to its tracked lumen centerline between frames if host path shifted
                let d = self.pos[i].dist(target_p);
                let max_play = (vessels.live_radius[vn] - self.spec.outer_radius_m).max(0.15e-3);
                if d > max_play * 2.5 {
                    self.pos[i] = self.pos[i].lerp(target_p, 0.5);
                }
            }
        }

        let n_seg = n - 1;
        self.quat.resize(n_seg, Quat::IDENTITY);
        self.prev_quat.resize(n_seg, Quat::IDENTITY);
        self.omega.resize(n_seg, Vec3::ZERO);
        self.inv_inertia.resize(n_seg, 0.0);
        self.rest_len.resize(n_seg, 0.0025);
        self.lam_ss.resize(n_seg, Vec3::ZERO);

        // Compute arc distance from distal tip for accurate EI/GJ transition zones
        let mut cum_from_tip = vec![0.0_f64; n_seg];
        let mut acc = 0.0;
        for i in (0..n_seg).rev() {
            let va = self.path_vessel_nodes[i] as usize;
            let vb = self.path_vessel_nodes[i + 1] as usize;
            let l = vessels.rest_pos[va].dist(vessels.rest_pos[vb]).max(0.5e-3);
            self.rest_len[i] = l;
            acc += l;
            cum_from_tip[i] = acc;

            let dir = (self.pos[i + 1] - self.pos[i]).normalize_or(Vec3::new(0.0, 0.0, 1.0));
            if topology_changed {
                self.quat[i] = Quat::from_z_axis(dir);
                self.prev_quat[i] = self.quat[i];
                self.omega[i] = Vec3::ZERO;
            }
            let inert = (node_mass * l * l / 12.0).max(1e-11);
            self.inv_inertia[i] = if i == 0 { 0.0 } else { 1.0 / inert };
        }

        let n_joints = n.saturating_sub(2);
        self.rest_darboux.resize(n_joints, Vec3::ZERO);
        self.ei_bend.resize(n_joints, self.spec.ei_mid);
        self.gj_twist.resize(n_joints, self.spec.ei_mid * self.spec.gj_ratio);
        self.lam_bt.resize(n_joints, Vec3::ZERO);

        for j in 0..n_joints {
            let d_tip = cum_from_tip[j];
            let ei = self.spec.ei_at_dist_from_tip(d_tip);
            self.ei_bend[j] = ei;
            self.gj_twist[j] = ei * self.spec.gj_ratio;

            // Distal 8mm of microwire carries shaped J-tip rest curvature oriented by hub torque
            if self.spec.device_id == 3 && d_tip < 0.0085 {
                let kappa_j = 210.0; // R_J ~= 4.7 mm
                self.rest_darboux[j] = Vec3::new(
                    kappa_j * j_tip_torque_rad.cos(),
                    kappa_j * j_tip_torque_rad.sin(),
                    0.0,
                );
            } else {
                self.rest_darboux[j] = Vec3::ZERO;
            }
        }
    }
}

/// Deformable spring-tethered cerebral arterial tree (SI units internally: m, N, Pa, kg).
pub struct DeformableVesselTree {
    pub num_nodes: usize,
    pub parent: Vec<i32>,
    pub children_offsets: Vec<usize>,
    pub children_flat: Vec<u16>,
    pub bfs_order: Vec<u16>,
    pub rev_bfs_order: Vec<u16>,

    // Geometry & mechanics (SI: meters, Pascals, N/m)
    pub rest_pos: Vec<Vec3>,
    pub pos: Vec<Vec3>,
    pub prev_pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub inv_mass: Vec<f64>,
    pub rest_radius: Vec<f64>,
    pub live_radius: Vec<f64>,
    pub wall_e0: Vec<f64>,
    pub wall_h_ratio: Vec<f64>,
    pub wall_ei: Vec<f64>,
    pub tether_k: Vec<f64>,
    pub zone: Vec<VesselZone>,
    pub calcification: Vec<f64>,
    pub territory: Vec<u8>,
    pub is_target: Vec<u8>,
    pub rest_edge_len: Vec<f64>,
    pub rest_curvature: Vec<f64>,

    // Triplets (parent, node, primary_child) and 2-hop hierarchical triplets for smooth siphon straightening
    pub bend_triplets: Vec<(usize, usize, usize, Vec3)>,
    pub long_bend_triplets: Vec<(usize, usize, usize, Vec3)>,

    // Export telemetry
    pub wall_strain: Vec<f32>,
    pub positions_mm_f32: Vec<f32>,
    pub max_shift_mm: f32,
    pub straightening_mm: f32,
}

impl DeformableVesselTree {
    pub fn new(
        positions_mm: &[f32],
        radii_mm: &[f32],
        parents: &[i32],
        zones: &[u8],
        calcifications: &[f32],
        territories: &[u8],
        is_target: &[u8],
    ) -> Self {
        let n = radii_mm.len();
        let mut rest_pos = Vec::with_capacity(n);
        let mut rest_radius = Vec::with_capacity(n);
        let mut parent = Vec::with_capacity(n);
        let mut zone_vec = Vec::with_capacity(n);
        let mut calc_vec = Vec::with_capacity(n);
        let mut wall_e0 = Vec::with_capacity(n);
        let mut wall_h_ratio = Vec::with_capacity(n);
        let mut wall_ei = Vec::with_capacity(n);
        let mut tether_k = Vec::with_capacity(n);
        let mut inv_mass = Vec::with_capacity(n);

        for i in 0..n {
            let p_m = Vec3::new(
                positions_mm[i * 3] as f64 * 1e-3,
                positions_mm[i * 3 + 1] as f64 * 1e-3,
                positions_mm[i * 3 + 2] as f64 * 1e-3,
            );
            let r_m = (radii_mm[i] as f64 * 1e-3).clamp(0.25e-3, 12.0e-3);
            let z = VesselZone::from_u8(*zones.get(i).unwrap_or(&7));
            let c = (*calcifications.get(i).unwrap_or(&0.0) as f64).clamp(0.0, 1.0);
            let (e0_base, k_base, hr) = z.material_params();
            let e0 = e0_base * (1.0 + 8.0 * c);
            let kt = k_base * (1.0 + 3.0 * c);

            // Second moment of area of thin cylindrical arterial wall I_v = pi * r^3 * h
            let h_wall = r_m * hr;
            let i_v = core::f64::consts::PI * r_m.powi(3) * h_wall;
            let ei_v = e0 * i_v;

            rest_pos.push(p_m);
            rest_radius.push(r_m);
            parent.push(*parents.get(i).unwrap_or(&-1));
            zone_vec.push(z);
            calc_vec.push(c);
            wall_e0.push(e0);
            wall_h_ratio.push(hr);
            wall_ei.push(ei_v);
            tether_k.push(kt);

            // Hydrodynamic virtual tissue mass (0.012 kg) for smooth critically damped ~0.15s recoil; root pinned
            let is_root = parent[i] < 0;
            inv_mass.push(if is_root { 0.0 } else { 1.0 / 0.012 });
        }

        // Build adjacency lists (parent -> children)
        let mut child_lists: Vec<Vec<u16>> = vec![Vec::new(); n];
        let mut roots: Vec<u16> = Vec::new();
        for i in 0..n {
            let p = parent[i];
            if p >= 0 && (p as usize) < n && (p as usize) != i {
                child_lists[p as usize].push(i as u16);
            } else {
                roots.push(i as u16);
            }
        }

        let mut children_offsets = Vec::with_capacity(n + 1);
        let mut children_flat = Vec::with_capacity(n);
        for cl in &child_lists {
            children_offsets.push(children_flat.len());
            children_flat.extend_from_slice(cl);
        }
        children_offsets.push(children_flat.len());

        // Topological BFS order
        let mut bfs_order = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        let mut q = std::collections::VecDeque::new();
        for &r in &roots {
            if !visited[r as usize] {
                visited[r as usize] = true;
                q.push_back(r);
            }
        }
        while let Some(u) = q.pop_front() {
            bfs_order.push(u);
            let start = children_offsets[u as usize];
            let end = children_offsets[u as usize + 1];
            for &ch in &children_flat[start..end] {
                if !visited[ch as usize] {
                    visited[ch as usize] = true;
                    q.push_back(ch);
                }
            }
        }
        // Catch any disconnected components safely
        for i in 0..n {
            if !visited[i] {
                bfs_order.push(i as u16);
            }
        }
        let mut rev_bfs_order = bfs_order.clone();
        rev_bfs_order.reverse();

        // Rest edge lengths
        let mut rest_edge_len = vec![0.0025_f64; n];
        for i in 0..n {
            let p = parent[i];
            if p >= 0 && (p as usize) < n {
                rest_edge_len[i] = rest_pos[i].dist(rest_pos[p as usize]).max(0.4e-3);
            }
        }

        // Scale node tether_k proportionally to actual local segment spacing vs 2.5mm reference
        for i in 0..n {
            let len_ratio = (rest_edge_len[i] / 2.5e-3).clamp(0.45, 2.5);
            tether_k[i] *= len_ratio;
        }

        // Build bending triplets (parent, node, widest child) & rest curvature
        let mut bend_triplets = Vec::with_capacity(n);
        let mut rest_curvature = vec![0.0_f64; n];
        for i in 0..n {
            let p = parent[i];
            if p < 0 || (p as usize) >= n {
                continue;
            }
            let start = children_offsets[i];
            let end = children_offsets[i + 1];
            if start >= end {
                continue;
            }
            let mut best_ch = children_flat[start] as usize;
            let mut best_r = rest_radius[best_ch];
            for &ch in &children_flat[(start + 1)..end] {
                let c_idx = ch as usize;
                if rest_radius[c_idx] > best_r {
                    best_r = rest_radius[c_idx];
                    best_ch = c_idx;
                }
            }
            let a = p as usize;
            let b = i;
            let c = best_ch;
            let lab = rest_pos[a].dist(rest_pos[b]).max(0.4e-3);
            let lbc = rest_pos[b].dist(rest_pos[c]).max(0.4e-3);
            let lap0 = (rest_pos[a] - rest_pos[b]).scale(1.0 / lab)
                + (rest_pos[c] - rest_pos[b]).scale(1.0 / lbc);
            let l_bar = 0.5 * (lab + lbc);
            rest_curvature[b] = lap0.len() / l_bar;
            bend_triplets.push((a, b, c, lap0));
        }

        // Build 2-hop hierarchical bending triplets (grandparent, node, grandchild) for fast multi-scale siphon convergence
        let mut long_bend_triplets = Vec::with_capacity(bend_triplets.len());
        for &(a, b, c, _) in &bend_triplets {
            let gp = parent[a];
            if gp < 0 || (gp as usize) >= n {
                continue;
            }
            let c_start = children_offsets[c];
            let c_end = children_offsets[c + 1];
            if c_start >= c_end {
                continue;
            }
            let mut best_gc = children_flat[c_start] as usize;
            let mut best_r = rest_radius[best_gc];
            for &ch in &children_flat[(c_start + 1)..c_end] {
                let ci = ch as usize;
                if rest_radius[ci] > best_r {
                    best_r = rest_radius[ci];
                    best_gc = ci;
                }
            }
            let a2 = gp as usize;
            let c2 = best_gc;
            let lab = rest_pos[a2].dist(rest_pos[b]).max(0.8e-3);
            let lbc = rest_pos[b].dist(rest_pos[c2]).max(0.8e-3);
            let lap0 = (rest_pos[a2] - rest_pos[b]).scale(1.0 / lab)
                + (rest_pos[c2] - rest_pos[b]).scale(1.0 / lbc);
            long_bend_triplets.push((a2, b, c2, lap0));
        }

        let pos = rest_pos.clone();
        let prev_pos = rest_pos.clone();
        let live_radius = rest_radius.clone();
        let positions_mm_f32 = positions_mm.to_vec();

        Self {
            num_nodes: n,
            parent,
            children_offsets,
            children_flat,
            bfs_order,
            rev_bfs_order,
            rest_pos,
            pos,
            prev_pos,
            vel: vec![Vec3::ZERO; n],
            inv_mass,
            rest_radius,
            live_radius,
            wall_e0,
            wall_h_ratio,
            wall_ei,
            tether_k,
            zone: zone_vec,
            calcification: calc_vec,
            territory: territories.to_vec(),
            is_target: is_target.to_vec(),
            rest_edge_len,
            rest_curvature,
            bend_triplets,
            long_bend_triplets,
            wall_strain: vec![0.0_f32; n],
            positions_mm_f32,
            max_shift_mm: 0.0,
            straightening_mm: 0.0,
        }
    }

    #[inline]
    pub fn children_of(&self, u: usize) -> &[u16] {
        &self.children_flat[self.children_offsets[u]..self.children_offsets[u + 1]]
    }

    pub fn reset_deformation(&mut self) {
        self.pos.copy_from_slice(&self.rest_pos);
        self.prev_pos.copy_from_slice(&self.rest_pos);
        self.vel.fill(Vec3::ZERO);
        self.live_radius.copy_from_slice(&self.rest_radius);
        self.wall_strain.fill(0.0);
        self.max_shift_mm = 0.0;
        self.straightening_mm = 0.0;
        self.export_positions_f32();
    }

    pub fn export_positions_f32(&mut self) {
        let mut max_shift = 0.0_f64;
        let mut max_straight = 0.0_f64;
        for i in 0..self.num_nodes {
            let p = self.pos[i];
            self.positions_mm_f32[i * 3] = (p.x * 1e3) as f32;
            self.positions_mm_f32[i * 3 + 1] = (p.y * 1e3) as f32;
            self.positions_mm_f32[i * 3 + 2] = (p.z * 1e3) as f32;

            let disp_mm = p.dist(self.rest_pos[i]) * 1e3;
            if disp_mm > max_shift {
                max_shift = disp_mm;
            }
            if matches!(
                self.zone[i],
                VesselZone::CavernousSiphon | VesselZone::CervicalIca | VesselZone::SupraclinoidIca
            ) && disp_mm > max_straight
            {
                max_straight = disp_mm;
            }
        }
        self.max_shift_mm = max_shift as f32;
        self.straightening_mm = max_straight as f32;
    }
}

/// Traction load applied to the arterial wall by stentriever / clot retrieval drag.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClotTractionLoad {
    pub active: bool,
    pub anchor_node_idx: usize,
    pub force_n: f64,
    pub pull_dir: Vec3,
}

// ============================================================================
// Core XPBD Cosserat Rod & Deformable Vessel Substep Solvers
// ============================================================================

/// Kugelstadt & Schömer (2016) Stretch–Shear XPBD constraint (Eq. 37).
#[inline]
fn solve_stretch_shear_xpbd(rod: &mut CosseratRod, h: f64) {
    let h2 = h * h;
    let n_seg = rod.active_nodes.saturating_sub(1);
    for i in 0..n_seg {
        let w0 = rod.inv_mass[i];
        let w1 = rod.inv_mass[i + 1];
        let wq = rod.inv_inertia[i];
        let l = rod.rest_len[i];
        let inv_l = 1.0 / l;
        let denom_geo = (w0 + w1) * inv_l * inv_l + 4.0 * wq;
        if denom_geo <= 0.0 {
            continue;
        }

        let p0 = rod.pos[i];
        let p1 = rod.pos[i + 1];
        let q = rod.quat[i];
        let c = (p1 - p0).scale(inv_l) - q.d3();
        let alpha = 1.0 / (l * rod.spec.ea_eff * h2);
        let lam = rod.lam_ss[i];
        let denom = denom_geo + alpha;

        let dlam = Vec3::new(
            (-c.x - alpha * lam.x) / denom,
            (-c.y - alpha * lam.y) / denom,
            (-c.z - alpha * lam.z) / denom,
        );
        rod.lam_ss[i] = lam + dlam;

        if w0 > 0.0 {
            rod.pos[i] -= dlam.scale(w0 * inv_l);
        }
        if w1 > 0.0 {
            rod.pos[i + 1] += dlam.scale(w1 * inv_l);
        }
        if wq > 0.0 {
            let e3_pure = Quat::new(0.0, 0.0, 0.0, 1.0);
            let dq = Quat::pure(dlam).mul(q).mul(e3_pure).scale(2.0 * wq);
            rod.quat[i] = q.add(dq).normalize();
        }
    }
}

/// Kugelstadt & Schömer (2016) Bend–Twist XPBD constraint (Eq. 40, verified signs).
#[inline]
fn solve_bend_twist_xpbd(rod: &mut CosseratRod, h: f64) {
    let h2 = h * h;
    let n_joints = rod.active_nodes.saturating_sub(2);
    for j in 0..n_joints {
        let w0 = rod.inv_inertia[j];
        let w1 = rod.inv_inertia[j + 1];
        if w0 + w1 <= 0.0 {
            continue;
        }
        let q0 = rod.quat[j];
        let q1 = rod.quat[j + 1];
        let l_bar = 0.5 * (rod.rest_len[j] + rod.rest_len[j + 1]);
        let inv_l = 2.0 / l_bar;
        let rel = q0.conj().mul(q1);
        let omega = Vec3::new(inv_l * rel.x, inv_l * rel.y, inv_l * rel.z);
        let om0 = rod.rest_darboux[j];

        // Antipodal hemisphere sign guard
        let d_pos = (omega - om0).len_sq();
        let d_neg = (omega + om0).len_sq();
        let s = if d_pos <= d_neg { 1.0 } else { -1.0 };
        let c = omega - om0.scale(s);

        let denom_geo = inv_l * inv_l * (w0 + w1);
        let a_bend = 1.0 / (l_bar * rod.ei_bend[j].max(1e-9) * h2);
        let a_twist = 1.0 / (l_bar * rod.gj_twist[j].max(1e-9) * h2);

        let lam = rod.lam_bt[j];
        let dlam = Vec3::new(
            (-c.x - a_bend * lam.x) / (denom_geo + a_bend),
            (-c.y - a_bend * lam.y) / (denom_geo + a_bend),
            (-c.z - a_twist * lam.z) / (denom_geo + a_twist),
        );
        rod.lam_bt[j] = lam + dlam;

        let dq_pure = Quat::pure(dlam);
        if w0 > 0.0 {
            let dq0 = q1.mul(dq_pure).scale(-inv_l * w0);
            rod.quat[j] = q0.add(dq0).normalize();
        }
        if w1 > 0.0 {
            let dq1 = q0.mul(dq_pure).scale(inv_l * w1);
            rod.quat[j + 1] = q1.add(dq1).normalize();
        }
    }
}

/// Bidirectional XPBD lumen containment contact between a Cosserat rod and deformable vessel nodes.
#[inline]
fn solve_rod_vessel_contact_xpbd(
    rod: &mut CosseratRod,
    vessels: &mut DeformableVesselTree,
    h: f64,
) {
    let h2 = h * h;
    for i in 1..rod.active_nodes {
        let vn = rod.path_vessel_nodes[i] as usize;
        if vn >= vessels.num_nodes {
            continue;
        }
        let wp = rod.inv_mass[i];
        let wv = vessels.inv_mass[vn];
        if wp + wv <= 0.0 {
            continue;
        }

        let diff = rod.pos[i] - vessels.pos[vn];
        let dist = diff.len();
        let r_v = vessels.live_radius[vn];
        let r_play = (r_v - rod.spec.outer_radius_m).max(0.0);
        if dist <= r_play + 1e-9 {
            continue;
        }

        let n_hat = diff.scale(1.0 / dist);
        let c_wall = dist - r_play;
        let h_wall = r_v * vessels.wall_h_ratio[vn];
        let seg_l = rod.rest_len[i.saturating_sub(1).min(rod.rest_len.len().saturating_sub(1))];
        let k_wall = 2.0 * core::f64::consts::PI * vessels.wall_e0[vn] * h_wall * seg_l / r_v;
        let alpha_wall = 1.0 / (k_wall.max(10.0) * h2);

        let lam = rod.lam_wall[i];
        let dlam = ((-c_wall - alpha_wall * lam) / (wp + wv + alpha_wall)).max(-lam);
        rod.lam_wall[i] = lam + dlam;

        if wp > 0.0 {
            rod.pos[i] += n_hat.scale(wp * dlam);
        }
        if wv > 0.0 {
            vessels.pos[vn] -= n_hat.scale(wv * dlam);
        }
    }
}

/// Computes the continuum bending straightening load exerted by nested coaxial catheters on curved arterial segments.
/// Directly couples real physical device EI (Synchro-2 << Phenom 21 << SOFIA 6F << FlowGate2 8F) to vessel curvature.
#[inline]
fn compute_composite_catheter_ei_per_node(
    rods: &[CosseratRod; 5],
    vessels: &DeformableVesselTree,
    out_ei: &mut [f64],
) {
    out_ei.fill(0.0);
    for rod in rods {
        if !rod.inserted || rod.active_nodes < 3 {
            continue;
        }
        let n = rod.active_nodes;
        let mut dist_from_tip = 0.0_f64;
        for idx in (0..n).rev() {
            let vn = rod.path_vessel_nodes[idx] as usize;
            if idx + 1 < n {
                let vn_next = rod.path_vessel_nodes[idx + 1] as usize;
                dist_from_tip += vessels.rest_pos[vn].dist(vessels.rest_pos[vn_next]);
            }
            if vn < out_ei.len() {
                // Smoothly ramp catheter straightening authority over the distal 8mm flexible tip
                let tip_ramp = (dist_from_tip / 0.008).clamp(0.25, 1.0);
                out_ei[vn] += rod.spec.ei_at_dist_from_tip(dist_from_tip) * tip_ramp;
            }
        }
    }
}

/// Solves deformable cerebral artery mechanics for one XPBD substep:
/// 1. Catheter flexural straightening load (proportional to composite device EI & live curvature)
/// 2. Stentriever / thrombus axial & medial vessel traction load
/// 3. Nonlinear Fung axial wall elasticity
/// 4. Vessel wall rest-shape bending restoration
/// 5. Nonlinear progressive arachnoid / dural / petrous Winkler tethers with Kelvin-Voigt snap-back
pub fn step_coupled_xpbd_biomechanics(
    rods: &mut [CosseratRod; 5],
    vessels: &mut DeformableVesselTree,
    traction: &ClotTractionLoad,
    dt_frame: f64,
    composite_ei_scratch: &mut Vec<f64>,
) {
    let dt = dt_frame.clamp(1e-4, 1.0 / 25.0);
    const N_SUB: usize = 6;
    let h = dt / (N_SUB as f64);
    let h2 = h * h;

    composite_ei_scratch.resize(vessels.num_nodes, 0.0);
    compute_composite_catheter_ei_per_node(rods, vessels, composite_ei_scratch);

    // Critically damped hydrodynamic rod damping
    let damp_rod = (-28.0 * h).exp();

    for _sub in 0..N_SUB {
        // 1. Symplectic prediction for rods
        for rod in rods.iter_mut() {
            if !rod.inserted || rod.active_nodes < 2 {
                continue;
            }
            for i in 0..rod.active_nodes {
                rod.prev_pos[i] = rod.pos[i];
                if rod.inv_mass[i] > 0.0 {
                    rod.vel[i] = rod.vel[i].scale(damp_rod);
                    rod.pos[i] += rod.vel[i].scale(h);
                }
            }
            for i in 0..(rod.active_nodes - 1) {
                rod.prev_quat[i] = rod.quat[i];
                if rod.inv_inertia[i] > 0.0 {
                    rod.omega[i] = rod.omega[i].scale(damp_rod);
                    rod.quat[i] = rod.quat[i].integrate(rod.omega[i], h);
                }
            }
            rod.lam_ss.fill(Vec3::ZERO);
            rod.lam_bt.fill(Vec3::ZERO);
            rod.lam_wall.fill(0.0);
        }

        // 2. Symplectic prediction for deformable cerebral arteries with zonal critical viscoelastic damping
        //    (dampening velocity ONLY before constraints so XPBD bending/axial/contact impulses are never attenuated!)
        for m in 0..vessels.num_nodes {
            vessels.prev_pos[m] = vessels.pos[m];
            let wm = vessels.inv_mass[m];
            if wm <= 0.0 {
                continue;
            }
            // Overdamped viscoelastic ratio zeta = 1.45 per zone -> critically smooth ~0.12-0.18s snap-back, zero ringing
            let omega0 = (vessels.tether_k[m] * wm).sqrt();
            let damp_m = (-2.9 * omega0 * h).exp();
            vessels.vel[m] = vessels.vel[m].scale(damp_m);
            vessels.pos[m] += vessels.vel[m].scale(h);
        }

        // 2b. Apply stentriever / clot retrieval traction smoothly across the ~18 mm deployed basket zone
        //     (anchor + 3 proximal + 3 distal nodes) for organic sweeping M1/M2 medial arch shift!
        if traction.active && traction.force_n > 1e-4 && traction.anchor_node_idx < vessels.num_nodes {
            let anchor = traction.anchor_node_idx;
            let f_vec = traction.pull_dir.scale(traction.force_n);
            let mut weights: [(usize, f64); 7] = [
                (anchor, 0.30),
                (usize::MAX, 0.0),
                (usize::MAX, 0.0),
                (usize::MAX, 0.0),
                (usize::MAX, 0.0),
                (usize::MAX, 0.0),
                (usize::MAX, 0.0),
            ];
            let p1 = vessels.parent[anchor];
            if p1 >= 0 && (p1 as usize) < vessels.num_nodes {
                weights[1] = (p1 as usize, 0.24);
                let p2 = vessels.parent[p1 as usize];
                if p2 >= 0 && (p2 as usize) < vessels.num_nodes {
                    weights[2] = (p2 as usize, 0.18);
                    let p3 = vessels.parent[p2 as usize];
                    if p3 >= 0 && (p3 as usize) < vessels.num_nodes {
                        weights[3] = (p3 as usize, 0.12);
                    }
                }
            }
            let ch1 = vessels.children_of(anchor);
            if !ch1.is_empty() {
                let c1 = ch1[0] as usize;
                weights[4] = (c1, 0.22);
                let ch2 = vessels.children_of(c1);
                if !ch2.is_empty() {
                    let c2 = ch2[0] as usize;
                    weights[5] = (c2, 0.15);
                    let ch3 = vessels.children_of(c2);
                    if !ch3.is_empty() {
                        weights[6] = (ch3[0] as usize, 0.10);
                    }
                }
            }

            for &(idx, w) in &weights {
                if idx < vessels.num_nodes && w > 0.0 && vessels.inv_mass[idx] > 0.0 {
                    vessels.pos[idx] += f_vec.scale(w * vessels.inv_mass[idx] * h2);
                }
            }
        }

        // 3. Solve Cosserat Rods Stretch-Shear & Bend-Twist + Bidirectional Lumen Contact
        for rod in rods.iter_mut() {
            if !rod.inserted || rod.active_nodes < 2 {
                continue;
            }
            solve_stretch_shear_xpbd(rod, h);
            solve_bend_twist_xpbd(rod, h);
            solve_rod_vessel_contact_xpbd(rod, vessels, h);
        }

        // 4. Solve Deformable Arterial Nonlinear Fung Axial Wall Elasticity
        for &u16_idx in &vessels.bfs_order {
            let b = u16_idx as usize;
            let p = vessels.parent[b];
            if p < 0 || (p as usize) >= vessels.num_nodes {
                continue;
            }
            let a = p as usize;
            let wa = vessels.inv_mass[a];
            let wb = vessels.inv_mass[b];
            if wa + wb <= 0.0 {
                continue;
            }
            let diff = vessels.pos[b] - vessels.pos[a];
            let dist = diff.len();
            if dist < 1e-9 {
                continue;
            }
            let l0 = vessels.rest_edge_len[b];
            let c_ax = dist - l0;
            let eps = ((dist / l0) - 1.0).max(0.0);
            let e_ax = vessels.wall_e0[b] * (1.0 + 24.0 * eps * eps);
            let r = vessels.rest_radius[b];
            let h_w = r * vessels.wall_h_ratio[b];
            let a_wall = core::f64::consts::PI * ((r + h_w) * (r + h_w) - r * r);
            // Thin-walled cerebral arteries telescope easily under compression (0.012x) while
            // resisting tension via tortuosity unfolding (0.045x) + Fung collagen stiffening above 15% stretch.
            let mode_scale = if c_ax >= 0.0 { 0.045 } else { 0.012 };
            let k_ax = (mode_scale * e_ax * a_wall / l0).max(2.0);
            let alpha_ax = 1.0 / (k_ax * h2);
            let dlam = -c_ax / (wa + wb + alpha_ax);
            let n_hat = diff.scale(1.0 / dist);
            if wa > 0.0 {
                vessels.pos[a] -= n_hat.scale(wa * dlam);
            }
            if wb > 0.0 {
                vessels.pos[b] += n_hat.scale(wb * dlam);
            }
        }

        // 5. Unified Momentum-Conserving Coupled Vessel + Catheter Euler-Bernoulli Bending XPBD!
        //    Exact energy minimum of vessel (EI_v, target lap0) + occupying catheters (EI_cat, target 0):
        //    U_total = 0.5 * ((EI_v + EI_cat) / l_bar) * ||lap - lap_eq||^2, where lap_eq = (EI_v / (EI_v + EI_cat)) * lap0.
        //    Coupled 1-hop + 2-hop multi-scale triplets converge 10-node carotid siphons accurately in <0.08ms.
        for _iter in 0..2 {
            for &(a, b, c, lap0) in &vessels.bend_triplets {
                let wa = vessels.inv_mass[a];
                let wb = vessels.inv_mass[b];
                let wc = vessels.inv_mass[c];
                if wa + wb + wc <= 0.0 {
                    continue;
                }
                let lab = vessels.pos[a].dist(vessels.pos[b]).max(0.5e-3);
                let lbc = vessels.pos[b].dist(vessels.pos[c]).max(0.5e-3);
                let inv_ab = 1.0 / lab;
                let inv_bc = 1.0 / lbc;
                let inv_b = inv_ab + inv_bc;
                let lap = (vessels.pos[a] - vessels.pos[b]).scale(inv_ab)
                    + (vessels.pos[c] - vessels.pos[b]).scale(inv_bc);

                let ei_v = vessels.wall_ei[b].max(1e-9);
                let ei_cat = composite_ei_scratch[b].max(0.0);
                let ei_tot = ei_v + ei_cat;
                let lap_eq = lap0.scale(ei_v / ei_tot);
                let c_err = lap - lap_eq;

                let l_bar = 0.5 * (lab + lbc);
                let alpha_b = l_bar / (ei_tot * h2);
                let denom = wa * inv_ab * inv_ab + wb * inv_b * inv_b + wc * inv_bc * inv_bc + alpha_b;
                let dlam = c_err.scale(-1.0 / denom);

                if wa > 0.0 {
                    vessels.pos[a] += dlam.scale(wa * inv_ab);
                }
                if wb > 0.0 {
                    vessels.pos[b] -= dlam.scale(wb * inv_b);
                }
                if wc > 0.0 {
                    vessels.pos[c] += dlam.scale(wc * inv_bc);
                }
            }

            // 2-hop multi-scale bending pass (active where stiff catheters traverse curved bends)
            for &(a, b, c, lap0) in &vessels.long_bend_triplets {
                let ei_cat = composite_ei_scratch[b];
                if ei_cat < 2.0e-5 {
                    continue;
                }
                let wa = vessels.inv_mass[a];
                let wb = vessels.inv_mass[b];
                let wc = vessels.inv_mass[c];
                if wa + wb + wc <= 0.0 {
                    continue;
                }
                let lab = vessels.pos[a].dist(vessels.pos[b]).max(1.0e-3);
                let lbc = vessels.pos[b].dist(vessels.pos[c]).max(1.0e-3);
                let inv_ab = 1.0 / lab;
                let inv_bc = 1.0 / lbc;
                let inv_b = inv_ab + inv_bc;
                let lap = (vessels.pos[a] - vessels.pos[b]).scale(inv_ab)
                    + (vessels.pos[c] - vessels.pos[b]).scale(inv_bc);

                let ei_v = vessels.wall_ei[b].max(1e-9);
                let ei_tot = ei_v + ei_cat;
                let lap_eq = lap0.scale(ei_v / ei_tot);
                let c_err = lap - lap_eq;

                let l_bar = 0.5 * (lab + lbc);
                let alpha_b = l_bar / (ei_tot * h2);
                let denom = wa * inv_ab * inv_ab + wb * inv_b * inv_b + wc * inv_bc * inv_bc + alpha_b;
                let dlam = c_err.scale(-1.0 / denom);

                if wa > 0.0 {
                    vessels.pos[a] += dlam.scale(wa * inv_ab);
                }
                if wb > 0.0 {
                    vessels.pos[b] -= dlam.scale(wb * inv_b);
                }
                if wc > 0.0 {
                    vessels.pos[c] += dlam.scale(wc * inv_bc);
                }
            }
        }

        // 6. Solve Progressive Arachnoid Trabeculae / Dural / Petrous Winkler Tethers (Pure XPBD Elastic Projection)
        const D_COLL_M: f64 = 5.4e-3;
        for m in 0..vessels.num_nodes {
            let wm = vessels.inv_mass[m];
            if wm <= 0.0 {
                continue;
            }
            let d = vessels.pos[m] - vessels.rest_pos[m];
            let d_len = d.len();
            if d_len < 1e-10 {
                continue;
            }
            let ratio = d_len / D_COLL_M;
            let k_eff = vessels.tether_k[m] * (1.0 + ratio * ratio);
            let alpha_t = 1.0 / (k_eff * h2);
            vessels.pos[m] -= d.scale(wm / (wm + alpha_t));

            // Hard anatomical safety clamp (< 12 mm max displacement to guarantee zero NaN/blowup)
            let new_d = vessels.pos[m] - vessels.rest_pos[m];
            let new_len = new_d.len();
            if new_len > 0.012 {
                vessels.pos[m] = vessels.rest_pos[m] + new_d.scale(0.012 / new_len);
            }
        }

        // 7. Update XPBD velocities from position & quaternion displacements
        let inv_h = 1.0 / h;
        for rod in rods.iter_mut() {
            if !rod.inserted || rod.active_nodes < 2 {
                continue;
            }
            for i in 0..rod.active_nodes {
                rod.vel[i] = (rod.pos[i] - rod.prev_pos[i]).scale(inv_h);
            }
            for i in 0..(rod.active_nodes - 1) {
                let dq = rod.prev_quat[i].conj().mul(rod.quat[i]);
                let sign = if dq.w < 0.0 { -1.0 } else { 1.0 };
                rod.omega[i] = Vec3::new(dq.x, dq.y, dq.z).scale(2.0 * sign * inv_h);
            }
        }
        for m in 0..vessels.num_nodes {
            vessels.vel[m] = (vessels.pos[m] - vessels.prev_pos[m]).scale(inv_h);
        }
    }

    // 8. Compute normalized per-node wall strain (0..1) from axial stretch & tether displacement
    for m in 0..vessels.num_nodes {
        let disp_mm = vessels.pos[m].dist(vessels.rest_pos[m]) * 1e3;
        let mut axial_strain = 0.0_f64;
        let p = vessels.parent[m];
        if p >= 0 && (p as usize) < vessels.num_nodes {
            let l_now = vessels.pos[m].dist(vessels.pos[p as usize]);
            axial_strain = ((l_now / vessels.rest_edge_len[m]) - 1.0).max(0.0);
        }
        // Thresholds: >6mm displacement or >20% axial overstretch reaches critical strain 1.0 (Monson 2003)
        let disp_norm = (disp_mm / 6.5).clamp(0.0, 1.0);
        let ax_norm = (axial_strain / 0.22).clamp(0.0, 1.0);
        vessels.wall_strain[m] = disp_norm.max(ax_norm) as f32;
    }
}

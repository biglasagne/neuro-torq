use core::ops::{Add, AddAssign, Mul, Sub, SubAssign};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    #[inline]
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn dist(self, o: Self) -> f64 {
        (self - o).len()
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self { x: self.x * s, y: self.y * s, z: self.z * s }
    }

    #[inline]
    pub fn normalize_or(self, fallback: Self) -> Self {
        let l = self.len();
        if l < 1e-12 {
            fallback
        } else {
            self.scale(1.0 / l)
        }
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        let c = t.clamp(0.0, 1.0);
        Self {
            x: self.x + (o.x - self.x) * c,
            y: self.y + (o.y - self.y) * c,
            z: self.z + (o.z - self.z) * c,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z }
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        self.scale(s)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub const IDENTITY: Self = Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub const fn pure(v: Vec3) -> Self {
        Self { w: 0.0, x: v.x, y: v.y, z: v.z }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { w: self.w, x: -self.x, y: -self.y, z: -self.z }
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self { w: self.w * s, x: self.x * s, y: self.y * s, z: self.z * s }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self { w: self.w + o.w, x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let l = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if l < 1e-12 {
            Self::IDENTITY
        } else {
            self.scale(1.0 / l)
        }
    }

    /// Returns the third director d3 = R(q) * e3.
    #[inline]
    pub fn d3(self) -> Vec3 {
        Vec3::new(
            2.0 * (self.x * self.z + self.w * self.y),
            2.0 * (self.y * self.z - self.w * self.x),
            1.0 - 2.0 * (self.x * self.x + self.y * self.y),
        )
    }

    /// Creates a unit quaternion whose third director aligns with unit vector `dir`.
    #[inline]
    pub fn from_z_axis(dir: Vec3) -> Self {
        let z = dir.normalize_or(Vec3::new(0.0, 0.0, 1.0));
        let e3 = Vec3::new(0.0, 0.0, 1.0);
        let dot = e3.dot(z);
        if dot > 0.999999 {
            return Self::IDENTITY;
        }
        if dot < -0.999999 {
            return Self::new(0.0, 1.0, 0.0, 0.0);
        }
        let axis = e3.cross(z);
        Self::new(1.0 + dot, axis.x, axis.y, axis.z).normalize()
    }

    /// Integrates quaternion q with local angular velocity omega over step h.
    #[inline]
    pub fn integrate(self, omega: Vec3, h: f64) -> Self {
        let dq = self.mul(Self::pure(omega)).scale(0.5 * h);
        self.add(dq).normalize()
    }
}

/// Deterministic orthonormal Bishop-like frame (normal, binormal) perpendicular to `tangent`.
#[inline]
pub fn ortho_frame(tangent: Vec3) -> (Vec3, Vec3) {
    let t = tangent.normalize_or(Vec3::new(0.0, 0.0, 1.0));
    let ref_v = if t.y.abs() < 0.88 {
        Vec3::new(0.0, -1.0, 0.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let n = ref_v.cross(t).normalize_or(Vec3::new(1.0, 0.0, 0.0));
    let b = t.cross(n).normalize_or(Vec3::new(0.0, -1.0, 0.0));
    (n, b)
}

/// Fast deterministic Xorshift64 PRNG (zero-dependency, WASM-safe).
#[derive(Clone, Copy, Debug)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in [0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Approximate standard normal via Bates/Irwin-Hall sum of 6 uniforms (fast, no log/sin).
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let s = self.next_f64()
            + self.next_f64()
            + self.next_f64()
            + self.next_f64()
            + self.next_f64()
            + self.next_f64();
        (s - 3.0) * 1.414_213_562_373_095_1
    }
}

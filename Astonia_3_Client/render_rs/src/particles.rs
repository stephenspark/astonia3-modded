//! Lightweight GPU-rendered particle system (ambient dust motes, golden night fireflies,
//! rising embers, and spell-impact spark bursts).

#[derive(Copy, Clone)]
pub struct Particle {
    pub active: bool,
    pub wx: f32,     // world-space isometric pixel X (anchored to the map, not the screen!)
    pub wy: f32,     // world-space isometric pixel Y
    pub vx: f32,     // world px / sec
    pub vy: f32,
    pub size: f32,   // radius in logical px
    pub age: f32,
    pub life: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub alpha: f32,
    pub emissive: f32,
    pub phase: f32,
}

impl Default for Particle {
    fn default() -> Self {
        Self {
            active: false,
            wx: 0.0,
            wy: 0.0,
            vx: 0.0,
            vy: 0.0,
            size: 2.0,
            age: 0.0,
            life: 1.0,
            r: 1.0,
            g: 1.0,
            b: 1.0,
            alpha: 0.0,
            emissive: 0.0,
            phase: 0.0,
        }
    }
}

pub struct ParticleSystem {
    pub particles: Vec<Particle>,
    rng: u64,
    ambient_accum: f32,
}

impl ParticleSystem {
    pub fn new(capacity: usize) -> Self {
        Self {
            particles: vec![Particle::default(); capacity],
            rng: 0xA570_41A3_1337_CAFE,
            ambient_accum: 0.0,
        }
    }

    #[inline]
    fn rand_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / 16_777_216.0
    }

    fn alloc_slot(&mut self) -> Option<&mut Particle> {
        for p in &mut self.particles {
            if !p.active {
                return Some(p);
            }
        }
        None
    }

    pub fn spawn_burst(
        &mut self,
        wx: f32,
        wy: f32,
        r: f32,
        g: f32,
        b: f32,
        count: usize,
        speed: f32,
    ) {
        for _ in 0..count {
            let ang = self.rand_f32() * std::f32::consts::TAU;
            let spd = speed * (0.35 + self.rand_f32() * 0.85);
            let life = 0.35 + self.rand_f32() * 0.55;
            let size = 1.6 + self.rand_f32() * 2.4;
            let phase = self.rand_f32() * std::f32::consts::TAU;
            if let Some(p) = self.alloc_slot() {
                *p = Particle {
                    active: true,
                    wx,
                    wy,
                    vx: ang.cos() * spd,
                    vy: ang.sin() * spd - 14.0,
                    size,
                    age: 0.0,
                    life,
                    r,
                    g,
                    b,
                    alpha: 0.92,
                    emissive: 1.4,
                    phase,
                };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        dt: f32,
        cam_wx: f32,
        cam_wy: f32,
        log_w: f32,
        log_h: f32,
        is_indoor: bool,
        is_night: bool,
        enabled: bool,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        let cull_rx = log_w * 0.85;
        let cull_ry = log_h * 0.85;

        // Advance active world-anchored particles and cull any that scrolled far out of view
        for p in &mut self.particles {
            if !p.active {
                continue;
            }
            p.age += dt;
            if p.age >= p.life
                || (p.wx - cam_wx).abs() > cull_rx
                || (p.wy - cam_wy).abs() > cull_ry
            {
                p.active = false;
                continue;
            }
            p.wx += p.vx * dt;
            p.wy += p.vy * dt;
            // Gentle organic drift in world space
            p.vx += (p.age * 2.2 + p.phase).sin() * 3.5 * dt;
            p.vy += (p.age * 1.7 + p.phase).cos() * 2.0 * dt;
        }

        if !enabled {
            return;
        }

        // Spawn gentle ambient atmosphere particles anchored around the current world area
        let rate = if is_indoor {
            9.0
        } else if is_night {
            11.0
        } else {
            6.0
        };
        self.ambient_accum += dt * rate;
        let spawn_w = log_w * 1.15;
        let spawn_h = log_h * 0.90;
        while self.ambient_accum >= 1.0 {
            self.ambient_accum -= 1.0;
            let wx = cam_wx + (self.rand_f32() - 0.5) * spawn_w;
            let wy = cam_wy - 24.0 + (self.rand_f32() - 0.5) * spawn_h;
            let vx = (self.rand_f32() - 0.5) * 9.0;
            let vy = -2.0 - self.rand_f32() * 6.0;
            let life = 3.2 + self.rand_f32() * 4.0;
            let phase = self.rand_f32() * std::f32::consts::TAU;
            let size = if is_night && !is_indoor {
                2.0 + self.rand_f32() * 2.0
            } else {
                1.4 + self.rand_f32() * 1.6
            };

            let (r, g, b, alpha, emissive) = if is_indoor {
                // Warm dungeon dust / distant embers
                if self.rand_f32() < 0.22 {
                    (1.0, 0.52, 0.18, 0.55, 0.9)
                } else {
                    (0.76, 0.72, 0.64, 0.24, 0.0)
                }
            } else if is_night {
                // Soft golden-green fireflies
                (0.78, 1.0, 0.42, 0.65, 1.2)
            } else {
                // Subtle sunlit pollen/motes
                (1.0, 0.95, 0.78, 0.22, 0.2)
            };

            if let Some(p) = self.alloc_slot() {
                *p = Particle {
                    active: true,
                    wx,
                    wy,
                    vx,
                    vy,
                    size,
                    age: 0.0,
                    life,
                    r,
                    g,
                    b,
                    alpha,
                    emissive,
                    phase,
                };
            }
        }
    }
}

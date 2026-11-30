//! GPU Compute Particle & Weather Engine (4,096 world-anchored particles with
//! t_rt_grid wall-bounce collisions, spell spark bursts, and roof-aware weather).

use bytemuck::{Pod, Zeroable};

pub const MAX_GPU_PARTICLES: usize = 4096;

/// 64-byte 16-byte-aligned GPU particle stored directly in a wgpu storage buffer.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuParticle {
    pub pos_vel: [f32; 4],   // xy = world-space iso px (wx, wy), zw = velocity (vx, vy)
    pub color: [f32; 4],     // rgb, a = base alpha
    pub life_size: [f32; 4], // x = age, y = life (<=0 dead), z = size px, w = emissive
    pub flags: [f32; 4],     // x = kind (0=glow/spark, 1=rain, 2=snow, 3=ash, 4=splash), y = phase, z = bounce, w = seed
}

/// Uniforms driving the @compute particle & weather simulation + instanced render pass.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ParticleSimUniforms {
    pub cam_dt: [f32; 4],       // cam_wx, cam_wy, dt, time_sec
    pub view_env: [f32; 4],     // log_w, log_h, is_indoor, is_night
    pub weather_cfg: [f32; 4],  // weather_mode (0=off,1=rain,2=snow,3=ash), intensity, particles_enabled, frame_seed
    pub grid_origin: [f32; 4],  // map_ox, map_oy, rt_grid_w, rt_grid_h
    pub cam_iso_zoom: [f32; 4], // world_x_offset + cam_sub_x, cam_sub_y, zoom, pivot_x
    pub vp_rect: [f32; 4],      // dst_x, dst_y, dst_w, dst_h
    pub extra: [f32; 4],        // pivot_y, screen_w, screen_h, wind_x
}

pub struct GpuParticleSpawner {
    rng: u64,
    burst_cursor: usize,
    pending: Vec<(usize, GpuParticle)>,
}

impl GpuParticleSpawner {
    pub fn new() -> Self {
        Self {
            rng: 0xA570_41A3_1337_CAFE,
            burst_cursor: 0,
            pending: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn rand_f32(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / 16_777_216.0
    }

    /// Queue a world-anchored burst of sparks/embers that collide & bounce off t_rt_grid walls.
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
        // Reserve slots [0..1024) for high-priority spell bursts; [1024..4096) for GPU ambient/weather
        let burst_pool = 1024usize;
        for _ in 0..count {
            let ang = self.rand_f32() * std::f32::consts::TAU;
            let spd = speed * (0.35 + self.rand_f32() * 0.95);
            let life = 0.45 + self.rand_f32() * 0.65;
            let size = 1.6 + self.rand_f32() * 2.5;
            let phase = self.rand_f32() * std::f32::consts::TAU;
            let seed = self.rand_f32();
            let slot = self.burst_cursor % burst_pool;
            self.burst_cursor = self.burst_cursor.wrapping_add(1);

            self.pending.push((
                slot,
                GpuParticle {
                    pos_vel: [wx, wy, ang.cos() * spd, ang.sin() * spd - 16.0],
                    color: [r, g, b, 0.95],
                    life_size: [0.0, life, size, 1.35],
                    flags: [0.0, phase, 1.0, seed],
                },
            ));
        }
    }

    /// Flush queued burst particles into the GPU storage buffer.
    pub fn flush_to_gpu(&mut self, queue: &wgpu::Queue, buf: &wgpu::Buffer) {
        if self.pending.is_empty() {
            return;
        }
        let stride = std::mem::size_of::<GpuParticle>() as u64;
        for (slot, p) in self.pending.drain(..) {
            queue.write_buffer(buf, slot as u64 * stride, bytemuck::bytes_of(&p));
        }
    }
}

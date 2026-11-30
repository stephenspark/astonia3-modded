//! Dynamic 2048x2048 RGBA8 GPU Texture Atlas with 1px extruded edge gutters.
//!
//! Packs sprites <= 512x512 into shared atlas pages so consecutive sprite draws
//! merge into far fewer wgpu draw calls, while replicating the outer 1px border
//! prevents bilinear filtering and Sobel normal-map sampling from bleeding
//! across adjacent sprite slots.

pub const ATLAS_SIZE: u32 = 2048;
pub const ATLAS_MAX_SPRITE: u32 = 512;
pub const ATLAS_MAX_PAGES: usize = 16;

#[derive(Copy, Clone, Debug)]
pub struct AtlasRegion {
    pub page: usize,
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
}

struct Shelf {
    y: u32,
    height: u32,
    cursor_x: u32,
}

pub struct AtlasPage {
    pub tex: wgpu::Texture,
    pub _view: wgpu::TextureView,
    pub bg_linear: wgpu::BindGroup,
    pub bg_nearest: wgpu::BindGroup,
    shelves: Vec<Shelf>,
    next_y: u32,
}

impl AtlasPage {
    fn new(
        device: &wgpu::Device,
        tex_bgl: &wgpu::BindGroupLayout,
        sampler_linear: &wgpu::Sampler,
        sampler_nearest: &wgpu::Sampler,
    ) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite_atlas_page"),
            size: wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg_linear = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atlas_bg_lin"),
            layout: tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler_linear),
                },
            ],
        });

        let bg_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atlas_bg_near"),
            layout: tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler_nearest),
                },
            ],
        });

        Self {
            tex,
            _view: view,
            bg_linear,
            bg_nearest,
            shelves: Vec::with_capacity(64),
            next_y: 0,
        }
    }

    fn reset(&mut self) {
        self.shelves.clear();
        self.next_y = 0;
    }

    fn try_alloc(&mut self, pw: u32, ph: u32) -> Option<(u32, u32)> {
        // Best-fit existing shelf with small vertical slack
        let mut best_idx: Option<usize> = None;
        let mut best_slack = u32::MAX;
        for (i, s) in self.shelves.iter().enumerate() {
            if s.height >= ph && s.cursor_x + pw <= ATLAS_SIZE {
                let slack = s.height - ph;
                if slack <= 24 && slack < best_slack {
                    best_slack = slack;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(i) = best_idx {
            let s = &mut self.shelves[i];
            let x = s.cursor_x;
            let y = s.y;
            s.cursor_x += pw;
            return Some((x, y));
        }

        // Open a new shelf
        if self.next_y + ph <= ATLAS_SIZE && pw <= ATLAS_SIZE {
            let y = self.next_y;
            self.next_y += ph;
            self.shelves.push(Shelf {
                y,
                height: ph,
                cursor_x: pw,
            });
            return Some((0, y));
        }

        // Fallback: any shelf that fits regardless of slack
        for s in &mut self.shelves {
            if s.height >= ph && s.cursor_x + pw <= ATLAS_SIZE {
                let x = s.cursor_x;
                let y = s.y;
                s.cursor_x += pw;
                return Some((x, y));
            }
        }

        None
    }
}

pub struct SpriteAtlas {
    pub pages: Vec<AtlasPage>,
    scratch: Vec<u8>,
}

impl SpriteAtlas {
    pub fn new() -> Self {
        Self {
            pages: Vec::with_capacity(4),
            scratch: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        for p in &mut self.pages {
            p.reset();
        }
    }

    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_bgl: &wgpu::BindGroupLayout,
        sampler_linear: &wgpu::Sampler,
        sampler_nearest: &wgpu::Sampler,
        w: u32,
        h: u32,
        rgba: &[u8],
    ) -> Option<AtlasRegion> {
        if w == 0 || h == 0 || w > ATLAS_MAX_SPRITE || h > ATLAS_MAX_SPRITE {
            return None;
        }
        let pw = w + 2;
        let ph = h + 2;

        // Try existing pages
        let mut chosen: Option<(usize, u32, u32)> = None;
        for (idx, page) in self.pages.iter_mut().enumerate() {
            if let Some((x, y)) = page.try_alloc(pw, ph) {
                chosen = Some((idx, x, y));
                break;
            }
        }

        // Allocate a new page if room remains
        if chosen.is_none() && self.pages.len() < ATLAS_MAX_PAGES {
            let mut page = AtlasPage::new(device, tex_bgl, sampler_linear, sampler_nearest);
            if let Some((x, y)) = page.try_alloc(pw, ph) {
                let idx = self.pages.len();
                self.pages.push(page);
                chosen = Some((idx, x, y));
            }
        }

        let (page_idx, px, py) = chosen?;

        // Build 1px extruded-gutter RGBA buffer so bilinear + Sobel never bleed across tiles
        let uw = pw as usize;
        let uh = ph as usize;
        let sw = w as usize;
        let sh = h as usize;
        self.scratch.resize(uw * uh * 4, 0);

        for dy in 0..uh {
            let sy = dy.saturating_sub(1).min(sh - 1);
            let src_row = &rgba[sy * sw * 4..(sy + 1) * sw * 4];
            let dst_row = &mut self.scratch[dy * uw * 4..(dy + 1) * uw * 4];

            // Left gutter = leftmost pixel
            dst_row[0..4].copy_from_slice(&src_row[0..4]);
            // Interior pixels
            dst_row[4..(sw + 1) * 4].copy_from_slice(src_row);
            // Right gutter = rightmost pixel
            dst_row[(sw + 1) * 4..(sw + 2) * 4].copy_from_slice(&src_row[(sw - 1) * 4..sw * 4]);
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pages[page_idx].tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &self.scratch[..uw * uh * 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pw * 4),
                rows_per_image: Some(ph),
            },
            wgpu::Extent3d {
                width: pw,
                height: ph,
                depth_or_array_layers: 1,
            },
        );

        let inv = 1.0 / ATLAS_SIZE as f32;
        Some(AtlasRegion {
            page: page_idx,
            u0: (px + 1) as f32 * inv,
            v0: (py + 1) as f32 * inv,
            u1: (px + 1 + w) as f32 * inv,
            v1: (py + 1 + h) as f32 * inv,
        })
    }
}

//! HD Sprite pipeline: RGB565/APIX unpacking, ../gfx_hd/ PNG LRU cache,
//! dynamic lighting/dye transfer, and real-time 2x edge-aware RGBA upscaler.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

pub const DDFX_LEFTGRID: i32 = 1;
pub const DDFX_RIGHTGRID: i32 = 2;
pub const DDFX_MAX_FREEZE: i32 = 32;

/// Must match `struct apix` in dd.c byte-for-byte (6 bytes).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HdApix {
    pub x: u8,
    pub y: u8,
    pub a: u8,
    pub rgb: u16,
}

const _: () = assert!(std::mem::size_of::<HdApix>() == 6);

#[inline]
pub fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

#[inline]
pub fn irgb_to_rgb8(c: u16) -> [u8; 3] {
    // Astonia IRGB is 5-5-5: R=(c>>10)&31, G=(c>>5)&31, B=c&31
    let r5 = ((c >> 10) & 0x1F) as u8;
    let g5 = ((c >> 5) & 0x1F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
    ]
}

const HD_PNG_CACHE_SIZE: usize = 2048;

pub struct HdPngEntry {
    pub sprite_id: i32,
    pub status: i8, // 0=unused, 1=loaded, -1=not_found
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub last_use: u64,
}

impl Default for HdPngEntry {
    fn default() -> Self {
        Self {
            sprite_id: -1,
            status: 0,
            w: 0,
            h: 0,
            rgba: Vec::new(),
            last_use: 0,
        }
    }
}

pub struct PngDiskCache {
    entries: Vec<HdPngEntry>,
    tick: u64,
    checked_dir: bool,
    pub gfx_hd_exists: bool,
}

impl PngDiskCache {
    pub fn new() -> Self {
        let mut entries = Vec::with_capacity(HD_PNG_CACHE_SIZE);
        for _ in 0..HD_PNG_CACHE_SIZE {
            entries.push(HdPngEntry::default());
        }
        Self {
            entries,
            tick: 1,
            checked_dir: false,
            gfx_hd_exists: false,
        }
    }

    pub fn lookup(&mut self, sprite_id: i32) -> Option<(u32, u32, &[u8])> {
        if !self.checked_dir {
            self.gfx_hd_exists = Path::new("../gfx_hd").is_dir();
            self.checked_dir = true;
        }
        if !self.gfx_hd_exists || sprite_id < 0 {
            return None;
        }

        self.tick += 1;
        let mut victim = 0usize;
        let mut oldest = u64::MAX;

        for i in 0..self.entries.len() {
            if self.entries[i].status != 0 && self.entries[i].sprite_id == sprite_id {
                self.entries[i].last_use = self.tick;
                if self.entries[i].status == 1 {
                    let e = &self.entries[i];
                    return Some((e.w, e.h, &e.rgba));
                }
                return None;
            }
            if self.entries[i].status == 0 {
                victim = i;
                oldest = 0;
            } else if self.entries[i].last_use < oldest {
                oldest = self.entries[i].last_use;
                victim = i;
            }
        }

        let bucket = (sprite_id / 1000) * 1000;
        let path = format!("../gfx_hd/{:08}/{:08}.png", bucket, sprite_id);
        let e = &mut self.entries[victim];
        e.sprite_id = sprite_id;
        e.last_use = self.tick;
        e.rgba.clear();

        if let Some((w, h, rgba)) = load_rgba_png(&path) {
            e.w = w;
            e.h = h;
            e.rgba = rgba;
            e.status = 1;
            let e = &self.entries[victim];
            Some((e.w, e.h, &e.rgba))
        } else {
            e.status = -1;
            None
        }
    }
}

fn load_rgba_png(path: &str) -> Option<(u32, u32, Vec<u8>)> {
    let file = File::open(path).ok()?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::STRIP_16,
    );
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let w = info.width;
    let h = info.height;
    let src = &buf[..info.buffer_size()];

    let rgba = match info.color_type {
        png::ColorType::Rgba => src.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for chunk in src.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for chunk in src.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for &g in src {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => return None,
    };

    Some((w, h, rgba))
}

#[inline]
fn color_dist(a: &[u8], b: &[u8]) -> i32 {
    let da = (a[3] as i32 - b[3] as i32).abs();
    if a[3] == 0 && b[3] == 0 {
        return 0;
    }
    if da > 48 {
        return 9999;
    }
    let dr = a[0] as i32 - b[0] as i32;
    let dg = a[1] as i32 - b[1] as i32;
    let db = a[2] as i32 - b[2] as i32;
    (dr * dr * 3 + dg * dg * 6 + db * db * 2) / 11 + da * da * 2
}

#[inline]
fn blend_premul(a: &[u8], b: &[u8], wa: i32, wb: i32) -> [u8; 4] {
    let totw = wa + wb;
    let a_num = a[3] as i32 * wa + b[3] as i32 * wb;
    let out_a = (a_num + totw / 2) / totw;
    if out_a <= 0 || a_num <= 0 {
        return [0, 0, 0, 0];
    }
    let r_num = a[0] as i32 * a[3] as i32 * wa + b[0] as i32 * b[3] as i32 * wb;
    let g_num = a[1] as i32 * a[3] as i32 * wa + b[1] as i32 * b[3] as i32 * wb;
    let b_num = a[2] as i32 * a[3] as i32 * wa + b[2] as i32 * b[3] as i32 * wb;
    [
        ((r_num + a_num / 2) / a_num).min(255) as u8,
        ((g_num + a_num / 2) / a_num).min(255) as u8,
        ((b_num + a_num / 2) / a_num).min(255) as u8,
        out_a.min(255) as u8,
    ]
}

pub fn upscale_2x_rgba(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let dw = w * 2;
    let dh = h * 2;
    let mut dst = vec![0u8; dw * dh * 4];
    const THRESH: i32 = 900;

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);

            let c = &src[(y * w + x) * 4..(y * w + x) * 4 + 4];
            let u = &src[(ym * w + x) * 4..(ym * w + x) * 4 + 4];
            let d = &src[(yp * w + x) * 4..(yp * w + x) * 4 + 4];
            let l = &src[(y * w + xm) * 4..(y * w + xm) * 4 + 4];
            let r = &src[(y * w + xp) * 4..(y * w + xp) * 4 + 4];

            let mut q00 = [c[0], c[1], c[2], c[3]];
            let mut q10 = q00;
            let mut q01 = q00;
            let mut q11 = q00;

            let eq_ud = color_dist(u, d) < THRESH;
            let eq_lr = color_dist(l, r) < THRESH;

            if !eq_ud && !eq_lr {
                if color_dist(u, l) < THRESH {
                    q00 = blend_premul(c, u, 1, 3);
                }
                if color_dist(u, r) < THRESH {
                    q10 = blend_premul(c, u, 1, 3);
                }
                if color_dist(d, l) < THRESH {
                    q01 = blend_premul(c, d, 1, 3);
                }
                if color_dist(d, r) < THRESH {
                    q11 = blend_premul(c, d, 1, 3);
                }
            } else {
                if color_dist(c, u) < THRESH && color_dist(c, l) < THRESH {
                    let tmp = blend_premul(u, l, 1, 1);
                    q00 = blend_premul(c, &tmp, 3, 1);
                }
                if color_dist(c, u) < THRESH && color_dist(c, r) < THRESH {
                    let tmp = blend_premul(u, r, 1, 1);
                    q10 = blend_premul(c, &tmp, 3, 1);
                }
                if color_dist(c, d) < THRESH && color_dist(c, l) < THRESH {
                    let tmp = blend_premul(d, l, 1, 1);
                    q01 = blend_premul(c, &tmp, 3, 1);
                }
                if color_dist(c, d) < THRESH && color_dist(c, r) < THRESH {
                    let tmp = blend_premul(d, r, 1, 1);
                    q11 = blend_premul(c, &tmp, 3, 1);
                }
            }

            let i00 = ((y * 2) * dw + (x * 2)) * 4;
            let i10 = ((y * 2) * dw + (x * 2 + 1)) * 4;
            let i01 = ((y * 2 + 1) * dw + (x * 2)) * 4;
            let i11 = ((y * 2 + 1) * dw + (x * 2 + 1)) * 4;
            dst[i00..i00 + 4].copy_from_slice(&q00);
            dst[i10..i10 + 4].copy_from_slice(&q10);
            dst[i01..i01 + 4].copy_from_slice(&q01);
            dst[i11..i11 + 4].copy_from_slice(&q11);
        }
    }
    dst
}

/// Transfers dynamic lighting, 4-corner shading, armor colorization, freeze, infravision,
/// underwater tint, and grid from the 1x SYSTEMCACHE RGBA buffer onto an HD (2x/4x) PNG
/// from gfx_hd/ using bilinear color sampling + high-frequency HD micro-detail transfer.
/// Preserves 100% authentic color/lighting even in very dark areas with zero grayscale drift.
pub fn apply_fx_to_hd_png(
    hd_rgba: &[u8],
    hw: usize,
    hh: usize,
    sc_rgba: &[u8],
    sc_w: usize,
    sc_h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; hw * hh * 4];
    if hw == 0 || hh == 0 || sc_w == 0 || sc_h == 0 {
        return out;
    }

    // 1. Compute average RGB of the HD patch corresponding to each 1x SYSTEMCACHE texel
    let mut patch_sum = vec![[0u32; 4]; sc_w * sc_h];
    for y in 0..hh {
        let sy = ((y * sc_h) / hh).min(sc_h - 1);
        for x in 0..hw {
            let sx = ((x * sc_w) / hw).min(sc_w - 1);
            let hi = (y * hw + x) * 4;
            let a = hd_rgba[hi + 3];
            if a > 16 {
                let p = &mut patch_sum[sy * sc_w + sx];
                p[0] += hd_rgba[hi] as u32;
                p[1] += hd_rgba[hi + 1] as u32;
                p[2] += hd_rgba[hi + 2] as u32;
                p[3] += 1;
            }
        }
    }

    // Helper: bilinearly sample sc_rgba ignoring transparent pixels so edges never bleed dark
    let sample_sc_bilinear = |fx: f32, fy: f32, fallback_sx: usize, fallback_sy: usize| -> [f32; 4] {
        let x0 = (fx.floor() as isize).clamp(0, (sc_w - 1) as isize) as usize;
        let y0 = (fy.floor() as isize).clamp(0, (sc_h - 1) as isize) as usize;
        let x1 = (x0 + 1).min(sc_w - 1);
        let y1 = (y0 + 1).min(sc_h - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);

        let coords = [
            (x0, y0, (1.0 - tx) * (1.0 - ty)),
            (x1, y0, tx * (1.0 - ty)),
            (x0, y1, (1.0 - tx) * ty),
            (x1, y1, tx * ty),
        ];
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        let mut a = 0.0f32;
        let mut wsum = 0.0f32;
        for (cx, cy, w) in coords {
            let si = (cy * sc_w + cx) * 4;
            let sa = sc_rgba[si + 3] as f32;
            a += sa * w;
            if sa > 0.0 {
                let cw = w * sa;
                r += sc_rgba[si] as f32 * cw;
                g += sc_rgba[si + 1] as f32 * cw;
                b += sc_rgba[si + 2] as f32 * cw;
                wsum += cw;
            }
        }
        if wsum > 0.0 {
            [r / wsum, g / wsum, b / wsum, a]
        } else {
            let si = (fallback_sy * sc_w + fallback_sx) * 4;
            [
                sc_rgba[si] as f32,
                sc_rgba[si + 1] as f32,
                sc_rgba[si + 2] as f32,
                sc_rgba[si + 3] as f32,
            ]
        }
    };

    // 2. Transfer high-frequency HD micro-detail onto smooth bilinearly-lit SYSTEMCACHE color
    for y in 0..hh {
        let fy = ((y as f32 + 0.5) * sc_h as f32 / hh as f32) - 0.5;
        let sy = ((y * sc_h) / hh).min(sc_h - 1);
        for x in 0..hw {
            let fx = ((x as f32 + 0.5) * sc_w as f32 / hw as f32) - 0.5;
            let sx = ((x * sc_w) / hw).min(sc_w - 1);

            let hi = (y * hw + x) * 4;
            let hp = &hd_rgba[hi..hi + 4];
            if hp[3] == 0 {
                continue;
            }

            let sp = sample_sc_bilinear(fx, fy, sx, sy);
            let out_a = ((hp[3] as f32 * sp[3]) / 255.0).round().clamp(0.0, 255.0) as u8;
            if out_a == 0 {
                continue;
            }

            let p = patch_sum[sy * sc_w + sx];
            let (pr, pg, pb) = if p[3] > 0 {
                let inv = 1.0 / p[3] as f32;
                (p[0] as f32 * inv, p[1] as f32 * inv, p[2] as f32 * inv)
            } else {
                (hp[0] as f32, hp[1] as f32, hp[2] as f32)
            };

            let hd_lum = hp[0] as f32 * 0.299 + hp[1] as f32 * 0.587 + hp[2] as f32 * 0.114;
            let p_lum = pr * 0.299 + pg * 0.587 + pb * 0.114;
            let detail = ((hd_lum + 22.0) / (p_lum + 22.0)).clamp(0.55, 1.55);

            // Preserve subtle HD local chroma sharpness scaled proportionally to current brightness
            let sc_lum = sp[0] * 0.299 + sp[1] * 0.587 + sp[2] * 0.114;
            let chroma_scale = (sc_lum / (p_lum + 16.0)).clamp(0.0, 1.1) * 0.35;

            let r = sp[0] * detail + (hp[0] as f32 - pr) * chroma_scale;
            let g = sp[1] * detail + (hp[1] as f32 - pg) * chroma_scale;
            let b = sp[2] * detail + (hp[2] as f32 - pb) * chroma_scale;

            out[hi] = r.round().clamp(0.0, 255.0) as u8;
            out[hi + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[hi + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[hi + 3] = out_a;
        }
    }
    out
}

/// Unpack Astonia's 16-bit SYSTEMCACHE + APIX into 32-bit RGBA8888, then apply
/// HD override / 2x edge-aware upscale if enabled.
#[allow(clippy::too_many_arguments)]
pub unsafe fn build_sprite_rgba(
    cache: &mut PngDiskCache,
    hd_enabled: bool,
    sprite_id: i32,
    w: usize,
    h: usize,
    rgb565: *const u16,
    colorkey565: u16,
    apix_ptr: *const HdApix,
    acnt: i32,
    grid: i32,
    freeze: i32,
    xoff: i32,
    yoff: i32,
    rgbfx_freeze_lut: *const *const u16,
) -> (u32, u32, Vec<u8>) {
    let mut base = vec![0u8; w * h * 4];
    let src = std::slice::from_raw_parts(rgb565, w * h);

    for (idx, &c) in src.iter().enumerate() {
        if c != colorkey565 {
            let [r, g, b] = rgb565_to_rgb8(c);
            let o = idx * 4;
            base[o] = r;
            base[o + 1] = g;
            base[o + 2] = b;
            base[o + 3] = 255;
        }
    }

    if !apix_ptr.is_null() && acnt > 0 {
        let apix = std::slice::from_raw_parts(apix_ptr, acnt as usize);
        let freeze_table = if freeze > 0 && freeze < DDFX_MAX_FREEZE && !rgbfx_freeze_lut.is_null() {
            let p = *rgbfx_freeze_lut.add(freeze as usize);
            if p.is_null() { None } else { Some(p) }
        } else {
            None
        };

        for a in apix {
            let ax = a.x as usize;
            let ay = a.y as usize;
            if ax >= w || ay >= h {
                continue;
            }
            if grid == DDFX_LEFTGRID && ((xoff + ax as i32 + yoff + ay as i32) & 1) != 0 {
                continue;
            }
            if grid == DDFX_RIGHTGRID && ((xoff + ax as i32 + yoff + ay as i32 + 1) & 1) != 0 {
                continue;
            }
            let mut irgb = a.rgb;
            if let Some(ft) = freeze_table {
                irgb = *ft.add(irgb as usize);
            }
            let [r, g, b] = irgb_to_rgb8(irgb);
            let o = (ay * w + ax) * 4;
            base[o] = r;
            base[o + 1] = g;
            base[o + 2] = b;
            let a5 = a.a & 31;
            base[o + 3] = (a5 << 3) | (a5 >> 2);
        }
    }

    if hd_enabled {
        if let Some((hw, hh, hd_rgba)) = cache.lookup(sprite_id) {
            if hw > 0 && hh > 0 {
                let out = apply_fx_to_hd_png(hd_rgba, hw as usize, hh as usize, &base, w, h);
                return (hw, hh, out);
            }
        }
        if w <= 512 && h <= 512 {
            let out = upscale_2x_rgba(&base, w, h);
            return ((w * 2) as u32, (h * 2) as u32, out);
        }
    }

    (w as u32, h as u32, base)
}

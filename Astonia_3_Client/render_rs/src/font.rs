//! GPU Font Atlases: classic Astonia RLE bitmap font atlases (default)
//! + optional Windows GDI antialiased TrueType glyph atlases (F8).

use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateFontW, DeleteDC, DeleteObject, GetGlyphOutlineW, GetTextMetricsW,
    SelectObject, ANTIALIASED_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH,
    FF_SWISS, FW_BOLD, FW_SEMIBOLD, GDI_ERROR, GGO_GRAY8_BITMAP, GLYPHMETRICS, MAT2,
    OUT_TT_PRECIS, TEXTMETRICW,
};

pub const BMP_CELL: u32 = 16;
pub const BMP_ATLAS_W: u32 = BMP_CELL * 16;
pub const BMP_ATLAS_H: u32 = BMP_CELL * 8;

pub const TTF_CELL_W: u32 = 48;
pub const TTF_CELL_H: u32 = 52;
pub const TTF_COLS: u32 = 16;
pub const TTF_ROWS: u32 = 8;
pub const TTF_ATLAS_W: u32 = TTF_CELL_W * TTF_COLS;
pub const TTF_ATLAS_H: u32 = TTF_CELL_H * TTF_ROWS;

pub const DDT: u8 = 0xB0; // '°' draw text terminator

pub const DD_CENTER: i32 = 1;
pub const DD_RIGHT: i32 = 2;
pub const DD_SHADE: i32 = 4;
pub const DD_SMALL: i32 = 8;
pub const DD_FRAME: i32 = 16;
pub const DD_BIG: i32 = 32;

/// Must match `struct ddfont` in dd.h
#[repr(C)]
#[derive(Copy, Clone)]
pub struct DdFont {
    pub dim: u8,
    pub raw: *const u8,
}

extern "C" {
    pub static fonta: [DdFont; 128];
    pub static fontb: [DdFont; 128];
    pub static fontc: [DdFont; 128];
    pub static fonta_shaded: *const DdFont;
    pub static fontb_shaded: *const DdFont;
    pub static fontc_shaded: *const DdFont;
    pub static fonta_framed: *const DdFont;
    pub static fontb_framed: *const DdFont;
    pub static fontc_framed: *const DdFont;
}

pub unsafe fn metric_font_ptr(font_idx: usize) -> *const DdFont {
    match font_idx {
        1 => fontb.as_ptr(),
        2 => fontc.as_ptr(),
        _ => fonta.as_ptr(),
    }
}

pub unsafe fn char_dim(font_idx: usize, ch: u8) -> i32 {
    if ch < 128 {
        (*metric_font_ptr(font_idx).add(ch as usize)).dim as i32
    } else {
        0
    }
}

pub unsafe fn rasterize_bmp_font(font: *const DdFont) -> Vec<u8> {
    let aw = BMP_ATLAS_W as usize;
    let ah = BMP_ATLAS_H as usize;
    let mut pixels = vec![0u8; aw * ah * 4];
    if font.is_null() {
        return pixels;
    }

    for c in 32usize..127usize {
        let mut raw = (*font.add(c)).raw;
        if raw.is_null() {
            continue;
        }
        let cx = (c % 16) * BMP_CELL as usize;
        let cy = (c / 16) * BMP_CELL as usize;
        let mut x: usize = 0;
        let mut y: usize = 0;

        while *raw != 255 {
            if *raw == 254 {
                y += 1;
                x = 0;
                raw = raw.add(1);
                if y >= BMP_CELL as usize {
                    break;
                }
                continue;
            }
            x += *raw as usize;
            raw = raw.add(1);
            if x < BMP_CELL as usize && y < BMP_CELL as usize {
                let idx = ((cy + y) * aw + (cx + x)) * 4;
                pixels[idx] = 255;
                pixels[idx + 1] = 255;
                pixels[idx + 2] = 255;
                pixels[idx + 3] = 255;
            }
        }
    }
    pixels
}

#[derive(Copy, Clone, Default)]
pub struct TtfGlyphInfo {
    pub valid: bool,
    pub w: u32,
    pub h: u32,
    pub off_x: i32,
    pub off_y: i32,
    pub adv_x: f32,
}

pub struct TtfAtlasData {
    pub raster_px: i32,
    pub logical_h: f32,
    pub glyphs: [TtfGlyphInfo; 128],
    pub pixels: Vec<u8>,
}

pub fn rasterize_ttf_atlas(pixel_h: i32, bold: bool, logical_h: f32) -> TtfAtlasData {
    rasterize_ttf_atlas_face("Segoe UI", pixel_h, bold, logical_h)
}

pub fn rasterize_ttf_atlas_face(face_name: &str, pixel_h: i32, bold: bool, logical_h: f32) -> TtfAtlasData {
    let aw = TTF_ATLAS_W as usize;
    let ah = TTF_ATLAS_H as usize;
    let mut pixels = vec![0u8; aw * ah * 4];
    let mut glyphs = [TtfGlyphInfo::default(); 128];

    let face: Vec<u16> = face_name.encode_utf16().chain(std::iter::once(0)).collect();
    let weight = if bold { FW_BOLD } else { FW_SEMIBOLD } as i32;

    unsafe {
        let hdc = CreateCompatibleDC(std::ptr::null_mut());
        if !hdc.is_null() {
            let hfont = CreateFontW(
                -pixel_h,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET as u32,
                OUT_TT_PRECIS as u32,
                CLIP_DEFAULT_PRECIS as u32,
                ANTIALIASED_QUALITY as u32,
                (DEFAULT_PITCH | FF_SWISS) as u32,
                face.as_ptr(),
            );
            let old = SelectObject(hdc, hfont);
            let mut tm: TEXTMETRICW = std::mem::zeroed();
            GetTextMetricsW(hdc, &mut tm);

            let mut mat: MAT2 = std::mem::zeroed();
            mat.eM11.value = 1;
            mat.eM22.value = 1;

            for c in 32u32..127u32 {
                let mut gm: GLYPHMETRICS = std::mem::zeroed();
                let sz = GetGlyphOutlineW(
                    hdc,
                    c,
                    GGO_GRAY8_BITMAP,
                    &mut gm,
                    0,
                    std::ptr::null_mut(),
                    &mat,
                );
                if sz == GDI_ERROR as u32 {
                    continue;
                }
                if sz == 0 {
                    glyphs[c as usize].valid = true;
                    glyphs[c as usize].adv_x = (gm.gmCellIncX as f32).max(pixel_h as f32 * 0.28);
                    continue;
                }
                let mut buf = vec![0u8; sz as usize];
                if GetGlyphOutlineW(
                    hdc,
                    c,
                    GGO_GRAY8_BITMAP,
                    &mut gm,
                    sz,
                    buf.as_mut_ptr() as *mut _,
                    &mat,
                ) != GDI_ERROR as u32
                {
                    let gw = gm.gmBlackBoxX as usize;
                    let gh = gm.gmBlackBoxY as usize;
                    let stride = (gw + 3) & !3;
                    let base_y = (tm.tmAscent - gm.gmptGlyphOrigin.y).max(0);
                    let base_x = gm.gmptGlyphOrigin.x.max(0);
                    let cw = gw.min((TTF_CELL_W - 2) as usize);
                    let ch = gh.min((TTF_CELL_H - 2) as usize);

                    let cell_x = (c as usize % TTF_COLS as usize) * TTF_CELL_W as usize;
                    let cell_y = (c as usize / TTF_COLS as usize) * TTF_CELL_H as usize;

                    glyphs[c as usize] = TtfGlyphInfo {
                        valid: true,
                        w: cw as u32,
                        h: ch as u32,
                        off_x: base_x,
                        off_y: base_y,
                        adv_x: if gm.gmCellIncX > 0 { gm.gmCellIncX as f32 } else { cw as f32 + 2.0 },
                    };

                    for gy in 0..ch {
                        for gx in 0..cw {
                            let gray = buf[gy * stride + gx] as u32;
                            let alpha = if gray >= 64 { 255 } else { (gray * 255) / 64 } as u8;
                            let idx = ((cell_y + gy) * aw + (cell_x + gx)) * 4;
                            pixels[idx] = 255;
                            pixels[idx + 1] = 255;
                            pixels[idx + 2] = 255;
                            pixels[idx + 3] = alpha;
                        }
                    }
                }
            }

            SelectObject(hdc, old);
            DeleteObject(hfont);
            DeleteDC(hdc);
        }
    }

    TtfAtlasData {
        raster_px: pixel_h,
        logical_h,
        glyphs,
        pixels,
    }
}

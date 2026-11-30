//! C FFI entrypoints for Astonia 3's Rust wgpu renderer and cpal audio engine.

mod atlas;
mod audio;
mod font;
mod login;
mod particles;
mod renderer;
mod upscale;

use std::ffi::{c_char, c_void, CStr};
use std::sync::{Mutex, OnceLock};

use login::LoginState;
use renderer::WgpuRenderer;
use upscale::HdApix;

// Global remaster toggles (shared directly with C via extern declarations in hd_render.h)
#[no_mangle]
pub static mut hd_sprites_enabled: i32 = 1;
#[no_mangle]
pub static mut hd_fonts_enabled: i32 = 0; // Classic bitmap font by default (F8 toggles TrueType)
#[no_mangle]
pub static mut hd_widescreen: i32 = 1; // 1=Dynamic Native (adapts to any window/monitor), 0=Classic 4:3 (800x600)
#[no_mangle]
pub static mut hd_interp_enabled: i32 = 1;
#[no_mangle]
pub static mut hd_show_fps: i32 = 1;
#[no_mangle]
pub static mut hd_show_overlay: i32 = 0;
#[no_mangle]
pub static mut hd_subtick_alpha: f32 = 0.0;
#[no_mangle]
pub static mut hd_widescreen_dx: i32 = 0;
#[no_mangle]
pub static mut hd_widescreen_dy: i32 = 0;
#[no_mangle]
pub static mut hd_view_scale: f32 = 1.0; // Dynamic Native UI/world scale (1.0=crisp native, up to 2.0=larger HUD)
#[no_mangle]
pub static mut hd_viewport_dirty: i32 = 0;
#[no_mangle]
pub static mut hd_shader_mode: i32 = 2; // 2=Full (Bloom+CAS+Vig+Lights), 1=CAS only, 0=Raw
#[no_mangle]
pub static mut hd_zoom: f32 = 1.0;
#[no_mangle]
pub static mut hd_underwater_flag: i32 = 0;
#[no_mangle]
pub static mut hd_modern_hud: i32 = 1; // Ctrl+H: Native-res frosted-glass ARPG HUD (1=Modern, 0=Classic)
#[no_mangle]
pub static mut hd_action_keys: i32 = 0; // F12: 1=Bare E/I/K/Space action keys (Enter opens chat), 0=Classic chat
#[no_mangle]
pub static mut hd_highlight_all: i32 = 0; // 1 while Alt is held
#[no_mangle]
pub static mut hd_drawer_mode: i32 = 0; // 0=Closed, 1=Inventory+Gear, 2=Skills
#[no_mangle]
pub static mut hd_chat_focused: i32 = 0; // 1 when chat typing is active in Action Keys mode

static RENDERER: OnceLock<Mutex<Option<WgpuRenderer>>> = OnceLock::new();
static LOGIN: OnceLock<Mutex<LoginState>> = OnceLock::new();

fn ren_cell() -> &'static Mutex<Option<WgpuRenderer>> {
    RENDERER.get_or_init(|| Mutex::new(None))
}

fn login_cell() -> &'static Mutex<LoginState> {
    LOGIN.get_or_init(|| Mutex::new(LoginState::default()))
}

unsafe fn copy_cstr_out(dst: *mut c_char, cap: i32, src: &str) {
    if dst.is_null() || cap <= 0 {
        return;
    }
    let bytes = src.as_bytes();
    let n = bytes.len().min((cap - 1) as usize);
    std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, dst, n);
    *dst.add(n) = 0;
}

unsafe fn read_cstr_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

#[no_mangle]
pub extern "C" fn hd_init(hwnd: *mut c_void, width: i32, height: i32, max_sc: i32) -> i32 {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("RUST PANIC: {}\n", info);
        eprintln!("{}", msg);
        let _ = std::fs::write("moac_crash.log", msg);
    }));
    if hwnd.is_null() {
        return -1;
    }
    let w = width.max(1) as u32;
    let h = height.max(1) as u32;
    let sc = max_sc.max(1) as usize;

    match WgpuRenderer::new(hwnd as isize, w, h, sc) {
        Ok(r) => {
            println!(
                "NOTE: Rust wgpu renderer initialized: {} ({}) [{}x{} HDR + PointLights + Particles + CAS]",
                r.adapter_name, r.backend_name, w, h
            );
            if let Ok(mut guard) = ren_cell().lock() {
                *guard = Some(r);
            }
            0
        }
        Err(e) => {
            eprintln!("ERROR: Rust wgpu renderer init failed: {}", e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_shutdown() {
    if let Ok(mut guard) = ren_cell().lock() {
        *guard = None;
    }
}

#[no_mangle]
pub extern "C" fn hd_resize(width: i32, height: i32) {
    if width <= 0 || height <= 0 {
        return;
    }
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.resize(width as u32, height as u32);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_reload_shaders() -> i32 {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            return if r.reload_shaders() { 1 } else { 0 };
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_invalidate_sc(sidx: i32) {
    if sidx < 0 {
        return;
    }
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.invalidate_sc(sidx as usize);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_invalidate_all_sprites() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.invalidate_all_sprites();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_viewport(x: i32, y: i32, w: i32, h: i32, log_w: i32, log_h: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_viewport(x, y, w, h, log_w, log_h);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_begin_world_pass(x_offset: i32, y_offset: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.begin_world_pass(x_offset, y_offset);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_end_world_pass() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.end_world_pass();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_cam_subpixel(fx: f32, fy: f32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_cam_subpixel(fx, fy);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_cam_world_pos(wx: f32, wy: f32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_cam_world_pos(wx, wy);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_update_rt_grid(
    rgba: *const u8,
    w: i32,
    h: i32,
    map_ox: f32,
    map_oy: f32,
    origin_x: i32,
    origin_y: i32,
) {
    if rgba.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let len = (w as usize) * (h as usize) * 4;
    let slice = unsafe { std::slice::from_raw_parts(rgba, len) };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.update_rt_grid(slice, w as usize, h as usize, map_ox, map_oy, origin_x, origin_y);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_environment(indoor: i32, hour: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_environment(indoor != 0, hour);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_player_status(hp_pct: f32, mana_pct: f32, shield_pct: f32, frozen: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_player_status(hp_pct, mana_pct, shield_pct, frozen != 0);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_sprite_highlight(kind: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_sprite_highlight(kind);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_trigger_shake(intensity: f32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.trigger_shake(intensity);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_add_distortion(
    scrx: f32,
    scry: f32,
    x_offset: i32,
    radius: f32,
    strength: f32,
    kind: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.add_distortion(scrx, scry, x_offset, radius, strength, kind);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_lightning(
    fx: f32,
    fy: f32,
    tx: f32,
    ty: f32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.draw_lightning(fx, fy, tx, ty, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_magic_ring(
    cx: f32,
    cy: f32,
    radius: f32,
    red: f32,
    green: f32,
    blue: f32,
    alpha: f32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.draw_magic_ring(
                cx, cy, radius, red, green, blue, alpha, x_offset, y_offset, clipsx, clipsy,
                clipex, clipey,
            );
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_unit_bar(
    scrx: f32,
    scry: f32,
    hp_pct: f32,
    shield_pct: f32,
    mana_pct: f32,
    cast_pct: f32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) -> i32 {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            return if r.draw_unit_bar(
                scrx, scry, hp_pct, shield_pct, mana_pct, cast_pct, x_offset, y_offset, clipsx,
                clipsy, clipex, clipey,
            ) {
                1
            } else {
                0
            };
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_minimap_clear() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.clear_minimap_dots();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_minimap_dot(gx: i32, gy: i32, kind: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.add_minimap_dot(gx, gy, kind.clamp(0, 4) as u8);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_toggle_minimap() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.toggle_minimap();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_toggle_photo_mode() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.toggle_photo_mode();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_record_rpg_gain(exp_delta: i32, gold_delta: i32) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.record_rpg_gain(exp_delta, gold_delta);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_draw_world_label(
    scrx: f32,
    scry: f32,
    text: *const c_char,
    kind: i32,
    x_offset: i32,
    y_offset: i32,
) {
    let s = unsafe { read_cstr_lossy(text) };
    if s.is_empty() {
        return;
    }
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.push_world_label(scrx, scry, s, kind, x_offset, y_offset);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_set_target_frame(
    active: i32,
    name: *const c_char,
    level: i32,
    hp_pct: f32,
    shield_pct: f32,
    kind: i32,
    locked: i32,
) {
    let n = unsafe { read_cstr_lossy(name) };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.set_target_frame(active != 0, n, level, hp_pct, shield_pct, kind, locked != 0);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_update_hud_state(
    hp: i32,
    max_hp: i32,
    mana: i32,
    max_mana: i32,
    shield: i32,
    max_shield: i32,
    endurance: i32,
    max_endurance: i32,
    rage: i32,
    level: i32,
    exp_pct: f32,
    rank_name: *const c_char,
    gold: i32,
    mirror: i32,
    clock_text: *const c_char,
    pspeed: i32,
    bless_pct: f32,
    bless_sec: i32,
    freeze_pct: f32,
    freeze_sec: i32,
    potion_pct: f32,
    potion_sec: i32,
    con_cnt: i32,
    con_name: *const c_char,
    cmdline: *const c_char,
    fk0: i32,
    fk1: i32,
    fk2: i32,
    fk3: i32,
) {
    let rank_s = unsafe { read_cstr_lossy(rank_name) };
    let clk_s = unsafe { read_cstr_lossy(clock_text) };
    let con_s = unsafe { read_cstr_lossy(con_name) };
    let cmd_s = unsafe { read_cstr_lossy(cmdline) };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.update_hud_state(
                hp, max_hp, mana, max_mana, shield, max_shield, endurance, max_endurance,
                rage, level, exp_pct, rank_s, gold, mirror, clk_s, pspeed,
                bless_pct, bless_sec, freeze_pct, freeze_sec, potion_pct, potion_sec,
                con_cnt, con_s, cmd_s, [fk0, fk1, fk2, fk3],
            );
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_hud_chat_clear() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.hud_chat_clear();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_hud_chat_line(line: *const c_char, r_col: u8, g_col: u8, b_col: u8) {
    let s = unsafe { read_cstr_lossy(line) };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.hud_chat_push(s, [r_col as f32 / 255.0, g_col as f32 / 255.0, b_col as f32 / 255.0, 1.0]);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_hud_poll_action() -> i32 {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            return r.hud_poll_action();
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_draw_frosted_panel(
    sx: i32,
    sy: i32,
    ex: i32,
    ey: i32,
    title: *const c_char,
    x_offset: i32,
    y_offset: i32,
) {
    let t = unsafe { read_cstr_lossy(title) };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.draw_frosted_panel_hud(sx, sy, ex, ey, &t, x_offset, y_offset);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_add_light(
    scrx: f32,
    scry: f32,
    x_offset: i32,
    radius: f32,
    r: f32,
    g: f32,
    b: f32,
    intensity: f32,
    flicker: f32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_mut() {
            ren.add_point_light(scrx, scry, x_offset, radius, r, g, b, intensity, flicker);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_spawn_particles(
    scrx: f32,
    scry: f32,
    x_offset: i32,
    r: f32,
    g: f32,
    b: f32,
    count: i32,
) {
    if count <= 0 {
        return;
    }
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_mut() {
            ren.spawn_particles(scrx, scry, x_offset, r, g, b, count as usize);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_shadow(
    scrx: f32,
    scry: f32,
    rx: f32,
    ry: f32,
    alpha: f32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_mut() {
            ren.draw_shadow(scrx, scry, rx, ry, alpha, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_mouse_event(lx: i32, ly: i32, event: i32) -> i32 {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_mut() {
            return if ren.handle_mouse(lx as f32, ly as f32, event) { 1 } else { 0 };
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_overlay_captures_mouse(lx: i32, ly: i32) -> i32 {
    if let Ok(guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_ref() {
            return if ren.overlay_captures_mouse(lx as f32, ly as f32) { 1 } else { 0 };
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_adjust_zoom(delta: f32) {
    unsafe {
        hd_zoom = (hd_zoom + delta).clamp(0.75, 2.0);
        if (hd_zoom - 1.0).abs() < 0.04 {
            hd_zoom = 1.0;
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_reset_zoom() {
    unsafe {
        hd_zoom = 1.0;
    }
}

#[no_mangle]
pub extern "C" fn hd_unproject_world(mx: i32, my: i32, out_x: *mut i32, out_y: *mut i32) {
    let z = unsafe { hd_zoom };
    let dy = unsafe { hd_widescreen_dy };
    let (ux, uy) = if (z - 1.0).abs() > 0.001 {
        let px = 400.0f32;
        let py = 270.0f32 - dy as f32 * 0.5;
        (
            (px + (mx as f32 - px) / z).round() as i32,
            (py + (my as f32 - py) / z).round() as i32,
        )
    } else {
        (mx, my)
    };
    unsafe {
        if !out_x.is_null() {
            *out_x = ux;
        }
        if !out_y.is_null() {
            *out_y = uy;
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_begin_frame_if_needed() {}

#[no_mangle]
pub extern "C" fn hd_clear_frame() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.clear_frame();
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_present() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            unsafe {
                r.present();
            }
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_sprite(
    sidx: i32,
    sprite_id: i32,
    w: i32,
    h: i32,
    rgb565: *const u16,
    colorkey565: u16,
    apix_ptr: *const c_void,
    acnt: i32,
    grid: i32,
    freeze: i32,
    xoff: i32,
    yoff: i32,
    scrx: i32,
    scry: i32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
    _scr2rgb_lut: *const u16,
    rgbfx_freeze_lut: *const *const u16,
) {
    if sidx < 0 {
        return;
    }
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            unsafe {
                r.draw_sprite(
                    sidx as usize,
                    sprite_id,
                    w,
                    h,
                    rgb565,
                    colorkey565,
                    apix_ptr as *const HdApix,
                    acnt,
                    grid,
                    freeze,
                    xoff,
                    yoff,
                    scrx,
                    scry,
                    x_offset,
                    y_offset,
                    clipsx,
                    clipsy,
                    clipex,
                    clipey,
                    rgbfx_freeze_lut,
                );
            }
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_fill_rect(
    sx: i32,
    sy: i32,
    ex: i32,
    ey: i32,
    color565: u16,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.fill_rect(sx, sy, ex, ey, color565, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_darken_rect(
    sx: i32,
    sy: i32,
    ex: i32,
    ey: i32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.darken_rect(sx, sy, ex, ey, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_shaded_rect(
    sx: i32,
    sy: i32,
    ex: i32,
    ey: i32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.shaded_rect(sx, sy, ex, ey, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_line(
    fx: i32,
    fy: i32,
    tx: i32,
    ty: i32,
    color565: u16,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.draw_line(fx, fy, tx, ty, color565, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_pixel(
    x: i32,
    y: i32,
    color565: u16,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.draw_pixel(x, y, color565, x_offset, y_offset, clipsx, clipsy, clipex, clipey);
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_text(
    sx: i32,
    sy: i32,
    color565: u16,
    flags: i32,
    text: *const c_char,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) -> i32 {
    if text.is_null() {
        return sx;
    }
    let bytes = unsafe { CStr::from_ptr(text).to_bytes() };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            return unsafe {
                r.draw_text(sx, sy, color565, flags, bytes, x_offset, y_offset, clipsx, clipsy, clipex, clipey)
            };
        }
    }
    sx
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_draw_text_char(
    sx: i32,
    sy: i32,
    c: i32,
    color565: u16,
    big_font: i32,
    x_offset: i32,
    y_offset: i32,
    clipsx: i32,
    clipsy: i32,
    clipex: i32,
    clipey: i32,
) -> i32 {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            return unsafe {
                r.draw_text_char(sx, sy, c, color565, big_font, x_offset, y_offset, clipsx, clipsy, clipex, clipey)
            };
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_spawn_popup(text: *const c_char, r: u8, g: u8, b: u8, scrx: i32, scry: i32) {
    if text.is_null() {
        return;
    }
    let s = unsafe { CStr::from_ptr(text).to_string_lossy() };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(ren) = guard.as_mut() {
            ren.spawn_popup(&s, r, g, b, scrx, scry);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_update_fps_sample() {
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            r.update_fps();
        }
    }
}

// ============================================================================
// Built-In GPU Login & Launcher Screen FFI (replaces legacy Win32 DialogBox)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_launcher_load_prefs(
    out_user: *mut c_char,
    user_cap: i32,
    out_pass: *mut c_char,
    pass_cap: i32,
    out_server: *mut c_char,
    srv_cap: i32,
    out_windowed: *mut i32,
    out_widescreen: *mut i32,
    out_sound: *mut i32,
    out_save_pwd: *mut i32,
) -> i32 {
    let Some(cfg) = login::load_launcher_ini() else {
        return 0;
    };
    unsafe {
        copy_cstr_out(out_user, user_cap, &cfg.username);
        copy_cstr_out(out_pass, pass_cap, &cfg.password);
        copy_cstr_out(out_server, srv_cap, &cfg.server);
        if !out_windowed.is_null() {
            *out_windowed = if cfg.windowed { 1 } else { 0 };
        }
        if !out_widescreen.is_null() {
            *out_widescreen = if cfg.widescreen { 1 } else { 0 };
        }
        if !out_sound.is_null() {
            *out_sound = if cfg.enable_sound { 1 } else { 0 };
        }
        if !out_save_pwd.is_null() {
            *out_save_pwd = if cfg.save_pwd { 1 } else { 0 };
        }
    }
    1
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_login_open(
    user: *const c_char,
    pass: *const c_char,
    server: *const c_char,
    save_pwd: i32,
    windowed: i32,
    widescreen: i32,
    enable_sound: i32,
) {
    let u = unsafe { read_cstr_lossy(user) };
    let p = unsafe { read_cstr_lossy(pass) };
    let s = unsafe { read_cstr_lossy(server) };
    if let Ok(mut st) = login_cell().lock() {
        st.open(&u, &p, &s, save_pwd != 0, windowed != 0, widescreen != 0, enable_sound != 0);
    }
}

#[no_mangle]
pub extern "C" fn hd_login_active() -> i32 {
    if let Ok(st) = login_cell().lock() {
        if st.active {
            return 1;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn hd_login_result() -> i32 {
    if let Ok(st) = login_cell().lock() {
        return st.result;
    }
    -1
}

#[no_mangle]
pub extern "C" fn hd_login_poll_actions(out_toggle_fs: *mut i32, out_toggle_wide: *mut i32) {
    if let Ok(mut st) = login_cell().lock() {
        unsafe {
            if !out_toggle_fs.is_null() {
                *out_toggle_fs = if st.pending_toggle_fullscreen { 1 } else { 0 };
            }
            if !out_toggle_wide.is_null() {
                *out_toggle_wide = if st.pending_toggle_widescreen { 1 } else { 0 };
            }
        }
        st.pending_toggle_fullscreen = false;
        st.pending_toggle_widescreen = false;
    }
}

#[no_mangle]
pub extern "C" fn hd_login_sync_display(windowed: i32, widescreen: i32) {
    if let Ok(mut st) = login_cell().lock() {
        st.windowed = windowed != 0;
        st.widescreen = widescreen != 0;
    }
}

#[no_mangle]
pub extern "C" fn hd_login_mouse(lx: i32, ly: i32, event: i32) {
    let (log_w, log_h) = if let Ok(guard) = ren_cell().lock() {
        if let Some(r) = guard.as_ref() {
            r.logical_size()
        } else {
            (1066.0, 600.0)
        }
    } else {
        (1066.0, 600.0)
    };
    if let Ok(mut st) = login_cell().lock() {
        if st.active {
            st.handle_mouse(lx as f32, ly as f32, event, log_w, log_h);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_login_key(vk: u32, shift: i32, ctrl: i32) {
    if let Ok(mut st) = login_cell().lock() {
        if st.active {
            st.handle_key(vk, shift != 0, ctrl != 0);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_login_char(ch: u32) {
    if let Ok(mut st) = login_cell().lock() {
        if st.active {
            st.handle_char(ch);
        }
    }
}

#[no_mangle]
pub extern "C" fn hd_login_render_frame() {
    let st_guard = login_cell().lock();
    let Ok(st) = st_guard else {
        return;
    };
    if let Ok(mut guard) = ren_cell().lock() {
        if let Some(r) = guard.as_mut() {
            unsafe { r.render_login_frame(&st) };
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn hd_login_get_result(
    out_user: *mut c_char,
    user_cap: i32,
    out_pass: *mut c_char,
    pass_cap: i32,
    out_host: *mut c_char,
    host_cap: i32,
    out_port: *mut i32,
    out_save_pwd: *mut i32,
    out_windowed: *mut i32,
    out_widescreen: *mut i32,
    out_sound: *mut i32,
) {
    if let Ok(st) = login_cell().lock() {
        let (host, port) = st.split_server();
        unsafe {
            copy_cstr_out(out_user, user_cap, &st.username);
            copy_cstr_out(out_pass, pass_cap, &st.password);
            copy_cstr_out(out_host, host_cap, &host);
            if !out_port.is_null() {
                *out_port = port;
            }
            if !out_save_pwd.is_null() {
                *out_save_pwd = if st.save_pwd { 1 } else { 0 };
            }
            if !out_windowed.is_null() {
                *out_windowed = if st.windowed { 1 } else { 0 };
            }
            if !out_widescreen.is_null() {
                *out_widescreen = if st.widescreen { 1 } else { 0 };
            }
            if !out_sound.is_null() {
                *out_sound = if st.enable_sound { 1 } else { 0 };
            }
        }
    }
}

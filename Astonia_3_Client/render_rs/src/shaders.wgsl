// ============================================================================
// Astonia 3 Next-Gen Rust wgpu + WGSL Pipeline (Hot-Reloadable via Ctrl+R!)
//   0a. GPU Compute Particles & Roof-Aware Weather (cs_particles, 4,096 slots)
//       - Wall-bounce collisions against 73x73 t_rt_grid + rain/snow/ash/sparks
//   0b. 2.5D GPU Path Tracer (fs_rt_gi) -> 146x146 Rgba16Float Ping-Pong HDR GI
//       - 24 stratified 360-deg rays/texel + multi-bounce wall reflection + RT-AO
//   1.  World HDR Pass (vs_quad / fs_quad) -> Rgba16Float HDR Target
//       - 2.5D Auto-Generated Sobel Normal Maps & Directional Specular/Diffuse
//       - Dynamic 24h Rotating Sun & Moon Ray-Traced Shadows through t_rt_grid
//       - Up to 64 Colored Dynamic Point Lights with 14-step Ray-Traced Shadows
//       - Multi-Bounce Path-Traced GI + RT-AO + Moonlit Color Preservation
//       - Optional GPU Edge-Aware Upscaler + Interactive Target Rim-Outlines
//       - Animated Water/Underwater Caustics, Lava, HDR Lightning & Magic Rings
//   2.  World FX Pass (Planar Water Reflections + Volumetric Fog/God-Rays +
//       Single-Draw Instanced 4,096 GPU Compute Particles)
//   3.  World Post Pass (Heat-Haze & Shockwave Refraction + Tilt-Shift HD-2D
//       Depth-of-Field Bokeh + Time-of-Day Grading + Combat Status + Debug Views)
//   4.  4-Level Dual-Kawase HDR Bloom Pyramid + Frosted-Glass UI Downsample
//   5.  Native-Res HUD Pass (Frosted-Glass F12 Panel, Minimap, Crisp Unit Bars)
//   6.  Final Composite (AMD FidelityFX CAS + Dual-Kawase Bloom + ACES/HDR10)
// ============================================================================

struct PointLight {
    pos_radius: vec4<f32>,   // xy = pixel coords in HDR target, z = radius in px, w = intensity
    color_pad: vec4<f32>,    // rgb = linear light tint, w = unused
};

struct SceneUniforms {
    screen_size: vec2<f32>,  // width, height in px
    time_sec: f32,           // elapsed seconds for animations
    light_count: u32,        // active dynamic point lights (0..64)
    ambient_tint: vec4<f32>, // rgb = night/atmosphere shadow tint, w = point_light_strength (0..2)
    extra: vec4<f32>,        // x = bloom_emissive_boost, y = water_fx_enabled, z = rt_gi_strength, w = frame_index
    vp_rect: vec4<f32>,      // dst_x, dst_y, dst_w, dst_h (px)
    cam_iso: vec4<f32>,      // log_w, log_h, world_x_offset + cam_sub_x, cam_sub_y
    cam_zoom: vec4<f32>,     // zoom, pivot_x, pivot_y, 0.0
    map_origin: vec4<f32>,   // mapoffx+mapaddx, mapoffy+mapaddy, rt_grid_w, rt_grid_h
    rt_reproj: vec4<f32>,    // tile_dx, tile_dy, rt_ao_strength, rt_shadow_strength
    env_sun: vec4<f32>,      // sun_dir_x, sun_dir_y (tile space), sun_strength, is_indoor
    sun_color: vec4<f32>,    // rgb = directional sun/moon tint, w = hour (0..24)
    fx_ctrl: vec4<f32>,      // x = normal_strength, y = fog_strength, z = gpu_upscale_str, w = debug_view_mode
    world_cam: vec4<f32>,    // cam_world_x, cam_world_y, shake_px_x, shake_px_y
    lights: array<PointLight, 64>,
};

struct QuadVertexIn {
    @location(0) pos: vec2<f32>,       // NDC (-1..1)
    @location(1) uv: vec2<f32>,        // Texture UV
    @location(2) color: vec4<f32>,     // RGBA tint
    @location(3) params: vec4<f32>,    // x=emissive, y=mode (0..8), z=highlight_kind (0..4), w=is_world
};

struct QuadVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
};

@group(0) @binding(0) var t_sprite: texture_2d<f32>;
@group(0) @binding(1) var s_sprite: sampler;

@group(1) @binding(0) var<uniform> scene: SceneUniforms;
@group(1) @binding(1) var t_scene_rt_grid: texture_2d<f32>;
@group(1) @binding(2) var t_scene_rt_gi: texture_2d<f32>;
@group(1) @binding(3) var s_scene_lin: sampler;
@group(1) @binding(4) var s_scene_near: sampler;
@group(1) @binding(5) var t_scene_frosted: texture_2d<f32>;

// ============================================================================
// Shared Math & Tile-Space Helpers
// ============================================================================

fn screen_to_tile_with(
    px: vec2<f32>,
    vp_rect: vec4<f32>,
    cam_iso: vec4<f32>,
    cam_zoom: vec4<f32>,
    map_origin: vec4<f32>,
) -> vec2<f32> {
    let vp_size = max(vp_rect.zw, vec2<f32>(1.0, 1.0));
    let lx_drawn = (px.x - vp_rect.x) * (cam_iso.x / vp_size.x);
    let ly_drawn = (px.y - vp_rect.y) * (cam_iso.y / vp_size.y);

    let inv_z = 1.0 / max(cam_zoom.x, 0.1);
    let scrx = cam_zoom.y + (lx_drawn - cam_zoom.y) * inv_z - cam_iso.z;
    let scry = cam_zoom.z + (ly_drawn - cam_zoom.z) * inv_z - cam_iso.w;

    let rx = (scrx - map_origin.x) * 0.05;          // / 20.0 (FDX/2)
    let ry = (scry - map_origin.y + 10.0) * 0.10;   // / 10.0 (FDY/2)
    return vec2<f32>(0.5 * (ry + rx), 0.5 * (ry - rx));
}

fn screen_to_tile(px: vec2<f32>) -> vec2<f32> {
    return screen_to_tile_with(px, scene.vp_rect, scene.cam_iso, scene.cam_zoom, scene.map_origin);
}

// 14-step tile-space shadow ray with soft penumbra & front-face wall exemption
fn trace_shadow_ray(frag_tile: vec2<f32>, light_tile: vec2<f32>) -> f32 {
    let grid_sz = max(scene.map_origin.zw, vec2<f32>(1.0, 1.0));
    let delta = light_tile - frag_tile;
    let dist = length(delta);
    if (dist < 0.85) {
        return 1.0;
    }

    let start_cell = floor(frag_tile);
    let end_cell = floor(light_tile);
    var vis = 1.0;
    let steps = 14;

    for (var s: i32 = 1; s < steps; s = s + 1) {
        let t = f32(s) / f32(steps);
        let p = frag_tile + delta * t;
        let cell = floor(p);
        if (all(cell == start_cell) || all(cell == end_cell)) {
            continue;
        }
        let uv = p / grid_sz;
        if (uv.x <= 0.005 || uv.x >= 0.995 || uv.y <= 0.005 || uv.y >= 0.995) {
            continue;
        }
        let occ = textureSampleLevel(t_scene_rt_grid, s_scene_near, uv, 0.0).a;
        if (occ > 0.5) {
            vis = vis * mix(0.28, 0.52, t);
            if (vis < 0.06) {
                return 0.06;
            }
        }
    }
    return vis;
}

// Directional sun/moon shadow march through t_rt_grid (for rotating day/night shadows)
fn trace_directional_shadow(frag_tile: vec2<f32>, sun_dir: vec2<f32>) -> f32 {
    let grid_sz = max(scene.map_origin.zw, vec2<f32>(1.0, 1.0));
    let start_cell = floor(frag_tile);
    var vis = 1.0;
    for (var s: i32 = 1; s <= 10; s = s + 1) {
        let dist = f32(s) * 0.65;
        let p = frag_tile + sun_dir * dist;
        let cell = floor(p);
        if (all(cell == start_cell)) {
            continue;
        }
        let uv = p / grid_sz;
        if (uv.x <= 0.005 || uv.x >= 0.995 || uv.y <= 0.005 || uv.y >= 0.995) {
            break;
        }
        let occ = textureSampleLevel(t_scene_rt_grid, s_scene_near, uv, 0.0).a;
        if (occ > 0.5) {
            // Distance-softened directional shadow penumbra
            let softness = clamp(dist / 6.5, 0.0, 1.0);
            vis = vis * mix(0.45, 0.72, softness);
            if (vis < 0.25) {
                return 0.25;
            }
        }
    }
    return vis;
}

// Smooth 2D value noise + FBM for volumetric ground mist & frost
fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * d);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm3(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var amp = 0.52;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        v += amp * value_noise(p);
        p = p * 2.03 + vec2<f32>(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

// GPU-side edge-aware subpixel upscaling filter (sharpens pixel/sprite diagonals in WGSL)
fn sample_sprite_upscaled(uv: vec2<f32>, strength: f32) -> vec4<f32> {
    let base = textureSampleLevel(t_sprite, s_sprite, uv, 0.0);
    if (strength <= 0.01) {
        return base;
    }
    let dims = vec2<f32>(textureDimensions(t_sprite, 0));
    let inv = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let n = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(0.0, -inv.y), 0.0);
    let s = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(0.0,  inv.y), 0.0);
    let w = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(-inv.x, 0.0), 0.0);
    let e = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>( inv.x, 0.0), 0.0);

    let mn = min(base.rgb, min(min(n.rgb, s.rgb), min(w.rgb, e.rgb)));
    let mx = max(base.rgb, max(max(n.rgb, s.rgb), max(w.rgb, e.rgb)));
    let avg = (n.rgb + s.rgb + w.rgb + e.rgb) * 0.25;
    let detail = base.rgb - avg;
    // Edge-guided contrast lift without ringing outside local min/max
    let sharp = clamp(base.rgb + detail * (0.85 * strength), mn * 0.92, mx * 1.06);
    // Crisp alpha silhouette edge tightening
    let a_sharp = clamp(base.a + (base.a - 0.5) * (0.28 * strength), 0.0, 1.0);
    return vec4<f32>(sharp, mix(base.a, a_sharp, step(0.05, base.a)));
}

// Auto-generate 2.5D tangent-space surface normal from sprite luminance Sobel gradient
fn estimate_sprite_normal(uv: vec2<f32>, strength: f32) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(t_sprite, 0));
    let inv = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);

    let c_l = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(-inv.x, 0.0), 0.0);
    let c_r = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>( inv.x, 0.0), 0.0);
    let c_u = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(0.0, -inv.y), 0.0);
    let c_d = textureSampleLevel(t_sprite, s_sprite, uv + vec2<f32>(0.0,  inv.y), 0.0);

    let hl = dot(c_l.rgb, luma_w) * c_l.a;
    let hr = dot(c_r.rgb, luma_w) * c_r.a;
    let hu = dot(c_u.rgb, luma_w) * c_u.a;
    let hd = dot(c_d.rgb, luma_w) * c_d.a;

    let dx = (hl - hr) * (2.8 * strength);
    let dy = (hu - hd) * (2.8 * strength);
    return normalize(vec3<f32>(dx, dy, 1.0));
}

// ============================================================================
// Pass 1 & 5: Main World & HUD Batched Quad Shader
// ============================================================================

@vertex
fn vs_quad(in: QuadVertexIn) -> QuadVertexOut {
    var out: QuadVertexOut;
    var p = in.pos;
    // Apply micro camera shake to world quads only
    if (in.params.w > 0.5) {
        let shake_ndc = (scene.world_cam.zw / max(scene.screen_size, vec2<f32>(1.0))) * 2.0;
        p = p + vec2<f32>(shake_ndc.x, -shake_ndc.y);
    }
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    out.params = in.params;
    return out;
}

@fragment
fn fs_quad(in: QuadVertexOut) -> @location(0) vec4<f32> {
    let mode = i32(in.params.y + 0.5);

    // Mode 1: Soft elliptical contact shadow under characters/NPCs/items
    if (mode == 1) {
        let d = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r2 = dot(d, d);
        if (r2 >= 1.0) {
            discard;
        }
        let falloff = exp(-r2 * 2.8) * (1.0 - r2);
        return vec4<f32>(0.0, 0.0, 0.0, falloff * in.color.a);
    }

    // Mode 2: Soft glowing radial orb/particle
    if (mode == 2) {
        let d = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r2 = dot(d, d);
        if (r2 >= 1.0) {
            discard;
        }
        let core = exp(-r2 * 4.5);
        let halo = (1.0 - r2) * (1.0 - r2) * 0.45;
        let intensity = (core + halo) * (1.0 + in.params.x);
        return vec4<f32>(in.color.rgb * intensity, (core + halo) * in.color.a);
    }

    // Mode 6: HDR Procedural Lightning / Magic Beam segment
    if (mode == 6) {
        let dist = abs(in.uv.y - 0.5) * 2.0;
        if (dist >= 1.0) {
            discard;
        }
        let edge_fade = smoothstep(0.0, 0.08, in.uv.x) * smoothstep(1.0, 0.92, in.uv.x);
        let core = exp(-dist * dist * 14.0);
        let glow = (1.0 - dist) * (1.0 - dist) * 0.65;
        let flicker = 0.88 + 0.24 * sin(scene.time_sec * 48.0 + in.uv.x * 18.0);
        let rgb = mix(in.color.rgb, vec3<f32>(1.0, 1.0, 1.0), core * 0.82)
            * (1.0 + core * 1.45 + glow * 0.7) * flicker;
        return vec4<f32>(rgb * edge_fade, (core + glow) * in.color.a * edge_fade);
    }

    // Mode 7: HDR Magic Pulse Ring
    if (mode == 7) {
        let d = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r = length(d);
        if (r > 1.0) {
            discard;
        }
        let ring = exp(-pow((r - 0.82) * 11.0, 2.0));
        let inner = exp(-pow((r - 0.66) * 14.0, 2.0)) * 0.45;
        let pulse = 0.85 + 0.15 * sin(scene.time_sec * 10.0 + atan2(d.y, d.x) * 6.0);
        let energy = (ring + inner) * pulse;
        if (energy < 0.01) {
            discard;
        }
        let rgb = mix(in.color.rgb, vec3<f32>(1.0, 0.98, 0.92), ring * 0.55) * (1.2 + in.params.x * 0.6);
        return vec4<f32>(rgb * energy, energy * in.color.a);
    }

    // Mode 8: Frosted-Glass UI Panel Backdrop (samples downsampled blurred world!)
    if (mode == 8) {
        let screen_uv = clamp(in.clip_pos.xy / max(scene.screen_size, vec2<f32>(1.0)), vec2<f32>(0.002), vec2<f32>(0.998));
        let frost = textureSampleLevel(t_scene_frosted, s_scene_lin, screen_uv, 0.0).rgb;
        let luma = dot(frost, vec3<f32>(0.2126, 0.7152, 0.0722));
        let desat = mix(frost, vec3<f32>(luma), 0.30);
        // Subtle top-to-bottom glass specular sheen
        let sheen = smoothstep(0.35, 0.0, in.uv.y) * 0.06;
        let tinted = mix(desat * 0.55, in.color.rgb, clamp(in.color.a, 0.35, 0.92)) + vec3<f32>(sheen);
        return vec4<f32>(tinted, 0.96);
    }

    // Animated UV offset for water (mode 3) or underwater caustics (mode 4)
    var sample_uv = in.uv;
    let t = scene.time_sec;
    if (scene.extra.y > 0.5 && (mode == 3 || mode == 4)) {
        let px = in.clip_pos.xy;
        let wave_x = sin(px.y * 0.08 + t * 2.6 + px.x * 0.02) * 0.008;
        let wave_y = cos(px.x * 0.07 + t * 2.1 - px.y * 0.02) * 0.006;
        let amp = select(0.55, 1.0, mode == 3);
        sample_uv = clamp(sample_uv + vec2<f32>(wave_x, wave_y) * amp, vec2<f32>(0.001), vec2<f32>(0.999));
    }

    let is_world = in.params.w > 0.5;
    let up_str = select(0.0, scene.fx_ctrl.z, is_world && mode == 0);
    let tex = sample_sprite_upscaled(sample_uv, up_str);
    let col = tex * in.color;

    // Interactive shader rim-outline around hovered/lootable/interactive world sprites
    let hl_kind = i32(in.params.z + 0.5);
    if (is_world && hl_kind > 0 && col.a <= 0.12) {
        let dims = vec2<f32>(textureDimensions(t_sprite, 0));
        let inv = vec2<f32>(1.25) / max(dims, vec2<f32>(1.0));
        let a_n = textureSampleLevel(t_sprite, s_sprite, sample_uv + vec2<f32>(0.0, -inv.y), 0.0).a;
        let a_s = textureSampleLevel(t_sprite, s_sprite, sample_uv + vec2<f32>(0.0,  inv.y), 0.0).a;
        let a_w = textureSampleLevel(t_sprite, s_sprite, sample_uv + vec2<f32>(-inv.x, 0.0), 0.0).a;
        let a_e = textureSampleLevel(t_sprite, s_sprite, sample_uv + vec2<f32>( inv.x, 0.0), 0.0).a;
        let nbr = max(max(a_n, a_s), max(a_w, a_e));
        if (nbr > 0.35) {
            let pulse = 0.85 + 0.20 * sin(t * 6.0);
            var rim_col = vec3<f32>(1.0, 0.82, 0.25); // 1 = Gold loot/interact
            if (hl_kind == 2) {
                rim_col = vec3<f32>(1.0, 0.24, 0.20); // 2 = Crimson enemy target
            } else if (hl_kind == 3) {
                rim_col = vec3<f32>(0.32, 0.86, 1.0); // 3 = Cyan friendly / quest
            } else if (hl_kind == 4) {
                rim_col = vec3<f32>(0.36, 1.0, 0.52); // 4 = Emerald usable object
            }
            return vec4<f32>(rim_col * (1.25 * pulse), nbr * 0.92);
        }
    }

    if (col.a <= 0.002) {
        discard;
    }

    let src_rgb = col.rgb;
    var rgb = src_rgb;

    if (is_world) {
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let norm_str = scene.fx_ctrl.x;
        let surf_n = select(vec3<f32>(0.0, 0.0, 1.0), estimate_sprite_normal(sample_uv, norm_str), norm_str > 0.01);

        // Debug View 4: Auto-Generated 2.5D Tangent-Space Normals
        if (i32(scene.fx_ctrl.w + 0.5) == 4) {
            return vec4<f32>(surf_n * 0.5 + vec3<f32>(0.5), col.a);
        }

        // Rich moonlit shadow color preservation on very dark tiles
        let shadow_factor = smoothstep(0.32, 0.02, luma) * smoothstep(0.0, 0.015, luma);
        if (shadow_factor > 0.001) {
            let chroma = rgb - vec3<f32>(luma);
            let boosted = vec3<f32>(luma) + chroma * (1.0 + 0.35 * shadow_factor);
            rgb = mix(rgb, boosted * scene.ambient_tint.rgb, shadow_factor * 0.55);
        }

        // Animated water specular shimmer (mode 3)
        if (scene.extra.y > 0.5 && mode == 3) {
            let px = in.clip_pos.xy;
            let caustic = sin(px.x * 0.11 + t * 2.3) * sin(px.y * 0.14 - t * 1.9);
            let spec = smoothstep(0.55, 0.98, caustic) * 0.18;
            rgb = rgb + vec3<f32>(0.45, 0.78, 1.0) * spec;
        }

        // Underwater caustic bands (mode 4)
        if (scene.extra.y > 0.5 && mode == 4) {
            let px = in.clip_pos.xy;
            let c1 = sin(px.x * 0.055 + px.y * 0.04 + t * 1.8);
            let c2 = cos(px.x * 0.04 - px.y * 0.06 - t * 1.4);
            let caustic = smoothstep(0.35, 1.0, (c1 * c2 + 1.0) * 0.5) * 0.10;
            rgb = rgb * vec3<f32>(0.88, 0.96, 1.06) + vec3<f32>(0.15, 0.55, 0.75) * caustic;
        }

        // Pulsing lava glow (mode 5)
        if (scene.extra.y > 0.5 && mode == 5) {
            let pulse = 0.90 + 0.20 * sin(t * 2.8 + in.clip_pos.x * 0.03 + in.clip_pos.y * 0.03);
            let hot = smoothstep(0.30, 0.85, rgb.r);
            rgb = rgb * mix(1.0, pulse * 1.16, hot);
        }

        let frag_px = in.clip_pos.xy;
        let frag_tile = screen_to_tile(frag_px);
        let grid_sz = max(scene.map_origin.zw, vec2<f32>(1.0, 1.0));
        let rt_str = scene.extra.z;
        let rt_shadow_str = scene.rt_reproj.w;

        // 1. Dynamic 24h Rotating Sun & Moon Directional Shadows + Normal Shading (outdoors)
        var sun_shadow = 1.0;
        var sun_spec = vec3<f32>(0.0);
        if (scene.env_sun.z > 0.01 && scene.env_sun.w < 0.5 && luma > 0.003) {
            let sun_dir = scene.env_sun.xy;
            if (rt_shadow_str > 0.01) {
                let dvis = trace_directional_shadow(frag_tile, sun_dir);
                sun_shadow = mix(1.0, dvis, scene.env_sun.z * rt_shadow_str);
            }
            if (norm_str > 0.01) {
                let l_vec = normalize(vec3<f32>(sun_dir.x - sun_dir.y, (sun_dir.x + sun_dir.y) * 0.5, 0.85));
                let ndl = clamp(dot(surf_n, l_vec), 0.35, 1.25);
                let h_vec = normalize(l_vec + vec3<f32>(0.0, 0.0, 1.0));
                let spec = pow(max(dot(surf_n, h_vec), 0.0), 18.0) * (0.14 * norm_str) * sun_shadow;
                rgb = rgb * mix(1.0, ndl, 0.45 * norm_str);
                sun_spec = scene.sun_color.rgb * spec * scene.env_sun.z;
            }
        }

        // 2. Dynamic colored 2D point lights with real-time Ray-Traced Shadows + 2.5D Normals
        var direct_light = vec3<f32>(0.0);
        var spec_accum = vec3<f32>(0.0);
        let light_str = scene.ambient_tint.w;
        if (light_str > 0.001 && scene.light_count > 0u && luma > 0.003) {
            var light_accum = vec3<f32>(0.0);
            let count = min(scene.light_count, 64u);
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                let l = scene.lights[i];
                let d = frag_px - l.pos_radius.xy;
                let r = max(l.pos_radius.z, 1.0);
                // Isometric ellipse compression: ground plane is 2:1 (FDX=40, FDY=20)
                let dist_sq = (d.x * d.x) / (r * r) + (d.y * d.y) / (r * r * 0.52);
                if (dist_sq < 1.0) {
                    let atten = (1.0 - dist_sq);
                    var smooth_atten = atten * atten;
                    if (rt_shadow_str > 0.001) {
                        let light_tile = screen_to_tile(l.pos_radius.xy);
                        let vis = trace_shadow_ray(frag_tile, light_tile);
                        smooth_atten = smooth_atten * mix(1.0, vis, rt_shadow_str);
                    }
                    var ndl = 1.0;
                    if (norm_str > 0.01) {
                        let l_dir = normalize(vec3<f32>(-d.x / r, -d.y / r, 0.55));
                        ndl = mix(1.0, clamp(dot(surf_n, l_dir) * 1.15, 0.35, 1.35), 0.72 * norm_str);
                        let h_vec = normalize(l_dir + vec3<f32>(0.0, 0.0, 1.0));
                        let sp = pow(max(dot(surf_n, h_vec), 0.0), 22.0) * (0.24 * norm_str);
                        spec_accum += l.color_pad.rgb * (sp * smooth_atten * l.pos_radius.w);
                    }
                    light_accum = light_accum + l.color_pad.rgb * (smooth_atten * l.pos_radius.w * ndl);
                }
            }
            let comp_direct = light_accum / (vec3<f32>(1.0) + light_accum * 0.45);
            direct_light = comp_direct * (light_str * 1.05);
        }

        // 3. Multi-Bounce Path-Traced Global Illumination + Ray-Traced Ambient Occlusion
        var ao = 1.0;
        var indirect_light = vec3<f32>(0.0);
        if (rt_str > 0.001 && luma > 0.003) {
            let gi_uv = clamp(frag_tile / grid_sz, vec2<f32>(0.005), vec2<f32>(0.995));
            let gi = textureSampleLevel(t_scene_rt_gi, s_scene_lin, gi_uv, 0.0);
            ao = mix(1.0, 0.76 + 0.24 * clamp(gi.a, 0.0, 1.0), scene.rt_reproj.z);
            let raw_bounce = gi.rgb * rt_str;
            let comp_bounce = raw_bounce / (vec3<f32>(1.0) + raw_bounce * 0.55);
            indirect_light = comp_bounce * 0.75;
        }

        // Combine direct + indirect light additively (no quadratic blowouts!) + metallic specular glint
        let total_light = direct_light + indirect_light;
        let fill_mask = smoothstep(0.0, 0.08, luma);
        let spec_mask = smoothstep(0.18, 0.72, luma);
        let comp_spec = (spec_accum + sun_spec) / (vec3<f32>(1.0) + (spec_accum + sun_spec));
        rgb = rgb * ao * sun_shadow * (vec3<f32>(1.0) + total_light)
            + (direct_light * 0.05 + indirect_light * 0.055) * fill_mask
            + comp_spec * (spec_mask * 0.42);

        // Selective HDR emissive lift on genuinely bright, saturated spells, flames & glowing runes
        if (in.params.x > 0.0) {
            let max_c = max(src_rgb.r, max(src_rgb.g, src_rgb.b));
            let min_c = min(src_rgb.r, min(src_rgb.g, src_rgb.b));
            let sat = (max_c - min_c) / max(max_c, 0.001);
            let l2 = dot(src_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let sat_gate = select(smoothstep(0.32, 0.75, sat), 0.45 + 0.55 * sat, in.params.x > 0.95);
            let glow_mask = smoothstep(0.72, 0.98, max_c) * sat_gate * smoothstep(0.36, 0.80, l2);
            rgb = rgb + src_rgb * (glow_mask * in.params.x * scene.extra.x * 0.48);
        }
    }

    return vec4<f32>(rgb, col.a);
}

// ============================================================================
// Pass 2a: Real-Time Planar Water Reflections (draws over water_quads)
// ============================================================================

@fragment
fn fs_water_reflect(in: QuadVertexOut) -> @location(0) vec4<f32> {
    let mask = textureSampleLevel(t_sprite, s_sprite, in.uv, 0.0);
    if (mask.a <= 0.15) {
        discard;
    }

    let t = scene.time_sec;
    let px = in.clip_pos.xy;
    let screen_uv = px / max(scene.screen_size, vec2<f32>(1.0));

    // Animated water ripple normal offset
    let rip_x = sin(px.y * 0.16 + t * 3.1 + px.x * 0.04) * 0.0065
        + cos(px.x * 0.09 - t * 2.2) * 0.003;
    let rip_y = cos(px.x * 0.13 - t * 2.5 + px.y * 0.03) * 0.005;

    // Sample vertically above the water tile in world_snap_tex (t_scene_frosted binding)
    // to mirror nearby characters, torches, walls, and spells onto the ripples!
    let local_y = clamp(in.uv.y, 0.0, 1.0);
    let mirror_lift = (0.045 + local_y * 0.065) * clamp(scene.cam_zoom.x, 0.75, 2.0);
    let refl_uv = clamp(
        vec2<f32>(screen_uv.x + rip_x, screen_uv.y - mirror_lift + rip_y),
        vec2<f32>(0.004),
        vec2<f32>(0.996),
    );
    let refl_col = textureSampleLevel(t_scene_frosted, s_scene_lin, refl_uv, 0.0).rgb;

    // Also pull subtle colored bounce radiance from RT-GI so torches/crystals shimmer across ripples
    let frag_tile = screen_to_tile(px);
    let grid_sz = max(scene.map_origin.zw, vec2<f32>(1.0, 1.0));
    let gi_uv = clamp(frag_tile / grid_sz, vec2<f32>(0.005), vec2<f32>(0.995));
    let gi_glow = textureSampleLevel(t_scene_rt_gi, s_scene_lin, gi_uv, 0.0).rgb;

    let sky_tint = select(vec3<f32>(0.10, 0.18, 0.28), vec3<f32>(0.05, 0.09, 0.15), scene.env_sun.w > 0.5);
    let fresnel = 0.22 + 0.20 * local_y;
    let combined = (refl_col * 0.82 + gi_glow * 0.35 + sky_tint * 0.25);
    return vec4<f32>(combined, fresnel * mask.a);
}

// ============================================================================
// Fullscreen Triangle Vertex Shader (shared by RTGI, Fog, WorldPost, Bloom, Composite)
// ============================================================================

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FsOut {
    var out: FsOut;
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// ============================================================================
// Pass 0a: GPU Compute Particle & Roof-Aware Weather Engine (4,096 slots)
// ============================================================================

struct GpuParticle {
    pos_vel: vec4<f32>,   // xy = world iso px (wx, wy), zw = vel (vx, vy)
    color: vec4<f32>,     // rgb, a = base alpha
    life_size: vec4<f32>, // x = age, y = life (<=0 dead), z = size px, w = emissive
    flags: vec4<f32>,     // x = kind (0=glow/spark, 1=rain, 2=snow, 3=ash, 4=splash), y = phase, z = bounce, w = seed
};

struct ParticleSimUniforms {
    cam_dt: vec4<f32>,       // cam_wx, cam_wy, dt, time_sec
    view_env: vec4<f32>,     // log_w, log_h, is_indoor, is_night
    weather_cfg: vec4<f32>,  // weather_mode (0=off,1=rain,2=snow,3=ash), intensity, particles_enabled, frame_seed
    grid_origin: vec4<f32>,  // map_ox, map_oy, rt_grid_w, rt_grid_h
    cam_iso_zoom: vec4<f32>, // world_x_offset + cam_sub_x, cam_sub_y, zoom, pivot_x
    vp_rect: vec4<f32>,      // dst_x, dst_y, dst_w, dst_h
    extra: vec4<f32>,        // pivot_y, screen_w, screen_h, wind_x
};

@group(0) @binding(0) var<storage, read_write> p_buf: array<GpuParticle>;
@group(0) @binding(1) var<uniform> p_sim: ParticleSimUniforms;
@group(0) @binding(2) var t_p_rt_grid: texture_2d<f32>;
@group(0) @binding(3) var s_p_near: sampler;

fn pcg_hash(v_in: u32) -> f32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) / 4294967295.0;
}

fn world_px_to_tile(wx: f32, wy: f32) -> vec2<f32> {
    let lx = wx - p_sim.cam_dt.x + p_sim.cam_iso_zoom.w;
    let ly = wy - p_sim.cam_dt.y + p_sim.extra.x;
    let scrx = lx - p_sim.cam_iso_zoom.x;
    let scry = ly - p_sim.cam_iso_zoom.y;
    let rx = (scrx - p_sim.grid_origin.x) * 0.05;
    let ry = (scry - p_sim.grid_origin.y + 10.0) * 0.10;
    return vec2<f32>(0.5 * (ry + rx), 0.5 * (ry - rx));
}

fn sample_wall_occ(tile: vec2<f32>) -> f32 {
    let grid_sz = max(p_sim.grid_origin.zw, vec2<f32>(1.0, 1.0));
    let uv = tile / grid_sz;
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return 0.0;
    }
    return textureSampleLevel(t_p_rt_grid, s_p_near, uv, 0.0).a;
}

@compute @workgroup_size(64)
fn cs_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&p_buf)) {
        return;
    }

    var p = p_buf[idx];
    let dt = clamp(p_sim.cam_dt.z, 0.0, 0.05);
    let cam_wx = p_sim.cam_dt.x;
    let cam_wy = p_sim.cam_dt.y;
    let log_w = p_sim.view_env.x;
    let log_h = p_sim.view_env.y;
    let is_indoor = p_sim.view_env.z > 0.5;
    let is_night = p_sim.view_env.w > 0.5;
    let weather_mode = i32(p_sim.weather_cfg.x + 0.5);
    let weather_int = p_sim.weather_cfg.y;
    let parts_on = p_sim.weather_cfg.z > 0.5;
    let frame_seed = u32(p_sim.weather_cfg.w);

    if (p.life_size.y > 0.0) {
        let age = p.life_size.x + dt;
        let kind = i32(p.flags.x + 0.5);
        if (age >= p.life_size.y
            || abs(p.pos_vel.x - cam_wx) > log_w * 0.92
            || abs(p.pos_vel.y - cam_wy) > log_h * 0.92)
        {
            p.life_size.y = 0.0;
        } else {
            var wx = p.pos_vel.x + p.pos_vel.z * dt;
            var wy = p.pos_vel.y + p.pos_vel.w * dt;
            var vx = p.pos_vel.z;
            var vy = p.pos_vel.w;

            if (kind == 0) {
                // Organic curl drift + slight gravity for bouncing sparks
                if (p.flags.z > 0.5) {
                    vy += 42.0 * dt;
                    let next_tile = world_px_to_tile(wx, wy);
                    if (sample_wall_occ(next_tile) > 0.5) {
                        // Bounce off t_rt_grid wall!
                        let tx_occ = sample_wall_occ(world_px_to_tile(p.pos_vel.x + vx * dt, p.pos_vel.y));
                        if (tx_occ > 0.5) {
                            vx = -vx * 0.65;
                        } else {
                            vy = -vy * 0.65;
                        }
                        wx = p.pos_vel.x + vx * dt;
                        wy = p.pos_vel.y + vy * dt;
                    }
                } else {
                    vx += sin(age * 2.2 + p.flags.y) * 4.0 * dt;
                    vy += cos(age * 1.7 + p.flags.y) * 2.5 * dt;
                }
            } else if (kind == 1) {
                // Rain streak: kill or turn into ground splash ring when hitting wall/roof or end of drop
                let tile = world_px_to_tile(wx, wy);
                if (is_indoor || sample_wall_occ(tile) > 0.5) {
                    p.life_size.y = 0.0;
                } else if (age > p.life_size.y - 0.18 && p.flags.z < 0.5) {
                    // Morph rain drop into expanding ground splash ring!
                    p.flags.x = 4.0;
                    p.flags.z = 1.0;
                    p.life_size.x = 0.0;
                    p.life_size.y = 0.24;
                    p.life_size.z = 5.5;
                    p.pos_vel = vec4<f32>(wx, wy, 0.0, 0.0);
                    p.color = vec4<f32>(0.68, 0.84, 1.0, 0.42);
                    p_buf[idx] = p;
                    return;
                }
            } else if (kind == 2) {
                // Snow: gentle wind sway, vanishes indoors
                if (is_indoor) {
                    p.life_size.y = 0.0;
                } else {
                    vx = p_sim.extra.w * 0.5 + sin(age * 2.4 + p.flags.y) * 18.0;
                }
            } else if (kind == 3) {
                // Volcanic ash / embers: rising warm drift
                vx += sin(age * 2.8 + p.flags.y) * 10.0 * dt;
            }

            p.pos_vel = vec4<f32>(wx, wy, vx, vy);
            p.life_size.x = age;
        }
    }

    // Respawn dead slots in the GPU-managed pool [1024..4096)
    if (p.life_size.y <= 0.0 && idx >= 1024u) {
        let r0 = pcg_hash(idx * 1973u + frame_seed * 9277u + 17u);
        let r1 = pcg_hash(idx * 3571u + frame_seed * 4129u + 53u);
        let r2 = pcg_hash(idx * 6133u + frame_seed * 1301u + 97u);
        let r3 = pcg_hash(idx * 8191u + frame_seed * 2713u + 131u);
        let r4 = pcg_hash(idx * 2909u + frame_seed * 7919u + 211u);

        // Slots [1024..1536): Ambient dust / fireflies / dungeon embers
        if (idx < 1536u && parts_on) {
            if (r0 < dt * 0.65) {
                let wx = cam_wx + (r1 - 0.5) * log_w * 1.15;
                let wy = cam_wy - 20.0 + (r2 - 0.5) * log_h * 0.92;
                let vx = (r3 - 0.5) * 10.0;
                let vy = -2.5 - r4 * 6.5;
                let life = 3.0 + r3 * 4.2;
                var col = vec4<f32>(1.0, 0.95, 0.78, 0.24);
                var em = 0.2;
                var sz = 1.5 + r4 * 1.6;
                if (is_indoor) {
                    if (r4 < 0.26) {
                        col = vec4<f32>(1.0, 0.50, 0.16, 0.62);
                        em = 1.05;
                        sz = 1.8 + r3 * 1.6;
                    } else {
                        col = vec4<f32>(0.76, 0.72, 0.64, 0.25);
                        em = 0.0;
                    }
                } else if (is_night) {
                    col = vec4<f32>(0.76, 1.0, 0.40, 0.68);
                    em = 1.25;
                    sz = 2.0 + r4 * 2.0;
                }
                p.pos_vel = vec4<f32>(wx, wy, vx, vy);
                p.color = col;
                p.life_size = vec4<f32>(0.0, life, sz, em);
                p.flags = vec4<f32>(0.0, r1 * 6.28318, 0.0, r2);
            }
        }
        // Slots [1536..4096): Roof-aware GPU Weather (Rain / Snow / Volcanic Ash)
        else if (idx >= 1536u && weather_mode > 0 && weather_int > 0.01) {
            let allow_spawn = (!is_indoor) || (weather_mode == 3);
            if (allow_spawn && r0 < dt * (2.6 * weather_int)) {
                let wx = cam_wx + (r1 - 0.5) * log_w * 1.25;
                let wy = cam_wy + (r2 - 0.55) * log_h * 1.05;
                let tile = world_px_to_tile(wx, wy);
                let occ = sample_wall_occ(tile);
                if (occ < 0.5 || weather_mode == 3) {
                    if (weather_mode == 1) {
                        // Slanting rain streaks
                        let wind = p_sim.extra.w;
                        p.pos_vel = vec4<f32>(wx, wy - 80.0, wind - 65.0, 340.0 + r3 * 90.0);
                        p.color = vec4<f32>(0.68, 0.82, 0.98, 0.42 * weather_int);
                        p.life_size = vec4<f32>(0.0, 0.42 + r4 * 0.35, 1.3 + r3 * 0.5, 0.15);
                        p.flags = vec4<f32>(1.0, r1 * 6.28318, 0.0, r2);
                    } else if (weather_mode == 2) {
                        // Drifting snow
                        p.pos_vel = vec4<f32>(wx, wy - 40.0, p_sim.extra.w * 0.4, 38.0 + r3 * 30.0);
                        p.color = vec4<f32>(0.90, 0.95, 1.0, 0.65 * weather_int);
                        p.life_size = vec4<f32>(0.0, 2.5 + r4 * 2.5, 1.6 + r3 * 2.0, 0.10);
                        p.flags = vec4<f32>(2.0, r1 * 6.28318, 0.0, r2);
                    } else if (weather_mode == 3) {
                        // Glowing volcanic ash / embers
                        let hot = r4 < 0.38;
                        p.pos_vel = vec4<f32>(wx, wy + 20.0, (r3 - 0.35) * 28.0, -24.0 - r4 * 32.0);
                        p.color = select(
                            vec4<f32>(0.42, 0.40, 0.40, 0.50 * weather_int),
                            vec4<f32>(1.0, 0.42, 0.10, 0.78 * weather_int),
                            hot,
                        );
                        p.life_size = vec4<f32>(0.0, 2.0 + r3 * 2.8, 1.5 + r4 * 2.2, select(0.0, 1.3, hot));
                        p.flags = vec4<f32>(3.0, r1 * 6.28318, 0.0, r2);
                    }
                }
            }
        }
    }

    p_buf[idx] = p;
}

// ============================================================================
// Pass 2c: Single-Draw-Call Instanced Render for All 4,096 GPU Particles
// ============================================================================

@group(0) @binding(0) var<storage, read> p_buf_ro: array<GpuParticle>;

struct GpuPartOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) p_info: vec4<f32>, // x = kind, y = emissive, z = life_frac, w = phase
};

@vertex
fn vs_gpu_particle(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> GpuPartOut {
    var out: GpuPartOut;
    let p = p_buf_ro[iid];
    if (p.life_size.y <= 0.0) {
        out.clip_pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.p_info = vec4<f32>(0.0);
        return out;
    }

    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[vid % 6u];

    let frac = clamp(p.life_size.x / max(p.life_size.y, 0.001), 0.0, 1.0);
    let fade_in = smoothstep(0.0, 0.14, frac);
    let fade_out = 1.0 - smoothstep(0.68, 1.0, frac);
    let alpha = p.color.a * fade_in * fade_out;

    // Project world-space iso coords -> logical -> zoom -> viewport -> NDC
    let pivot_x = p_sim.cam_iso_zoom.w;
    let pivot_y = p_sim.extra.x;
    let lx_raw = p.pos_vel.x - p_sim.cam_dt.x + pivot_x;
    let ly_raw = p.pos_vel.y - p_sim.cam_dt.y + pivot_y;
    let zoom = p_sim.cam_iso_zoom.z;
    let lx = pivot_x + (lx_raw - pivot_x) * zoom;
    let ly = pivot_y + (ly_raw - pivot_y) * zoom;

    let sx = p_sim.vp_rect.x + lx * (p_sim.vp_rect.z / max(p_sim.view_env.x, 1.0));
    let sy = p_sim.vp_rect.y + ly * (p_sim.vp_rect.w / max(p_sim.view_env.y, 1.0));
    let px_scale = (p_sim.vp_rect.z / max(p_sim.view_env.x, 1.0)) * zoom;

    let kind = i32(p.flags.x + 0.5);
    var offset_px = c * (p.life_size.z * px_scale);
    if (kind == 1) {
        // Stretch raindrop along its velocity vector
        let v = p.pos_vel.zw;
        let vlen = max(length(v), 1.0);
        let dir = v / vlen;
        let perp = vec2<f32>(-dir.y, dir.x);
        let len_px = (9.0 + p.life_size.z * 4.0) * px_scale;
        let wid_px = 0.85 * px_scale;
        offset_px = dir * (c.y * len_px) + perp * (c.x * wid_px);
    } else if (kind == 4) {
        // Isometric flat elliptical splash ring (2:1 aspect)
        let r = p.life_size.z * (0.35 + frac * 1.15) * px_scale;
        offset_px = vec2<f32>(c.x * r, c.y * r * 0.52);
    }

    let final_px = vec2<f32>(sx, sy) + offset_px;
    let ndc_x = (final_px.x / max(p_sim.extra.y, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (final_px.y / max(p_sim.extra.z, 1.0)) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = c * 0.5 + vec2<f32>(0.5);
    out.color = vec4<f32>(p.color.rgb, alpha);
    out.p_info = vec4<f32>(p.flags.x, p.life_size.w, frac, p.flags.y);
    return out;
}

@fragment
fn fs_gpu_particle(in: GpuPartOut) -> @location(0) vec4<f32> {
    if (in.color.a <= 0.004) {
        discard;
    }
    let kind = i32(in.p_info.x + 0.5);
    let d = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;

    if (kind == 1) {
        // Tapered rain streak
        let across = 1.0 - abs(d.x);
        let along = smoothstep(-1.0, 0.65, d.y) * (1.0 - smoothstep(0.75, 1.0, d.y));
        let a = across * along * in.color.a;
        return vec4<f32>(in.color.rgb * 1.15, a);
    }

    let r2 = dot(d, d);
    if (r2 >= 1.0) {
        discard;
    }

    if (kind == 4) {
        // Expanding ground rain splash ring
        let r = sqrt(r2);
        let ring = exp(-pow((r - 0.78) * 7.5, 2.0));
        return vec4<f32>(in.color.rgb, ring * in.color.a * (1.0 - in.p_info.z));
    }

    // Soft glowing orb (ambient fireflies, sparks, snow, embers)
    let core = exp(-r2 * 4.5);
    let halo = (1.0 - r2) * (1.0 - r2) * 0.45;
    let intensity = (core + halo) * (1.0 + in.p_info.y);
    return vec4<f32>(in.color.rgb * intensity, (core + halo) * in.color.a);
}

// ============================================================================
// Pass 0b: 2.5D GPU Path-Traced Multi-Bounce Global Illumination (146x146 HDR)
// ============================================================================

@group(0) @binding(0) var t_rt_grid: texture_2d<f32>;
@group(0) @binding(1) var t_rt_prev: texture_2d<f32>;
@group(0) @binding(2) var s_rt_lin: sampler;
@group(0) @binding(3) var s_rt_near: sampler;
@group(0) @binding(4) var<uniform> rt_scene: SceneUniforms;

fn ign_hash(p: vec2<f32>, frame: f32) -> f32 {
    let q = p + vec2<f32>(frame * 5.588238, frame * 11.176476);
    return fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y));
}

@fragment
fn fs_rt_gi(in: FsOut) -> @location(0) vec4<f32> {
    let grid_sz = max(rt_scene.map_origin.zw, vec2<f32>(1.0, 1.0));
    let origin = in.uv * grid_sz; // continuous tile coords in 0..73
    let start_cell = floor(origin);

    let ray_count = 24;
    let max_steps = 20;
    let step_len = 0.58;
    let tau = 6.2831853;
    let jitter = ign_hash(in.pos.xy, rt_scene.extra.w);

    var rad_sum = vec3<f32>(0.0);
    var ao_sum = 0.0;

    for (var r: i32 = 0; r < ray_count; r = r + 1) {
        let ang = (f32(r) + jitter) * (tau / f32(ray_count));
        let dir = vec2<f32>(cos(ang), sin(ang));
        var ray_rad = vec3<f32>(0.0);
        var ray_ao = 1.0;
        var prev_open_uv = in.uv;
        var prev_cell = vec2<f32>(-1.0, -1.0);

        for (var s: i32 = 1; s <= max_steps; s = s + 1) {
            let dist = f32(s) * step_len;
            let p = origin + dir * dist;
            let uv = p / grid_sz;
            if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) {
                break;
            }
            let cell = floor(p);
            let cell_data = textureSampleLevel(t_rt_grid, s_rt_near, uv, 0.0);
            let falloff = 1.0 / (1.0 + dist * dist * 0.24);

            if (!all(cell == prev_cell)) {
                ray_rad = ray_rad + cell_data.rgb * (falloff * 0.42);
                prev_cell = cell;
            }

            let hit_wall = cell_data.a > 0.5 && !all(cell == start_cell);
            if (hit_wall) {
                let reproj_uv = prev_open_uv + rt_scene.rt_reproj.xy / grid_sz;
                if (reproj_uv.x > 0.005 && reproj_uv.x < 0.995 && reproj_uv.y > 0.005 && reproj_uv.y < 0.995) {
                    let bounce_gi = textureSampleLevel(t_rt_prev, s_rt_lin, reproj_uv, 0.0).rgb;
                    ray_rad = ray_rad + bounce_gi * (0.45 * falloff);
                }
                if (dist < 2.6) {
                    ray_ao = clamp(dist / 2.6, 0.15, 1.0);
                }
                break;
            }
            prev_open_uv = uv;
        }

        rad_sum = rad_sum + ray_rad;
        ao_sum = ao_sum + ray_ao;
    }

    let raw_gi = rad_sum / f32(ray_count);
    let curr_gi = raw_gi / (vec3<f32>(1.0) + raw_gi * 0.45);
    let curr_ao = ao_sum / f32(ray_count);

    let shift = rt_scene.rt_reproj.xy;
    let prev_uv = in.uv + shift / grid_sz;
    let valid_prev = abs(shift.x) <= 4.0 && abs(shift.y) <= 4.0
        && prev_uv.x > 0.005 && prev_uv.x < 0.995
        && prev_uv.y > 0.005 && prev_uv.y < 0.995;

    if (valid_prev) {
        let prev = textureSampleLevel(t_rt_prev, s_rt_lin, prev_uv, 0.0);
        let blended_rgb = mix(prev.rgb, curr_gi, 0.35);
        let blended_ao = mix(prev.a, curr_ao, 0.35);
        return vec4<f32>(min(blended_rgb, vec3<f32>(1.8)), blended_ao);
    }

    return vec4<f32>(min(curr_gi, vec3<f32>(1.8)), curr_ao);
}

// ============================================================================
// Pass 2b: World-Space Volumetric Ground Fog & Light Shafts
// ============================================================================

@group(0) @binding(0) var<uniform> fog_scene: SceneUniforms;
@group(0) @binding(1) var t_fog_rt_grid: texture_2d<f32>;
@group(0) @binding(2) var t_fog_rt_gi: texture_2d<f32>;
@group(0) @binding(3) var s_fog_lin: sampler;
@group(0) @binding(4) var s_fog_near: sampler;
@group(0) @binding(5) var t_fog_snap: texture_2d<f32>;

@fragment
fn fs_volumetric_fog(in: FsOut) -> @location(0) vec4<f32> {
    let fog_str = fog_scene.fx_ctrl.y;
    if (fog_str <= 0.005) {
        discard;
    }

    let px = in.pos.xy;
    let tile = screen_to_tile_with(px, fog_scene.vp_rect, fog_scene.cam_iso, fog_scene.cam_zoom, fog_scene.map_origin);
    let grid_sz = max(fog_scene.map_origin.zw, vec2<f32>(1.0, 1.0));
    let gi_uv = clamp(tile / grid_sz, vec2<f32>(0.005), vec2<f32>(0.995));

    // Don't fog solid black unlit void outside visible rooms
    let occ = textureSampleLevel(t_fog_rt_grid, s_fog_near, gi_uv, 0.0).a;
    if (occ > 0.5) {
        discard;
    }

    let t = fog_scene.time_sec;
    // Anchor drifting FBM mist in continuous world coordinates so it glides cleanly with the map
    let world_p = (px - fog_scene.vp_rect.xy) / max(fog_scene.vp_rect.zw, vec2<f32>(1.0)) * vec2<f32>(8.0, 4.5)
        + fog_scene.world_cam.xy * 0.0085;
    let m1 = fbm3(world_p + vec2<f32>(t * 0.06, -t * 0.035));
    let m2 = fbm3(world_p * 1.8 - vec2<f32>(t * 0.045, t * 0.05));
    let density = smoothstep(0.28, 0.88, m1 * 0.62 + m2 * 0.38);

    let gi = textureSampleLevel(t_fog_rt_gi, s_fog_lin, gi_uv, 0.0);
    let is_indoor = fog_scene.env_sun.w > 0.5;

    // Volumetric sun/moon god-ray scattering through doorways & open outdoor clearings
    var shaft = 0.0;
    if (!is_indoor && fog_scene.env_sun.z > 0.05) {
        var open_hits = 0.0;
        let sdir = fog_scene.env_sun.xy;
        for (var i: i32 = 1; i <= 6; i = i + 1) {
            let suv = (tile + sdir * (f32(i) * 0.85)) / grid_sz;
            if (suv.x > 0.01 && suv.x < 0.99 && suv.y > 0.01 && suv.y < 0.99) {
                if (textureSampleLevel(t_fog_rt_grid, s_fog_near, suv, 0.0).a < 0.5) {
                    open_hits += 1.0;
                }
            }
        }
        shaft = (open_hits / 6.0) * fog_scene.env_sun.z * 0.22;
    }

    // Scatter local dynamic point lights into the fog (soft glowing halos around torches & spells!)
    var light_scatter = vec3<f32>(0.0);
    let lcnt = min(fog_scene.light_count, 24u);
    for (var i: u32 = 0u; i < lcnt; i = i + 1u) {
        let l = fog_scene.lights[i];
        let d = px - l.pos_radius.xy;
        let r = max(l.pos_radius.z * 1.15, 1.0);
        let d2 = dot(d, d) / (r * r);
        if (d2 < 1.0) {
            let a = (1.0 - d2) * (1.0 - d2);
            light_scatter += l.color_pad.rgb * (a * l.pos_radius.w * 0.22);
        }
    }

    let base_tint = select(
        mix(vec3<f32>(0.24, 0.32, 0.44), fog_scene.sun_color.rgb * 0.42, clamp(fog_scene.env_sun.z, 0.0, 1.0)),
        vec3<f32>(0.18, 0.20, 0.26),
        is_indoor,
    );
    let mist_col = base_tint * (0.35 + shaft)
        + gi.rgb * 0.48
        + light_scatter
        + fog_scene.sun_color.rgb * (shaft * 0.65);

    // Subtle distance fade around screen center so the player stays crystal clear
    let dc = in.uv - vec2<f32>(0.5, 0.48);
    let edge_weight = mix(0.55, 1.15, clamp(length(dc) * 1.8, 0.0, 1.0));
    let alpha = clamp(density * fog_str * edge_weight * 0.28, 0.0, 0.34);
    return vec4<f32>(mist_col * alpha, alpha);
}

// ============================================================================
// Pass 3: World Post-Process (Distortion + Tilt-Shift DoF + Grading + Status + Debug)
// ============================================================================

struct DistortionZone {
    pos_rad_prog: vec4<f32>, // xy = uv in HDR, z = radius in uv-x, w = progress 0..1
    str_kind: vec4<f32>,     // x = strength, y = kind (0=shockwave, 1=heat), z = aspect, w = unused
};

struct WorldPostParams {
    texel_time: vec4<f32>,   // texel_x, texel_y, time_sec, dist_count
    dof_cfg: vec4<f32>,      // dof_strength, focal_y, focal_band, debug_mode
    status_fx: vec4<f32>,    // low_hp_pulse, freeze_frost, tod_warmth, tod_night
    vp_rect: vec4<f32>,      // dst_x, dst_y, dst_w, dst_h
    cam_iso: vec4<f32>,      // log_w, log_h, world_x_offset + cam_sub_x, cam_sub_y
    cam_zoom: vec4<f32>,     // zoom, pivot_x, pivot_y, is_indoor
    map_origin: vec4<f32>,   // map_ox, map_oy, rt_grid_w, rt_grid_h
    distortions: array<DistortionZone, 12>,
};

@group(0) @binding(0) var t_wp_world: texture_2d<f32>;
@group(0) @binding(1) var s_wp_lin: sampler;
@group(0) @binding(2) var<uniform> wp: WorldPostParams;
@group(0) @binding(3) var t_wp_rt_grid: texture_2d<f32>;
@group(0) @binding(4) var t_wp_rt_gi: texture_2d<f32>;
@group(0) @binding(5) var s_wp_near: sampler;

@fragment
fn fs_world_post(in: FsOut) -> @location(0) vec4<f32> {
    let dbg = i32(wp.dof_cfg.w + 0.5);
    let t = wp.texel_time.z;

    // Debug Views 1..3: Inspect live RT-GI, RT-AO, or 73x73 Occluder/Emissive Grid
    if (dbg >= 1 && dbg <= 3) {
        let tile = screen_to_tile_with(in.pos.xy, wp.vp_rect, wp.cam_iso, wp.cam_zoom, wp.map_origin);
        let grid_sz = max(wp.map_origin.zw, vec2<f32>(1.0, 1.0));
        let guv = clamp(tile / grid_sz, vec2<f32>(0.002), vec2<f32>(0.998));
        if (dbg == 1) {
            let gi = textureSampleLevel(t_wp_rt_gi, s_wp_lin, guv, 0.0).rgb;
            return vec4<f32>(gi * 1.4, 1.0);
        } else if (dbg == 2) {
            let ao = textureSampleLevel(t_wp_rt_gi, s_wp_lin, guv, 0.0).a;
            return vec4<f32>(vec3<f32>(ao), 1.0);
        } else {
            let cell = textureSampleLevel(t_wp_rt_grid, s_wp_near, guv, 0.0);
            let wall = vec3<f32>(0.18, 0.24, 0.34) * cell.a;
            return vec4<f32>(cell.rgb + wall, 1.0);
        }
    }

    // 1. Screen-Space Heat-Haze & Expanding Shockwave Refraction
    var uv = in.uv;
    let dcnt = min(u32(wp.texel_time.w + 0.5), 12u);
    if (dcnt > 0u) {
        var disp = vec2<f32>(0.0);
        for (var i: u32 = 0u; i < dcnt; i = i + 1u) {
            let dz = wp.distortions[i];
            let delta = uv - dz.pos_rad_prog.xy;
            let aspect = max(dz.str_kind.z, 0.5);
            let corr = vec2<f32>(delta.x * aspect, delta.y);
            let dist = length(corr);
            let rad = max(dz.pos_rad_prog.z, 0.005);
            let kind = i32(dz.str_kind.y + 0.5);
            if (kind == 0) {
                // Expanding blast shockwave ring
                let ring_r = rad * dz.pos_rad_prog.w;
                let band = exp(-pow((dist - ring_r) / max(rad * 0.18, 0.006), 2.0));
                let fade = (1.0 - dz.pos_rad_prog.w);
                if (dist > 0.0005) {
                    disp += (corr / dist) * (band * fade * dz.str_kind.x * 0.022);
                }
            } else {
                // Rising thermal heat-haze shimmer over lava/fireballs
                if (dist < rad) {
                    let fall = (1.0 - dist / rad);
                    let wv_x = sin(uv.y * 85.0 - t * 9.0 + uv.x * 20.0);
                    let wv_y = cos(uv.x * 75.0 - t * 7.5 - uv.y * 15.0);
                    disp += vec2<f32>(wv_x, wv_y) * (fall * fall * dz.str_kind.x * 0.0045);
                }
            }
        }
        uv = clamp(uv + disp, vec2<f32>(0.001), vec2<f32>(0.999));
    }

    // 2. Tilt-Shift HD-2D Depth-of-Field Bokeh (Octopath / diorama miniature look)
    var color = textureSampleLevel(t_wp_world, s_wp_lin, uv, 0.0).rgb;
    let dof_str = wp.dof_cfg.x;
    if (dof_str > 0.01) {
        let dist_y = abs(uv.y - wp.dof_cfg.y);
        let coc = smoothstep(wp.dof_cfg.z, 0.52, dist_y) * dof_str;
        if (coc > 0.01) {
            let rad_px = coc * 5.5;
            let ts = wp.texel_time.xy;
            var acc = color;
            let golden = 2.3999632;
            for (var k: i32 = 1; k <= 12; k = k + 1) {
                let r = sqrt(f32(k) / 12.0) * rad_px;
                let ang = f32(k) * golden;
                let off = vec2<f32>(cos(ang), sin(ang)) * r * ts;
                acc += textureSampleLevel(t_wp_world, s_wp_lin, clamp(uv + off, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;
            }
            color = acc / 13.0;
        }
    }

    // 3. Time-of-Day Outdoor Color Grading (Dawn/Dusk Warmth & Night Silver-Blue)
    if (wp.cam_zoom.w < 0.5) {
        let warm = wp.status_fx.z;
        let night = wp.status_fx.w;
        if (warm > 0.01) {
            // Golden hour split-tone
            color = color * mix(vec3<f32>(1.0), vec3<f32>(1.08, 0.99, 0.88), warm * 0.65);
        }
        if (night > 0.01) {
            // Subtle cool silver-indigo moonlit grade
            color = color * mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.94, 1.07), night * 0.55);
        }
    }

    // 4. Tactile Combat Status Feedback (Low-HP Crimson Pulse & Freeze Frost Vignette)
    let low_hp = wp.status_fx.x;
    let frost = wp.status_fx.y;
    if (low_hp > 0.01 || frost > 0.01) {
        let ed = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let edge = smoothstep(0.45, 1.25, length(ed));
        if (low_hp > 0.01) {
            let beat = 0.65 + 0.35 * sin(t * 7.5);
            let mask = edge * low_hp * beat;
            color = mix(color, vec3<f32>(0.72, 0.04, 0.03), clamp(mask * 0.55, 0.0, 0.55));
        }
        if (frost > 0.01) {
            let ice_noise = fbm3(in.uv * 16.0 + vec2<f32>(0.0, t * 0.08));
            let crystal = smoothstep(0.32, 0.78, ice_noise) * edge * frost;
            color = mix(color, vec3<f32>(0.58, 0.86, 1.0), clamp(crystal * 0.60, 0.0, 0.55));
        }
    }

    return vec4<f32>(color, 1.0);
}

// ============================================================================
// Pass 4: 4-Level Dual-Kawase HDR Bloom Pyramid & Frosted UI Blur
// ============================================================================

struct PostParams {
    texel_size: vec2<f32>,
    direction: vec2<f32>,
    bloom_intensity: f32,
    cas_sharpness: f32,
    vignette_strength: f32,
    bloom_threshold: f32,
    extra_flags: vec4<f32>,  // x = kawase_offset, y = debug_mode, z = hdr_mode, w = time_sec
};

@group(0) @binding(0) var t_input0: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;
@group(0) @binding(2) var<uniform> params: PostParams;

fn bloom_tap(c: vec3<f32>) -> vec3<f32> {
    let brightness = max(c.r, max(c.g, c.b));
    let thresh = max(params.bloom_threshold, 1.15);
    let knee = 0.20;
    let soft = clamp(brightness - thresh + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 0.0001);
    let contrib = max(brightness - thresh, soft_contrib) / max(brightness, 0.0001);
    let extracted = c * max(contrib, 0.0);
    // Hue-preserving firefly/peak soft-cap so overlapping lights or lava never turn blinding white
    let ext_max = max(extracted.r, max(extracted.g, extracted.b));
    let capped_max = ext_max / (1.0 + ext_max * 0.85);
    return extracted * (capped_max / max(ext_max, 0.0001));
}

@fragment
fn fs_bloom_extract(in: FsOut) -> @location(0) vec4<f32> {
    let ts = params.texel_size * 0.5;
    let c0 = bloom_tap(textureSample(t_input0, s_linear, in.uv + vec2<f32>(-ts.x, -ts.y)).rgb);
    let c1 = bloom_tap(textureSample(t_input0, s_linear, in.uv + vec2<f32>( ts.x, -ts.y)).rgb);
    let c2 = bloom_tap(textureSample(t_input0, s_linear, in.uv + vec2<f32>(-ts.x,  ts.y)).rgb);
    let c3 = bloom_tap(textureSample(t_input0, s_linear, in.uv + vec2<f32>( ts.x,  ts.y)).rgb);
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

// 5-tap Dual-Kawase Downsample (used by Bloom Mip1..3 AND Frosted Glass UI blur)
@fragment
fn fs_kawase_down(in: FsOut) -> @location(0) vec4<f32> {
    let hp = params.texel_size * max(params.extra_flags.x, 0.5);
    var sum = textureSample(t_input0, s_linear, in.uv).rgb * 4.0;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>( hp.x, -hp.y)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>( hp.x,  hp.y)).rgb;
    return vec4<f32>(sum * 0.125, 1.0);
}

// 8-tap Dual-Kawase Tent Upsample (blended additively onto next higher bloom mip!)
@fragment
fn fs_kawase_up(in: FsOut) -> @location(0) vec4<f32> {
    let hp = params.texel_size * max(params.extra_flags.x, 0.5);
    var sum = textureSample(t_input0, s_linear, in.uv + vec2<f32>(-hp.x * 2.0, 0.0)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>( hp.x * 2.0, 0.0)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(0.0, -hp.y * 2.0)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(0.0,  hp.y * 2.0)).rgb;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb * 2.0;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>( hp.x, -hp.y)).rgb * 2.0;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb * 2.0;
    sum += textureSample(t_input0, s_linear, in.uv + vec2<f32>( hp.x,  hp.y)).rgb * 2.0;
    return vec4<f32>(sum * (1.0 / 12.0) * 0.72, 1.0);
}

// ============================================================================
// Pass 6: Final Composite (AMD FidelityFX CAS + Kawase Bloom + ACES/HDR10 + Vignette)
// ============================================================================

@group(0) @binding(3) var t_bloom: texture_2d<f32>;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let knee = vec3<f32>(0.86);
    let headroom = vec3<f32>(0.14);
    let over = max(x - knee, vec3<f32>(0.0));
    let compressed = knee + (over * headroom) / (headroom + over);
    return clamp(min(x, compressed), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Wide-headroom HDR curve (preserves bright spell/crystal highlights above 1.0 on HDR displays)
fn hdr_filmic(x: vec3<f32>) -> vec3<f32> {
    let knee = vec3<f32>(1.15);
    let headroom = vec3<f32>(0.85);
    let over = max(x - knee, vec3<f32>(0.0));
    let compressed = knee + (over * headroom) / (headroom + over);
    return max(min(x, compressed), vec3<f32>(0.0));
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    // Debug View 5: Inspect 4-Level Dual-Kawase Bloom Pyramid directly
    if (i32(params.extra_flags.y + 0.5) == 5) {
        let bloom_dbg = textureSample(t_bloom, s_linear, in.uv).rgb;
        return vec4<f32>(aces_filmic(bloom_dbg * 1.4), 1.0);
    }

    let ts = params.texel_size;
    let c = textureSample(t_input0, s_linear, in.uv).rgb;
    var color = c;

    // AMD FidelityFX Contrast Adaptive Sharpening (CAS)
    if (params.cas_sharpness > 0.001) {
        let n = textureSample(t_input0, s_linear, in.uv + vec2<f32>( 0.0, -ts.y)).rgb;
        let s = textureSample(t_input0, s_linear, in.uv + vec2<f32>( 0.0,  ts.y)).rgb;
        let w = textureSample(t_input0, s_linear, in.uv + vec2<f32>(-ts.x,  0.0)).rgb;
        let e = textureSample(t_input0, s_linear, in.uv + vec2<f32>( ts.x,  0.0)).rgb;

        let mn = min(c, min(min(n, s), min(w, e)));
        let mx = max(c, max(max(n, s), max(w, e)));

        let rcp_mx = vec3<f32>(1.0) / max(mx, vec3<f32>(0.0001));
        let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) * rcp_mx, vec3<f32>(0.0), vec3<f32>(1.0)));
        let peak = -1.0 / mix(8.0, 5.0, clamp(params.cas_sharpness, 0.0, 1.0));
        let weight = amp * peak;
        let rcp_weight = vec3<f32>(1.0) / (vec3<f32>(1.0) + 4.0 * weight);
        color = clamp(((n + s + w + e) * weight + c) * rcp_weight, vec3<f32>(0.0), vec3<f32>(4.0));
    }

    // 4-Level Dual-Kawase HDR Bloom
    if (params.bloom_intensity > 0.001) {
        let bloom = textureSample(t_bloom, s_linear, in.uv).rgb;
        color = color + bloom * (params.bloom_intensity * 0.55);
    }

    // Gentle atmospheric vignette
    if (params.vignette_strength > 0.001) {
        let d = in.uv - vec2<f32>(0.5, 0.5);
        let vig = 1.0 - dot(d, d) * params.vignette_strength;
        color = color * clamp(vig, 0.72, 1.0);
    }

    if (params.extra_flags.z > 0.5) {
        color = hdr_filmic(color);
    } else {
        color = aces_filmic(color);
    }
    return vec4<f32>(color, 1.0);
}

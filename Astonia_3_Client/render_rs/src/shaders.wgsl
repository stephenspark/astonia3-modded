// ============================================================================
// Astonia 3 Modern WGSL Shader Pipeline (Hot-Reloadable via Ctrl+R!)
//   0. 2.5D GPU Path Tracer (fs_rt_gi) -> 146x146 Rgba16Float Ping-Pong HDR GI
//      - 24 stratified 360-deg rays/texel + multi-bounce wall reflection + RT-AO
//   1. Textured/Solid/Shadow/Particle World & HUD Pass -> Rgba16Float HDR Target
//      - Real-time 14-step Ray-Traced Shadows on up to 64 colored dynamic point lights
//      - Multi-bounce Path-Traced Global Illumination + Ray-Traced Ambient Occlusion
//      - True 32-bit GPU color-preserving moonlit night curve
//      - Animated water/underwater caustic ripples & pulsing lava glow
//      - Soft elliptical contact shadows & world-anchored glowing GPU particles
//   2. Bloom Bright-Pass Extract -> Half-Res Rgba16Float Target
//   3. Separable 9-Tap Gaussian Blur (H & V)
//   4. Final Composite: HDR Bloom + AMD FidelityFX CAS + Subtle Vignette + Soft ACES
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
    lights: array<PointLight, 64>,
};

struct QuadVertexIn {
    @location(0) pos: vec2<f32>,       // NDC (-1..1)
    @location(1) uv: vec2<f32>,        // Texture UV
    @location(2) color: vec4<f32>,     // RGBA tint
    @location(3) params: vec4<f32>,    // x = emissive, y = mode (0=normal,1=shadow,2=particle,3=water,4=underwater,5=lava), z = light_scale, w = is_world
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

// Invert exact viewport -> logical -> unzoom -> Astonia isometric mtos() into continuous tile coords (0..73)
fn screen_to_tile(px: vec2<f32>) -> vec2<f32> {
    let vp_size = max(scene.vp_rect.zw, vec2<f32>(1.0, 1.0));
    let lx_drawn = (px.x - scene.vp_rect.x) * (scene.cam_iso.x / vp_size.x);
    let ly_drawn = (px.y - scene.vp_rect.y) * (scene.cam_iso.y / vp_size.y);

    let inv_z = 1.0 / max(scene.cam_zoom.x, 0.1);
    let scrx = scene.cam_zoom.y + (lx_drawn - scene.cam_zoom.y) * inv_z - scene.cam_iso.z;
    let scry = scene.cam_zoom.z + (ly_drawn - scene.cam_zoom.z) * inv_z - scene.cam_iso.w;

    let rx = (scrx - scene.map_origin.x) * 0.05;          // / 20.0 (FDX/2)
    let ry = (scry - scene.map_origin.y + 10.0) * 0.10;   // / 10.0 (FDY/2)
    return vec2<f32>(0.5 * (ry + rx), 0.5 * (ry - rx));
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
        // Never self-occlude a lit wall's front face or the emitter's own tile
        if (all(cell == start_cell) || all(cell == end_cell)) {
            continue;
        }
        let uv = (p + vec2<f32>(0.0)) / grid_sz;
        if (uv.x <= 0.005 || uv.x >= 0.995 || uv.y <= 0.005 || uv.y >= 0.995) {
            continue;
        }
        let occ = textureSampleLevel(t_scene_rt_grid, s_scene_near, uv, 0.0).a;
        if (occ > 0.5) {
            // Soft penumbra attenuation: closer blockers cast sharper shadows
            vis = vis * mix(0.28, 0.52, t);
            if (vis < 0.06) {
                return 0.06;
            }
        }
    }
    return vis;
}

@vertex
fn vs_quad(in: QuadVertexIn) -> QuadVertexOut {
    var out: QuadVertexOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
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

    // Mode 2: Soft glowing radial GPU particle (fireflies, embers, dust, sparks)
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

    let tex = textureSample(t_sprite, s_sprite, sample_uv);
    let col = tex * in.color;
    if (col.a <= 0.002) {
        discard;
    }

    let src_rgb = col.rgb;
    var rgb = src_rgb;
    let is_world = in.params.w > 0.5;

    if (is_world) {
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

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

        // Dynamic colored 2D point lights with real-time Ray-Traced Shadows through walls
        var direct_light = vec3<f32>(0.0);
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
                    light_accum = light_accum + l.color_pad.rgb * (smooth_atten * l.pos_radius.w);
                }
            }
            // Soft shoulder prevents overlapping torches/spells from blowing out to blinding HDR values
            let comp_direct = light_accum / (vec3<f32>(1.0) + light_accum * 0.45);
            direct_light = comp_direct * (light_str * 1.05);
        }

        // Multi-Bounce Path-Traced Global Illumination + Ray-Traced Ambient Occlusion
        var ao = 1.0;
        var indirect_light = vec3<f32>(0.0);
        if (rt_str > 0.001 && luma > 0.003) {
            let gi_uv = clamp(frag_tile / grid_sz, vec2<f32>(0.005), vec2<f32>(0.995));
            let gi = textureSampleLevel(t_scene_rt_gi, s_scene_lin, gi_uv, 0.0);
            // Subtle RT-AO darkens wall bases & room corners naturally
            ao = mix(1.0, 0.76 + 0.24 * clamp(gi.a, 0.0, 1.0), scene.rt_reproj.z);
            // Colored multi-bounce indirect radiance spilling around walls & through doorways
            let raw_bounce = gi.rgb * rt_str;
            let comp_bounce = raw_bounce / (vec3<f32>(1.0) + raw_bounce * 0.55);
            indirect_light = comp_bounce * 0.75;
        }

        // Combine direct + indirect light additively (not multiplicatively) to prevent quadratic blowouts
        let total_light = direct_light + indirect_light;
        let fill_mask = smoothstep(0.0, 0.08, luma);
        rgb = rgb * ao * (vec3<f32>(1.0) + total_light)
            + (direct_light * 0.05 + indirect_light * 0.055) * fill_mask;

        // Selective HDR emissive lift on genuinely bright, saturated spells, flames & glowing runes
        // Evaluated on unlit sprite albedo so torchlit floors & bright stone never self-glow into bloom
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
// Fullscreen Triangle Vertex Shader (shared by RTGI, Bloom & Composite passes)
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
// Pass 0: 2.5D GPU Path-Traced Multi-Bounce Global Illumination (146x146 HDR)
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

            // Direct emissive radiance (avoid double-counting the same tile across sub-tile steps)
            if (!all(cell == prev_cell)) {
                ray_rad = ray_rad + cell_data.rgb * (falloff * 0.42);
                prev_cell = cell;
            }

            let hit_wall = cell_data.a > 0.5 && !all(cell == start_cell);
            if (hit_wall) {
                // Multi-bounce indirect path tracing: sample previous frame's GI just before the wall!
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

    // Temporal accumulation with camera-tile reprojection for buttery-smooth noise-free GI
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
// Pass 2: Bloom Bright-Pass Extract (with soft knee)
// ============================================================================

struct PostParams {
    texel_size: vec2<f32>,
    direction: vec2<f32>,
    bloom_intensity: f32,
    cas_sharpness: f32,
    vignette_strength: f32,
    bloom_threshold: f32,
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

// ============================================================================
// Pass 3: 9-Tap Separable Gaussian Blur
// ============================================================================

@fragment
fn fs_bloom_blur(in: FsOut) -> @location(0) vec4<f32> {
    let step = params.texel_size * params.direction;
    var sum = textureSample(t_input0, s_linear, in.uv).rgb * 0.227027;
    sum += textureSample(t_input0, s_linear, in.uv + step * 1.384615).rgb * 0.316216;
    sum += textureSample(t_input0, s_linear, in.uv - step * 1.384615).rgb * 0.316216;
    sum += textureSample(t_input0, s_linear, in.uv + step * 3.230769).rgb * 0.070270;
    sum += textureSample(t_input0, s_linear, in.uv - step * 3.230769).rgb * 0.070270;
    return vec4<f32>(sum, 1.0);
}

// ============================================================================
// Pass 4: Final Composite (AMD FidelityFX CAS + HDR Bloom + ACES + Vignette)
// ============================================================================

@group(0) @binding(3) var t_bloom: texture_2d<f32>;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let knee = vec3<f32>(0.86);
    let headroom = vec3<f32>(0.14);
    let over = max(x - knee, vec3<f32>(0.0));
    let compressed = knee + (over * headroom) / (headroom + over);
    return clamp(min(x, compressed), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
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

    // Soft HDR Bloom
    if (params.bloom_intensity > 0.001) {
        let bloom = textureSample(t_bloom, s_linear, in.uv).rgb;
        color = color + bloom * params.bloom_intensity;
    }

    // Gentle atmospheric vignette
    if (params.vignette_strength > 0.001) {
        let d = in.uv - vec2<f32>(0.5, 0.5);
        let vig = 1.0 - dot(d, d) * params.vignette_strength;
        color = color * clamp(vig, 0.72, 1.0);
    }

    color = aces_filmic(color);
    return vec4<f32>(color, 1.0);
}

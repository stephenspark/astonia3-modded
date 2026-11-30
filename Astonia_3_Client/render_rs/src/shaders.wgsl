// ============================================================================
// Astonia 3 Modern WGSL Shader Pipeline (Hot-Reloadable via Ctrl+R!)
//   1. Textured/Solid/Shadow/Particle World & HUD Pass -> Rgba16Float HDR Target
//      - True 32-bit GPU 4-corner lighting & rich moonlit night curve
//      - Up to 64 real-time colored dynamic point lights (torches, fireballs, lightning, shields)
//      - Animated water/underwater caustic ripples & pulsing lava glow
//      - Soft radial elliptical contact shadows under characters & items
//      - Soft radial glowing GPU particles (fireflies, embers, dust motes, spell sparks)
//   2. Bloom Bright-Pass Extract -> Half-Res Rgba16Float Target
//   3. Separable 9-Tap Gaussian Blur (H & V)
//   4. Final Composite: HDR Bloom + AMD FidelityFX CAS + Subtle Vignette + Soft ACES
// ============================================================================

struct PointLight {
    pos_radius: vec4<f32>,   // xy = pixel coords in HDR target, z = radius in px, w = intensity
    color_pad: vec4<f32>,    // rgb = linear light tint, w = flicker/unused
};

struct SceneUniforms {
    screen_size: vec2<f32>,  // width, height in px
    time_sec: f32,           // elapsed seconds for animations
    light_count: u32,        // active dynamic point lights (0..64)
    ambient_tint: vec4<f32>, // rgb = night/atmosphere shadow tint, w = point_light_strength (0..2)
    extra: vec4<f32>,        // x = bloom_emissive_boost, y = water_fx_enabled, z = unused, w = unused
    lights: array<PointLight, 64>,
};

struct QuadVertexIn {
    @location(0) pos: vec2<f32>,       // NDC (-1..1)
    @location(1) uv: vec2<f32>,        // Texture UV
    @location(2) color: vec4<f32>,     // RGBA tint
    @location(3) params: vec4<f32>,    // x = emissive, y = mode (0=normal,1=shadow,2=particle,3=water,4=underwater,5=lava), z = light_scale (1.0=normal), w = is_world (0/1)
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

    var rgb = col.rgb;
    let is_world = in.params.w > 0.5;

    if (is_world) {
        // Rich moonlit shadow color preservation: gently lift chroma & cool-indigo hue on very dark tiles
        // so unlit/shadowed areas feel atmospheric instead of flat muddy gray!
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let shadow_factor = smoothstep(0.32, 0.02, luma) * smoothstep(0.0, 0.015, luma);
        if (shadow_factor > 0.001) {
            // Preserve color saturation slightly in shadows + subtle cool moonlit tint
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
            let pulse = 0.88 + 0.24 * sin(t * 2.8 + in.clip_pos.x * 0.03 + in.clip_pos.y * 0.03);
            let hot = smoothstep(0.30, 0.85, rgb.r);
            rgb = rgb * mix(1.0, pulse * 1.35, hot);
        }

        // Dynamic colored 2D point lights (fireballs, lightning, torches, player lantern, magic shields)
        let light_str = scene.ambient_tint.w;
        if (light_str > 0.001 && scene.light_count > 0u && luma > 0.003) {
            let frag_px = in.clip_pos.xy;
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
                    let smooth_atten = atten * atten;
                    light_accum = light_accum + l.color_pad.rgb * (smooth_atten * l.pos_radius.w);
                }
            }
            // Apply colored illumination to surface albedo + gentle additive sheen for vivid spells
            rgb = rgb * (vec3<f32>(1.0) + light_accum * light_str * 1.15)
                + light_accum * (light_str * 0.065 * smoothstep(0.0, 0.08, luma));
        }

        // Automatic HDR emissive lift on bright saturated spells, flames & glowing runes
        if (in.params.x > 0.0) {
            let max_c = max(rgb.r, max(rgb.g, rgb.b));
            let min_c = min(rgb.r, min(rgb.g, rgb.b));
            let sat = (max_c - min_c) / max(max_c, 0.001);
            let l2 = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let glow_mask = smoothstep(0.60, 0.95, max_c) * (0.40 + 0.60 * sat) * smoothstep(0.32, 0.82, l2);
            rgb = rgb * (1.0 + glow_mask * in.params.x * scene.extra.x);
        }
    }

    return vec4<f32>(rgb, col.a);
}

// ============================================================================
// Fullscreen Triangle Vertex Shader (shared by Bloom & Composite passes)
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

@fragment
fn fs_bloom_extract(in: FsOut) -> @location(0) vec4<f32> {
    let ts = params.texel_size * 0.5;
    let c0 = textureSample(t_input0, s_linear, in.uv + vec2<f32>(-ts.x, -ts.y)).rgb;
    let c1 = textureSample(t_input0, s_linear, in.uv + vec2<f32>( ts.x, -ts.y)).rgb;
    let c2 = textureSample(t_input0, s_linear, in.uv + vec2<f32>(-ts.x,  ts.y)).rgb;
    let c3 = textureSample(t_input0, s_linear, in.uv + vec2<f32>( ts.x,  ts.y)).rgb;
    let col = (c0 + c1 + c2 + c3) * 0.25;

    let brightness = max(col.r, max(col.g, col.b));
    let knee = 0.25;
    let soft = clamp(brightness - params.bloom_threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 0.0001);
    let contrib = max(brightness - params.bloom_threshold, soft_contrib) / max(brightness, 0.0001);
    return vec4<f32>(col * max(contrib, 0.0), 1.0);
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
    let over = max(x - vec3<f32>(0.85), vec3<f32>(0.0));
    let compressed = vec3<f32>(0.85) + (over / (vec3<f32>(1.0) + over * 2.2)) * 0.45;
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

//! Modern Rust wgpu + WGSL Multi-Pass HDR Shader Renderer for Astonia 3
//!
//! Features:
//!   - True 32-bit RGBA8888 batched rendering -> Rgba16Float HDR target
//!   - Up to 64 real-time colored 2D dynamic point lights (torches, fireballs, lightning, shields)
//!   - Rich moonlit shadow color-preservation curve (no muddy/grayscale dark tiles)
//!   - Animated water ripples, underwater caustics, and pulsing lava glow
//!   - Soft elliptical contact shadows under characters & items
//!   - GPU additive particle system (fireflies, dungeon dust, embers, spell bursts)
//!   - Floating-point sub-pixel camera panning + hardware camera zoom
//!   - Live WGSL shader hot-reload (Ctrl+R)
//!   - Interactive clickable/draggable F12 Remaster & Shader panel + XP/hr & Gold/hr tracker

use std::num::NonZeroIsize;
use std::path::Path;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle, WindowHandle,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::SystemInformation::GetTickCount;

use crate::font::{
    self, BMP_ATLAS_H, BMP_ATLAS_W, BMP_CELL, DDT, DD_BIG, DD_CENTER, DD_FRAME, DD_RIGHT,
    DD_SHADE, DD_SMALL, TTF_ATLAS_H, TTF_ATLAS_W, TTF_CELL_H, TTF_CELL_W, TTF_COLS, TtfGlyphInfo,
};
use crate::particles::ParticleSystem;
use crate::upscale::{self, HdApix, PngDiskCache};

const MAX_POINT_LIGHTS: usize = 64;
const RT_GRID_W: u32 = 73;
const RT_GRID_H: u32 = 73;
const RT_GI_W: u32 = 146;
const RT_GI_H: u32 = 146;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PointLightGpu {
    pos_radius: [f32; 4], // xy = px in HDR target, z = radius px, w = intensity
    color_pad: [f32; 4],  // rgb = tint, w = pad
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SceneUniforms {
    screen_size: [f32; 2],
    time_sec: f32,
    light_count: u32,
    ambient_tint: [f32; 4], // rgb = night tint, w = point_light_strength
    extra: [f32; 4],        // x = bloom_emissive, y = water_fx, z = rt_gi_strength, w = frame_idx
    vp_rect: [f32; 4],      // dst_x, dst_y, dst_w, dst_h
    cam_iso: [f32; 4],      // log_w, log_h, world_x_offset + cam_sub_x, cam_sub_y
    cam_zoom: [f32; 4],     // zoom, pivot_x, pivot_y, 0.0
    map_origin: [f32; 4],   // mapoffx+mapaddx, mapoffy+mapaddy, rt_grid_w, rt_grid_h
    rt_reproj: [f32; 4],    // tile_dx, tile_dy, rt_ao_strength, rt_shadow_strength
    lights: [PointLightGpu; MAX_POINT_LIGHTS],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct QuadVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
    params: [f32; 4], // x=emissive, y=mode, z=1.0, w=is_world
}

impl QuadVertex {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x4,
        3 => Float32x4,
    ];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<QuadVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PostParams {
    texel_size: [f32; 2],
    direction: [f32; 2],
    bloom_intensity: f32,
    cas_sharpness: f32,
    vignette_strength: f32,
    bloom_threshold: f32,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum BlendKind {
    Alpha,
    Opaque,
    Additive,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum TexKey {
    White,
    Sprite(usize),
    BmpFont(usize),
    TtfFont(usize),
    LoginFont(usize),
    LoginBg,
    LoginBanner,
}

struct DrawBatch {
    tex_key: TexKey,
    blend: BlendKind,
    scissor: [u32; 4],
    start_vert: u32,
    vert_count: u32,
}

struct GpuTex {
    _tex: wgpu::Texture,
    _view: wgpu::TextureView,
    bg_linear: wgpu::BindGroup,
    bg_nearest: wgpu::BindGroup,
}

struct SpriteSlot {
    tex: Option<GpuTex>,
    built_hd: i32,
}

impl Default for SpriteSlot {
    fn default() -> Self {
        Self {
            tex: None,
            built_hd: -1,
        }
    }
}

struct TtfSlot {
    tex: Option<GpuTex>,
    raster_px: i32,
    logical_h: f32,
    glyphs: [TtfGlyphInfo; 128],
}

impl Default for TtfSlot {
    fn default() -> Self {
        Self {
            tex: None,
            raster_px: 24,
            logical_h: 10.5,
            glyphs: [TtfGlyphInfo::default(); 128],
        }
    }
}

#[derive(Clone, Default)]
struct Popup {
    active: bool,
    text: String,
    r: u8,
    g: u8,
    b: u8,
    x: f32,
    y: f32,
    start_ms: u32,
    dur_ms: u32,
}

struct HwndTarget {
    hwnd: NonZeroIsize,
    hinstance: Option<NonZeroIsize>,
}

unsafe impl Send for HwndTarget {}
unsafe impl Sync for HwndTarget {}

impl HasWindowHandle for HwndTarget {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let mut handle = Win32WindowHandle::new(self.hwnd);
        handle.hinstance = self.hinstance;
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(handle)) })
    }
}

impl HasDisplayHandle for HwndTarget {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(unsafe {
            DisplayHandle::borrow_raw(RawDisplayHandle::Windows(WindowsDisplayHandle::new()))
        })
    }
}

struct OffscreenTargets {
    width: u32,
    height: u32,
    bloom_w: u32,
    bloom_h: u32,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    bg_extract: wgpu::BindGroup,
    bg_blur_h: wgpu::BindGroup,
    bg_blur_v: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
    u_extract: wgpu::Buffer,
    u_blur_h: wgpu::Buffer,
    u_blur_v: wgpu::Buffer,
    u_composite: wgpu::Buffer,
}

struct Pipelines {
    rt_gi: wgpu::RenderPipeline,
    alpha: wgpu::RenderPipeline,
    opaque: wgpu::RenderPipeline,
    additive: wgpu::RenderPipeline,
    bloom_extract: wgpu::RenderPipeline,
    bloom_blur: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
}

/// Interactive F12 tuning parameters (controlled by hotkeys & mouse sliders)
pub struct RenderTuning {
    pub bloom_intensity: f32,     // 0.0..1.0 (default 0.38)
    pub cas_sharpness: f32,       // 0.0..1.0 (default 0.48)
    pub light_strength: f32,      // 0.0..2.0 (default 1.0)
    pub night_tint: f32,          // 0.0..1.0 (default 0.65 -> rich moonlit indigo)
    pub water_fx: bool,
    pub particles_enabled: bool,
    pub shadows_enabled: bool,
    pub show_rpg_stats: bool,
    pub rtgi_enabled: bool,       // 2.5D GPU Ray-Traced Shadows + Multi-Bounce Path-Traced GI!
}

impl Default for RenderTuning {
    fn default() -> Self {
        Self {
            bloom_intensity: 0.38,
            cas_sharpness: 0.48,
            light_strength: 1.0,
            night_tint: 0.65,
            water_fx: true,
            particles_enabled: true,
            shadows_enabled: true,
            show_rpg_stats: true,
            rtgi_enabled: true,
        }
    }
}

pub struct WgpuRenderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pub backend_name: String,
    pub adapter_name: String,

    tex_bgl: wgpu::BindGroupLayout,
    scene_bgl: wgpu::BindGroupLayout,
    rt_gi_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,

    sampler_linear: wgpu::Sampler,
    sampler_nearest: wgpu::Sampler,

    pipes: Pipelines,
    white_tex: GpuTex,
    targets: OffscreenTargets,

    u_scene: wgpu::Buffer,
    bg_scene_a: wgpu::BindGroup,
    bg_scene_b: wgpu::BindGroup,

    // 2.5D GPU Ray-Tracing / Path-Traced Multi-Bounce GI resources
    rt_grid_tex: wgpu::Texture,
    _rt_grid_view: wgpu::TextureView,
    _rt_gi_a_tex: wgpu::Texture,
    rt_gi_a_view: wgpu::TextureView,
    _rt_gi_b_tex: wgpu::Texture,
    rt_gi_b_view: wgpu::TextureView,
    bg_rt_gi_from_a: wgpu::BindGroup,
    bg_rt_gi_from_b: wgpu::BindGroup,
    rt_grid_cpu: Vec<u8>,
    rt_grid_dirty: bool,
    rt_ping: usize,
    rt_frame_idx: u32,
    rt_map_ox: f32,
    rt_map_oy: f32,
    rt_prev_origin_x: i32,
    rt_prev_origin_y: i32,
    rt_origin_init: bool,
    rt_tile_dx: f32,
    rt_tile_dy: f32,

    vbuf: wgpu::Buffer,
    vbuf_cap: usize,

    sprites: Vec<SpriteSlot>,
    png_cache: PngDiskCache,
    bmp_fonts: [Option<GpuTex>; 9],
    ttf_fonts: [TtfSlot; 3],
    login_fonts: [TtfSlot; 2],
    login_bg: Option<GpuTex>,
    login_banner: Option<GpuTex>,
    bmp_fonts_ready: bool,
    ttf_fonts_ready: bool,
    login_assets_ready: bool,

    // Viewport, camera zoom & floating-point sub-pixel panning
    dst_x: i32,
    dst_y: i32,
    dst_w: i32,
    dst_h: i32,
    log_w: i32,
    log_h: i32,
    in_world_pass: bool,
    world_x_offset: i32,
    cam_sub_x: f32,
    cam_sub_y: f32,
    cam_world_x: f32,
    cam_world_y: f32,

    // Dynamic world lights & environment state
    frame_lights: Vec<PointLightGpu>,
    is_indoor: bool,
    is_night: bool,
    particles: ParticleSystem,
    last_particle_time: Instant,

    // Per-frame batch buffers
    verts: Vec<QuadVertex>,
    batches: Vec<DrawBatch>,

    // Timing, popups, FPS & RPG session telemetry
    start_time: Instant,
    popups: Vec<Popup>,
    cur_fps: f32,
    fps_frames: u32,
    fps_last_ms: u32,

    session_start: Instant,
    session_exp: i64,
    session_gold: i64,

    // Interactive F12 panel tuning & drag state
    pub tuning: RenderTuning,
    dragging_slider: Option<usize>,
    hover_mx: f32,
    hover_my: f32,
}

/// Detect animated water/lava sprites by known Astonia 3 sprite ranges
#[inline]
fn classify_env_sprite(sprite_id: i32, underwater: bool) -> f32 {
    if underwater {
        return 4.0;
    }
    // Classic Astonia water/ocean/river/sewer-water ranges
    if (12100..=12199).contains(&sprite_id)
        || (12300..=12360).contains(&sprite_id)
        || (15000..=15099).contains(&sprite_id)
        || (20200..=20280).contains(&sprite_id)
    {
        return 3.0;
    }
    // Lava / fire ground tiles
    if (12400..=12460).contains(&sprite_id)
        || (16100..=16160).contains(&sprite_id)
        || (51600..=51640).contains(&sprite_id)
    {
        return 5.0;
    }
    0.0
}

impl WgpuRenderer {
    pub fn new(hwnd_raw: isize, width: u32, height: u32, max_sc: usize) -> Result<Self, String> {
        let hwnd = NonZeroIsize::new(hwnd_raw).ok_or("null HWND")?;
        let hinst_raw = unsafe { GetModuleHandleW(std::ptr::null()) } as isize;
        let target = HwndTarget {
            hwnd,
            hinstance: NonZeroIsize::new(hinst_raw),
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
            ..Default::default()
        });

        let surface = unsafe {
            instance
                .create_surface_unsafe(
                    wgpu::SurfaceTargetUnsafe::from_window(&target)
                        .map_err(|e| format!("from_window: {e}"))?,
                )
                .map_err(|e| format!("create_surface: {e}"))?
        };

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or("No DX12/Vulkan GPU adapter found")?;

        let info = adapter.get_info();
        let backend_name = match info.backend {
            wgpu::Backend::Dx12 => "DX12".to_string(),
            wgpu::Backend::Vulkan => "Vulkan".to_string(),
            other => format!("{:?}", other),
        };
        let adapter_name = info.name.clone();

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("astonia_wgpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let swap_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Bgra8Unorm || *f == wgpu::TextureFormat::Rgba8Unorm)
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };

        let cw = width.max(1);
        let ch = height.max(1);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: swap_format,
            width: cw,
            height: ch,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let rt_gi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_gi_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("comp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipes = Self::build_pipelines(
            &device,
            include_str!("shaders.wgsl"),
            &tex_bgl,
            &scene_bgl,
            &rt_gi_bgl,
            &post_bgl,
            &comp_bgl,
            swap_format,
        );

        let u_scene = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_scene"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let rt_grid_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt_grid_tex"),
            size: wgpu::Extent3d {
                width: RT_GRID_W,
                height: RT_GRID_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let rt_grid_view = rt_grid_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_rt_gi = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: RT_GI_W,
                    height: RT_GI_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (rt_gi_a_tex, rt_gi_a_view) = make_rt_gi("rt_gi_a");
        let (rt_gi_b_tex, rt_gi_b_view) = make_rt_gi("rt_gi_b");

        let make_bg_scene = |label: &str, gi_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_scene.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&rt_grid_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(gi_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&sampler_linear),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&sampler_nearest),
                    },
                ],
            })
        };
        let bg_scene_a = make_bg_scene("bg_scene_a", &rt_gi_a_view);
        let bg_scene_b = make_bg_scene("bg_scene_b", &rt_gi_b_view);

        let make_bg_rt_gi = |label: &str, prev_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &rt_gi_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&rt_grid_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(prev_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler_linear),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&sampler_nearest),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: u_scene.as_entire_binding(),
                    },
                ],
            })
        };
        let bg_rt_gi_from_a = make_bg_rt_gi("bg_rt_gi_from_a", &rt_gi_a_view);
        let bg_rt_gi_from_b = make_bg_rt_gi("bg_rt_gi_from_b", &rt_gi_b_view);

        let white_tex = Self::upload_rgba_tex(
            &device,
            &queue,
            &tex_bgl,
            &sampler_linear,
            &sampler_nearest,
            1,
            1,
            &[255, 255, 255, 255],
        );

        let targets = Self::create_offscreen_targets(
            &device,
            &post_bgl,
            &comp_bgl,
            &sampler_linear,
            cw,
            ch,
        );

        let vbuf_cap = 65536;
        let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quad_vbuf"),
            size: (vbuf_cap * std::mem::size_of::<QuadVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut sprites = Vec::with_capacity(max_sc);
        for _ in 0..max_sc {
            sprites.push(SpriteSlot::default());
        }

        let mut popups = Vec::with_capacity(24);
        for _ in 0..24 {
            popups.push(Popup::default());
        }

        let now = Instant::now();
        Ok(Self {
            surface,
            device,
            queue,
            config,
            backend_name,
            adapter_name,
            tex_bgl,
            scene_bgl,
            rt_gi_bgl,
            post_bgl,
            comp_bgl,
            sampler_linear,
            sampler_nearest,
            pipes,
            white_tex,
            targets,
            u_scene,
            bg_scene_a,
            bg_scene_b,
            rt_grid_tex,
            _rt_grid_view: rt_grid_view,
            _rt_gi_a_tex: rt_gi_a_tex,
            rt_gi_a_view,
            _rt_gi_b_tex: rt_gi_b_tex,
            rt_gi_b_view,
            bg_rt_gi_from_a,
            bg_rt_gi_from_b,
            rt_grid_cpu: vec![0u8; (RT_GRID_W * RT_GRID_H * 4) as usize],
            rt_grid_dirty: false,
            rt_ping: 0,
            rt_frame_idx: 0,
            rt_map_ox: 400.0,
            rt_map_oy: -450.0,
            rt_prev_origin_x: 0,
            rt_prev_origin_y: 0,
            rt_origin_init: false,
            rt_tile_dx: 0.0,
            rt_tile_dy: 0.0,
            vbuf,
            vbuf_cap,
            sprites,
            png_cache: PngDiskCache::new(),
            bmp_fonts: std::array::from_fn(|_| None),
            ttf_fonts: std::array::from_fn(|_| TtfSlot::default()),
            login_fonts: std::array::from_fn(|_| TtfSlot::default()),
            login_bg: None,
            login_banner: None,
            bmp_fonts_ready: false,
            ttf_fonts_ready: false,
            login_assets_ready: false,
            dst_x: 0,
            dst_y: 0,
            dst_w: cw as i32,
            dst_h: ch as i32,
            log_w: 800,
            log_h: 600,
            in_world_pass: false,
            world_x_offset: 0,
            cam_sub_x: 0.0,
            cam_sub_y: 0.0,
            cam_world_x: 0.0,
            cam_world_y: 0.0,
            frame_lights: Vec::with_capacity(MAX_POINT_LIGHTS),
            is_indoor: false,
            is_night: false,
            particles: ParticleSystem::new(220),
            last_particle_time: now,
            verts: Vec::with_capacity(16384),
            batches: Vec::with_capacity(2048),
            start_time: now,
            popups,
            cur_fps: 0.0,
            fps_frames: 0,
            fps_last_ms: 0,
            session_start: now,
            session_exp: 0,
            session_gold: 0,
            tuning: RenderTuning::default(),
            dragging_slider: None,
            hover_mx: 0.0,
            hover_my: 0.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_pipelines(
        device: &wgpu::Device,
        wgsl_src: &str,
        tex_bgl: &wgpu::BindGroupLayout,
        scene_bgl: &wgpu::BindGroupLayout,
        rt_gi_bgl: &wgpu::BindGroupLayout,
        post_bgl: &wgpu::BindGroupLayout,
        comp_bgl: &wgpu::BindGroupLayout,
        swap_format: wgpu::TextureFormat,
    ) -> Pipelines {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("astonia_shaders"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let hdr_format = wgpu::TextureFormat::Rgba16Float;

        let quad_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quad_layout"),
            bind_group_layouts: &[tex_bgl, scene_bgl],
            push_constant_ranges: &[],
        });

        let make_quad_pipe = |label: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&quad_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_quad"),
                    buffers: &[QuadVertex::layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_quad"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let alpha = make_quad_pipe("quad_alpha", Some(wgpu::BlendState::ALPHA_BLENDING));
        let opaque = make_quad_pipe("quad_opaque", None);
        let additive = make_quad_pipe(
            "quad_additive",
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
        );

        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post_layout"),
            bind_group_layouts: &[post_bgl],
            push_constant_ranges: &[],
        });

        let make_fs_pipe =
            |label: &str, layout: &wgpu::PipelineLayout, entry: &str, fmt: wgpu::TextureFormat| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: fmt,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };

        let rt_gi_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_gi_layout"),
            bind_group_layouts: &[rt_gi_bgl],
            push_constant_ranges: &[],
        });
        let rt_gi = make_fs_pipe("rt_gi_pass", &rt_gi_layout, "fs_rt_gi", hdr_format);

        let bloom_extract =
            make_fs_pipe("bloom_extract", &post_layout, "fs_bloom_extract", hdr_format);
        let bloom_blur = make_fs_pipe("bloom_blur", &post_layout, "fs_bloom_blur", hdr_format);

        let comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("comp_layout"),
            bind_group_layouts: &[comp_bgl],
            push_constant_ranges: &[],
        });
        let composite = make_fs_pipe("composite", &comp_layout, "fs_composite", swap_format);

        Pipelines {
            rt_gi,
            alpha,
            opaque,
            additive,
            bloom_extract,
            bloom_blur,
            composite,
        }
    }

    /// Hot-reload shaders.wgsl from disk at runtime (Ctrl+R) without crashing on WGSL typos!
    pub fn reload_shaders(&mut self) -> bool {
        let candidates = [
            "../render_rs/src/shaders.wgsl",
            "shaders.wgsl",
            "../../Astonia_3_Client/render_rs/src/shaders.wgsl",
        ];
        let mut src_opt = None;
        for path in candidates {
            if Path::new(path).exists() {
                if let Ok(s) = std::fs::read_to_string(path) {
                    src_opt = Some((path, s));
                    break;
                }
            }
        }
        let Some((path, src)) = src_opt else {
            self.spawn_popup("shaders.wgsl not found", 255, 120, 90, self.log_w / 2 - 60, 120);
            return false;
        };

        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let new_pipes = Self::build_pipelines(
            &self.device,
            &src,
            &self.tex_bgl,
            &self.scene_bgl,
            &self.rt_gi_bgl,
            &self.post_bgl,
            &self.comp_bgl,
            self.config.format,
        );
        let err = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = err {
            eprintln!("WGSL hot-reload error in {}: {}", path, e);
            self.spawn_popup("WGSL Syntax Error (see console)", 255, 90, 90, self.log_w / 2 - 80, 120);
            false
        } else {
            self.pipes = new_pipes;
            println!("NOTE: Hot-reloaded WGSL shaders from {}", path);
            self.spawn_popup("WGSL Shaders Reloaded!", 120, 255, 160, self.log_w / 2 - 60, 120);
            true
        }
    }

    fn create_offscreen_targets(
        device: &wgpu::Device,
        post_bgl: &wgpu::BindGroupLayout,
        comp_bgl: &wgpu::BindGroupLayout,
        sampler_linear: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> OffscreenTargets {
        let w = width.max(1);
        let h = height.max(1);
        let bw = (w / 2).max(1);
        let bh = (h / 2).max(1);

        let make_hdr = |label: &str, tw: u32, th: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (hdr_tex, hdr_view) = make_hdr("hdr_scene", w, h);
        let (bloom_a_tex, bloom_a_view) = make_hdr("bloom_a", bw, bh);
        let (bloom_b_tex, bloom_b_view) = make_hdr("bloom_b", bw, bh);

        let make_ubuf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<PostParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let u_extract = make_ubuf("u_extract");
        let u_blur_h = make_ubuf("u_blur_h");
        let u_blur_v = make_ubuf("u_blur_v");
        let u_composite = make_ubuf("u_composite");

        let make_post_bg = |label: &str, view: &wgpu::TextureView, ubuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: post_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler_linear),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ubuf.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_extract = make_post_bg("bg_extract", &hdr_view, &u_extract);
        let bg_blur_h = make_post_bg("bg_blur_h", &bloom_a_view, &u_blur_h);
        let bg_blur_v = make_post_bg("bg_blur_v", &bloom_b_view, &u_blur_v);

        let bg_composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_composite"),
            layout: comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: u_composite.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
            ],
        });

        OffscreenTargets {
            width: w,
            height: h,
            bloom_w: bw,
            bloom_h: bh,
            _hdr_tex: hdr_tex,
            hdr_view,
            _bloom_a_tex: bloom_a_tex,
            bloom_a_view,
            _bloom_b_tex: bloom_b_tex,
            bloom_b_view,
            bg_extract,
            bg_blur_h,
            bg_blur_v,
            bg_composite,
            u_extract,
            u_blur_h,
            u_blur_v,
            u_composite,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_rgba_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_bgl: &wgpu::BindGroupLayout,
        sampler_linear: &wgpu::Sampler,
        sampler_nearest: &wgpu::Sampler,
        w: u32,
        h: u32,
        rgba: &[u8],
    ) -> GpuTex {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite_tex"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg_linear = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_lin"),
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
            label: Some("bg_near"),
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

        GpuTex {
            _tex: tex,
            _view: view,
            bg_linear,
            bg_nearest,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if self.config.width == width && self.config.height == height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.targets = Self::create_offscreen_targets(
            &self.device,
            &self.post_bgl,
            &self.comp_bgl,
            &self.sampler_linear,
            width,
            height,
        );
    }

    pub fn set_viewport(&mut self, x: i32, y: i32, w: i32, h: i32, log_w: i32, log_h: i32) {
        self.dst_x = x;
        self.dst_y = y;
        self.dst_w = w.max(1);
        self.dst_h = h.max(1);
        self.log_w = log_w.max(1);
        self.log_h = log_h.max(1);
    }

    pub fn begin_world_pass(&mut self, x_offset: i32) {
        self.in_world_pass = true;
        self.world_x_offset = x_offset;
        self.frame_lights.clear();

        // Advance world-anchored GPU particle simulation right before rendering world sprites
        let now_inst = Instant::now();
        let dt = now_inst.duration_since(self.last_particle_time).as_secs_f32();
        self.last_particle_time = now_inst;
        self.particles.update(
            dt,
            self.cam_world_x,
            self.cam_world_y,
            self.log_w as f32,
            self.log_h as f32,
            self.is_indoor,
            self.is_night,
            self.tuning.particles_enabled,
        );
    }

    pub fn end_world_pass(&mut self) {
        // Draw active GPU particles inside the world pass before HUD draws on top
        self.emit_particles();
        self.in_world_pass = false;
    }

    pub fn set_cam_subpixel(&mut self, fx: f32, fy: f32) {
        self.cam_sub_x = fx;
        self.cam_sub_y = fy;
    }

    pub fn set_cam_world_pos(&mut self, wx: f32, wy: f32) {
        self.cam_world_x = wx;
        self.cam_world_y = wy;
    }

    pub fn update_rt_grid(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        map_ox: f32,
        map_oy: f32,
        origin_x: i32,
        origin_y: i32,
    ) {
        let expected = (RT_GRID_W * RT_GRID_H * 4) as usize;
        if w == RT_GRID_W as usize && h == RT_GRID_H as usize && rgba.len() >= expected {
            self.rt_grid_cpu[..expected].copy_from_slice(&rgba[..expected]);
            self.rt_grid_dirty = true;
        }
        self.rt_map_ox = map_ox;
        self.rt_map_oy = map_oy;
        if self.rt_origin_init {
            self.rt_tile_dx = (origin_x - self.rt_prev_origin_x) as f32;
            self.rt_tile_dy = (origin_y - self.rt_prev_origin_y) as f32;
        } else {
            self.rt_origin_init = true;
            self.rt_tile_dx = 0.0;
            self.rt_tile_dy = 0.0;
        }
        self.rt_prev_origin_x = origin_x;
        self.rt_prev_origin_y = origin_y;
    }

    pub fn set_environment(&mut self, indoor: bool, hour: i32) {
        self.is_indoor = indoor;
        self.is_night = !(6..20).contains(&hour);
        crate::audio::set_env_mood(indoor, self.is_night);
    }

    pub fn record_rpg_gain(&mut self, exp_delta: i32, gold_delta: i32) {
        if exp_delta > 0 {
            self.session_exp += exp_delta as i64;
        }
        if gold_delta > 0 {
            self.session_gold += gold_delta as i64;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_point_light(
        &mut self,
        scrx: f32,
        scry: f32,
        x_offset: i32,
        radius_logical: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
        flicker: f32,
    ) {
        if self.frame_lights.len() >= MAX_POINT_LIGHTS {
            return;
        }
        let t = self.start_time.elapsed().as_secs_f32();
        let flick = if flicker > 0.0 {
            1.0 + (t * 9.5 + scrx * 0.13 + scry * 0.07).sin() * (0.08 * flicker)
                + (t * 17.3 + scrx * 0.29).cos() * (0.05 * flicker)
        } else {
            1.0
        };

        let px = self.map_lx(scrx + x_offset as f32);
        let py = self.map_ly(scry);
        let zoom = unsafe { crate::hd_zoom };
        let scale = (self.dst_w as f32 / self.log_w as f32) * zoom;
        let rad_px = (radius_logical * scale).max(8.0);

        self.frame_lights.push(PointLightGpu {
            pos_radius: [px, py, rad_px, intensity * flick],
            color_pad: [r, g, b, 0.0],
        });

        // Also stamp dynamic spell/lantern light into tile-space RT emissive grid so it casts multi-bounce GI!
        let rx = (scrx - self.rt_map_ox) * 0.05;
        let ry = (scry - self.rt_map_oy + 10.0) * 0.10;
        let tx = (0.5 * (ry + rx)).floor() as i32;
        let ty = (0.5 * (ry - rx)).floor() as i32;
        if tx >= 0 && tx < RT_GRID_W as i32 && ty >= 0 && ty < RT_GRID_H as i32 {
            let idx = ((ty as u32 * RT_GRID_W + tx as u32) * 4) as usize;
            let boost = (intensity * flick).clamp(0.0, 1.5);
            let er = (r * boost * 255.0).clamp(0.0, 255.0) as u8;
            let eg = (g * boost * 255.0).clamp(0.0, 255.0) as u8;
            let eb = (b * boost * 255.0).clamp(0.0, 255.0) as u8;
            self.rt_grid_cpu[idx] = self.rt_grid_cpu[idx].saturating_add(er);
            self.rt_grid_cpu[idx + 1] = self.rt_grid_cpu[idx + 1].saturating_add(eg);
            self.rt_grid_cpu[idx + 2] = self.rt_grid_cpu[idx + 2].saturating_add(eb);
            self.rt_grid_dirty = true;
        }
    }

    pub fn spawn_particles(&mut self, scrx: f32, scry: f32, x_offset: i32, r: f32, g: f32, b: f32, count: usize) {
        let piv_x = self.zoom_pivot_x();
        let piv_y = self.zoom_pivot_y();
        let wx = (scrx + x_offset as f32 + self.cam_sub_x) - piv_x + self.cam_world_x;
        let wy = (scry + self.cam_sub_y) - piv_y + self.cam_world_y;
        self.particles.spawn_burst(wx, wy, r, g, b, count, 55.0);
    }

    pub fn draw_shadow(
        &mut self,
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
        if !self.tuning.shadows_enabled {
            return;
        }
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let cx = scrx + x_offset as f32;
        let cy = scry + y_offset as f32;
        let px0 = self.map_lx(cx - rx);
        let py0 = self.map_ly(cy - ry);
        let px1 = self.map_lx(cx + rx);
        let py1 = self.map_ly(cy + ry);
        self.push_quad_px(
            TexKey::White,
            BlendKind::Alpha,
            sc,
            px0,
            py0,
            px1,
            py1,
            0.0,
            0.0,
            1.0,
            1.0,
            [0.0, 0.0, 0.0, alpha],
            [0.0, 1.0, 1.0, 0.0], // mode 1 = soft elliptical contact shadow
        );
    }

    fn emit_particles(&mut self) {
        let sc = self.full_viewport_scissor();
        let piv_x = self.zoom_pivot_x();
        let piv_y = self.zoom_pivot_y();
        let cam_wx = self.cam_world_x;
        let cam_wy = self.cam_world_y;
        let z = unsafe { crate::hd_zoom };
        let log_w = self.log_w as f32;
        let log_h = self.log_h as f32;

        let active: Vec<(f32, f32, f32, [f32; 4], f32)> = self
            .particles
            .particles
            .iter()
            .filter(|p| p.active)
            .filter_map(|p| {
                // Project world-anchored particle to zoomed logical viewport coordinates
                let lx = piv_x + (p.wx - cam_wx) * z;
                let ly = piv_y + (p.wy - cam_wy) * z;
                let sz = p.size * z;
                if lx + sz < 0.0 || lx - sz > log_w || ly + sz < 0.0 || ly - sz > log_h {
                    return None;
                }
                let frac = p.age / p.life.max(0.01);
                let fade = (frac * 5.0).min(1.0) * ((1.0 - frac) * 3.0).min(1.0);
                let twinkle = 0.72 + 0.28 * (p.age * 5.5 + p.phase).sin();
                Some((
                    lx,
                    ly,
                    sz,
                    [p.r, p.g, p.b, p.alpha * fade * twinkle],
                    p.emissive,
                ))
            })
            .collect();

        for (x, y, sz, col, emissive) in active {
            let px0 = self.map_raw_lx(x - sz);
            let py0 = self.map_raw_ly(y - sz);
            let px1 = self.map_raw_lx(x + sz);
            let py1 = self.map_raw_ly(y + sz);
            self.push_quad_px(
                TexKey::White,
                BlendKind::Additive,
                sc,
                px0,
                py0,
                px1,
                py1,
                0.0,
                0.0,
                1.0,
                1.0,
                col,
                [emissive, 2.0, 1.0, 0.0], // mode 2 = radial glowing particle
            );
        }
    }

    pub fn invalidate_sc(&mut self, sidx: usize) {
        if let Some(slot) = self.sprites.get_mut(sidx) {
            slot.tex = None;
            slot.built_hd = -1;
        }
    }

    pub fn invalidate_all_sprites(&mut self) {
        for slot in &mut self.sprites {
            slot.tex = None;
            slot.built_hd = -1;
        }
    }

    pub fn clear_frame(&mut self) {
        self.verts.clear();
        self.batches.clear();
    }

    #[inline]
    fn zoom_pivot_x(&self) -> f32 {
        400.0 + self.world_x_offset as f32
    }

    #[inline]
    fn zoom_pivot_y(&self) -> f32 {
        270.0
    }

    #[inline]
    fn map_lx(&self, lx: f32) -> f32 {
        let mut x = lx;
        if self.in_world_pass {
            x += self.cam_sub_x;
            let z = unsafe { crate::hd_zoom };
            if (z - 1.0).abs() > 0.001 {
                let px = self.zoom_pivot_x();
                x = px + (x - px) * z;
            }
        }
        self.dst_x as f32 + x * (self.dst_w as f32 / self.log_w as f32)
    }

    #[inline]
    fn map_ly(&self, ly: f32) -> f32 {
        let mut y = ly;
        if self.in_world_pass {
            y += self.cam_sub_y;
            let z = unsafe { crate::hd_zoom };
            if (z - 1.0).abs() > 0.001 {
                let py = self.zoom_pivot_y();
                y = py + (y - py) * z;
            }
        }
        self.dst_y as f32 + y * (self.dst_h as f32 / self.log_h as f32)
    }

    #[inline]
    fn map_raw_lx(&self, lx: f32) -> f32 {
        self.dst_x as f32 + lx * (self.dst_w as f32 / self.log_w as f32)
    }

    #[inline]
    fn map_raw_ly(&self, ly: f32) -> f32 {
        self.dst_y as f32 + ly * (self.dst_h as f32 / self.log_h as f32)
    }

    #[inline]
    fn px_to_ndc_x(&self, px: f32) -> f32 {
        (px / self.config.width as f32) * 2.0 - 1.0
    }

    #[inline]
    fn px_to_ndc_y(&self, py: f32) -> f32 {
        1.0 - (py / self.config.height as f32) * 2.0
    }

    fn compute_scissor(
        &self,
        clipsx: i32,
        clipsy: i32,
        clipex: i32,
        clipey: i32,
        x_offset: i32,
        y_offset: i32,
    ) -> [u32; 4] {
        let mut x0 = self.map_raw_lx((clipsx + x_offset) as f32).floor() as i32;
        let mut y0 = self.map_raw_ly((clipsy + y_offset) as f32).floor() as i32;
        let mut x1 = self.map_raw_lx((clipex + x_offset) as f32).ceil() as i32;
        let mut y1 = self.map_raw_ly((clipey + y_offset) as f32).ceil() as i32;

        x0 = x0.max(self.dst_x).max(0);
        y0 = y0.max(self.dst_y).max(0);
        x1 = x1.min(self.dst_x + self.dst_w).min(self.config.width as i32);
        y1 = y1.min(self.dst_y + self.dst_h).min(self.config.height as i32);

        if x1 <= x0 || y1 <= y0 {
            [0, 0, 0, 0]
        } else {
            [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32]
        }
    }

    fn full_viewport_scissor(&self) -> [u32; 4] {
        let x0 = self.dst_x.max(0);
        let y0 = self.dst_y.max(0);
        let x1 = (self.dst_x + self.dst_w).min(self.config.width as i32);
        let y1 = (self.dst_y + self.dst_h).min(self.config.height as i32);
        if x1 <= x0 || y1 <= y0 {
            [0, 0, 0, 0]
        } else {
            [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad_px(
        &mut self,
        tex_key: TexKey,
        blend: BlendKind,
        scissor: [u32; 4],
        px0: f32,
        py0: f32,
        px1: f32,
        py1: f32,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        color: [f32; 4],
        params: [f32; 4],
    ) {
        if scissor[2] == 0 || scissor[3] == 0 {
            return;
        }
        let x0 = self.px_to_ndc_x(px0);
        let y0 = self.px_to_ndc_y(py0);
        let x1 = self.px_to_ndc_x(px1);
        let y1 = self.px_to_ndc_y(py1);

        let start = self.verts.len() as u32;
        self.verts.extend_from_slice(&[
            QuadVertex { pos: [x0, y0], uv: [u0, v0], color, params },
            QuadVertex { pos: [x1, y0], uv: [u1, v0], color, params },
            QuadVertex { pos: [x1, y1], uv: [u1, v1], color, params },
            QuadVertex { pos: [x0, y0], uv: [u0, v0], color, params },
            QuadVertex { pos: [x1, y1], uv: [u1, v1], color, params },
            QuadVertex { pos: [x0, y1], uv: [u0, v1], color, params },
        ]);

        if let Some(last) = self.batches.last_mut() {
            if last.tex_key == tex_key
                && last.blend == blend
                && last.scissor == scissor
                && last.start_vert + last.vert_count == start
            {
                last.vert_count += 6;
                return;
            }
        }
        self.batches.push(DrawBatch {
            tex_key,
            blend,
            scissor,
            start_vert: start,
            vert_count: 6,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_sprite(
        &mut self,
        sidx: usize,
        sprite_id: i32,
        w: i32,
        h: i32,
        rgb565: *const u16,
        colorkey565: u16,
        apix_ptr: *const HdApix,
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
        rgbfx_freeze_lut: *const *const u16,
    ) {
        if w <= 0 || h <= 0 || rgb565.is_null() || sidx >= self.sprites.len() {
            return;
        }
        let hd_mode = crate::hd_sprites_enabled;
        let need_build = self.sprites[sidx].tex.is_none() || self.sprites[sidx].built_hd != hd_mode;
        if need_build {
            let (tw, th, rgba) = upscale::build_sprite_rgba(
                &mut self.png_cache,
                hd_mode != 0,
                sprite_id,
                w as usize,
                h as usize,
                rgb565,
                colorkey565,
                apix_ptr,
                acnt,
                grid,
                freeze,
                xoff,
                yoff,
                rgbfx_freeze_lut,
            );
            let tex = Self::upload_rgba_tex(
                &self.device,
                &self.queue,
                &self.tex_bgl,
                &self.sampler_linear,
                &self.sampler_nearest,
                tw,
                th,
                &rgba,
            );
            self.sprites[sidx].tex = Some(tex);
            self.sprites[sidx].built_hd = hd_mode;
        }

        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let px0 = self.map_lx((scrx + x_offset) as f32);
        let py0 = self.map_ly((scry + y_offset) as f32);
        let px1 = self.map_lx((scrx + x_offset + w) as f32);
        let py1 = self.map_ly((scry + y_offset + h) as f32);

        let is_world = if self.in_world_pass { 1.0 } else { 0.0 };
        let emissive = if self.in_world_pass && crate::hd_shader_mode == 2 {
            0.78
        } else {
            0.0
        };
        let env_mode = if self.in_world_pass {
            classify_env_sprite(sprite_id, crate::hd_underwater_flag != 0)
        } else {
            0.0
        };

        self.push_quad_px(
            TexKey::Sprite(sidx),
            BlendKind::Alpha,
            sc,
            px0,
            py0,
            px1,
            py1,
            0.0,
            0.0,
            1.0,
            1.0,
            [1.0, 1.0, 1.0, 1.0],
            [emissive, env_mode, 1.0, is_world],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fill_rect(
        &mut self,
        mut sx: i32,
        mut sy: i32,
        mut ex: i32,
        mut ey: i32,
        color565: u16,
        x_offset: i32,
        y_offset: i32,
        clipsx: i32,
        clipsy: i32,
        clipex: i32,
        clipey: i32,
    ) {
        sx = sx.max(clipsx);
        sy = sy.max(clipsy);
        ex = ex.min(clipex);
        ey = ey.min(clipey);
        if sx >= ex || sy >= ey {
            return;
        }
        let [r, g, b] = upscale::rgb565_to_rgb8(color565);
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let px0 = self.map_lx((sx + x_offset) as f32);
        let py0 = self.map_ly((sy + y_offset) as f32);
        let px1 = self.map_lx((ex + x_offset) as f32);
        let py1 = self.map_ly((ey + y_offset) as f32);
        self.push_quad_px(
            TexKey::White,
            BlendKind::Opaque,
            sc,
            px0,
            py0,
            px1,
            py1,
            0.0,
            0.0,
            1.0,
            1.0,
            [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn darken_rect(
        &mut self,
        mut sx: i32,
        mut sy: i32,
        mut ex: i32,
        mut ey: i32,
        x_offset: i32,
        y_offset: i32,
        clipsx: i32,
        clipsy: i32,
        clipex: i32,
        clipey: i32,
    ) {
        sx = sx.max(clipsx);
        sy = sy.max(clipsy);
        ex = ex.min(clipex);
        ey = ey.min(clipey);
        if sx >= ex || sy >= ey {
            return;
        }
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let px0 = self.map_lx((sx + x_offset) as f32);
        let py0 = self.map_ly((sy + y_offset) as f32);
        let px1 = self.map_lx((ex + x_offset) as f32);
        let py1 = self.map_ly((ey + y_offset) as f32);
        self.push_quad_px(
            TexKey::White,
            BlendKind::Alpha,
            sc,
            px0,
            py0,
            px1,
            py1,
            0.0,
            0.0,
            1.0,
            1.0,
            [0.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.0],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shaded_rect(
        &mut self,
        mut sx: i32,
        mut sy: i32,
        mut ex: i32,
        mut ey: i32,
        x_offset: i32,
        y_offset: i32,
        clipsx: i32,
        clipsy: i32,
        clipex: i32,
        clipey: i32,
    ) {
        sx = sx.max(clipsx);
        sy = sy.max(clipsy);
        ex = ex.min(clipex);
        ey = ey.min(clipey);
        if sx >= ex || sy >= ey {
            return;
        }
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let px0 = self.map_lx((sx + x_offset) as f32);
        let py0 = self.map_ly((sy + y_offset) as f32);
        let px1 = self.map_lx((ex + x_offset) as f32);
        let py1 = self.map_ly((ey + y_offset) as f32);
        self.push_quad_px(
            TexKey::White,
            BlendKind::Additive,
            sc,
            px0,
            py0,
            px1,
            py1,
            0.0,
            0.0,
            1.0,
            1.0,
            [0.5, 0.5, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_line(
        &mut self,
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
        let [r, g, b] = upscale::rgb565_to_rgb8(color565);
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        if sc[2] == 0 || sc[3] == 0 {
            return;
        }
        let x0 = self.map_lx((fx + x_offset) as f32);
        let y0 = self.map_ly((fy + y_offset) as f32);
        let x1 = self.map_lx((tx + x_offset) as f32);
        let y1 = self.map_ly((ty + y_offset) as f32);

        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = (dx * dx + dy * dy).sqrt().max(0.001);
        let half_w = (self.dst_w as f32 / self.log_w as f32).max(1.0) * 0.55;
        let nx = (-dy / len) * half_w;
        let ny = (dx / len) * half_w;

        let p0 = [self.px_to_ndc_x(x0 + nx), self.px_to_ndc_y(y0 + ny)];
        let p1 = [self.px_to_ndc_x(x0 - nx), self.px_to_ndc_y(y0 - ny)];
        let p2 = [self.px_to_ndc_x(x1 - nx), self.px_to_ndc_y(y1 - ny)];
        let p3 = [self.px_to_ndc_x(x1 + nx), self.px_to_ndc_y(y1 + ny)];
        let col = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        let emissive = if self.in_world_pass && unsafe { crate::hd_shader_mode } == 2 {
            1.1
        } else {
            0.0
        };
        let params = [emissive, 0.0, 1.0, if self.in_world_pass { 1.0 } else { 0.0 }];

        let start = self.verts.len() as u32;
        self.verts.extend_from_slice(&[
            QuadVertex { pos: p0, uv: [0.0, 0.0], color: col, params },
            QuadVertex { pos: p1, uv: [0.0, 1.0], color: col, params },
            QuadVertex { pos: p2, uv: [1.0, 1.0], color: col, params },
            QuadVertex { pos: p0, uv: [0.0, 0.0], color: col, params },
            QuadVertex { pos: p2, uv: [1.0, 1.0], color: col, params },
            QuadVertex { pos: p3, uv: [1.0, 0.0], color: col, params },
        ]);

        if let Some(last) = self.batches.last_mut() {
            if last.tex_key == TexKey::White
                && last.blend == BlendKind::Alpha
                && last.scissor == sc
                && last.start_vert + last.vert_count == start
            {
                last.vert_count += 6;
                return;
            }
        }
        self.batches.push(DrawBatch {
            tex_key: TexKey::White,
            blend: BlendKind::Alpha,
            scissor: sc,
            start_vert: start,
            vert_count: 6,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_pixel(
        &mut self,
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
        if x < clipsx || y < clipsy || x >= clipex || y >= clipey {
            return;
        }
        let [r, g, b] = upscale::rgb565_to_rgb8(color565);
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let px0 = self.map_lx((x + x_offset) as f32);
        let py0 = self.map_ly((y + y_offset) as f32);
        let sx = (self.dst_w as f32 / self.log_w as f32).max(1.0);
        let sy = (self.dst_h as f32 / self.log_h as f32).max(1.0);
        self.push_quad_px(
            TexKey::White,
            BlendKind::Opaque,
            sc,
            px0,
            py0,
            px0 + sx,
            py0 + sy,
            0.0,
            0.0,
            1.0,
            1.0,
            [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }

    unsafe fn ensure_fonts(&mut self) {
        if !self.ttf_fonts_ready {
            let specs = [(24, false, 10.5f32), (20, false, 8.8f32), (28, true, 12.5f32)];
            for (i, (px, bold, lh)) in specs.into_iter().enumerate() {
                let data = font::rasterize_ttf_atlas(px, bold, lh);
                let tex = Self::upload_rgba_tex(
                    &self.device,
                    &self.queue,
                    &self.tex_bgl,
                    &self.sampler_linear,
                    &self.sampler_nearest,
                    TTF_ATLAS_W,
                    TTF_ATLAS_H,
                    &data.pixels,
                );
                self.ttf_fonts[i] = TtfSlot {
                    tex: Some(tex),
                    raster_px: data.raster_px,
                    logical_h: data.logical_h,
                    glyphs: data.glyphs,
                };
            }
            self.ttf_fonts_ready = true;
        }
        if !self.bmp_fonts_ready && !font::fonta_shaded.is_null() {
            let bmp_ptrs: [*const font::DdFont; 9] = [
                font::fonta.as_ptr(),
                font::fontb.as_ptr(),
                font::fontc.as_ptr(),
                font::fonta_shaded,
                font::fontb_shaded,
                font::fontc_shaded,
                font::fonta_framed,
                font::fontb_framed,
                font::fontc_framed,
            ];
            for (i, &ptr) in bmp_ptrs.iter().enumerate() {
                let rgba = font::rasterize_bmp_font(ptr);
                self.bmp_fonts[i] = Some(Self::upload_rgba_tex(
                    &self.device,
                    &self.queue,
                    &self.tex_bgl,
                    &self.sampler_linear,
                    &self.sampler_nearest,
                    BMP_ATLAS_W,
                    BMP_ATLAS_H,
                    &rgba,
                ));
            }
            self.bmp_fonts_ready = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_bmp_run(
        &mut self,
        atlas_idx: usize,
        metric_idx: usize,
        lx: f32,
        ly: f32,
        color: [f32; 4],
        scissor: [u32; 4],
        bytes: &[u8],
        use_world_map: bool,
    ) {
        let mut cur_x = lx;
        let inv_w = 1.0 / BMP_ATLAS_W as f32;
        let inv_h = 1.0 / BMP_ATLAS_H as f32;

        for &b in bytes {
            if b == 0 || b == DDT {
                break;
            }
            if (32..127).contains(&b) {
                let col = (b as u32 % 16) * BMP_CELL;
                let row = (b as u32 / 16) * BMP_CELL;
                let u0 = col as f32 * inv_w;
                let v0 = row as f32 * inv_h;
                let u1 = (col + BMP_CELL) as f32 * inv_w;
                let v1 = (row + BMP_CELL) as f32 * inv_h;

                let (px0, py0, px1, py1) = if use_world_map {
                    (
                        self.map_lx(cur_x),
                        self.map_ly(ly),
                        self.map_lx(cur_x + BMP_CELL as f32),
                        self.map_ly(ly + BMP_CELL as f32),
                    )
                } else {
                    (
                        self.map_raw_lx(cur_x),
                        self.map_raw_ly(ly),
                        self.map_raw_lx(cur_x + BMP_CELL as f32),
                        self.map_raw_ly(ly + BMP_CELL as f32),
                    )
                };
                self.push_quad_px(
                    TexKey::BmpFont(atlas_idx),
                    BlendKind::Alpha,
                    scissor,
                    px0,
                    py0,
                    px1,
                    py1,
                    u0,
                    v0,
                    u1,
                    v1,
                    color,
                    [0.0, 0.0, 1.0, 0.0],
                );
            }
            cur_x += font::char_dim(metric_idx, b) as f32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_ttf_run(
        &mut self,
        font_idx: usize,
        lx: f32,
        ly: f32,
        color: [f32; 4],
        scissor: [u32; 4],
        bytes: &[u8],
        use_world_map: bool,
    ) {
        let fscale = self.ttf_fonts[font_idx].logical_h / self.ttf_fonts[font_idx].raster_px as f32;
        let inv_w = 1.0 / TTF_ATLAS_W as f32;
        let inv_h = 1.0 / TTF_ATLAS_H as f32;
        let mut cur_x = lx;

        for &b in bytes {
            if b == 0 || b == DDT {
                break;
            }
            let adv = font::char_dim(font_idx, b) as f32;
            if (32..127).contains(&b) {
                let g = self.ttf_fonts[font_idx].glyphs[b as usize];
                if g.valid && g.w > 0 && g.h > 0 {
                    let cx = (b as u32 % TTF_COLS) * TTF_CELL_W;
                    let cy = (b as u32 / TTF_COLS) * TTF_CELL_H;
                    let u0 = cx as f32 * inv_w;
                    let v0 = cy as f32 * inv_h;
                    let u1 = (cx + g.w) as f32 * inv_w;
                    let v1 = (cy + g.h) as f32 * inv_h;

                    let gx0 = cur_x + g.off_x as f32 * fscale;
                    let gy0 = ly + g.off_y as f32 * fscale - 1.5;
                    let gx1 = gx0 + g.w as f32 * fscale;
                    let gy1 = gy0 + g.h as f32 * fscale;

                    let (px0, py0, px1, py1) = if use_world_map {
                        (self.map_lx(gx0), self.map_ly(gy0), self.map_lx(gx1), self.map_ly(gy1))
                    } else {
                        (
                            self.map_raw_lx(gx0),
                            self.map_raw_ly(gy0),
                            self.map_raw_lx(gx1),
                            self.map_raw_ly(gy1),
                        )
                    };

                    self.push_quad_px(
                        TexKey::TtfFont(font_idx),
                        BlendKind::Alpha,
                        scissor,
                        px0,
                        py0,
                        px1,
                        py1,
                        u0,
                        v0,
                        u1,
                        v1,
                        color,
                        [0.0, 0.0, 1.0, 0.0],
                    );
                }
            }
            cur_x += adv;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_text(
        &mut self,
        mut sx: i32,
        sy: i32,
        color565: u16,
        flags: i32,
        bytes: &[u8],
        x_offset: i32,
        y_offset: i32,
        clipsx: i32,
        clipsy: i32,
        clipex: i32,
        clipey: i32,
    ) -> i32 {
        let font_idx = if (flags & DD_SMALL) != 0 {
            1
        } else if (flags & DD_BIG) != 0 {
            2
        } else {
            0
        };

        let mut width = 0;
        for &b in bytes {
            if b == 0 || b == DDT {
                break;
            }
            width += font::char_dim(font_idx, b);
        }

        if (flags & DD_CENTER) != 0 {
            sx -= width / 2;
        } else if (flags & DD_RIGHT) != 0 {
            sx -= width;
        }

        if sy >= clipey {
            return sx + width;
        }

        self.ensure_fonts();
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let [r, g, b] = upscale::rgb565_to_rgb8(color565);
        let col = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        let lx = (sx + x_offset) as f32;
        let ly = (sy + y_offset) as f32;

        if crate::hd_fonts_enabled != 0 {
            if (flags & DD_FRAME) != 0 {
                let blk = [0.0, 0.0, 0.0, 0.86];
                self.draw_ttf_run(font_idx, lx - 0.8, ly, blk, sc, bytes, true);
                self.draw_ttf_run(font_idx, lx + 0.8, ly, blk, sc, bytes, true);
                self.draw_ttf_run(font_idx, lx, ly - 0.8, blk, sc, bytes, true);
                self.draw_ttf_run(font_idx, lx, ly + 0.8, blk, sc, bytes, true);
            } else if (flags & DD_SHADE) != 0 {
                self.draw_ttf_run(font_idx, lx + 0.9, ly + 0.9, [0.0, 0.0, 0.0, 0.82], sc, bytes, true);
            }
            self.draw_ttf_run(font_idx, lx, ly, col, sc, bytes, true);
        } else {
            if (flags & DD_SHADE) != 0 {
                self.draw_bmp_run(3 + font_idx, font_idx, lx - 1.0, ly - 1.0, [0.0, 0.0, 0.0, 1.0], sc, bytes, true);
            } else if (flags & DD_FRAME) != 0 {
                self.draw_bmp_run(6 + font_idx, font_idx, lx - 1.0, ly - 1.0, [0.0, 0.0, 0.0, 1.0], sc, bytes, true);
            }
            self.draw_bmp_run(font_idx, font_idx, lx, ly, col, sc, bytes, true);
        }

        sx + width
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_text_char(
        &mut self,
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
        if !(0..=127).contains(&c) {
            return 0;
        }
        let font_idx = if big_font != 0 { 2 } else { 0 };
        self.ensure_fonts();
        let sc = self.compute_scissor(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
        let [r, g, b] = upscale::rgb565_to_rgb8(color565);
        let col = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        let tmp = [c as u8, 0];
        let lx = (sx + x_offset) as f32;
        let ly = (sy + y_offset) as f32;

        if crate::hd_fonts_enabled != 0 {
            self.draw_ttf_run(font_idx, lx + 0.7, ly + 0.7, [0.0, 0.0, 0.0, 0.78], sc, &tmp, true);
            self.draw_ttf_run(font_idx, lx, ly, col, sc, &tmp, true);
        } else {
            self.draw_bmp_run(font_idx, font_idx, lx, ly, col, sc, &tmp, true);
        }
        font::char_dim(font_idx, c as u8)
    }

    pub fn spawn_popup(&mut self, text: &str, r: u8, g: u8, b: u8, scrx: i32, scry: i32) {
        if text.is_empty() {
            return;
        }
        let now = unsafe { GetTickCount() };
        let mut slot = 0usize;
        let mut oldest = u32::MAX;
        for (i, p) in self.popups.iter().enumerate() {
            if !p.active {
                slot = i;
                break;
            }
            if p.start_ms < oldest {
                oldest = p.start_ms;
                slot = i;
            }
        }
        let p = &mut self.popups[slot];
        p.active = true;
        p.text = text.to_string();
        p.r = r;
        p.g = g;
        p.b = b;
        p.x = scrx as f32 + ((slot % 5) as f32 * 6.0 - 12.0);
        p.y = scry as f32;
        p.start_ms = now;
        p.dur_ms = 1400;
    }

    pub fn update_fps(&mut self) {
        let now = unsafe { GetTickCount() };
        self.fps_frames += 1;
        if self.fps_last_ms == 0 {
            self.fps_last_ms = now;
            return;
        }
        let dt = now.wrapping_sub(self.fps_last_ms);
        if dt >= 500 {
            self.cur_fps = self.fps_frames as f32 * 1000.0 / dt as f32;
            self.fps_frames = 0;
            self.fps_last_ms = now;
        }
    }

    // ========================================================================
    // Interactive Clickable / Draggable F12 Remaster & Shader Tuning Panel
    // ========================================================================

    fn panel_rect(&self) -> (f32, f32, f32, f32) {
        let pw = 340.0f32;
        let ph = 294.0f32;
        let ox = (self.log_w as f32 - pw) * 0.5;
        let oy = 46.0f32;
        (ox, oy, pw, ph)
    }

    /// Handle mouse events (logical screen coords 0..log_w, 0..log_h).
    /// Returns true if the F12 panel consumed the click/drag.
    pub fn handle_mouse(&mut self, lx: f32, ly: f32, event: i32) -> bool {
        // event: 0=move, 1=lbutton_down, 2=lbutton_up
        self.hover_mx = lx;
        self.hover_my = ly;

        if unsafe { crate::hd_show_overlay } == 0 {
            self.dragging_slider = None;
            return false;
        }

        let (ox, oy, pw, ph) = self.panel_rect();
        let slider_x = ox + 150.0;
        let slider_w = 138.0;
        let slider_y0 = oy + 126.0;
        let slider_step = 17.0;

        if event == 2 {
            let was = self.dragging_slider.is_some();
            self.dragging_slider = None;
            return was;
        }

        if event == 0 {
            if let Some(idx) = self.dragging_slider {
                let t = ((lx - slider_x) / slider_w).clamp(0.0, 1.0);
                self.apply_slider(idx, t);
                return true;
            }
            return false;
        }

        // event == 1 (LBUTTONDOWN)
        if lx < ox || lx > ox + pw || ly < oy || ly > oy + ph {
            return false;
        }

        // Check toggle buttons (2 columns x 5 rows starting at oy + 26)
        let btn_y0 = oy + 26.0;
        let btn_h = 16.0;
        let btn_gap = 18.0;
        let col_w = 154.0;
        for row in 0..5 {
            let by = btn_y0 + row as f32 * btn_gap;
            if ly >= by && ly <= by + btn_h {
                if lx >= ox + 10.0 && lx <= ox + 10.0 + col_w {
                    self.trigger_toggle(row * 2);
                    return true;
                }
                if lx >= ox + 174.0 && lx <= ox + 174.0 + col_w {
                    self.trigger_toggle(row * 2 + 1);
                    return true;
                }
            }
        }

        // Check 8 sliders (oy + 126, step 17)
        for idx in 0..8 {
            let sy = slider_y0 + idx as f32 * slider_step;
            if ly >= sy - 2.0 && ly <= sy + 14.0 && lx >= slider_x - 6.0 && lx <= slider_x + slider_w + 6.0 {
                self.dragging_slider = Some(idx);
                let t = ((lx - slider_x) / slider_w).clamp(0.0, 1.0);
                self.apply_slider(idx, t);
                return true;
            }
        }

        // Bottom action buttons: [Reload Shaders (Ctrl+R)] and [Reset Defaults]
        let act_y = oy + ph - 26.0;
        if ly >= act_y && ly <= act_y + 18.0 {
            if lx >= ox + 12.0 && lx <= ox + 176.0 {
                self.reload_shaders();
                return true;
            }
            if lx >= ox + 186.0 && lx <= ox + pw - 12.0 {
                self.tuning = RenderTuning::default();
                unsafe {
                    crate::hd_zoom = 1.0;
                    crate::hd_shader_mode = 2;
                }
                crate::audio::set_reverb_pct(45);
                self.spawn_popup("Settings Reset!", 255, 220, 110, self.log_w / 2 - 45, 120);
                return true;
            }
        }

        true // absorb clicks inside panel
    }

    fn trigger_toggle(&mut self, id: usize) {
        unsafe {
            match id {
                0 => crate::hd_shader_mode = (crate::hd_shader_mode + 2) % 3,
                1 => {
                    crate::hd_sprites_enabled = if crate::hd_sprites_enabled != 0 { 0 } else { 1 };
                    self.invalidate_all_sprites();
                }
                2 => self.tuning.water_fx = !self.tuning.water_fx,
                3 => self.tuning.particles_enabled = !self.tuning.particles_enabled,
                4 => self.tuning.shadows_enabled = !self.tuning.shadows_enabled,
                5 => self.tuning.show_rpg_stats = !self.tuning.show_rpg_stats,
                6 => {
                    crate::hd_interp_enabled = if crate::hd_interp_enabled != 0 { 0 } else { 1 };
                    if crate::hd_interp_enabled == 0 {
                        crate::hd_subtick_alpha = 0.0;
                    }
                }
                7 => crate::hd_fonts_enabled = if crate::hd_fonts_enabled != 0 { 0 } else { 1 },
                8 => crate::hd_show_fps = if crate::hd_show_fps != 0 { 0 } else { 1 },
                9 => self.tuning.rtgi_enabled = !self.tuning.rtgi_enabled,
                _ => {}
            }
        }
    }

    fn apply_slider(&mut self, idx: usize, t: f32) {
        match idx {
            0 => self.tuning.bloom_intensity = t,
            1 => self.tuning.cas_sharpness = t,
            2 => self.tuning.light_strength = t * 2.0,
            3 => self.tuning.night_tint = t,
            4 => unsafe {
                crate::hd_zoom = 0.75 + t * 1.25;
            },
            5 => crate::audio::set_sfx_vol((t * 100.0).round() as i32),
            6 => crate::audio::set_music_vol((t * 100.0).round() as i32),
            7 => crate::audio::set_reverb_pct((t * 100.0).round() as i32),
            _ => {}
        }
    }

    fn draw_ui_box(&mut self, lx: f32, ly: f32, lw: f32, lh: f32, rgba: [f32; 4], border: [f32; 4], sc: [u32; 4]) {
        let px0 = self.map_raw_lx(lx);
        let py0 = self.map_raw_ly(ly);
        let px1 = self.map_raw_lx(lx + lw);
        let py1 = self.map_raw_ly(ly + lh);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px1, py1, 0.0, 0.0, 1.0, 1.0, rgba, [0.0, 0.0, 1.0, 0.0]);

        let t = 1.0;
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px1, py0 + t, 0.0, 0.0, 1.0, 1.0, border, [0.0, 0.0, 1.0, 0.0]);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py1 - t, px1, py1, 0.0, 0.0, 1.0, 1.0, border, [0.0, 0.0, 1.0, 0.0]);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px0 + t, py1, 0.0, 0.0, 1.0, 1.0, border, [0.0, 0.0, 1.0, 0.0]);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px1 - t, py0, px1, py1, 0.0, 0.0, 1.0, 1.0, border, [0.0, 0.0, 1.0, 0.0]);
    }

    unsafe fn draw_overlay_text(
        &mut self,
        font_idx: usize,
        lx: f32,
        ly: f32,
        color: [f32; 4],
        sc: [u32; 4],
        text: &str,
    ) {
        let bytes = text.as_bytes();
        if crate::hd_fonts_enabled != 0 {
            self.draw_ttf_run(font_idx, lx, ly, color, sc, bytes, false);
        } else {
            self.draw_bmp_run(font_idx, font_idx, lx, ly, color, sc, bytes, false);
        }
    }

    unsafe fn render_popups_and_overlay(&mut self) {
        self.ensure_fonts();
        let sc = self.full_viewport_scissor();
        let now = GetTickCount();

        // 1. Floating XP / Gold / HP popups
        let active_popups: Vec<(String, f32, f32, [f32; 4])> = self
            .popups
            .iter_mut()
            .filter_map(|p| {
                if !p.active {
                    return None;
                }
                let elapsed = now.wrapping_sub(p.start_ms);
                if elapsed >= p.dur_ms {
                    p.active = false;
                    return None;
                }
                let t = elapsed as f32 / p.dur_ms as f32;
                let py = p.y - t * 38.0;
                let alpha = if t < 0.7 { 1.0 } else { 1.0 - (t - 0.7) / 0.3 };
                Some((
                    p.text.clone(),
                    p.x,
                    py,
                    [p.r as f32 / 255.0, p.g as f32 / 255.0, p.b as f32 / 255.0, alpha],
                ))
            })
            .collect();

        for (txt, px, py, col) in active_popups {
            self.draw_overlay_text(2, px + 1.0, py + 1.0, [0.0, 0.0, 0.0, col[3]], sc, &txt);
            self.draw_overlay_text(2, px, py, col, sc, &txt);
        }

        // 2. Live FPS, GPU backend & Zoom pill (F7)
        if crate::hd_show_fps != 0 {
            let z = crate::hd_zoom;
            let pill = format!(
                "{:.0} FPS | {} | {:.2}x | F12:Menu",
                self.cur_fps, self.backend_name, z
            );
            let w = 212.0f32;
            let x = self.log_w as f32 - w - 4.0;
            self.draw_ui_box(x, 4.0, w, 15.0, [0.05, 0.06, 0.10, 0.74], [0.42, 0.54, 0.72, 0.75], sc);
            self.draw_overlay_text(1, x + 6.0, 6.5, [0.75, 0.92, 1.0, 1.0], sc, &pill);
        }

        // 3. Compact RPG Session Telemetry Pill (XP/hr & Gold/hr)
        if self.tuning.show_rpg_stats && (self.session_exp > 0 || self.session_gold > 0) {
            let elapsed_hr = (self.session_start.elapsed().as_secs_f64() / 3600.0).max(1.0 / 3600.0);
            let exp_hr = (self.session_exp as f64 / elapsed_hr) as i64;
            let gold_hr = (self.session_gold as f64 / elapsed_hr) as i64;
            let stats = format!(
                "XP/hr: {}k  |  Gold/hr: {}g",
                exp_hr / 1000,
                gold_hr
            );
            let w = 212.0f32;
            let x = self.log_w as f32 - w - 4.0;
            self.draw_ui_box(x, 22.0, w, 14.0, [0.05, 0.08, 0.06, 0.72], [0.35, 0.65, 0.45, 0.70], sc);
            self.draw_overlay_text(1, x + 6.0, 24.5, [0.72, 0.96, 0.78, 1.0], sc, &stats);
        }

        // 4. Interactive Clickable / Draggable F12 Remaster & Shader Panel
        if crate::hd_show_overlay != 0 {
            let (ox, oy, pw, ph) = self.panel_rect();
            self.draw_ui_box(ox, oy, pw, ph, [0.04, 0.05, 0.09, 0.91], [0.55, 0.68, 0.88, 0.85], sc);
            self.draw_overlay_text(
                2,
                ox + 12.0,
                oy + 6.0,
                [1.0, 0.86, 0.44, 1.0],
                sc,
                "Astonia 3 Rust/wgpu Engine (F12)",
            );

            let fx_str = match crate::hd_shader_mode {
                2 => "FX: Full",
                1 => "FX: CAS",
                _ => "FX: OFF",
            };
            let toggles: [(&str, bool); 10] = [
                (fx_str, crate::hd_shader_mode > 0),
                (if crate::hd_sprites_enabled != 0 { "HD Sprites: ON" } else { "HD Sprites: OFF" }, crate::hd_sprites_enabled != 0),
                (if self.tuning.water_fx { "Water/Lava: ON" } else { "Water/Lava: OFF" }, self.tuning.water_fx),
                (if self.tuning.particles_enabled { "Particles: ON" } else { "Particles: OFF" }, self.tuning.particles_enabled),
                (if self.tuning.shadows_enabled { "Shadows: ON" } else { "Shadows: OFF" }, self.tuning.shadows_enabled),
                (if self.tuning.show_rpg_stats { "XP/hr HUD: ON" } else { "XP/hr HUD: OFF" }, self.tuning.show_rpg_stats),
                (if crate::hd_interp_enabled != 0 { "120 FPS: ON" } else { "120 FPS: OFF" }, crate::hd_interp_enabled != 0),
                (if crate::hd_fonts_enabled != 0 { "Font: TrueType" } else { "Font: Classic" }, crate::hd_fonts_enabled != 0),
                (if crate::hd_show_fps != 0 { "FPS Pill: ON" } else { "FPS Pill: OFF" }, crate::hd_show_fps != 0),
                (if self.tuning.rtgi_enabled { "Ray-Traced GI: ON" } else { "Ray-Traced GI: OFF" }, self.tuning.rtgi_enabled),
            ];

            let btn_y0 = oy + 26.0;
            let btn_h = 15.0;
            let btn_gap = 18.0;
            let col_w = 154.0;
            for (i, (label, active)) in toggles.iter().enumerate() {
                let row = i / 2;
                let col = i % 2;
                let bx = ox + if col == 0 { 10.0 } else { 174.0 };
                let by = btn_y0 + row as f32 * btn_gap;
                let hovered = self.hover_mx >= bx
                    && self.hover_mx <= bx + col_w
                    && self.hover_my >= by
                    && self.hover_my <= by + btn_h;
                let bg = if *active {
                    if hovered { [0.16, 0.34, 0.48, 0.95] } else { [0.11, 0.24, 0.36, 0.90] }
                } else if hovered {
                    [0.20, 0.22, 0.28, 0.95]
                } else {
                    [0.10, 0.11, 0.16, 0.85]
                };
                let bdr = if *active { [0.42, 0.78, 1.0, 0.9] } else { [0.40, 0.44, 0.55, 0.7] };
                self.draw_ui_box(bx, by, col_w, btn_h, bg, bdr, sc);
                self.draw_overlay_text(1, bx + 6.0, by + 3.0, [0.92, 0.96, 1.0, 1.0], sc, label);
            }

            // 8 Interactive Sliders
            let z = crate::hd_zoom;
            let sfx = crate::audio::get_sfx_vol();
            let mus = crate::audio::get_music_vol();
            let rev = crate::audio::get_reverb_pct();

            let sliders: [(&str, f32, String); 8] = [
                ("HDR Bloom", self.tuning.bloom_intensity, format!("{}%", (self.tuning.bloom_intensity * 100.0).round() as i32)),
                ("CAS Sharpen", self.tuning.cas_sharpness, format!("{}%", (self.tuning.cas_sharpness * 100.0).round() as i32)),
                ("Point Lights", self.tuning.light_strength * 0.5, format!("{:.1}x", self.tuning.light_strength)),
                ("Moonlit Tint", self.tuning.night_tint, format!("{}%", (self.tuning.night_tint * 100.0).round() as i32)),
                ("Camera Zoom", ((z - 0.75) / 1.25).clamp(0.0, 1.0), format!("{:.2}x", z)),
                ("SFX Volume", sfx as f32 / 100.0, format!("{}%", sfx)),
                ("Music Volume", mus as f32 / 100.0, format!("{}%", mus)),
                ("Space Reverb", rev as f32 / 100.0, format!("{}%", rev)),
            ];

            let slider_x = ox + 150.0;
            let slider_w = 138.0;
            let slider_y0 = oy + 126.0;
            let slider_step = 17.0;

            for (idx, (name, frac, val_str)) in sliders.iter().enumerate() {
                let sy = slider_y0 + idx as f32 * slider_step;
                self.draw_overlay_text(1, ox + 12.0, sy + 2.0, [0.84, 0.90, 0.96, 1.0], sc, name);
                // Track
                self.draw_ui_box(slider_x, sy + 3.0, slider_w, 7.0, [0.08, 0.10, 0.15, 0.95], [0.35, 0.42, 0.54, 0.8], sc);
                // Filled bar
                let fw = (slider_w * frac.clamp(0.0, 1.0)).max(2.0);
                let px0 = self.map_raw_lx(slider_x + 1.0);
                let py0 = self.map_raw_ly(sy + 4.0);
                let px1 = self.map_raw_lx(slider_x + fw - 1.0);
                let py1 = self.map_raw_ly(sy + 9.0);
                if px1 > px0 {
                    self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px1, py1, 0.0, 0.0, 1.0, 1.0, [0.30, 0.72, 1.0, 0.95], [0.0, 0.0, 1.0, 0.0]);
                }
                // Handle knob
                let kx = slider_x + slider_w * frac.clamp(0.0, 1.0) - 2.5;
                self.draw_ui_box(kx, sy + 1.0, 5.0, 11.0, [0.95, 0.97, 1.0, 1.0], [0.2, 0.4, 0.6, 1.0], sc);
                // Value readout
                self.draw_overlay_text(1, slider_x + slider_w + 8.0, sy + 2.0, [0.75, 0.92, 1.0, 1.0], sc, val_str);
            }

            // Bottom action buttons
            let act_y = oy + ph - 26.0;
            self.draw_ui_box(ox + 12.0, act_y, 164.0, 17.0, [0.12, 0.28, 0.18, 0.92], [0.40, 0.88, 0.55, 0.9], sc);
            self.draw_overlay_text(1, ox + 20.0, act_y + 4.0, [0.85, 1.0, 0.90, 1.0], sc, "Reload Shaders [Ctrl+R]");

            self.draw_ui_box(ox + 186.0, act_y, pw - 198.0, 17.0, [0.24, 0.14, 0.14, 0.90], [0.80, 0.45, 0.45, 0.85], sc);
            self.draw_overlay_text(1, ox + 204.0, act_y + 4.0, [1.0, 0.88, 0.88, 1.0], sc, "Reset Defaults");
        }
    }

    pub fn logical_size(&self) -> (f32, f32) {
        (self.log_w as f32, self.log_h as f32)
    }

    fn decode_embedded_png(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
        let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().ok()?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).ok()?;
        let w = info.width;
        let h = info.height;
        let raw = &buf[..info.buffer_size()];
        let rgba = match info.color_type {
            png::ColorType::Rgba => raw.to_vec(),
            png::ColorType::Rgb => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for ch in raw.chunks_exact(3) {
                    out.extend_from_slice(&[ch[0], ch[1], ch[2], 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for ch in raw.chunks_exact(2) {
                    out.extend_from_slice(&[ch[0], ch[0], ch[0], ch[1]]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for &v in raw {
                    out.extend_from_slice(&[v, v, v, 255]);
                }
                out
            }
            _ => return None,
        };
        Some((w, h, rgba))
    }

    fn ensure_login_assets(&mut self) {
        if self.login_assets_ready {
            return;
        }
        // Serif medieval typography (Georgia) for classic dark-fantasy CRPG login screen
        let specs = [(24, false, 10.5f32), (28, true, 12.5f32)];
        for (i, (px, bold, lh)) in specs.into_iter().enumerate() {
            let data = font::rasterize_ttf_atlas_face("Georgia", px, bold, lh);
            let tex = Self::upload_rgba_tex(
                &self.device,
                &self.queue,
                &self.tex_bgl,
                &self.sampler_linear,
                &self.sampler_nearest,
                TTF_ATLAS_W,
                TTF_ATLAS_H,
                &data.pixels,
            );
            self.login_fonts[i] = TtfSlot {
                tex: Some(tex),
                raster_px: data.raster_px,
                logical_h: data.logical_h,
                glyphs: data.glyphs,
            };
        }

        if let Some((w, h, rgba)) = Self::decode_embedded_png(include_bytes!("../../moac/res/login_bg.png")) {
            self.login_bg = Some(Self::upload_rgba_tex(
                &self.device,
                &self.queue,
                &self.tex_bgl,
                &self.sampler_linear,
                &self.sampler_nearest,
                w,
                h,
                &rgba,
            ));
        }

        if let Some((w, h, rgba)) = Self::decode_embedded_png(include_bytes!("../../moac/res/login_banner.png")) {
            self.login_banner = Some(Self::upload_rgba_tex(
                &self.device,
                &self.queue,
                &self.tex_bgl,
                &self.sampler_linear,
                &self.sampler_nearest,
                w,
                h,
                &rgba,
            ));
        }

        self.login_assets_ready = true;
    }

    fn measure_login_text(&self, font_idx: usize, scale: f32, text: &str) -> f32 {
        let slot = &self.login_fonts[font_idx.min(1)];
        let fscale = (slot.logical_h / slot.raster_px as f32) * scale;
        let mut w = 0.0f32;
        for b in text.bytes() {
            if (32..127).contains(&b) {
                let g = slot.glyphs[b as usize];
                if g.valid {
                    w += g.adv_x * fscale;
                }
            }
        }
        w
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_login_text(
        &mut self,
        font_idx: usize,
        scale: f32,
        lx: f32,
        ly: f32,
        color: [f32; 4],
        sc: [u32; 4],
        text: &str,
    ) -> f32 {
        let fidx = font_idx.min(1);
        let fscale = (self.login_fonts[fidx].logical_h / self.login_fonts[fidx].raster_px as f32) * scale;
        let inv_w = 1.0 / TTF_ATLAS_W as f32;
        let inv_h = 1.0 / TTF_ATLAS_H as f32;
        let mut cur_x = lx;

        for b in text.bytes() {
            if !(32..127).contains(&b) {
                continue;
            }
            let g = self.login_fonts[fidx].glyphs[b as usize];
            if g.valid && g.w > 0 && g.h > 0 {
                let cx = (b as u32 % TTF_COLS) * TTF_CELL_W;
                let cy = (b as u32 / TTF_COLS) * TTF_CELL_H;
                let u0 = cx as f32 * inv_w;
                let v0 = cy as f32 * inv_h;
                let u1 = (cx + g.w) as f32 * inv_w;
                let v1 = (cy + g.h) as f32 * inv_h;

                let gx0 = cur_x + g.off_x as f32 * fscale;
                let gy0 = ly + g.off_y as f32 * fscale;
                let gx1 = gx0 + g.w as f32 * fscale;
                let gy1 = gy0 + g.h as f32 * fscale;

                let px0 = self.map_raw_lx(gx0);
                let py0 = self.map_raw_ly(gy0);
                let px1 = self.map_raw_lx(gx1);
                let py1 = self.map_raw_ly(gy1);

                self.push_quad_px(
                    TexKey::LoginFont(fidx),
                    BlendKind::Alpha,
                    sc,
                    px0,
                    py0,
                    px1,
                    py1,
                    u0,
                    v0,
                    u1,
                    v1,
                    color,
                    [0.0, 0.0, 1.0, 0.0],
                );
            }
            if g.valid {
                cur_x += g.adv_x * fscale;
            }
        }
        cur_x
    }

    /// Beveled forged-iron & antique-bronze medieval frame (with optional corner rivets).
    #[allow(clippy::too_many_arguments)]
    fn draw_forged_frame(
        &mut self,
        lx: f32,
        ly: f32,
        lw: f32,
        lh: f32,
        fill: [f32; 4],
        hi: [f32; 4],
        lo: [f32; 4],
        rivets: bool,
        sc: [u32; 4],
    ) {
        let px0 = self.map_raw_lx(lx);
        let py0 = self.map_raw_ly(ly);
        let px1 = self.map_raw_lx(lx + lw);
        let py1 = self.map_raw_ly(ly + lh);

        // Main stone/iron fill
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px1, py1, 0.0, 0.0, 1.0, 1.0, fill, [0.0, 0.0, 1.0, 0.0]);

        // Top & left burnished bronze highlight bevel
        let t = 1.4;
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px1, py0 + t, 0.0, 0.0, 1.0, 1.0, hi, [0.0, 0.0, 1.0, 0.0]);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py0, px0 + t, py1, 0.0, 0.0, 1.0, 1.0, hi, [0.0, 0.0, 1.0, 0.0]);
        // Bottom & right forged shadow bevel
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px0, py1 - t, px1, py1, 0.0, 0.0, 1.0, 1.0, lo, [0.0, 0.0, 1.0, 0.0]);
        self.push_quad_px(TexKey::White, BlendKind::Alpha, sc, px1 - t, py0, px1, py1, 0.0, 0.0, 1.0, 1.0, lo, [0.0, 0.0, 1.0, 0.0]);

        if rivets {
            let rv = [0.68, 0.54, 0.34, 0.90];
            let inset = 4.5;
            let sz = 2.6;
            for (rx, ry) in [
                (lx + inset, ly + inset),
                (lx + lw - inset - sz, ly + inset),
                (lx + inset, ly + lh - inset - sz),
                (lx + lw - inset - sz, ly + lh - inset - sz),
            ] {
                self.push_quad_px(
                    TexKey::White,
                    BlendKind::Alpha,
                    sc,
                    self.map_raw_lx(rx),
                    self.map_raw_ly(ry),
                    self.map_raw_lx(rx + sz),
                    self.map_raw_ly(ry + sz),
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    rv,
                    [0.0, 0.0, 1.0, 0.0],
                );
            }
        }
    }

    pub unsafe fn render_login_frame(&mut self, state: &crate::login::LoginState) {
        use crate::login::{LoginField, LoginLayout, Rect};

        self.ensure_login_assets();
        self.verts.clear();
        self.batches.clear();
        self.frame_lights.clear();
        self.in_world_pass = false;

        let log_w = self.log_w as f32;
        let log_h = self.log_h as f32;
        let sc = self.full_viewport_scissor();
        let t = state.opened_at.elapsed().as_secs_f32();
        let lay = LoginLayout::compute(log_w, log_h);

        // 1. Oil-painted dark-fantasy Gothic courtyard backdrop (aspect-cover so 16:9 & 4:3 never stretch)
        let vp_aspect = log_w / log_h.max(1.0);
        let img_aspect = 16.0 / 9.0;
        let (u0, u1) = if vp_aspect < img_aspect {
            let frac = vp_aspect / img_aspect;
            let margin = (1.0 - frac) * 0.5;
            (margin, 1.0 - margin)
        } else {
            (0.0, 1.0)
        };
        let px0 = self.map_raw_lx(0.0);
        let py0 = self.map_raw_ly(0.0);
        let px1 = self.map_raw_lx(log_w);
        let py1 = self.map_raw_ly(log_h);

        if self.login_bg.is_some() {
            self.push_quad_px(
                TexKey::LoginBg,
                BlendKind::Opaque,
                sc,
                px0,
                py0,
                px1,
                py1,
                u0,
                0.0,
                u1,
                1.0,
                [0.92, 0.89, 0.85, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            );
        } else {
            self.push_quad_px(
                TexKey::White,
                BlendKind::Opaque,
                sc,
                px0,
                py0,
                px1,
                py1,
                0.0,
                0.0,
                1.0,
                1.0,
                [0.05, 0.045, 0.04, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            );
        }

        // Subtle live flickering torchlight anchored directly over the two wrought-iron wall torches
        let map_u = |u: f32| -> f32 { ((u - u0) / (u1 - u0).max(0.001)) * log_w };
        let flick_l = 0.88 + 0.12 * (t * 8.3).sin() + 0.06 * (t * 15.1).cos();
        let flick_r = 0.88 + 0.12 * (t * 7.7 + 1.9).sin() + 0.06 * (t * 13.9).cos();
        for (tu, ty, flick) in [(0.122f32, 0.305f32, flick_l), (0.882f32, 0.305f32, flick_r)] {
            let tx = map_u(tu);
            let ty_px = ty * log_h;
            if tx > -120.0 && tx < log_w + 120.0 {
                let rad = 115.0 * flick;
                self.push_quad_px(
                    TexKey::White,
                    BlendKind::Additive,
                    sc,
                    self.map_raw_lx(tx - rad),
                    self.map_raw_ly(ty_px - rad),
                    self.map_raw_lx(tx + rad),
                    self.map_raw_ly(ty_px + rad),
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    [0.95, 0.48, 0.12, 0.24 * flick],
                    [0.65, 2.0, 1.0, 0.0],
                );
                // Tiny rising embers drifting up from each torch flame
                for e in 0..5 {
                    let fe = e as f32;
                    let life = (t * (0.45 + fe * 0.09) + fe * 0.23).fract();
                    let ex = tx + (t * 2.1 + fe * 2.3).sin() * (4.0 + life * 14.0);
                    let ey = ty_px - 8.0 - life * 75.0;
                    let alpha = (1.0 - life) * (life * 4.0).min(1.0) * 0.65;
                    let sz = 1.4 + (1.0 - life) * 1.1;
                    self.push_quad_px(
                        TexKey::White,
                        BlendKind::Additive,
                        sc,
                        self.map_raw_lx(ex - sz),
                        self.map_raw_ly(ey - sz),
                        self.map_raw_lx(ex + sz),
                        self.map_raw_ly(ey + sz),
                        0.0,
                        0.0,
                        1.0,
                        1.0,
                        [1.0, 0.62, 0.18, alpha],
                        [0.9, 2.0, 1.0, 0.0],
                    );
                }
            }
        }

        // 2. Centered Hammered-Iron & Weathered Obsidian Stone Panel
        // Soft drop shadow behind panel
        self.push_quad_px(
            TexKey::White,
            BlendKind::Alpha,
            sc,
            self.map_raw_lx(lay.card.x - 6.0),
            self.map_raw_ly(lay.card.y - 5.0),
            self.map_raw_lx(lay.card.x + lay.card.w + 8.0),
            self.map_raw_ly(lay.card.y + lay.card.h + 10.0),
            0.0,
            0.0,
            1.0,
            1.0,
            [0.01, 0.008, 0.006, 0.72],
            [0.0, 0.0, 1.0, 0.0],
        );
        // Outer iron casing
        self.draw_forged_frame(
            lay.card.x,
            lay.card.y,
            lay.card.w,
            lay.card.h,
            [0.075, 0.065, 0.055, 0.92],
            [0.54, 0.43, 0.28, 0.92],
            [0.18, 0.14, 0.10, 0.95],
            true,
            sc,
        );
        // Subtle recessed inner bronze trim line
        self.draw_forged_frame(
            lay.card.x + 4.0,
            lay.card.y + 4.0,
            lay.card.w - 8.0,
            lay.card.h - 8.0,
            [0.0, 0.0, 0.0, 0.0],
            [0.22, 0.17, 0.12, 0.80],
            [0.42, 0.33, 0.21, 0.72],
            false,
            sc,
        );

        // 3. Authentic original Astonia 3 engraved logo banner (startup.bmp)
        let b = lay.banner;
        self.draw_forged_frame(
            b.x - 1.0,
            b.y - 1.0,
            b.w + 2.0,
            b.h + 2.0,
            [0.05, 0.04, 0.03, 0.95],
            [0.24, 0.19, 0.13, 0.95],
            [0.58, 0.46, 0.30, 0.90],
            false,
            sc,
        );
        if self.login_banner.is_some() {
            self.push_quad_px(
                TexKey::LoginBanner,
                BlendKind::Opaque,
                sc,
                self.map_raw_lx(b.x),
                self.map_raw_ly(b.y),
                self.map_raw_lx(b.x + b.w),
                self.map_raw_ly(b.y + b.h),
                0.0,
                0.0,
                1.0,
                1.0,
                [0.95, 0.92, 0.88, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            );
        } else {
            let tw = self.measure_login_text(1, 1.75, "ASTONIA III");
            self.draw_login_text(1, 1.75, b.x + (b.w - tw) * 0.5, b.y + 14.0, [0.90, 0.85, 0.76, 1.0], sc, "ASTONIA III");
        }

        // 4. Saved Character Iron Plaques
        let (pills, new_btn) = lay.profile_rects(state.profiles.len());
        for (idx, (pill, del)) in pills.iter().enumerate() {
            if let Some(p) = state.profiles.get(idx) {
                let selected = state.username.eq_ignore_ascii_case(&p.name);
                let hovered = pill.contains(state.hover_x, state.hover_y);
                let bg = if selected {
                    [0.22, 0.16, 0.10, 0.96]
                } else if hovered {
                    [0.14, 0.12, 0.09, 0.95]
                } else {
                    [0.10, 0.085, 0.072, 0.92]
                };
                let hi = if selected {
                    [0.72, 0.56, 0.34, 0.96]
                } else {
                    [0.36, 0.29, 0.20, 0.85]
                };
                let lo = [0.06, 0.05, 0.04, 0.95];
                self.draw_forged_frame(pill.x, pill.y, pill.w, pill.h, bg, hi, lo, false, sc);

                let short_name: String = p.name.chars().take(8).collect();
                let tc = if selected {
                    [0.95, 0.88, 0.72, 1.0]
                } else {
                    [0.76, 0.70, 0.60, 1.0]
                };
                self.draw_login_text(0, 0.92, pill.x + 6.0, pill.y + 5.0, tc, sc, &short_name);

                let del_col = if del.contains(state.hover_x, state.hover_y) {
                    [0.92, 0.36, 0.30, 1.0]
                } else {
                    [0.48, 0.42, 0.35, 0.85]
                };
                self.draw_login_text(0, 0.85, del.x + 3.0, pill.y + 5.0, del_col, sc, "x");
            }
        }
        let new_hov = new_btn.contains(state.hover_x, state.hover_y);
        self.draw_forged_frame(
            new_btn.x,
            new_btn.y,
            new_btn.w,
            new_btn.h,
            if new_hov { [0.16, 0.13, 0.10, 0.95] } else { [0.10, 0.085, 0.072, 0.90] },
            [0.40, 0.32, 0.22, 0.85],
            [0.06, 0.05, 0.04, 0.95],
            false,
            sc,
        );
        self.draw_login_text(0, 0.88, new_btn.x + 9.0, new_btn.y + 5.0, [0.80, 0.73, 0.62, 1.0], sc, "+ New");

        // 5. Recessed Obsidian Input Wells
        let blink_on = ((t * 2.0) as i32) % 2 == 0;
        let masked_pass: String = "*".repeat(state.password.len());
        let pass_display = if state.show_password {
            state.password.as_str()
        } else {
            masked_pass.as_str()
        };

        let fields: [(&str, Rect, &str, &str, LoginField); 3] = [
            ("Character Name", lay.user_box, state.username.as_str(), "Enter character name", LoginField::Username),
            ("Account Password", lay.pass_box, pass_display, "Enter password", LoginField::Password),
            ("Realm Server", lay.server_box, state.server.as_str(), "127.0.0.1:5556", LoginField::Server),
        ];

        for (label, r, val, placeholder, kind) in fields {
            let focused = state.focus == kind;
            let lbl_col = if focused {
                [0.88, 0.75, 0.50, 1.0]
            } else {
                [0.68, 0.61, 0.51, 0.96]
            };
            self.draw_login_text(0, 0.90, r.x, r.y - 14.0, lbl_col, sc, label);

            let bg = if focused {
                [0.055, 0.048, 0.040, 0.98]
            } else {
                [0.038, 0.033, 0.028, 0.96]
            };
            // Inset well bevel (dark top/left, lighter bottom/right) — lights up warm bronze on focus
            let (top_b, bot_b) = if focused {
                ([0.76, 0.58, 0.32, 0.98], [0.54, 0.41, 0.23, 0.95])
            } else if r.contains(state.hover_x, state.hover_y) {
                ([0.34, 0.28, 0.21, 0.92], [0.46, 0.37, 0.26, 0.92])
            } else {
                ([0.16, 0.13, 0.10, 0.95], [0.36, 0.29, 0.21, 0.88])
            };
            self.draw_forged_frame(r.x, r.y, r.w, r.h, bg, top_b, bot_b, false, sc);

            let end_x = if val.is_empty() {
                self.draw_login_text(0, 0.96, r.x + 9.0, r.y + 7.5, [0.40, 0.36, 0.30, 0.88], sc, placeholder);
                r.x + 9.0
            } else {
                self.draw_login_text(0, 1.02, r.x + 9.0, r.y + 7.0, [0.92, 0.87, 0.77, 1.0], sc, val)
            };

            if focused && blink_on {
                let cx = (end_x + 1.5).min(r.x + r.w - 6.0);
                self.push_quad_px(
                    TexKey::White,
                    BlendKind::Alpha,
                    sc,
                    self.map_raw_lx(cx),
                    self.map_raw_ly(r.y + 6.0),
                    self.map_raw_lx(cx + 1.5),
                    self.map_raw_ly(r.y + r.h - 6.0),
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    [0.90, 0.76, 0.48, 0.98],
                    [0.0, 0.0, 1.0, 0.0],
                );
            }
        }

        // Show/Hide password iron button
        let sp = lay.show_pass_btn;
        let sp_hov = sp.contains(state.hover_x, state.hover_y);
        self.draw_forged_frame(
            sp.x,
            sp.y,
            sp.w,
            sp.h,
            if sp_hov { [0.18, 0.14, 0.11, 0.96] } else { [0.11, 0.09, 0.075, 0.94] },
            [0.44, 0.35, 0.24, 0.88],
            [0.08, 0.06, 0.05, 0.95],
            false,
            sc,
        );
        let sp_lbl = if state.show_password { "Hide" } else { "Show" };
        let sp_tw = self.measure_login_text(0, 0.92, sp_lbl);
        self.draw_login_text(0, 0.92, sp.x + (sp.w - sp_tw) * 0.5, sp.y + 7.5, [0.82, 0.75, 0.64, 1.0], sc, sp_lbl);

        // 6. Grounded Medieval Iron-Framed Checkboxes (2x2 — zero neon!)
        let toggles: [(Rect, &str, bool); 4] = [
            (
                lay.btn_windowed,
                if state.windowed { "Windowed Mode" } else { "Borderless Fullscreen" },
                state.windowed,
            ),
            (lay.btn_widescreen, "Widescreen 16:9", state.widescreen),
            (lay.btn_sound, "Sound & Music", state.enable_sound),
            (lay.btn_save_pwd, "Remember Login", state.save_pwd),
        ];

        for (r, txt, on) in toggles {
            let hov = r.contains(state.hover_x, state.hover_y);
            let bg = if hov {
                [0.14, 0.115, 0.092, 0.95]
            } else {
                [0.095, 0.080, 0.068, 0.90]
            };
            self.draw_forged_frame(
                r.x,
                r.y,
                r.w,
                r.h,
                bg,
                [0.34, 0.27, 0.19, 0.82],
                [0.06, 0.05, 0.04, 0.95],
                false,
                sc,
            );
            // Small recessed brass checkbox square
            let bx = r.x + 8.0;
            let by = r.y + 7.0;
            let bsz = 11.0;
            self.draw_forged_frame(
                bx,
                by,
                bsz,
                bsz,
                [0.04, 0.035, 0.03, 0.98],
                [0.16, 0.13, 0.10, 0.95],
                [0.44, 0.35, 0.24, 0.90],
                false,
                sc,
            );
            if on {
                self.push_quad_px(
                    TexKey::White,
                    BlendKind::Alpha,
                    sc,
                    self.map_raw_lx(bx + 2.6),
                    self.map_raw_ly(by + 2.6),
                    self.map_raw_lx(bx + bsz - 2.6),
                    self.map_raw_ly(by + bsz - 2.6),
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    [0.78, 0.58, 0.26, 0.96],
                    [0.0, 0.0, 1.0, 0.0],
                );
            }
            let tc = if on { [0.88, 0.82, 0.72, 1.0] } else { [0.62, 0.56, 0.48, 1.0] };
            self.draw_login_text(0, 0.92, r.x + 26.0, r.y + 6.5, tc, sc, txt);
        }

        // 7. Error message or quiet keybind hint
        if !state.error_msg.is_empty() {
            let ew = self.measure_login_text(0, 0.92, &state.error_msg);
            self.draw_login_text(
                0,
                0.92,
                lay.ix + (lay.inner_w - ew) * 0.5,
                lay.status_y,
                [0.92, 0.38, 0.32, 1.0],
                sc,
                &state.error_msg,
            );
        } else {
            let hint = "Enter: Play   -   Tab: Next Field   -   F11: Fullscreen   -   F12: Engine Menu";
            let hw = self.measure_login_text(0, 0.84, hint);
            self.draw_login_text(
                0,
                0.84,
                lay.ix + (lay.inner_w - hw) * 0.5,
                lay.status_y + 2.0,
                [0.54, 0.48, 0.40, 0.92],
                sc,
                hint,
            );
        }

        // 8. Forged Crimson "Enter World" Button + Dark Iron "Quit" Button
        let pb = lay.btn_play;
        let pb_hov = pb.contains(state.hover_x, state.hover_y);
        self.draw_forged_frame(
            pb.x,
            pb.y,
            pb.w,
            pb.h,
            if pb_hov { [0.46, 0.14, 0.10, 0.98] } else { [0.35, 0.10, 0.075, 0.96] },
            if pb_hov { [0.86, 0.68, 0.40, 0.98] } else { [0.68, 0.53, 0.31, 0.95] },
            [0.14, 0.05, 0.04, 0.98],
            true,
            sc,
        );
        let play_txt = "Enter World";
        let ptw = self.measure_login_text(1, 1.18, play_txt);
        // Subtle text drop shadow for engraved lettering look
        self.draw_login_text(
            1,
            1.18,
            pb.x + (pb.w - ptw) * 0.5 + 1.0,
            pb.y + 11.5,
            [0.04, 0.02, 0.01, 0.90],
            sc,
            play_txt,
        );
        self.draw_login_text(
            1,
            1.18,
            pb.x + (pb.w - ptw) * 0.5,
            pb.y + 10.5,
            [0.95, 0.89, 0.76, 1.0],
            sc,
            play_txt,
        );

        let qbtn = lay.btn_quit;
        let q_hov = qbtn.contains(state.hover_x, state.hover_y);
        self.draw_forged_frame(
            qbtn.x,
            qbtn.y,
            qbtn.w,
            qbtn.h,
            if q_hov { [0.19, 0.15, 0.12, 0.96] } else { [0.11, 0.095, 0.082, 0.94] },
            if q_hov { [0.58, 0.46, 0.30, 0.95] } else { [0.38, 0.30, 0.21, 0.88] },
            [0.05, 0.04, 0.035, 0.98],
            false,
            sc,
        );
        let q_lbl = "Quit";
        let qbw = self.measure_login_text(1, 1.05, q_lbl);
        self.draw_login_text(
            1,
            1.05,
            qbtn.x + (qbtn.w - qbw) * 0.5,
            qbtn.y + 11.5,
            [0.82, 0.76, 0.66, 1.0],
            sc,
            q_lbl,
        );

        // Quiet subtle engine credit in bottom-right corner
        let credit = format!("{}  -  {}", self.backend_name, self.adapter_name);
        let cw = self.measure_login_text(0, 0.80, &credit);
        self.draw_login_text(
            0,
            0.80,
            log_w - cw - 10.0,
            log_h - 16.0,
            [0.52, 0.47, 0.40, 0.75],
            sc,
            &credit,
        );

        self.submit_frame();
    }
    pub unsafe fn present(&mut self) {
        self.update_fps();
        self.render_popups_and_overlay();
        self.submit_frame();
    }

    unsafe fn submit_frame(&mut self) {

        // Upload scene uniforms (time, dynamic lights, moonlit night tint)
        let mut lights_arr = [PointLightGpu::zeroed(); MAX_POINT_LIGHTS];
        let lcnt = self.frame_lights.len().min(MAX_POINT_LIGHTS);
        lights_arr[..lcnt].copy_from_slice(&self.frame_lights[..lcnt]);

        let nt = self.tuning.night_tint;
        // Blend between neutral (1,1,1) and rich moonlit indigo-blue shadow tint
        let ambient_rgb = if self.is_indoor {
            [1.0 - 0.08 * nt, 1.0 - 0.10 * nt, 1.0 + 0.06 * nt]
        } else {
            [1.0 - 0.22 * nt, 1.0 - 0.10 * nt, 1.0 + 0.28 * nt]
        };

        let rt_active = self.tuning.rtgi_enabled && crate::hd_shader_mode > 0 && self.rt_origin_init;
        let rt_gi_str = if rt_active {
            (0.95 * self.tuning.light_strength).clamp(0.0, 2.2)
        } else {
            0.0
        };
        self.rt_frame_idx = self.rt_frame_idx.wrapping_add(1);

        // Upload 73x73 tile-space occluder & emissive grid when updated
        if self.rt_grid_dirty {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.rt_grid_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.rt_grid_cpu,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(RT_GRID_W * 4),
                    rows_per_image: Some(RT_GRID_H),
                },
                wgpu::Extent3d {
                    width: RT_GRID_W,
                    height: RT_GRID_H,
                    depth_or_array_layers: 1,
                },
            );
            self.rt_grid_dirty = false;
        }

        let scene_u = SceneUniforms {
            screen_size: [self.targets.width as f32, self.targets.height as f32],
            time_sec: self.start_time.elapsed().as_secs_f32(),
            light_count: lcnt as u32,
            ambient_tint: [
                ambient_rgb[0],
                ambient_rgb[1],
                ambient_rgb[2],
                if crate::hd_shader_mode > 0 {
                    self.tuning.light_strength
                } else {
                    0.0
                },
            ],
            extra: [
                (self.tuning.bloom_intensity * 2.2).clamp(0.0, 2.0),
                if self.tuning.water_fx && crate::hd_shader_mode > 0 { 1.0 } else { 0.0 },
                rt_gi_str,
                (self.rt_frame_idx & 0xFFFF) as f32,
            ],
            vp_rect: [
                self.dst_x as f32,
                self.dst_y as f32,
                self.dst_w as f32,
                self.dst_h as f32,
            ],
            cam_iso: [
                self.log_w as f32,
                self.log_h as f32,
                self.world_x_offset as f32 + self.cam_sub_x,
                self.cam_sub_y,
            ],
            cam_zoom: [
                crate::hd_zoom,
                self.zoom_pivot_x(),
                self.zoom_pivot_y(),
                0.0,
            ],
            map_origin: [
                self.rt_map_ox,
                self.rt_map_oy,
                RT_GRID_W as f32,
                RT_GRID_H as f32,
            ],
            rt_reproj: [
                self.rt_tile_dx,
                self.rt_tile_dy,
                if rt_active { 0.85 } else { 0.0 },
                if rt_active { 0.92 } else { 0.0 },
            ],
            lights: lights_arr,
        };
        self.queue
            .write_buffer(&self.u_scene, 0, bytemuck::bytes_of(&scene_u));

        // Grow GPU vertex buffer if needed
        if self.verts.len() > self.vbuf_cap {
            self.vbuf_cap = self.verts.len().next_power_of_two();
            self.vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quad_vbuf"),
                size: (self.vbuf_cap * std::mem::size_of::<QuadVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !self.verts.is_empty() {
            self.queue
                .write_buffer(&self.vbuf, 0, bytemuck::cast_slice(&self.verts));
        }

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                self.verts.clear();
                self.batches.clear();
                return;
            }
            Err(_) => {
                self.verts.clear();
                self.batches.clear();
                return;
            }
        };
        let swap_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let shader_mode = crate::hd_shader_mode;
        let use_bloom = shader_mode == 2 && self.tuning.bloom_intensity > 0.005;
        let cas_sharp = if shader_mode >= 1 {
            self.tuning.cas_sharpness
        } else {
            0.0
        };
        let bloom_int = if use_bloom {
            self.tuning.bloom_intensity
        } else {
            0.0
        };
        let vig = if shader_mode == 2 { 0.14 } else { 0.0 };

        let p_extract = PostParams {
            texel_size: [
                1.0 / self.targets.width as f32,
                1.0 / self.targets.height as f32,
            ],
            direction: [0.0, 0.0],
            bloom_intensity: bloom_int,
            cas_sharpness: cas_sharp,
            vignette_strength: vig,
            bloom_threshold: 0.90,
        };
        let p_blur_h = PostParams {
            texel_size: [
                1.0 / self.targets.bloom_w as f32,
                1.0 / self.targets.bloom_h as f32,
            ],
            direction: [1.0, 0.0],
            ..p_extract
        };
        let p_blur_v = PostParams {
            direction: [0.0, 1.0],
            ..p_blur_h
        };
        self.queue
            .write_buffer(&self.targets.u_extract, 0, bytemuck::bytes_of(&p_extract));
        self.queue
            .write_buffer(&self.targets.u_blur_h, 0, bytemuck::bytes_of(&p_blur_h));
        self.queue
            .write_buffer(&self.targets.u_blur_v, 0, bytemuck::bytes_of(&p_blur_v));
        self.queue
            .write_buffer(&self.targets.u_composite, 0, bytemuck::bytes_of(&p_extract));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("astonia_frame"),
            });

        // Pass 0: 2.5D GPU Path-Traced Multi-Bounce Global Illumination (146x146 ping-pong HDR)
        let write_a = self.rt_ping == 0;
        if rt_active {
            let (dst_view, src_bg) = if write_a {
                (&self.rt_gi_a_view, &self.bg_rt_gi_from_b)
            } else {
                (&self.rt_gi_b_view, &self.bg_rt_gi_from_a)
            };
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_gi_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipes.rt_gi);
            rp.set_bind_group(0, src_bg, &[]);
            rp.draw(0..3, 0..1);
            self.rt_ping = 1 - self.rt_ping;
        }
        let bg_scene_cur = if write_a { &self.bg_scene_a } else { &self.bg_scene_b };

        // Pass 1: Scene -> HDR Offscreen Target
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene_hdr"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if !self.batches.is_empty() {
                rp.set_vertex_buffer(0, self.vbuf.slice(..));
                let hd_linear = crate::hd_sprites_enabled != 0;
                let mut cur_blend: Option<BlendKind> = None;

                for b in &self.batches {
                    let bg = match b.tex_key {
                        TexKey::White => &self.white_tex.bg_nearest,
                        TexKey::Sprite(idx) => {
                            let Some(t) = self.sprites[idx].tex.as_ref() else {
                                continue;
                            };
                            if hd_linear { &t.bg_linear } else { &t.bg_nearest }
                        }
                        TexKey::BmpFont(idx) => {
                            let Some(t) = self.bmp_fonts[idx].as_ref() else {
                                continue;
                            };
                            &t.bg_nearest
                        }
                        TexKey::TtfFont(idx) => {
                            let Some(t) = self.ttf_fonts[idx].tex.as_ref() else {
                                continue;
                            };
                            &t.bg_linear
                        }
                        TexKey::LoginFont(idx) => {
                            let Some(t) = self.login_fonts[idx].tex.as_ref() else {
                                continue;
                            };
                            &t.bg_linear
                        }
                        TexKey::LoginBg => {
                            let Some(t) = self.login_bg.as_ref() else {
                                continue;
                            };
                            &t.bg_linear
                        }
                        TexKey::LoginBanner => {
                            let Some(t) = self.login_banner.as_ref() else {
                                continue;
                            };
                            &t.bg_linear
                        }
                    };

                    if cur_blend != Some(b.blend) {
                        match b.blend {
                            BlendKind::Alpha => rp.set_pipeline(&self.pipes.alpha),
                            BlendKind::Opaque => rp.set_pipeline(&self.pipes.opaque),
                            BlendKind::Additive => rp.set_pipeline(&self.pipes.additive),
                        }
                        rp.set_bind_group(1, bg_scene_cur, &[]);
                        cur_blend = Some(b.blend);
                    }

                    rp.set_scissor_rect(b.scissor[0], b.scissor[1], b.scissor[2], b.scissor[3]);
                    rp.set_bind_group(0, bg, &[]);
                    rp.draw(b.start_vert..b.start_vert + b.vert_count, 0..1);
                }
            }
        }

        // Pass 2 & 3: HDR Bloom Extract + Separable Gaussian Blur (H + V)
        if use_bloom {
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_extract"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.pipes.bloom_extract);
                rp.set_bind_group(0, &self.targets.bg_extract, &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_h"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.bloom_b_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.pipes.bloom_blur);
                rp.set_bind_group(0, &self.targets.bg_blur_h, &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.pipes.bloom_blur);
                rp.set_bind_group(0, &self.targets.bg_blur_v, &[]);
                rp.draw(0..3, 0..1);
            }
        }

        // Pass 4: Final Composite (AMD CAS + Bloom + Vignette + Soft ACES -> Swapchain)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("final_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipes.composite);
            rp.set_bind_group(0, &self.targets.bg_composite, &[]);
            rp.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();

        self.verts.clear();
        self.batches.clear();
    }
}

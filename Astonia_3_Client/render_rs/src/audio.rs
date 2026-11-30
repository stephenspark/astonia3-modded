//! Pure-Rust WASAPI audio engine (via cpal + hound) replacing SDL2 audio.
//! Features:
//!   - 32-voice stereo linear-interpolated mixer (DirectSound volume/pan curve)
//!   - Pure-Rust Schroeder stereo reverb DSP (indoor/dungeon spatial acoustics)
//!   - Automatic HD WAV SFX overrides (../sfx_hd/%03d.wav) with sound.pak fallback
//!   - Looping per-area ambient music (../music/area_<id>.wav -> default.wav) with smooth crossfade

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, OnceLock};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

const MAX_CACHED_SOUNDS: usize = 256;
const MAX_VOICES: usize = 32;

extern "C" {
    static enable_sound: i32;
}

#[no_mangle]
pub static mut silly_sound: i32 = 0;

// ============================================================================
// Pure-Rust Schroeder Stereo Reverb DSP (zero allocations in audio callback)
// ============================================================================

struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    feedback: f32,
    damp1: f32,
    damp2: f32,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize, feedback: f32, damp: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            feedback,
            damp1: damp,
            damp2: 1.0 - damp,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let out = self.buf[self.idx];
        self.filter_store = out * self.damp2 + self.filter_store * self.damp1;
        self.buf[self.idx] = input + self.filter_store * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

struct AllPassFilter {
    buf: Vec<f32>,
    idx: usize,
    feedback: f32,
}

impl AllPassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            feedback: 0.5,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        self.buf[self.idx] = input + buf_out * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

struct StereoReverb {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    ap_l: [AllPassFilter; 2],
    ap_r: [AllPassFilter; 2],
    current_wet: f32,
}

impl StereoReverb {
    fn new(sample_rate: u32) -> Self {
        let scale = sample_rate as f32 / 44100.0;
        let s = |n: usize| ((n as f32 * scale) as usize).max(16);
        let fb = 0.78;
        let damp = 0.32;
        Self {
            combs_l: [
                CombFilter::new(s(1116), fb, damp),
                CombFilter::new(s(1188), fb, damp),
                CombFilter::new(s(1277), fb, damp),
                CombFilter::new(s(1356), fb, damp),
            ],
            combs_r: [
                CombFilter::new(s(1139), fb, damp),
                CombFilter::new(s(1211), fb, damp),
                CombFilter::new(s(1300), fb, damp),
                CombFilter::new(s(1379), fb, damp),
            ],
            ap_l: [AllPassFilter::new(s(556)), AllPassFilter::new(s(441))],
            ap_r: [AllPassFilter::new(s(579)), AllPassFilter::new(s(464))],
            current_wet: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, l: f32, r: f32, target_wet: f32) -> (f32, f32) {
        // Smoothly ramp wet mix to avoid zipper noise when walking through doors
        self.current_wet += (target_wet - self.current_wet) * 0.0005;
        if self.current_wet < 0.001 && target_wet < 0.001 {
            return (l, r);
        }
        let mono_in = (l + r) * 0.25;
        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;
        for c in &mut self.combs_l {
            out_l += c.process(mono_in);
        }
        for c in &mut self.combs_r {
            out_r += c.process(mono_in);
        }
        for ap in &mut self.ap_l {
            out_l = ap.process(out_l);
        }
        for ap in &mut self.ap_r {
            out_r = ap.process(out_r);
        }
        let wet = self.current_wet;
        (l + out_l * wet * 0.35, r + out_r * wet * 0.35)
    }
}

// ============================================================================
// Mixer State
// ============================================================================

struct CachedSound {
    loaded: bool,
    failed: bool,
    freq: u32,
    samples: Arc<Vec<f32>>, // mono -1.0..1.0
}

impl Default for CachedSound {
    fn default() -> Self {
        Self {
            loaded: false,
            failed: false,
            freq: 22050,
            samples: Arc::new(Vec::new()),
        }
    }
}

struct ActiveVoice {
    active: bool,
    nr: i32,
    samples: Arc<Vec<f32>>,
    pos: f64,
    step: f64,
    gain_l: f32,
    gain_r: f32,
}

impl Default for ActiveVoice {
    fn default() -> Self {
        Self {
            active: false,
            nr: 0,
            samples: Arc::new(Vec::new()),
            pos: 0.0,
            step: 1.0,
            gain_l: 0.0,
            gain_r: 0.0,
        }
    }
}

struct MusicTrack {
    active: bool,
    area_id: i32,
    samples: Vec<f32>, // interleaved stereo L,R
    frames: usize,
    pos: f64,
    step: f64,
    fade: f32,
}

impl Default for MusicTrack {
    fn default() -> Self {
        Self {
            active: false,
            area_id: -1,
            samples: Vec::new(),
            frames: 0,
            pos: 0.0,
            step: 1.0,
            fade: 0.0,
        }
    }
}

impl MusicTrack {
    #[inline]
    fn sample_stereo(&mut self) -> (f32, f32) {
        if !self.active || self.frames == 0 {
            return (0.0, 0.0);
        }
        let idx = (self.pos as usize) % self.frames;
        let idx2 = (idx + 1) % self.frames;
        let frac = (self.pos - self.pos.floor()) as f32;

        let s0l = self.samples[idx * 2];
        let s0r = self.samples[idx * 2 + 1];
        let s1l = self.samples[idx2 * 2];
        let s1r = self.samples[idx2 * 2 + 1];

        self.pos += self.step;
        if self.pos >= self.frames as f64 {
            self.pos -= self.frames as f64;
        }
        (s0l + (s1l - s0l) * frac, s0r + (s1r - s0r) * frac)
    }
}

struct MixerState {
    mix_freq: u32,
    channels: usize,
    sfx_vol_pct: i32,
    music_vol_pct: i32,
    reverb_pct: i32,   // 0..100 user reverb scaling
    is_indoor: bool,   // automatic indoor/dungeon acoustic sensing
    voices: Vec<ActiveVoice>,
    music: MusicTrack,
    music_prev: MusicTrack, // fading-out previous track for smooth crossfading
    reverb: StereoReverb,
}

impl MixerState {
    fn new(mix_freq: u32, channels: usize) -> Self {
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for _ in 0..MAX_VOICES {
            voices.push(ActiveVoice::default());
        }
        Self {
            mix_freq,
            channels,
            sfx_vol_pct: 100,
            music_vol_pct: 55,
            reverb_pct: 45,
            is_indoor: false,
            voices,
            music: MusicTrack::default(),
            music_prev: MusicTrack::default(),
            reverb: StereoReverb::new(mix_freq),
        }
    }

    fn mix_into_f32(&mut self, out: &mut [f32]) {
        let ch = self.channels.max(1);
        let frames = out.len() / ch;
        let sfx_master = self.sfx_vol_pct as f32 / 100.0;
        let mus_master = self.music_vol_pct as f32 / 100.0;
        let fade_step = 1.0 / (self.mix_freq.max(1) as f32 * 1.8);
        let base_reverb = self.reverb_pct as f32 / 100.0;
        let target_wet = if self.is_indoor {
            base_reverb * 0.72
        } else {
            base_reverb * 0.14
        };

        for f in 0..frames {
            let mut sfx_l = 0.0f32;
            let mut sfx_r = 0.0f32;

            // Active SFX voices (sent through spatial reverb)
            if sfx_master > 0.0 {
                for v in &mut self.voices {
                    if !v.active {
                        continue;
                    }
                    let idx = v.pos as usize;
                    if idx >= v.samples.len() {
                        v.active = false;
                        continue;
                    }
                    let s0 = v.samples[idx];
                    let s1 = if idx + 1 < v.samples.len() {
                        v.samples[idx + 1]
                    } else {
                        0.0
                    };
                    let frac = (v.pos - idx as f64) as f32;
                    let s = s0 + (s1 - s0) * frac;

                    sfx_l += s * v.gain_l * sfx_master;
                    sfx_r += s * v.gain_r * sfx_master;

                    v.pos += v.step;
                    if v.pos >= v.samples.len() as f64 {
                        v.active = false;
                    }
                }
            }

            let (mut l, mut r) = self.reverb.process(sfx_l, sfx_r, target_wet);

            // Crossfaded ambient music (kept clean, bypassing SFX reverb)
            if mus_master > 0.0 {
                if self.music.active {
                    let (ml, mr) = self.music.sample_stereo();
                    let g = mus_master * self.music.fade;
                    l += ml * g;
                    r += mr * g;
                    if self.music.fade < 1.0 {
                        self.music.fade = (self.music.fade + fade_step).min(1.0);
                    }
                }
                if self.music_prev.active {
                    let (ml, mr) = self.music_prev.sample_stereo();
                    let g = mus_master * self.music_prev.fade;
                    l += ml * g;
                    r += mr * g;
                    self.music_prev.fade -= fade_step;
                    if self.music_prev.fade <= 0.0 {
                        self.music_prev.active = false;
                        self.music_prev.samples.clear();
                        self.music_prev.frames = 0;
                    }
                }
            }

            l = l.clamp(-1.0, 1.0);
            r = r.clamp(-1.0, 1.0);

            let base = f * ch;
            if ch == 1 {
                out[base] = (l + r) * 0.5;
            } else {
                out[base] = l;
                out[base + 1] = r;
                for extra in 2..ch {
                    out[base + extra] = 0.0;
                }
            }
        }
    }
}

struct AudioEngine {
    _stream: Option<Stream>,
    mixer: Arc<Mutex<MixerState>>,
    cache: Vec<CachedSound>,
    mix_freq: u32,
}

unsafe impl Send for AudioEngine {}

static AUDIO: OnceLock<Mutex<Option<AudioEngine>>> = OnceLock::new();

fn audio_cell() -> &'static Mutex<Option<AudioEngine>> {
    AUDIO.get_or_init(|| Mutex::new(None))
}

fn load_wav_f32(path: &str, want_stereo: bool) -> Option<(u32, Vec<f32>)> {
    let mut reader = hound::WavReader::open(path).ok()?;
    let spec = reader.spec();
    let src_ch = spec.channels.max(1) as usize;

    let raw_f32: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader.samples::<f32>().filter_map(Result::ok).collect(),
        (hound::SampleFormat::Int, 8) => reader
            .samples::<i8>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 128.0)
            .collect(),
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 32768.0)
            .collect(),
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 8_388_608.0)
            .collect(),
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 2_147_483_648.0)
            .collect(),
        _ => return None,
    };

    if raw_f32.is_empty() {
        return None;
    }

    let frames = raw_f32.len() / src_ch;
    let out = if want_stereo {
        let mut v = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let l = raw_f32[f * src_ch];
            let r = if src_ch >= 2 { raw_f32[f * src_ch + 1] } else { l };
            v.push(l);
            v.push(r);
        }
        v
    } else {
        let mut v = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut sum = 0.0f32;
            for c in 0..src_ch {
                sum += raw_f32[f * src_ch + c];
            }
            v.push(sum / src_ch as f32);
        }
        v
    };

    Some((spec.sample_rate.max(1), out))
}

fn load_sound_from_pak(nr: usize) -> Option<(u32, Vec<f32>)> {
    let mut f = File::open("sound.pak").ok()?;
    let hdr_off = (nr as u64) * 12;
    f.seek(SeekFrom::Start(hdr_off)).ok()?;
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr).ok()?;

    let start = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
    let size = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
    let freq = u32::from_le_bytes(hdr[8..12].try_into().ok()?);

    if size == 0 || size > 4 * 1024 * 1024 || freq == 0 {
        return None;
    }

    f.seek(SeekFrom::Start(start as u64)).ok()?;
    let mut raw = vec![0u8; size as usize];
    f.read_exact(&mut raw).ok()?;

    let samples: Vec<f32> = raw.into_iter().map(|b| (b as f32 - 128.0) / 128.0).collect();
    Some((freq, samples))
}

fn get_or_load_sound(cache: &mut [CachedSound], nr: usize) -> Option<(u32, Arc<Vec<f32>>)> {
    if nr >= cache.len() {
        return None;
    }
    if cache[nr].loaded {
        return Some((cache[nr].freq, Arc::clone(&cache[nr].samples)));
    }
    if cache[nr].failed {
        return None;
    }

    let hd_path = format!("../sfx_hd/{:03}.wav", nr);
    if let Some((freq, samples)) = load_wav_f32(&hd_path, false) {
        let arc = Arc::new(samples);
        cache[nr].freq = freq;
        cache[nr].samples = Arc::clone(&arc);
        cache[nr].loaded = true;
        return Some((freq, arc));
    }

    if let Some((freq, samples)) = load_sound_from_pak(nr) {
        let arc = Arc::new(samples);
        cache[nr].freq = freq;
        cache[nr].samples = Arc::clone(&arc);
        cache[nr].loaded = true;
        return Some((freq, arc));
    }

    cache[nr].failed = true;
    None
}

pub fn get_sfx_vol() -> i32 {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(m) = eng.mixer.lock() {
                return m.sfx_vol_pct;
            }
        }
    }
    100
}

pub fn get_music_vol() -> i32 {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(m) = eng.mixer.lock() {
                return m.music_vol_pct;
            }
        }
    }
    55
}

pub fn get_reverb_pct() -> i32 {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(m) = eng.mixer.lock() {
                return m.reverb_pct;
            }
        }
    }
    45
}

pub fn set_sfx_vol(pct: i32) {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(mut m) = eng.mixer.lock() {
                m.sfx_vol_pct = pct.clamp(0, 100);
            }
        }
    }
}

pub fn set_music_vol(pct: i32) {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(mut m) = eng.mixer.lock() {
                m.music_vol_pct = pct.clamp(0, 100);
            }
        }
    }
}

pub fn set_reverb_pct(pct: i32) {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(mut m) = eng.mixer.lock() {
                m.reverb_pct = pct.clamp(0, 100);
            }
        }
    }
}

pub fn set_indoor_flag(indoor: bool) {
    if let Ok(guard) = audio_cell().lock() {
        if let Some(eng) = guard.as_ref() {
            if let Ok(mut m) = eng.mixer.lock() {
                m.is_indoor = indoor;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn init_sound(_hwnd: *mut std::ffi::c_void) -> i32 {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        eprintln!("NOTE: Rust audio: no default output device found");
        return -1;
    };
    let Ok(default_cfg) = device.default_output_config() else {
        eprintln!("NOTE: Rust audio: failed to query default output config");
        return -1;
    };

    let sample_format = default_cfg.sample_format();
    let cfg: StreamConfig = default_cfg.into();
    let mix_freq = cfg.sample_rate.0.max(8000);
    let channels = cfg.channels.max(1) as usize;

    let mixer = Arc::new(Mutex::new(MixerState::new(mix_freq, channels)));
    let mixer_cb = Arc::clone(&mixer);
    let err_fn = |err| eprintln!("Rust audio stream error: {}", err);

    let stream = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            &cfg,
            move |data: &mut [f32], _| {
                if let Ok(mut m) = mixer_cb.lock() {
                    m.mix_into_f32(data);
                } else {
                    data.fill(0.0);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            &cfg,
            move |data: &mut [i16], _| {
                let mut tmp = vec![0.0f32; data.len()];
                if let Ok(mut m) = mixer_cb.lock() {
                    m.mix_into_f32(&mut tmp);
                }
                for (d, s) in data.iter_mut().zip(tmp.iter()) {
                    *d = (*s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            &cfg,
            move |data: &mut [u16], _| {
                let mut tmp = vec![0.0f32; data.len()];
                if let Ok(mut m) = mixer_cb.lock() {
                    m.mix_into_f32(&mut tmp);
                }
                for (d, s) in data.iter_mut().zip(tmp.iter()) {
                    *d = ((*s * 0.5 + 0.5) * 65535.0).clamp(0.0, 65535.0) as u16;
                }
            },
            err_fn,
            None,
        ),
        _ => {
            eprintln!("NOTE: Rust audio: unsupported sample format");
            return -1;
        }
    };

    let Ok(stream) = stream else {
        eprintln!("NOTE: Rust audio: failed to build WASAPI output stream");
        return -1;
    };
    let _ = stream.play();

    println!(
        "NOTE: Rust cpal/WASAPI audio initialized: {} Hz, {} ch (Schroeder reverb + sfx_hd + crossfade music)",
        mix_freq, channels
    );

    let mut cache = Vec::with_capacity(MAX_CACHED_SOUNDS);
    for _ in 0..MAX_CACHED_SOUNDS {
        cache.push(CachedSound::default());
    }

    if let Ok(mut guard) = audio_cell().lock() {
        *guard = Some(AudioEngine {
            _stream: Some(stream),
            mixer,
            cache,
            mix_freq,
        });
    }
    0
}

#[no_mangle]
pub extern "C" fn sound_exit() {
    if let Ok(mut guard) = audio_cell().lock() {
        *guard = None;
    }
}

#[no_mangle]
pub extern "C" fn play_pak_sound(nr: i32, vol: i32, p: i32) {
    if unsafe { enable_sound } == 0 || nr < 0 {
        return;
    }
    let vol = vol.clamp(-9999, 0);
    let p = p.clamp(-9999, 9999);

    let Ok(mut guard) = audio_cell().lock() else {
        return;
    };
    let Some(eng) = guard.as_mut() else {
        return;
    };
    let Some((freq, samples)) = get_or_load_sound(&mut eng.cache, nr as usize) else {
        return;
    };

    let base_gain = if vol <= -9999 {
        0.0f32
    } else {
        10.0f32.powf(vol as f32 / 2000.0)
    };
    let mut gain_l = base_gain;
    let mut gain_r = base_gain;
    if p < 0 {
        gain_r *= 10.0f32.powf(p as f32 / 2000.0);
    } else if p > 0 {
        gain_l *= 10.0f32.powf((-p) as f32 / 2000.0);
    }

    if let Ok(mut m) = eng.mixer.lock() {
        for v in &mut m.voices {
            if !v.active {
                v.nr = nr;
                v.samples = samples;
                v.pos = 0.0;
                v.step = freq as f64 / eng.mix_freq as f64;
                v.gain_l = gain_l;
                v.gain_r = gain_r;
                v.active = true;
                break;
            }
        }
    };
}

#[no_mangle]
pub extern "C" fn sound_set_area_music(area_id: i32) {
    let Ok(mut guard) = audio_cell().lock() else {
        return;
    };
    let Some(eng) = guard.as_mut() else {
        return;
    };
    {
        if let Ok(m) = eng.mixer.lock() {
            if m.music.active && m.music.area_id == area_id {
                return;
            }
        }
    }

    let area_path = format!("../music/area_{}.wav", area_id);
    let loaded = load_wav_f32(&area_path, true).or_else(|| load_wav_f32("../music/default.wav", true));
    let Some((freq, samples)) = loaded else {
        return;
    };
    let frames = samples.len() / 2;
    if frames == 0 {
        return;
    }

    if let Ok(mut m) = eng.mixer.lock() {
        // Move currently playing track to music_prev for smooth 1.8s crossfade!
        if m.music.active {
            m.music_prev = std::mem::take(&mut m.music);
        }
        m.music.samples = samples;
        m.music.frames = frames;
        m.music.pos = 0.0;
        m.music.step = freq as f64 / eng.mix_freq as f64;
        m.music.fade = 0.0;
        m.music.area_id = area_id;
        m.music.active = true;
    };
}

#[no_mangle]
pub extern "C" fn sound_adjust_sfx_volume(delta_pct: i32) {
    set_sfx_vol(get_sfx_vol() + delta_pct);
}

#[no_mangle]
pub extern "C" fn sound_adjust_music_volume(delta_pct: i32) {
    set_music_vol(get_music_vol() + delta_pct);
}

#[no_mangle]
pub extern "C" fn sound_get_sfx_volume() -> i32 {
    get_sfx_vol()
}

#[no_mangle]
pub extern "C" fn sound_get_music_volume() -> i32 {
    get_music_vol()
}

#[no_mangle]
pub extern "C" fn sound_mood() {}

#[no_mangle]
pub extern "C" fn sound_gc() {}

#[no_mangle]
pub extern "C" fn sound_display() {}

#[no_mangle]
pub extern "C" fn make_sound_pak() {}

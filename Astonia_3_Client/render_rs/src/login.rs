//! Built-in Rust wgpu GPU Login & Launcher Screen for Astonia 3.
//! Replaces the 2001 Win32 DialogBox popup with an atmospheric, dark-themed
//! GPU-rendered login screen supporting saved character profiles, custom
//! server host:port, live Windowed/Fullscreen and 16:9/4:3 toggles, and
//! clean INI persistence (`astonia_launcher.ini`).

use std::fs;
use std::path::Path;
use std::time::Instant;

const LAUNCHER_INI_PATH: &str = "astonia_launcher.ini";
const MAX_PROFILES: usize = 5;

#[derive(Clone, Debug)]
pub struct SavedProfile {
    pub name: String,
    pub password: String,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoginField {
    Username,
    Password,
    Server,
}

#[derive(Copy, Clone, Debug)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    #[inline]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

pub struct LoginLayout {
    pub card: Rect,
    pub ix: f32,
    pub inner_w: f32,
    pub profiles_y: f32,
    pub user_box: Rect,
    pub pass_box: Rect,
    pub show_pass_btn: Rect,
    pub server_box: Rect,
    pub btn_windowed: Rect,
    pub btn_widescreen: Rect,
    pub btn_sound: Rect,
    pub btn_save_pwd: Rect,
    pub quality_bar: Rect,
    pub status_y: f32,
    pub btn_play: Rect,
    pub btn_quit: Rect,
}

impl LoginLayout {
    pub fn compute(log_w: f32, log_h: f32) -> Self {
        let card_w = 468.0f32.min(log_w - 24.0);
        let card_h = 468.0f32.min(log_h - 24.0);
        let cx = ((log_w - card_w) * 0.5).floor();
        let cy = ((log_h - card_h) * 0.5).floor();
        let pad = 24.0;
        let ix = cx + pad;
        let inner_w = card_w - pad * 2.0;
        let half_w = (inner_w - 12.0) * 0.5;

        Self {
            card: Rect { x: cx, y: cy, w: card_w, h: card_h },
            ix,
            inner_w,
            profiles_y: cy + 80.0,
            user_box: Rect { x: ix, y: cy + 124.0, w: inner_w, h: 28.0 },
            pass_box: Rect { x: ix, y: cy + 176.0, w: inner_w - 62.0, h: 28.0 },
            show_pass_btn: Rect { x: ix + inner_w - 56.0, y: cy + 176.0, w: 56.0, h: 28.0 },
            server_box: Rect { x: ix, y: cy + 228.0, w: inner_w, h: 28.0 },
            btn_windowed: Rect { x: ix, y: cy + 272.0, w: half_w, h: 26.0 },
            btn_widescreen: Rect { x: ix + half_w + 12.0, y: cy + 272.0, w: half_w, h: 26.0 },
            btn_sound: Rect { x: ix, y: cy + 306.0, w: half_w, h: 26.0 },
            btn_save_pwd: Rect { x: ix + half_w + 12.0, y: cy + 306.0, w: half_w, h: 26.0 },
            quality_bar: Rect { x: ix, y: cy + 344.0, w: inner_w, h: 22.0 },
            status_y: cy + 376.0,
            btn_play: Rect { x: ix, y: cy + 404.0, w: inner_w - 118.0, h: 38.0 },
            btn_quit: Rect { x: ix + inner_w - 108.0, y: cy + 404.0, w: 108.0, h: 38.0 },
        }
    }

    pub fn profile_rects(&self, count: usize) -> (Vec<(Rect, Rect)>, Rect) {
        let mut pills = Vec::with_capacity(count);
        let mut x = self.ix;
        let y = self.profiles_y;
        let h = 22.0;
        let max_x = self.ix + self.inner_w - 58.0;
        let pill_w = 76.0;
        for _ in 0..count {
            if x + pill_w > max_x {
                break;
            }
            let pill = Rect { x, y, w: pill_w, h };
            let del = Rect { x: x + pill_w - 16.0, y: y + 2.0, w: 14.0, h: h - 4.0 };
            pills.push((pill, del));
            x += pill_w + 6.0;
        }
        let new_btn = Rect { x, y, w: 54.0, h };
        (pills, new_btn)
    }
}

pub struct LauncherConfig {
    pub server: String,
    pub windowed: bool,
    pub widescreen: bool,
    pub enable_sound: bool,
    pub save_pwd: bool,
    pub username: String,
    pub password: String,
    pub profiles: Vec<SavedProfile>,
}

impl Default for LauncherConfig {
    fn default() -> Self {
        Self {
            server: "127.0.0.1:5556".to_string(),
            windowed: true,
            widescreen: true,
            enable_sound: true,
            save_pwd: true,
            username: String::new(),
            password: String::new(),
            profiles: Vec::new(),
        }
    }
}

pub fn load_launcher_ini() -> Option<LauncherConfig> {
    let text = fs::read_to_string(Path::new(LAUNCHER_INI_PATH)).ok()?;
    let mut cfg = LauncherConfig::default();
    let mut last_char = String::new();

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        match k {
            "server" if !v.is_empty() => cfg.server = v.to_string(),
            "windowed" => cfg.windowed = v != "0",
            "widescreen" => cfg.widescreen = v != "0",
            "sound" => cfg.enable_sound = v != "0",
            "save_pwd" => cfg.save_pwd = v != "0",
            "last_char" => last_char = v.to_string(),
            "profile" => {
                let (name, pwd) = v.split_once('|').unwrap_or((v, ""));
                let name = name.trim();
                if !name.is_empty()
                    && cfg.profiles.len() < MAX_PROFILES
                    && !cfg.profiles.iter().any(|p| p.name.eq_ignore_ascii_case(name))
                {
                    cfg.profiles.push(SavedProfile {
                        name: name.to_string(),
                        password: pwd.trim().to_string(),
                    });
                }
            }
            _ => {}
        }
    }

    if !last_char.is_empty() {
        if let Some(p) = cfg
            .profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(&last_char))
        {
            cfg.username = p.name.clone();
            if cfg.save_pwd {
                cfg.password = p.password.clone();
            }
        } else {
            cfg.username = last_char;
        }
    } else if let Some(first) = cfg.profiles.first() {
        cfg.username = first.name.clone();
        if cfg.save_pwd {
            cfg.password = first.password.clone();
        }
    }

    Some(cfg)
}

pub fn save_launcher_ini(cfg: &LauncherConfig) {
    let mut out = String::with_capacity(512);
    out.push_str("# Astonia 3 Remastered Launcher Configuration\n");
    out.push_str(&format!("server={}\n", cfg.server.trim()));
    out.push_str(&format!("windowed={}\n", if cfg.windowed { 1 } else { 0 }));
    out.push_str(&format!("widescreen={}\n", if cfg.widescreen { 1 } else { 0 }));
    out.push_str(&format!("sound={}\n", if cfg.enable_sound { 1 } else { 0 }));
    out.push_str(&format!("save_pwd={}\n", if cfg.save_pwd { 1 } else { 0 }));
    out.push_str(&format!("last_char={}\n", cfg.username.trim()));
    for p in &cfg.profiles {
        let pwd = if cfg.save_pwd { p.password.as_str() } else { "" };
        out.push_str(&format!("profile={}|{}\n", p.name, pwd));
    }
    let _ = fs::write(Path::new(LAUNCHER_INI_PATH), out);
}

pub struct LoginState {
    pub active: bool,
    pub result: i32, // 0 = active/open, 1 = play, -1 = quit
    pub username: String,
    pub password: String,
    pub server: String,
    pub profiles: Vec<SavedProfile>,
    pub focus: LoginField,
    pub show_password: bool,
    pub save_pwd: bool,
    pub windowed: bool,
    pub widescreen: bool,
    pub enable_sound: bool,
    pub pending_toggle_fullscreen: bool,
    pub pending_toggle_widescreen: bool,
    pub error_msg: String,
    pub hover_x: f32,
    pub hover_y: f32,
    pub opened_at: Instant,
}

impl Default for LoginState {
    fn default() -> Self {
        Self {
            active: false,
            result: 0,
            username: String::new(),
            password: String::new(),
            server: "127.0.0.1:5556".to_string(),
            profiles: Vec::new(),
            focus: LoginField::Username,
            show_password: false,
            save_pwd: true,
            windowed: true,
            widescreen: true,
            enable_sound: true,
            pending_toggle_fullscreen: false,
            pending_toggle_widescreen: false,
            error_msg: String::new(),
            hover_x: -1.0,
            hover_y: -1.0,
            opened_at: Instant::now(),
        }
    }
}

impl LoginState {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        &mut self,
        init_user: &str,
        init_pass: &str,
        init_server: &str,
        save_pwd: bool,
        windowed: bool,
        widescreen: bool,
        enable_sound: bool,
    ) {
        let ini = load_launcher_ini();
        if let Some(cfg) = ini {
            self.profiles = cfg.profiles;
            self.username = if !init_user.is_empty() {
                init_user.to_string()
            } else {
                cfg.username
            };
            self.password = if !init_pass.is_empty() {
                init_pass.to_string()
            } else {
                cfg.password
            };
            self.server = if !init_server.is_empty() {
                init_server.to_string()
            } else {
                cfg.server
            };
        } else {
            self.profiles.clear();
            self.username = init_user.to_string();
            self.password = init_pass.to_string();
            self.server = if !init_server.is_empty() {
                init_server.to_string()
            } else {
                "127.0.0.1:5556".to_string()
            };
            if !self.username.is_empty() {
                self.profiles.push(SavedProfile {
                    name: self.username.clone(),
                    password: if save_pwd { self.password.clone() } else { String::new() },
                });
            }
        }

        self.save_pwd = save_pwd;
        self.windowed = windowed;
        self.widescreen = widescreen;
        self.enable_sound = enable_sound;
        self.show_password = false;
        self.pending_toggle_fullscreen = false;
        self.pending_toggle_widescreen = false;
        self.error_msg.clear();
        self.result = 0;
        self.active = true;
        self.opened_at = Instant::now();

        // Focus whichever field still needs typing (or Username if ready)
        if self.username.is_empty() {
            self.focus = LoginField::Username;
        } else if self.password.is_empty() {
            self.focus = LoginField::Password;
        } else {
            self.focus = LoginField::Username;
        }
    }

    pub fn try_submit(&mut self) {
        let user = self.username.trim().to_string();
        let pass = self.password.trim().to_string();
        let srv = self.server.trim().to_string();

        if user.is_empty() {
            self.error_msg = "Please enter your character name.".to_string();
            self.focus = LoginField::Username;
            return;
        }
        if user.chars().any(|c| c.is_ascii_digit()) {
            self.error_msg = "Character names cannot contain numbers (use letters only).".to_string();
            self.focus = LoginField::Username;
            return;
        }
        if pass.is_empty() {
            self.error_msg = "Please enter your account password.".to_string();
            self.focus = LoginField::Password;
            return;
        }
        if srv.is_empty() {
            self.error_msg = "Please enter a server address (e.g. 127.0.0.1:5556).".to_string();
            self.focus = LoginField::Server;
            return;
        }

        self.username = user.clone();
        self.password = pass.clone();
        self.server = srv.clone();

        // Upsert into saved profiles list (keep most-recently-used at front)
        self.profiles.retain(|p| !p.name.eq_ignore_ascii_case(&user));
        self.profiles.insert(
            0,
            SavedProfile {
                name: user,
                password: if self.save_pwd { pass } else { String::new() },
            },
        );
        self.profiles.truncate(MAX_PROFILES);

        save_launcher_ini(&LauncherConfig {
            server: self.server.clone(),
            windowed: self.windowed,
            widescreen: self.widescreen,
            enable_sound: self.enable_sound,
            save_pwd: self.save_pwd,
            username: self.username.clone(),
            password: self.password.clone(),
            profiles: self.profiles.clone(),
        });

        self.error_msg.clear();
        self.result = 1;
        self.active = false;
    }

    pub fn cancel(&mut self) {
        self.result = -1;
        self.active = false;
    }

    pub fn handle_mouse(&mut self, lx: f32, ly: f32, event: i32, log_w: f32, log_h: f32) {
        self.hover_x = lx;
        self.hover_y = ly;
        if event != 1 {
            return;
        }

        let lay = LoginLayout::compute(log_w, log_h);

        // Saved profile chips
        let (pills, new_btn) = lay.profile_rects(self.profiles.len());
        for (idx, (pill, del)) in pills.iter().enumerate() {
            if del.contains(lx, ly) {
                if idx < self.profiles.len() {
                    let removed = self.profiles.remove(idx);
                    if self.username.eq_ignore_ascii_case(&removed.name) {
                        self.username.clear();
                        self.password.clear();
                    }
                    self.persist_quick();
                }
                return;
            }
            if pill.contains(lx, ly) {
                if let Some(p) = self.profiles.get(idx).cloned() {
                    self.username = p.name;
                    self.password = p.password;
                    self.error_msg.clear();
                    self.focus = if self.password.is_empty() {
                        LoginField::Password
                    } else {
                        LoginField::Username
                    };
                }
                return;
            }
        }
        if new_btn.contains(lx, ly) {
            self.username.clear();
            self.password.clear();
            self.error_msg.clear();
            self.focus = LoginField::Username;
            return;
        }

        // Input fields
        if lay.user_box.contains(lx, ly) {
            self.focus = LoginField::Username;
            return;
        }
        if lay.pass_box.contains(lx, ly) {
            self.focus = LoginField::Password;
            return;
        }
        if lay.show_pass_btn.contains(lx, ly) {
            self.show_password = !self.show_password;
            return;
        }
        if lay.server_box.contains(lx, ly) {
            self.focus = LoginField::Server;
            return;
        }

        // Toggles
        if lay.btn_windowed.contains(lx, ly) {
            self.windowed = !self.windowed;
            self.pending_toggle_fullscreen = true;
            return;
        }
        if lay.btn_widescreen.contains(lx, ly) {
            self.widescreen = !self.widescreen;
            self.pending_toggle_widescreen = true;
            return;
        }
        if lay.btn_sound.contains(lx, ly) {
            self.enable_sound = !self.enable_sound;
            return;
        }
        if lay.btn_save_pwd.contains(lx, ly) {
            self.save_pwd = !self.save_pwd;
            return;
        }

        // Primary actions
        if lay.btn_play.contains(lx, ly) {
            self.try_submit();
            return;
        }
        if lay.btn_quit.contains(lx, ly) {
            self.cancel();
        }
    }

    fn persist_quick(&self) {
        save_launcher_ini(&LauncherConfig {
            server: self.server.clone(),
            windowed: self.windowed,
            widescreen: self.widescreen,
            enable_sound: self.enable_sound,
            save_pwd: self.save_pwd,
            username: self.username.clone(),
            password: self.password.clone(),
            profiles: self.profiles.clone(),
        });
    }

    fn active_field_mut(&mut self) -> (&mut String, usize) {
        match self.focus {
            LoginField::Username => (&mut self.username, 39),
            LoginField::Password => (&mut self.password, 15),
            LoginField::Server => (&mut self.server, 63),
        }
    }

    pub fn handle_key(&mut self, vk: u32, shift: bool, ctrl: bool) {
        const VK_BACK: u32 = 0x08;
        const VK_TAB: u32 = 0x09;
        const VK_RETURN: u32 = 0x0D;
        const VK_ESCAPE: u32 = 0x1B;
        const VK_DELETE: u32 = 0x2E;

        match vk {
            VK_RETURN => {
                self.try_submit();
            }
            VK_ESCAPE => {
                self.cancel();
            }
            VK_TAB => {
                self.focus = if shift {
                    match self.focus {
                        LoginField::Username => LoginField::Server,
                        LoginField::Password => LoginField::Username,
                        LoginField::Server => LoginField::Password,
                    }
                } else {
                    match self.focus {
                        LoginField::Username => LoginField::Password,
                        LoginField::Password => LoginField::Server,
                        LoginField::Server => LoginField::Username,
                    }
                };
            }
            VK_BACK => {
                self.error_msg.clear();
                let (s, _) = self.active_field_mut();
                if ctrl {
                    s.clear();
                } else {
                    s.pop();
                }
            }
            VK_DELETE => {
                self.error_msg.clear();
                let (s, _) = self.active_field_mut();
                s.clear();
            }
            0x56 if ctrl => {
                // Ctrl+V clipboard paste
                if let Some(clip) = read_clipboard_ascii() {
                    self.error_msg.clear();
                    let (s, cap) = self.active_field_mut();
                    for ch in clip.chars() {
                        if s.len() >= cap {
                            break;
                        }
                        if ch.is_ascii_graphic() {
                            s.push(ch);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn handle_char(&mut self, ch: u32) {
        if !(32..=126).contains(&ch) {
            return;
        }
        let c = ch as u8 as char;
        // Disallow spaces in username/password/server
        if c == ' ' {
            return;
        }
        self.error_msg.clear();
        let (s, cap) = self.active_field_mut();
        if s.len() < cap {
            s.push(c);
        }
    }

    pub fn split_server(&self) -> (String, i32) {
        let trimmed = self.server.trim();
        if let Some((host, port_str)) = trimmed.rsplit_once(':') {
            if let Ok(port) = port_str.parse::<i32>() {
                if (1..=65535).contains(&port) {
                    return (host.trim().to_string(), port);
                }
            }
        }
        let host = if trimmed.is_empty() {
            "127.0.0.1".to_string()
        } else {
            trimmed.to_string()
        };
        (host, 5556)
    }
}

/// Read CF_TEXT from the Win32 clipboard without extra crate features.
fn read_clipboard_ascii() -> Option<String> {
    const CF_TEXT: u32 = 1;
    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(hwnd: *mut core::ffi::c_void) -> i32;
        fn GetClipboardData(uformat: u32) -> *mut core::ffi::c_void;
        fn CloseClipboard() -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalLock(hmem: *mut core::ffi::c_void) -> *const i8;
        fn GlobalUnlock(hmem: *mut core::ffi::c_void) -> i32;
    }

    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return None;
        }
        let h = GetClipboardData(CF_TEXT);
        let res = if !h.is_null() {
            let ptr = GlobalLock(h);
            let out = if !ptr.is_null() {
                std::ffi::CStr::from_ptr(ptr)
                    .to_str()
                    .ok()
                    .map(|s| s.to_string())
            } else {
                None
            };
            GlobalUnlock(h);
            out
        } else {
            None
        };
        CloseClipboard();
        res
    }
}

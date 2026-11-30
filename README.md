# Astonia 3 Modded (Docker Edition)

A modded, Dockerized fork of [eddoww/astonia3](https://github.com/eddoww/astonia3) designed to run a local or private **Astonia 3** server in minutes without fighting legacy CentOS 7 / MySQL 3.23 setups—paired with quality-of-life, latency, and modern Windows fixes for the client.

> For the original upstream project, see [eddoww/astonia3](https://github.com/eddoww/astonia3). Quick references also live in [Astonia_3_Server/readme.md](Astonia_3_Server/readme.md) and [Astonia_3_Client/readme.md](Astonia_3_Client/readme.md).

---

## What's Changed in This Fork

### Docker & Modern Build Fixes
- **Native 64-bit one-command Docker stack** ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)): multi-stage native 64-bit Debian Bookworm build compiling the server, `chatserver`, `update_server`, account/character tools, and all zone `.dll` modules alongside **MariaDB 10.11** (no 32-bit emulation required, while preserving 100% binary compatibility with 32-bit `merc.sql` / `storage.sql` / existing player saves via [disk32.h](Astonia_3_Server/disk32.h)).
- **Self-healing process supervision** ([docker/entrypoint.sh](docker/entrypoint.sh)): supervises `chatserver`, `update_server`, and every area process with automatic crash restart + exponential backoff and clean `SIGTERM` propagation on shutdown.
- **Automatic DB seeding** ([docker/init-db.sh](docker/init-db.sh)): converts legacy `TYPE=MyISAM` → `ENGINE=MyISAM` and imports `create_tables.sql`, `storage.sql`, and `merc.sql` on first boot into a persistent `db_data` volume.
- **Env-configurable networking**: `MYSQL_HOST`, `MYSQL_PASSWORD`, and `SERVER_IP` replace hardcoded IPs/hosts (`storage.astonia.com`, `212.202.240.67`).
- **Modern GCC, 64-bit & MariaDB fixes**: portable `clock_gettime` in [rdtsc.c](Astonia_3_Server/rdtsc.c), 64-bit pointer-safe `notify`/`char_driver` signatures, fixed 32-bit `long`/`time_t` casts, standard `malloc`-backed [mem.c](Astonia_3_Server/mem.c), `-fcommon`, fixed `update_server` `-lm` link order, and fixed `mysql_init()` before `mysql_real_connect()` on DB reconnects.

### Gameplay Mods (Solo / Fast-Progression Friendly)
All core multipliers are **env-var configurable at runtime** (defaults in [Astonia_3_Server/tool.h](Astonia_3_Server/tool.h) and [docker-compose.yml](docker-compose.yml), no Docker rebuild needed to tune):
- **x100 XP gain** (`EXP_MULTIPLIER=100`, with 64-bit overflow clamping)
- **x50 Gold drops & quest/mission rewards** (`GOLD_MULTIPLIER=50`, excluding player corpses and club withdrawals)
- **x50 Military points** (`MILITARY_MULTIPLIER=50`, with max-rank clamp fix)
- **Uncapped skills** (`SKILL_MAX=500`, removing the 50 pre-Arch / 100 Seyan / 115 Arch walls)
- **Boosted player movement/action speed** (`PLAYER_SPEED_BONUS=360`, ~1.8×–2× faster for players only)
- **Auto-VIP (`AUTO_VIP=1`)** granted on login so Arch-Mage/Gatekeeper trials, Orbs, multi-professions, and Random Dungeon shrines are unlocked out of the box
- **Macro Daemon disabled** ([Astonia_3_Server/base.c](Astonia_3_Server/base.c))

### Modern 64-Bit Windows Client & Rust `wgpu` HD Remaster (MSVC + CMake + Rust)
- **Borland C++ 5.5 & SDL2 retired**: builds natively as a standalone 64-bit Windows executable via MSVC + CMake + Ninja + Cargo ([Astonia_3_Client/moac/CMakeLists.txt](Astonia_3_Client/moac/CMakeLists.txt), [Astonia_3_Client/render_rs/Cargo.toml](Astonia_3_Client/render_rs/Cargo.toml), [build_client.bat](build_client.bat)) with statically linked `zlib`, `libpng`, and `astonia_render.lib`.
- **Rust `wgpu` + WGSL HDR Shader Engine** ([Astonia_3_Client/render_rs/src/renderer.rs](Astonia_3_Client/render_rs/src/renderer.rs), [Astonia_3_Client/render_rs/src/shaders.wgsl](Astonia_3_Client/render_rs/src/shaders.wgsl)): attaches directly to the Win32 `HWND` over native **Vulkan / DirectX 12** with a multi-pass `Rgba16Float` HDR pipeline:
  - Batched 32-bit RGBA8888 GPU sprite rendering with automatic `gfx_hd/` HD PNG overrides (bilinear high-frequency detail transfer preserving rich color even in dark shadows) and built-in real-time 2× edge-aware upscaling (`F10`).
  - **Dynamic Colored Point Lights (up to 64/frame)** for fireballs, explosions, lightning strikes, magic shields, and a personal lantern aura, plus a rich moonlit shadow tint curve.
  - **Animated Environmental Shaders & GPU Particles** ([particles.rs](Astonia_3_Client/render_rs/src/particles.rs)): real-time water ripples/specular caustics, underwater distortion (`CMF_UNDERWATER`), pulsing lava glow, ambient fireflies/dungeon dust motes, and spell-impact spark bursts.
  - **Soft Elliptical Contact Shadows** under characters/NPCs + **float sub-pixel camera panning** at 60–120 FPS.
  - **Separable HDR Bloom** + **AMD FidelityFX CAS** sharpening + subtle vignette & soft ACES tone mapping (`F5` cycles Full / CAS Only / Raw).
  - **Live WGSL Shader Hot-Reload (`Ctrl + R`)** & **Interactive Clickable/Draggable `F12` Tuning Panel** (sliders for Bloom, CAS, Point Lights, Moonlit Tint, Zoom, SFX/Music Volume, and Spatial Reverb) + live **XP/hr & Gold/hr** HUD pill.
  - **Hardware Camera Zoom** (`Ctrl + Mouse Wheel` `0.75×`–`2.0×`, `Ctrl + 0` reset) with zoom-aware world mouse picking while keeping the HUD crisp at 1:1.
- **Pure-Rust WASAPI Audio & Spatial Reverb DSP** ([Astonia_3_Client/render_rs/src/audio.rs](Astonia_3_Client/render_rs/src/audio.rs)): 32-voice stereo `cpal` WASAPI mixer with pure-Rust **Schroeder stereo reverb** (automatically sensing indoor/dungeon vs outdoor acoustics), `sfx_hd/%03d.wav` overrides, `sound.pak` fallback, and smoothly crossfaded per-area looping music (`music/area_<id>.wav` → `music/default.wav`).
- **HD Asset Upconversion Pipeline** ([Astonia_3_Client/moac/pak_tool.c](Astonia_3_Client/moac/pak_tool.c), [upscale_assets.ps1](upscale_assets.ps1)): extracts all 49,401 sprites from `gfx/*.pak` and all 50 SFX from `sound.pak`, and batch-upscales sprites into `Astonia_3_Client/gfx_hd/` using either the fast built-in 2× edge-aware upscaler (`-Mode fast`) or GPU-accelerated **Real-ESRGAN** via Vulkan (`-Mode ai`).
- **`TCP_NODELAY` & low-latency networking**: enabled on both server and client sockets, 500ms dial-up jitter buffer removed (shrunk to 0–1 ticks / ~41ms), 1ms Windows timer precision (`timeBeginPeriod(1)`), and removed unfocused Alt-Tab throttle.
- Pre-configured to connect to `127.0.0.1` in developer (`NO_UPDATE`) mode.

---

## Quick Start: Running the Server (Docker)

### Prerequisites
- Docker Desktop (or Docker Engine with Compose v2)

### 1. Build & start the server + database
```bash
docker compose up -d --build
```

This initializes MariaDB (`merc` database), starts `chatserver` (`5554`), `update_server` (`6214`), and all **34 playable areas** (`5556–5589`).

Check startup logs:
```bash
docker compose logs -f server
```

Stop cleanly (sends `SIGTERM` so all players save before exit):
```bash
docker compose down
```

### 2. Create an account & character
A default admin character (**`Ishtar`** / **`rene754`**) is pre-seeded from `merc.sql`, or you can create your own inside the running container:

```bash
docker compose exec server ./create_account
docker compose exec server ./create_character
```

### 3. Configuration & Tuning
Override defaults in `docker-compose.yml` or a `.env` file (restart the `server` container to apply — no rebuild needed):
- `SERVER_IP` (default `127.0.0.1`) — set to your LAN or public IP if remote players are connecting.
- `AREAS` — space-separated list of area IDs to boot (defaults to all 34 playable areas).
- `MYSQL_PASSWORD` (default `flni1sbu`).
- `ENABLE_UPDATE_SERVER` (default `1`).
- `EXP_MULTIPLIER` (default `100`), `GOLD_MULTIPLIER` (default `50`), `MILITARY_MULTIPLIER` (default `50`), `SKILL_MAX` (default `500`), `PLAYER_SPEED_BONUS` (default `360`), `AUTO_VIP` (default `1`).

---

## Quick Start: Building & Running the Client (Windows)

1. **Prerequisites**: Visual Studio 2019+ (or Visual Studio Build Tools with C++ & CMake) and **Rust (`cargo` / `rustc`)**.
2. **Build `moac.exe` & `pak_tool.exe`**:
   ```powershell
   .\build_client.bat
   ```
   Builds `astonia_render.lib` (Rust `wgpu` + `cpal`) via Cargo and statically links it alongside `zlib` and `libpng` into standalone 64-bit `Astonia_3_Client\moac\moac.exe` and `pak_tool.exe`.
3. **(Optional) Batch-Upscale Art Assets to `Astonia_3_Client\gfx_hd\`**:
   ```powershell
   # Fast 2x edge-aware upscaling of all 49,401 sprites (~1 min on CPU)
   .\upscale_assets.ps1 -Mode fast

   # AI GPU 2x/4x upscaling via Real-ESRGAN (Vulkan, recommended on RTX/Radeon GPUs)
   .\upscale_assets.ps1 -Mode ai
   ```
   *(Even without pre-generated `gfx_hd/` PNGs, the 32-bit GPU renderer applies real-time 2× edge-aware upscaling automatically.)*
4. **Play**:
   - Double-click **[play.bat](play.bat)** for centered, resizable `800×600` windowed mode (`moac.exe -w -s`).
   - Double-click **[play_2x.bat](play_2x.bat)** for crisp `1600×1200` 2× scaled windowed mode (`moac.exe -w -s -2`).
   - Double-click **[play_wide.bat](play_wide.bat)** for true 16:9 `1066×600` widescreen windowed mode (`moac.exe -w -s -wide`).

### In-Game Remaster Hotkeys
| Key | Action |
|---|---|
| `F5` | Cycle Shader Post-FX (`Full: HDR Bloom + CAS + Vignette` → `CAS Only` → `OFF`) |
| `F6` | Toggle 60–120 FPS sub-tick interpolation (ON/OFF) |
| `F7` | Toggle live FPS, GPU backend & zoom pill |
| `F8` | Toggle classic bitmap fonts (default) vs TrueType fonts |
| `F9` | Toggle 16:9 Widescreen (`1066×600`) vs Classic `4:3` (`800×600`) |
| `F10` | Toggle HD Upscale & `gfx_hd/` overrides (live A/B comparison) |
| `F11` / `Alt+Enter` | Toggle borderless fullscreen |
| `F12` | Toggle interactive clickable/draggable Remaster & Shader Tuning panel |
| `Ctrl + R` | Live hot-reload `shaders.wgsl` from disk without restarting |
| `Ctrl + Mouse Wheel` | Hardware camera zoom (`0.75×`–`2.0×`) |
| `Ctrl + 0` | Reset camera zoom to `1.00×` |
| `Ctrl + =` / `Ctrl + -` | Increase / decrease SFX volume |
| `Ctrl + ]` / `Ctrl + [` | Increase / decrease Music volume |
| `Mouse Wheel` (over chat) | Scroll chat log up / down |

### Custom Asset Override Folders
- **HD Sprites**: `Astonia_3_Client/gfx_hd/<bucket>/<sprite_id>.png` (32-bit RGBA PNG at 2× or 4× resolution; bucket = `floor(sprite_id / 1000)`)
- **HD Sound Effects**: `Astonia_3_Client/sfx_hd/%03d.wav` (e.g. `001.wav`..`050.wav`; run `pak_tool.exe extract-sfx Astonia_3_Client\moac\sound.pak Astonia_3_Client\sfx_raw` to inspect originals)
- **Ambient Area Music**: `Astonia_3_Client/music/area_<id>.wav` (falls back to `Astonia_3_Client/music/default.wav`)

---

## Credits & License

This project is based on the **Astonia 3** engine by **Daniel Brockhaus** ([brockhaus.org](https://brockhaus.org)), forked from [eddoww/astonia3](https://github.com/eddoww/astonia3) by **Edwin de Jong**.

> The software is provided "as is" without warranty of any kind.
>
> You are free to use it as you see fit, as long as you give proper credit. That is, add: "is based on the Astonia 3 engine by Daniel Brockhaus" and a link to brockhaus.org to your game or your website.
>
> If you make money with it, I ask that you donate 10% of the revenue to a charity of your choice.
>
> If you make more than US$100.000 (one-hundred-thousand US dollars) a year with Astonia, then please contact Daniel at `daniel at brockhaus dot org` to discuss a commercial license.

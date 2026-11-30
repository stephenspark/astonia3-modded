# Astonia 3 Client (`moac` + `render_rs`)

Modernized 64-bit Windows client combining the C game client (`moac/`) with a **Rust `wgpu` (Vulkan/DX12) HDR shader renderer & `cpal` WASAPI audio engine** (`render_rs/`)—with zero SDL2 dependency.

## Build

From the repository root (requires Visual Studio 2019+ C++ Build Tools and Rust `cargo`):

```powershell
.\build_client.bat
```

Builds `Astonia_3_Client\render_rs\target\release\astonia_render.lib` and statically links it into `Astonia_3_Client\moac\moac.exe` (plus `pak_tool.exe`).

## Run

From the repository root:
- `play_wide.bat` — 16:9 widescreen (`1066×600`, full `DIST=36` tile radius)
- `play_2x.bat` — 4:3 crisp 2× scaled (`1600×1200`)
- `play.bat` — 4:3 windowed (`800×600`, resizable)

Default server IP is `127.0.0.1` (`Astonia_3_Client/moac/client.c`).

## Optional HD Assets & Audio

- **HD Sprites**: Run `.\upscale_assets.ps1 -Mode fast` (CPU 2×) or `.\upscale_assets.ps1 -Mode ai` (Real-ESRGAN) to populate `Astonia_3_Client/gfx_hd/`.
- **HD SFX**: Drop 16-bit WAV overrides in `Astonia_3_Client/sfx_hd/%03d.wav`.
- **Ambient Music**: Drop looping WAVs in `Astonia_3_Client/music/area_<id>.wav` or `default.wav`.

See the [root README](../README.md) for the full hotkey table (`F5`–`F12`, `Ctrl+Wheel` zoom) and shader details.

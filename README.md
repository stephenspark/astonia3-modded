# Astonia 3 Modded (Docker Edition)

A modded, Dockerized fork of [eddoww/astonia3](https://github.com/eddoww/astonia3) designed to run a local or private **Astonia 3** server in minutes without fighting legacy CentOS 7 / MySQL 3.23 setups—paired with quality-of-life, latency, and modern Windows fixes for the client.

> For the original project overview and legacy VPS installation guide, see the [original upstream README](https://github.com/eddoww/astonia3/blob/master/README.md) (as well as [Astonia_3_Server/readme.md](Astonia_3_Server/readme.md) and [Astonia_3_Client/readme.md](Astonia_3_Client/readme.md)).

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

### Modern 64-Bit Windows Client (MSVC + CMake + SDL2)
- **Borland C++ 5.5 retired**: builds natively as a standalone 64-bit Windows executable via MSVC + CMake + Ninja ([Astonia_3_Client/moac/CMakeLists.txt](Astonia_3_Client/moac/CMakeLists.txt), [build_client.bat](build_client.bat)) with statically linked modern `zlib`, `libpng`, and `SDL2`.
- **DirectDraw 7 → SDL2 GPU renderer** ([Astonia_3_Client/moac/dd.c](Astonia_3_Client/moac/dd.c)): uploads the RGB565 backbuffer to a hardware-accelerated SDL2 texture with automatic crisp integer nearest-neighbor scaling or smooth aspect-preserving scaling on arbitrary window resize/maximize, plus **`F11` / `Alt+Enter`** borderless fullscreen toggle and zero Alt-Tab lost-surface glitches.
- **DirectSound → SDL2 audio** ([Astonia_3_Client/moac/sound.c](Astonia_3_Client/moac/sound.c)): 32-voice stereo SDL2 mixer with in-memory `sound.pak` caching and DirectSound-compatible volume/pan curves.
- **`TCP_NODELAY`** enabled on both server and client sockets to eliminate Nagle + Delayed ACK stalls.
- **500ms dial-up jitter buffer removed**: shrunk the client's 12-tick receive buffer in `gui.c` down to 0–1 ticks (~41ms).
- **1ms Windows timer precision** (`timeBeginPeriod(1)`) and removed the `Sleep(100)` unfocused Alt-Tab throttle.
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

1. **Prerequisites**: Visual Studio 2019+ (or Visual Studio Build Tools with the C++ desktop workload & CMake component).
2. **Build `moac.exe`**:
   ```powershell
   .\build_client.bat
   ```
   CMake automatically fetches and statically links `zlib`, `libpng`, and `SDL2`, producing a single standalone 64-bit `Astonia_3_Client\moac\moac.exe`.
3. **Play**:
   - Double-click **[play.bat](play.bat)** for centered, resizable `800×600` windowed mode (`moac.exe -w -s`).
   - Double-click **[play_2x.bat](play_2x.bat)** for crisp `1600×1200` 2× scaled windowed mode (`moac.exe -w -s -2`).
   - Press **`F11`** or **`Alt+Enter`** at any time to toggle borderless fullscreen.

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

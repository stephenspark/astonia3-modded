# Astonia 3 Modded (Docker Edition)

A modded, Dockerized fork of [eddoww/astonia3](https://github.com/eddoww/astonia3) designed to run a local or private **Astonia 3** server in minutes without fighting legacy CentOS 7 / MySQL 3.23 setups—paired with quality-of-life, latency, and modern Windows fixes for the client.

> For the original project overview and legacy VPS installation guide, see the [original upstream README](https://github.com/eddoww/astonia3/blob/master/README.md) (as well as [Astonia_3_Server/readme.md](Astonia_3_Server/readme.md) and [Astonia_3_Client/readme.md](Astonia_3_Client/readme.md)).

---

## What's Changed in This Fork

### Docker & Modern Build Fixes
- **One-command Docker stack** ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)): multi-stage `linux/386` Debian Bookworm build compiling the 32-bit server, `chatserver`, `update_server`, account/character tools, and all zone `.dll` modules alongside **MariaDB 10.11**.
- **Automatic DB seeding** ([docker/init-db.sh](docker/init-db.sh)): converts legacy `TYPE=MyISAM` → `ENGINE=MyISAM` and imports `create_tables.sql`, `storage.sql`, and `merc.sql` on first boot into a persistent `db_data` volume.
- **Env-configurable networking**: `MYSQL_HOST`, `MYSQL_PASSWORD`, and `SERVER_IP` replace hardcoded IPs/hosts (`storage.astonia.com`, `212.202.240.67`).
- **Modern GCC & MariaDB fixes**: `-fcommon`, fixed `update_server` `-lm` link order, GCC 2.8 `atoll` guard, and fixed `mysql_init()` before `mysql_real_connect()` on DB reconnects.

### Gameplay Mods (Solo / Fast-Progression Friendly)
All core multipliers live in one block in [Astonia_3_Server/tool.h](Astonia_3_Server/tool.h):
- **x100 XP gain** (`EXP_MULTIPLIER = 100`, with 64-bit overflow clamping)
- **x50 Gold drops & quest/mission rewards** (`GOLD_MULTIPLIER = 50`, excluding player corpses and club withdrawals)
- **x50 Military points** (`MILITARY_MULTIPLIER = 50`, with max-rank clamp fix)
- **Uncapped skills** (`SKILL_MAX = 500`, removing the 50 pre-Arch / 100 Seyan / 115 Arch walls)
- **Boosted player movement/action speed** (`PLAYER_SPEED_BONUS = 360`, ~1.8×–2× faster for players only)
- **Auto-VIP (`CF_PAID`)** granted on login so Arch-Mage/Gatekeeper trials, Orbs, multi-professions, and Random Dungeon shrines are unlocked out of the box
- **Macro Daemon disabled** ([Astonia_3_Server/base.c](Astonia_3_Server/base.c))

### Latency & Windows Client Improvements
- **`TCP_NODELAY`** enabled on both server and client sockets to eliminate Nagle + Delayed ACK stalls.
- **500ms dial-up jitter buffer removed**: shrunk the client's 12-tick receive buffer in `gui.c` down to 0–1 ticks (~41ms).
- **1ms Windows timer precision** (`timeBeginPeriod(1)`) and removed the `Sleep(100)` unfocused Alt-Tab throttle.
- **Modern windowed UX**: added minimize/close title-bar buttons, automatic screen centering, and crisp **2× integer scaling (`1600×1200`)** via `-2`.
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
Override defaults in `docker-compose.yml` or a `.env` file:
- `SERVER_IP` (default `127.0.0.1`) — set to your LAN or public IP if remote players are connecting.
- `AREAS` — space-separated list of area IDs to boot (defaults to all 34 playable areas).
- `MYSQL_PASSWORD` (default `flni1sbu`).
- `ENABLE_UPDATE_SERVER` (default `1`).

To tweak multipliers or speed, edit [Astonia_3_Server/tool.h](Astonia_3_Server/tool.h) and rebuild just the game container (your MariaDB saves remain untouched):
```bash
docker compose up -d --build server
```

---

## Quick Start: Building & Running the Client (Windows)

1. **Install Borland C++ 5.5** from the included installer:
   - `Extra/Borland Command Line Tools/freecommandLinetools (1).exe`
   - Install to the default path **`C:\Borland\BCC55`**.
2. **Build `moac.exe`**:
   ```powershell
   cd Astonia_3_Client\moac
   .\make.exe
   ```
3. **Play**:
   - Double-click **[play.bat](play.bat)** for centered `800×600` windowed mode (`moac.exe -w -s`).
   - Double-click **[play_2x.bat](play_2x.bat)** for crisp `1600×1200` 2× scaled windowed mode (`moac.exe -w -s -2`).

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

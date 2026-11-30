# Astonia 3 Server

Native 64-bit (`x86_64`) Linux build of the Astonia 3 game server, `chatserver`, `update_server`, and all 34 zone modules—packaged for Docker with **MariaDB 10.11**.

## Run (Docker)

From the repository root:

```bash
docker compose up -d --build
```

- Logs: `docker compose logs -f server`
- Stop cleanly (saves all players): `docker compose down`
- Create account / character:
  ```bash
  docker compose exec server ./create_account
  docker compose exec server ./create_character
  ```

## Configuration

Tune gameplay and networking via environment variables in `docker-compose.yml` or `.env` (restart `server` to apply, no rebuild required):

| Variable | Default | Description |
|---|---|---|
| `SERVER_IP` | `127.0.0.1` | Public or LAN IP advertised to clients |
| `AREAS` | all 34 areas | Space-separated area IDs to launch |
| `EXP_MULTIPLIER` | `100` | XP gain multiplier |
| `GOLD_MULTIPLIER` | `50` | Gold drop / reward multiplier |
| `MILITARY_MULTIPLIER` | `50` | Military points multiplier |
| `SKILL_MAX` | `500` | Skill cap |
| `PLAYER_SPEED_BONUS` | `360` | Player movement/action speed bonus |
| `AUTO_VIP` | `1` | Grant VIP status on login |

See the [root README](../README.md) for full details.

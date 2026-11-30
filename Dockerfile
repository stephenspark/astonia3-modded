FROM debian:bookworm-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        zlib1g-dev \
        libmariadb-dev \
        libmariadb-dev-compat \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Astonia_3_Server/ /src/

RUN mkdir -p .obj \
        runtime/generic \
        runtime/1 runtime/2 runtime/3 runtime/5 runtime/6 runtime/8 \
        runtime/10 runtime/11 runtime/13 runtime/14 runtime/15 runtime/16 \
        runtime/17 runtime/18 runtime/19 runtime/20 runtime/22 runtime/23 \
        runtime/24 runtime/25 runtime/26 runtime/28 runtime/29 runtime/31 \
        runtime/32 runtime/33 runtime/34 runtime/35 runtime/36 runtime/37 \
    && make -j"$(nproc)"

FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        libmariadb3 \
        zlib1g \
        mariadb-client \
        procps \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /src/server \
                    /src/chatserver \
                    /src/update_server \
                    /src/create_account \
                    /src/create_character \
                    /src/motd.txt \
                    /src/fk.txt \
                    /app/
COPY --from=builder /src/runtime /app/runtime
COPY --from=builder /src/zones /app/zones
RUN mkdir -p /app/client

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

ENV MYSQL_HOST=db \
    MYSQL_PASSWORD=flni1sbu \
    SERVER_IP=127.0.0.1 \
    ENABLE_UPDATE_SERVER=1 \
    EXP_MULTIPLIER=100 \
    GOLD_MULTIPLIER=50 \
    MILITARY_MULTIPLIER=50 \
    SKILL_MAX=500 \
    PLAYER_SPEED_BONUS=360 \
    AUTO_VIP=1 \
    AREAS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 22 23 24 25 26 28 29 30 31 32 33 34 36 37"

EXPOSE 5554 5556-5599 6214

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

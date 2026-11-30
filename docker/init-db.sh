#!/bin/sh
set -eu

echo "[init-db] Importing Astonia 3 schema (create_tables.sql)..."
sed 's/TYPE=MyISAM/ENGINE=MyISAM/g' /seed/create_tables.sql \
    | mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}"

echo "[init-db] Importing storage.sql into merc..."
mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}" merc < /seed/storage.sql

echo "[init-db] Importing merc.sql into merc..."
mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}" merc < /seed/merc.sql

echo "[init-db] Astonia 3 database initialization complete."

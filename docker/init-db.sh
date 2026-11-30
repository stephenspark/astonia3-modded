#!/bin/sh
set -eu

echo "[init-db] Importing Astonia 3 schema (create_tables.sql) as InnoDB..."
sed -e 's/TYPE=MyISAM/ENGINE=InnoDB ROW_FORMAT=DYNAMIC/g' \
    -e 's/ DELAY_KEY_WRITE=1//g' \
    -e 's/ MAX_ROWS=[0-9]*//g' \
    -e 's/ AVG_ROW_LENGTH=[0-9]*//g' \
    /seed/create_tables.sql \
    | mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}"

echo "[init-db] Importing storage.sql into merc..."
mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}" merc < /seed/storage.sql

echo "[init-db] Importing merc.sql into merc..."
mariadb --protocol=socket --default-character-set=latin1 -uroot -p"${MARIADB_ROOT_PASSWORD}" merc < /seed/merc.sql

echo "[init-db] Astonia 3 database initialization complete (InnoDB)."

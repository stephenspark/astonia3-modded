#ifndef ASTONIA_DISK32_H
#define ASTONIA_DISK32_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * 32-bit i386 on-disk binary layouts for MariaDB BLOB compatibility
 * (merc.sql, storage.sql, and existing 32-bit player saves).
 */

#define ITEM_DISK32_PAYLOAD 224
#define ITEM_DISK32_SIZE    228

#define CHAR_DISK32_BLK1_OFF 0
#define CHAR_DISK32_BLK1_LEN 928
#define CHAR_DISK32_BLK2_OFF 944
#define CHAR_DISK32_BLK2_LEN 44
#define CHAR_DISK32_BLK3_OFF 996
#define CHAR_DISK32_BLK3_LEN 96
#define CHAR_DISK32_SIZE     1092

#define DEPOT_DISK32_SIZE    (MAXDEPOT * ITEM_DISK32_SIZE)

struct item_disk32
{
	unsigned char payload[ITEM_DISK32_PAYLOAD];
	uint32_t next_pad;
};

struct char_disk32
{
	unsigned char raw[CHAR_DISK32_SIZE];
};

_Static_assert(sizeof(struct item_disk32) == ITEM_DISK32_SIZE, "item_disk32 must be 228 bytes");
_Static_assert(offsetof(struct item, next) == ITEM_DISK32_PAYLOAD, "struct item payload layout mismatch");
_Static_assert(sizeof(struct char_disk32) == CHAR_DISK32_SIZE, "char_disk32 must be 1092 bytes");
_Static_assert(offsetof(struct character, dat) == CHAR_DISK32_BLK1_LEN, "struct character block 1 mismatch");
_Static_assert((offsetof(struct character, resty) + sizeof(((struct character *)0)->resty) - offsetof(struct character, group)) == CHAR_DISK32_BLK2_LEN, "struct character block 2 mismatch");
_Static_assert((offsetof(struct character, prof) + P_MAX - offsetof(struct character, ef)) == CHAR_DISK32_BLK3_LEN, "struct character block 3 mismatch");

static inline void pack_item_disk32(const struct item *src, struct item_disk32 *dst)
{
	memcpy(dst->payload, src, ITEM_DISK32_PAYLOAD);
	dst->next_pad = 0;
}

static inline void unpack_item_disk32(const struct item_disk32 *src, struct item *dst)
{
	memset(dst, 0, sizeof(*dst));
	memcpy(dst, src->payload, ITEM_DISK32_PAYLOAD);
}

static inline void pack_char_disk32(const struct character *src, struct char_disk32 *dst)
{
	memset(dst->raw, 0, CHAR_DISK32_SIZE);
	memcpy(dst->raw + CHAR_DISK32_BLK1_OFF, src, CHAR_DISK32_BLK1_LEN);
	memcpy(dst->raw + CHAR_DISK32_BLK2_OFF, &src->group, CHAR_DISK32_BLK2_LEN);
	memcpy(dst->raw + CHAR_DISK32_BLK3_OFF, &src->ef[0], CHAR_DISK32_BLK3_LEN);
}

static inline void unpack_char_disk32(const struct char_disk32 *src, struct character *dst)
{
	memset(dst, 0, sizeof(*dst));
	memcpy(dst, src->raw + CHAR_DISK32_BLK1_OFF, CHAR_DISK32_BLK1_LEN);
	memcpy(&dst->group, src->raw + CHAR_DISK32_BLK2_OFF, CHAR_DISK32_BLK2_LEN);
	memcpy(&dst->ef[0], src->raw + CHAR_DISK32_BLK3_OFF, CHAR_DISK32_BLK3_LEN);
}

static inline void pack_depot_disk32(const struct depot_ppd *src, unsigned char *dst)
{
	int i;
	for (i = 0; i < MAXDEPOT; i++) {
		struct item_disk32 tmp;
		pack_item_disk32(&src->itm[i], &tmp);
		memcpy(dst + i * ITEM_DISK32_SIZE, &tmp, ITEM_DISK32_SIZE);
	}
}

static inline void unpack_depot_disk32(const unsigned char *src, int src_len, struct depot_ppd *dst)
{
	int i, cnt = src_len / ITEM_DISK32_SIZE;
	memset(dst, 0, sizeof(*dst));
	if (cnt > MAXDEPOT) cnt = MAXDEPOT;
	for (i = 0; i < cnt; i++) {
		struct item_disk32 tmp;
		memcpy(&tmp, src + i * ITEM_DISK32_SIZE, ITEM_DISK32_SIZE);
		unpack_item_disk32(&tmp, &dst->itm[i]);
	}
}

#endif /* ASTONIA_DISK32_H */

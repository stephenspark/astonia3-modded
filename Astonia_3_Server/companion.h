#ifndef ASTONIA_COMPANION_H
#define ASTONIA_COMPANION_H

#define COMP_NONE    0
#define COMP_WARRIOR 1
#define COMP_MAGE    2

#define COMP_STANCE_AGGRESSIVE 0
#define COMP_STANCE_DEFENSIVE  1
#define COMP_STANCE_PASSIVE    2

struct companion_ppd
{
	int type;       /* COMP_NONE / COMP_WARRIOR / COMP_MAGE */
	int stance;     /* COMP_STANCE_* */
	int active_cn;  /* runtime cn in current area (not valid across zones) */
	int active_ser; /* runtime serial in current area */
	int respawn_at; /* ticker when fallen companion may re-summon */
	int reserved[3];
};

struct companion_drv_data
{
	int owner_cn;
	int owner_ser;
	int owner_id;
	int comp_type;
	int last_scale_level;
	int last_buff_tick;
};

int  companion_char_driver(int type, int cn, int ret, int lastact);
void companion_tick_owner(int owner);
int  companion_get_owner(int comp_cn);
void companion_dismiss(int owner, int clear_ppd);
int  cmd_companion(int cn, char *ptr);

#endif

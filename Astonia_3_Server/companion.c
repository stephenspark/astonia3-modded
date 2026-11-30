/*
 * Solo AI Companion / Mercenary System for Astonia 3 Modded
 * Supports:
 *   /companion warrior | mage | aggressive | defensive | passive | dismiss
 * Auto-scales to owner's level, follows cleanly, assists & defends owner,
 * auto-heals/blesses (Mage) or tanks with Warcry (Warrior), credits kills/XP
 * to the owner, and persists across zone teleports via DRD_COMPANION_PPD.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#include "server.h"
#include "log.h"
#include "notify.h"
#include "direction.h"
#include "do.h"
#include "path.h"
#include "error.h"
#include "drdata.h"
#include "see.h"
#include "death.h"
#include "talk.h"
#include "effect.h"
#include "database.h"
#include "map.h"
#include "create.h"
#include "container.h"
#include "drvlib.h"
#include "tool.h"
#include "spell.h"
#include "light.h"
#include "los.h"
#include "date.h"
#include "libload.h"
#include "skill.h"
#include "sector.h"
#include "companion.h"

static const char *stance_name(int stance)
{
	switch (stance) {
		case COMP_STANCE_AGGRESSIVE: return "Aggressive";
		case COMP_STANCE_DEFENSIVE:  return "Defensive";
		case COMP_STANCE_PASSIVE:    return "Passive";
		default:                     return "Aggressive";
	}
}

static const char *comp_type_name(int ctype)
{
	switch (ctype) {
		case COMP_WARRIOR: return "Warrior";
		case COMP_MAGE:    return "Mage";
		default:           return "None";
	}
}

static int companion_find_live(int owner, struct companion_ppd *ppd)
{
	int co;
	if (!ppd) return 0;
	co = ppd->active_cn;
	if (co > 0 && co < MAXCHARS &&
	    (ch[co].flags & CF_USED) &&
	    !(ch[co].flags & CF_DEAD) &&
	    ch[co].serial == ppd->active_ser &&
	    ch[co].driver == CDR_COMPANION) {
		struct companion_drv_data *dat = set_data(co, DRD_COMPANION_DRV, sizeof(*dat));
		if (dat && dat->owner_cn == owner && dat->owner_ser == ch[owner].serial) {
			return co;
		}
	}
	ppd->active_cn = 0;
	ppd->active_ser = 0;
	return 0;
}

int companion_get_owner(int comp_cn)
{
	struct companion_drv_data *dat;
	int ow;
	if (comp_cn < 1 || comp_cn >= MAXCHARS || ch[comp_cn].driver != CDR_COMPANION) return 0;
	dat = set_data(comp_cn, DRD_COMPANION_DRV, sizeof(*dat));
	if (!dat) return 0;
	ow = dat->owner_cn;
	if (ow > 0 && ow < MAXCHARS &&
	    (ch[ow].flags & CF_USED) &&
	    (ch[ow].flags & CF_PLAYER) &&
	    ch[ow].serial == dat->owner_ser) {
		return ow;
	}
	return 0;
}

static void companion_scale_stats(int co, int owner, int comp_type)
{
	int lv = ch[owner].level;
	int prim, sec, hp_val, mana_val, end_val, weap_val, arm_val;
	int i;

	if (lv < 1) lv = 1;
	if (lv > 200) lv = 200;

	/* Clear base values cleanly before rescaling */
	for (i = 0; i < V_MAX; i++) ch[co].value[1][i] = 0;

	/* Skill curve tuned to feel impactful & survivable in solo progression */
	prim = 14 + lv * 2;
	sec  = 10 + (lv * 3) / 2;
	if (prim > 420) prim = 420;
	if (sec  > 360) sec  = 360;

	if (comp_type == COMP_WARRIOR) {
		hp_val   = 45 + lv * 14;
		end_val  = 40 + lv * 6;
		mana_val = 0;
		weap_val = 14 + (lv * 5) / 4;
		arm_val  = 12 + (lv * 9) / 8;

		ch[co].flags |= CF_WARRIOR | CF_MALE | CF_ARCH;
		ch[co].flags &= ~CF_MAGE;
		ch[co].sprite = 82; /* Male Arch-Warrior with two-handed blade */
		ch[co].c1 = (24 << 10) | (20 << 5) | 12; /* Gold trim */
		ch[co].c2 = (10 << 10) | (16 << 5) | 28; /* Royal sapphire tabard */
		ch[co].c3 = (18 << 10) | (18 << 5) | 20; /* Polished steel */
		snprintf(ch[co].name, sizeof(ch[co].name), "Companion Knight");
		snprintf(ch[co].description, sizeof(ch[co].description),
			"A loyal sworn knight fighting at %s's side.", ch[owner].name);

		ch[co].value[1][V_HP]          = hp_val;
		ch[co].value[1][V_ENDURANCE]   = end_val;
		ch[co].value[1][V_STR]         = prim;
		ch[co].value[1][V_AGI]         = prim;
		ch[co].value[1][V_WIS]         = sec;
		ch[co].value[1][V_INT]         = sec;
		ch[co].value[1][V_ATTACK]      = prim + 6;
		ch[co].value[1][V_PARRY]       = prim + 6;
		ch[co].value[1][V_TWOHAND]     = prim + 4;
		ch[co].value[1][V_SWORD]       = prim;
		ch[co].value[1][V_TACTICS]     = sec;
		ch[co].value[1][V_BODYCONTROL] = sec;
		ch[co].value[1][V_ARMORSKILL]  = sec;
		ch[co].value[1][V_IMMUNITY]    = prim;
		ch[co].value[1][V_WARCRY]      = sec;
		ch[co].value[1][V_REGENERATE]  = sec + 10;
		ch[co].value[1][V_SURROUND]    = sec / 2;
		ch[co].value[1][V_WEAPON]      = weap_val;
		ch[co].value[1][V_ARMOR]       = arm_val;
		ch[co].value[1][V_SPEED]       = 160; /* Keep pace with boosted solo player */
	} else {
		hp_val   = 35 + lv * 9;
		end_val  = 30 + lv * 3;
		mana_val = 60 + lv * 14;
		weap_val = 8 + lv / 2;
		arm_val  = 10 + (lv * 3) / 4;

		ch[co].flags |= CF_MAGE | CF_FEMALE | CF_ARCH;
		ch[co].flags &= ~CF_WARRIOR;
		ch[co].sprite = 72; /* Female Arch-Mage with staff */
		ch[co].c1 = (26 << 10) | (22 << 5) | 12; /* Warm gold sash */
		ch[co].c2 = (14 << 10) | (10 << 5) | 28; /* Arcane violet robes */
		ch[co].c3 = (12 << 10) | (24 << 5) | 28; /* Ethereal cyan mantle */
		snprintf(ch[co].name, sizeof(ch[co].name), "Companion Mage");
		snprintf(ch[co].description, sizeof(ch[co].description),
			"An arcane companion aiding %s with heals, blessings, and fire.", ch[owner].name);

		ch[co].value[1][V_HP]          = hp_val;
		ch[co].value[1][V_ENDURANCE]   = end_val;
		ch[co].value[1][V_MANA]        = mana_val;
		ch[co].value[1][V_INT]         = prim + 6;
		ch[co].value[1][V_WIS]         = prim + 6;
		ch[co].value[1][V_AGI]         = sec;
		ch[co].value[1][V_STR]         = sec / 2;
		ch[co].value[1][V_MAGICSHIELD] = prim + 8;
		ch[co].value[1][V_HEAL]        = prim + 4;
		ch[co].value[1][V_BLESS]       = prim;
		ch[co].value[1][V_FIREBALL]    = prim + 4;
		ch[co].value[1][V_FLASH]       = prim;
		ch[co].value[1][V_FREEZE]      = sec;
		ch[co].value[1][V_DURATION]    = sec;
		ch[co].value[1][V_IMMUNITY]    = prim;
		ch[co].value[1][V_MEDITATE]    = prim + 10;
		ch[co].value[1][V_DAGGER]      = sec;
		ch[co].value[1][V_STAFF]       = sec;
		ch[co].value[1][V_WEAPON]      = weap_val;
		ch[co].value[1][V_ARMOR]       = arm_val;
		ch[co].value[1][V_SPEED]       = 160;
	}

	ch[co].level = lv;
	ch[co].exp = ch[co].exp_used = level2exp(lv);
	update_char(co);

	ch[co].hp        = ch[co].value[0][V_HP] * POWERSCALE;
	ch[co].endurance = ch[co].value[0][V_ENDURANCE] * POWERSCALE;
	ch[co].mana      = ch[co].value[0][V_MANA] * POWERSCALE;
	if (comp_type == COMP_MAGE && ch[co].value[0][V_MAGICSHIELD] > 0) {
		ch[co].lifeshield = ch[co].value[0][V_MAGICSHIELD] * POWERSCALE;
	}
}

static int companion_spawn(int owner, struct companion_ppd *ppd, int announce)
{
	int co;
	struct companion_drv_data *dat;

	if (!owner || !ppd || ppd->type == COMP_NONE) return 0;

	/* Remove any stale companion first */
	if ((co = companion_find_live(owner, ppd)) != 0) {
		remove_destroy_char(co);
		ppd->active_cn = 0;
		ppd->active_ser = 0;
	}

	co = alloc_char();
	if (!co) return 0;

	ch[co].flags = CF_USED | CF_ALIVE | CF_PLAYERLIKE | CF_NOBODY | CF_HASNAME | CF_NOPLRATT;
	ch[co].serial = sercn++;
	ch[co].group = ch[owner].group;
	ch[co].driver = CDR_COMPANION;
	ch[co].dir = ch[owner].dir ? ch[owner].dir : DX_RIGHTDOWN;
	ch[co].tmpx = ch[co].restx = ch[owner].x;
	ch[co].tmpy = ch[co].resty = ch[owner].y;
	ch[co].tmpa = ch[co].resta = areaID;
	ch[co].speed_mode = SM_FAST;

	companion_scale_stats(co, owner, ppd->type);

	dat = set_data(co, DRD_COMPANION_DRV, sizeof(*dat));
	if (!dat) {
		destroy_char(co);
		return 0;
	}
	dat->owner_cn = owner;
	dat->owner_ser = ch[owner].serial;
	dat->owner_id = ch[owner].ID;
	dat->comp_type = ppd->type;
	dat->last_scale_level = ch[owner].level;
	dat->last_buff_tick = 0;

	if (!drop_char_extended(co, ch[owner].x, ch[owner].y, 4)) {
		destroy_char(co);
		return 0;
	}

	ppd->active_cn = co;
	ppd->active_ser = ch[co].serial;
	ppd->respawn_at = 0;

	fight_driver_set_dist(co, 18, 10, 22);
	fight_driver_set_home(co, ch[owner].x, ch[owner].y);

	if (announce) {
		log_char(owner, LOG_SYSTEM, 0,
			"Summoned Lv.%d %s (%s stance). Use /companion for options.",
			ch[co].level, ch[co].name, stance_name(ppd->stance));
	}
	return co;
}

void companion_dismiss(int owner, int clear_ppd)
{
	struct companion_ppd *ppd;
	int co;

	if (!owner || !(ch[owner].flags & CF_PLAYER)) return;
	ppd = set_data(owner, DRD_COMPANION_PPD, sizeof(*ppd));
	if (!ppd) return;

	if ((co = companion_find_live(owner, ppd)) != 0) {
		remove_destroy_char(co);
	}
	ppd->active_cn = 0;
	ppd->active_ser = 0;
	ppd->respawn_at = 0;
	if (clear_ppd) {
		ppd->type = COMP_NONE;
	}
}

void companion_tick_owner(int owner)
{
	struct companion_ppd *ppd;
	int co;

	if (!owner || !(ch[owner].flags & CF_PLAYER) || (ch[owner].flags & CF_DEAD)) return;
	ppd = set_data(owner, DRD_COMPANION_PPD, sizeof(*ppd));
	if (!ppd || ppd->type == COMP_NONE) return;

	co = companion_find_live(owner, ppd);
	if (!co) {
		if (ppd->respawn_at && ticker < ppd->respawn_at) return;
		companion_spawn(owner, ppd, 0);
	} else {
		struct companion_drv_data *dat = set_data(co, DRD_COMPANION_DRV, sizeof(*dat));
		if (dat && dat->last_scale_level != ch[owner].level) {
			companion_scale_stats(co, owner, ppd->type);
			dat->last_scale_level = ch[owner].level;
			log_char(owner, LOG_SYSTEM, 0, "%s scaled up to Lv.%d!", ch[co].name, ch[co].level);
		}
	}
}

static int companion_do_driver(int cn, int ret, int lastact)
{
	struct companion_drv_data *dat;
	struct companion_ppd *ppd;
	struct msg *msg, *next;
	int owner, stance, dist;

	dat = set_data(cn, DRD_COMPANION_DRV, sizeof(*dat));
	if (!dat) {
		remove_destroy_char(cn);
		return 1;
	}

	owner = dat->owner_cn;
	if (owner < 1 || owner >= MAXCHARS ||
	    !(ch[owner].flags & CF_USED) ||
	    !(ch[owner].flags & CF_PLAYER) ||
	    ch[owner].serial != dat->owner_ser) {
		remove_destroy_char(cn);
		return 1;
	}

	ppd = set_data(owner, DRD_COMPANION_PPD, sizeof(*ppd));
	stance = ppd ? ppd->stance : COMP_STANCE_AGGRESSIVE;

	/* Keep home anchored on the owner so fight_driver never wanders off */
	fight_driver_set_home(cn, ch[owner].x, ch[owner].y);
	ch[cn].restx = ch[owner].x;
	ch[cn].resty = ch[owner].y;

	/* Process messages: detect enemies attacking owner or companion */
	for (msg = ch[cn].msg; msg; msg = next) {
		next = msg->next;

		if (msg->type == NT_GOTHIT) {
			int att = msg->dat1;
			if (stance != COMP_STANCE_PASSIVE && att > 0 && att < MAXCHARS &&
			    att != owner && can_attack(cn, att)) {
				fight_driver_add_enemy(cn, att, 1, 1);
			}
		} else if (msg->type == NT_SEEHIT) {
			int att = msg->dat1;
			int def = msg->dat2;
			if (stance != COMP_STANCE_PASSIVE) {
				if (att == owner && def > 0 && def < MAXCHARS && can_attack(cn, def)) {
					fight_driver_add_enemy(cn, def, 1, 1);
				} else if (def == owner && att > 0 && att < MAXCHARS && can_attack(cn, att)) {
					fight_driver_add_enemy(cn, att, 1, 1);
				}
			}
		} else if (msg->type == NT_CHAR) {
			int co = msg->dat1;
			if (stance == COMP_STANCE_AGGRESSIVE &&
			    co > 0 && co < MAXCHARS && co != cn && co != owner &&
			    !(ch[co].flags & (CF_PLAYER | CF_PLAYERLIKE | CF_NOATTACK | CF_IMMORTAL | CF_DEAD)) &&
			    char_dist(owner, co) <= 10 &&
			    can_attack(cn, co) &&
			    char_see_char(cn, co)) {
				fight_driver_add_enemy(cn, co, 0, 1);
			}
		}
		remove_message(cn, msg);
	}

	if (stance == COMP_STANCE_PASSIVE) {
		fight_driver_reset(cn);
	}

	dist = char_dist(cn, owner);

	/* If owner moved far ahead (e.g., teleporter inside same zone or speed gap), snap right beside them */
	if (dist > 16) {
		fight_driver_reset(cn);
		if (teleport_char_driver(cn, ch[owner].x, ch[owner].y)) return 1;
	}

	/* Mage Companion Support AI: Magic Shield self, Auto-Heal owner/self, Auto-Bless owner/self */
	if (dat->comp_type == COMP_MAGE && ch[cn].mana > 12 * POWERSCALE) {
		int max_sh = ch[cn].value[0][V_MAGICSHIELD] * POWERSCALE;
		if (max_sh > 0 && ch[cn].lifeshield < max_sh / 2 && ch[cn].mana >= 20 * POWERSCALE) {
			if (do_magicshield(cn)) return 1;
		}
		if (!(ch[owner].flags & CF_DEAD) && dist <= 12 &&
		    ch[owner].hp < (ch[owner].value[0][V_HP] * POWERSCALE * 78) / 100 &&
		    ch[cn].value[0][V_HEAL] > 0) {
			if (do_heal(cn, owner)) return 1;
		}
		if (ch[cn].hp < (ch[cn].value[0][V_HP] * POWERSCALE * 65) / 100 &&
		    ch[cn].value[0][V_HEAL] > 0) {
			if (do_heal(cn, cn)) return 1;
		}
		if (ticker - dat->last_buff_tick > TICKS * 3 && dist <= 10 && ch[cn].value[0][V_BLESS] > 0) {
			if (!(ch[owner].flags & CF_DEAD) && may_add_spell(owner, IDR_BLESS)) {
				dat->last_buff_tick = ticker;
				if (do_bless(cn, owner)) return 1;
			}
			if (may_add_spell(cn, IDR_BLESS)) {
				dat->last_buff_tick = ticker;
				if (do_bless(cn, cn)) return 1;
			}
		}
	}

	/* Leash back to owner if strayed too far during combat */
	if (dist > 11) {
		fight_driver_reset(cn);
		if (move_driver(cn, ch[owner].x, ch[owner].y, 2)) return 1;
	}

	/* Combat AI (Warrior melee+Warcry, Mage Fireball/Ball/Freeze/Flash) */
	if (stance != COMP_STANCE_PASSIVE) {
		fight_driver_update(cn);
		if (fight_driver_attack_visible(cn, 0)) return 1;
	}

	/* Follow owner closely when out of combat */
	if (dist > 3) {
		if (move_driver(cn, ch[owner].x, ch[owner].y, 2)) return 1;
	}

	do_idle(cn, TICKS / 2);
	return 1;
}

static int companion_died(int cn, int killer)
{
	struct companion_drv_data *dat = set_data(cn, DRD_COMPANION_DRV, sizeof(*dat));
	if (dat) {
		int ow = dat->owner_cn;
		if (ow > 0 && ow < MAXCHARS &&
		    (ch[ow].flags & CF_USED) &&
		    (ch[ow].flags & CF_PLAYER) &&
		    ch[ow].serial == dat->owner_ser) {
			struct companion_ppd *ppd = set_data(ow, DRD_COMPANION_PPD, sizeof(*ppd));
			if (ppd) {
				ppd->active_cn = 0;
				ppd->active_ser = 0;
				ppd->respawn_at = ticker + TICKS * 8;
			}
			log_char(ow, LOG_SYSTEM, 0,
				"%s has fallen and will rally to your side in 8 seconds!", ch[cn].name);
		}
	}
	return 1;
}

int companion_char_driver(int type, int cn, int ret, int lastact)
{
	switch (type) {
		case CDT_DRIVER:  return companion_do_driver(cn, ret, lastact);
		case CDT_DEAD:    return companion_died(cn, ret);
		case CDT_RESPAWN: return 1;
		default:          return 0;
	}
}

int cmd_companion(int cn, char *ptr)
{
	struct companion_ppd *ppd;
	char arg[64];
	int i = 0, co;

	ppd = set_data(cn, DRD_COMPANION_PPD, sizeof(*ppd));
	if (!ppd) return 1;

	while (*ptr && isspace((unsigned char)*ptr)) ptr++;
	while (*ptr && !isspace((unsigned char)*ptr) && i < (int)sizeof(arg) - 1) {
		arg[i++] = (char)tolower((unsigned char)*ptr++);
	}
	arg[i] = 0;

	if (!arg[0] || !strcmp(arg, "status") || !strcmp(arg, "help")) {
		co = companion_find_live(cn, ppd);
		if (ppd->type == COMP_NONE) {
			log_char(cn, LOG_SYSTEM, 0,
				"No active companion. Usage: /companion warrior | mage | aggressive | defensive | passive | dismiss");
		} else if (co) {
			log_char(cn, LOG_SYSTEM, 0,
				"Active Companion: %s (Lv.%d, HP %d/%d, Stance: %s). Options: warrior | mage | aggressive | defensive | passive | dismiss",
				ch[co].name, ch[co].level,
				ch[co].hp / POWERSCALE, ch[co].value[0][V_HP],
				stance_name(ppd->stance));
		} else {
			log_char(cn, LOG_SYSTEM, 0,
				"Companion: %s (Stance: %s, rallying soon). Options: warrior | mage | aggressive | defensive | passive | dismiss",
				comp_type_name(ppd->type), stance_name(ppd->stance));
		}
		return 1;
	}

	if (!strcmp(arg, "warrior") || !strcmp(arg, "w") || !strcmp(arg, "tank") || !strcmp(arg, "knight")) {
		ppd->type = COMP_WARRIOR;
		ppd->respawn_at = 0;
		if (!companion_spawn(cn, ppd, 1)) {
			log_char(cn, LOG_SYSTEM, 0, "Could not summon companion right here (no free tile nearby).");
		}
		return 1;
	}

	if (!strcmp(arg, "mage") || !strcmp(arg, "m") || !strcmp(arg, "healer") || !strcmp(arg, "wizard")) {
		ppd->type = COMP_MAGE;
		ppd->respawn_at = 0;
		if (!companion_spawn(cn, ppd, 1)) {
			log_char(cn, LOG_SYSTEM, 0, "Could not summon companion right here (no free tile nearby).");
		}
		return 1;
	}

	if (!strcmp(arg, "aggressive") || !strcmp(arg, "agg") || !strcmp(arg, "attack")) {
		ppd->stance = COMP_STANCE_AGGRESSIVE;
		log_char(cn, LOG_SYSTEM, 0, "Companion stance set to Aggressive (engages nearby enemies & assists you).");
		return 1;
	}

	if (!strcmp(arg, "defensive") || !strcmp(arg, "def") || !strcmp(arg, "assist")) {
		ppd->stance = COMP_STANCE_DEFENSIVE;
		log_char(cn, LOG_SYSTEM, 0, "Companion stance set to Defensive (assists your attacks & defends you).");
		return 1;
	}

	if (!strcmp(arg, "passive") || !strcmp(arg, "pas") || !strcmp(arg, "follow")) {
		ppd->stance = COMP_STANCE_PASSIVE;
		if ((co = companion_find_live(cn, ppd)) != 0) fight_driver_reset(co);
		log_char(cn, LOG_SYSTEM, 0, "Companion stance set to Passive (follows & supports without attacking).");
		return 1;
	}

	if (!strcmp(arg, "dismiss") || !strcmp(arg, "off") || !strcmp(arg, "stop") || !strcmp(arg, "none")) {
		companion_dismiss(cn, 1);
		log_char(cn, LOG_SYSTEM, 0, "Companion dismissed.");
		return 1;
	}

	log_char(cn, LOG_SYSTEM, 0,
		"Unknown option '%s'. Usage: /companion warrior | mage | aggressive | defensive | passive | dismiss", arg);
	return 1;
}

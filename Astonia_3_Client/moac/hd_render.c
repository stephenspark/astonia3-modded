/*
 * hd_render.c — 32-bit True-Color SDL2 GPU Renderer, HD Sprite Pipeline,
 *               Windows GDI TrueType Font Atlas, Floating Popups & Remaster Overlay
 */

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <SDL.h>
#include <png.h>

#include "main.h"
#include "dd.h"
#include "sound.h"
#include "hd_render.h"

/* Runtime remaster toggles */
int hd_sprites_enabled = 1;
int hd_fonts_enabled   = 0;
int hd_widescreen      = 0;
int hd_interp_enabled  = 1;
int hd_show_fps        = 1;
int hd_show_overlay    = 0;
float hd_subtick_alpha = 0.0f;
int hd_widescreen_dx   = 0;

/* Renderer & viewport state */
static SDL_Renderer *g_ren = NULL;
static SDL_Rect g_dst = { 0, 0, 800, 600 };
static int g_log_w = 800;
static int g_log_h = 600;
static int g_frame_started = 0;

/* Helpers: RGB565 <-> RGBA8888 */
static inline void rgb565_to_rgb8(unsigned short c, uint8_t *r, uint8_t *g, uint8_t *b)
{
	int r5 = (c >> 11) & 0x1F;
	int g6 = (c >> 5)  & 0x3F;
	int b5 = (c >> 0)  & 0x1F;
	*r = (uint8_t)((r5 << 3) | (r5 >> 2));
	*g = (uint8_t)((g6 << 2) | (g6 >> 4));
	*b = (uint8_t)((b5 << 3) | (b5 >> 2));
}

static inline void irgb_to_rgb8(unsigned short c, uint8_t *r, uint8_t *g, uint8_t *b)
{
	int r5 = IGET_R(c);
	int g5 = IGET_G(c);
	int b5 = IGET_B(c);
	*r = (uint8_t)((r5 << 3) | (r5 >> 2));
	*g = (uint8_t)((g5 << 3) | (g5 >> 2));
	*b = (uint8_t)((b5 << 3) | (b5 >> 2));
}

static inline float map_x(float lx)
{
	return (float)g_dst.x + lx * ((float)g_dst.w / (float)(g_log_w > 0 ? g_log_w : 1));
}

static inline float map_y(float ly)
{
	return (float)g_dst.y + ly * ((float)g_dst.h / (float)(g_log_h > 0 ? g_log_h : 1));
}

static inline float scale_x(float lw)
{
	return lw * ((float)g_dst.w / (float)(g_log_w > 0 ? g_log_w : 1));
}

static inline float scale_y(float lh)
{
	return lh * ((float)g_dst.h / (float)(g_log_h > 0 ? g_log_h : 1));
}

static void apply_clip(int clipsx, int clipsy, int clipex, int clipey, int x_offset, int y_offset)
{
	SDL_Rect rc;
	int x0 = (int)floorf(map_x((float)(clipsx + x_offset)));
	int y0 = (int)floorf(map_y((float)(clipsy + y_offset)));
	int x1 = (int)ceilf(map_x((float)(clipex + x_offset)));
	int y1 = (int)ceilf(map_y((float)(clipey + y_offset)));

	if (x0 < g_dst.x) x0 = g_dst.x;
	if (y0 < g_dst.y) y0 = g_dst.y;
	if (x1 > g_dst.x + g_dst.w) x1 = g_dst.x + g_dst.w;
	if (y1 > g_dst.y + g_dst.h) y1 = g_dst.y + g_dst.h;

	rc.x = x0;
	rc.y = y0;
	rc.w = (x1 > x0) ? (x1 - x0) : 0;
	rc.h = (y1 > y0) ? (y1 - y0) : 0;
	SDL_RenderSetClipRect(g_ren, &rc);
}

/* ============================================================================
 * 1. Disk HD PNG Override Cache (../gfx_hd/<bucket>/<sprite>.png)
 * ============================================================================ */

#define HD_PNG_CACHE_SIZE 512

struct hd_png_entry
{
	int sprite_id;
	int status;       /* 0=unused, 1=loaded, -1=not_found */
	int w, h;
	uint8_t *rgba;
	unsigned int last_use;
};

static struct hd_png_entry g_png_cache[HD_PNG_CACHE_SIZE];
static unsigned int g_png_tick = 1;
static int g_gfx_hd_checked = 0;
static int g_gfx_hd_exists = 0;

static int load_rgba_png_file(const char *path, uint8_t **out_rgba, int *out_w, int *out_h)
{
	FILE *fp = fopen(path, "rb");
	png_structp png_ptr;
	png_infop info_ptr;
	png_uint_32 w, h;
	int bit_depth, color_type;
	uint8_t *buf;
	png_bytep *rows;
	png_uint_32 y;

	if (!fp) return -1;

	png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
	if (!png_ptr) { fclose(fp); return -1; }
	info_ptr = png_create_info_struct(png_ptr);
	if (!info_ptr) { png_destroy_read_struct(&png_ptr, NULL, NULL); fclose(fp); return -1; }
	if (setjmp(png_jmpbuf(png_ptr))) {
		png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
		fclose(fp);
		return -1;
	}

	png_init_io(png_ptr, fp);
	png_read_info(png_ptr, info_ptr);
	png_get_IHDR(png_ptr, info_ptr, &w, &h, &bit_depth, &color_type, NULL, NULL, NULL);

	if (bit_depth == 16) png_set_strip_16(png_ptr);
	if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
	if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
	if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png_ptr);
	if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE)
		png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
	if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
		png_set_gray_to_rgb(png_ptr);

	png_read_update_info(png_ptr, info_ptr);

	buf = (uint8_t *)malloc((size_t)w * h * 4);
	rows = (png_bytep *)malloc((size_t)h * sizeof(png_bytep));
	if (!buf || !rows) {
		free(buf); free(rows);
		png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
		fclose(fp);
		return -1;
	}
	for (y = 0; y < h; y++) rows[y] = buf + (size_t)y * w * 4;
	png_read_image(png_ptr, rows);

	free(rows);
	png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
	fclose(fp);

	*out_rgba = buf;
	*out_w = (int)w;
	*out_h = (int)h;
	return 0;
}

static const struct hd_png_entry *lookup_hd_png(int sprite_id)
{
	int i, victim = 0;
	unsigned int oldest = 0xFFFFFFFFu;
	char path[260];

	if (!g_gfx_hd_checked) {
		DWORD attr = GetFileAttributesA("../gfx_hd");
		g_gfx_hd_exists = (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) ? 1 : 0;
		g_gfx_hd_checked = 1;
	}
	if (!g_gfx_hd_exists || sprite_id < 0) return NULL;

	g_png_tick++;
	for (i = 0; i < HD_PNG_CACHE_SIZE; i++) {
		if (g_png_cache[i].status != 0 && g_png_cache[i].sprite_id == sprite_id) {
			g_png_cache[i].last_use = g_png_tick;
			return (g_png_cache[i].status == 1) ? &g_png_cache[i] : NULL;
		}
		if (g_png_cache[i].status == 0) {
			victim = i;
			oldest = 0;
		} else if (g_png_cache[i].last_use < oldest) {
			oldest = g_png_cache[i].last_use;
			victim = i;
		}
	}

	if (g_png_cache[victim].rgba) {
		free(g_png_cache[victim].rgba);
		g_png_cache[victim].rgba = NULL;
	}
	g_png_cache[victim].sprite_id = sprite_id;
	g_png_cache[victim].last_use = g_png_tick;

	snprintf(path, sizeof(path), "../gfx_hd/%08d/%08d.png", (sprite_id / 1000) * 1000, sprite_id);
	if (load_rgba_png_file(path, &g_png_cache[victim].rgba, &g_png_cache[victim].w, &g_png_cache[victim].h) == 0) {
		g_png_cache[victim].status = 1;
		return &g_png_cache[victim];
	}

	g_png_cache[victim].status = -1;
	return NULL;
}

/* ============================================================================
 * 2. Fast Real-Time 2x Edge-Aware Premultiplied RGBA Upscaler
 * ============================================================================ */

static inline int hd_color_dist(const uint8_t *a, const uint8_t *b)
{
	int da = abs((int)a[3] - (int)b[3]);
	if (a[3] == 0 && b[3] == 0) return 0;
	if (da > 48) return 9999;
	int dr = (int)a[0] - (int)b[0];
	int dg = (int)a[1] - (int)b[1];
	int db = (int)a[2] - (int)b[2];
	return (dr * dr * 3 + dg * dg * 6 + db * db * 2) / 11 + da * da * 2;
}

static inline void hd_blend_premul(uint8_t *out, const uint8_t *a, const uint8_t *b, int wa, int wb)
{
	int totw = wa + wb;
	int a_num = (int)a[3] * wa + (int)b[3] * wb;
	int out_a = (a_num + totw / 2) / totw;
	if (out_a <= 0) {
		out[0] = out[1] = out[2] = out[3] = 0;
		return;
	}
	int r_num = (int)a[0] * (int)a[3] * wa + (int)b[0] * (int)b[3] * wb;
	int g_num = (int)a[1] * (int)a[3] * wa + (int)b[1] * (int)b[3] * wb;
	int b_num = (int)a[2] * (int)a[3] * wa + (int)b[2] * (int)b[3] * wb;
	out[0] = (uint8_t)min(255, (r_num + a_num / 2) / a_num);
	out[1] = (uint8_t)min(255, (g_num + a_num / 2) / a_num);
	out[2] = (uint8_t)min(255, (b_num + a_num / 2) / a_num);
	out[3] = (uint8_t)min(255, out_a);
}

static uint8_t *upscale_2x_rgba(const uint8_t *src, int w, int h)
{
	int dw = w * 2, dh = h * 2;
	uint8_t *dst = (uint8_t *)malloc((size_t)dw * dh * 4);
	const int THRESH = 900;
	int x, y;

	if (!dst) return NULL;

	for (y = 0; y < h; y++) {
		int ym = (y > 0) ? y - 1 : 0;
		int yp = (y + 1 < h) ? y + 1 : h - 1;
		for (x = 0; x < w; x++) {
			int xm = (x > 0) ? x - 1 : 0;
			int xp = (x + 1 < w) ? x + 1 : w - 1;

			const uint8_t *C = src + ((size_t)y * w + x) * 4;
			const uint8_t *U = src + ((size_t)ym * w + x) * 4;
			const uint8_t *D = src + ((size_t)yp * w + x) * 4;
			const uint8_t *L = src + ((size_t)y * w + xm) * 4;
			const uint8_t *R = src + ((size_t)y * w + xp) * 4;

			uint8_t *q00 = dst + (((size_t)y * 2 + 0) * dw + (x * 2 + 0)) * 4;
			uint8_t *q10 = dst + (((size_t)y * 2 + 0) * dw + (x * 2 + 1)) * 4;
			uint8_t *q01 = dst + (((size_t)y * 2 + 1) * dw + (x * 2 + 0)) * 4;
			uint8_t *q11 = dst + (((size_t)y * 2 + 1) * dw + (x * 2 + 1)) * 4;

			int eq_ud = hd_color_dist(U, D) < THRESH;
			int eq_lr = hd_color_dist(L, R) < THRESH;

			memcpy(q00, C, 4);
			memcpy(q10, C, 4);
			memcpy(q01, C, 4);
			memcpy(q11, C, 4);

			if (!eq_ud && !eq_lr) {
				if (hd_color_dist(U, L) < THRESH) hd_blend_premul(q00, C, U, 1, 3);
				if (hd_color_dist(U, R) < THRESH) hd_blend_premul(q10, C, U, 1, 3);
				if (hd_color_dist(D, L) < THRESH) hd_blend_premul(q01, C, D, 1, 3);
				if (hd_color_dist(D, R) < THRESH) hd_blend_premul(q11, C, D, 1, 3);
			} else {
				if (hd_color_dist(C, U) < THRESH && hd_color_dist(C, L) < THRESH) {
					uint8_t tmp[4];
					hd_blend_premul(tmp, U, L, 1, 1);
					hd_blend_premul(q00, C, tmp, 3, 1);
				}
				if (hd_color_dist(C, U) < THRESH && hd_color_dist(C, R) < THRESH) {
					uint8_t tmp[4];
					hd_blend_premul(tmp, U, R, 1, 1);
					hd_blend_premul(q10, C, tmp, 3, 1);
				}
				if (hd_color_dist(C, D) < THRESH && hd_color_dist(C, L) < THRESH) {
					uint8_t tmp[4];
					hd_blend_premul(tmp, D, L, 1, 1);
					hd_blend_premul(q01, C, tmp, 3, 1);
				}
				if (hd_color_dist(C, D) < THRESH && hd_color_dist(C, R) < THRESH) {
					uint8_t tmp[4];
					hd_blend_premul(tmp, D, R, 1, 1);
					hd_blend_premul(q11, C, tmp, 3, 1);
				}
			}
		}
	}
	return dst;
}

/* ============================================================================
 * 3. GPU Sprite Texture Cache (mirrors dd.c's SYSTEMCACHE slots)
 * ============================================================================ */

struct hd_tex_slot
{
	SDL_Texture *tex;
	int tex_w, tex_h;
	int built_mode; /* -1=empty, 0=classic, 1=hd */
};

static struct hd_tex_slot *g_sc_tex = NULL;
static int g_max_sc = 0;

void hd_invalidate_sc(int sidx)
{
	if (!g_sc_tex || sidx < 0 || sidx >= g_max_sc) return;
	if (g_sc_tex[sidx].tex) {
		SDL_DestroyTexture(g_sc_tex[sidx].tex);
		g_sc_tex[sidx].tex = NULL;
	}
	g_sc_tex[sidx].built_mode = -1;
}

void hd_invalidate_all_sprites(void)
{
	int i;
	if (!g_sc_tex) return;
	for (i = 0; i < g_max_sc; i++) {
		if (g_sc_tex[i].tex) {
			SDL_DestroyTexture(g_sc_tex[i].tex);
			g_sc_tex[i].tex = NULL;
		}
		g_sc_tex[i].built_mode = -1;
	}
}

/*
 * Transfer dynamic lighting, armor colorization, freeze, and grid from the 1x
 * SYSTEMCACHE RGBA buffer onto an HD (2x/4x) PNG from gfx_hd/, preserving
 * full HD detail while matching Astonia 3's exact per-pixel lighting/dyes!
 */
static uint8_t *apply_fx_to_hd_png(const struct hd_png_entry *hd, const uint8_t *sc_rgba, int sc_w, int sc_h)
{
	int hw = hd->w, hh = hd->h;
	uint8_t *out = (uint8_t *)malloc((size_t)hw * hh * 4);
	int x, y;
	if (!out) return NULL;

	/* Compute average luminance/color modulation per source texel using smooth bilinear lookup */
	for (y = 0; y < hh; y++) {
		int sy = (y * sc_h) / hh;
		if (sy >= sc_h) sy = sc_h - 1;
		for (x = 0; x < hw; x++) {
			int sx = (x * sc_w) / hw;
			if (sx >= sc_w) sx = sc_w - 1;

			const uint8_t *hp = hd->rgba + ((size_t)y * hw + x) * 4;
			const uint8_t *sp = sc_rgba + ((size_t)sy * sc_w + sx) * 4;
			uint8_t *dp = out + ((size_t)y * hw + x) * 4;

			if (hp[3] == 0 || sp[3] == 0) {
				dp[0] = dp[1] = dp[2] = dp[3] = 0;
				continue;
			}

			/* Preserve HD luminance micro-detail while inheriting SYSTEMCACHE lighting/recolor */
			int h_lum = (hp[0] * 3 + hp[1] * 6 + hp[2] * 1) / 10;
			int s_lum = (sp[0] * 3 + sp[1] * 6 + sp[2] * 1) / 10;

			/* Check if hue shifted significantly (e.g. c1/c2/c3 armor dye or freeze) */
			int hd_r = hp[0], hd_g = hp[1], hd_b = hp[2];
			int sc_r = sp[0], sc_g = sp[1], sc_b = sp[2];

			if (h_lum < 8) {
				dp[0] = (uint8_t)sc_r;
				dp[1] = (uint8_t)sc_g;
				dp[2] = (uint8_t)sc_b;
			} else {
				/* Apply lighting brightness ratio + gentle detail transfer */
				int dr = (sc_r * 256) / (h_lum + 1);
				int dg = (sc_g * 256) / (h_lum + 1);
				int db = (sc_b * 256) / (h_lum + 1);
				/* Blend: 65% HD chroma scaled by lighting ratio + 35% direct SYSTEMCACHE dye */
				int bright = (s_lum * 256) / (h_lum + 1);
				if (bright > 320) bright = 320;
				int lit_r = (hd_r * bright) >> 8;
				int lit_g = (hd_g * bright) >> 8;
				int lit_b = (hd_b * bright) >> 8;
				(void)dr; (void)dg; (void)db;

				/* Detect strong color shift (recolor/freeze/tint) vs pure lighting */
				int diff = abs(lit_r - sc_r) + abs(lit_g - sc_g) + abs(lit_b - sc_b);
				if (diff > 60) {
					/* Dye/freeze/tint active: tint HD luminance with SYSTEMCACHE color */
					int r = (sc_r * (h_lum + 64)) / (s_lum + 64);
					int g = (sc_g * (h_lum + 64)) / (s_lum + 64);
					int b = (sc_b * (h_lum + 64)) / (s_lum + 64);
					dp[0] = (uint8_t)min(255, max(0, r));
					dp[1] = (uint8_t)min(255, max(0, g));
					dp[2] = (uint8_t)min(255, max(0, b));
				} else {
					dp[0] = (uint8_t)min(255, max(0, lit_r));
					dp[1] = (uint8_t)min(255, max(0, lit_g));
					dp[2] = (uint8_t)min(255, max(0, lit_b));
				}
			}
			dp[3] = (uint8_t)(((int)hp[3] * (int)sp[3] + 127) / 255);
		}
	}
	return out;
}

static SDL_Texture *build_sprite_texture(
	int sprite_id,
	int w, int h,
	const unsigned short *rgb565,
	unsigned short colorkey565,
	const void *apix_ptr, int acnt,
	int grid, int freeze,
	int xoff, int yoff,
	const unsigned short *scr2rgb_lut,
	unsigned short **rgbfx_freeze_lut,
	int *out_tw, int *out_th
)
{
	uint8_t *base_rgba;
	uint8_t *final_rgba = NULL;
	int fw = w, fh = h;
	int x, y, i;
	SDL_Texture *tex;
	const HD_APIX *apix = (const HD_APIX *)apix_ptr;

	(void)scr2rgb_lut;
	if (!g_ren || w <= 0 || h <= 0 || !rgb565) return NULL;

	base_rgba = (uint8_t *)calloc((size_t)w * h * 4, 1);
	if (!base_rgba) return NULL;

	/* 1. Unpack opaque RGB565 pixels */
	for (y = 0; y < h; y++) {
		for (x = 0; x < w; x++) {
			unsigned short c = rgb565[y * w + x];
			if (c != colorkey565) {
				uint8_t *p = base_rgba + ((size_t)y * w + x) * 4;
				rgb565_to_rgb8(c, &p[0], &p[1], &p[2]);
				p[3] = 255;
			}
		}
	}

	/* 2. Merge semi-transparent APIX pixels directly into alpha channel */
	if (apix && acnt > 0) {
		for (i = 0; i < acnt; i++) {
			int ax = apix[i].x;
			int ay = apix[i].y;
			unsigned short irgb;
			uint8_t *p;
			if (ax < 0 || ay < 0 || ax >= w || ay >= h) continue;
			if (grid == DDFX_LEFTGRID && ((xoff + ax + yoff + ay) & 1)) continue;
			if (grid == DDFX_RIGHTGRID && ((xoff + ax + yoff + ay + 1) & 1)) continue;
			irgb = apix[i].rgb;
			if (freeze > 0 && freeze < DDFX_MAX_FREEZE && rgbfx_freeze_lut && rgbfx_freeze_lut[freeze]) {
				irgb = rgbfx_freeze_lut[freeze][irgb];
			}
			p = base_rgba + ((size_t)ay * w + ax) * 4;
			irgb_to_rgb8(irgb, &p[0], &p[1], &p[2]);
			p[3] = (uint8_t)((apix[i].a << 3) | (apix[i].a >> 2));
		}
	}

	/* 3. HD Path: check ../gfx_hd/ PNG override first, else run built-in 2x edge-aware upscaler */
	if (hd_sprites_enabled) {
		const struct hd_png_entry *hd = lookup_hd_png(sprite_id);
		if (hd && hd->rgba && hd->w > 0 && hd->h > 0) {
			final_rgba = apply_fx_to_hd_png(hd, base_rgba, w, h);
			if (final_rgba) {
				fw = hd->w;
				fh = hd->h;
			}
		}
		if (!final_rgba && w <= 512 && h <= 512) {
			final_rgba = upscale_2x_rgba(base_rgba, w, h);
			if (final_rgba) {
				fw = w * 2;
				fh = h * 2;
			}
		}
	}

	if (!final_rgba) {
		final_rgba = base_rgba;
		base_rgba = NULL;
	} else {
		free(base_rgba);
	}

	SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, hd_sprites_enabled ? "1" : "0");
	tex = SDL_CreateTexture(g_ren, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, fw, fh);
	if (tex) {
		SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
		SDL_UpdateTexture(tex, NULL, final_rgba, fw * 4);
	}
	free(final_rgba);

	if (out_tw) *out_tw = fw;
	if (out_th) *out_th = fh;
	return tex;
}

void hd_draw_sprite(
	int sidx,
	int sprite_id,
	int w, int h,
	const unsigned short *rgb565,
	unsigned short colorkey565,
	const void *apix_ptr, int acnt,
	int grid, int freeze,
	int xoff, int yoff,
	int scrx, int scry,
	int x_offset, int y_offset,
	int clipsx, int clipsy, int clipex, int clipey,
	const unsigned short *scr2rgb_lut,
	unsigned short **rgbfx_freeze_lut
)
{
	SDL_FRect dst_f;

	if (!g_ren || !g_sc_tex || sidx < 0 || sidx >= g_max_sc) return;
	if (w <= 0 || h <= 0) return;

	hd_begin_frame_if_needed();

	if (!g_sc_tex[sidx].tex || g_sc_tex[sidx].built_mode != hd_sprites_enabled) {
		if (g_sc_tex[sidx].tex) {
			SDL_DestroyTexture(g_sc_tex[sidx].tex);
			g_sc_tex[sidx].tex = NULL;
		}
		g_sc_tex[sidx].tex = build_sprite_texture(
			sprite_id, w, h, rgb565, colorkey565,
			apix_ptr, acnt, grid, freeze, xoff, yoff,
			scr2rgb_lut, rgbfx_freeze_lut,
			&g_sc_tex[sidx].tex_w, &g_sc_tex[sidx].tex_h
		);
		g_sc_tex[sidx].built_mode = hd_sprites_enabled;
	}

	if (!g_sc_tex[sidx].tex) return;

	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);

	dst_f.x = map_x((float)(scrx + x_offset));
	dst_f.y = map_y((float)(scry + y_offset));
	dst_f.w = scale_x((float)w);
	dst_f.h = scale_y((float)h);

	SDL_RenderCopyF(g_ren, g_sc_tex[sidx].tex, NULL, &dst_f);
}

/* ============================================================================
 * 4. 32-Bit GPU Primitives
 * ============================================================================ */

void hd_fill_rect(int sx, int sy, int ex, int ey, unsigned short color565,
                  int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	SDL_FRect rc;
	uint8_t r, g, b;
	if (!g_ren) return;
	if (sx < clipsx) sx = clipsx;
	if (sy < clipsy) sy = clipsy;
	if (ex > clipex) ex = clipex;
	if (ey > clipey) ey = clipey;
	if (sx >= ex || sy >= ey) return;

	hd_begin_frame_if_needed();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	rgb565_to_rgb8(color565, &r, &g, &b);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_NONE);
	SDL_SetRenderDrawColor(g_ren, r, g, b, 255);
	rc.x = map_x((float)(sx + x_offset));
	rc.y = map_y((float)(sy + y_offset));
	rc.w = scale_x((float)(ex - sx));
	rc.h = scale_y((float)(ey - sy));
	SDL_RenderFillRectF(g_ren, &rc);
}

void hd_darken_rect(int sx, int sy, int ex, int ey,
                    int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	SDL_FRect rc;
	if (!g_ren) return;
	if (sx < clipsx) sx = clipsx;
	if (sy < clipsy) sy = clipsy;
	if (ex > clipex) ex = clipex;
	if (ey > clipey) ey = clipey;
	if (sx >= ex || sy >= ey) return;

	hd_begin_frame_if_needed();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_BLEND);
	SDL_SetRenderDrawColor(g_ren, 0, 0, 0, 128);
	rc.x = map_x((float)(sx + x_offset));
	rc.y = map_y((float)(sy + y_offset));
	rc.w = scale_x((float)(ex - sx));
	rc.h = scale_y((float)(ey - sy));
	SDL_RenderFillRectF(g_ren, &rc);
}

void hd_shaded_rect(int sx, int sy, int ex, int ey,
                    int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	SDL_FRect rc;
	if (!g_ren) return;
	if (sx < clipsx) sx = clipsx;
	if (sy < clipsy) sy = clipsy;
	if (ex > clipex) ex = clipex;
	if (ey > clipey) ey = clipey;
	if (sx >= ex || sy >= ey) return;

	hd_begin_frame_if_needed();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_ADD);
	SDL_SetRenderDrawColor(g_ren, 128, 128, 0, 255);
	rc.x = map_x((float)(sx + x_offset));
	rc.y = map_y((float)(sy + y_offset));
	rc.w = scale_x((float)(ex - sx));
	rc.h = scale_y((float)(ey - sy));
	SDL_RenderFillRectF(g_ren, &rc);
}

void hd_draw_line(int fx, int fy, int tx, int ty, unsigned short color565,
                  int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	uint8_t r, g, b;
	if (!g_ren) return;
	hd_begin_frame_if_needed();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	rgb565_to_rgb8(color565, &r, &g, &b);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_NONE);
	SDL_SetRenderDrawColor(g_ren, r, g, b, 255);
	SDL_RenderDrawLineF(g_ren,
		map_x((float)(fx + x_offset)), map_y((float)(fy + y_offset)),
		map_x((float)(tx + x_offset)), map_y((float)(ty + y_offset)));
}

void hd_draw_pixel(int x, int y, unsigned short color565,
                   int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	SDL_FRect rc;
	uint8_t r, g, b;
	if (!g_ren) return;
	if (x < clipsx || y < clipsy || x >= clipex || y >= clipey) return;
	hd_begin_frame_if_needed();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	rgb565_to_rgb8(color565, &r, &g, &b);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_NONE);
	SDL_SetRenderDrawColor(g_ren, r, g, b, 255);
	rc.x = map_x((float)(x + x_offset));
	rc.y = map_y((float)(y + y_offset));
	rc.w = fmaxf(1.0f, scale_x(1.0f));
	rc.h = fmaxf(1.0f, scale_y(1.0f));
	SDL_RenderFillRectF(g_ren, &rc);
}

/* ============================================================================
 * 5. Crisp Anti-Aliased Windows GDI TrueType Font Atlas + Classic Bitmap Atlas
 * ============================================================================ */

#define TTF_CELL_W 32
#define TTF_CELL_H 36
#define TTF_COLS   16
#define TTF_ROWS   8
#define TTF_ATLAS_W (TTF_CELL_W * TTF_COLS)
#define TTF_ATLAS_H (TTF_CELL_H * TTF_ROWS)

struct ttf_glyph_info
{
	int valid;
	int w, h;
	int off_x, off_y;
	int adv_x;
};

struct ttf_atlas
{
	SDL_Texture *tex;
	int raster_px;
	float logical_h;
	struct ttf_glyph_info glyph[128];
};

/* 0 = Normal (DD_LARGE / fonta), 1 = Small (DD_SMALL / fontb), 2 = Big (DD_BIG / fontc) */
static struct ttf_atlas g_ttf[3];

/* Classic bitmap font GPU atlases: [0..2] = normal/small/big, [3..5] = shaded, [6..8] = framed */
static SDL_Texture *g_bmp_atlas[9];
#define BMP_CELL 16

static void destroy_font_atlases(void)
{
	int i;
	for (i = 0; i < 3; i++) {
		if (g_ttf[i].tex) { SDL_DestroyTexture(g_ttf[i].tex); g_ttf[i].tex = NULL; }
	}
	for (i = 0; i < 9; i++) {
		if (g_bmp_atlas[i]) { SDL_DestroyTexture(g_bmp_atlas[i]); g_bmp_atlas[i] = NULL; }
	}
}

static void build_single_ttf_atlas(struct ttf_atlas *at, const wchar_t *face, int pixel_h, int weight, float logical_h)
{
	HDC hdc;
	HFONT hfont, oldfont;
	TEXTMETRICW tm;
	uint8_t *pixels;
	MAT2 mat;
	int c;

	memset(at, 0, sizeof(*at));
	at->raster_px = pixel_h;
	at->logical_h = logical_h;

	if (!g_ren) return;

	hdc = CreateCompatibleDC(NULL);
	hfont = CreateFontW(-pixel_h, 0, 0, 0, weight, FALSE, FALSE, FALSE,
	                    DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
	                    ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_SWISS, face);
	oldfont = (HFONT)SelectObject(hdc, hfont);
	GetTextMetricsW(hdc, &tm);

	pixels = (uint8_t *)calloc((size_t)TTF_ATLAS_W * TTF_ATLAS_H * 4, 1);
	memset(&mat, 0, sizeof(mat));
	mat.eM11.value = 1;
	mat.eM22.value = 1;

	for (c = 32; c < 127; c++) {
		GLYPHMETRICS gm;
		DWORD sz = GetGlyphOutlineW(hdc, (UINT)c, GGO_GRAY8_BITMAP, &gm, 0, NULL, &mat);
		int col = c % TTF_COLS;
		int row = c / TTF_COLS;
		int cell_x = col * TTF_CELL_W;
		int cell_y = row * TTF_CELL_H;

		at->glyph[c].adv_x = gm.gmCellIncX;
		if (sz == GDI_ERROR) continue;
		if (sz == 0) {
			at->glyph[c].valid = 1;
			continue;
		}

		{
			uint8_t *buf = (uint8_t *)malloc(sz);
			if (buf && GetGlyphOutlineW(hdc, (UINT)c, GGO_GRAY8_BITMAP, &gm, sz, buf, &mat) != GDI_ERROR) {
				int gw = (int)gm.gmBlackBoxX;
				int gh = (int)gm.gmBlackBoxY;
				int stride = (gw + 3) & ~3;
				int gx, gy;
				int base_y = tm.tmAscent - gm.gmptGlyphOrigin.y;
				int base_x = gm.gmptGlyphOrigin.x;
				if (base_x < 0) base_x = 0;
				if (base_y < 0) base_y = 0;

				at->glyph[c].valid = 1;
				at->glyph[c].w = min(gw, TTF_CELL_W - 2);
				at->glyph[c].h = min(gh, TTF_CELL_H - 2);
				at->glyph[c].off_x = base_x;
				at->glyph[c].off_y = base_y;

				for (gy = 0; gy < at->glyph[c].h; gy++) {
					for (gx = 0; gx < at->glyph[c].w; gx++) {
						int gray = buf[gy * stride + gx]; /* 0..64 */
						int alpha = (gray >= 64) ? 255 : (gray * 255) / 64;
						uint8_t *dst = pixels + (((size_t)(cell_y + gy) * TTF_ATLAS_W) + (cell_x + gx)) * 4;
						dst[0] = 255;
						dst[1] = 255;
						dst[2] = 255;
						dst[3] = (uint8_t)alpha;
					}
				}
			}
			free(buf);
		}
	}

	SelectObject(hdc, oldfont);
	DeleteObject(hfont);
	DeleteDC(hdc);

	SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "1");
	at->tex = SDL_CreateTexture(g_ren, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, TTF_ATLAS_W, TTF_ATLAS_H);
	if (at->tex) {
		SDL_SetTextureBlendMode(at->tex, SDL_BLENDMODE_BLEND);
		SDL_UpdateTexture(at->tex, NULL, pixels, TTF_ATLAS_W * 4);
	}
	free(pixels);
}

static SDL_Texture *build_bmp_font_atlas(DDFONT *font)
{
	int aw = BMP_CELL * 16;
	int ah = BMP_CELL * 8;
	uint8_t *pixels;
	SDL_Texture *tex;
	int c;

	if (!g_ren || !font) return NULL;
	pixels = (uint8_t *)calloc((size_t)aw * ah * 4, 1);
	if (!pixels) return NULL;

	for (c = 32; c < 127; c++) {
		unsigned char *rawrun = font[c].raw;
		int col = c % 16;
		int row = c / 16;
		int cx = col * BMP_CELL;
		int cy = row * BMP_CELL;
		int x = 0, y = 0;

		if (!rawrun) continue;
		while (*rawrun != 255) {
			if (*rawrun == 254) {
				y++;
				x = 0;
				rawrun++;
				if (y >= BMP_CELL) break;
				continue;
			}
			x += *rawrun++;
			if (x >= 0 && x < BMP_CELL && y >= 0 && y < BMP_CELL) {
				uint8_t *p = pixels + (((size_t)(cy + y) * aw) + (cx + x)) * 4;
				p[0] = p[1] = p[2] = p[3] = 255;
			}
		}
	}

	SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "0");
	tex = SDL_CreateTexture(g_ren, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, aw, ah);
	if (tex) {
		SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
		SDL_UpdateTexture(tex, NULL, pixels, aw * 4);
	}
	free(pixels);
	return tex;
}

static void ensure_font_atlases(void)
{
	if (!g_ren) return;
	if (!g_ttf[0].tex) {
		build_single_ttf_atlas(&g_ttf[0], L"Segoe UI", 24, FW_SEMIBOLD, 10.5f);
		build_single_ttf_atlas(&g_ttf[1], L"Segoe UI", 20, FW_SEMIBOLD, 8.8f);
		build_single_ttf_atlas(&g_ttf[2], L"Segoe UI", 28, FW_BOLD,     12.5f);
	}
	if (!g_bmp_atlas[0]) {
		g_bmp_atlas[0] = build_bmp_font_atlas(fonta);
		g_bmp_atlas[1] = build_bmp_font_atlas(fontb);
		g_bmp_atlas[2] = build_bmp_font_atlas(fontc);
		g_bmp_atlas[3] = build_bmp_font_atlas(fonta_shaded);
		g_bmp_atlas[4] = build_bmp_font_atlas(fontb_shaded);
		g_bmp_atlas[5] = build_bmp_font_atlas(fontc_shaded);
		g_bmp_atlas[6] = build_bmp_font_atlas(fonta_framed);
		g_bmp_atlas[7] = build_bmp_font_atlas(fontb_framed);
		g_bmp_atlas[8] = build_bmp_font_atlas(fontc_framed);
	}
}

static void draw_ttf_run_raw(int font_idx, float lx, float ly, uint8_t r, uint8_t g, uint8_t b, uint8_t a, const char *text)
{
	struct ttf_atlas *at = &g_ttf[font_idx];
	DDFONT *metric_font = (font_idx == 1) ? fontb : (font_idx == 2 ? fontc : fonta);
	float fscale;
	float cur_x = lx;
	const unsigned char *p = (const unsigned char *)text;

	if (!at->tex) return;
	fscale = at->logical_h / (float)at->raster_px;

	SDL_SetTextureColorMod(at->tex, r, g, b);
	SDL_SetTextureAlphaMod(at->tex, a);

	while (*p && *p != (unsigned char)DDT) {
		int c = *p++;
		int metric_adv = (c < 128 && metric_font) ? metric_font[c].dim : 6;
		if (c >= 32 && c < 127 && at->glyph[c].valid && at->glyph[c].w > 0 && at->glyph[c].h > 0) {
			SDL_Rect src;
			SDL_FRect dst;
			float gw = (float)at->glyph[c].w * fscale;
			float gh = (float)at->glyph[c].h * fscale;
			float ox = (float)at->glyph[c].off_x * fscale;
			float oy = (float)at->glyph[c].off_y * fscale - 1.5f;

			src.x = (c % TTF_COLS) * TTF_CELL_W;
			src.y = (c / TTF_COLS) * TTF_CELL_H;
			src.w = at->glyph[c].w;
			src.h = at->glyph[c].h;

			dst.x = map_x(cur_x + ox);
			dst.y = map_y(ly + oy);
			dst.w = scale_x(gw);
			dst.h = scale_y(gh);

			SDL_RenderCopyF(g_ren, at->tex, &src, &dst);
		}
		cur_x += (float)metric_adv;
	}
}

static void draw_bmp_run_raw(int atlas_idx, DDFONT *metric_font, int lx, int ly, uint8_t r, uint8_t g, uint8_t b, uint8_t a, const char *text)
{
	SDL_Texture *tex = g_bmp_atlas[atlas_idx];
	const unsigned char *p = (const unsigned char *)text;
	int cur_x = lx;

	if (!tex || !metric_font) return;
	SDL_SetTextureColorMod(tex, r, g, b);
	SDL_SetTextureAlphaMod(tex, a);

	while (*p && *p != (unsigned char)DDT) {
		int c = *p++;
		if (c >= 32 && c < 127) {
			SDL_Rect src;
			SDL_FRect dst;
			src.x = (c % 16) * BMP_CELL;
			src.y = (c / 16) * BMP_CELL;
			src.w = BMP_CELL;
			src.h = BMP_CELL;
			dst.x = map_x((float)cur_x);
			dst.y = map_y((float)ly);
			dst.w = scale_x((float)BMP_CELL);
			dst.h = scale_y((float)BMP_CELL);
			SDL_RenderCopyF(g_ren, tex, &src, &dst);
		}
		if (c < 128) cur_x += metric_font[c].dim;
	}
}

int hd_draw_text(int sx, int sy, unsigned short color565, int flags, const char *text,
                 int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	DDFONT *font;
	int font_idx = 0;
	int width = 0;
	const unsigned char *p;
	uint8_t r, g, b;

	if (!g_ren || !text) return sx;

	if (flags & DD_SMALL) { font = fontb; font_idx = 1; }
	else if (flags & DD_BIG) { font = fontc; font_idx = 2; }
	else { font = fonta; font_idx = 0; }

	for (p = (const unsigned char *)text; *p && *p != (unsigned char)DDT; p++) {
		if (*p < 128) width += font[*p].dim;
	}

	if (flags & DD_CENTER) sx -= width / 2;
	else if (flags & DD_RIGHT) sx -= width;

	if (sy >= clipey) return sx + width;

	hd_begin_frame_if_needed();
	ensure_font_atlases();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	rgb565_to_rgb8(color565, &r, &g, &b);

	if (hd_fonts_enabled && g_ttf[font_idx].tex) {
		float fx = (float)(sx + x_offset);
		float fy = (float)(sy + y_offset);
		if (flags & DD_FRAME) {
			draw_ttf_run_raw(font_idx, fx - 0.8f, fy,        0, 0, 0, 220, text);
			draw_ttf_run_raw(font_idx, fx + 0.8f, fy,        0, 0, 0, 220, text);
			draw_ttf_run_raw(font_idx, fx,        fy - 0.8f, 0, 0, 0, 220, text);
			draw_ttf_run_raw(font_idx, fx,        fy + 0.8f, 0, 0, 0, 220, text);
		} else if (flags & DD_SHADE) {
			draw_ttf_run_raw(font_idx, fx + 0.9f, fy + 0.9f, 0, 0, 0, 210, text);
		}
		draw_ttf_run_raw(font_idx, fx, fy, r, g, b, 255, text);
	} else {
		int lx = sx + x_offset;
		int ly = sy + y_offset;
		if (flags & DD_SHADE) {
			draw_bmp_run_raw(3 + font_idx, font, lx - 1, ly - 1, 0, 0, 0, 255, text);
		} else if (flags & DD_FRAME) {
			draw_bmp_run_raw(6 + font_idx, font, lx - 1, ly - 1, 0, 0, 0, 255, text);
		}
		draw_bmp_run_raw(font_idx, font, lx, ly, r, g, b, 255, text);
	}

	return sx + width;
}

int hd_draw_text_char(int sx, int sy, int c, unsigned short color565, int big_font,
                      int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey)
{
	char tmp[2];
	DDFONT *font = big_font ? fontc : fonta;
	int font_idx = big_font ? 2 : 0;
	uint8_t r, g, b;

	if (!g_ren || c < 0 || c > 127) return 0;

	hd_begin_frame_if_needed();
	ensure_font_atlases();
	apply_clip(clipsx, clipsy, clipex, clipey, x_offset, y_offset);
	rgb565_to_rgb8(color565, &r, &g, &b);

	tmp[0] = (char)c;
	tmp[1] = 0;

	if (hd_fonts_enabled && g_ttf[font_idx].tex) {
		float fx = (float)(sx + x_offset);
		float fy = (float)(sy + y_offset);
		draw_ttf_run_raw(font_idx, fx + 0.7f, fy + 0.7f, 0, 0, 0, 200, tmp);
		draw_ttf_run_raw(font_idx, fx, fy, r, g, b, 255, tmp);
	} else {
		draw_bmp_run_raw(font_idx, font, sx + x_offset, sy + y_offset, r, g, b, 255, tmp);
	}
	return font[c].dim;
}

/* ============================================================================
 * 6. Floating Combat / XP / Gold Popups + Live FPS + Remaster Overlay (F12)
 * ============================================================================ */

#define MAX_POPUPS 24

struct hd_popup
{
	int active;
	char text[48];
	uint8_t r, g, b;
	float x, y;
	unsigned int start_ms;
	unsigned int dur_ms;
};

static struct hd_popup g_popups[MAX_POPUPS];
static float g_cur_fps = 0.0f;
static unsigned int g_fps_frames = 0;
static unsigned int g_fps_last_ms = 0;

void hd_spawn_popup(const char *text, unsigned char r, unsigned char g, unsigned char b, int scrx, int scry)
{
	int i, slot = 0;
	unsigned int oldest = 0xFFFFFFFFu;
	unsigned int now = GetTickCount();

	if (!text || !*text) return;
	for (i = 0; i < MAX_POPUPS; i++) {
		if (!g_popups[i].active) { slot = i; break; }
		if (g_popups[i].start_ms < oldest) { oldest = g_popups[i].start_ms; slot = i; }
	}
	g_popups[slot].active = 1;
	strncpy(g_popups[slot].text, text, sizeof(g_popups[slot].text) - 1);
	g_popups[slot].text[sizeof(g_popups[slot].text) - 1] = 0;
	g_popups[slot].r = r;
	g_popups[slot].g = g;
	g_popups[slot].b = b;
	g_popups[slot].x = (float)scrx + (float)((slot % 5) * 6 - 12);
	g_popups[slot].y = (float)scry;
	g_popups[slot].start_ms = now;
	g_popups[slot].dur_ms = 1400;
}

void hd_update_fps_sample(void)
{
	unsigned int now = GetTickCount();
	g_fps_frames++;
	if (!g_fps_last_ms) { g_fps_last_ms = now; return; }
	if (now - g_fps_last_ms >= 500) {
		g_cur_fps = (float)g_fps_frames * 1000.0f / (float)(now - g_fps_last_ms);
		g_fps_frames = 0;
		g_fps_last_ms = now;
	}
}

static void draw_ui_box(float lx, float ly, float lw, float lh, uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
	SDL_FRect rc;
	rc.x = map_x(lx);
	rc.y = map_y(ly);
	rc.w = scale_x(lw);
	rc.h = scale_y(lh);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_BLEND);
	SDL_SetRenderDrawColor(g_ren, r, g, b, a);
	SDL_RenderFillRectF(g_ren, &rc);
	SDL_SetRenderDrawColor(g_ren, 120, 140, 170, 180);
	SDL_RenderDrawRectF(g_ren, &rc);
}

static void draw_overlay_text(int font_idx, float lx, float ly, uint8_t r, uint8_t g, uint8_t b, uint8_t a, const char *text)
{
	if (hd_fonts_enabled && g_ttf[font_idx].tex) {
		draw_ttf_run_raw(font_idx, lx, ly, r, g, b, a, text);
	} else {
		DDFONT *mf = (font_idx == 1) ? fontb : (font_idx == 2 ? fontc : fonta);
		draw_bmp_run_raw(font_idx, mf, (int)lx, (int)ly, r, g, b, a, text);
	}
}

static void render_popups_and_overlay(void)
{
	unsigned int now = GetTickCount();
	int i;
	char buf[128];

	if (!g_ren) return;
	ensure_font_atlases();
	SDL_RenderSetClipRect(g_ren, &g_dst);

	/* 1. Floating XP / Gold / Damage Popups */
	for (i = 0; i < MAX_POPUPS; i++) {
		unsigned int elapsed;
		float t, py;
		uint8_t alpha;
		if (!g_popups[i].active) continue;
		elapsed = now - g_popups[i].start_ms;
		if (elapsed >= g_popups[i].dur_ms) {
			g_popups[i].active = 0;
			continue;
		}
		t = (float)elapsed / (float)g_popups[i].dur_ms;
		py = g_popups[i].y - t * 38.0f;
		alpha = (t < 0.7f) ? 255 : (uint8_t)(255.0f * (1.0f - (t - 0.7f) / 0.3f));

		draw_overlay_text(2, g_popups[i].x + 1.0f, py + 1.0f, 0, 0, 0, alpha, g_popups[i].text);
		draw_overlay_text(2, g_popups[i].x, py, g_popups[i].r, g_popups[i].g, g_popups[i].b, alpha, g_popups[i].text);
	}

	/* 2. Compact live FPS & HD telemetry pill (F7) */
	if (hd_show_fps) {
		snprintf(buf, sizeof(buf), "%.0f FPS | %s | %s | F12:Menu",
		         g_cur_fps,
		         hd_sprites_enabled ? "HD" : "Classic",
		         hd_widescreen ? "16:9" : "4:3");
		draw_ui_box((float)(g_log_w - 178), 4.0f, 174.0f, 15.0f, 12, 16, 24, 175);
		draw_overlay_text(1, (float)(g_log_w - 172), 6.5f, 190, 235, 255, 255, buf);
	}

	/* 3. Remaster Settings Overlay (F12) */
	if (hd_show_overlay) {
		float ox = (float)(g_log_w / 2 - 140);
		float oy = 68.0f;
		float y = oy + 24.0f;

		draw_ui_box(ox, oy, 280.0f, 148.0f, 10, 14, 22, 220);
		draw_overlay_text(2, ox + 12.0f, oy + 6.0f, 255, 215, 110, 255, "Astonia 3 HD Remaster (F12)");

		snprintf(buf, sizeof(buf), "[F6]  60-144 FPS Interp : %s", hd_interp_enabled ? "ON" : "OFF");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[F7]  FPS Telemetry     : %s", hd_show_fps ? "ON" : "OFF");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[F8]  Font Renderer     : %s", hd_fonts_enabled ? "TrueType" : "Classic");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[F9]  True Widescreen   : %s", hd_widescreen ? "ON (16:9)" : "OFF (4:3)");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[F10] HD Sprites / 2x   : %s", hd_sprites_enabled ? "ON" : "OFF (Classic)");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[F11] Fullscreen Toggle : Borderless");
		draw_overlay_text(0, ox + 12.0f, y, 220, 235, 250, 255, buf); y += 14.0f;

		snprintf(buf, sizeof(buf), "[Ctrl +/-] SFX:%d%%   [Ctrl [/]] Music:%d%%",
		         sound_get_sfx_volume(), sound_get_music_volume());
		draw_overlay_text(0, ox + 12.0f, y, 170, 230, 180, 255, buf); y += 16.0f;

		snprintf(buf, sizeof(buf), "gfx_hd/ overrides: %s", g_gfx_hd_exists ? "DETECTED" : "Built-in 2x Upscaler");
		draw_overlay_text(1, ox + 12.0f, y, 160, 185, 210, 255, buf);
	}
}

/* ============================================================================
 * 7. Frame & Lifecycle Management
 * ============================================================================ */

void hd_init(SDL_Renderer *ren, int max_sc)
{
	g_ren = ren;
	if (max_sc > 0 && (!g_sc_tex || max_sc != g_max_sc)) {
		int i;
		if (g_sc_tex) {
			hd_invalidate_all_sprites();
			free(g_sc_tex);
		}
		g_sc_tex = (struct hd_tex_slot *)calloc((size_t)max_sc, sizeof(struct hd_tex_slot));
		g_max_sc = max_sc;
		for (i = 0; i < max_sc; i++) g_sc_tex[i].built_mode = -1;
	}
	g_frame_started = 0;
}

void hd_on_renderer_reset(SDL_Renderer *ren)
{
	hd_invalidate_all_sprites();
	destroy_font_atlases();
	g_ren = ren;
	g_frame_started = 0;
}

void hd_shutdown(void)
{
	int i;
	hd_invalidate_all_sprites();
	free(g_sc_tex);
	g_sc_tex = NULL;
	g_max_sc = 0;
	destroy_font_atlases();
	for (i = 0; i < HD_PNG_CACHE_SIZE; i++) {
		if (g_png_cache[i].rgba) {
			free(g_png_cache[i].rgba);
			g_png_cache[i].rgba = NULL;
		}
		g_png_cache[i].status = 0;
	}
	g_ren = NULL;
}

void hd_set_viewport(SDL_Rect dst_rect, int log_w, int log_h)
{
	g_dst = dst_rect;
	g_log_w = log_w;
	g_log_h = log_h;
}

void hd_begin_frame_if_needed(void)
{
	if (!g_ren || g_frame_started) return;
	SDL_RenderSetClipRect(g_ren, NULL);
	SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_NONE);
	SDL_SetRenderDrawColor(g_ren, 0, 0, 0, 255);
	SDL_RenderClear(g_ren);
	g_frame_started = 1;
}

void hd_clear_frame(void)
{
	g_frame_started = 0;
	hd_begin_frame_if_needed();
}

void hd_present(void)
{
	if (!g_ren) return;
	hd_begin_frame_if_needed();
	hd_update_fps_sample();
	render_popups_and_overlay();
	SDL_RenderSetClipRect(g_ren, NULL);
	SDL_RenderPresent(g_ren);
	g_frame_started = 0;
}

#ifndef ASTONIA_HD_RENDER_H
#define ASTONIA_HD_RENDER_H

#include <SDL.h>

/* Global remaster runtime toggles (hot-toggleable in-game!) */
extern int hd_sprites_enabled;   /* F10: HD gfx_hd/ PNG overrides + real-time 2x edge-aware upscaler */
extern int hd_fonts_enabled;     /* F8:  Crisp TrueType GDI glyph atlas vs classic bitmap font */
extern int hd_widescreen;        /* F9:  True 16:9 widescreen viewport vs classic 4:3 */
extern int hd_interp_enabled;    /* F6:  Smooth 60-144 FPS sub-tick interpolation */
extern int hd_show_fps;          /* F7:  Live FPS & remaster telemetry corner pill */
extern int hd_show_overlay;      /* F12: In-game Remaster Settings overlay */
extern float hd_subtick_alpha;   /* 0.0..1.0 fractional progress between 24Hz server ticks */
extern int hd_widescreen_dx;     /* Extra horizontal logical pixels in widescreen mode (0 in 4:3) */

/* Lifecycle */
void hd_init(SDL_Renderer *ren, int max_sc);
void hd_shutdown(void);
void hd_on_renderer_reset(SDL_Renderer *ren);
void hd_invalidate_sc(int sidx);
void hd_invalidate_all_sprites(void);

/* Frame lifecycle */
void hd_set_viewport(SDL_Rect dst_rect, int log_w, int log_h);
void hd_begin_frame_if_needed(void);
void hd_present(void);
void hd_clear_frame(void);

/* Sprite blitting (32-bit RGBA8888 GPU textures + gfx_hd/ overrides + 2x upscaler) */
/* Must match struct apix in dd.c byte-for-byte */
typedef struct hd_apix_s {
	unsigned char x;
	unsigned char y;
	unsigned char a;
	unsigned short int rgb;
} HD_APIX;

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
);

/* 32-bit GPU primitives */
void hd_fill_rect(int sx, int sy, int ex, int ey, unsigned short color565,
                  int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_darken_rect(int sx, int sy, int ex, int ey,
                    int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_shaded_rect(int sx, int sy, int ex, int ey,
                    int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_draw_line(int fx, int fy, int tx, int ty, unsigned short color565,
                  int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_draw_pixel(int x, int y, unsigned short color565,
                   int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);

/* Crisp TrueType font rendering (Windows GDI ClearType atlas) + classic bitmap GPU fallback */
int hd_draw_text(int sx, int sy, unsigned short color565, int flags, const char *text,
                 int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
int hd_draw_text_char(int sx, int sy, int c, unsigned short color565, int big_font,
                      int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);

/* Floating combat/XP/gold popups */
void hd_spawn_popup(const char *text, unsigned char r, unsigned char g, unsigned char b, int scrx, int scry);
void hd_update_fps_sample(void);

#endif /* ASTONIA_HD_RENDER_H */

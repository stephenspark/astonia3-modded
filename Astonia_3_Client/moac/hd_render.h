#ifndef ASTONIA_HD_RENDER_H
#define ASTONIA_HD_RENDER_H

/* Global remaster runtime toggles (owned by Rust crate astonia_render, hot-toggleable in-game!) */
extern int hd_sprites_enabled;   /* F10: HD gfx_hd/ PNG overrides + real-time 2x edge-aware upscaler */
extern int hd_fonts_enabled;     /* F8:  Classic bitmap GPU font (default 0) vs TrueType GDI atlas (1) */
extern int hd_widescreen;        /* F9:  1=Dynamic Native (adapts to any window/monitor), 0=Classic 4:3 (800x600) */
extern int hd_interp_enabled;    /* F6:  Smooth 60-120 FPS sub-tick interpolation */
extern int hd_show_fps;          /* F7:  Live FPS, GPU backend & zoom telemetry corner pill */
extern int hd_show_overlay;      /* F12: In-game interactive Remaster & Shader Settings panel */
extern float hd_subtick_alpha;   /* 0.0..1.0 fractional progress between 24Hz server ticks */
extern int hd_widescreen_dx;     /* Extra horizontal logical pixels beyond 800 (0 in 4:3) */
extern int hd_widescreen_dy;     /* Extra vertical logical pixels beyond 600 (0 in fixed 600p) */
extern float hd_view_scale;      /* Dynamic Native scale (1.0=native pixels, up to 2.0=larger HUD) */
extern int hd_viewport_dirty;    /* Set to 1 by F12 when viewport mode or scale changes */
extern int hd_shader_mode;       /* F5:  2=Full (Bloom+CAS+Vig+Lights), 1=CAS Only, 0=Raw */
extern float hd_zoom;            /* World camera zoom (0.75..2.0, Ctrl+Wheel / Ctrl+0) */
extern int hd_underwater_flag;   /* 1 while drawing an underwater tile for caustic shader */
extern int hd_modern_hud;        /* Ctrl+H: 1=Native frosted-glass ARPG HUD, 0=Classic 800x600 slabs */
extern int hd_action_keys;       /* F12: 1=Bare E/I/K/Space action keys (Enter opens chat), 0=Classic chat */
extern int hd_highlight_all;     /* 1 while Alt is held to highlight all nearby loot/doors/NPCs/mobs */
extern int hd_drawer_mode;       /* Modern HUD drawer: 0=Closed, 1=Bag/Gear, 2=Skills */
extern int hd_chat_focused;      /* 1 when chat input is focused in Action Keys mode */

/* Lifecycle (attaches wgpu DX12/Vulkan directly to Win32 HWND — zero SDL2!) */
int  hd_init(void *hwnd, int width, int height, int max_sc);
void hd_shutdown(void);
void hd_resize(int width, int height);
int  hd_reload_shaders(void);
void hd_invalidate_sc(int sidx);
void hd_invalidate_all_sprites(void);

/* Frame, world-pass, dynamic lights, shadows, particles & interactive UI */
void hd_set_viewport(int x, int y, int w, int h, int log_w, int log_h);
void hd_begin_world_pass(int x_offset, int y_offset);
void hd_end_world_pass(void);
void hd_set_cam_subpixel(float fx, float fy);
void hd_set_cam_world_pos(float wx, float wy);
void hd_update_rt_grid(const unsigned char *rgba, int w, int h,
                       float map_ox, float map_oy, int origin_x, int origin_y);
void hd_set_environment(int indoor, int hour);
void hd_set_player_status(float hp_pct, float mana_pct, float shield_pct, int frozen);
void hd_set_sprite_highlight(int kind);
void hd_trigger_shake(float intensity);
void hd_add_distortion(float scrx, float scry, int x_offset, float radius, float strength, int kind);
void hd_draw_lightning(float fx, float fy, float tx, float ty,
                       int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_draw_magic_ring(float cx, float cy, float radius, float r, float g, float b, float alpha,
                        int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
int  hd_draw_unit_bar(float scrx, float scry, float hp_pct, float shield_pct, float mana_pct, float cast_pct,
                      int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
void hd_minimap_clear(void);
void hd_minimap_dot(int gx, int gy, int kind);
void hd_toggle_minimap(void);
void hd_toggle_photo_mode(void);
void hd_record_rpg_gain(int exp_delta, int gold_delta);
void hd_draw_world_label(float scrx, float scry, const char *text, int kind, int x_offset, int y_offset);
void hd_set_target_frame(int active, const char *name, int level, float hp_pct, float shield_pct, int kind, int locked);
void hd_update_hud_state(
	int hp, int max_hp,
	int mana, int max_mana,
	int shield, int max_shield,
	int endurance, int max_endurance,
	int rage, int level, float exp_pct,
	const char *rank_name, int gold, int mirror,
	const char *clock_text, int pspeed,
	float bless_pct, int bless_sec,
	float freeze_pct, int freeze_sec,
	float potion_pct, int potion_sec,
	int con_cnt, const char *con_name,
	const char *cmdline,
	int fk0, int fk1, int fk2, int fk3
);
void hd_hud_chat_clear(void);
void hd_hud_chat_line(const char *line, unsigned char r, unsigned char g, unsigned char b);
int  hd_hud_poll_action(void);
void hd_draw_frosted_panel(int sx, int sy, int ex, int ey, const char *title, int x_offset, int y_offset);
void hd_add_light(float scrx, float scry, int x_offset, float radius,
                  float r, float g, float b, float intensity, float flicker);
void hd_spawn_particles(float scrx, float scry, int x_offset,
                        float r, float g, float b, int count);
void hd_draw_shadow(float scrx, float scry, float rx, float ry, float alpha,
                    int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
int  hd_mouse_event(int lx, int ly, int event); /* 0=move, 1=lbtn_down, 2=lbtn_up */
int  hd_overlay_captures_mouse(int lx, int ly);
void hd_adjust_zoom(float delta);
void hd_reset_zoom(void);
void hd_unproject_world(int mx, int my, int *out_x, int *out_y);
void hd_begin_frame_if_needed(void);
void hd_present(void);
void hd_clear_frame(void);

/* Sprite blitting (32-bit RGBA8888 GPU textures + gfx_hd/ overrides + 2x upscaler) */
/* Must match struct apix in dd.c byte-for-byte (6 bytes) */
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

/* GPU font rendering (classic bitmap atlas default + optional TrueType GDI atlas) */
int hd_draw_text(int sx, int sy, unsigned short color565, int flags, const char *text,
                 int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);
int hd_draw_text_char(int sx, int sy, int c, unsigned short color565, int big_font,
                      int x_offset, int y_offset, int clipsx, int clipsy, int clipex, int clipey);

/* Floating combat/XP/gold popups */
void hd_spawn_popup(const char *text, unsigned char r, unsigned char g, unsigned char b, int scrx, int scry);
void hd_update_fps_sample(void);

/* Built-in Rust wgpu GPU Login & Launcher Screen (replaces 2001 Win32 DialogBox) */
int  hd_launcher_load_prefs(char *out_user, int user_cap, char *out_pass, int pass_cap,
                            char *out_server, int srv_cap, int *out_windowed, int *out_widescreen,
                            int *out_sound, int *out_save_pwd);
void hd_login_open(const char *user, const char *pass, const char *server,
                   int save_pwd, int windowed, int widescreen, int enable_sound);
int  hd_login_active(void);
int  hd_login_result(void);
void hd_login_poll_actions(int *out_toggle_fs, int *out_toggle_wide);
void hd_login_sync_display(int windowed, int widescreen);
void hd_login_mouse(int lx, int ly, int event);
void hd_login_key(unsigned int vk, int shift, int ctrl);
void hd_login_char(unsigned int ch);
void hd_login_render_frame(void);
void hd_login_get_result(char *out_user, int user_cap, char *out_pass, int pass_cap,
                         char *out_host, int host_cap, int *out_port, int *out_save_pwd,
                         int *out_windowed, int *out_widescreen, int *out_sound);

#endif /* ASTONIA_HD_RENDER_H */

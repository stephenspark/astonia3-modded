void play_pak_sound(int nr,int vol,int p);
void sound_mood(void);
void sound_display(void);
void sound_gc(void);
void make_sound_pak(void);
int init_sound(HWND hwnd);
void sound_exit(void);

/* Remaster audio controls: HD SFX overrides (../sfx_hd/%03d.wav) & per-area ambient music (../music/) */
void sound_set_area_music(int area_id);
void sound_adjust_sfx_volume(int delta_pct);
void sound_adjust_music_volume(int delta_pct);
int sound_get_sfx_volume(void);
int sound_get_music_volume(void);

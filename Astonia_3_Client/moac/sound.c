#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#include <math.h>
#include <windows.h>
#include <SDL.h>

#include "main.h"
#include "dd.h"
#include "sound.h"

extern int enable_sound;
int silly_sound = 0;

struct snd_pak
{
	unsigned int start;
	unsigned int size;
	unsigned int freq;
};

#define MAX_CACHED_SOUNDS 256
#define MAX_VOICES        32
#define MIX_FREQ          44100

struct cached_sound
{
	int loaded;
	int failed;
	unsigned int freq;
	unsigned int len;       /* sample count (8-bit unsigned mono -> int16 mono) */
	short *samples;
};

struct active_voice
{
	int active;
	int nr;
	const short *samples;
	unsigned int len;
	double pos;
	double step;
	float gain_l;
	float gain_r;
};

static SDL_AudioDeviceID audio_dev = 0;
static int mix_freq = MIX_FREQ;
static struct cached_sound sound_cache[MAX_CACHED_SOUNDS];
static struct active_voice voices[MAX_VOICES];

static void SDLCALL sdl_audio_callback(void *userdata, Uint8 *stream, int len)
{
	int frames = len / (int)(2 * sizeof(short));
	short *out = (short *)stream;
	int i, v;

	(void)userdata;
	memset(stream, 0, (size_t)len);

	for (i = 0; i < frames; i++) {
		float mix_l = 0.0f;
		float mix_r = 0.0f;

		for (v = 0; v < MAX_VOICES; v++) {
			struct active_voice *vc = &voices[v];
			unsigned int idx;
			float frac, s0, s1, s;

			if (!vc->active) continue;

			idx = (unsigned int)vc->pos;
			if (idx >= vc->len) {
				vc->active = 0;
				continue;
			}

			frac = (float)(vc->pos - (double)idx);
			s0 = (float)vc->samples[idx];
			s1 = (idx + 1 < vc->len) ? (float)vc->samples[idx + 1] : 0.0f;
			s = s0 + (s1 - s0) * frac;

			mix_l += s * vc->gain_l;
			mix_r += s * vc->gain_r;

			vc->pos += vc->step;
			if ((unsigned int)vc->pos >= vc->len) {
				vc->active = 0;
			}
		}

		if (mix_l > 32767.0f) mix_l = 32767.0f;
		else if (mix_l < -32768.0f) mix_l = -32768.0f;
		if (mix_r > 32767.0f) mix_r = 32767.0f;
		else if (mix_r < -32768.0f) mix_r = -32768.0f;

		out[i * 2 + 0] = (short)mix_l;
		out[i * 2 + 1] = (short)mix_r;
	}
}

int init_sound(HWND hwnd)
{
	SDL_AudioSpec want, have;

	(void)hwnd;
	if (!enable_sound) return -1;

	if ((SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO) == 0) {
		if (SDL_InitSubSystem(SDL_INIT_AUDIO) < 0) {
			fail("SDL_InitSubSystem(AUDIO): %s", SDL_GetError());
			enable_sound = 0;
			return -1;
		}
	}

	memset(&want, 0, sizeof(want));
	want.freq = MIX_FREQ;
	want.format = AUDIO_S16SYS;
	want.channels = 2;
	want.samples = 1024;
	want.callback = sdl_audio_callback;

	audio_dev = SDL_OpenAudioDevice(NULL, 0, &want, &have, 0);
	if (!audio_dev) {
		fail("SDL_OpenAudioDevice: %s", SDL_GetError());
		enable_sound = 0;
		return -1;
	}

	mix_freq = have.freq > 0 ? have.freq : MIX_FREQ;
	memset(voices, 0, sizeof(voices));
	SDL_PauseAudioDevice(audio_dev, 0);

	note("SDL2 audio initialized: %d Hz, %d ch, %d samples", have.freq, have.channels, have.samples);
	return 0;
}

void sound_exit(void)
{
	int i;

	if (audio_dev) {
		SDL_CloseAudioDevice(audio_dev);
		audio_dev = 0;
	}
	for (i = 0; i < MAX_CACHED_SOUNDS; i++) {
		if (sound_cache[i].samples) {
			xfree(sound_cache[i].samples);
			sound_cache[i].samples = NULL;
		}
		sound_cache[i].loaded = 0;
		sound_cache[i].failed = 0;
	}
	if (SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO) {
		SDL_QuitSubSystem(SDL_INIT_AUDIO);
	}
}

static struct cached_sound *load_pak_sound(int nr)
{
	struct cached_sound *cs;
	struct snd_pak sp;
	unsigned char *raw;
	int handle;
	unsigned int i;

	if (nr < 0 || nr >= MAX_CACHED_SOUNDS) return NULL;
	cs = &sound_cache[nr];
	if (cs->loaded) return cs;
	if (cs->failed) return NULL;

	handle = open("sound.pak", O_RDONLY | O_BINARY);
	if (handle == -1) {
		cs->failed = 1;
		return NULL;
	}

	if (lseek(handle, (long)(nr * sizeof(sp)), SEEK_SET) == -1 ||
	    read(handle, &sp, sizeof(sp)) != (int)sizeof(sp) ||
	    sp.size == 0 || sp.size > 4 * 1024 * 1024 || sp.freq == 0) {
		close(handle);
		cs->failed = 1;
		return NULL;
	}

	raw = (unsigned char *)xmalloc((int)sp.size, MEM_TEMP);
	if (!raw) {
		close(handle);
		cs->failed = 1;
		return NULL;
	}

	if (lseek(handle, (long)sp.start, SEEK_SET) == -1 ||
	    read(handle, raw, sp.size) != (int)sp.size) {
		xfree(raw);
		close(handle);
		cs->failed = 1;
		return NULL;
	}
	close(handle);

	cs->samples = (short *)xmalloc((int)(sp.size * sizeof(short)), MEM_GLOB);
	if (!cs->samples) {
		xfree(raw);
		cs->failed = 1;
		return NULL;
	}

	for (i = 0; i < sp.size; i++) {
		cs->samples[i] = (short)(((int)raw[i] - 128) << 8);
	}
	xfree(raw);

	cs->freq = sp.freq;
	cs->len = sp.size;
	cs->loaded = 1;
	return cs;
}

void play_pak_sound(int nr, int vol, int p)
{
	struct cached_sound *cs;
	float base_gain, gain_l, gain_r;
	int v, slot = -1;

	if (!enable_sound || !audio_dev) return;

	if (vol > 0) vol = 0;
	if (vol < -9999) vol = -9999;
	if (p > 9999) p = 9999;
	if (p < -9999) p = -9999;

	cs = load_pak_sound(nr);
	if (!cs) return;

	/* Convert DirectSound millibel volume [-9999..0] and pan [-9999..+9999] to linear gains */
	base_gain = (vol <= -9999) ? 0.0f : powf(10.0f, (float)vol / 2000.0f);
	gain_l = base_gain;
	gain_r = base_gain;
	if (p < 0) {
		gain_r *= powf(10.0f, (float)p / 2000.0f);
	} else if (p > 0) {
		gain_l *= powf(10.0f, (float)(-p) / 2000.0f);
	}

	SDL_LockAudioDevice(audio_dev);
	for (v = 0; v < MAX_VOICES; v++) {
		if (!voices[v].active) {
			slot = v;
			break;
		}
	}
	if (slot != -1) {
		voices[slot].nr = nr;
		voices[slot].samples = cs->samples;
		voices[slot].len = cs->len;
		voices[slot].pos = 0.0;
		voices[slot].step = (double)cs->freq / (double)mix_freq;
		voices[slot].gain_l = gain_l;
		voices[slot].gain_r = gain_r;
		voices[slot].active = 1;
	}
	SDL_UnlockAudioDevice(audio_dev);
}

void sound_gc(void)
{
	/* Voices are recycled automatically in the SDL2 audio callback. */
}

void sound_display(void)
{
	int v, y = 70;

	if (!enable_sound || !audio_dev) return;

	SDL_LockAudioDevice(audio_dev);
	for (v = 0; v < MAX_VOICES; v++) {
		if (voices[v].active) {
			dd_drawtext_fmt(5, y, 0x7fff, DD_SMALL | DD_FRAME, "snd: %3d", voices[v].nr);
			y += 10;
		}
	}
	SDL_UnlockAudioDevice(audio_dev);
}

#ifdef DEVELOPER
static char *sfx_name[] = {
	"..\\sfx\\null.wav",
	"..\\sfx\\sdemonawaken.wav",
	"..\\sfx\\door.wav",
	"..\\sfx\\door2.wav",
	"..\\sfx\\man_dead.wav",
	"..\\sfx\\thunderrumble3.wav",
	"..\\sfx\\explosion.wav",
	"..\\sfx\\hit_body2.wav",
	"..\\sfx\\miss.wav",
	"..\\sfx\\man_hurt.wav",
	"..\\sfx\\pigeon.wav",
	"..\\sfx\\crow.wav",
	"..\\sfx\\crow2.wav",
	"..\\sfx\\laughingman6.wav",
	"..\\sfx\\drip1.wav",
	"..\\sfx\\drip2.wav",
	"..\\sfx\\drip3.wav",
	"..\\sfx\\howl1.wav",
	"..\\sfx\\howl2.wav",
	"..\\sfx\\bird1.wav",
	"..\\sfx\\bird2.wav",
	"..\\sfx\\bird3.wav",
	"..\\sfx\\catmeow2.wav",
	"..\\sfx\\cricket.wav",
	"..\\sfx\\specht.wav",
	"..\\sfx\\haeher.wav",
	"..\\sfx\\owl1.wav",
	"..\\sfx\\owl2.wav",
	"..\\sfx\\owl3.wav",
	"..\\sfx\\magic.wav",
	"..\\sfx\\flash.wav",
	"..\\sfx\\scarynote.wav",
	"..\\sfx\\woman_hurt.wav",
	"..\\sfx\\woman_dead.wav",
	"..\\sfx\\parry1.wav",
	"..\\sfx\\parry2.wav",
	"..\\sfx\\dungeon_breath1.wav",
	"..\\sfx\\dungeon_breath2.wav",
	"..\\sfx\\pents_mood1.wav",
	"..\\sfx\\pents_mood2.wav",
	"..\\sfx\\pents_mood3.wav",
	"..\\sfx\\ancient_activate.wav",
	"..\\sfx\\pent_activate.wav",
	"..\\sfx\\ancient_runout.wav",
	"..\\sfx\\bubble1.wav",
	"..\\sfx\\bubble2.wav",
	"..\\sfx\\bubble3.wav",
	"..\\sfx\\whale1.wav",
	"..\\sfx\\whale2.wav",
	"..\\sfx\\whale3.wav",
	NULL
};

#define SHDRSIZE 46

static void analyze_hdr(unsigned char *ptr, int *pfreq, int *plen)
{
	if (plen) *plen = *(unsigned int *)(ptr + 42);
	if (pfreq) *pfreq = *(unsigned int *)(ptr + 24);
}

void make_sound_pak(void)
{
	struct snd_pak *sp = NULL;
	unsigned char *data = NULL;
	unsigned char hdr[256];
	int maxsp = 0, handle, size = 0, n, freq, len;

	while (sfx_name[maxsp]) {
		sp = xrealloc(sp, sizeof(struct snd_pak) * (maxsp + 1), MEM_TEMP);
		handle = open(sfx_name[maxsp], O_RDONLY | O_BINARY);
		if (handle == -1) {
			fail("file %s not found", sfx_name[maxsp]);
			exit(1);
		}
		read(handle, hdr, SHDRSIZE);
		analyze_hdr(hdr, &freq, &len);
		if (len < 0 || len > 1024 * 1024) {
			fail("wav format unrecognized: len=%d", len);
			exit(1);
		}
		lseek(handle, SHDRSIZE, SEEK_SET);

		data = xrealloc(data, size + len, MEM_TEMP);
		read(handle, data + size, len);
		close(handle);
		sp[maxsp].start = size;
		sp[maxsp].size = len;
		sp[maxsp].freq = freq;
		size += len;
		maxsp++;
	}

	for (n = 0; n < maxsp; n++) {
		sp[n].start += sizeof(struct snd_pak) * maxsp;
		note("sp[%d].start=%d, sp[%d].size=%d, sp[%d].freq=%d", n, sp[n].start, n, sp[n].size, n, sp[n].freq);
	}

	handle = open("sound.pak", O_WRONLY | O_BINARY | O_TRUNC | O_CREAT, 0666);
	write(handle, sp, sizeof(struct snd_pak) * maxsp);
	write(handle, data, size);
	close(handle);

	note("%d sounds, %d bytes header, %dK content, %dK total",
	     maxsp, (int)(sizeof(struct snd_pak) * maxsp), size >> 10, (int)((size + sizeof(struct snd_pak) * maxsp) >> 10));
}
#endif

#define MOODNEXT (1000 / 4)

void sound_mood(void)
{
	static int next = 0, step = 0;
	int diff;

	if (!step) next = GetTickCount();
	diff = GetTickCount() - next;
	if (diff < 0) return;
	if (diff > 40) next = GetTickCount();

	next += MOODNEXT;
	step++;
}

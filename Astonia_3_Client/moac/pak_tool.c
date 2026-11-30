/*
 * pak_tool — Astonia 3 .pak & sound.pak extractor + 2x HD upscaler
 *
 * Usage:
 *   pak_tool extract <gfx_dir> <out_dir>       Extract all .pak sprites as 32-bit RGBA PNGs
 *   pak_tool upscale2x <gfx_dir> <out_hd_dir>  Extract & 2x edge-aware upscale all sprites into gfx_hd/
 *   pak_tool extract-sfx <sound.pak> <out_dir> Extract all sounds from sound.pak as PCM .wav files
 *   pak_tool info <gfx_dir>                    Print sprite & pak statistics
 */

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include <direct.h>
#include <zlib.h>
#include <png.h>

#define DATATYPE_GFX_1 1
#define DATATYPE_GFX_2 2
#define DATATYPE_GFX_3 3

#define IGET_R(c) ((((unsigned short)(c)) >> 10) & 0x1F)
#define IGET_G(c) ((((unsigned short)(c)) >> 5) & 0x1F)
#define IGET_B(c) ((((unsigned short)(c)) >> 0) & 0x1F)

static inline uint8_t expand5(int v) { return (uint8_t)((v << 3) | (v >> 2)); }

struct pakdat
{
	uint32_t offset;
	uint32_t totsize;
	int32_t dat_id;
	int32_t dat_type;
};

struct rgba_img
{
	int w, h;
	int xoff, yoff;
	uint8_t *rgba; /* 4 bytes/pixel: R, G, B, A */
};

static void ensure_dir(const char *path)
{
	char tmp[1024];
	char *p;
	strncpy(tmp, path, sizeof(tmp) - 1);
	tmp[sizeof(tmp) - 1] = 0;
	for (p = tmp + 1; *p; p++) {
		if (*p == '/' || *p == '\\') {
			char saved = *p;
			*p = 0;
			_mkdir(tmp);
			*p = saved;
		}
	}
	_mkdir(tmp);
}

static int write_rgba_png(const char *filename, const uint8_t *rgba, int w, int h)
{
	FILE *fp = fopen(filename, "wb");
	png_structp png_ptr;
	png_infop info_ptr;
	png_bytep *rows;
	int y;

	if (!fp) return -1;
	png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
	if (!png_ptr) { fclose(fp); return -1; }
	info_ptr = png_create_info_struct(png_ptr);
	if (!info_ptr) { png_destroy_write_struct(&png_ptr, NULL); fclose(fp); return -1; }
	if (setjmp(png_jmpbuf(png_ptr))) {
		png_destroy_write_struct(&png_ptr, &info_ptr);
		fclose(fp);
		return -1;
	}

	png_init_io(png_ptr, fp);
	png_set_compression_level(png_ptr, 4);
	png_set_IHDR(png_ptr, info_ptr, (png_uint_32)w, (png_uint_32)h, 8,
	             PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
	             PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);
	png_write_info(png_ptr, info_ptr);

	rows = (png_bytep *)malloc((size_t)h * sizeof(png_bytep));
	for (y = 0; y < h; y++) rows[y] = (png_bytep)(rgba + (size_t)y * w * 4);
	png_write_image(png_ptr, rows);
	png_write_end(png_ptr, NULL);

	free(rows);
	png_destroy_write_struct(&png_ptr, &info_ptr);
	fclose(fp);
	return 0;
}

static int decode_sprite_rgba(struct rgba_img *out, int dat_type, const uint8_t *src, uint32_t srcsize,
                              int pal_cnt, const uint16_t *pal)
{
	const uint8_t *end = src + srcsize;
	int x, y, n = out->w * out->h;
	uint8_t *dst = (uint8_t *)calloc((size_t)n * 4, 1);
	if (!dst) return -1;

	if (dat_type == DATATYPE_GFX_1) {
		for (y = 0; y < out->h; y++) {
			for (x = 0; x < out->w; x++) {
				int a;
				if (src >= end) { free(dst); return -1; }
				a = *src++;
				if (a) {
					int r, g, b;
					if (src + 3 > end) { free(dst); return -1; }
					r = *src++;
					g = *src++;
					b = *src++;
					uint8_t *p = dst + ((size_t)y * out->w + x) * 4;
					p[0] = expand5(r);
					p[1] = expand5(g);
					p[2] = expand5(b);
					p[3] = expand5(a > 31 ? 31 : a);
				}
			}
		}
	} else if (dat_type == DATATYPE_GFX_2) {
		for (y = 0; y < out->h; y++) {
			for (x = 0; x < out->w; x++) {
				int a;
				if (src >= end) { free(dst); return -1; }
				a = *src++;
				if (a) {
					int idx;
					uint16_t rgb;
					if (src >= end) { free(dst); return -1; }
					idx = *src++;
					if (idx >= pal_cnt) { free(dst); return -1; }
					rgb = pal[idx];
					uint8_t *p = dst + ((size_t)y * out->w + x) * 4;
					p[0] = expand5(IGET_R(rgb));
					p[1] = expand5(IGET_G(rgb));
					p[2] = expand5(IGET_B(rgb));
					p[3] = expand5(a > 31 ? 31 : a);
				}
			}
		}
	} else if (dat_type == DATATYPE_GFX_3) {
		int amask = (pal_cnt <= 64) ? (128 | 64) : (pal_cnt <= 128 ? 128 : 0);
		if (pal_cnt <= 128) {
			for (y = 0; y < out->h; y++) {
				for (x = 0; x < out->w; x++) {
					uint8_t v;
					if (src >= end) { free(dst); return -1; }
					v = *src++;
					if (v) {
						int a = v & amask;
						int idx = v & (~amask);
						uint16_t rgb;
						if (a == amask) a = 31; else a >>= 3;
						if (idx >= pal_cnt) { free(dst); return -1; }
						rgb = pal[idx];
						uint8_t *p = dst + ((size_t)y * out->w + x) * 4;
						p[0] = expand5(IGET_R(rgb));
						p[1] = expand5(IGET_G(rgb));
						p[2] = expand5(IGET_B(rgb));
						p[3] = expand5(a);
					}
				}
			}
		} else {
			uint8_t *amap = (uint8_t *)malloc((size_t)n);
			if (!amap) { free(dst); return -1; }
			if ((uint32_t)(end - src) < (uint32_t)n) { free(amap); free(dst); return -1; }
			memcpy(amap, src, (size_t)n);
			src += n;
			for (y = 0; y < out->h; y++) {
				for (x = 0; x < out->w; x++) {
					int a = amap[y * out->w + x];
					if (a) {
						int idx;
						uint16_t rgb;
						if (src >= end) { free(amap); free(dst); return -1; }
						idx = *src++;
						if (idx >= pal_cnt) { free(amap); free(dst); return -1; }
						rgb = pal[idx];
						uint8_t *p = dst + ((size_t)y * out->w + x) * 4;
						p[0] = expand5(IGET_R(rgb));
						p[1] = expand5(IGET_G(rgb));
						p[2] = expand5(IGET_B(rgb));
						p[3] = expand5(a > 31 ? 31 : a);
					}
				}
			}
			free(amap);
		}
	} else {
		free(dst);
		return -1;
	}

	out->rgba = dst;
	return 0;
}

/*
 * Edge-aware 2x upscaler (EPX / diagonal-aware blend in premultiplied RGBA).
 * Preserves sharp isometric edges & outlines without introducing dark alpha halos.
 */
static int color_dist(const uint8_t *a, const uint8_t *b)
{
	int da = abs((int)a[3] - (int)b[3]);
	if (a[3] == 0 && b[3] == 0) return 0;
	if (da > 48) return 9999;
	int dr = (int)a[0] - (int)b[0];
	int dg = (int)a[1] - (int)b[1];
	int db = (int)a[2] - (int)b[2];
	return (dr * dr * 3 + dg * dg * 6 + db * db * 2) / 11 + da * da * 2;
}

static void blend_premul(uint8_t *out, const uint8_t *a, const uint8_t *b, int wa, int wb)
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

static uint8_t *upscale_2x_edge_aware(const uint8_t *src, int w, int h)
{
	int dw = w * 2, dh = h * 2;
	uint8_t *dst = (uint8_t *)calloc((size_t)dw * dh * 4, 1);
	const int THRESH = 900; /* perceptual similarity threshold for edge beveling */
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

			int eq_ud = color_dist(U, D) < THRESH;
			int eq_lr = color_dist(L, R) < THRESH;

			/* Default: slight center-weighted anti-aliasing */
			memcpy(q00, C, 4);
			memcpy(q10, C, 4);
			memcpy(q01, C, 4);
			memcpy(q11, C, 4);

			if (!eq_ud && !eq_lr) {
				if (color_dist(U, L) < THRESH) blend_premul(q00, C, U, 1, 3);
				if (color_dist(U, R) < THRESH) blend_premul(q10, C, U, 1, 3);
				if (color_dist(D, L) < THRESH) blend_premul(q01, C, D, 1, 3);
				if (color_dist(D, R) < THRESH) blend_premul(q11, C, D, 1, 3);
			} else {
				/* Subtle gradient smoothing along continuous surfaces (like rendered shading) */
				if (color_dist(C, U) < THRESH && color_dist(C, L) < THRESH) {
					uint8_t tmp[4];
					blend_premul(tmp, U, L, 1, 1);
					blend_premul(q00, C, tmp, 3, 1);
				}
				if (color_dist(C, U) < THRESH && color_dist(C, R) < THRESH) {
					uint8_t tmp[4];
					blend_premul(tmp, U, R, 1, 1);
					blend_premul(q10, C, tmp, 3, 1);
				}
				if (color_dist(C, D) < THRESH && color_dist(C, L) < THRESH) {
					uint8_t tmp[4];
					blend_premul(tmp, D, L, 1, 1);
					blend_premul(q01, C, tmp, 3, 1);
				}
				if (color_dist(C, D) < THRESH && color_dist(C, R) < THRESH) {
					uint8_t tmp[4];
					blend_premul(tmp, D, R, 1, 1);
					blend_premul(q11, C, tmp, 3, 1);
				}
			}
		}
	}

	return dst;
}

static int process_pak(const char *pak_path, const char *out_dir, int mode, int *out_sprites)
{
	FILE *fp = fopen(pak_path, "rb");
	uint32_t savetime, dat_cnt, pal_cnt = 0;
	struct pakdat *dats;
	uint16_t *pal = NULL;
	uint32_t i;

	if (!fp) return -1;
	if (fread(&savetime, 4, 1, fp) != 1 || fread(&dat_cnt, 4, 1, fp) != 1 || dat_cnt == 0 || dat_cnt > 100000) {
		fclose(fp);
		return -1;
	}

	dats = (struct pakdat *)malloc((size_t)dat_cnt * sizeof(struct pakdat));
	if (!dats || fread(dats, sizeof(struct pakdat), dat_cnt, fp) != dat_cnt) {
		free(dats);
		fclose(fp);
		return -1;
	}

	fseek(fp, (long)(dats[dat_cnt - 1].offset + dats[dat_cnt - 1].totsize), SEEK_SET);
	if (fread(&pal_cnt, 4, 1, fp) == 1) {
		pal_cnt &= ~0xFF000000u;
		if (pal_cnt > 0 && pal_cnt <= 65536) {
			pal = (uint16_t *)malloc((size_t)pal_cnt * 2);
			if (pal) fread(pal, 2, pal_cnt, fp);
		}
	}

	if (mode == 0) { /* info only */
		*out_sprites += (int)dat_cnt;
		free(pal);
		free(dats);
		fclose(fp);
		return 0;
	}

	for (i = 0; i < dat_cnt; i++) {
		uint8_t *raw = (uint8_t *)malloc(dats[i].totsize);
		uint32_t compsize, realsize;
		uLongf destlen;
		uint8_t *uncomp;
		struct rgba_img img;
		char subdir[1024], outpath[1024];

		if (!raw) continue;
		fseek(fp, (long)dats[i].offset, SEEK_SET);
		if (fread(raw, 1, dats[i].totsize, fp) != dats[i].totsize) { free(raw); continue; }

		compsize = *(uint32_t *)(raw + 0);
		realsize = *(uint32_t *)(raw + 4);
		if (8 + compsize + 8 > dats[i].totsize) { free(raw); continue; }

		uncomp = (uint8_t *)malloc(realsize);
		destlen = realsize;
		if (!uncomp || uncompress(uncomp, &destlen, raw + 8, compsize) != Z_OK) {
			free(uncomp);
			free(raw);
			continue;
		}

		memset(&img, 0, sizeof(img));
		img.w = *(uint16_t *)(raw + 8 + compsize + 0);
		img.h = *(uint16_t *)(raw + 8 + compsize + 2);
		img.xoff = *(int16_t *)(raw + 8 + compsize + 4);
		img.yoff = *(int16_t *)(raw + 8 + compsize + 6);

		if (img.w > 0 && img.h > 0 && decode_sprite_rgba(&img, dats[i].dat_type, uncomp, realsize, (int)pal_cnt, pal) == 0) {
			int bucket = (dats[i].dat_id / 1000) * 1000;
			snprintf(subdir, sizeof(subdir), "%s/%08d", out_dir, bucket);
			ensure_dir(subdir);
			snprintf(outpath, sizeof(outpath), "%s/%08d.png", subdir, dats[i].dat_id);

			if (mode == 2) {
				uint8_t *up = upscale_2x_edge_aware(img.rgba, img.w, img.h);
				if (up) {
					write_rgba_png(outpath, up, img.w * 2, img.h * 2);
					free(up);
				}
			} else {
				write_rgba_png(outpath, img.rgba, img.w, img.h);
			}
			free(img.rgba);
			(*out_sprites)++;
		}

		free(uncomp);
		free(raw);
	}

	free(pal);
	free(dats);
	fclose(fp);
	return 0;
}

static int extract_sound_pak(const char *pak_path, const char *out_dir)
{
	struct { uint32_t start, size, freq; } sp[256];
	FILE *fp = fopen(pak_path, "rb");
	long fsize;
	int count, i;

	if (!fp) { fprintf(stderr, "Cannot open %s\n", pak_path); return 1; }
	fseek(fp, 0, SEEK_END);
	fsize = ftell(fp);
	fseek(fp, 0, SEEK_SET);

	if (fread(&sp[0], sizeof(sp[0]), 1, fp) != 1 || sp[0].start < sizeof(sp[0])) {
		fclose(fp);
		return 1;
	}
	count = (int)(sp[0].start / sizeof(sp[0]));
	if (count > 256) count = 256;
	fseek(fp, 0, SEEK_SET);
	fread(sp, sizeof(sp[0]), (size_t)count, fp);

	ensure_dir(out_dir);
	for (i = 0; i < count; i++) {
		char outpath[1024];
		uint8_t *pcm;
		FILE *wf;
		uint32_t data_size = sp[i].size;
		uint32_t riff_size = 36 + data_size;
		uint32_t fmt_size = 16;
		uint16_t audio_fmt = 1, channels = 1, block_align = 1, bits = 8;
		uint32_t sample_rate = sp[i].freq, byte_rate = sp[i].freq;

		if (sp[i].start + sp[i].size > (uint32_t)fsize || sp[i].size == 0) continue;
		pcm = (uint8_t *)malloc(data_size);
		if (!pcm) continue;
		fseek(fp, (long)sp[i].start, SEEK_SET);
		fread(pcm, 1, data_size, fp);

		snprintf(outpath, sizeof(outpath), "%s/%03d.wav", out_dir, i);
		wf = fopen(outpath, "wb");
		if (wf) {
			fwrite("RIFF", 1, 4, wf); fwrite(&riff_size, 4, 1, wf); fwrite("WAVE", 1, 4, wf);
			fwrite("fmt ", 1, 4, wf); fwrite(&fmt_size, 4, 1, wf);
			fwrite(&audio_fmt, 2, 1, wf); fwrite(&channels, 2, 1, wf);
			fwrite(&sample_rate, 4, 1, wf); fwrite(&byte_rate, 4, 1, wf);
			fwrite(&block_align, 2, 1, wf); fwrite(&bits, 2, 1, wf);
			fwrite("data", 1, 4, wf); fwrite(&data_size, 4, 1, wf);
			fwrite(pcm, 1, data_size, wf);
			fclose(wf);
		}
		free(pcm);
	}
	fclose(fp);
	printf("Extracted %d WAV files to %s\n", count, out_dir);
	return 0;
}

int main(int argc, char **argv)
{
	int mode = -1;
	WIN32_FIND_DATAA fd;
	HANDLE h;
	char pattern[1024], full[1024];
	int pak_cnt = 0, spr_cnt = 0;

	if (argc < 3) {
		fprintf(stderr, "Usage:\n"
		                "  pak_tool info <gfx_dir>\n"
		                "  pak_tool extract <gfx_dir> <out_dir>\n"
		                "  pak_tool upscale2x <gfx_dir> <out_hd_dir>\n"
		                "  pak_tool extract-sfx <sound.pak> <out_dir>\n");
		return 1;
	}

	if (strcmp(argv[1], "extract-sfx") == 0) {
		if (argc < 4) return 1;
		return extract_sound_pak(argv[2], argv[3]);
	} else if (strcmp(argv[1], "info") == 0) {
		mode = 0;
	} else if (strcmp(argv[1], "extract") == 0) {
		if (argc < 4) return 1;
		mode = 1;
	} else if (strcmp(argv[1], "upscale2x") == 0) {
		if (argc < 4) return 1;
		mode = 2;
	} else {
		fprintf(stderr, "Unknown command: %s\n", argv[1]);
		return 1;
	}

	snprintf(pattern, sizeof(pattern), "%s\\*.pak", argv[2]);
	h = FindFirstFileA(pattern, &fd);
	if (h == INVALID_HANDLE_VALUE) {
		fprintf(stderr, "No .pak files found in %s\n", argv[2]);
		return 1;
	}

	do {
		if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
		if (_stricmp(fd.cFileName, "sound.pak") == 0) continue;
		snprintf(full, sizeof(full), "%s\\%s", argv[2], fd.cFileName);
		process_pak(full, argc >= 4 ? argv[3] : "", mode, &spr_cnt);
		pak_cnt++;
		if (mode > 0 && (pak_cnt % 20) == 0) {
			printf("Processed %d paks (%d sprites)...\n", pak_cnt, spr_cnt);
			fflush(stdout);
		}
	} while (FindNextFileA(h, &fd));
	FindClose(h);

	printf("Done: %d pak files, %d sprites.\n", pak_cnt, spr_cnt);
	return 0;
}

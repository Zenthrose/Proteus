/* audio.h - WAV files and log-mel frontends for the audio towers.
 *
 * Input audio is mixed to mono and resampled to 16 kHz. The two towers use
 * different mel frontends (gemma4a and lfm3a), so each has its own entry.
 */
#ifndef MH_AUDIO_H
#define MH_AUDIO_H

#include <stddef.h>

typedef struct {
    float *samples;   /* mono, 16 kHz, in -1..1 */
    int    n;
    double seconds;
} mh_pcm;

/* Load a PCM or float WAV file (8/16/24/32-bit PCM, 32/64-bit float, any
 * channel count and sample rate). Returns 0 on success. */
int  mh_wav_load(const char *path, mh_pcm *out, char *err, size_t errcap);
/* Decode interleaved 16-bit little-endian PCM to mono 16 kHz. */
int  mh_pcm_from_pcm16le(const unsigned char *data, size_t len, int rate, int channels,
                         mh_pcm *out, char *err, size_t errcap);
void mh_pcm_free(mh_pcm *a);
/* Write mono 16-bit PCM samples in -1..1 as a WAV file. */
int  mh_wav_write_mono16(const char *path, const float *samples, int n, int rate,
                         char *err, size_t errcap);

typedef struct {
    int    n_mel;
    int    n_frames;
    float *data;      /* [n_mel][n_frames], mel row major */
} mh_mel;

typedef struct {
    mh_mel *chunks;
    int     n_chunks;
} mh_mel_set;

void mh_mel_free(mh_mel *m);
void mh_mel_set_free(mh_mel_set *s);

/* gemma4a: 128 mel bins, 512 FFT, 320 sample Hann, hop 160, HTK mel,
 * magnitude spectrum, natural log, 30 s chunks. */
int mh_mel_gemma4a(const mh_pcm *pcm, int n_mel, mh_mel_set *out,
                   char *err, size_t errcap);

/* lfm3a: 128 mel bins, 400 FFT, 400 sample Hann, hop 160, Slaney mel,
 * power spectrum, log10 floored at 1e-12, then (v + 4) / 4. */
int mh_mel_lfm3a(const mh_pcm *pcm, int n_mel, mh_mel *out,
                 char *err, size_t errcap);

/* tokens the tower makes from a mel chunk of n_frames frames */
int mh_mel_tokens_gemma4a(int n_frames);
int mh_mel_tokens_lfm3a(int n_frames);

#endif

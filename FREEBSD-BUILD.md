# Building oido on FreeBSD (Raspberry Pi 4 / arm64)

These notes cover building the CPU engine (`tasr_cli_bsd`) and transcribing WAV
files on **FreeBSD running on a Pi 4** (or any FreeBSD/arm64 box with a
Cortex-A72-class core).

The repo has explicit FreeBSD support: a dedicated `tasr_cli_bsd` make target and
`#ifdef __linux__` guards around the Linux-only CPU-affinity code in
`components/tinyasr/tinyasr.c`. Two things made this necessary (both handled for
you, noted here so you know why):

- The thread pool pins workers with the **Linux** affinity API (`sched_setaffinity`,
  `cpu_set_t`, sysfs `cpu_capacity`), which FreeBSD doesn't have. The guards skip
  pinning on FreeBSD and fall back to an unpinned pool sized by `sysconf` — no loss
  on the Pi 4's four identical A72 cores.
- Strict `-std=c11` hides `M_PI` and `posix_memalign` on FreeBSD (the
  `-D_DEFAULT_SOURCE` that unhides them on Linux is a no-op there). The
  `tasr_cli_bsd` target uses `-std=gnu11` instead.

Verification note: the FreeBSD code path was compiled and run on arm64 (Linux,
with `__linux__` forced off) — it builds and the pool initializes. A true
end-to-end run on FreeBSD itself has **not** been done yet; if the build or a
transcription misbehaves, that's the thing to report.

The main README's `host/pi400_setup.sh` and the live-mic hooks (`oido_nano.sh`,
`phone/oido_web.py`) are **Raspberry Pi OS / ALSA / PulseAudio** specific and do
**not** work on FreeBSD. Don't run them. File transcription is the supported path
here.

## 1. Prerequisites

FreeBSD base already ships the compiler (`clang`, as `cc`) and `make` (bmake),
which parses `host/Makefile` fine — it uses no GNU-make extensions. You only need
extras for downloading and converting audio:

```sh
pkg install ffmpeg          # convert audio to 16 kHz mono WAV
# optional: pkg install gmake   # only if base `make` ever complains
# optional: pkg install curl    # base `fetch` also works for downloads
```

## 2. Build the engine

```sh
cd oido/host
make tasr_cli_bsd           # -> host/tasr_cli_bsd  (NEON, Cortex-A72, gnu11)
```

Notes:
- Use **`tasr_cli_bsd`**, not `tasr_cli_a72`. They share the A72 NEON flags, but
  the `_bsd` target uses `-std=gnu11` so FreeBSD's headers expose `M_PI` and
  `posix_memalign`. `tasr_cli_a72` (strict `-std=c11`) will fail to compile on
  FreeBSD.
- Do **not** build `tasr_cli_phone` — it needs ARMv8.2 + dot-product, which the
  Pi 4's A72 does not have.
- If the compile still fails, capture the first error and open an issue — the
  known FreeBSD snags (affinity API, strict-C11 visibility) are already handled,
  so anything new is worth reporting.

## 3. Get the model files (not in the repo)

Two files from Lokutor's Hugging Face page
[lokutor-ai/oido-ctc-small-int8](https://huggingface.co/lokutor-ai/oido-ctc-small-int8):

```sh
mkdir -p ../models
# download nemo8.tnm and nemo_lm.tlm into ../models, then verify:
sha256 ../models/nemo8.tnm ../models/nemo_lm.tlm
```

Expected SHA-256 (FreeBSD's tool is `sha256`, not `sha256sum`):

| file          | sha256 |
|---------------|--------|
| `nemo8.tnm`   | `452e332e21f46f161e383a1f26f36294785b2782cb3252928841dd7e6480c68b` |
| `nemo_lm.tlm` | `00f174f83ad70d865301304fd51897839c542d6f887f8e93e4e1b83938566a1f` |

## 4. Transcribe

Input must be **16 kHz mono 16-bit WAV**. Test with the bundled sample:

```sh
./tasr_cli_bsd ../models/nemo8.tnm --lm ../models/nemo_lm.tlm --beam 4 ../samples/jfk.wav
```

Expected output:

```
../samples/jfk.wav	and so my fellow americans ask not what your country can do for you ask what you can do for your country
```

Threads default to the number of cores; override with `TASR_THREADS` (the Pi 4
has 4 cores):

```sh
TASR_THREADS=4 ./tasr_cli_bsd ../models/nemo8.tnm --lm ../models/nemo_lm.tlm clip.wav
```

## 5. Batch a whole folder

`tasr_cli_bsd` only accepts 16 kHz mono PCM16 WAV, so normalize each input with
ffmpeg first:

```sh
for f in /path/to/audio/*; do
    ffmpeg -nostdin -loglevel error -i "$f" -ar 16000 -ac 1 -f wav /tmp/clip.wav -y
    printf '=== %s ===\n' "$f"
    ./tasr_cli_bsd ../models/nemo8.tnm --lm ../models/nemo_lm.tlm --beam 4 /tmp/clip.wav
done
```

(The Python batch helper `phone/transcribe.py` also exists, but it needs the
`pytasr` C-extension module and numpy built on the host; the shell loop above
avoids that and is the simplest reliable path on FreeBSD.)

## What does not work on FreeBSD

- **Live microphone dictation** — `oido_nano.sh` / the web server use ALSA
  `arecord` / PulseAudio `parecord`, which FreeBSD doesn't have (it uses
  OSS/sndio). Would need reworking to capture audio; file transcription does not.
- **The GPU (Vulkan/V3D) port** under `port/gpu/` — that targets the Pi's V3D 4.2
  driver, which isn't available on FreeBSD. Use the A72 CPU build.
- **`pi400_setup.sh`** — Raspberry Pi OS / `apt` / ALSA specific.

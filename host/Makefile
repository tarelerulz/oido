SRC = ../components/tinyasr/tinyasr.c ../components/tinyasr/kernels.c ../components/tinyasr/tinyasr_lm.c ../components/tinyasr/tasr_nemo.c ../components/tinyasr/tasr_seg.c
CFLAGS = -O3 -mcpu=native -pthread -DTASR_NW=8 -std=c11 -D_DEFAULT_SOURCE -ffp-contract=off -I../components/tinyasr/include -I../components/tinyasr -Wall -Wno-unused-function
all: libtinyasr.dylib tasr_cli seg_test
HDR = ../components/tinyasr/include/tinyasr.h ../components/tinyasr/include/tasr_nemo.h ../components/tinyasr/kernels.h
libtinyasr.dylib: $(SRC) $(HDR)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $(SRC) -lm
clean:
	rm -f libtinyasr.dylib

tasr_cli: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ tasr_cli.c $(SRC) -lm

seg_test: seg_test.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ seg_test.c $(SRC) -lm

# Beam search with the language model over CTC scores computed elsewhere (e.g. on the GPU); see tasr_lmdecode.c
tasr_lmdecode: tasr_lmdecode.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ tasr_lmdecode.c $(SRC) -lm

oled_preview: oled_preview.c ../firmware/main/oled_render.c ../firmware/main/oled.h ../firmware/main/font5x7.h
	$(CC) -O2 -std=c11 -I../firmware/main oled_preview.c ../firmware/main/oled_render.c -o $@

# Pi 400 (Cortex-A72, ARMv8.0 NEON only). Build on Pi: make tasr_cli_a72
# Also usable on phone to test NEON path: forces armv8-a so DOTPROD is disabled.
PI_FLAGS = -O3 -march=armv8-a -mtune=cortex-a72 -pthread -DTASR_NW=8 -std=c11 -D_DEFAULT_SOURCE -ffp-contract=off -funroll-loops -I../components/tinyasr/include -I../components/tinyasr -Wall -Wno-unused-function
tasr_cli_a72: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(PI_FLAGS) -o $@ tasr_cli.c $(SRC) -lm

# FreeBSD / other non-Linux on arm64 (e.g. a Pi 4 running FreeBSD). Build: make tasr_cli_bsd
# Same A72 NEON flags as tasr_cli_a72, but -std=gnu11 instead of strict -std=c11:
# on FreeBSD, strict C11 hides M_PI and posix_memalign (the -D_DEFAULT_SOURCE that
# unhides them on glibc is a no-op there). gnu11 keeps __BSD_VISIBLE on. CPU pinning
# is skipped automatically (the affinity code in tinyasr.c is #ifdef __linux__).
# See FREEBSD-BUILD.md.
BSD_FLAGS = -O3 -march=armv8-a -mtune=cortex-a72 -pthread -DTASR_NW=8 -std=gnu11 -ffp-contract=off -funroll-loops -I../components/tinyasr/include -I../components/tinyasr -Wall -Wno-unused-function
tasr_cli_bsd: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(BSD_FLAGS) -o $@ tasr_cli.c $(SRC) -lm

# Native x86 (FreeBSD amd64 or Linux). Sandy Bridge uses SSE4.1/AVX1;
# do not force AVX2/FMA on older CPUs. Keep floating-point operation order.
X86_FLAGS = -O3 -march=native -pthread -DTASR_NW=8 -std=gnu11 -ffp-contract=off -funroll-loops -I../components/tinyasr/include -I../components/tinyasr -Wall -Wno-unused-function
tasr_cli_x86: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(X86_FLAGS) -o $@ tasr_cli.c $(SRC) -lm

# Build separately so a running dictation installation is not overwritten.
tasr_cli_x86_candidate: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(X86_FLAGS) -o $@ tasr_cli.c $(SRC) -lm

test_kernels_x86: test_kernels_x86.c ../components/tinyasr/kernels.c $(HDR)
	$(CC) $(X86_FLAGS) -o $@ test_kernels_x86.c ../components/tinyasr/kernels.c -lm

test_dot48_x86: test_dot48_x86.c ../components/tinyasr/kernels.c $(HDR)
	$(CC) $(X86_FLAGS) -o $@ test_dot48_x86.c ../components/tinyasr/kernels.c -lm

# Android/phone (ARMv8.2-A + DOTPROD, any phone ~2019+). Build in Termux: make tasr_cli_phone
PHONE_FLAGS = -O3 -march=armv8.2-a+dotprod -pthread -DTASR_NW=8 -std=c11 -D_DEFAULT_SOURCE -ffp-contract=off -funroll-loops -I../components/tinyasr/include -I../components/tinyasr -Wall -Wno-unused-function
tasr_cli_phone: tasr_cli.c $(SRC) $(HDR)
	$(CC) $(PHONE_FLAGS) -o $@ tasr_cli.c $(SRC) -lm

# Benchmark (synthetic clips, timing only). Build on phone: make bench
bench: bench.c $(SRC) $(HDR)
	$(CC) $(PHONE_FLAGS) -o $@ bench.c $(SRC) -lm

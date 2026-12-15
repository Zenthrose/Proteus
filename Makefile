# Proteus - build
# Rule: no global ISA flags. Each backend file compiles with exactly the ISA it implements.
.DEFAULT_GOAL := all

CC        ?= cc
OPT       ?= -O2 -g
STD       := -std=c11 -D_GNU_SOURCE
WARN      := -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
BASE      := $(STD) $(WARN) $(OPT) -pthread -MMD -MP
INC       := -Isrc
B         := build
TARGET    := proteus

CORE_SRC  := src/core/core.c src/core/cpu.c src/core/mem.c src/core/memplan.c
MATH_SRC  := src/math/dispatch.c src/math/ref.c src/math/ref_forward.c
MODEL_SRC := src/model/gguf.c src/model/gguf_write.c \
             src/model/tokenizer.c src/model/sampler.c src/model/grammar.c \
             src/model/chat_template.c src/model/reason.c \
             src/model/ws_open.c src/model/ws_read.c src/model/ws_block.c \
             src/model/ws_pool.c src/model/ws_matvec.c src/model/ws_vectors.c
INFER_SRC := src/infer/fwd_setup.c src/infer/fwd_batch.c \
             src/infer/fwd_layer.c src/infer/fwd_logits.c \
             src/infer/fwd_mla.c src/infer/fwd_moe.c src/infer/fwd_gemma.c \
             src/infer/fwd_lfm.c src/infer/fwd_rope.c src/infer/profile.c
IMAGE_SRC := src/image/image.c src/audio/audio.c
VISION_SRC := src/vision/mmproj.c src/vision/vision.c src/vision/vgemma4.c \
              src/vision/vkimivl.c src/vision/vlfm3.c src/vision/vlprompt.c \
              src/vision/vgemma4a.c src/vision/vlfm3a.c src/vision/vlvideo.c \
              src/vision/lfm3gen.c
APP_SRC   := src/app/main.c src/app/selftest.c \
             src/app/session.c src/app/agent.c src/app/jparse.c src/app/toolcheck.c              src/app/agentcheck.c \
             src/app/pathsafe.c src/app/sandbox.c src/app/gui.c src/app/visioncheck.c \
             src/app/guisettings.c src/app/guicheck.c src/app/memory.c \
             src/app/quantize.c src/app/server.c

PLAIN_SRC := $(CORE_SRC) $(MATH_SRC) $(MODEL_SRC) $(INFER_SRC) $(IMAGE_SRC) \
             $(VISION_SRC) $(APP_SRC)
OBJ       := $(PLAIN_SRC:%.c=$(B)/%.o)
OBJ       += $(B)/src/simd/scalar/kernels.o \
             $(B)/src/simd/x86/sse2/kernels.o \
             $(B)/src/simd/x86/sse41/kernels.o \
             $(B)/src/simd/x86/avx/kernels.o \
             $(B)/src/simd/x86/avx2/kernels.o \
             $(B)/src/simd/x86/avx2/dot_f32_avx2.o \
             $(B)/src/simd/x86/avxvnni/kernels.o \
             $(B)/src/simd/x86/avx512/kernels.o

# a flag change in the Makefile changes what every object should be, and the
# .d files do not record the command line, so the Makefile is a dependency too
DEP       := $(OBJ:.o=.d)
-include $(DEP)
$(OBJ): Makefile

all: $(TARGET)

$(B)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -c $< -o $@

# --- backends: one translation unit per ISA, no shared flags -------------------
$(B)/src/simd/scalar/kernels.o: src/simd/scalar/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/sse2/kernels.o: src/simd/x86/sse2/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -msse2 -mno-sse3 -mno-avx -mno-avx2 -mno-fma -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/sse41/kernels.o: src/simd/x86/sse41/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -msse4.1 -mno-avx -mno-avx2 -mno-fma -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/avx/kernels.o: src/simd/x86/avx/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -mavx -mno-avx2 -mno-fma -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/avx2/kernels.o: src/simd/x86/avx2/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -mavx2 -mfma -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/avx2/dot_f32_avx2.o: src/simd/x86/avx2/dot_f32_avx2.S
	@mkdir -p $(dir $@)
	$(CC) -mavx2 -mfma -c $< -o $@

# opt-in int8 activation Q4_K kernel; reached only through the avx2 backend's
# i8_ok, so every caller already runs on a cpu with AVX2.
# Note -mno-avxvnni: this object is linked into every build, so the option is
# off for the file and only the leaf kernels carry a VNNI target attribute.
# The compiler therefore cannot emit a VNNI instruction in the entry check or
# in any other plain function of this object. It can still emit AVX2 there,
# which is why nothing outside the avx2 backend may call into this object: an
# SSE2, SSE4.1 or AVX cpu would fault before the check ran.
$(B)/src/simd/x86/avxvnni/kernels.o: src/simd/x86/avxvnni/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -mavx2 -mfma -mno-avxvnni -fno-tree-vectorize -c $< -o $@

$(B)/src/simd/x86/avx512/kernels.o: src/simd/x86/avx512/kernels.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE) $(INC) -mavx512f -mavx512bw -mavx512dq -fno-tree-vectorize -c $< -o $@

$(TARGET): $(OBJ)
	$(CC) $(BASE) $(OBJ) -o $@ -lm -lX11

gui: $(TARGET)
	./$(TARGET) --gui

check: $(TARGET)
	./$(TARGET) --selftest
	./$(TARGET) --selftest-model
	./$(TARGET) --toolcheck
	./$(TARGET) --agentcheck
	./$(TARGET) --guicheck

bench: $(TARGET)
	./$(TARGET) --bench

# every model, one long reply each: fails when the text starts to repeat
repeatcheck: $(TARGET)
	sh tools/repeatcheck.sh

# one fixed prompt per model, compared byte for byte with bench/golden/
golden: $(TARGET)
	sh tools/golden.sh

# Kimi reasoning end to end: CLI and streaming chat API (slow: about a minute)
reasoncheck: $(TARGET)
	sh tools/reasoncheck.sh

# the 14B top-100 logit gate for the one-level int8 prompt tile (slow: six
# prompt pairs, and it needs the 14B file)
tilegate: $(TARGET)
	sh tools/tilegate.sh

clean:
	rm -rf $(B) $(TARGET)

.PHONY: all check bench repeatcheck golden reasoncheck tilegate gui clean

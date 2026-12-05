# Builds dump_probs twice with the exact transformer flags of the cmix build (build/fx2-cmix-T/makefile, build.log):
#   bin/dump_probs_orig  upstream weights_io_compressed.cpp (src/weights_io_compressed.orig.cpp)
#   bin/dump_probs_new   patched decoder (ENC_BF16_DELTA, ENC_INT4_TIED)
# plus test_weights_compressed_new (decoded tensors vs an uncompressed reference, bit for bit).
TC := /data20/chandan.singh/hutter/toolchain/bin
CXX := $(TC)/clang++-17
FLAGS := -m64 -std=c++17 -Wall -Wextra -fno-math-errno -fdata-sections -ffunction-sections -march=x86-64-v3 -mtune=generic -mrecip=none
OPTS := qmat_dense qmat_sparse attn kda glue arena_build model_opt dump_probs
OBJS := $(patsubst %,bin/%.o,$(OPTS)) bin/weights_io.o
all: bin/dump_probs_orig bin/dump_probs_new bin/test_weights_compressed_new
bin:
	mkdir -p bin
bin/%.o: src/opt/%.cpp | bin
	$(CXX) $(FLAGS) -O3 -c $< -o $@
bin/weights_io.o: src/weights_io.cpp | bin
	$(CXX) $(FLAGS) -O3 -c $< -o $@
bin/wc_orig.o: src/weights_io_compressed.orig.cpp | bin
	$(CXX) $(FLAGS) -Os -c $< -o $@
bin/wc_new.o: src/weights_io_compressed.cpp | bin
	$(CXX) $(FLAGS) -Os -c $< -o $@
bin/dump_probs_orig: $(OBJS) bin/wc_orig.o
	$(CXX) $(FLAGS) -Wl,--gc-sections $^ -s -o $@ -lm
bin/dump_probs_new: $(OBJS) bin/wc_new.o
	$(CXX) $(FLAGS) -Wl,--gc-sections $^ -s -o $@ -lm
bin/twc.o: src/test_weights_compressed.cpp | bin
	$(CXX) $(FLAGS) -O3 -c $< -o $@
bin/test_weights_compressed_new: bin/twc.o bin/weights_io.o bin/wc_new.o
	$(CXX) $(FLAGS) $^ -o $@ -lm

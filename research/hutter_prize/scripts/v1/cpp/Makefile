# Check tools for the v1 decoder, built with the transformer flags of the cmix build (makefile CPPFLAGS_TRANSFORMER;
# weights_io_compressed with -Os as there). Sources: $(SRC) = the v1 source tree. Output: $(BIN).
#   dump_probs_orig  upstream decoder (weights_io_compressed.orig.cpp)   dump_probs_v1  v1 decoder
#   test_weights_compressed_v1  decoded tensors vs an uncompressed reference, bit for bit
V1 ?= /data20/chandan.singh/hutter/build/v1
SRC := $(V1)/src_tree/cpp_infer/src
BIN := $(V1)/check/bin
TC := /data20/chandan.singh/hutter/toolchain/bin
CXX := $(TC)/clang++-17
FLAGS := -m64 -std=c++17 -Wall -Wextra -fno-math-errno -fdata-sections -ffunction-sections -march=x86-64-v3 -mtune=generic -mrecip=none
OPTS := qmat_dense qmat_sparse attn kda glue arena_build model_opt dump_probs
OBJS := $(patsubst %,$(BIN)/%.o,$(OPTS)) $(BIN)/weights_io.o
all: $(BIN)/dump_probs_orig $(BIN)/dump_probs_v1 $(BIN)/test_weights_compressed_v1
$(BIN):
	mkdir -p $(BIN)
$(BIN)/%.o: $(SRC)/opt/%.cpp | $(BIN)
	$(CXX) $(FLAGS) -O3 -c $< -o $@
$(BIN)/weights_io.o: $(SRC)/weights_io.cpp | $(BIN)
	$(CXX) $(FLAGS) -O3 -c $< -o $@
$(BIN)/wc_orig.o: $(SRC)/weights_io_compressed.orig.cpp | $(BIN)
	$(CXX) $(FLAGS) -Os -c $< -o $@
$(BIN)/wc_v1.o: $(SRC)/weights_io_compressed.cpp | $(BIN)
	$(CXX) $(FLAGS) -Os -c $< -o $@
$(BIN)/dump_probs_orig: $(OBJS) $(BIN)/wc_orig.o
	$(CXX) $(FLAGS) -Wl,--gc-sections $^ -s -o $@ -lm
$(BIN)/dump_probs_v1: $(OBJS) $(BIN)/wc_v1.o
	$(CXX) $(FLAGS) -Wl,--gc-sections $^ -s -o $@ -lm
$(BIN)/twc.o: $(SRC)/test_weights_compressed.cpp | $(BIN)
	$(CXX) $(FLAGS) -O3 -c $< -o $@
$(BIN)/test_weights_compressed_v1: $(BIN)/twc.o $(BIN)/weights_io.o $(BIN)/wc_v1.o
	$(CXX) $(FLAGS) $^ -o $@ -lm

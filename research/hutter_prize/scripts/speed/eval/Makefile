# Track B (eval only) tools. The transformer kernels are compiled with exactly the flags of the cmix makefile
# (CPPFLAGS_TRANSFORMER; weights_io_compressed with -Os), so their floating-point results are those of cmix.
#   make -C scripts/speed/eval          -> $(BIN)/tfprobs_par
SRC ?= /data20/chandan.singh/hutter/build/v1/src_tree/cpp_infer/src
BIN ?= /data20/chandan.singh/hutter/build/speed_eval/bin
CXX := /data20/chandan.singh/hutter/toolchain/bin/clang++-17
FLAGS := -m64 -std=c++17 -Wall -Wextra -fno-math-errno -fdata-sections -ffunction-sections -march=x86-64-v3 -mtune=generic -mrecip=none
OPTS := qmat_dense qmat_sparse attn kda glue arena_build model_opt
OBJS := $(patsubst %,$(BIN)/%.o,$(OPTS)) $(BIN)/weights_io.o $(BIN)/wc.o
all: $(BIN)/tfprobs_par
$(BIN):
	mkdir -p $(BIN)
$(BIN)/%.o: $(SRC)/opt/%.cpp | $(BIN)
	$(CXX) $(FLAGS) -O3 -c $< -o $@
$(BIN)/weights_io.o: $(SRC)/weights_io.cpp | $(BIN)
	$(CXX) $(FLAGS) -O3 -c $< -o $@
$(BIN)/wc.o: $(SRC)/weights_io_compressed.cpp | $(BIN)
	$(CXX) $(FLAGS) -Os -c $< -o $@
$(BIN)/tfprobs_par: tfprobs_par.cpp $(OBJS)
	$(CXX) $(FLAGS) -O2 -I$(SRC)/opt -Wl,--gc-sections $^ -o $@ -lm

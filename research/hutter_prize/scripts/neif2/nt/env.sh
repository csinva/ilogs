# Environment of the neif2 trainer on our machines (source me). Mirrors training/tf/3_train/reproduce.sh.
export NT_ROOT=/data20/chandan.singh/hutter/neif2
export TFT_TREE=$NT_ROOT/train_tree NT_TRAIN3=$NT_ROOT/train3
export NT_PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
export PKG=${PKG:-$NT_ROOT/data/full/pkg}
export TFT_GEOMETRY=poc8m_w2048 PK_DUMP_DIR="$PKG" TFT_DATA_DIR="$PKG" TFT_MMAP=1 ZCTX_ARM=pkd ZCTX_SEED=20260901 \
  PK_LAST_X0ROW=1 PK_REDIRMERGE=1 PK_SLOT_DIM=16 TFT_OPTIMIZER_BATCH_TOKENS=${TFT_OPTIMIZER_BATCH_TOKENS:-1048576} \
  TFT_MICRO_BATCH_TOKENS=${TFT_MICRO_BATCH_TOKENS:-131072} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 RANK_CHECK_STEPS=20,1000
export PYTHONPATH=$TFT_TREE

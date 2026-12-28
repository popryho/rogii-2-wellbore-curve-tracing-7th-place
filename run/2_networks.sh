#!/bin/bash
# Trains all networks. GPUS="0 1" uses two GPUs.
. "$(dirname "$0")/common.sh"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
python -m networks.train_all "$@"

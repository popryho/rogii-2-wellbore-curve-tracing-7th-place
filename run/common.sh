# Settings of the run scripts, and the function that runs one step.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export ROGII_DATA=${ROGII_DATA:-/rogii/data}   # the competition files, only read
export ROGII_WORK=${ROGII_WORK:-/rogii/work}   # everything that the code writes
export JOBS=${JOBS:-12}                        # worker processes
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-$ROGII_WORK/huggingface}   # the two pretrained encoders
export PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
mkdir -p "$ROGII_WORK/logs" "$ROGII_WORK/done"

step() {  # step MODULE ARGUMENTS: runs it once, a finished step is skipped the next time. DRY=1 only prints the commands
    local name="$*"; name=${name// /_}
    if [ -e "$ROGII_WORK/done/$name" ]; then return; fi
    if [ -n "${DRY:-}" ]; then echo "python -m $*"; return; fi
    echo "$(date '+%F %T')  $*"
    if ! python -W ignore -m "$@" > "$ROGII_WORK/logs/$name.log" 2>&1; then echo "failed, see $ROGII_WORK/logs/$name.log"; exit 1; fi
    touch "$ROGII_WORK/done/$name"
}

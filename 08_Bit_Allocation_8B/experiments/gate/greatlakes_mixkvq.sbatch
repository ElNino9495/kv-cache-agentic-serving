#!/bin/bash
# MixKVQ study (run_mixbits.py) on the gate's 31 pauses, Llama-3.1-8B, one A40 per job:
#   real   the gate's recorded next agent messages (<= 256 tokens): decides R1-R4
#   self   run 4's self-written T=0.7 targets (<= 64 tokens, committed under results/gate_fetch/): for information
# Rules R1-R4 are fixed in results/gate_mixkvq/RULES.md (committed before the run); every summary.md repeats them.
# Each job: a one-pause smoke run (its own folder), the full run, summary.md, then the rules file over this
# submission's finished jobs (whichever job finishes last has both), and a .tgz.
#
# One-time setup as for greatlakes.sbatch (venv at ~/gate-venv, model pre-downloaded, recordings in data/ including
# data/swe/raw/*.traj.json, which hold the tool-call timestamps). Submit from the checkout:
#   cd ~/kv-cache-agentic-serving/08_Bit_Allocation_8B && ACCOUNT=<your_account> bash experiments/gate/greatlakes_mixkvq.sbatch
# Optional: JOBS="real" (or "self") for one job; RESUME=1 RUN_ID=<printed run id> JOBS="<job>" to resume one job.
# ROWS=study (default: the first MixKVQ job, R1-R4) or ROWS=split (the best-case value bits split by source, R5;
# rules in results/gate_mixkvq/RULES_R5.md; folders get a "-split" suffix) or ROWS=guess (Kush's guesser on the 8B,
# R6-R8; rules in results/gate_mixkvq/RULES_R6.md; folders get a "-guess" suffix).
# Before the smoke pause each job runs tests/test_mixbits.py on the GPU (if pytest is installed), including the CUDA
# test that mixbits matches kvm.quant; run_mixbits also checks every pause's real KV and stops on a mismatch.
# Output goes to the git-ignored RESULTS_ROOT (default results/cluster/): <root>/gate_mixkvq/<name>,
# <root>/gate_mixkvq_smoke/<name>, status markers, the rules file and mixkvq_results_<run id>.tgz (paths relative to
# the root, Slurm log included). Unpack on your own machine with:  tar xzf mixkvq_results_<run id>.tgz -C results/
# Estimated peak 28.7 GiB (run_mixbits --estimate-memory; the largest pause, sympy t72) on an A40 (~44 GiB usable).
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH --time=03:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=%x-%j.log
ACCOUNT="${ACCOUNT:-}"   # <- your Slurm account (e.g. a class or lab account); not hard-coded on purpose
set -Eeuo pipefail

TARGET="${TARGET:-unsloth/Llama-3.1-8B-Instruct}"
JOBS="${JOBS:-real self}"
RESUME="${RESUME:-0}"
RESULTS_ROOT="${RESULTS_ROOT:-results/cluster}"
ROWS="${ROWS:-study}"
case "$ROWS" in study) rsuf="" ;; split) rsuf="-split" ;; guess) rsuf="-guess" ;;
  *) echo "bad ROWS '$ROWS' (study, split or guess)" >&2; exit 1 ;; esac
slug=$(basename "$TARGET" | tr '[:upper:]' '[:lower:]')
folder() { case "$1" in real) echo "$slug-real$rsuf" ;; self) echo "$slug-self-T0.7$rsuf" ;;
           *) echo "bad JOBS entry '$1' (real or self)" >&2; exit 1 ;; esac; }

if [ -z "${SLURM_JOB_ID:-}" ]; then
  if [ -z "$ACCOUNT" ]; then
    echo "Set ACCOUNT to your Slurm account (ACCOUNT=<name> bash $0, or edit the line after the #SBATCH block)." >&2
    exit 1
  fi
  read -r -a specs <<< "$JOBS"
  group="${RUN_ID:-$(date +%Y%m%d-%H%M%S)$rsuf}"
  members=""
  for j in "${specs[@]}"; do
    folder "$j" > /dev/null
    if [ "${#specs[@]}" = 1 ] && [ -n "${RUN_ID:-}" ]; then rid="$RUN_ID"; else rid="$group-$j"; fi
    members="$members $rid=$(folder "$j")"
  done
  members="${RULES_JOBS:-${members# }}"
  export TARGET RESUME RESULTS_ROOT ROWS
  echo ">> submitting ${#specs[@]} job(s), one A40 each:"
  for j in "${specs[@]}"; do
    if [ "${#specs[@]}" = 1 ] && [ -n "${RUN_ID:-}" ]; then rid="$RUN_ID"; else rid="$group-$j"; fi
    jid=$(JOB="$j" JOB_RUN_ID="$rid" RULES_JOBS="$members" RULES_GROUP="${RULES_GROUP:-$group}" \
          sbatch --parsable --account="$ACCOUNT" --job-name="kv-mixkvq-$j$rsuf" --export=ALL "$0" "$@")
    echo "   $j -> job $jid, run id $rid, $RESULTS_ROOT/gate_mixkvq/$(folder "$j"), log kv-mixkvq-$j$rsuf-$jid.log"
    echo "      resume: ACCOUNT=$ACCOUNT ROWS=$ROWS RESUME=1 RUN_ID=$rid JOBS=\"$j\" RULES_JOBS=\"$members\"" \
         "RULES_GROUP=${RULES_GROUP:-$group} bash $0"
  done
  echo ">> rules over the jobs ($members): $RESULTS_ROOT/gate_mixkvq/rules_mixkvq_${RULES_GROUP:-$group}.md," \
       "written by whichever job finishes last"
  exit 0
fi

[ -n "${JOB:-}" ] && [ -n "${JOB_RUN_ID:-}" ] || { echo "JOB / JOB_RUN_ID not set: submit with 'bash $0'" >&2; exit 1; }
cd "$SLURM_SUBMIT_DIR"
module load "${PY_MODULE:-python/3.12.1}"
source ~/gate-venv/bin/activate
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
name=$(folder "$JOB")
out="$RESULTS_ROOT/gate_mixkvq/$name"
smoke="$RESULTS_ROOT/gate_mixkvq_smoke/$name"
mark="$RESULTS_ROOT/gate_mixkvq/.status-$JOB_RUN_ID"
mkdir -p "$RESULTS_ROOT/gate_mixkvq"
trap 'echo failed > "$mark.failed"' ERR
src_args=(--target-source "$JOB" --rows "$ROWS")
if python -c "import pytest" 2>/dev/null; then
  python -m pytest tests/test_mixbits.py -q   # includes the CUDA check against kvm.quant; set -e stops the job on failure
else
  echo ">> pytest not installed: skipping tests/test_mixbits.py (run_mixbits still checks every pause against run_gate's rows)"
fi

if [ "$RESUME" != 1 ]; then
  python -m experiments.gate.run_mixbits --target "$TARGET" "${src_args[@]}" --max-samples 1 --out-dir "$smoke"
  python -m experiments.gate.summarize_mixbits --dir "$smoke" > /dev/null
  echo ">> smoke pause done: $smoke/summary.md"
  python -m experiments.gate.run_mixbits --target "$TARGET" "${src_args[@]}" --out-dir "$out"
else
  python -m experiments.gate.run_mixbits --target "$TARGET" "${src_args[@]}" --out-dir "$out" --resume
fi
echo "$JOB_RUN_ID" > "$out/run_id.txt"
python -m experiments.gate.summarize_mixbits --dir "$out" > /dev/null
touch "$mark.done"
echo ">> $out/summary.md"

# rules over this submission's finished jobs (real decides; a missing real job shows as PENDING)
dirs=()
for e in ${RULES_JOBS:-}; do
  r="${e%%=*}"; n="${e#*=}"
  if [ -e "$RESULTS_ROOT/gate_mixkvq/.status-$r.done" ] \
     && [ "$(cat "$RESULTS_ROOT/gate_mixkvq/$n/run_id.txt" 2>/dev/null)" = "$r" ]; then
    dirs+=("$RESULTS_ROOT/gate_mixkvq/$n")
  fi
done
rules_file="$RESULTS_ROOT/gate_mixkvq/rules_mixkvq_${RULES_GROUP:-$JOB_RUN_ID}.md"
[ "${#dirs[@]}" -gt 0 ] && python -m experiments.gate.summarize_mixbits --rules "${dirs[@]}" --rules-out "$rules_file"

logdir="gate_mixkvq/logs_$JOB_RUN_ID"
mkdir -p "$RESULTS_ROOT/$logdir"
cp "kv-mixkvq-$JOB$rsuf-$SLURM_JOB_ID.log" "$RESULTS_ROOT/$logdir/" 2>/dev/null || true
items=("gate_mixkvq/$name" "$logdir")
[ -d "$smoke" ] && items+=("gate_mixkvq_smoke/$name")
[ -e "$rules_file" ] && items+=("gate_mixkvq/$(basename "$rules_file")")
tar czf "$RESULTS_ROOT/mixkvq_results_$JOB_RUN_ID.tgz" -C "$RESULTS_ROOT" "${items[@]}"
nvidia-smi --query-gpu=memory.used --format=csv
echo ">> packed $RESULTS_ROOT/mixkvq_results_$JOB_RUN_ID.tgz (unpack locally with: tar xzf <file> -C results/)"

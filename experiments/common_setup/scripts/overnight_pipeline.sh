#!/usr/bin/env bash
# Detached overnight orchestrator for Stage 0-1 (survives the Claude/VSCode session closing).
#   setsid nohup bash experiments/common_setup/scripts/overnight_pipeline.sh > outputs/common_setup/pipeline.log 2>&1 &
# Steps (each idempotent: skipped if its EXIT=0 marker already exists):
#   1. Ouro SFT   (waits for an already-running one; re-runs it if it died without EXIT=0)
#   2. Ouro SFT G1 eval d=1..4 (4 parallel processes) -- runs while Qwen SFT trains
#   3. Qwen SFT   (same wait/re-run logic)
#   4. Qwen SFT G1 eval
#   5. wait for base-model G1 evals; clean latency pass (--limit 50, one process at a time)
#   6. depth_verification.py, make_figures.py
set -u
cd "$(dirname "$0")/../../.."
PY=/home/achowd10/miniconda3/envs/alc/bin/python
S=experiments/common_setup/scripts
L=outputs/common_setup
mkdir -p "$L" outputs/sft
log() { echo "[$(date '+%F %T')] $*"; }
ok() { grep -q "^EXIT=0" "$1" 2>/dev/null; }
running() { pgrep -f "$1" >/dev/null; }

sft() {  # $1 = ouro|qwen
  local m=$1 f=outputs/sft/$1_sft.log
  while running "bin/python experiments/common_setup/scripts/run_sft.py --model $m"; do sleep 60; done
  if [ "$m" = qwen ]; then   # the session chain starts qwen right after ouro; give it time to appear
    sleep 90; while running "bin/python experiments/common_setup/scripts/run_sft.py --model $m"; do sleep 60; done
  fi
  if ok "$f" && [ -f "/backup/users/achowd10/models/adapters/${m}_sft/ALC_CARD.json" ]; then
    log "$m SFT already done"; return 0; fi
  log "$m SFT not finished (log: $(tail -1 "$f" 2>/dev/null)); (re)running"
  $PY $S/run_sft.py --model "$m" > "$f" 2>&1; echo "EXIT=$?" >> "$f"
  ok "$f" && log "$m SFT done" || { log "$m SFT FAILED"; return 1; }
}

ev() {  # $1 policy, $2 depths, $3 logname, rest extra args
  local p=$1 d=$2 f=$L/$3.log; shift 3
  ok "$f" && { log "skip $f"; return 0; }
  log "start eval $p d=$d -> $f"
  $PY $S/eval_g1.py --policy "$p" --depths "$d" "$@" > "$f" 2>&1; echo "EXIT=$?" >> "$f"
  log "end eval $p d=$d: $(tail -1 "$f")"
}

log "pipeline start"
sft ouro || exit 1
( for d in 1 2 3 4; do ev ouro_sft $d g1_ouro_sft_d$d & done; wait ) &
OURO_EV=$!
sft qwen; QOK=$?
[ $QOK -eq 0 ] && ev qwen_sft 1 g1_qwen_sft
wait $OURO_EV
log "SFT evals done"

while running "eval_g1.py --policy ouro_base" || running "eval_g1.py --policy qwen_base"; do sleep 60; done
ok $L/g1_qwen_base.log || ev qwen_base 1 g1_qwen_base
log "base evals done"

LAT="--limit 50 --results-dir experiments/common_setup/results/g1_latency --tag _lat"
for p in ouro_base ouro_sft; do ev $p 1,2,3,4 lat_$p $LAT; done
for p in qwen_base qwen_sft; do ev $p 1 lat_$p $LAT; done
f=$L/depth_verification.log
ok $f || { $PY $S/depth_verification.py > $f 2>&1; echo "EXIT=$?" >> $f; }
f=$L/make_figures.log
$PY experiments/common_setup/analysis/make_figures.py > $f 2>&1; echo "EXIT=$?" >> $f
log "PIPELINE DONE"

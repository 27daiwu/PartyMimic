#!/usr/bin/env bash
# V2.16 单 GPU 串行队列：flock 互斥、可断点恢复（study216.py 自己按状态跳过已完成的臂/评估）。
# 不杀任何 tmux 会话：V2.16 的 run id（v216_<舞>_<臂>）与配方 name（v216cfg_*）故意不同，
# 会话名 pm-<dance>-<run_id> 与生产会话隔离。
# 用法：scripts/v216/queue.sh A1 A2 A3
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/tmp/pm_v216_train.lock
LOGDIR=research/v216/train/logs
mkdir -p "$LOGDIR"
exec 8>"$LOCK"
flock -n 8 || { echo "[queue] 已有 V2.16 队列在跑（$LOCK），退出"; exit 3; }
STAGES="${*:-A1 A2 A3}"
for S in $STAGES; do
  echo "[queue] start $S $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"
  .venv/bin/python -u scripts/v216/study216.py --stage "$S" >> "$LOGDIR/queue_$S.log" 2>&1
  rc=$?
  echo "[queue] $S rc=$rc $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"
  if [ "$rc" -ne 0 ]; then
    echo "[queue] $S 有臂未完成（rc=$rc），停止后续阶段，等待人工检查后重跑" | tee -a "$LOGDIR/queue_summary.log"
    exit "$rc"
  fi
done
echo "[queue] all done $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"

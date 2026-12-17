#!/usr/bin/env bash
# V2.16 单 GPU 串行队列：flock 互斥、可断点恢复（study216.py 自己按状态跳过已完成的臂/评估）。
# 不杀任何 tmux 会话：V2.16 的 run id（v216_<舞>_<臂>）与配方 name（v216cfg_*）故意不同，
# 会话名 pm-<dance>-<run_id> 与生产会话隔离。
# 用法：scripts/v216/queue.sh A1 A2 A3
# 启动时请脱离会话：nohup setsid scripts/v216/queue.sh B1 B2 C1 >/dev/null 2>&1 &
# （2026-12-17：d1s3 训练中途整个队列表述被外部会话终止，见 PLAN §9；故阶段失败时自动重试，
#  只有重试用完仍有未完成臂才停下等人工。）
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/tmp/pm_v216_train.lock
LOGDIR=research/v216/train/logs
TRIES="${PM_V216_TRIES:-3}"
mkdir -p "$LOGDIR"
exec 8>"$LOCK"
flock -n 8 || { echo "[queue] 已有 V2.16 队列在跑（$LOCK），退出"; exit 3; }
STAGES="${*:-A1 A2 A3}"
for S in $STAGES; do
  echo "[queue] start $S $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"
  rc=1
  for try in $(seq 1 "$TRIES"); do
    .venv/bin/python -u scripts/v216/study216.py --stage "$S" >> "$LOGDIR/queue_$S.log" 2>&1
    rc=$?
    echo "[queue] $S try$try rc=$rc $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"
    [ "$rc" -eq 0 ] && break
    echo "[queue] $S 有臂未完成（rc=$rc），60 s 后重试（已完成/已评估的臂自动跳过）" | tee -a "$LOGDIR/queue_summary.log"
    sleep 60
  done
  if [ "$rc" -ne 0 ]; then
    echo "[queue] $S 重试用完仍有未完成臂（rc=$rc），停在队列里等人工检查；后续阶段不启动" | tee -a "$LOGDIR/queue_summary.log"
    exit "$rc"
  fi
done
echo "[queue] all done $(date '+%F %T')" | tee -a "$LOGDIR/queue_summary.log"

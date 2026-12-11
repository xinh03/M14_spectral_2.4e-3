#!/usr/bin/env bash

# 由 M13 run/resume 脚本 source。持有本项目的 6/7 号卡文件锁，并等待两张
# 物理卡都没有 compute process；用于在现有 CUDA 7 任务结束后自动接续。
m13_wait_for_physical_gpus_6_7() {
  exec 9>/tmp/bioisostere-m13-gpu-6-7.lock
  flock 9
  while true; do
    local gpu_map occupied gpu6_uuid gpu7_uuid
    if ! gpu_map="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits 2>/dev/null)"; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] nvidia-smi 暂不可用；300 秒后重试"
      sleep 300
      continue
    fi
    gpu6_uuid="$(awk -F', *' '$1 == "6" {print $2}' <<< "$gpu_map")"
    gpu7_uuid="$(awk -F', *' '$1 == "7" {print $2}' <<< "$gpu_map")"
    if [[ -z "$gpu6_uuid" || -z "$gpu7_uuid" ]]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 未检测到物理 GPU 6/7；300 秒后重试"
      sleep 300
      continue
    fi
    if ! occupied="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null)"; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 无法读取 GPU compute process；300 秒后重试"
      sleep 300
      continue
    fi
    if ! grep -Fxq "$gpu6_uuid" <<< "$occupied" && ! grep -Fxq "$gpu7_uuid" <<< "$occupied"; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 物理 GPU 6/7 均空闲，开始 M13"
      return 0
    fi
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] 等待物理 GPU 6/7；现有任务保持不动；300 秒后重试"
    sleep 300
  done
}

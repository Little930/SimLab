#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0

# 评测默认值。命令行同名参数优先。
dynamics=cpu          # cpu / gpu，同时启用摩擦和惯量修正时选 cpu
friction=stock        # stock / no_floor
inertia=()            # () 关闭，(auto) 自动，(radio-wxnicr) 指定模型
num_envs=1            # 单个仿真进程的并行环境数
video=false           # 是否保存录像
dry_run=false         # true 只生成计划
time_multiplier=1     # 墙钟预算倍数，1 为官方预算
max_steps=None        # None 使用官方步数上限，也可填正整数

root=$(dirname "$(dirname "$(realpath "$0")")")
source "$root/activate.sh"

defaults=(--dynamics "$dynamics" --friction "$friction" --num-envs "$num_envs"
          --time-multiplier "$time_multiplier")
for flag in video dry_run; do
    value=${!flag}
    case ${value,,} in
        true) defaults+=("--${flag//_/-}") ;;
        false) ;;
        *) echo "$flag must be true or false" >&2; exit 2 ;;
    esac
done
if [[ -n $max_steps && ${max_steps,,} != none ]]; then
    defaults+=(--max-steps "$max_steps")
fi
# argparse 会合并多次 --inertia，显式指定时先清空脚本中的模型列表。
for arg in "$@"; do
    case "$arg" in
        --inertia|--inertia=*|--inertia-file|--inertia-file=*) inertia=() ;;
    esac
done
if (( ${#inertia[@]} )); then
    defaults+=(--inertia "${inertia[@]}")
fi
exec python -Bu "$root/tools/vla/eval_vla.py" "${defaults[@]}" "$@"
